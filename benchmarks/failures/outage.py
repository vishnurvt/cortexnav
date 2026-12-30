"""Scenarios 13 to 15: the service, the robot bridge or a stored file goes away.

The processes are real and are ended with SIGKILL, or stopped in order where the scenario
says so. Every variant leaves both running again.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

from benchmarks.failures.motion import AT_REST_RAD, under_way
from benchmarks.failures.stage import Scenario, Seen, Stage, Variant, error_evidence
from benchmarks.live.bench import refusal
from benchmarks.live.checks import exists, start_worker, transitions, worker_gone
from benchmarks.live.project import ENDED, FIXED_VOLUME, MOVING_VOLUME, LiveProject

__all__ = ["OUTAGE"]

_IMAGE_JOBS: Final = "/registrations/images"


def _code(error: Any) -> str:
    return "accepted" if error is None else f"refused, {error.code.value}"


# --------------------------------------------------------------------------------------
# The service
# --------------------------------------------------------------------------------------


def _killed_while_computing(stage: Stage, project: LiveProject) -> Seen:
    """End the service while a worker optimises; start it and run the job again."""
    bench = stage.bench
    project.import_volume(MOVING_VOLUME, "moving")
    body = {"registration_id": "interrupted", "moving_volume_id": MOVING_VOLUME}
    job, worker = start_worker(project, _IMAGE_JOBS, body, message="optimising level")
    service = bench.kill_service()
    bench.start_service()
    project.reopen()
    worker_gone(worker)
    found = bench.api.get(f"/jobs/{job['id']}")
    stored = exists(project, f"{_IMAGE_JOBS}/interrupted") or bool(found["output_ids"])
    rerun = project.finished(bench.api.post(f"/jobs/{job['id']}/rerun"))
    return Seen(
        f"job {found['state']}, {'a' if stored else 'no'} result stored, worker ended; "
        f"rerun: {rerun['state']}",
        {
            "job": job["id"],
            "transitions": list(transitions(bench, job["id"])),
            "rerun_job": rerun["id"],
            "service_pid": service,
            "worker_pid": worker,
        },
    )


# --------------------------------------------------------------------------------------
# The robot bridge
# --------------------------------------------------------------------------------------


def _bridge_absent(stage: Stage, project: LiveProject) -> Seen:
    """Stop the robot stack, ask for a plan, and bring the stack back."""
    robot = stage.context.manifest.robot
    stage.bench.stop_stack()
    try:
        view = project.get("/robot")
        error = refusal(lambda: project.request_plan(stage.reach.target_id, robot.normal))
        health = stage.bench.api.get("/health")["status"]
    finally:
        stage.bench.restart_stack()
    stage.bench.wait_ready(project.id)
    project.wait_tracking()
    again = project.ready_plan(stage.reach, robot.normal)
    if again.error is not None:
        raise again.error
    problem = "no problem" if view["problem"] is None else view["problem"]["code"]
    return Seen(
        f"robot {'available' if view['available'] else 'not available'}, {problem}; plan "
        f"{_code(error)}; service {health}; stack back: plan {again.result['plan']['state']}",
        error_evidence(error),
        attempts=again.attempts,
    )


def _bridge_killed(stage: Stage, project: LiveProject) -> Seen:
    """Kill the robot stack while the robot moves, and bring it back."""
    bench = stage.bench
    view, _, attempts = under_way(stage, project)
    plan_id = view["plan"]["id"]
    group = bench.kill_stack()
    try:
        during = project.wait_plan(plan_id, *ENDED, "UNKNOWN")
        planning = refusal(
            lambda: project.request_plan(stage.reach.target_id, stage.context.manifest.robot.normal)
        )
        stopping = refusal(lambda: project.post("/robot/stop"))
    finally:
        bench.restart_stack()
    after = project.wait_plan(plan_id, *ENDED)
    started, change = bench.motions_started(), bench.rest_change(1.0)
    still = started == 0 and change <= AT_REST_RAD
    confirmed = "confirmed" if during["execution"]["confirmed"] else "not confirmed"
    return Seen(
        f"motion {during['plan']['state']}, {confirmed}; plan {_code(planning)}; stop "
        f"{_code(stopping)}; stack back: motion {after['plan']['state']}, "
        f"{'not resumed' if still else 'resumed'}",
        {
            "plan": plan_id,
            "process_group": group,
            "planning": error_evidence(planning),
            "stop": error_evidence(stopping),
            "explanation": after["execution"]["explanation"],
        },
        attempts=attempts,
    )


# --------------------------------------------------------------------------------------
# Stored files
# --------------------------------------------------------------------------------------


def _damaged_file(stage: Stage, project: LiveProject, damage: Callable[[Path], None]) -> Seen:
    """Damage the stored volume while the service is down, reopen, and restore it."""
    bench = stage.bench
    artifact = next(
        view
        for view in project.get("/artifacts")["artifacts"]
        if f"volume:{FIXED_VOLUME}" in view["dependants"]
        and view["artifact"]["id"]
        == project.get(f"/volumes/{FIXED_VOLUME}")["volume"]["artifact"]["id"]
    )
    path, identifier = Path(artifact["path"]), artifact["artifact"]["id"]
    original = path.read_bytes()
    bench.stop_service()
    path.chmod(0o644)
    damage(path)
    bench.start_service()
    opened = project.reopen()
    issues = {item["artifact_id"]: item for item in opened["integrity"]["issues"]}
    unavailable = opened["status"]["unavailable_objects"]
    content = refusal(lambda: project.get(f"/artifacts/{identifier}/content"))
    # What does not need the file can still be used and changed.
    project.add_target(stage.reach.target_id)
    path.write_bytes(original)
    path.chmod(0o444)
    whole = not project.get("/integrity", mode="hash")["issues"]
    named = issues.get(identifier, {}).get("code", "no problem")
    listed = f"volume:{FIXED_VOLUME}" in unavailable
    return Seen(
        f"project opened, {len(issues)} problem listed, {named}, volume "
        f"{'unavailable' if listed else 'offered as usable'}; content {_code(content)}; other "
        f"edits accepted; file restored: {'no problem' if whole else 'still damaged'}",
        {
            "artifact": identifier,
            "message": issues.get(identifier, {}).get("message"),
            "unavailable_objects": list(unavailable),
            "content": error_evidence(content),
        },
    )


def _missing(stage: Stage, project: LiveProject) -> Seen:
    return _damaged_file(stage, project, lambda path: path.unlink())


def _flip_last_byte(path: Path) -> None:
    content = bytearray(path.read_bytes())
    content[-1] ^= 0xFF
    path.write_bytes(bytes(content))


def _corrupted(stage: Stage, project: LiveProject) -> Seen:
    return _damaged_file(stage, project, _flip_last_byte)


OUTAGE: Final = (
    Scenario(
        "backend_restart",
        "Backend restart during scientific processing",
        (
            Variant(
                "killed-while-registering",
                "The service process is ended with SIGKILL while an image registration "
                "optimises, and started again.",
                "job INTERRUPTED, no result stored, worker ended; rerun: SUCCEEDED",
                _killed_while_computing,
            ),
        ),
    ),
    Scenario(
        "bridge_loss",
        "Bridge unavailable before planning or disconnected during an action",
        (
            Variant(
                "absent-before-planning",
                "The robot stack is stopped before a plan is requested.",
                "robot not available, BRIDGE_UNAVAILABLE; plan refused, ROBOT_NOT_READY; "
                "service ok; stack back: plan READY",
                _bridge_absent,
                robot=True,
            ),
            Variant(
                "lost-during-motion",
                "Every process of the robot stack is ended with SIGKILL while the robot moves.",
                "motion UNKNOWN, not confirmed; plan refused, ROBOT_NOT_READY; stop refused, "
                "BRIDGE_UNAVAILABLE; stack back: motion ABORTED, not resumed",
                _bridge_killed,
                robot=True,
            ),
        ),
    ),
    Scenario(
        "damaged_artifact",
        "Missing/corrupted saved artifact on project reopen",
        (
            Variant(
                "missing",
                "The stored file of a volume is deleted while the service is down.",
                "project opened, 1 problem listed, ARTIFACT_MISSING, volume unavailable; "
                "content refused, ARTIFACT_MISSING; other edits accepted; file restored: no "
                "problem",
                _missing,
            ),
            Variant(
                "corrupted",
                "The last byte of a volume's stored file is changed while the service is down.",
                "project opened, 1 problem listed, ARTIFACT_CORRUPTED, volume unavailable; "
                "content refused, ARTIFACT_CORRUPTED; other edits accepted; file restored: no "
                "problem",
                _corrupted,
            ),
        ),
    ),
)
