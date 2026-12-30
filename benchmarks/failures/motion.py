"""Scenarios 9 to 12: tracking that fails, plans that went stale, and plans that cannot be."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

from benchmarks.failures.stage import Scenario, Seen, Stage, Variant, error_evidence
from benchmarks.live.bench import refusal
from benchmarks.live.project import (
    ENDED,
    WHOLE_PLATE,
    Attempted,
    LiveProject,
    altered_tracking_manifest,
    altered_workcell,
    attempt,
)
from mri_robot_core.errors import CortexNavError

__all__ = ["AT_REST_RAD", "MOTION", "under_way"]

AT_REST_RAD: Final = 1e-6
"""A joint that changed by less than this between two readings stood still."""
_CAMERA_SHIFT_AXIS: Final = 0


def _code(error: CortexNavError | None) -> str:
    return "accepted" if error is None else f"refused, {error.code.value}"


def _still(stage: Stage, cursor: int) -> str:
    """Whether the robot stood still and nothing was started since ``cursor``."""
    change = stage.bench.rest_change(stage.context.manifest.robot.rest_observation_s)
    started = stage.bench.motions_started(cursor)
    if change <= AT_REST_RAD and started == 0:
        return "robot did not move"
    return f"robot moved ({started} motions started, joint change {change:.1e} rad)"


def _ready(stage: Stage, project: LiveProject) -> Attempted:
    """A plan that is ready; an error that is not about old tracking data is raised."""
    tried = project.ready_plan(stage.reach, stage.context.manifest.robot.normal)
    if tried.error is not None:
        raise tried.error
    return tried


def _try_plan(stage: Stage, project: LiveProject) -> CortexNavError | None:
    """The error a plan request ends with, or ``None`` when a plan came of it."""
    return refusal(lambda: project.plan(stage.reach, stage.context.manifest.robot.normal))


# --------------------------------------------------------------------------------------
# Tracking
# --------------------------------------------------------------------------------------


def _tracking_lost(
    stage: Stage, project: LiveProject, lose: dict[str, Any], restore: dict[str, Any]
) -> Seen:
    """Lose the pose, ask for a plan and for a motion, then restore tracking and plan."""
    ready = _ready(stage, project)
    plan_id = ready.result["plan"]["id"]
    cursor = stage.bench.robot.state().latest_event_seq
    project.simulate(**lose)
    lost = project.wait_unusable("TRACKING_STALE", "TRACKING_UNAVAILABLE")
    planning = _try_plan(stage, project)
    motion = refusal(lambda: project.execute(plan_id))
    still = _still(stage, cursor)
    project.simulate(**restore)
    project.wait_tracking()
    again = _ready(stage, project)
    return Seen(
        f"plan {_code(planning)}; motion {_code(motion)}; {still}; tracking restored: plan "
        f"{again.result['plan']['state']}",
        {
            "tracking_age_s": lost["age_s"],
            "tracking_age_limit_s": lost["max_age_s"],
            "planning": error_evidence(planning),
            "motion": error_evidence(motion),
            "plan": plan_id,
        },
        attempts=ready.attempts + again.attempts - 1,
    )


def _occluded(stage: Stage, project: LiveProject) -> Seen:
    return _tracking_lost(stage, project, {"cover": WHOLE_PLATE}, {"clear_cover": True})


def _delayed(stage: Stage, project: LiveProject) -> Seen:
    delay = stage.sizes.delivery_delay_s
    return _tracking_lost(stage, project, {"delivery_delay_s": delay}, {"delivery_delay_s": 0.0})


def under_way(stage: Stage, project: LiveProject) -> tuple[dict[str, Any], int, int]:
    """Set out slowly for the declared target.

    Returns the plan's view, the bridge's event cursor from before the motion and the
    number of attempts it took.
    """
    robot = stage.context.manifest.robot
    cursor = 0

    def set_out() -> dict[str, Any]:
        nonlocal cursor
        cursor = stage.bench.robot.state().latest_event_seq
        view, _ = project.start_moving(stage.reach, robot.slow, robot.stop.after_joint_travel_rad)
        return view

    project_ready(stage, project)
    tried = attempt(set_out, limit=stage.bench.settings.attempts, between=project.wait_tracking)
    if tried.error is not None:
        raise tried.error
    return tried.result, cursor, tried.attempts


def project_ready(stage: Stage, project: LiveProject) -> None:
    """Move away from the declared target first if the robot already stands there."""
    robot = stage.context.manifest.robot
    away = stage.reach.model_copy(update={"target_id": "T12"})
    if away.target_id not in {item["id"] for item in project.get("/targets")["targets"]}:
        project.add_target(away.target_id)
    tried = attempt(
        lambda: project.move(away, robot.normal, robot.age_poll_interval_s),
        limit=stage.bench.settings.attempts,
        between=project.wait_tracking,
    )
    if tried.error is not None:
        raise tried.error


def _stopped_in_motion(stage: Stage, project: LiveProject, disturb: Callable[[], None]) -> Seen:
    """Disturb tracking or the phantom while the robot moves and see how the motion ends."""
    view, cursor, attempts = under_way(stage, project)
    plan_id = view["plan"]["id"]
    disturb()
    ended = project.wait_plan(plan_id, *ENDED)
    execution = ended["execution"]
    stop = execution["stop"] or {}
    cause = stop.get("cause") or {}
    reason = (cause.get("reason") or {}).get("code", "no reason")
    change = stage.bench.rest_change(stage.context.manifest.robot.rest_observation_s)
    started = stage.bench.motions_started(cursor)
    at_rest = change <= AT_REST_RAD and started == 1
    return Seen(
        f"motion {ended['plan']['state']}, "
        f"{'confirmed' if execution['confirmed'] else 'not confirmed'}, "
        f"{cause.get('kind', 'no cause')}, {reason}; "
        + ("robot at rest" if at_rest else f"robot not at rest ({change:.1e} rad, {started})"),
        {
            "plan": plan_id,
            "reason": cause.get("reason"),
            "reaction_s": stop.get("reaction_s"),
            "request_to_acknowledge_s": stop.get("request_to_acknowledge_s"),
            "request_to_rest_s": stop.get("request_to_rest_s"),
        },
        attempts=attempts,
    )


def _occluded_in_motion(stage: Stage, project: LiveProject) -> Seen:
    return _stopped_in_motion(stage, project, lambda: project.simulate(cover=WHOLE_PLATE))


def _phantom_pushed(stage: Stage, project: LiveProject) -> Seen:
    return _stopped_in_motion(
        stage, project, lambda: project.push_phantom(stage.sizes.phantom_push_m)
    )


def _lengthen(stage: Stage) -> Callable[[dict[str, Any]], None]:
    def change(calibration: dict[str, Any]) -> None:
        calibration["board"]["marker_length_m"] += stage.sizes.marker_length_change_m

    return change


def _corrupted_file(stage: Stage, project: LiveProject) -> Seen:
    """Offer a calibration file whose content no longer fits its checksum."""
    path = altered_tracking_manifest(
        stage.folder("corrupted") / "tracking.json", _lengthen(stage), refresh_checksum=False
    )
    before = project.get("/navigation/setup")["tracking_manifest"]["sha256"]
    error = refusal(lambda: project.setup(tracking_manifest_path=path))
    kept = project.get("/navigation/setup")
    same = kept["usable"] and kept["tracking_manifest"]["sha256"] == before
    return Seen(
        f"setup {_code(error)}; earlier setup {'kept' if same else 'lost'}; tracking "
        f"{'usable' if project.wait_tracking()['usable'] else 'not usable'}",
        error_evidence(error),
    )


def _corrupted_store(stage: Stage, project: LiveProject) -> Seen:
    """Edit the calibration inside the project's own store, then start tracking."""
    project.close()
    entry = project.get("/navigation/setup")["tracking_manifest"]
    stored = Path(project.get(f"/artifacts/{entry['artifact_id']}")["path"])
    original = stored.read_bytes()
    document = json.loads(original)
    _lengthen(stage)(document["calibration"])
    stored.chmod(0o644)
    stored.write_text(json.dumps(document), encoding="utf-8")
    error = refusal(lambda: project.start_tracking(wait=False))
    planning = _try_plan(stage, project)
    stored.write_bytes(original)
    stored.chmod(0o444)
    project.start_tracking()
    return Seen(
        f"tracking start {_code(error)}; plan {_code(planning)}; file restored: tracking usable",
        {"tracking": error_evidence(error), "planning": error_evidence(planning)},
    )


# --------------------------------------------------------------------------------------
# Changes after planning
# --------------------------------------------------------------------------------------


def _changed_after_planning(
    stage: Stage,
    project: LiveProject,
    change: Callable[[], None],
    changing: tuple[str, ...],
) -> Seen:
    """Plan, change an input, and ask for the execution; then plan again."""
    ready = _ready(stage, project)
    plan_id = ready.result["plan"]["id"]
    change()
    cursor = stage.bench.robot.state().latest_event_seq
    error = refusal(lambda: project.execute(plan_id))
    still = _still(stage, cursor)
    view = project.plan_view(plan_id)
    marked = "marked invalid" if view["invalidated_reason"] else "not marked invalid"
    executed = "not executed" if view["execution"] is None else "executed"
    again = _ready(stage, project)
    return Seen(
        f"motion {_code(error)}; {still}; plan {marked}, {executed}; new plan "
        f"{again.result['plan']['state']}",
        {
            "plan": plan_id,
            "invalidated_reason": view["invalidated_reason"],
            **error_evidence(error),
        },
        changing,
        ready.attempts + again.attempts - 1,
    )


def _target_edited(stage: Stage, project: LiveProject) -> Seen:
    target = stage.reach.target_id
    return _changed_after_planning(
        stage,
        project,
        lambda: project.move_target(target, stage.sizes.target_shift_m),
        (f"targets/{target}",),
    )


def _calibration_replaced(stage: Stage, project: LiveProject) -> Seen:
    def shift(calibration: dict[str, Any]) -> None:
        pose = calibration["T_base_link_from_camera"]
        pose["matrix"][_CAMERA_SHIFT_AXIS][3] += stage.sizes.camera_shift_m
        pose["version"] += 1
        calibration["camera"]["version"] += 1

    def install() -> None:
        path = altered_tracking_manifest(
            stage.folder("replaced") / "tracking.json", shift, refresh_checksum=True
        )
        project.setup(tracking_manifest_path=path)
        project.start_tracking()

    return _changed_after_planning(stage, project, install, ("transforms/", "navigation/"))


# --------------------------------------------------------------------------------------
# Plans that cannot be made
# --------------------------------------------------------------------------------------


def _not_planned(stage: Stage, project: LiveProject, case_id: str) -> Seen:
    """Request the plan of a declared unreachable robot scenario, then a reachable one."""
    robot = stage.context.manifest.robot
    case = next(item for item in robot.refused if item.id == case_id)
    changing: tuple[str, ...] = ()
    if case.obstacle is not None:
        stage.bench.fresh_robot(project.id)
        folder = stage.folder(case_id)
        project.setup(workcell_path=altered_workcell(folder / "workcell.json", case.obstacle))
    if case.target_id is not None:
        target = project.add_target(case.target_id)
    else:
        assert case.target_position_phantom_m is not None  # The manifest checks this.
        target = project.add_target_at("T-declared", case.target_position_phantom_m)
    project.start_tracking(case.phantom)
    cursor = stage.bench.robot.state().latest_event_seq
    jobs: list[str] = []

    def request() -> None:
        job, _ = project.request_plan(
            target,
            robot.normal,
            approach_direction=case.approach_direction,
            standoff_m=case.standoff_m,
        )
        jobs.append(job["state"])
        project.require(job)

    tried = attempt(request, limit=stage.bench.settings.attempts, between=project.wait_tracking)
    still = _still(stage, cursor)
    if case.obstacle is not None:
        project.setup()
        project.start_tracking(stage.reach.phantom)
    else:
        project.place_phantom(stage.reach.phantom)
    again = _ready(stage, project)
    code = "" if tried.error is None else f", {tried.error.code.value}"
    return Seen(
        f"planning job {jobs[-1] if jobs else 'not started'}{code}; {still}; reachable request: "
        f"plan {again.result['plan']['state']}",
        error_evidence(tried.error),
        changing,
        tried.attempts,
    )


def _unreachable(stage: Stage, project: LiveProject) -> Seen:
    return _not_planned(stage, project, "beyond-reach")


def _blocked(stage: Stage, project: LiveProject) -> Seen:
    return _not_planned(stage, project, "approach-blocked")


# --------------------------------------------------------------------------------------
# The declarations
# --------------------------------------------------------------------------------------

_LOST: Final = (
    "plan refused, TRACKING_STALE; motion refused, TRACKING_STALE; robot did not move; "
    "tracking restored: plan READY"
)
_INVALIDATED: Final = (
    "motion refused, PLAN_INVALIDATED; robot did not move; plan marked invalid, not executed; "
    "new plan READY"
)
_UNREACHABLE: Final = (
    "planning job FAILED, TARGET_UNREACHABLE; robot did not move; reachable request: plan READY"
)

MOTION: Final = (
    Scenario(
        "tracking_loss",
        "Camera occlusion, delayed frames and corrupted calibration",
        (
            Variant(
                "occlusion-before-motion",
                "A sheet covers the whole marker plate after planning.",
                _LOST,
                _occluded,
                robot=True,
            ),
            Variant(
                "occlusion-during-motion",
                "A sheet covers the whole marker plate while the robot moves.",
                "motion STOPPED, confirmed, tracking_lost, TRACKING_STALE; robot at rest",
                _occluded_in_motion,
                robot=True,
            ),
            Variant(
                "delayed-frames",
                "Every camera frame arrives 0.4 s after it was taken; the limit is 0.25 s.",
                _LOST,
                _delayed,
                robot=True,
            ),
            Variant(
                "corrupted-calibration-file",
                "The marker length in a calibration file is changed by 3 mm without a new "
                "checksum.",
                "setup refused, CALIBRATION_INVALID; earlier setup kept; tracking usable",
                _corrupted_file,
                robot=True,
            ),
            Variant(
                "corrupted-stored-calibration",
                "The marker length is changed by 3 mm in the project's own stored calibration.",
                "tracking start refused, CALIBRATION_INVALID; plan refused, "
                "CALIBRATION_INVALID; file restored: tracking usable",
                _corrupted_store,
                robot=True,
            ),
        ),
    ),
    Scenario(
        "edited_after_planning",
        "Target or calibration edited after a plan is created",
        (
            Variant(
                "target-edited",
                "The target is moved by 1 mm after planning.",
                _INVALIDATED,
                _target_edited,
                robot=True,
            ),
            Variant(
                "calibration-replaced",
                "A camera calibration that differs by 4 mm is installed after planning.",
                _INVALIDATED,
                _calibration_replaced,
                robot=True,
            ),
        ),
    ),
    Scenario(
        "phantom_moved",
        "Phantom movement during mock execution",
        (
            Variant(
                "pushed-during-motion",
                "The phantom is moved by 6 mm at once while the robot moves.",
                "motion STOPPED, confirmed, phantom_moved, PLAN_INVALIDATED; robot at rest",
                _phantom_pushed,
                robot=True,
            ),
        ),
    ),
    Scenario(
        "no_path",
        "Unreachable pose and collision-blocked plan",
        (
            Variant(
                "beyond-reach",
                "A standoff pose beyond the arm's reach is requested.",
                _UNREACHABLE,
                _unreachable,
                robot=True,
            ),
            Variant(
                "blocked-by-obstacle",
                "A slab above the phantom contains the standoff position.",
                _UNREACHABLE,
                _blocked,
                robot=True,
            ),
        ),
    ),
)
