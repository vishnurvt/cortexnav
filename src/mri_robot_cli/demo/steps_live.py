"""Steps from tracking to the report: navigation, motion, safety and persistence.

A step takes the shared context and its recorder, and returns the line that says what it
found. It raises when something is not as it must be. Lengths are metres, angles radians.
"""

from __future__ import annotations

import hashlib
import math
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Final

import numpy as np

from mri_robot_cli.demo.client import wait_until
from mri_robot_cli.demo.context import (
    REGISTRATION_TIMEOUT_S,
    DemoContext,
    StepSkippedError,
    joint_change,
    motion_error,
    pose_body,
)
from mri_robot_cli.demo.manifest import shifted_pose
from mri_robot_cli.demo.processes import ServiceProcess
from mri_robot_cli.demo.results import StepRecorder
from mri_robot_cli.demo.steps_data import mm
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.workcell import load_workcell

__all__ = [
    "CAPTURE_FILE",
    "capture_rviz",
    "make_report",
    "move_to_target",
    "move_to_target_again",
    "navigate",
    "refuse_stale_plan",
    "reopen_project",
    "stop_a_motion",
    "track_phantom",
]

CAPTURE_FILE: Final = "demo_rviz.png"
_REPORT_ID: Final = "demo_report"
_NO_RESUME_S: Final = 2.0
_START_TIMEOUT_S: Final = 30.0


def ms(value_s: float) -> str:
    """A duration for a progress line, in milliseconds."""
    return f"{value_s * 1000:.0f} ms"


# --------------------------------------------------------------------------------------
# Tracking and navigation
# --------------------------------------------------------------------------------------


def track_phantom(ctx: DemoContext, rec: StepRecorder) -> str:
    """Start the synthetic camera on the phantom and hold its pose against the declared one."""
    choice, limits = ctx.manifest.tracking, ctx.manifest.limits
    workcell = load_workcell(ctx.options.manifests_dir / "workcell_default.json")
    ctx.phantom_pose = shifted_pose(
        workcell.nominal_phantom_pose().as_array(),
        choice.phantom_translation_m,
        choice.phantom_rotation_z_rad,
    )
    ctx.api.post(
        ctx.project_path("/tracking/start"),
        {
            "source": "synthetic",
            "seed": choice.seed,
            "phantom_pose": pose_body(ctx.phantom_pose),
        },
    )
    ctx.wait_for_tracking()
    time.sleep(choice.observe_s)
    document = ctx.wait_for_tracking()
    distance, angle = ctx.pose_error(document)
    sample, statistics = document["accepted"], document["statistics"]
    rec.fact("source", "synthetic")
    rec.at_most(
        "pose_translation_error", distance, limits.tracked_translation_error_m, "m", "tracked_m"
    )
    rec.at_most(
        "pose_rotation_error", angle, limits.tracked_rotation_error_rad, "rad", "tracked_rad"
    )
    rec.number("quality", sample["quality"], "1")
    rec.number("reprojection_error", sample["reprojection_error_px"], "px")
    rec.number("visible_markers", sample["visible_marker_count"], "count")
    rec.number("sample_age", document["age_s"], "s")
    rec.number("sample_age_limit", document["max_age_s"], "s", "exact")
    rec.number("frames_accepted", statistics["accepted"], "count")
    if statistics["accepted_rate_hz"] is not None:
        rec.number("accepted_rate", statistics["accepted_rate_hz"], "Hz")
    return (
        f"pose within {mm(distance)} and {math.degrees(angle):.3f} deg of the declared one, "
        f"quality {sample['quality']:.2f}, age {ms(document['age_s'])}, "
        f"{statistics['accepted_rate_hz'] or 0:.1f} Hz"
    )


def _navigation(ctx: DemoContext, target_id: str) -> dict[str, Any]:
    """The navigation document of a target, once it is valid."""

    def valid() -> dict[str, Any] | None:
        document: dict[str, Any] = ctx.api.get(ctx.project_path("/navigation"), target_id=target_id)
        return document if document["valid"] else None

    try:
        return wait_until(
            valid, timeout_s=10.0, what="navigation to be valid", affected="navigation"
        )
    except CortexNavError as error:
        reasons = ctx.api.get(ctx.project_path("/navigation"), target_id=target_id)["reasons"]
        if reasons:
            raise CortexNavError.from_dict(reasons[0]) from error
        raise


def navigate(ctx: DemoContext, rec: StepRecorder) -> str:
    """Read the frame chain, the target and the approach, and compute the chain again."""
    limits, targets = ctx.manifest.limits, ctx.manifest.targets
    errors: list[float] = []
    for role, target_id in (("reference", targets.reference.id), ("moving", targets.moving.id)):
        document = _navigation(ctx, target_id)
        image_target = document["target"]["image"]
        product, links = np.eye(4), []
        for row in document["chain"]:
            if row["parent_frame"] == image_target["frame"]:
                break
            product = product @ np.array(row["transform"]["matrix"], dtype=np.float64)
            links.append(row["name"])
        rec.fact(f"{role}_chain", list(links))
        rec.require(
            f"{role} chain reaches the target's image",
            bool(links) and document["chain_complete"],
            " then ".join(links),
        )
        shown = np.array(document["target"]["base_link"]["position_m"], dtype=np.float64)
        computed = (product @ np.append(np.array(image_target["position_m"]), 1.0))[:3]
        rec.at_most(
            f"{role}_chain_closure",
            float(np.linalg.norm(computed - shown)),
            limits.chain_closure_m,
            "m",
            "computed_m",
        )
        error = float(np.linalg.norm(shown - ctx.declared_target_m(target_id)))
        errors.append(
            rec.at_most(
                f"{role}_target_error_to_design", error, limits.target_error_m, "m", "tracked_m"
            )
        )
        approach = document["approach"]
        rec.number(f"{role}_standoff", approach["standoff_m"], "m", "exact")
        for axis, value in zip("xyz", shown, strict=True):
            rec.number(f"{role}_target_{axis}", float(value), "m", "tracked_m")
        tip = np.array(approach["pose"]["tcp_pose"]["matrix"], dtype=np.float64)
        for axis, value in zip("xyz", tip[:3, 3], strict=True):
            rec.number(f"{role}_standoff_tip_{axis}", float(value), "m", "tracked_m")
        ray = approach["pointer_ray"]
        rec.fact(f"{role}_ray_frame", ray["frame"])
        rec.reference(f"{role}_ray_direction", ray["direction"])
    return (
        f"{targets.reference.id} within {mm(errors[0])} and {targets.moving.id}, through the "
        f"image registration, within {mm(errors[1])} of the design in base_link"
    )


# --------------------------------------------------------------------------------------
# Motion
# --------------------------------------------------------------------------------------


def _plan_and_execute(ctx: DemoContext, rec: StepRecorder, target_id: str) -> str:
    start = ctx.joints()

    def attempt() -> dict[str, Any]:
        view = ctx.request_plan(target_id, ctx.manifest.motion.normal)
        return ctx.execute(view["plan"]["id"])

    view = ctx.with_attempts(rec, "motion", attempt)
    plan, execution = view["plan"], view["execution"]
    rec.fact("target", target_id)
    rec.fact("end_state", plan["state"])
    rec.reference("plan_id", plan["id"])
    rec.require("the robot confirmed the end", execution["confirmed"], plan["state"])
    rec.number("planning_time", plan["planning_time_s"], "s")
    rec.number("execution_time", execution["execution_duration_s"], "s")
    travel = rec.number("largest_joint_travel", joint_change(start, ctx.joints()), "rad")
    rec.require("the robot moved", travel > 0.01, f"{travel:.3f} rad")
    ctx.check_endpoint(rec, plan)
    ctx.check_at_rest(rec)
    numbers = rec.result.numbers
    return (
        f"pointer at {target_id}'s standoff: "
        f"{mm(numbers['endpoint_translation_error'].value)} and "
        f"{math.degrees(numbers['endpoint_rotation_error'].value):.4f} deg from the plan, "
        f"pointing error {mm(numbers['pointing_error'].value)} "
        f"({mm(numbers['pointing_error_to_design_target'].value)} from the design's target), "
        f"motion {execution['execution_duration_s']:.1f} s"
    )


def move_to_target(ctx: DemoContext, rec: StepRecorder) -> str:
    """Move to the target marked in the second image, so its registration is in the chain."""
    return _plan_and_execute(ctx, rec, ctx.manifest.targets.moving.id)


def move_to_target_again(ctx: DemoContext, rec: StepRecorder) -> str:
    """After the refusal and the stop, plan once more and finish the motion."""
    return _plan_and_execute(ctx, rec, ctx.manifest.targets.reference.id)


def refuse_stale_plan(ctx: DemoContext, rec: StepRecorder) -> str:
    """Move the phantom after planning and show that the old plan is not executed."""
    move, motion = ctx.manifest.phantom_move, ctx.manifest.motion
    target_id = ctx.manifest.targets.reference.id
    view = ctx.with_attempts(rec, "plan", lambda: ctx.request_plan(target_id, motion.normal))
    plan_id = view["plan"]["id"]
    rec.reference("stale_plan_id", plan_id)
    joints = ctx.joints()
    sequence = ctx.robot.state().latest_event_seq
    ctx.phantom_pose = shifted_pose(ctx.phantom_pose, move.translation_m, move.rotation_z_rad)
    ctx.api.post(
        ctx.project_path("/tracking/simulation"),
        {"phantom_pose": pose_body(ctx.phantom_pose), "duration_s": move.duration_s},
    )
    ctx.wait_for_tracking()

    refusal: CortexNavError | None = None
    try:
        ctx.start_motion(plan_id)
    except CortexNavError as error:
        refusal = error
    rec.require(
        "the stale plan was refused",
        refusal is not None and refusal.code is ErrorCode.PLAN_INVALIDATED,
        "it was accepted" if refusal is None else f"[{refusal.code.value}] {refusal.message}",
    )
    assert refusal is not None
    rec.fact("refusal_code", refusal.code.value)
    rec.reference("refusal", refusal.message)
    rec.reference("reasons", [item["message"] for item in refusal.details["reasons"]])
    stored = ctx.plan_view(plan_id)
    rec.require(
        "the plan is stored as invalid",
        stored["invalidated_reason"] is not None,
        stored["invalidated_reason"] or "no reason is stored",
    )
    starts = ctx.execution_starts_after(sequence)
    rec.number("motions_started", starts, "count", "exact")
    rec.require("the robot started no motion", starts == 0, f"{starts} started")
    rec.at_most(
        "joint_change",
        joint_change(joints, ctx.joints()),
        ctx.manifest.limits.at_rest_joint_change_rad,
        "rad",
        "computed_rad",
    )
    moved = float(np.linalg.norm(move.translation_m))
    rec.number("phantom_shift", moved, "m", "exact")
    ctx.waiting_plan = ctx.with_attempts(
        rec, "new_plan", lambda: ctx.request_plan(target_id, motion.slow)
    )
    rec.fact("new_plan_state", ctx.waiting_plan["plan"]["state"])
    return (
        f"phantom moved {moved * 1000:.1f} mm; execution refused with {refusal.code.value}, "
        "no motion; a new plan is ready"
    )


def stop_a_motion(ctx: DemoContext, rec: StepRecorder) -> str:
    """Start a slow motion, stop it on the way and follow the stop until the robot rests."""
    motion, limits = ctx.manifest.motion, ctx.manifest.limits
    target_id = ctx.manifest.targets.reference.id

    def attempt() -> dict[str, Any]:
        view = ctx.waiting_plan or ctx.request_plan(target_id, motion.slow)
        ctx.waiting_plan = None
        plan_id = view["plan"]["id"]
        start = ctx.joints()
        ctx.start_motion(plan_id)

        def on_the_way() -> bool:
            if ctx.plan_view(plan_id)["plan"]["state"] not in ("EXECUTING", "READY"):
                raise motion_error(ctx.wait_for_end(plan_id))
            return joint_change(start, ctx.joints()) > motion.stop_after_joint_travel_rad

        wait_until(
            on_the_way, timeout_s=_START_TIMEOUT_S, what="the robot to move", affected="robot"
        )
        reply = ctx.api.post(
            ctx.project_path("/robot/stop"), {"reason": "stop requested by the demonstration"}
        )
        ended = ctx.wait_for_end(plan_id)
        cause = ((ended["execution"] or {}).get("stop") or {}).get("cause", {}).get("kind")
        if ended["plan"]["state"] != "STOPPED" or cause != "user_request":
            raise motion_error(ended)
        rec.fact("stop_accepted", reply["accepted"])
        rec.number("joint_travel_at_rest", joint_change(start, ctx.joints()), "rad")
        return ended

    view = ctx.with_attempts(rec, "stopped_motion", attempt)
    plan, stop = view["plan"], view["execution"]["stop"]
    rec.reference("plan_id", plan["id"])
    rec.fact("end_state", plan["state"])
    rec.fact("stop_cause", stop["cause"]["kind"])
    moments = [
        stop[name]
        for name in (
            "requested_monotonic_ns",
            "acknowledged_monotonic_ns",
            "at_rest_monotonic_ns",
        )
    ]
    rec.require(
        "the stop was requested, acknowledged and at rest, in this order",
        None not in moments and moments == sorted(moments),
        ", ".join("missing" if moment is None else str(moment) for moment in moments),
    )
    acknowledged = rec.number("request_to_acknowledge", stop["request_to_acknowledge_s"], "s")
    at_rest = rec.number("request_to_rest", stop["request_to_rest_s"], "s")
    ctx.check_at_rest(rec)
    goal = np.array(plan["approach_pose"]["tcp_pose"]["matrix"], dtype=np.float64)[:3, 3]
    left = float(np.linalg.norm(ctx.tip_pose().as_array()[:3, 3] - goal))
    rec.number("distance_left_to_goal", left, "m")
    rec.require("the robot stopped before the goal", left > limits.endpoint_translation_m, mm(left))
    return (
        f"stop acknowledged after {ms(acknowledged)}, at rest after {ms(at_rest)}, "
        f"{mm(left)} before the goal"
    )


def capture_rviz(ctx: DemoContext, rec: StepRecorder) -> str:
    """Take a picture of the RViz window of the running robot stack."""
    if ctx.capture_problem is not None:
        raise StepSkippedError(f"no picture can be taken here: {ctx.capture_problem}")
    record = ctx.stack.record
    if record is None or not record.rviz:
        raise StepSkippedError("the robot stack was already running, without RViz")
    path = ctx.options.out / CAPTURE_FILE
    ctx.stack.capture(path)
    data = path.read_bytes()
    rec.require("the file is a PNG", data.startswith(b"\x89PNG\r\n\x1a\n"), f"{len(data)} bytes")
    width, height = (int.from_bytes(data[at : at + 4], "big") for at in (16, 20))
    rec.number("width", width, "px")
    rec.number("height", height, "px")
    rec.reference("sha256", hashlib.sha256(data).hexdigest())
    ctx.files[CAPTURE_FILE] = CAPTURE_FILE
    return f"{CAPTURE_FILE}, {width} x {height} pixels"


# --------------------------------------------------------------------------------------
# Persistence and report
# --------------------------------------------------------------------------------------

_LINEAGE_KINDS: Final = {
    "point_registrations": "point_registration",
    "image_registrations": "image_registration",
    "robot_plans": "robot_plan",
    "volumes": "volume",
}


def _stored_state(ctx: DemoContext) -> dict[str, Any]:
    """What must be the same after a restart: every object, its revision and lineage."""
    detail = ctx.api.get(ctx.project_path(), include_manifest="true")
    manifest = detail["manifest"]
    keys = [
        f"{kind}:{name}"
        for collection, kind in _LINEAGE_KINDS.items()
        for name in sorted(manifest[collection])
    ]
    return {
        "collection_revisions": detail["collection_revisions"],
        "object_revisions": detail["object_revisions"],
        "invalidations": detail["invalidations"],
        "objects": {
            name: manifest[name]
            for name in ("fiducials", "targets", "transforms", "artifacts", *_LINEAGE_KINDS)
        },
        "lineage": {key: ctx.api.get(ctx.project_path("/lineage"), key=key) for key in keys},
    }


def reopen_project(ctx: DemoContext, rec: StepRecorder) -> str:
    """Save, stop the service, start it again and compare everything that was stored.

    Tracking still runs when the service is stopped, so the restarted one could resume it.
    """
    saved = ctx.api.post(ctx.project_path("/save"))
    rec.number("save_time", saved["duration_s"], "s")
    before = _stored_state(ctx)
    joints, sequence = ctx.joints(), ctx.robot.state().latest_event_seq
    if ctx.service.started_here:
        code = ctx.service.stop()
        rec.require("the service stopped cleanly", code == 0, f"exit code {code}")
        ctx.service.start(
            port=ctx.service.port,
            data_roots=[ctx.options.data_dir],
            bridge_url=ctx.robot.base_url,
        )
        ctx.connect()
        _check_reopened(ctx, rec, before, joints, sequence)
        rec.reference("restarted", "the service of this run")
    else:
        _check_copy(ctx, rec, before, joints, sequence)
        rec.reference("restarted", "a second service, with a copy of the project")
    numbers = rec.result.numbers
    return (
        f"{int(numbers['objects'].value)} objects and {int(numbers['lineages'].value)} lineages "
        f"unchanged, {int(numbers['artifacts'].value)} files intact, no motion resumed"
    )


def _check_copy(
    ctx: DemoContext, rec: StepRecorder, before: dict[str, Any], joints: Any, sequence: int
) -> None:
    """Reopen a copy in a second service: the running one is not this run's to stop."""
    first_service, first_client = ctx.service, ctx.client
    with tempfile.TemporaryDirectory(prefix="cortexnav-demo-") as folder:
        assert ctx.project_dir is not None
        copy = Path(folder) / "project"
        shutil.copytree(ctx.project_dir, copy)
        home = Path(folder) / "home"
        home.mkdir()
        ctx.service, ctx.client = ServiceProcess(home, ctx.guard), None
        try:
            ctx.service.start(
                port=0, data_roots=[ctx.options.data_dir, copy], bridge_url=ctx.robot.base_url
            )
            ctx.connect()
            _check_reopened(ctx, rec, before, joints, sequence, path=copy)
        finally:
            try:
                if ctx.client is not None:
                    ctx.client.close()
                if ctx.service.started_here:
                    ctx.service.stop()
            finally:
                ctx.service, ctx.client = first_service, first_client


def _check_reopened(
    ctx: DemoContext,
    rec: StepRecorder,
    before: dict[str, Any],
    joints: dict[str, float],
    sequence: int,
    *,
    path: Path | None = None,
) -> None:
    """Open the project in the restarted service and compare it with what was stored."""
    opened = ctx.api.post("/projects/open", {"path": str(path or ctx.project_dir)})
    rec.require("the same project opened", opened["id"] == ctx.project_id, opened["id"])
    integrity = ctx.api.get(ctx.project_path("/integrity"), mode="hash")
    rec.require(
        "every file has its recorded hash",
        not integrity["issues"],
        f"{len(integrity['issues'])} problems in {integrity['artifact_count']} files",
    )
    rec.number("artifacts", integrity["artifact_count"], "count")
    after = _stored_state(ctx)
    changed = [name for name, value in before.items() if after[name] != value]
    rec.require(
        "stored results and lineage are unchanged",
        not changed,
        f"changed: {', '.join(changed)}" if changed else "all equal",
    )
    rec.number("objects", len(after["object_revisions"]), "count")
    rec.number("lineages", len(after["lineage"]), "count")
    tracking = ctx.tracking()
    rec.fact("tracking_after_restart", tracking["state"])
    rec.require("tracking was not resumed", not tracking["usable"], tracking["state"])
    time.sleep(_NO_RESUME_S)
    starts = ctx.execution_starts_after(sequence)
    rec.number("motions_started", starts, "count", "exact")
    rec.require("no motion was resumed", starts == 0, f"{starts} started")
    rec.at_most(
        "joint_change",
        joint_change(joints, ctx.joints()),
        ctx.manifest.limits.at_rest_joint_change_rad,
        "rad",
        "computed_rad",
    )


def make_report(ctx: DemoContext, rec: StepRecorder) -> str:
    """Render the project's report and check its files against their hashes."""
    job = ctx.api.post(ctx.project_path("/reports"), {"report_id": _REPORT_ID})
    ctx.api.wait_for_job(job, timeout_s=REGISTRATION_TIMEOUT_S)
    view = ctx.api.get(ctx.project_path(f"/reports/{_REPORT_ID}"))
    rec.require(
        "the report is current", view["current"], ", ".join(view["changed_inputs"]) or "yes"
    )
    for role, link in sorted(view["artifacts"].items()):
        path = Path(link["path"])
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"
        rec.require(
            f"{role} file is intact", digest == link["artifact"]["sha256"], f"SHA-256 {digest[:12]}"
        )
    page = Path(view["artifacts"]["html"]["path"]).read_text(encoding="utf-8")
    named = [
        ctx.manifest.point_registration.registration_id,
        ctx.manifest.image_registration.registration_id,
    ]
    rec.require("the report names both registrations", all(n in page for n in named), str(named))
    rec.fact("files", sorted(view["artifacts"]))
    rec.reference("summary", view["report"]["summary"])
    rec.reference("html_file", view["artifacts"]["html"]["artifact"]["relative_path"])
    rec.number("html_size", len(page.encode("utf-8")), "byte")
    return f"report with {len(view['artifacts'])} files, {len(page) / 1024:.0f} KiB page"
