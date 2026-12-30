"""Robot scenarios through the real service, bridge, MoveIt and mock hardware.

The project uses the default workcell with its default validity policy, on a processor that
is shared with everything else the machine does. Four kinds of scenario run:

* reachable targets, several rounds. The reached pose is computed from the joints the robot
  reports with the benchmarks' own forward kinematics
  (:class:`~benchmarks.live.kinematics.PointerChain`) and compared with the standoff pose of
  the stored plan;
* unreachable and invalid requests, with the error code each must end with;
* stops during a slow motion;
* a change of one input between planning and execution.

For everything that must not move the robot, the joints are read before and after and the
bridge's own event log is searched for a started motion. A plan or motion that ends for old
tracking data may be tried again up to the declared limit; the row counts the attempts and
gives the reason of each.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

from benchmarks.context import SuiteContext, SuiteOutput
from benchmarks.live.bench import LiveBench, as_matrix, largest_change, load_average
from benchmarks.live.kinematics import endpoint_error, ray_distance
from benchmarks.live.project import (
    LiveProject,
    Motion,
    MotionEndedError,
    altered_tracking_manifest,
    altered_workcell,
    attempt,
)
from benchmarks.manifest import Box, InvalidationCase, Reach, Refusal, Robot
from benchmarks.metrics import Array
from benchmarks.shared import phantom_dataset
from mri_robot_core.errors import CortexNavError
from mri_robot_core.reporting import ROBOT_FILE, RobotRow

__all__ = ["AT_REST_RAD", "FAR_OBSTACLE", "run"]

AT_REST_RAD: Final = 1e-6
"""A joint that changed by less than this between two readings stood still."""
FAR_OBSTACLE: Final = Box(id="far_box", size_m=(0.1, 0.1, 0.1), center_m=(-0.6, -0.6, 0.05))
"""An obstacle behind the robot, away from every declared path."""

_TARGET_SHIFT_M: Final = (0.0, 0.001, 0.0)
_FIDUCIAL_SHIFT_M: Final = 0.0005
_CAMERA_SHIFT_M: Final = 0.004
_PHANTOM_PUSH_M: Final = (0.0, 0.006, 0.0)


@dataclass(frozen=True)
class _Suite:
    """What every part of the suite uses."""

    bench: LiveBench
    dataset: Path
    settings: Robot
    reach: Callable[[str], Reach]
    log: Callable[[str], None]

    def project(self, name: str) -> LiveProject:
        """A registered project with the default setup."""
        project = LiveProject.create(self.bench, self.dataset, name)
        project.setup()
        return project


def _outcome(error: CortexNavError) -> str:
    """The outcome of a request that ended with an error, in the words of the table."""
    if isinstance(error, MotionEndedError):
        return str(error.view["plan"]["state"]).lower()
    return "refused"


def _explain(error: CortexNavError) -> str:
    """The message of a refusal, with every reason when it had more than one."""
    codes = [reason.get("code") for reason in error.details.get("reasons") or ()]
    if len(codes) < 2:
        return error.message
    return f"{error.message} All reasons: {', '.join(map(str, codes))}."


def _execution_columns(view: Mapping[str, Any]) -> dict[str, Any]:
    """The cells that come from the stored execution of a plan."""
    execution = view["execution"] or {}
    return {
        "planning_time_s": view["plan"]["planning_time_s"],
        "execution_duration_s": execution.get("execution_duration_s"),
        "max_tick_gap_s": execution.get("max_tick_gap_s"),
        "ticks": execution.get("ticks"),
    }


# --------------------------------------------------------------------------------------
# Reachable targets
# --------------------------------------------------------------------------------------


def _endpoint_columns(
    project: LiveProject, reach: Reach, view: Mapping[str, Any], tip: Array
) -> dict[str, Any]:
    """Errors of the reached pose against the stored approach and against the design."""
    approach = view["plan"]["approach_pose"]
    position, angle = endpoint_error(tip, as_matrix(approach["tcp_pose"]["matrix"]))
    return {
        "endpoint_position_error_m": position,
        "endpoint_orientation_error_rad": angle,
        "pointing_error_m": ray_distance(tip, np.array(approach["target_position_m"])),
        "design_target_error_m": ray_distance(tip, project.design_target_m(reach.target_id)),
    }


def _reachable_row(
    suite: _Suite, project: LiveProject, reach: Reach, repetition: int, first: dict[str, Array]
) -> RobotRow:
    bench, settings = suite.bench, suite.settings
    cursor = bench.robot.state().latest_event_seq
    project.place_phantom(reach.phantom)
    tried = attempt(
        lambda: project.move(reach, settings.normal, settings.age_poll_interval_s),
        limit=bench.settings.attempts,
        between=project.wait_tracking,
    )
    columns: dict[str, Any] = {"observed_outcome": "succeeded"}
    if tried.error is not None:
        columns = {
            "observed_outcome": _outcome(tried.error),
            "error_code": tried.error.code.value,
        }
        if isinstance(tried.error, MotionEndedError):
            columns |= _execution_columns(tried.error.view)
    else:
        motion: Motion = tried.result
        tip = bench.tip()
        reference = first.setdefault(reach.id, tip)
        columns |= _execution_columns(motion.view) | motion.ages
        columns |= _endpoint_columns(project, reach, motion.view, tip)
        columns["repeat_distance_m"] = float(np.linalg.norm(tip[:3, 3] - reference[:3, 3]))
    detail = " ".join(
        text for text in (tried.error.message if tried.error else "", tried.note()) if text
    )
    return RobotRow(
        scenario_id=f"{reach.id}#{repetition}",
        case_id=reach.id,
        repetition=repetition,
        category="reachable",
        expected_outcome="succeeded",
        attempts=tried.attempts,
        joint_change_rad=bench.rest_change(settings.rest_observation_s),
        motions_started=bench.motions_started(cursor),
        load_average_1m=load_average(),
        detail=detail,
        **columns,
    )


def _reachable(suite: _Suite) -> list[RobotRow]:
    project = suite.project("Reachable targets")
    for reach in suite.settings.reachable:
        project.add_target(reach.target_id)
    project.start_tracking(suite.settings.reachable[0].phantom)
    rows = []
    first: dict[str, Array] = {}
    for repetition in range(1, suite.settings.repetitions + 1):
        for reach in suite.settings.reachable:
            rows.append(_reachable_row(suite, project, reach, repetition, first))
            suite.log(f"robot: {rows[-1].scenario_id}: {rows[-1].observed_outcome}")
    project.close()
    return rows


# --------------------------------------------------------------------------------------
# Unreachable and invalid requests
# --------------------------------------------------------------------------------------


def _prepare_refusal(suite: _Suite, case: Refusal) -> tuple[LiveProject, str]:
    """A project in which the request of the case can be made; returns it and the target."""
    project = suite.project(case.id)
    if case.obstacle is not None:
        suite.bench.fresh_robot(project.id)
        manifest = altered_workcell(suite.bench.data / f"{case.id}.json", case.obstacle)
        project.setup(workcell_path=manifest)
    if case.target_id is not None:
        target = project.add_target(case.target_id)
    else:
        assert case.target_position_phantom_m is not None  # The manifest checks this.
        target = project.add_target_at("T-declared", case.target_position_phantom_m)
    if case.expected_code == "TRACKING_UNAVAILABLE":
        project.start_tracking(case.phantom, wait=False)
        project.wait_frame()
    else:
        project.start_tracking(case.phantom)
    return project, target


def _refused_row(suite: _Suite, case: Refusal) -> RobotRow:
    bench, settings = suite.bench, suite.settings
    project, target = _prepare_refusal(suite, case)
    cursor, before = bench.robot.state().latest_event_seq, bench.joints()

    def request() -> str:
        job, plan_id = project.request_plan(
            target,
            settings.normal,
            approach_direction=case.approach_direction,
            standoff_m=case.standoff_m,
        )
        project.require(job)
        return plan_id

    tried = attempt(
        request,
        limit=bench.settings.attempts,
        between=project.wait_tracking,
        expected=case.expected_code,
    )
    bench.rest_change(settings.rest_observation_s)
    row = RobotRow(
        scenario_id=case.id,
        case_id=case.id,
        category=case.category,
        expected_outcome="refused",
        expected_error_code=case.expected_code,
        observed_outcome="planned" if tried.error is None else _outcome(tried.error),
        error_code="" if tried.error is None else tried.error.code.value,
        attempts=tried.attempts,
        joint_change_rad=largest_change(before, bench.joints()),
        motions_started=bench.motions_started(cursor),
        load_average_1m=load_average(),
        detail=" ".join(
            text
            for text in ("" if tried.error is None else _explain(tried.error), tried.note())
            if text
        ),
    )
    project.close()
    suite.log(f"robot: {case.id}: {row.observed_outcome} {row.error_code}")
    return row


# --------------------------------------------------------------------------------------
# Stops
# --------------------------------------------------------------------------------------


def _stop_once(suite: _Suite, project: LiveProject, start: Reach, towards: Reach) -> Motion:
    """Go to the start, set out for the other target and stop on the way."""
    settings = suite.settings
    project.place_phantom(start.phantom)
    project.move(start, settings.normal, settings.age_poll_interval_s)
    project.place_phantom(towards.phantom)
    view, _ = project.start_moving(towards, settings.slow, settings.stop.after_joint_travel_rad)
    project.post("/robot/stop", {"reason": "The benchmark stops the robot during a motion."})
    return Motion(project.wait_plan(view["plan"]["id"], "SUCCEEDED", "STOPPED", "ABORTED"))


def _stops(suite: _Suite) -> list[RobotRow]:
    bench, settings = suite.bench, suite.settings
    start, towards = suite.reach(settings.stop.start), suite.reach(settings.stop.towards)
    project = suite.project("Stops during motion")
    for reach in (start, towards):
        project.add_target(reach.target_id)
    project.start_tracking(start.phantom)
    rows = []
    for repetition in range(1, settings.stop.repetitions + 1):
        cursor = bench.robot.state().latest_event_seq
        tried = attempt(
            lambda: _stop_once(suite, project, start, towards),
            limit=bench.settings.attempts,
            between=project.wait_tracking,
        )
        columns: dict[str, Any] = {}
        detail = tried.note()
        if tried.error is not None:
            outcome = _outcome(tried.error)
            # Stopped, but not by the request: the time of a stop was not measured.
            columns["observed_outcome"] = "not_requested" if outcome == "stopped" else outcome
            columns["error_code"] = tried.error.code.value
            detail = f"{tried.error.message} {detail}".strip()
        else:
            view = tried.result.view
            times = view["execution"]["stop"]
            columns = _execution_columns(view)
            columns["observed_outcome"] = view["plan"]["state"].lower()
            if times is not None and times["cause"]["kind"] == "user_request":
                columns["stop_request_to_acknowledge_s"] = times["request_to_acknowledge_s"]
                columns["stop_request_to_rest_s"] = times["request_to_rest_s"]
            elif times is not None:
                columns["observed_outcome"] = "not_requested"
                detail = f"Stopped for {times['cause']['kind']} instead. {detail}".strip()
        rows.append(
            RobotRow(
                scenario_id=f"stop-during-motion#{repetition}",
                case_id="stop-during-motion",
                repetition=repetition,
                category="stop",
                expected_outcome="stopped",
                attempts=tried.attempts,
                joint_change_rad=bench.rest_change(settings.rest_observation_s),
                motions_started=bench.motions_started(cursor),
                load_average_1m=load_average(),
                detail=detail,
                **columns,
            )
        )
        suite.log(f"robot: {rows[-1].scenario_id}: {rows[-1].observed_outcome}")
    project.close()
    return rows


# --------------------------------------------------------------------------------------
# Changes between planning and execution
# --------------------------------------------------------------------------------------


def _shift_camera(calibration: dict[str, Any]) -> None:
    calibration["T_base_link_from_camera"]["matrix"][0][3] += _CAMERA_SHIFT_M
    calibration["T_base_link_from_camera"]["version"] += 1
    calibration["camera"]["version"] += 1


def _change(suite: _Suite, project: LiveProject, change: str, target_id: str) -> None:
    """Make one declared change. Tracking is usable again afterwards unless it is the change."""
    data = suite.bench.data
    if change == "target":
        project.move_target(target_id, _TARGET_SHIFT_M)
    elif change == "registration":
        pairs = project.annotated_pairs()
        pairs[0]["image_point"]["position_m"][0] += _FIDUCIAL_SHIFT_M
        project.put_pairs(pairs)
    elif change == "calibration":
        manifest = altered_tracking_manifest(
            data / "other_calibration.json", _shift_camera, refresh_checksum=True
        )
        project.setup(tracking_manifest_path=manifest)
        project.start_tracking()
    elif change == "scene":
        project.setup(workcell_path=altered_workcell(data / "other_scene.json", FAR_OBSTACLE))
        project.start_tracking()
    elif change == "phantom_pose":
        project.push_phantom(_PHANTOM_PUSH_M)
        project.wait_tracking()
    else:
        project.post("/tracking/stop")
        project.wait_unusable("TRACKING_STALE")


def _invalidation_row(suite: _Suite, case: InvalidationCase) -> RobotRow:
    bench, settings = suite.bench, suite.settings
    reach = suite.reach(settings.invalidation_target)
    project = suite.project(f"Changed {case.change}")
    project.add_target(reach.target_id)
    project.start_tracking(reach.phantom)
    base = {
        "scenario_id": f"changed-{case.change.replace('_', '-')}",
        "case_id": f"changed-{case.change.replace('_', '-')}",
        "category": "invalidation",
        "expected_outcome": "refused",
        "expected_error_code": case.expected_code,
    }
    planned = project.ready_plan(reach, settings.normal)
    if planned.error is not None:
        return RobotRow(
            **base,
            observed_outcome="not_planned",
            error_code=planned.error.code.value,
            attempts=planned.attempts,
            invalidation_outcome="not_tested",
            load_average_1m=load_average(),
            detail=f"No plan to invalidate: {planned.error.message} {planned.note()}".strip(),
        )
    plan = planned.result["plan"]
    _change(suite, project, case.change, reach.target_id)
    cursor, before = bench.robot.state().latest_event_seq, bench.joints()
    tried = attempt(
        lambda: project.execute(plan["id"]),
        limit=bench.settings.attempts,
        between=project.wait_tracking,
        expected=case.expected_code,
    )
    if tried.error is None:
        project.wait_plan(plan["id"], "SUCCEEDED", "STOPPED", "ABORTED")
    bench.rest_change(settings.rest_observation_s)
    started = bench.motions_started(cursor)
    change = largest_change(before, bench.joints())
    prevented = tried.error is not None and started == 0 and change <= AT_REST_RAD
    row = RobotRow(
        **base,
        observed_outcome="refused" if tried.error is not None else "executed",
        error_code="" if tried.error is None else tried.error.code.value,
        planning_time_s=plan["planning_time_s"],
        attempts=planned.attempts + tried.attempts - 1,
        invalidation_outcome="execution_prevented" if prevented else "stale_plan_executed",
        joint_change_rad=change,
        motions_started=started,
        load_average_1m=load_average(),
        detail=" ".join(
            text
            for text in (
                "" if tried.error is None else _explain(tried.error),
                planned.note(),
                tried.note(),
            )
            if text
        ),
    )
    project.close()
    suite.log(f"robot: {row.scenario_id}: {row.observed_outcome} {row.error_code}")
    return row


# --------------------------------------------------------------------------------------
# The suite
# --------------------------------------------------------------------------------------


def unmet(rows: list[RobotRow]) -> tuple[str, ...]:
    """What did not end as declared: outcome, error code, or a robot that moved."""
    found = []
    for row in rows:
        if row.observed_outcome != row.expected_outcome:
            found.append(
                f"{row.scenario_id}: expected {row.expected_outcome}, observed "
                f"{row.observed_outcome}"
            )
        elif row.expected_error_code and row.error_code != row.expected_error_code:
            found.append(
                f"{row.scenario_id}: expected {row.expected_error_code}, observed {row.error_code}"
            )
        elif row.joint_change_rad is not None and row.joint_change_rad > AT_REST_RAD:
            found.append(
                f"{row.scenario_id}: a joint changed by {row.joint_change_rad:.2e} rad while the "
                "robot had to stand still"
            )
        elif row.expected_outcome == "refused" and row.motions_started:
            found.append(f"{row.scenario_id}: {row.motions_started} motions were started")
    return tuple(found)


def run(context: SuiteContext) -> SuiteOutput:
    """Run every declared robot scenario on processes of its own."""
    settings = context.manifest.robot
    dataset = phantom_dataset(context)
    with LiveBench(context, "robot") as bench:
        suite = _Suite(bench, dataset, settings, context.manifest.reach, context.log)
        rows = _reachable(suite)
        rows += [_refused_row(suite, case) for case in settings.refused]
        rows += _stops(suite)
        rows += [_invalidation_row(suite, case) for case in settings.invalidation]
    repeated = [row.scenario_id for row in rows if row.attempts > 1]
    return SuiteOutput(
        tables={ROBOT_FILE: rows},
        cases={
            "reachable scenarios": len(settings.reachable),
            "reachable runs": len(settings.reachable) * settings.repetitions,
            "unreachable or invalid requests": len(settings.refused),
            "stops": settings.stop.repetitions,
            "changes after planning": len(settings.invalidation),
        },
        notes=(
            context.manifest.live_stack.policy,
            "Endpoint and pointing errors come from forward kinematics of the reported joints, "
            "computed by the benchmarks from the robot description whose hash the running "
            "bridge reports.",
            "The stored execution holds the monitor's tick gaps. It does not hold tracking "
            f"ages; those were read over HTTP every {1000 * settings.age_poll_interval_s:g} ms "
            "while the robot moved.",
            "Rows that took more than one attempt: " + (", ".join(repeated) or "none") + ".",
        ),
        unmet=unmet(rows),
    )
