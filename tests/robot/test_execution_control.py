"""Stopping, stale plans, unknown plans and concurrent execution requests."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from robot_support import (
    Matrix,
    RobotClient,
    max_joint_difference,
    mono_raw_ns,
    pointing_pose,
    seconds_since,
    standoff_pose,
    workcell_scene,
)

pytestmark = pytest.mark.robot

DOWN = (0.0, 0.0, -1.0)
TARGET_IN_PHANTOM_M = (0.012, -0.018, 0.021)
#: A pose on the far side of the workcell, a long way from the phantom.
FAR_POSE = pointing_pose((-0.25, 0.50, 0.42), DOWN)
SLOW = {"velocity_scaling": 0.05, "acceleration_scaling": 0.05}


def above_phantom(T_base_from_phantom: Matrix) -> Matrix:
    return standoff_pose(T_base_from_phantom, TARGET_IN_PHANTOM_M, (0.0, 0.0, 1.0))


def start_long_motion(
    client: RobotClient, T_base_from_phantom: Matrix
) -> tuple[dict[str, Any], int]:
    """Go above the phantom, then start a slow motion to the far pose.

    Returns the plan document and the event cursor from just before execution started.
    """
    client.move_to(above_phantom(T_base_from_phantom))
    planned = client.plan(FAR_POSE, **SLOW)
    assert planned.status == 200, planned.body
    assert planned.body["trajectory"]["duration_s"] > 8.0
    cursor = client.latest_event_seq()
    started = client.execute(planned.body["plan_id"])
    assert started.status == 202, started.body
    assert started.body["state"] == "EXECUTING"
    return planned.body, cursor


def stop_and_wait(client: RobotClient, plan_id: str, cursor: int) -> None:
    client.stop("test cleanup")
    client.wait_execution_finished(plan_id, cursor, 30.0)


def test_stop_during_a_long_motion(
    idle_robot: RobotClient,
    phantom_scene: str,
    T_base_from_phantom: Matrix,
    record_result: Callable[..., None],
) -> None:
    client = idle_robot
    plan, cursor = start_long_motion(client, T_base_from_phantom)
    plan_id = plan["plan_id"]
    trajectory_duration = plan["trajectory"]["duration_s"]

    # Let it move for a while, and see that it is moving.
    time.sleep(1.5)
    moving_a = client.state()
    time.sleep(0.2)
    moving_b = client.state()
    assert moving_b["execution"]["state"] == "EXECUTING"
    assert moving_b["execution"]["active_plan_id"] == plan_id
    assert max_joint_difference(moving_a, moving_b) > 1.0e-4

    request_ns = mono_raw_ns()
    stopped = client.stop("operator pressed stop")
    reply_ns = mono_raw_ns()

    assert stopped.status == 202, stopped.body
    assert stopped.body["accepted"] is True
    assert stopped.body["state"] == "STOPPING"
    assert stopped.body["active_plan_id"] == plan_id
    # CLOCK_MONOTONIC_RAW is system-wide, so the bridge's stamp lies between ours.
    assert request_ns <= stopped.body["stop_requested_mono_raw_ns"] <= reply_ns

    finished, events = client.wait_execution_finished(plan_id, cursor, 30.0)
    observed_s = seconds_since(request_ns)
    assert finished["state"] == "STOPPED"

    # STOPPING comes first; STOPPED only after the execution action acknowledged the end.
    kinds = [(e["type"], e["state"]) for e in events if e["plan_id"] == plan_id]
    order = [
        ("STATE_CHANGED", "EXECUTING"),
        ("STATE_CHANGED", "STOPPING"),
        ("STOP_REQUESTED", "STOPPING"),
        ("STOP_ACKNOWLEDGED", "STOPPING"),
        ("STATE_CHANGED", "STOPPED"),
        ("EXECUTION_FINISHED", "STOPPED"),
    ]
    positions = [kinds.index(item) for item in order]
    assert positions == sorted(positions), kinds
    assert ("STATE_CHANGED", "SUCCEEDED") not in kinds

    state = client.state()
    execution = state["execution"]
    assert execution["state"] == "STOPPED"
    assert execution["active_plan_id"] is None
    timing = execution["timing"]
    assert timing["stop_requested"] is True
    assert timing["stop_requested_mono_raw_ns"] == stopped.body["stop_requested_mono_raw_ns"]
    assert timing["stop_acknowledged_mono_raw_ns"] > timing["stop_requested_mono_raw_ns"]
    latency = timing["stop_latency_s"]
    assert latency == pytest.approx(
        (timing["stop_acknowledged_mono_raw_ns"] - timing["stop_requested_mono_raw_ns"]) * 1e-9
    )
    assert 0.0 < latency < 2.0
    # STOPPED is reported only once the joint states showed the robot at rest.
    assert timing["motion_ceased_mono_raw_ns"] >= timing["stop_acknowledged_mono_raw_ns"]
    assert latency <= timing["stop_to_rest_s"] < 2.5
    # It ran for about as long as we let it, far short of the whole trajectory.
    assert timing["duration_s"] < 0.5 * trajectory_duration

    # The joints have stopped, and they stopped before the end of the trajectory.
    time.sleep(0.3)
    later = client.state()
    assert max_joint_difference(state, later) <= 1.0e-6
    assert np.allclose(later["joint_velocities"], 0.0, atol=1e-6)
    goal = np.asarray(plan["trajectory"]["points"][-1]["positions"])
    assert float(np.abs(goal - np.asarray(later["joint_positions"])).max()) > 0.2
    start = np.asarray(plan["trajectory"]["points"][0]["positions"])
    assert float(np.abs(start - np.asarray(later["joint_positions"])).max()) > 1.0e-3

    # A second stop has nothing to stop, and says so.
    again = client.stop("second press")
    assert again.status == 200
    assert again.body["accepted"] is False
    assert again.body["state"] == "STOPPED"

    # The stopped plan cannot be resumed; a new plan from the stopped state works.
    resumed = client.execute(plan_id)
    assert resumed.status == 409
    assert resumed.error_code == "PLAN_INVALIDATED"
    replanned = client.plan(above_phantom(T_base_from_phantom))
    assert replanned.status == 200, replanned.body

    record_result(
        "stop 1.7 s into a slow motion",
        plan_outcome="SUCCESS",
        final_state="STOPPED",
        trajectory_duration_s=trajectory_duration,
        execution_duration_s=timing["duration_s"],
        stop_latency_s=latency,
        stop_to_rest_s=timing["stop_to_rest_s"],
        stop_observed_s=observed_s,
        robot_moved=True,
    )


def test_plan_is_invalidated_when_the_scene_revision_changes(
    idle_robot: RobotClient,
    phantom_scene: str,
    new_revision: Callable[[str], str],
    T_base_from_phantom: Matrix,
    record_result: Callable[..., None],
) -> None:
    client = idle_robot
    target = above_phantom(T_base_from_phantom)
    target[2, 3] += 0.05
    planned = client.plan(target, scene_revision=phantom_scene)
    assert planned.status == 200, planned.body
    plan_id = planned.body["plan_id"]
    before = client.state()

    # Same objects, new revision: the plan was made for a scene that is no longer in force.
    newer = new_revision("changed")
    changed = client.put_scene(workcell_scene(newer, T_base_from_phantom))
    assert changed.status == 200
    assert plan_id in changed.body["invalidated_plan_ids"]

    refused = client.execute(plan_id)

    assert refused.status == 409, refused.body
    assert refused.error_code == "PLAN_INVALIDATED"
    assert refused.body["error"]["affected"] == "plan_id"
    assert refused.body["error"]["recoverable"] is True
    time.sleep(0.3)
    assert max_joint_difference(before, client.state()) == 0.0

    # Planning against the old revision is refused as well.
    stale = client.plan(target, scene_revision=phantom_scene)
    assert stale.status == 409
    assert stale.error_code == "SCENE_REVISION_MISMATCH"
    record_result("scene revision changed", error_code=refused.error_code, robot_moved=False)


def test_plan_is_invalidated_when_the_robot_has_moved(
    idle_robot: RobotClient,
    phantom_scene: str,
    T_base_from_phantom: Matrix,
    record_result: Callable[..., None],
) -> None:
    client = idle_robot
    first_target = above_phantom(T_base_from_phantom)
    client.move_to(first_target)
    second_target = first_target.copy()
    second_target[:3, 3] += [0.03, -0.04, 0.06]
    third_target = first_target.copy()
    third_target[:3, 3] += [-0.02, 0.05, 0.03]

    waiting = client.plan(second_target)
    assert waiting.status == 200, waiting.body
    client.move_to(third_target)
    before = client.state()

    refused = client.execute(waiting.body["plan_id"])

    assert refused.status == 409, refused.body
    assert refused.error_code == "PLAN_INVALIDATED"
    assert "start state" in refused.body["error"]["message"]
    time.sleep(0.3)
    after = client.state()
    assert max_joint_difference(before, after) == 0.0
    assert after["execution"]["state"] == "SUCCEEDED"
    record_result("robot moved since planning", error_code=refused.error_code, robot_moved=False)


def test_unknown_plan_id_fails_cleanly(
    idle_robot: RobotClient, record_result: Callable[..., None]
) -> None:
    client = idle_robot
    before = client.state()

    reply = client.execute("plan-that-was-never-made")

    assert reply.status == 404
    assert reply.error_code == "PLAN_NOT_FOUND"
    assert reply.body["error"]["affected"] == "plan_id"
    malformed = client.execute("not%20an%20id")
    assert malformed.status == 400
    assert malformed.error_code == "INVALID_INPUT"
    after = client.state()
    assert max_joint_difference(before, after) == 0.0
    assert after["execution"]["state"] == before["execution"]["state"]
    record_result("unknown plan id", error_code=reply.error_code, robot_moved=False)


def test_requests_during_an_execution_are_refused(
    idle_robot: RobotClient,
    phantom_scene: str,
    new_revision: Callable[[str], str],
    T_base_from_phantom: Matrix,
    record_result: Callable[..., None],
) -> None:
    client = idle_robot
    plan, cursor = start_long_motion(client, T_base_from_phantom)
    plan_id = plan["plan_id"]
    try:
        second = client.execute(plan_id)
        assert second.status == 409, second.body
        assert second.error_code == "ROBOT_BUSY"

        planning = client.plan(above_phantom(T_base_from_phantom))
        assert planning.status == 409
        assert planning.error_code == "ROBOT_BUSY"

        scene = client.put_scene(workcell_scene(new_revision("busy"), T_base_from_phantom))
        assert scene.status == 409
        assert scene.error_code == "ROBOT_BUSY"

        # The first execution is untouched by the refusals.
        state = client.state()
        assert state["execution"]["state"] == "EXECUTING"
        assert state["execution"]["active_plan_id"] == plan_id
        assert state["scene_revision"] == phantom_scene
    finally:
        stop_and_wait(client, plan_id, cursor)
    record_result("second execute, plan and scene while executing", error_code="ROBOT_BUSY")
