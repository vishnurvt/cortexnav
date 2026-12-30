"""Goals that must be refused: unreachable, in collision, blocked, or not a pose at all.

Each one must come back as a structured failure. The robot must not move, no plan may be
stored, and nothing may be reported as succeeded.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from robot_support import (
    BASE_FRAME,
    PARK_POSE,
    PHANTOM_ORIGIN_M,
    TIP_FRAME,
    Matrix,
    Reply,
    RobotClient,
    max_joint_difference,
    pointing_pose,
    standoff_pose,
    transform_json,
    translation,
    workcell_scene,
)

pytestmark = pytest.mark.robot

DOWN = (0.0, 0.0, -1.0)
TARGET_IN_PHANTOM_M = (0.012, -0.018, 0.021)
MOTION_EVENTS = {"PLAN_CREATED", "EXECUTION_STARTED", "EXECUTION_FINISHED"}


def assert_structured_error(reply: Reply, status: int, code: str) -> dict[str, Any]:
    """The reply is the error envelope with every field filled in."""
    assert reply.status == status, reply.body
    error = reply.body["error"]
    assert error["code"] == code
    assert isinstance(error["message"], str)
    assert len(error["message"]) > 20
    assert isinstance(error["affected"], str)
    assert error["affected"]
    assert isinstance(error["recoverable"], bool)
    assert isinstance(error["action"], str)
    assert error["action"]
    return error


def assert_nothing_happened(
    client: RobotClient, before: dict[str, Any], cursor: int, reply: Reply
) -> None:
    """The robot did not move, no plan was stored and nothing is reported as succeeded."""
    after = client.state()
    assert max_joint_difference(before, after) == 0.0
    assert after["stored_plan_ids"] == before["stored_plan_ids"]
    assert after["execution"]["state"] not in ("EXECUTING", "STOPPING", "PLANNING")
    assert after["execution"]["last_plan_id"] == before["execution"]["last_plan_id"]
    if reply.status == 422:
        assert after["execution"]["last_error_code"] == "TARGET_UNREACHABLE"
        assert after["execution"]["last_message"] == reply.body["error"]["message"]
    if "outcome" in reply.body:
        assert reply.body["outcome"]["success"] is False
    assert "trajectory" not in reply.body
    events = client.events(cursor)["events"]
    assert not MOTION_EVENTS & {event["type"] for event in events}
    assert not [e for e in events if e["type"] == "STATE_CHANGED" and e["state"] == "SUCCEEDED"]
    plan_id = reply.body.get("plan_id")
    if plan_id:
        refused = client.execute(plan_id)
        assert refused.status == 404
        assert refused.error_code == "PLAN_NOT_FOUND"
        assert max_joint_difference(before, client.state()) == 0.0


def assert_planning_failure(reply: Reply) -> dict[str, Any]:
    """A genuine MoveIt planning failure: its error code by name, and an explanation."""
    error = assert_structured_error(reply, 422, "TARGET_UNREACHABLE")
    assert error["affected"] == "target"
    outcome = reply.body["outcome"]
    assert outcome["success"] is False
    assert outcome["failure_stage"] == "planning"
    assert outcome["moveit_error_code"] not in (None, "", "SUCCESS")
    assert outcome["moveit_error_value"] < 0
    assert outcome["diagnostics"]
    return outcome


def record_refusal(record: Callable[..., None], scenario: str, reply: Reply) -> None:
    outcome = reply.body.get("outcome", {})
    timing = reply.body.get("timing", {})
    record(
        scenario,
        plan_outcome="REFUSED",
        error_code=reply.error_code,
        moveit_error_code=outcome.get("moveit_error_code"),
        goal_strategy=outcome.get("goal_strategy"),
        planning_duration_s=timing.get("planning_duration_s"),
        moveit_planning_time_s=timing.get("moveit_planning_time_s"),
        robot_moved=False,
    )


def test_goal_beyond_reach_is_refused(
    idle_robot: RobotClient, phantom_scene: str, record_result: Callable[..., None]
) -> None:
    client = idle_robot
    before = client.state()
    cursor = client.latest_event_seq()
    target = pointing_pose((1.25, 0.35, 0.40), DOWN)

    reply = client.plan(target)

    outcome = assert_planning_failure(reply)
    assert "reach" in reply.body["error"]["message"]
    assert any("NO_IK_SOLUTION" in line for line in outcome["diagnostics"])
    # The goal was not moved into range: the echoed target is the requested one.
    assert np.allclose(np.asarray(reply.body["target"]["matrix"]), target, atol=1e-12)
    assert_nothing_happened(client, before, cursor, reply)
    record_refusal(record_result, "beyond reach", reply)


def test_goal_inside_the_table_is_refused(
    idle_robot: RobotClient, phantom_scene: str, record_result: Callable[..., None]
) -> None:
    client = idle_robot
    before = client.state()
    cursor = client.latest_event_seq()

    reply = client.plan(pointing_pose((0.30, -0.25, -0.02), DOWN))

    outcome = assert_planning_failure(reply)
    assert "collision" in reply.body["error"]["message"]
    assert any("table" in line for line in outcome["diagnostics"])
    assert_nothing_happened(client, before, cursor, reply)
    record_refusal(record_result, "inside the table", reply)


def test_goal_inside_the_phantom_mesh_is_refused(
    idle_robot: RobotClient, phantom_scene: str, record_result: Callable[..., None]
) -> None:
    client = idle_robot
    before = client.state()
    cursor = client.latest_event_seq()
    tip_inside = np.asarray(PHANTOM_ORIGIN_M) + np.asarray(TARGET_IN_PHANTOM_M)

    reply = client.plan(pointing_pose(tip_inside, DOWN))

    outcome = assert_planning_failure(reply)
    assert "collision" in reply.body["error"]["message"]
    assert any("phantom_body" in line for line in outcome["diagnostics"])
    assert_nothing_happened(client, before, cursor, reply)
    record_refusal(record_result, "inside the phantom mesh", reply)


def test_approach_blocked_by_an_obstacle_is_refused(
    idle_robot: RobotClient,
    new_revision: Callable[[str], str],
    T_base_from_phantom: Matrix,
    record_result: Callable[..., None],
) -> None:
    client = idle_robot
    # Park beside the workcell, clear of where the obstacle will be.
    free_scene = workcell_scene(new_revision("free"), T_base_from_phantom)
    assert client.put_scene(free_scene).status == 200
    client.move_to(PARK_POSE)
    target = standoff_pose(T_base_from_phantom, TARGET_IN_PHANTOM_M, (0.0, 0.0, 1.0))

    # Without the obstacle the pose can be planned.
    reachable = client.plan(target)
    assert reachable.status == 200, reachable.body

    # A slab above the phantom, across the pointer's approach to the same pose.
    slab = {
        "id": "overhead_slab",
        "type": "box",
        "size_m": [0.30, 0.30, 0.02],
        "pose": transform_json(BASE_FRAME, "overhead_slab", translation((0.45, 0.0, 0.30))),
    }
    blocked_scene = workcell_scene(new_revision("blocked"), T_base_from_phantom, extra=[slab])
    assert client.put_scene(blocked_scene).status == 200
    before = client.state()
    cursor = client.latest_event_seq()

    reply = client.plan(target)

    outcome = assert_planning_failure(reply)
    assert "collision" in reply.body["error"]["message"]
    assert any("overhead_slab" in line for line in outcome["diagnostics"])
    assert_nothing_happened(client, before, cursor, reply)
    record_refusal(record_result, "approach blocked by a slab", reply)


def _scaled_rotation(pose: Matrix) -> bytes:
    bad = pose.copy()
    bad[:3, :3] *= 1.05
    return json.dumps({"target": transform_json(BASE_FRAME, TIP_FRAME, bad)}).encode()


def _reflection(pose: Matrix) -> bytes:
    bad = pose.copy()
    bad[:3, 0] *= -1.0
    return json.dumps({"target": transform_json(BASE_FRAME, TIP_FRAME, bad)}).encode()


def _nan_literal(pose: Matrix) -> bytes:
    text = json.dumps({"target": transform_json(BASE_FRAME, TIP_FRAME, pose)})
    return text.replace(repr(float(pose[2, 3])), "NaN", 1).encode()


def _overflowing_number(pose: Matrix) -> bytes:
    text = json.dumps({"target": transform_json(BASE_FRAME, TIP_FRAME, pose)})
    return text.replace(repr(float(pose[2, 3])), "1e999", 1).encode()


def _three_rows(pose: Matrix) -> bytes:
    document = {"target": transform_json(BASE_FRAME, TIP_FRAME, pose)}
    document["target"]["matrix"] = document["target"]["matrix"][:3]
    return json.dumps(document).encode()


def _bottom_row(pose: Matrix) -> bytes:
    bad = pose.copy()
    bad[3, 0] = 0.25
    return json.dumps({"target": transform_json(BASE_FRAME, TIP_FRAME, bad)}).encode()


@pytest.mark.parametrize(
    "make_body",
    [_scaled_rotation, _reflection, _nan_literal, _overflowing_number, _three_rows, _bottom_row],
)
def test_non_rigid_or_non_finite_pose_is_refused(
    idle_robot: RobotClient,
    phantom_scene: str,
    T_base_from_phantom: Matrix,
    record_result: Callable[..., None],
    make_body: Callable[[Matrix], bytes],
) -> None:
    client = idle_robot
    before = client.state()
    cursor = client.latest_event_seq()
    pose = standoff_pose(T_base_from_phantom, TARGET_IN_PHANTOM_M, (0.0, 0.0, 1.0))

    reply = client.send("POST", "/v1/plans", make_body(pose))

    error = assert_structured_error(reply, 400, "INVALID_INPUT")
    assert error["affected"] in ("body", "target.matrix") or error["affected"].startswith(
        "target.matrix["
    )
    assert "plan_id" not in reply.body
    assert_nothing_happened(client, before, cursor, reply)
    record_refusal(record_result, make_body.__name__.strip("_"), reply)
