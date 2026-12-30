"""Assertions shared by the tests of goals that must be refused."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from robot_support import Reply, RobotClient, max_joint_difference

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
