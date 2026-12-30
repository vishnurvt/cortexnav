"""The robot stack stops answering, or the service is restarted, while it matters.

These tests stop and kill real processes: the robot stack this test session started, and
the service process. Each one leaves the stack running again for whatever follows.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.failure_scenario

#: Slow enough that the motion is still running when a process is ended.
SLOW = {"velocity_scaling": 0.03, "acceleration_scaling": 0.1}


def _execution_starts(robot, plan_id: str) -> int:
    """How often the bridge started this plan, from its own event log."""
    events = robot.events(0)["events"]
    return sum(
        1
        for event in events
        if event["type"] == "EXECUTION_STARTED" and event["plan_id"] == plan_id
    )


def test_a_service_restart_during_execution_does_not_resume_the_motion(bench, measurements):
    bench.project("service-restart")
    view = bench.plan(**SLOW)
    plan_id, bridge_plan_id = view["plan"]["id"], view["plan"]["bridge_plan_id"]
    planned_end = np.array(
        bench.trajectory(view)["bridge_plan"]["trajectory"]["points"][-1]["positions"]
    )
    start = bench.joints()
    assert bench.execute(plan_id).status_code == 202
    bench.wait_moving(start)

    # The service dies. Nobody watches the phantom now, and the robot is still moving.
    bench.service.kill()
    assert bench.robot.state()["execution"]["state"] == "EXECUTING"
    restarted = bench.start_service()
    settled = bench.wait_plan(plan_id, "SUCCEEDED", "STOPPED", "ABORTED", timeout_s=60.0)
    rest = bench.assert_at_rest()
    bridge = bench.robot.state()["execution"]

    # The new service stopped the motion it could not supervise and started nothing.
    assert settled["plan"]["state"] == "STOPPED"
    assert bridge["state"] == "STOPPED"
    assert _execution_starts(bench.robot, bridge_plan_id) == 1
    execution = settled["execution"]
    assert (execution["state"], execution["confirmed"], execution["reconciled"]) == (
        "STOPPED",
        True,
        True,
    )
    assert float(np.abs(rest - planned_end).max()) > 0.05
    # Tracking did not come back by itself either, and the plan cannot be run again.
    assert restarted.ok("GET", f"/projects/{bench.project_id}/tracking")["state"] == "idle"
    again = bench.execute(plan_id)
    assert again.status_code == 409
    assert again.json()["error"]["code"] == "INVALID_STATE"
    assert _execution_starts(bench.robot, bridge_plan_id) == 1
    assert restarted.ok("GET", f"/projects/{bench.project_id}/robot")["execution"] is None
    measurements["system service restart"] = {
        "bridge_stop_latency_s": bridge["timing"]["stop_latency_s"],
        "bridge_stop_to_rest_s": bridge["timing"]["stop_to_rest_s"],
    }


def test_planning_is_refused_while_the_robot_stack_is_stopped(bench, expect_error):
    bench.project("bridge-stopped")
    assert bench.robot_view()["available"] is True

    bench.stack.down()
    try:
        robot = bench.robot_view()
        refused = bench.service.post(
            f"/projects/{bench.project_id}/robot/plans", json={"target_id": bench.target_id}
        )
        jobs = bench.service.ok("GET", f"/projects/{bench.project_id}/jobs")["jobs"]
        health = bench.service.ok("GET", "/health")
    finally:
        bench.stack.ensure_up()

    # An absent robot is a state of the robot, not a failure of the service.
    assert robot["available"] is False
    assert robot["problem"]["code"] == "BRIDGE_UNAVAILABLE"
    assert health["status"] == "ok"
    error = expect_error(refused, 503, "ROBOT_NOT_READY", affected="robot")
    assert error["recoverable"] is True
    assert jobs == []
    # With the stack back, the same request plans.
    bench.wait_until(
        lambda: bench.robot_view()["ready"], timeout_s=60.0, what="the robot to be ready again"
    )
    assert bench.plan()["plan"]["state"] == "READY"


def test_a_robot_stack_killed_during_an_action_leaves_the_outcome_unknown(bench):
    bench.project("bridge-killed")
    stream = bench.stream()
    view = bench.plan(**SLOW)
    plan_id = view["plan"]["id"]
    start = bench.joints()
    assert bench.execute(plan_id).status_code == 202
    bench.wait_moving(start)

    bench.stack.kill()
    try:
        unknown = bench.wait_plan(plan_id, "UNKNOWN", timeout_s=30.0)
        robot = bench.robot_view()
        refused_plan = bench.service.post(
            f"/projects/{bench.project_id}/robot/plans", json={"target_id": bench.target_id}
        )
        refused_stop = bench.service.post(f"/projects/{bench.project_id}/robot/stop")
        still_unknown = bench.plan_view(plan_id)
    finally:
        bench.stack.ensure_up()

    # While nothing answers, nothing is claimed about the motion.
    assert unknown["execution"]["state"] == "UNKNOWN"
    assert unknown["execution"]["confirmed"] is False
    assert unknown["execution"]["finished_utc"] is None
    assert robot["available"] is False
    assert robot["execution"]["plan_id"] == plan_id
    assert refused_plan.status_code == 503
    assert refused_plan.json()["error"]["code"] == "ROBOT_NOT_READY"
    assert refused_stop.status_code == 503
    assert refused_stop.json()["error"]["code"] == "BRIDGE_UNAVAILABLE"
    assert refused_stop.json()["error"]["details"]["stop_pending"] is True
    assert still_unknown["plan"]["state"] == "UNKNOWN"

    # The stack that answers again never ran this plan: the action ended without a result.
    confirmed = bench.wait_plan(plan_id, "SUCCEEDED", "STOPPED", "ABORTED", timeout_s=60.0)
    assert confirmed["plan"]["state"] == "ABORTED"
    assert (confirmed["execution"]["state"], confirmed["execution"]["confirmed"]) == (
        "ABORTED",
        True,
    )
    changes = [
        (event.payload["from_state"], event.payload["to_state"])
        for event in stream.of_type("robot.execution_state_changed")
    ]
    assert ("EXECUTING", "UNKNOWN") in changes or ("STOPPING", "UNKNOWN") in changes
    assert changes[-1][1] == "ABORTED"
    # Nothing moves in the new stack, and the lost plan is not sent to it.
    bench.assert_at_rest()
    assert bench.robot.state()["execution"]["state"] not in ("EXECUTING", "STOPPING")
    again = bench.execute(plan_id)
    assert again.status_code == 409
    assert again.json()["error"]["code"] == "INVALID_STATE"
