"""The robot routes of the running service without a robot stack.

Most tests run with no bridge at all: the service must report that as a state and refuse
what needs the robot. A local stand-in bridge, which serves the documents recorded in the
interface file, is used only for what a real stack cannot be made to do on demand: lose
its connection while an action is running.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest


def _load_support() -> Any:
    name = "cortexnav_live_support"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).with_name("live_support.py")
        )
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


live = _load_support()

UNFINISHED = ("EXECUTING", "STOPPING", "UNKNOWN")


def _project_id(request: pytest.FixtureRequest) -> str:
    return "prj_" + hashlib.sha256(request.node.name.encode()).hexdigest()[:10]


def _ready_project(service, data_root, material, project_id):
    """A project with a target and usable tracking, on the test bench's workcell."""
    live.navigation_project(service, data_root, project_id)
    live.use_bench_workcell(service, data_root, project_id)
    live.add_target(service, project_id, "T03")
    live.start_synthetic(service, project_id)

    def valid():
        state = live.navigation(service, project_id, "T03")
        return state if state["valid"] else None

    material.wait_until(valid, timeout_s=20.0, what="navigation to be valid")
    return project_id


# --------------------------------------------------------------------------------------
# No bridge
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def service(shared_services):
    """A service whose robot bridge address has nothing behind it."""
    return shared_services.start(plain=True)


@pytest.fixture
def project(service, shared_services, material, request):
    project_id = _ready_project(service, shared_services.data_root, material, _project_id(request))
    yield project_id
    service.ok("POST", f"/projects/{project_id}/tracking/stop")


def test_an_unreachable_bridge_is_a_state_of_the_robot(service, project, expect_error):
    robot = service.ok("GET", f"/projects/{project}/robot")
    unknown = service.get("/projects/prj_missing/robot")

    assert robot["available"] is False
    assert robot["bridge_url"] == "http://127.0.0.1:9"
    assert robot["problem"]["code"] == "BRIDGE_UNAVAILABLE"
    assert robot["problem"]["message"]
    assert robot["observed_age_s"] >= 0.0
    for name in ("ready", "backend", "joints", "tcp", "scene_loaded", "scene_revision", "action"):
        assert robot[name] is None, name
    assert robot["not_ready_reasons"] == []
    assert robot["execution"] is None
    expect_error(unknown, 404, "NOT_FOUND")


def test_planning_without_a_bridge_is_refused_as_robot_not_ready(service, project, expect_error):
    refused = service.post(f"/projects/{project}/robot/plans", json={"target_id": "T03"})

    error = expect_error(refused, 503, "ROBOT_NOT_READY", affected="robot")
    assert error["details"]["bridge"]["code"] == "BRIDGE_UNAVAILABLE"
    assert "Start the robot stack" in error["action"]
    # Nothing was queued and nothing was stored.
    assert service.ok("GET", f"/projects/{project}/jobs")["jobs"] == []
    assert service.ok("GET", f"/projects/{project}/robot/plans")["plans"] == []


def test_planning_is_refused_while_navigation_is_not_valid(
    service, project, material, expect_error
):
    service.ok("POST", f"/projects/{project}/tracking/stop")

    def refused_as_stale():
        response = service.post(f"/projects/{project}/robot/plans", json={"target_id": "T03"})
        return response if response.json()["error"]["code"] == "TRACKING_STALE" else None

    # The pose from before the stop ages past the limit within a moment.
    refused = material.wait_until(
        refused_as_stale, timeout_s=5.0, what="planning to be refused for stale tracking"
    )
    unknown_target = service.post(f"/projects/{project}/robot/plans", json={"target_id": "T99"})
    no_target = service.post(f"/projects/{project}/robot/plans", json={})
    bad_standoff = service.post(
        f"/projects/{project}/robot/plans", json={"target_id": "T03", "standoff_m": -0.01}
    )

    expect_error(refused, 409, "TRACKING_STALE")
    expect_error(unknown_target, 404, "NOT_FOUND", affected="target:T99")
    expect_error(no_target, 422, "INVALID_INPUT")
    expect_error(bad_standoff, 422, "INVALID_INPUT")
    assert service.ok("GET", f"/projects/{project}/jobs")["jobs"] == []


def test_planning_without_a_setup_names_the_missing_setup(
    service, shared_services, request, expect_error
):
    project_id = _project_id(request)
    live.navigation_project(service, shared_services.data_root, project_id)
    live.add_target(service, project_id, "T03")

    refused = service.post(f"/projects/{project_id}/robot/plans", json={"target_id": "T03"})

    expect_error(refused, 409, "CALIBRATION_MISSING", affected="navigation_setup")


def test_a_stop_without_a_bridge_says_that_the_bridge_is_unavailable(
    service, project, expect_error
):
    refused = service.post(f"/projects/{project}/robot/stop", json={"reason": "operator"})
    without_body = service.post(f"/projects/{project}/robot/stop")

    error = expect_error(refused, 503, "BRIDGE_UNAVAILABLE")
    assert error["details"]["stop_pending"] is False
    expect_error(without_body, 503, "BRIDGE_UNAVAILABLE")


def test_unknown_plans_are_not_found(service, project, expect_error):
    read = service.get(f"/projects/{project}/robot/plans/plan_000000000000")
    executed = service.post(f"/projects/{project}/robot/plans/plan_000000000000/execute")

    expect_error(read, 404, "NOT_FOUND", affected="robot_plan:plan_000000000000")
    expect_error(executed, 404, "NOT_FOUND", affected="robot_plan:plan_000000000000")


# --------------------------------------------------------------------------------------
# A connection that is lost during an action
# --------------------------------------------------------------------------------------


@pytest.fixture
def bridge(bridge_double_module):
    double = live.action_bridge(bridge_double_module)
    yield double
    double.close()


@pytest.fixture
def robot_service(services, bridge):
    """A service of its own whose bridge is the stand-in."""
    return services.start(plain=True, CORTEXNAV_BRIDGE_URL=bridge.url)


def _plan(service, project_id):
    """Plan a motion to the target and return the stored plan."""
    submitted = service.ok(
        "POST", f"/projects/{project_id}/robot/plans", status=202, json={"target_id": "T03"}
    )
    job = service.wait_for_job(
        submitted["job"]["id"], ("SUCCEEDED", "FAILED", "CANCELLED", "INTERRUPTED")
    )
    assert job["state"] == "SUCCEEDED", job
    view = service.ok("GET", f"/projects/{project_id}/robot/plans/{submitted['plan_id']}")
    assert view["plan"]["state"] == "READY"
    return view


def _plan_state(service, project_id, plan_id, *states):
    view = service.ok("GET", f"/projects/{project_id}/robot/plans/{plan_id}")
    return view if view["plan"]["state"] in states else None


def test_a_connection_lost_during_an_action_leaves_the_outcome_unknown_until_confirmed(
    robot_service, services, bridge, material, request
):
    service = robot_service
    project = _ready_project(service, services.data_root, material, _project_id(request))
    stream = services.track(service.stream(project))
    plan_id = _plan(service, project)["plan"]["id"]

    started = service.ok("POST", f"/projects/{project}/robot/plans/{plan_id}/execute", status=202)
    material.wait_until(
        lambda: _plan_state(service, project, plan_id, "EXECUTING"),
        timeout_s=5.0,
        what="the plan to be executing",
    )
    bridge.lose_connection()
    unknown = material.wait_until(
        lambda: _plan_state(service, project, plan_id, "UNKNOWN"),
        timeout_s=10.0,
        what="the outcome to become unknown",
    )

    def unavailable():
        document = service.ok("GET", f"/projects/{project}/robot")
        return document if not document["available"] else None

    # The robot document may be a quarter of a second old; then it shows the loss too.
    robot = material.wait_until(unavailable, timeout_s=5.0, what="the robot to be unavailable")
    # The robot reaches the end of its trajectory while nobody can ask it.
    bridge.finish_execution("SUCCEEDED")
    still_unknown = service.ok("GET", f"/projects/{project}/robot/plans/{plan_id}")
    bridge.restore()
    confirmed = material.wait_until(
        lambda: _plan_state(service, project, plan_id, "SUCCEEDED"),
        timeout_s=10.0,
        what="the bridge to confirm the outcome",
    )

    assert started["state"] == "EXECUTING"
    assert started["execution"]["confirmed"] is False
    # While the bridge is silent nothing is assumed about the motion.
    assert unknown["execution"]["state"] == "UNKNOWN"
    assert unknown["execution"]["confirmed"] is False
    assert unknown["execution"]["finished_utc"] is None
    assert robot["available"] is False
    assert robot["execution"]["plan_id"] == plan_id
    assert still_unknown["plan"]["state"] == "UNKNOWN"
    # The outcome is the one the bridge reports once it answers again.
    assert confirmed["execution"]["state"] == "SUCCEEDED"
    assert confirmed["execution"]["confirmed"] is True
    assert confirmed["execution"]["stop"] is None
    finished = stream.wait_for(
        lambda event: event.type == "robot.execution_finished", what="robot.execution_finished"
    )
    assert (finished.payload["plan_id"], finished.payload["state"]) == (plan_id, "SUCCEEDED")
    changes = [
        (event.payload["from_state"], event.payload["to_state"])
        for event in stream.of_type("robot.execution_state_changed")
    ]
    assert ("EXECUTING", "UNKNOWN") in changes
    assert changes[-1] == ("UNKNOWN", "SUCCEEDED")
    assert bridge.count("executePlan") == 1


def test_a_stop_that_cannot_reach_the_bridge_is_repeated_until_it_does(
    robot_service, services, bridge, material, request, expect_error
):
    service = robot_service
    project = _ready_project(service, services.data_root, material, _project_id(request))
    stream = services.track(service.stream(project))
    plan_id = _plan(service, project)["plan"]["id"]
    service.ok("POST", f"/projects/{project}/robot/plans/{plan_id}/execute", status=202)
    material.wait_until(
        lambda: _plan_state(service, project, plan_id, "EXECUTING"),
        timeout_s=5.0,
        what="the plan to be executing",
    )
    bridge.lose_connection()

    refused = service.post(f"/projects/{project}/robot/stop", json={"reason": "operator"})
    pending = service.ok("GET", f"/projects/{project}/robot/plans/{plan_id}")
    stops_before = bridge.count("stopMotion")
    bridge.restore()
    stopped = material.wait_until(
        lambda: _plan_state(service, project, plan_id, "STOPPED"),
        timeout_s=10.0,
        what="the repeated stop to reach the bridge",
    )

    error = expect_error(refused, 503, "BRIDGE_UNAVAILABLE")
    assert error["details"]["stop_pending"] is True
    assert "repeated" in error["message"]
    # Nothing is claimed while the bridge has not answered.
    assert pending["plan"]["state"] in ("STOPPING", "UNKNOWN")
    assert pending["execution"]["confirmed"] is False
    assert stops_before >= 1
    # The stop reached the bridge, and the outcome is the bridge's.
    assert bridge.execution_state == "STOPPED"
    execution = stopped["execution"]
    assert (execution["state"], execution["confirmed"]) == ("STOPPED", True)
    assert execution["stop"]["cause"]["kind"] == "user_request"
    assert execution["stop"]["bridge_accepted"] is True
    assert execution["stop"]["requested_monotonic_ns"] > execution["execute_accepted_monotonic_ns"]
    requested = stream.wait_for(
        lambda event: event.type == "robot.stop_requested", what="robot.stop_requested"
    )
    assert (requested.payload["plan_id"], requested.payload["cause"]) == (plan_id, "user_request")
    assert requested.payload["bridge_accepted"] is True


def test_after_a_restart_an_unobserved_action_is_unknown_until_the_bridge_answers(
    services, bridge, material, request
):
    home = services.new_home()
    service = services.start(home=home, plain=True, CORTEXNAV_BRIDGE_URL=bridge.url)
    project = _ready_project(service, services.data_root, material, _project_id(request))
    plan_id = _plan(service, project)["plan"]["id"]
    service.ok("POST", f"/projects/{project}/robot/plans/{plan_id}/execute", status=202)
    material.wait_until(
        lambda: _plan_state(service, project, plan_id, "EXECUTING"),
        timeout_s=5.0,
        what="the plan to be executing",
    )

    service.kill()
    bridge.lose_connection()
    restarted = services.start(home=home, plain=True, CORTEXNAV_BRIDGE_URL=bridge.url)
    unknown = material.wait_until(
        lambda: _plan_state(restarted, project, plan_id, "UNKNOWN"),
        timeout_s=15.0,
        what="the unobserved action to be marked unknown",
    )
    refused = restarted.post(f"/projects/{project}/robot/plans/{plan_id}/execute")
    bridge.restore()
    settled = material.wait_until(
        lambda: _plan_state(restarted, project, plan_id, "STOPPED"),
        timeout_s=15.0,
        what="the action to be settled with the bridge",
    )
    listed = restarted.ok("GET", f"/projects/{project}/robot/plans")["plans"]

    assert unknown["plan"]["state"] == "UNKNOWN"
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "INVALID_STATE"
    # The robot was still moving without supervision: it was stopped, never started again.
    assert bridge.execution_state == "STOPPED"
    assert bridge.count("executePlan") == 1
    assert bridge.count("stopMotion") >= 1
    execution = settled["execution"]
    assert (execution["state"], execution["confirmed"], execution["reconciled"]) == (
        "STOPPED",
        True,
        True,
    )
    assert [(item["plan"]["id"], item["plan"]["state"]) for item in listed] == [
        (plan_id, "STOPPED")
    ]


# --------------------------------------------------------------------------------------
# Shutdown
# --------------------------------------------------------------------------------------

LIVE_STOP_LIMIT_S = 10.0
"""``mri_robot_service.live.runtime.STOP_LIMIT_S``: the longest the live services take."""
SERVICE_STOP_LIMIT_S = LIVE_STOP_LIMIT_S + 10.0
"""The live services' limit plus a generous allowance for the rest of the shutdown."""


def test_the_service_stops_in_time_while_tracking_and_an_execution_are_active(
    services, bridge, material, measurements, request
):
    home = services.new_home()
    service = services.start(home=home, plain=True, CORTEXNAV_BRIDGE_URL=bridge.url)
    project = _ready_project(service, services.data_root, material, _project_id(request))
    plan_id = _plan(service, project)["plan"]["id"]
    service.ok("POST", f"/projects/{project}/robot/plans/{plan_id}/execute", status=202)
    material.wait_until(
        lambda: _plan_state(service, project, plan_id, "EXECUTING"),
        timeout_s=5.0,
        what="the plan to be executing",
    )
    tracking = live.tracking(service, project)
    worker, service_pid = tracking["worker_pid"], service.pid
    assert (tracking["state"], tracking["usable"]) == ("running", True)

    asked = time.monotonic()
    exit_code = service.stop(timeout_s=SERVICE_STOP_LIMIT_S)
    took_s = time.monotonic() - asked

    # The service ended by itself, cleanly, and took nothing with it half-done.
    assert exit_code == 0
    stopped = [
        json.loads(line)
        for line in service.output().splitlines()
        if line.startswith("{") and "live services stopped" in line
    ]
    assert len(stopped) == 1, service.output()[-2000:]
    assert 0.0 <= stopped[0]["duration_s"] < LIVE_STOP_LIMIT_S
    assert not material.process_exists(service_pid)
    assert not material.process_exists(worker)
    # It asked the bridge to stop the motion it supervised before it went.
    assert bridge.count("stopMotion") >= 1
    assert bridge.execution_state == "STOPPED"

    restarted = services.start(home=home, plain=True, CORTEXNAV_BRIDGE_URL=bridge.url)
    view = restarted.ok("GET", f"/projects/{project}/robot/plans/{plan_id}")
    execution = view["execution"]
    assert view["plan"]["state"] == "STOPPED"
    assert (execution["state"], execution["confirmed"]) == ("STOPPED", True)
    assert execution["stop"]["cause"]["kind"] == "service_shutdown"
    assert execution["stop"]["bridge_accepted"] is True
    # Nothing starts again by itself.
    assert restarted.ok("GET", f"/projects/{project}/tracking")["state"] == "idle"
    assert bridge.count("executePlan") == 1
    measurements["live shutdown with tracking and an execution active"] = {
        "service_stop_s": took_s,
        "live_stop_s": stopped[0]["duration_s"],
        "live_stop_limit_s": LIVE_STOP_LIMIT_S,
    }


def test_the_declared_stop_limit_is_the_one_the_service_uses():
    from mri_robot_service.live.runtime import STOP_LIMIT_S

    assert STOP_LIMIT_S == LIVE_STOP_LIMIT_S
