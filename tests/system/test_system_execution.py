"""Planning and executing through the service with the real robot stack.

The camera is the synthetic source; the robot is MoveIt 2 on ros2_control mock hardware.
What the service reports is held against values it never saw: the pose the simulated
phantom was placed at, the phantom's design, and forward kinematics of the robot's URDF
applied to the joints the bridge reports.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

ONE_MM = 0.001
ONE_DEGREE = math.radians(1.0)

#: Slow enough that a motion to the phantom lasts many monitoring intervals.
SLOW = {"velocity_scaling": 0.05, "acceleration_scaling": 0.1}


def _surface_distance_m(tip_phantom: np.ndarray, axis_phantom: np.ndarray, semi_axes) -> float:
    """Distance in metres from a point outside the phantom body to its surface along a ray."""
    scale = 1.0 / np.asarray(semi_axes, dtype=float)
    origin, direction = tip_phantom * scale, axis_phantom * scale
    a = float(direction @ direction)
    b = 2.0 * float(origin @ direction)
    c = float(origin @ origin) - 1.0
    root = b * b - 4.0 * a * c
    assert root > 0.0, "the pointer ray does not meet the phantom body"
    return (-b - math.sqrt(root)) / (2.0 * a)


def test_a_plan_to_a_reachable_target_is_executed_and_the_pointer_arrives(
    bench, live, kinematics, measurements
):
    # The phantom stands away from its nominal place and is turned, so nothing is aligned.
    pose = live.moved_pose((0.018, -0.027, 0.0), yaw_rad=0.31)
    bench.project("reachable", phantom_pose=pose, target_id="T07")
    stream = bench.stream()
    start_joints = bench.joints()

    view = bench.plan()
    plan = view["plan"]
    navigation = bench.navigation()
    started = bench.execute(plan["id"])
    assert started.status_code == 202, started.text
    done = bench.wait_plan(plan["id"], "SUCCEEDED", "STOPPED", "ABORTED")

    # The plan is a stored result with its conditions and its trajectory.
    assert plan["approach_pose"]["target_id"] == "T07"
    assert plan["approach_pose"]["frame"] == "base_link"
    assert plan["planning_time_s"] > 0.0
    assert plan["snapshot"]["target_id"] == "T07"
    trajectory = bench.trajectory(view)
    assert trajectory["bridge_plan"]["plan_id"] == plan["bridge_plan_id"]
    assert len(trajectory["bridge_plan"]["trajectory"]["points"]) >= 2
    assert navigation["valid"] is True
    assert navigation["plan"]["plan_id"] == plan["id"]
    assert (navigation["plan"]["valid"], navigation["plan"]["executable"]) == (True, True)

    # The bridge reports the end, and the record carries the durations.
    execution = done["execution"]
    assert done["plan"]["state"] == "SUCCEEDED", execution["stop"]
    assert (execution["state"], execution["confirmed"]) == ("SUCCEEDED", True)
    assert execution["stop"] is None
    assert execution["execution_duration_s"] > 0.0
    assert execution["observed_duration_s"] > 0.0
    assert execution["planning_time_s"] == plan["planning_time_s"]
    assert execution["ticks"] >= 2
    assert float(np.abs(bench.assert_at_rest() - start_joints).max()) > 0.1

    # Independent check: the joints the bridge reports, through the URDF, against the
    # target of the phantom design at the pose the phantom was placed at.
    measured = bench.measure(view, kinematics)
    assert measured.tcp_translation_error_m < ONE_MM
    assert measured.tcp_rotation_error_rad < ONE_DEGREE
    assert measured.pointing_error_m < ONE_MM
    tip = measured.T_base_link_from_pointer_tip
    to_target = bench.target_in_base_link() - tip[:3, 3]
    off_axis = math.atan2(measured.pointing_error_m, float(to_target @ tip[:3, 2]))
    assert off_axis < ONE_DEGREE
    # The tip stops outside the phantom, the standoff away from its surface.
    tip_in_phantom = np.linalg.inv(pose) @ tip
    standoff = _surface_distance_m(
        tip_in_phantom[:3, 3], tip_in_phantom[:3, 2], live.phantom_spec().body.semi_axes_m
    )
    assert standoff == pytest.approx(navigation["approach"]["standoff_m"], abs=ONE_MM)
    assert navigation["approach"]["standoff_m"] == pytest.approx(0.05)
    # The service's own record agrees with the independent pose.
    recorded = np.array(execution["T_base_link_from_pointer_tip"]["matrix"])
    assert np.allclose(recorded, tip, atol=1e-6)

    kinds = [event.type for event in stream.of_type_any() if event.type.startswith("robot.")]
    for expected in (
        "robot.plan_requested",
        "robot.plan_ready",
        "robot.execution_started",
        "robot.execution_state_changed",
        "robot.execution_finished",
    ):
        stream.wait_for(lambda event, kind=expected: event.type == kind, what=expected)
    assert "robot.stop_requested" not in kinds
    measurements["system reachable target"] = {
        "planning_time_s": plan["planning_time_s"],
        "execution_duration_s": execution["execution_duration_s"],
        "observed_duration_s": execution["observed_duration_s"],
        "max_tick_gap_s": execution["max_tick_gap_s"],
        "tcp_translation_error_m": measured.tcp_translation_error_m,
        "tcp_rotation_error_rad": measured.tcp_rotation_error_rad,
        "pointing_error_m": measured.pointing_error_m,
        "standoff_m": standoff,
    }


def test_the_robot_document_shows_the_backend_and_the_state_of_the_real_bridge(bench):
    bench.project("robot-document")

    robot = bench.robot_view()
    bridge = bench.robot.state()

    assert (robot["available"], robot["problem"]) == (True, None)
    assert robot["ready"] is True
    assert robot["bridge_url"] == bench.stack.url
    # The backend says of itself that it is a simulation on mock hardware.
    backend = robot["backend"]
    assert backend["hardware_plugin"] == "mock_components/GenericSystem"
    assert (backend["verified"], backend["violation"]) == (True, False)
    assert "mock hardware" in backend["simulation"]
    assert robot["joints"]["joint_names"] == bridge["joint_names"]
    assert np.allclose(robot["joints"]["positions_rad"], bridge["joint_positions"], atol=1e-6)
    tcp = robot["tcp"]
    assert (tcp["parent_frame"], tcp["child_frame"]) == ("base_link", "pointer_tip")
    assert np.allclose(tcp["matrix"], bridge["T_base_link_from_pointer_tip"]["matrix"], atol=1e-6)
    assert robot["scene_revision"] == bridge["scene_revision"]
    assert robot["action"]["state"] == bridge["execution"]["state"]
    assert robot["execution"] is None


@pytest.mark.failure_scenario
def test_a_user_stop_during_motion_is_acknowledged_by_the_bridge(bench, measurements):
    bench.project("user-stop")
    stream = bench.stream()
    view = bench.plan(**SLOW)
    plan_id = view["plan"]["id"]
    planned_end = np.array(
        bench.trajectory(view)["bridge_plan"]["trajectory"]["points"][-1]["positions"]
    )
    start = bench.joints()
    assert bench.execute(plan_id).status_code == 202
    bench.wait_moving(start)

    stop = bench.service.ok(
        "POST", f"/projects/{bench.project_id}/robot/stop", json={"reason": "operator"}
    )
    done = bench.wait_plan(plan_id, "SUCCEEDED", "STOPPED", "ABORTED")
    rest = bench.assert_at_rest()
    bridge = bench.robot.state()["execution"]

    # The answer says what the bridge said; the outcome is the bridge's.
    assert (stop["accepted"], stop["plan_id"]) == (True, plan_id)
    assert stop["bridge_state"] in ("STOPPING", "STOPPED")
    assert done["plan"]["state"] == "STOPPED"
    assert bridge["state"] == "STOPPED"
    execution = done["execution"]
    assert (execution["state"], execution["confirmed"]) == ("STOPPED", True)
    times = execution["stop"]
    assert times["cause"]["kind"] == "user_request"
    assert times["bridge_accepted"] is True
    # Requested, acknowledged and at rest, in this order, on one clock.
    assert times["requested_monotonic_ns"] == stop["requested_monotonic_ns"]
    assert times["requested_monotonic_ns"] <= times["bridge_requested_monotonic_ns"]
    assert times["bridge_requested_monotonic_ns"] <= times["acknowledged_monotonic_ns"]
    assert times["acknowledged_monotonic_ns"] <= times["at_rest_monotonic_ns"]
    assert times["acknowledged_monotonic_ns"] == bridge["timing"]["stop_acknowledged_mono_raw_ns"]
    assert times["at_rest_monotonic_ns"] == bridge["timing"]["motion_ceased_mono_raw_ns"]
    assert times["request_to_acknowledge_s"] >= 0.0
    assert times["request_to_rest_s"] >= times["request_to_acknowledge_s"]
    # The robot stopped on the way and stays there.
    assert float(np.abs(rest - planned_end).max()) > 0.05
    assert float(np.abs(rest - start).max()) > 0.02
    acknowledged = stream.wait_for(
        lambda event: event.type == "robot.stop_acknowledged", what="robot.stop_acknowledged"
    )
    assert acknowledged.payload["plan_id"] == plan_id
    assert acknowledged.payload["acknowledged_monotonic_ns"] == times["acknowledged_monotonic_ns"]
    requested = stream.of_type("robot.stop_requested")
    assert [event.payload["cause"] for event in requested] == ["user_request"]
    # A stopped plan is not executed again.
    again = bench.execute(plan_id)
    assert again.status_code == 409
    assert again.json()["error"]["code"] == "INVALID_STATE"
    measurements["system user stop"] = {
        "planning_time_s": view["plan"]["planning_time_s"],
        "execution_duration_s": execution["execution_duration_s"],
        "stop_request_to_acknowledge_s": times["request_to_acknowledge_s"],
        "stop_request_to_rest_s": times["request_to_rest_s"],
        "bridge_stop_latency_s": times["bridge_stop_latency_s"],
        "bridge_stop_to_rest_s": times["bridge_stop_to_rest_s"],
    }


@pytest.mark.failure_scenario
def test_a_phantom_moved_during_execution_stops_the_robot(bench, live, measurements):
    bench.project("phantom-moved")
    stream = bench.stream()
    view = bench.plan(**SLOW)
    plan_id = view["plan"]["id"]
    planned_end = np.array(
        bench.trajectory(view)["bridge_plan"]["trajectory"]["points"][-1]["positions"]
    )
    start = bench.joints()
    assert bench.execute(plan_id).status_code == 202
    bench.wait_moving(start)

    # Somebody pushes the phantom 6 mm aside: three times the limit of the policy.
    pushed = live.moved_pose((0.0, 0.006, 0.0))
    bench.service.ok(
        "POST",
        f"/projects/{bench.project_id}/tracking/simulation",
        json={"phantom_pose": live.pose_body(pushed)},
    )
    done = bench.wait_plan(plan_id, "SUCCEEDED", "STOPPED", "ABORTED")
    rest = bench.assert_at_rest()
    bridge = bench.robot.state()["execution"]

    assert done["plan"]["state"] == "STOPPED"
    assert bridge["state"] == "STOPPED"
    execution = done["execution"]
    assert (execution["state"], execution["confirmed"]) == ("STOPPED", True)
    times = execution["stop"]
    cause = times["cause"]
    assert cause["kind"] == "phantom_moved"
    assert cause["reason"]["code"] == "PLAN_INVALIDATED"
    assert cause["onset_monotonic_ns"] <= cause["detected_monotonic_ns"]
    # The service asked, the bridge acknowledged, the robot came to rest.
    assert times["bridge_accepted"] is True
    assert cause["detected_monotonic_ns"] <= times["requested_monotonic_ns"]
    assert times["requested_monotonic_ns"] <= times["acknowledged_monotonic_ns"]
    assert times["acknowledged_monotonic_ns"] <= times["at_rest_monotonic_ns"]
    assert times["acknowledged_monotonic_ns"] == bridge["timing"]["stop_acknowledged_mono_raw_ns"]
    assert times["reaction_s"] >= 0.0
    assert float(np.abs(rest - planned_end).max()) > 0.05
    requested = stream.wait_for(
        lambda event: event.type == "robot.stop_requested", what="robot.stop_requested"
    )
    assert (requested.payload["plan_id"], requested.payload["cause"]) == (plan_id, "phantom_moved")
    stream.wait_for(
        lambda event: event.type == "robot.stop_acknowledged", what="robot.stop_acknowledged"
    )
    # The stored plan no longer fits the phantom, and navigation says so.
    validity = bench.navigation()["plan"]
    assert validity is None or validity["plan_id"] != plan_id or validity["executable"] is False
    measurements["system phantom moved"] = {
        "monitoring_interval_s": execution["monitoring_interval_s"],
        "max_tick_gap_s": execution["max_tick_gap_s"],
        "stop_reaction_s": times["reaction_s"],
        "within_monitoring_interval": times["within_monitoring_interval"],
        "stop_request_to_acknowledge_s": times["request_to_acknowledge_s"],
        "stop_request_to_rest_s": times["request_to_rest_s"],
    }


@pytest.mark.failure_scenario
def test_tracking_that_timed_out_before_execution_blocks_the_plan_without_ending_it(
    bench, live, expect_error
):
    bench.project("tracking-timeout")
    view = bench.plan()
    plan_id = view["plan"]["id"]
    start = bench.joints()
    bench.service.ok("POST", f"/projects/{bench.project_id}/tracking/stop")

    # The last pose ages past the limit of the policy.
    stale = bench.wait_until(
        lambda: (
            not live.tracking(bench.service, bench.project_id)["usable"]
            and live.tracking(bench.service, bench.project_id)
        ),
        timeout_s=10.0,
        what="the last pose to become stale",
    )
    refused = bench.execute(plan_id)
    blocked = bench.plan_view(plan_id)
    navigation = bench.navigation()

    error = expect_error(refused, 409, "TRACKING_STALE")
    assert error["recoverable"] is True
    assert (stale["state"], stale["reason"]["code"]) == ("stopped", "TRACKING_STALE")
    assert stale["age_s"] > stale["max_age_s"] == live.BENCH_MAX_TRACKING_AGE_S
    assert float(np.abs(bench.joints() - start).max()) < 1e-6
    # Stale tracking prevents the execution but does not end the plan.
    assert blocked["plan"]["state"] == "READY"
    assert blocked["invalidated_reason"] is None
    assert navigation["valid"] is False
    assert (navigation["plan"]["valid"], navigation["plan"]["executable"]) == (True, False)
    assert [item["code"] for item in navigation["plan"]["blocks"]] == ["TRACKING_STALE"]

    # With tracking back and the phantom where it was, the same plan runs.
    bench.start_tracking()
    assert bench.execute(plan_id).status_code == 202
    done = bench.wait_plan(plan_id, "SUCCEEDED", "STOPPED", "ABORTED")
    assert done["plan"]["state"] == "SUCCEEDED", done["execution"]["stop"]
