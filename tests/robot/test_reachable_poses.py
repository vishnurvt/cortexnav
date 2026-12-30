"""Reachable pointer-tip poses above the phantom: plan, execute, check where the tip is."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from robot_support import (
    BASE_FRAME,
    TIP_FRAME,
    Matrix,
    RobotClient,
    joint_map,
    leave_pose,
    matrix_of,
    max_joint_difference,
    standoff_pose,
)
from urdf_fk import UrdfKinematics, pose_error

pytestmark = pytest.mark.robot

#: A target inside the phantom body, in the phantom frame (metres). Off every axis.
TARGET_IN_PHANTOM_M = (0.012, -0.018, 0.021)

#: Approach directions in the phantom frame, pointing from the target out to the tool.
APPROACHES = {
    "straight down": (0.0, 0.0, 1.0),
    "oblique 25 deg from +x": (np.sin(np.radians(25.0)), 0.0, np.cos(np.radians(25.0))),
    "oblique 30 deg from -y": (0.0, -np.sin(np.radians(30.0)), np.cos(np.radians(30.0))),
    "oblique 22 deg from -x +y": (-0.26, 0.27, 0.927),
    "oblique 35 deg from +x +y": (0.21, 0.53, 0.82),
}

POSITION_LIMIT_M = 1.0e-3
ORIENTATION_LIMIT_RAD = np.radians(1.0)
JOINT_VELOCITY_LIMIT_RAD_S = np.pi


def check_trajectory(plan: dict[str, Any], start: dict[str, Any]) -> None:
    """The trajectory starts at the robot, ends at rest and is ordered in time."""
    trajectory = plan["trajectory"]
    assert trajectory["joint_names"] == start["joint_names"]
    points = trajectory["points"]
    assert len(points) >= 2
    times = [point["time_from_start"] for point in points]
    assert times[0] == 0.0
    assert all(later > earlier for earlier, later in itertools.pairwise(times))
    assert trajectory["duration_s"] == pytest.approx(times[-1])
    for point in points:
        assert len(point["positions"]) == 6
        assert len(point["velocities"]) == 6
        assert np.all(np.isfinite(point["positions"]))
        assert np.all(np.isfinite(point["velocities"]))
    assert np.allclose(points[0]["positions"], start["joint_positions"], atol=5.0e-3)
    assert plan["start_state"]["joint_positions"] == start["joint_positions"]
    assert np.allclose(points[0]["velocities"], 0.0, atol=1e-9)
    assert np.allclose(points[-1]["velocities"], 0.0, atol=1e-9)
    scaling = plan["parameters"]["velocity_scaling"]
    fastest = max(abs(v) for point in points for v in point["velocities"])
    assert fastest <= scaling * JOINT_VELOCITY_LIMIT_RAD_S * 1.001


@pytest.mark.parametrize("approach", list(APPROACHES))
def test_reachable_standoff_pose_is_planned_executed_and_reached(
    idle_robot: RobotClient,
    phantom_scene: str,
    T_base_from_phantom: Matrix,
    kinematics: UrdfKinematics,
    record_result: Callable[..., None],
    approach: str,
) -> None:
    client = idle_robot
    target = standoff_pose(T_base_from_phantom, TARGET_IN_PHANTOM_M, APPROACHES[approach])
    leave_pose(client, target)
    start = client.state()

    planned = client.plan(target, scene_revision=phantom_scene)

    assert planned.status == 200, planned.body
    plan = planned.body
    assert plan["outcome"]["success"] is True
    assert plan["outcome"]["moveit_error_code"] == "SUCCESS"
    assert plan["scene_revision"] == phantom_scene
    assert np.allclose(matrix_of(plan["target"]), target, atol=1e-12)
    check_trajectory(plan, start)
    # Planning alone moves nothing.
    assert max_joint_difference(start, client.state()) == 0.0

    cursor = client.latest_event_seq()
    started = client.execute(plan["plan_id"])
    assert started.status == 202, started.body
    assert started.body["state"] in ("EXECUTING", "SUCCEEDED")
    duration = plan["trajectory"]["duration_s"]
    finished, _ = client.wait_execution_finished(plan["plan_id"], cursor, 2.0 * duration + 30.0)
    assert finished["state"] == "SUCCEEDED", finished

    state = client.state()
    assert state["execution"]["state"] == "SUCCEEDED"
    assert state["execution"]["last_plan_id"] == plan["plan_id"]
    assert state["execution"]["last_error_code"] is None
    assert np.allclose(state["joint_velocities"], 0.0, atol=1e-6)

    # Where the tip is, computed here from the reported joint angles alone.
    T_base_from_tip_fk = kinematics.forward(joint_map(state), BASE_FRAME, TIP_FRAME)
    position_error, orientation_error = pose_error(T_base_from_tip_fk, target)
    assert position_error < POSITION_LIMIT_M
    assert orientation_error < ORIENTATION_LIMIT_RAD

    # The pose the bridge reports must be the same thing.
    reported = matrix_of(state[f"T_{BASE_FRAME}_from_{TIP_FRAME}"])
    bridge_position, bridge_orientation = pose_error(reported, T_base_from_tip_fk)
    assert bridge_position < 1.0e-6
    assert bridge_orientation < 1.0e-6

    timing = state["execution"]["timing"]
    assert timing["stop_requested"] is False
    assert timing["finished_mono_raw_ns"] > timing["started_mono_raw_ns"]
    record_result(
        approach,
        plan_outcome="SUCCESS",
        moveit_error_code=plan["outcome"]["moveit_error_code"],
        goal_strategy=plan["outcome"]["goal_strategy"],
        final_state=state["execution"]["state"],
        position_error_m=position_error,
        orientation_error_rad=orientation_error,
        bridge_vs_fk_position_m=bridge_position,
        bridge_vs_fk_orientation_rad=bridge_orientation,
        planning_duration_s=plan["timing"]["planning_duration_s"],
        moveit_planning_time_s=plan["timing"]["moveit_planning_time_s"],
        trajectory_duration_s=duration,
        execution_duration_s=timing["duration_s"],
        robot_moved=True,
    )


def test_planning_parameters_are_explicit_and_echoed(
    idle_robot: RobotClient,
    phantom_scene: str,
    T_base_from_phantom: Matrix,
    record_result: Callable[..., None],
) -> None:
    client = idle_robot
    target = standoff_pose(T_base_from_phantom, TARGET_IN_PHANTOM_M, APPROACHES["straight down"])
    target[2, 3] += 0.04
    leave_pose(client, target)
    start = client.state()

    defaults = client.plan(target)
    assert defaults.status == 200, defaults.body
    assert defaults.body["parameters"] == {
        "planner_id": "RRTConnectkConfigDefault",
        "planning_time_s": 2.0,
        "planning_attempts": 1,
        "velocity_scaling": 0.2,
        "acceleration_scaling": 0.2,
        "position_tolerance_m": 1.0e-4,
        "orientation_tolerance_rad": 1.0e-3,
    }

    chosen = {
        "planner_id": "RRTkConfigDefault",
        "planning_time_s": 1.5,
        "planning_attempts": 2,
        "velocity_scaling": 0.07,
        "acceleration_scaling": 0.11,
        "position_tolerance_m": 2.0e-4,
        "orientation_tolerance_rad": 2.0e-3,
    }
    explicit = client.plan(target, plan_id="explicit-parameters", **chosen)
    if explicit.status == 400 and "already in use" in explicit.body["error"]["message"]:
        # The stack was reused from an earlier run that stored this id.
        explicit = client.plan(target, **chosen)
    assert explicit.status == 200, explicit.body
    assert explicit.body["parameters"] == chosen
    check_trajectory(explicit.body, start)
    assert explicit.body["trajectory"]["duration_s"] > defaults.body["trajectory"]["duration_s"]

    unknown = client.plan(target, planner_id="NoSuchPlanner")
    assert unknown.status == 400
    assert unknown.error_code == "INVALID_INPUT"
    assert "RRTConnectkConfigDefault" in unknown.body["error"]["message"]
    record_result(
        "defaults and explicit values",
        plan_outcome="SUCCESS",
        planning_duration_s=explicit.body["timing"]["planning_duration_s"],
        moveit_planning_time_s=explicit.body["timing"]["moveit_planning_time_s"],
        trajectory_duration_s=explicit.body["trajectory"]["duration_s"],
        robot_moved=False,
    )


def test_goal_configuration_is_the_same_when_the_same_request_is_repeated(
    idle_robot: RobotClient,
    phantom_scene: str,
    T_base_from_phantom: Matrix,
    record_result: Callable[..., None],
) -> None:
    client = idle_robot
    target = standoff_pose(
        T_base_from_phantom, TARGET_IN_PHANTOM_M, APPROACHES["oblique 30 deg from -y"]
    )
    target[:3, 3] += [0.01, 0.02, 0.03]
    leave_pose(client, target)

    goals = []
    for _ in range(3):
        planned = client.plan(target)
        assert planned.status == 200, planned.body
        assert planned.body["outcome"]["goal_strategy"] == "seeded_ik_joint_goal"
        goals.append(planned.body["trajectory"]["points"][-1]["positions"])

    # The goal configuration comes from inverse kinematics seeded at the start state, which
    # is repeatable; the planner may end within its joint goal tolerance (1e-6 rad) of it.
    spread = float(np.ptp(np.asarray(goals), axis=0).max())
    assert spread < 5.0e-6
    record_result("three identical requests", plan_outcome="SUCCESS", robot_moved=False)
