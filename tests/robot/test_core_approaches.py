"""Approach poses of the navigation core, planned and executed with the tracking hardware.

The marker plate travels with the phantom and the camera stands on its post beside the
table. Both are collision objects. The poses that were reachable without them must still be
planned, executed and reached, and the pointer must end up pointing at the target.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from core_support import approach_in_base_link, target_matrix
from robot_measurement import measure_execution
from robot_support import RobotClient, leave_pose, max_joint_difference
from urdf_fk import UrdfKinematics

from mri_robot_core.geometry import PhantomSurfaces
from mri_robot_core.models import Point
from mri_robot_core.phantom_spec import load_phantom_spec
from mri_robot_core.workcell import CollisionScene, Workcell

pytestmark = pytest.mark.robot

#: A target inside the phantom body, in the phantom frame (metres). Off every axis.
TARGET_IN_PHANTOM_M = (0.012, -0.018, 0.021)

#: Target and approach direction (phantom frame, from the target outward). ``None`` leaves
#: the direction to the core's default rule; a target id names a target of the phantom.
APPROACHES: dict[str, tuple[str | None, tuple[float, float, float] | None]] = {
    "default rule, target T01": ("T01", None),
    "default rule, target T12": ("T12", None),
    "default rule, target T19": ("T19", None),
    "straight down": (None, (0.0, 0.0, 1.0)),
    "oblique 25 deg from +x": (None, (np.sin(np.radians(25.0)), 0.0, np.cos(np.radians(25.0)))),
    "oblique 30 deg from -y": (None, (0.0, -np.sin(np.radians(30.0)), np.cos(np.radians(30.0)))),
    "oblique 22 deg from -x +y": (None, (-0.26, 0.27, 0.927)),
    "oblique 35 deg from +x +y": (None, (0.21, 0.53, 0.82)),
}

POSITION_LIMIT_M = 1.0e-3
ORIENTATION_LIMIT_RAD = np.radians(1.0)
POINTING_LIMIT_M = 1.0e-3


def phantom_target(target_id: str | None) -> Point:
    if target_id is None:
        return Point(id="probe", label="probe", frame="phantom", position_m=TARGET_IN_PHANTOM_M)
    return next(point for point in load_phantom_spec().target_points() if point.id == target_id)


@pytest.mark.parametrize("name", list(APPROACHES))
def test_core_approach_is_planned_executed_and_points_at_the_target(
    idle_robot: RobotClient,
    core_cell: tuple[Workcell, PhantomSurfaces],
    core_scene: CollisionScene,
    kinematics: UrdfKinematics,
    record_result: Callable[..., None],
    name: str,
) -> None:
    client = idle_robot
    workcell, phantom = core_cell
    target_id, direction = APPROACHES[name]
    approach = approach_in_base_link(
        workcell, phantom, workcell.nominal_phantom_pose(), phantom_target(target_id), direction
    )
    assert workcell.check_workspace(approach.tcp_pose).passed
    goal = target_matrix(approach)
    leave_pose(client, goal)
    start = client.state()

    planned = client.plan(goal, scene_revision=core_scene.label)

    assert planned.status == 200, planned.body
    plan: dict[str, Any] = planned.body
    assert plan["outcome"]["success"] is True
    assert plan["scene_revision"] == core_scene.label
    assert np.allclose(np.asarray(plan["target"]["matrix"]), goal, atol=1e-12)
    assert max_joint_difference(start, client.state()) == 0.0

    cursor = client.latest_event_seq()
    started = client.execute(plan["plan_id"])
    assert started.status == 202, started.body
    duration = plan["trajectory"]["duration_s"]
    finished, _ = client.wait_execution_finished(plan["plan_id"], cursor, 2.0 * duration + 30.0)
    assert finished["state"] == "SUCCEEDED", finished
    state = client.state()
    assert state["execution"]["state"] == "SUCCEEDED"
    assert state["scene_revision"] == core_scene.label

    measured = measure_execution(plan, state, kinematics, approach.target_position_m)
    assert measured.tcp_translation_error_m < POSITION_LIMIT_M
    assert measured.tcp_rotation_error_rad < ORIENTATION_LIMIT_RAD
    assert measured.pointing_error_m < POINTING_LIMIT_M
    assert measured.final_joint_error_rad < 1.0e-3
    assert measured.bridge_vs_fk_translation_m is not None
    assert measured.bridge_vs_fk_translation_m < 1.0e-6
    assert measured.bridge_vs_fk_rotation_rad is not None
    assert measured.bridge_vs_fk_rotation_rad < 1.0e-6
    # The tip stands off the surface by the workcell's distance, outside the phantom.
    tip = measured.T_base_link_from_pointer_tip[:3, 3]
    assert np.linalg.norm(tip - approach.surface_point_m) == pytest.approx(
        workcell.default_standoff_m, abs=POSITION_LIMIT_M
    )
    record_result(
        name,
        plan_outcome="SUCCESS",
        moveit_error_code=plan["outcome"]["moveit_error_code"],
        goal_strategy=plan["outcome"]["goal_strategy"],
        final_state=state["execution"]["state"],
        position_error_m=measured.tcp_translation_error_m,
        orientation_error_rad=measured.tcp_rotation_error_rad,
        pointing_error_m=measured.pointing_error_m,
        final_joint_error_rad=measured.final_joint_error_rad,
        bridge_vs_fk_position_m=measured.bridge_vs_fk_translation_m,
        bridge_vs_fk_orientation_rad=measured.bridge_vs_fk_rotation_rad,
        planning_duration_s=plan["timing"]["planning_duration_s"],
        moveit_planning_time_s=plan["timing"]["moveit_planning_time_s"],
        trajectory_duration_s=duration,
        execution_duration_s=state["execution"]["timing"]["duration_s"],
        robot_moved=True,
    )


def test_every_phantom_target_can_be_planned_with_the_default_approach(
    idle_robot: RobotClient,
    core_cell: tuple[Workcell, PhantomSurfaces],
    core_scene: CollisionScene,
    record_result: Callable[..., None],
) -> None:
    """Every target of the phantom design, approached as the core chooses by default."""
    client = idle_robot
    workcell, phantom = core_cell
    targets = load_phantom_spec().target_points()
    assert len(targets) >= 20
    start = client.state()
    refused: dict[str, Any] = {}
    slowest = 0.0
    for target in targets:
        approach = approach_in_base_link(workcell, phantom, workcell.nominal_phantom_pose(), target)
        reply = client.plan(target_matrix(approach), scene_revision=core_scene.label)
        if reply.status != 200:
            refused[target.id] = reply.body
            continue
        slowest = max(slowest, reply.body["timing"]["planning_duration_s"])
    assert refused == {}
    assert max_joint_difference(start, client.state()) == 0.0
    record_result(
        f"default approach to all {len(targets)} phantom targets",
        plan_outcome="SUCCESS",
        planning_duration_s=slowest,
        robot_moved=False,
    )
