"""Health, state and robot model as reported by the running stack."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from robot_support import (
    BASE_FRAME,
    TEST_DOMAIN,
    TIP_FRAME,
    RobotClient,
    joint_map,
    matrix_of,
)
from urdf_fk import UrdfKinematics, pose_error

pytestmark = pytest.mark.robot

MOCK_PLUGIN = "mock_components/GenericSystem"
EXECUTION_STATES = {
    "PLANNING",
    "READY",
    "EXECUTING",
    "STOPPING",
    "STOPPED",
    "SUCCEEDED",
    "ABORTED",
    "UNKNOWN",
}
ARM_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]


def test_health_reports_the_mock_backend(
    idle_robot: RobotClient, record_result: Callable[..., None]
) -> None:
    health = idle_robot.get("/v1/health")

    assert health["ready"] is True
    assert health["not_ready_reasons"] == []
    assert health["api_version"] == "v1"
    assert health["ros"]["distro"] == "humble"
    assert health["ros"]["domain_id"] == TEST_DOMAIN
    assert health["ros"]["localhost_only"] is True

    backend = health["backend"]
    assert backend["verified"] is True
    assert backend["expected_hardware_plugin"] == MOCK_PLUGIN
    assert backend["hardware_plugin"] == MOCK_PLUGIN
    # Both sources are checked: the description that was loaded, and what is running.
    assert [item["plugin"] for item in backend["description_hardware"]] == [MOCK_PLUGIN]
    assert [item["plugin"] for item in backend["hardware_components"]] == [MOCK_PLUGIN]
    assert backend["hardware_components"][0]["state"] == "active"

    assert health["move_group_ready"] is True
    assert health["controllers_ready"] is True
    assert set(health["active_controllers"]) >= {
        "joint_state_broadcaster",
        "joint_trajectory_controller",
    }
    assert health["robot_state_known"] is True
    assert health["scene_loaded"] is True
    assert "RRTConnectkConfigDefault" in health["planner_ids"]
    record_result("health", final_state="ready")


def test_state_is_known_and_complete(
    idle_robot: RobotClient, robot_model: dict[str, Any], record_result: Callable[..., None]
) -> None:
    state = idle_robot.state()

    assert state["robot_state_known"] is True
    assert state["joint_names"] == ARM_JOINTS
    assert len(state["joint_positions"]) == 6
    assert len(state["joint_velocities"]) == 6
    assert np.all(np.isfinite(state["joint_positions"]))
    assert 0.0 <= state["joint_state_age_s"] < 0.5
    assert state["stamp"]["mono_raw_ns"] > 0
    assert state["joint_state_mono_raw_ns"] <= state["stamp"]["mono_raw_ns"]
    assert state["execution"]["state"] in EXECUTION_STATES
    assert state["execution"]["state"] != "UNKNOWN"
    assert state["scene_revision"]

    tip = state[f"T_{BASE_FRAME}_from_{TIP_FRAME}"]
    assert (tip["parent_frame"], tip["child_frame"]) == (BASE_FRAME, TIP_FRAME)
    assert tip["translation_unit"] == "m"
    expected_keys = {f"T_{BASE_FRAME}_from_{name}" for name in robot_model["link_names"]}
    assert set(state["link_transforms"]) == expected_keys
    for key, transform in state["link_transforms"].items():
        matrix = matrix_of(transform)
        assert key == f"T_{transform['parent_frame']}_from_{transform['child_frame']}"
        assert np.allclose(matrix[:3, :3] @ matrix[:3, :3].T, np.eye(3), atol=1e-9)
        assert np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0])
    record_result("state", final_state=state["execution"]["state"])


def test_reported_link_poses_match_independent_forward_kinematics(
    idle_robot: RobotClient,
    kinematics: UrdfKinematics,
    robot_model: dict[str, Any],
    record_result: Callable[..., None],
) -> None:
    state = idle_robot.state()
    joints = joint_map(state)

    worst_position = 0.0
    worst_rotation = 0.0
    for name in robot_model["link_names"]:
        reported = matrix_of(state["link_transforms"][f"T_{BASE_FRAME}_from_{name}"])
        computed = kinematics.relative(joints, BASE_FRAME, name)
        position_error, rotation_error = pose_error(reported, computed)
        worst_position = max(worst_position, position_error)
        worst_rotation = max(worst_rotation, rotation_error)
    assert worst_position < 1.0e-6
    assert worst_rotation < 1.0e-6
    record_result(
        "all links",
        bridge_vs_fk_position_m=worst_position,
        bridge_vs_fk_orientation_rad=worst_rotation,
    )


def test_robot_model_gives_local_meshes_and_tool_calibration(
    robot_model: dict[str, Any], kinematics: UrdfKinematics, record_result: Callable[..., None]
) -> None:
    assert robot_model["base_frame"] == BASE_FRAME
    assert robot_model["tip_frame"] == TIP_FRAME
    assert robot_model["movable_joint_names"] == ARM_JOINTS
    assert [item["plugin"] for item in robot_model["hardware"]] == [MOCK_PLUGIN]

    links = {link["name"]: link for link in robot_model["links"]}
    assert list(links) == robot_model["link_names"]
    with_meshes = {name for name, link in links.items() if link["meshes"]}
    assert with_meshes == {
        "base_link_inertia",
        "shoulder_link",
        "upper_arm_link",
        "forearm_link",
        "wrist_1_link",
        "wrist_2_link",
        "wrist_3_link",
        "pointer_tool",
    }
    for name in with_meshes:
        for mesh in links[name]["meshes"]:
            path = Path(mesh["path"])
            assert path.is_absolute()
            assert path.is_file(), f"mesh file of {name} is missing: {path}"
            assert path.suffix.lower() == ".stl"
            assert mesh["unit"] == "m"
            transform = mesh["T_link_from_mesh"]
            assert transform["parent_frame"] == name
            rotation = matrix_of(transform)[:3, :3]
            assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-9)
    assert Path(links["pointer_tool"]["meshes"][0]["path"]).name == "pointer_tool.stl"
    assert "/ur_description/meshes/ur5e/collision/" in links["forearm_link"]["meshes"][0]["path"]

    # The exported tool calibration is the transform the URDF really contains.
    calibration = robot_model["tool_calibration"]
    T_tool0_from_tip = matrix_of(calibration["T_tool0_from_pointer_tip"])
    assert np.allclose(T_tool0_from_tip[:3, 3], [0.0, 0.0, 0.12], atol=1e-12)
    assert calibration["pointing_axis_in_pointer_tip"] == [0.0, 0.0, 1.0]
    assert calibration["calibration_version"]
    from_urdf = kinematics.forward({}, "tool0", TIP_FRAME)
    assert np.allclose(from_urdf, T_tool0_from_tip, atol=1e-12)
    record_result("robot model")
