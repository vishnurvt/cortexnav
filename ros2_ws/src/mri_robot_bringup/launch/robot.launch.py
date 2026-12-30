# Copyright 2026 CortexNav contributors
# SPDX-License-Identifier: Apache-2.0
"""Start the CortexNav robot stack on ros2_control mock hardware.

Processes: the clock publisher, ros2_control_node with the mock hardware,
joint_state_broadcaster, joint_trajectory_controller, robot_state_publisher, move_group,
the MoveIt bridge node, the loopback HTTP adapter and, when asked, RViz.

ROS time: every node runs with use_sim_time and takes its time from /clock, which the
clock publisher drives from CLOCK_MONOTONIC_RAW. Trajectory execution follows ROS time, so
it must not follow a wall clock that can be stepped.

Arguments:
    rviz:=true|false   start RViz (default false)
    domain:=<n>        ROS_DOMAIN_ID for every process (default 77)
    http_port:=<n>     port of the HTTP adapter on 127.0.0.1 (default 8766)

There is no argument that selects the hardware. The robot description is fixed to
mock_components/GenericSystem, and the launch refuses to start if the processed
description names any other hardware plugin.
"""

import math
import os
import xml.etree.ElementTree as ET

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
    Shutdown,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

MOCK_HARDWARE_PLUGIN = "mock_components/GenericSystem"


def load_yaml(package_share, relative_path):
    """Read a YAML file from a package share directory."""
    with open(os.path.join(package_share, relative_path), encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def assert_mock_hardware(urdf_xml):
    """Refuse to launch unless every ros2_control block uses the mock hardware plugin."""
    root = ET.fromstring(urdf_xml)
    blocks = root.findall("ros2_control")
    if not blocks:
        raise RuntimeError("the robot description has no ros2_control block; refusing to launch")
    for block in blocks:
        plugins = [(plugin.text or "").strip() for plugin in block.findall("hardware/plugin")]
        if plugins != [MOCK_HARDWARE_PLUGIN]:
            raise RuntimeError(
                "refusing to launch: ros2_control block '{}' declares hardware plugin(s) {}; "
                "only {} is allowed".format(block.get("name"), plugins, MOCK_HARDWARE_PLUGIN)
            )


def quaternion_from_rpy(roll, pitch, yaw):
    """Quaternion (x, y, z, w) of fixed-axis roll, pitch, yaw in radians."""
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def default_scene_parameters(workcell):
    """Turn the default workcell file into the bridge node's default_scene parameters."""
    if workcell.get("frame_id") != "base_link":
        raise RuntimeError("the default workcell must be expressed in base_link")
    scene = {"revision": str(workcell["scene_revision"]), "object_ids": []}
    for item in workcell["objects"]:
        kind = item["type"]
        if kind == "box":
            dimensions = [float(v) for v in item["size_m"]]
        elif kind == "cylinder":
            dimensions = [float(item["radius_m"]), float(item["height_m"])]
        elif kind == "sphere":
            dimensions = [float(item["radius_m"])]
        else:
            raise RuntimeError(
                "default workcell object '{}' has unsupported type '{}'".format(item["id"], kind)
            )
        scene["object_ids"].append(str(item["id"]))
        scene[str(item["id"])] = {
            "type": kind,
            "dimensions": dimensions,
            "position": [float(v) for v in item["translation_m"]],
            "orientation_xyzw": quaternion_from_rpy(*[float(v) for v in item["rotation_rpy_rad"]]),
            "allowed_base_contact": bool(item.get("allowed_base_contact", False)),
        }
    return {"default_scene": scene}


def launch_setup(context, *args, **kwargs):
    description_share = get_package_share_directory("mri_robot_description")
    bringup_share = get_package_share_directory("mri_robot_bringup")

    urdf_xml = xacro.process_file(
        os.path.join(description_share, "urdf", "cortexnav_ur5e.urdf.xacro")
    ).toxml()
    assert_mock_hardware(urdf_xml)
    with open(
        os.path.join(description_share, "srdf", "cortexnav_ur5e.srdf"), encoding="utf-8"
    ) as handle:
        srdf_xml = handle.read()

    robot_description = {"robot_description": ParameterValue(urdf_xml, value_type=str)}
    robot_description_semantic = {
        "robot_description_semantic": ParameterValue(srdf_xml, value_type=str)
    }
    kinematics = {
        "robot_description_kinematics": load_yaml(description_share, "config/kinematics.yaml")
    }
    joint_limits = {
        "robot_description_planning": load_yaml(description_share, "config/joint_limits.yaml")
    }
    planning_pipeline = {
        "planning_pipelines": ["ompl"],
        "default_planning_pipeline": "ompl",
        "ompl": load_yaml(description_share, "config/ompl_planning.yaml"),
    }
    moveit_controllers = load_yaml(description_share, "config/moveit_controllers.yaml")
    scene_monitor = {
        "publish_planning_scene": True,
        "publish_geometry_updates": True,
        "publish_state_updates": True,
        "publish_transforms_updates": True,
        "publish_robot_description_semantic": True,
    }
    default_scene = default_scene_parameters(
        load_yaml(description_share, "config/workcell_default.yaml")
    )
    ros2_controllers = os.path.join(description_share, "config", "ros2_controllers.yaml")
    bridge_parameters = os.path.join(bringup_share, "config", "bridge.yaml")
    rviz_config = os.path.join(bringup_share, "rviz", "cortexnav.rviz")
    sim_time = {"use_sim_time": True}

    clock = Node(
        package="mri_robot_bridge",
        executable="raw_clock_publisher",
        parameters=[{"rate_hz": 500.0, "use_sim_time": False}],
        output="screen",
        on_exit=Shutdown(reason="the clock publisher exited"),
    )

    control_node = Node(
        package="controller_manager",
        executable="ros2_control_node",
        parameters=[robot_description, ros2_controllers, sim_time],
        output="screen",
        on_exit=Shutdown(reason="ros2_control_node exited"),
    )
    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[robot_description, sim_time],
        output="screen",
    )
    joint_state_broadcaster_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "joint_state_broadcaster",
            "--controller-manager",
            "/controller_manager",
            "--controller-manager-timeout",
            "60",
        ],
        output="screen",
    )
    trajectory_controller_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "joint_trajectory_controller",
            "--controller-manager",
            "/controller_manager",
            "--controller-manager-timeout",
            "60",
        ],
        output="screen",
    )
    # The trajectory controller starts once the state broadcaster is active.
    spawn_trajectory_controller = RegisterEventHandler(
        OnProcessExit(
            target_action=joint_state_broadcaster_spawner, on_exit=[trajectory_controller_spawner]
        )
    )
    move_group = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        parameters=[
            robot_description,
            robot_description_semantic,
            kinematics,
            joint_limits,
            planning_pipeline,
            moveit_controllers,
            scene_monitor,
            sim_time,
        ],
        output="screen",
        on_exit=Shutdown(reason="move_group exited"),
    )
    bridge = Node(
        package="mri_robot_bridge",
        executable="bridge_node",
        parameters=[
            robot_description,
            robot_description_semantic,
            kinematics,
            joint_limits,
            bridge_parameters,
            default_scene,
            sim_time,
        ],
        output="screen",
        on_exit=Shutdown(reason="the bridge node exited"),
    )
    adapter = Node(
        package="mri_robot_bridge",
        executable="http_adapter",
        # The adapter measures with CLOCK_MONOTONIC_RAW and does not need /clock.
        parameters=[{"port": ParameterValue(LaunchConfiguration("http_port"), value_type=int)}],
        output="screen",
        on_exit=Shutdown(reason="the HTTP adapter exited"),
    )
    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2_cortexnav",
        arguments=["-d", rviz_config],
        parameters=[
            robot_description,
            robot_description_semantic,
            kinematics,
            joint_limits,
            sim_time,
        ],
        output="log",
        condition=IfCondition(LaunchConfiguration("rviz")),
    )
    return [
        clock,
        control_node,
        robot_state_publisher,
        joint_state_broadcaster_spawner,
        spawn_trajectory_controller,
        move_group,
        bridge,
        adapter,
        rviz,
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "rviz", default_value="false", choices=["true", "false"], description="Start RViz."
            ),
            DeclareLaunchArgument(
                "domain", default_value="77", description="ROS_DOMAIN_ID for every process."
            ),
            DeclareLaunchArgument(
                "http_port",
                default_value="8766",
                description="Port of the HTTP adapter on 127.0.0.1.",
            ),
            # Every process stays on the loopback interface, in its own ROS domain.
            SetEnvironmentVariable("ROS_LOCALHOST_ONLY", "1"),
            SetEnvironmentVariable("ROS_DOMAIN_ID", LaunchConfiguration("domain")),
            OpaqueFunction(function=launch_setup),
        ]
    )
