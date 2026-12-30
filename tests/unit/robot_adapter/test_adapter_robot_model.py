"""The robot model document, built from a small description with hand-derived answers."""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

# flange -> wrist_plate: 0.03 m along x, quarter turn about z.
# wrist_plate -> tip: 0.10 m along the plate's y, quarter turn about x.
# So the tip origin is at (0.03, 0, 0) + Rz(90 deg) (0, 0.10, 0) = (-0.07, 0, 0) in flange.
URDF = """<robot name="two_link">
  <link name="base"/>
  <link name="arm">
    <collision>
      <origin xyz="0.01 0.02 0.03" rpy="0 0 1.5707963267948966"/>
      <geometry>
        <mesh filename="package://two_link_description/meshes/arm.STL"
              scale="0.001 0.001 0.001"/>
      </geometry>
    </collision>
    <collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision>
    <collision><geometry><mesh filename="file:///opt/meshes/guard.dae"/></geometry></collision>
  </link>
  <link name="flange"/>
  <link name="wrist_plate"/>
  <link name="tip"/>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="arm"/>
    <limit lower="-3.1" upper="2.9" velocity="1.5" effort="10"/>
  </joint>
  <joint name="slide" type="prismatic">
    <parent link="arm"/><child link="flange"/>
    <limit lower="0" upper="0.2" velocity="0.1" effort="10"/>
  </joint>
  <joint name="plate_mount" type="fixed">
    <parent link="flange"/><child link="wrist_plate"/>
    <origin xyz="0.03 0 0" rpy="0 0 1.5707963267948966"/>
  </joint>
  <joint name="tip_mount" type="fixed">
    <parent link="wrist_plate"/><child link="tip"/>
    <origin xyz="0 0.10 0" rpy="1.5707963267948966 0 0"/>
  </joint>
  <ros2_control name="two_link_system" type="system">
    <hardware><plugin>mock_components/GenericSystem</plugin></hardware>
  </ros2_control>
</robot>"""

T_FLANGE_FROM_TIP = [
    [0.0, 0.0, 1.0, -0.07],
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]


def share(package: str) -> str:
    return f"/opt/share/{package}"


def build(robot_model: ModuleType) -> dict:
    return robot_model.build_robot_model(
        URDF, share, base_frame="base", tip_frame="tip", flange_frame="flange"
    )


def test_fixed_chain_gives_the_tool_transform(robot_model: ModuleType) -> None:
    root = ET.fromstring(URDF)
    np.testing.assert_allclose(
        robot_model.fixed_transform(root, "flange", "tip"), T_FLANGE_FROM_TIP, atol=1e-15
    )
    np.testing.assert_array_equal(robot_model.fixed_transform(root, "tip", "tip"), np.eye(4))
    # A movable joint in between means the transform is not a constant.
    assert robot_model.fixed_transform(root, "arm", "tip") is None
    assert robot_model.fixed_transform(root, "nowhere", "tip") is None


def test_model_document(robot_model: ModuleType) -> None:
    model = build(robot_model)
    assert model["robot_name"] == "two_link"
    assert (model["base_frame"], model["tip_frame"], model["flange_frame"]) == (
        "base",
        "tip",
        "flange",
    )
    assert model["urdf_sha256"] == hashlib.sha256(URDF.encode("utf-8")).hexdigest()
    assert model["link_names"] == ["base", "arm", "flange", "wrist_plate", "tip"]
    assert model["movable_joint_names"] == ["shoulder", "slide"]
    assert model["hardware"] == [
        {"name": "two_link_system", "type": "system", "plugin": "mock_components/GenericSystem"}
    ]
    joints = {joint["name"]: joint for joint in model["joints"]}
    assert joints["shoulder"] == {
        "name": "shoulder",
        "type": "revolute",
        "parent_link": "base",
        "child_link": "arm",
        "limits": {"lower": -3.1, "upper": 2.9, "velocity": 1.5},
    }
    assert "limits" not in joints["tip_mount"]
    tool = model["T_tool0_from_pointer_tip"]
    assert (tool["parent_frame"], tool["child_frame"]) == ("flange", "tip")
    np.testing.assert_allclose(tool["matrix"], T_FLANGE_FROM_TIP, atol=1e-15)


def test_collision_meshes_are_listed_with_their_placement(robot_model: ModuleType) -> None:
    arm = next(link for link in build(robot_model)["links"] if link["name"] == "arm")
    first, second = arm["meshes"]
    assert Path(first["path"]).as_posix() == "/opt/share/two_link_description/meshes/arm.STL"
    assert (first["format"], first["unit"], first["source"]) == ("stl", "m", "collision")
    assert first["scale"] == [0.001, 0.001, 0.001]
    assert first["exists"] is False
    placement = first["T_link_from_mesh"]
    assert (placement["parent_frame"], placement["child_frame"]) == ("arm", "arm/collision_mesh_0")
    np.testing.assert_allclose(
        placement["matrix"],
        [
            [0.0, -1.0, 0.0, 0.01],
            [1.0, 0.0, 0.0, 0.02],
            [0.0, 0.0, 1.0, 0.03],
            [0.0, 0.0, 0.0, 1.0],
        ],
        atol=1e-15,
    )
    # The box between the two meshes is skipped, and the index is the collision's own.
    assert second["T_link_from_mesh"]["child_frame"] == "arm/collision_mesh_2"
    assert (second["path"], second["format"], second["scale"]) == (
        "/opt/meshes/guard.dae",
        "dae",
        [1.0, 1.0, 1.0],
    )


def test_mesh_that_exists_is_reported(robot_model: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "meshes").mkdir()
    (tmp_path / "meshes" / "arm.STL").write_bytes(b"solid arm\nendsolid arm\n")
    model = robot_model.build_robot_model(
        URDF, lambda package: str(tmp_path), base_frame="base", tip_frame="tip"
    )
    arm = next(link for link in model["links"] if link["name"] == "arm")
    assert arm["meshes"][0]["exists"] is True
    # With the default flange name there is no such link, so no tool transform.
    assert model["flange_frame"] == "tool0"
    assert model["T_tool0_from_pointer_tip"] is None


@pytest.mark.parametrize(
    ("uri", "path"),
    [
        (
            "package://ur_description/meshes/ur5e/collision/base.stl",
            "/opt/share/ur_description/meshes/ur5e/collision/base.stl",
        ),
        ("file:///tmp/a b/tool.stl", "/tmp/a b/tool.stl"),
        ("/abs/tool.stl", "/abs/tool.stl"),
    ],
)
def test_mesh_uri(robot_model: ModuleType, uri: str, path: str) -> None:
    assert Path(robot_model.resolve_mesh_path(uri, share)).as_posix() == path


def test_tool_calibration_is_compared_with_the_description(robot_model: ModuleType) -> None:
    calibration = {
        "calibration_id": "pointer-test",
        "calibration_version": 2,
        "kind": "nominal_design_values",
        "parent_frame": "flange",
        "child_frame": "tip",
        "pointing_axis_in_pointer_tip": [0, 0, 1],
        "T_tool0_from_pointer_tip": T_FLANGE_FROM_TIP,
    }
    loaded = build(robot_model)["T_tool0_from_pointer_tip"]
    document = robot_model.tool_calibration_json(calibration, loaded, "/etc/tool.yaml")
    assert document["consistent_with_loaded_urdf"] is True
    assert (document["calibration_id"], document["calibration_version"]) == ("pointer-test", "2")
    assert document["source_file"] == "/etc/tool.yaml"
    assert document["pointing_axis_in_pointer_tip"] == [0.0, 0.0, 1.0]
    assert document["T_tool0_from_pointer_tip"]["matrix"] == T_FLANGE_FROM_TIP

    longer = [list(row) for row in T_FLANGE_FROM_TIP]
    longer[0][3] -= 1.0e-6
    moved = robot_model.tool_calibration_json(
        {**calibration, "T_tool0_from_pointer_tip": longer}, loaded, "/etc/tool.yaml"
    )
    assert moved["consistent_with_loaded_urdf"] is False
    missing = robot_model.tool_calibration_json(calibration, None, "/etc/tool.yaml")
    assert missing["consistent_with_loaded_urdf"] is False
