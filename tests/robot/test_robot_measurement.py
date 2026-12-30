"""The measurement helper, on a two-joint arm whose answers can be written down by hand."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import pytest
from robot_measurement import measure_execution, pointing_error_m
from urdf_fk import UrdfKinematics

from mri_robot_core import geometry
from mri_robot_core.models import Point, Transform

# A slide along base_link x carrying a hinge about y; the tip is 0.12 m along the hinge
# link's z and points along it. At slide s and hinge angle a the tip is at
# (s + 0.12 sin a, 0, 0.12 cos a) with orientation Ry(a).
URDF = """<robot name="slide_and_hinge">
  <link name="base_link"/><link name="carriage"/><link name="arm"/><link name="pointer_tip"/>
  <joint name="slide" type="prismatic">
    <parent link="base_link"/><child link="carriage"/><axis xyz="1 0 0"/>
    <limit lower="-1" upper="1" velocity="1" effort="1"/>
  </joint>
  <joint name="hinge" type="revolute">
    <parent link="carriage"/><child link="arm"/><axis xyz="0 1 0"/>
    <limit lower="-3" upper="3" velocity="1" effort="1"/>
  </joint>
  <joint name="tool" type="fixed">
    <parent link="arm"/><child link="pointer_tip"/><origin xyz="0 0 0.12"/>
  </joint>
</robot>"""

COMMANDED = [
    [1.0, 0.0, 0.0, 0.3],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.12],
    [0.0, 0.0, 0.0, 1.0],
]
TARGET = (0.3, 0.0, 0.32)
SLIDE, HINGE = 0.302, 0.01


@pytest.fixture
def arm() -> UrdfKinematics:
    return UrdfKinematics(URDF)


@pytest.fixture
def plan() -> dict[str, Any]:
    return {
        "plan_id": "p-1",
        "outcome": {"success": True},
        "target": {"parent_frame": "base_link", "child_frame": "pointer_tip", "matrix": COMMANDED},
        "trajectory": {
            "joint_names": ["hinge", "slide"],
            "points": [
                {"positions": [0.4, 0.1], "time_from_start": 0.0},
                {"positions": [0.0102, 0.3015], "time_from_start": 1.0},
            ],
        },
    }


@pytest.fixture
def state() -> dict[str, Any]:
    return {"joint_names": ["slide", "hinge"], "joint_positions": [SLIDE, HINGE]}


def test_errors_match_the_hand_derivation(
    arm: UrdfKinematics, plan: dict[str, Any], state: dict[str, Any]
) -> None:
    measured = measure_execution(plan, state, arm, TARGET)
    tip = np.array([SLIDE + 0.12 * math.sin(HINGE), 0.0, 0.12 * math.cos(HINGE)])
    np.testing.assert_allclose(measured.T_base_link_from_pointer_tip[:3, 3], tip, atol=1e-15)
    assert measured.tcp_translation_error_m == pytest.approx(
        math.hypot(0.002 + 0.12 * math.sin(HINGE), 0.12 * (math.cos(HINGE) - 1.0)), abs=1e-15
    )
    assert measured.tcp_rotation_error_rad == pytest.approx(HINGE, abs=1e-12)
    # The pointer ray is the line through the hinge at (0.302, 0, 0) tilted by the hinge
    # angle; the target is 0.002 m beside the hinge and 0.32 m above it.
    assert measured.pointing_error_m == pytest.approx(
        0.002 * math.cos(HINGE) + 0.32 * math.sin(HINGE), abs=1e-15
    )
    # Joints are matched by name: hinge 0.0102 planned, 0.01 reported; slide 0.3015, 0.302.
    assert measured.final_joint_error_rad == pytest.approx(0.0005, abs=1e-15)
    assert measured.bridge_vs_fk_translation_m is None
    assert measured.bridge_vs_fk_rotation_rad is None


def test_reported_tip_pose_is_compared_with_forward_kinematics(
    arm: UrdfKinematics, plan: dict[str, Any], state: dict[str, Any]
) -> None:
    reported = arm.forward({"slide": SLIDE, "hinge": HINGE}, "base_link", "pointer_tip")
    reported[1, 3] += 0.004
    state["T_base_link_from_pointer_tip"] = {"matrix": reported.tolist()}
    measured = measure_execution(plan, state, arm, TARGET)
    assert measured.bridge_vs_fk_translation_m == pytest.approx(0.004, abs=1e-15)
    assert measured.bridge_vs_fk_rotation_rad == pytest.approx(0.0, abs=1e-12)


def test_exact_execution_has_no_error(arm: UrdfKinematics, plan: dict[str, Any]) -> None:
    state = {"joint_names": ["hinge", "slide"], "joint_positions": [0.0, 0.3]}
    measured = measure_execution(plan, state, arm, TARGET)
    assert measured.tcp_translation_error_m == 0.0
    assert measured.tcp_rotation_error_rad == 0.0
    assert measured.pointing_error_m == 0.0


def test_target_behind_the_tip_is_measured_to_the_tip() -> None:
    pose = np.array(COMMANDED)
    assert pointing_error_m(pose, (0.3, 0.0, 0.02)) == pytest.approx(0.10)
    assert pointing_error_m(pose, (0.34, 0.03, 0.02)) == pytest.approx(
        math.sqrt(0.04**2 + 0.03**2 + 0.1**2)
    )
    assert pointing_error_m(pose, (0.34, 0.03, 0.5)) == pytest.approx(0.05)


@pytest.mark.parametrize(
    ("slide", "hinge", "target"),
    [(0.302, 0.01, TARGET), (0.27, -0.6, (0.1, 0.05, 0.4)), (0.31, 2.4, (0.3, -0.02, 0.33))],
)
def test_definitions_are_those_of_the_navigation_core(
    arm: UrdfKinematics, plan: dict[str, Any], slide: float, hinge: float, target: tuple[float, ...]
) -> None:
    state = {"joint_names": ["slide", "hinge"], "joint_positions": [slide, hinge]}
    measured = measure_execution(plan, state, arm, target)

    def tip_pose(matrix: Any, name: str) -> Transform:
        return Transform.from_array(
            matrix, id=name, parent_frame="base_link", child_frame="pointer_tip", source="test"
        )

    achieved = tip_pose(measured.T_base_link_from_pointer_tip, "achieved")
    core = geometry.tcp_endpoint_error(achieved, tip_pose(np.array(COMMANDED), "commanded"))
    point = Point(id="t", label="t", frame="base_link", position_m=target)
    assert measured.tcp_translation_error_m == pytest.approx(core.translation_m, abs=1e-12)
    assert measured.tcp_rotation_error_rad == pytest.approx(core.rotation_rad, abs=1e-9)
    assert measured.pointing_error_m == pytest.approx(
        geometry.pointing_error_m(achieved, point), abs=1e-12
    )


@pytest.mark.parametrize(
    ("edit_plan", "edit_state", "target", "fragment"),
    [
        (lambda p: p["outcome"].update(success=False), None, TARGET, "not a successful plan"),
        (lambda p: p.pop("outcome"), None, TARGET, "not a successful plan"),
        (lambda p: p["target"].update(child_frame="tool0"), None, TARGET, "T_base_link_from_tool0"),
        (lambda p: p["target"].update(parent_frame="phantom"), None, TARGET, "T_phantom_from"),
        (None, None, (0.3, 0.0), "three finite coordinates"),
        (None, None, (0.3, 0.0, float("nan")), "three finite coordinates"),
        (
            None,
            lambda s: s.update(joint_names=["slide"], joint_positions=[0.3]),
            TARGET,
            "no position for the planned joint",
        ),
    ],
)
def test_unusable_input_is_refused(
    arm: UrdfKinematics,
    plan: dict[str, Any],
    state: dict[str, Any],
    edit_plan: Any,
    edit_state: Any,
    target: tuple[float, ...],
    fragment: str,
) -> None:
    plan, state = copy.deepcopy(plan), copy.deepcopy(state)
    if edit_plan is not None:
        edit_plan(plan)
    if edit_state is not None:
        edit_state(state)
    with pytest.raises(ValueError, match=fragment):
        measure_execution(plan, state, arm, target)
