"""Where an executed plan left the pointer, measured without trusting the planner.

:func:`measure_execution` takes a plan document of the robot bridge and the ``/v1/state``
document read after the execution ended. The achieved pose of the pointer tip is computed
from the reported joint angles alone, with the URDF forward kinematics of ``urdf_fk``; the
pose the bridge reports is only compared with it.

To import this module from outside this folder, put ``tests/robot`` on ``sys.path``; it
needs ``urdf_fk`` from the same folder and NumPy, nothing from ROS.

Definitions (metres and radians, everything in ``base_link``):

* TCP endpoint error: distance between the achieved and the commanded tip position, and
  the angle of the rotation between the two tip orientations.
* Pointing error: distance from the target to the achieved pointer ray, which starts at
  the tip and runs along ``pointer_tip +z``. For a target behind the tip this is the
  distance to the tip, so a pointer facing away cannot score well.

These are the definitions of ``mri_robot_core.geometry.tcp_endpoint_error`` and
``pointing_error_m``; a test holds the two against each other.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from urdf_fk import Matrix, UrdfKinematics, pose_error

BASE_FRAME = "base_link"
TIP_FRAME = "pointer_tip"


@dataclass(frozen=True)
class ExecutionMeasurement:
    """Errors of one executed plan. Lengths in metres, angles in radians.

    ``tcp_translation_error_m`` and ``tcp_rotation_error_rad`` compare the tip pose from
    forward kinematics with the commanded pose. ``pointing_error_m`` is the distance from
    the target to the achieved pointer ray. ``final_joint_error_rad`` is the largest
    difference between the reported joints and the last point of the planned trajectory.
    ``bridge_vs_fk_*`` compare the tip pose the bridge reports with forward kinematics and
    are ``None`` when the state document carries no such pose.
    ``T_base_link_from_pointer_tip`` is the achieved pose from forward kinematics.
    """

    tcp_translation_error_m: float
    tcp_rotation_error_rad: float
    pointing_error_m: float
    final_joint_error_rad: float
    bridge_vs_fk_translation_m: float | None
    bridge_vs_fk_rotation_rad: float | None
    T_base_link_from_pointer_tip: Matrix


def pointing_error_m(
    T_base_link_from_pointer_tip: Matrix, target_base_link_m: Sequence[float] | Matrix
) -> float:
    """Distance in metres from a target to the pointer ray of a tip pose."""
    origin = T_base_link_from_pointer_tip[:3, 3]
    direction = T_base_link_from_pointer_tip[:3, 2] / np.linalg.norm(
        T_base_link_from_pointer_tip[:3, 2]
    )
    offset = np.asarray(target_base_link_m, dtype=np.float64) - origin
    along = max(float(offset @ direction), 0.0)
    return float(np.linalg.norm(offset - along * direction))


def _commanded_pose(plan: Mapping[str, Any]) -> Matrix:
    outcome = plan.get("outcome")
    if not isinstance(outcome, Mapping) or outcome.get("success") is not True:
        raise ValueError("the plan document is not a successful plan; there is nothing to measure")
    target = plan["target"]
    if (target["parent_frame"], target["child_frame"]) != (BASE_FRAME, TIP_FRAME):
        raise ValueError(
            f"the plan's target is T_{target['parent_frame']}_from_{target['child_frame']}, "
            f"not T_{BASE_FRAME}_from_{TIP_FRAME}"
        )
    return np.asarray(target["matrix"], dtype=np.float64)


def _final_joint_error(plan: Mapping[str, Any], joints: Mapping[str, float]) -> float:
    trajectory = plan["trajectory"]
    planned = dict(
        zip(trajectory["joint_names"], trajectory["points"][-1]["positions"], strict=True)
    )
    missing = sorted(set(planned) - set(joints))
    if missing:
        raise ValueError(f"the state document has no position for the planned joint(s) {missing}")
    return max(abs(float(joints[name]) - float(value)) for name, value in planned.items())


def measure_execution(
    plan: Mapping[str, Any],
    final_state: Mapping[str, Any],
    kinematics: UrdfKinematics,
    target_base_link_m: Sequence[float] | Matrix,
) -> ExecutionMeasurement:
    """Measure where an executed plan left the pointer tip.

    ``plan`` is the body of a successful ``POST /v1/plans`` reply, ``final_state`` the body
    of ``GET /v1/state`` read after the execution finished, ``kinematics`` the forward
    kinematics of the robot description the stack loaded, and ``target_base_link_m`` the
    internal target the pointer should point at, in ``base_link``, metres.

    Raises ``ValueError`` when the plan did not succeed, its target is not
    ``T_base_link_from_pointer_tip``, the target is not three finite numbers, or the state
    lacks a planned joint.
    """
    commanded = _commanded_pose(plan)
    target = np.asarray(target_base_link_m, dtype=np.float64)
    if target.shape != (3,) or not np.all(np.isfinite(target)):
        raise ValueError("the target must be three finite coordinates in base_link, metres")
    joints = dict(zip(final_state["joint_names"], final_state["joint_positions"], strict=True))
    joint_error = _final_joint_error(plan, joints)
    achieved = kinematics.forward(joints, BASE_FRAME, TIP_FRAME)
    translation_error, rotation_error = pose_error(achieved, commanded)
    reported = final_state.get(f"T_{BASE_FRAME}_from_{TIP_FRAME}")
    bridge_translation: float | None = None
    bridge_rotation: float | None = None
    if reported is not None:
        bridge_translation, bridge_rotation = pose_error(
            np.asarray(reported["matrix"], dtype=np.float64), achieved
        )
    return ExecutionMeasurement(
        tcp_translation_error_m=translation_error,
        tcp_rotation_error_rad=rotation_error,
        pointing_error_m=pointing_error_m(achieved, target),
        final_joint_error_rad=joint_error,
        bridge_vs_fk_translation_m=bridge_translation,
        bridge_vs_fk_rotation_rad=bridge_rotation,
        T_base_link_from_pointer_tip=achieved,
    )
