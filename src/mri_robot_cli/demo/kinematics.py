"""Forward kinematics from the robot's URDF text, independent of ROS and MoveIt.

The demonstration checks where the pointer tip went from the joint angles the robot
reports. The pose the bridge and the service report comes from the same robot stack that
planned the motion, so it is not used for that check. This module reads the URDF with the
standard library and multiplies the joint transforms with NumPy.

Lengths are metres and angles radians. ``T_A_from_B`` maps column vectors in B into A.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from mri_robot_core.errors import CortexNavError, ErrorCode

__all__ = ["UrdfChain"]

Matrix = NDArray[np.float64]

_TURNING = ("revolute", "continuous")


def _numbers(element: ET.Element | None, name: str, default: str) -> Matrix:
    text = default if element is None else element.get(name, default)
    return np.array([float(part) for part in text.split()], dtype=np.float64)


def _rotation_about(axis: Matrix, angle_rad: float) -> Matrix:
    """Rotation about a unit axis, from the unit quaternion of the half angle."""
    w = float(np.cos(angle_rad / 2.0))
    x, y, z = np.sin(angle_rad / 2.0) * axis
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _origin(element: ET.Element | None) -> Matrix:
    """The 4x4 transform of a URDF ``<origin>``: fixed-axis roll, pitch, yaw, then shift."""
    roll, pitch, yaw = _numbers(element, "rpy", "0 0 0")
    x_axis, y_axis, z_axis = np.eye(3)
    transform = np.eye(4)
    transform[:3, :3] = (
        _rotation_about(z_axis, float(yaw))
        @ _rotation_about(y_axis, float(pitch))
        @ _rotation_about(x_axis, float(roll))
    )
    transform[:3, 3] = _numbers(element, "xyz", "0 0 0")
    return transform


@dataclass(frozen=True)
class _Joint:
    name: str
    kind: str
    parent: str
    child: str
    origin: Matrix
    axis: Matrix


def _description_error(message: str) -> CortexNavError:
    return CortexNavError(ErrorCode.INVALID_INPUT, message, "robot_description")


def _read_joint(element: ET.Element) -> _Joint:
    name, kind = element.get("name", ""), element.get("type", "")
    parent, child = element.find("parent"), element.find("child")
    if parent is None or child is None:
        raise _description_error(f"Joint {name!r} of the robot description names no two links.")
    axis = _numbers(element.find("axis"), "xyz", "1 0 0")
    length = float(np.linalg.norm(axis))
    if kind != "fixed" and length == 0.0:
        raise _description_error(f"Joint {name!r} of the robot description has no axis.")
    return _Joint(
        name=name,
        kind=kind,
        parent=parent.get("link", ""),
        child=child.get("link", ""),
        origin=_origin(element.find("origin")),
        axis=axis / length if length > 0.0 else axis,
    )


class UrdfChain:
    """The joints between two links of a URDF, and forward kinematics along them."""

    def __init__(self, urdf_xml: str, base_link: str, tip_link: str) -> None:
        """Read the chain from ``base_link`` down to ``tip_link``.

        Raises ``CortexNavError(INVALID_INPUT)`` when the text is not a URDF, the links are
        not connected, or a joint on the way is of a kind this module does not compute.
        """
        try:
            root = ET.fromstring(urdf_xml)
        except ET.ParseError as exc:
            raise _description_error(f"The robot description is not valid XML: {exc}.") from exc
        by_child = {joint.child: joint for joint in map(_read_joint, root.findall("joint"))}
        joints: list[_Joint] = []
        link = tip_link
        while link != base_link:
            joint = by_child.get(link)
            if joint is None or len(joints) > len(by_child):
                raise _description_error(
                    f"The robot description has no chain from {base_link!r} to {tip_link!r}."
                )
            if joint.kind not in (*_TURNING, "prismatic", "fixed"):
                raise _description_error(
                    f"Joint {joint.name!r} is of kind {joint.kind!r}, which is not supported."
                )
            joints.append(joint)
            link = joint.parent
        self._joints = tuple(reversed(joints))

    @property
    def movable_joint_names(self) -> tuple[str, ...]:
        """The joints whose positions :meth:`tip_pose` needs, from base to tip."""
        return tuple(joint.name for joint in self._joints if joint.kind != "fixed")

    def tip_pose(self, positions: Mapping[str, float]) -> Matrix:
        """``T_<base_link>_from_<tip_link>`` for joint positions in radians or metres.

        A joint without a position is an error, never an assumed zero.
        """
        missing = [name for name in self.movable_joint_names if name not in positions]
        if missing:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"No position was reported for the joint(s) {', '.join(missing)}.",
                "robot_state.joints",
            )
        pose = np.eye(4)
        for joint in self._joints:
            motion = np.eye(4)
            if joint.kind in _TURNING:
                motion[:3, :3] = _rotation_about(joint.axis, float(positions[joint.name]))
            elif joint.kind == "prismatic":
                motion[:3, 3] = joint.axis * float(positions[joint.name])
            pose = pose @ joint.origin @ motion
        return pose
