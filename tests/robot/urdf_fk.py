"""Forward kinematics from a processed URDF, written for the robot acceptance tests.

This module is deliberately independent of ROS and MoveIt: it parses the URDF text with the
standard library and composes joint transforms with NumPy. The tests use it to check where
the pointer tip really is for a set of reported joint angles, instead of trusting the pose
the bridge reports.

Conventions: column vectors; ``T_parent_from_child`` maps a point expressed in the child
frame into the parent frame. Lengths are metres, angles are radians.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float64]


@dataclass(frozen=True)
class Joint:
    """One URDF joint.

    ``origin`` is ``T_parent_link_from_joint_frame`` at zero joint value (metres). ``axis``
    is the unit joint axis expressed in the joint frame.
    """

    name: str
    kind: str
    parent: str
    child: str
    origin: Matrix
    axis: NDArray[np.float64]
    lower: float | None
    upper: float | None


def rpy_to_rotation(roll: float, pitch: float, yaw: float) -> Matrix:
    """Rotation for URDF fixed-axis roll, pitch, yaw (radians): ``Rz(yaw) Ry(pitch) Rx(roll)``."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def axis_angle_to_rotation(axis: NDArray[np.float64], angle: float) -> Matrix:
    """Rodrigues rotation about a unit axis by ``angle`` radians."""
    x, y, z = axis
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def homogeneous(rotation: Matrix, translation: Sequence[float] | Matrix) -> Matrix:
    """Assemble a 4x4 rigid transform from a rotation and a translation in metres."""
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = np.asarray(translation, dtype=np.float64)
    return out


def origin_to_matrix(element: ET.Element | None) -> Matrix:
    """Convert a URDF ``<origin xyz rpy>`` element to a 4x4 transform (identity when absent)."""
    if element is None:
        return np.eye(4)
    xyz = [float(v) for v in element.get("xyz", "0 0 0").split()]
    rpy = [float(v) for v in element.get("rpy", "0 0 0").split()]
    return homogeneous(rpy_to_rotation(*rpy), xyz)


class UrdfKinematics:
    """Kinematic tree of a URDF with forward kinematics between any two links."""

    def __init__(self, urdf_xml: str) -> None:
        root = ET.fromstring(urdf_xml)
        self.robot_name: str = root.get("name", "")
        self.links: list[str] = [link.get("name", "") for link in root.findall("link")]
        self.joints: dict[str, Joint] = {}
        self._parent_joint: dict[str, Joint] = {}
        for element in root.findall("joint"):
            joint = self._parse_joint(element)
            self.joints[joint.name] = joint
            self._parent_joint[joint.child] = joint

    @staticmethod
    def _parse_joint(element: ET.Element) -> Joint:
        axis_element = element.find("axis")
        axis_text = axis_element.get("xyz", "1 0 0") if axis_element is not None else "1 0 0"
        axis = np.array([float(v) for v in axis_text.split()], dtype=np.float64)
        norm = float(np.linalg.norm(axis))
        if norm > 0.0:
            axis = axis / norm
        limit = element.find("limit")

        def bound(name: str) -> float | None:
            text = limit.get(name) if limit is not None else None
            return float(text) if text is not None else None

        lower, upper = bound("lower"), bound("upper")
        parent = element.find("parent")
        child = element.find("child")
        if parent is None or child is None:
            raise ValueError(f"joint {element.get('name')} has no parent or child link")
        return Joint(
            name=element.get("name", ""),
            kind=element.get("type", ""),
            parent=parent.get("link", ""),
            child=child.get("link", ""),
            origin=origin_to_matrix(element.find("origin")),
            axis=axis,
            lower=lower,
            upper=upper,
        )

    def movable_joint_names(self) -> list[str]:
        """Names of the revolute, continuous and prismatic joints, in URDF order."""
        movable = ("revolute", "continuous", "prismatic")
        return [joint.name for joint in self.joints.values() if joint.kind in movable]

    def chain(self, base_link: str, tip_link: str) -> list[Joint]:
        """Joints from ``base_link`` down to ``tip_link``; ``base_link`` must be an ancestor."""
        joints: list[Joint] = []
        link = tip_link
        while link != base_link:
            joint = self._parent_joint.get(link)
            if joint is None:
                raise ValueError(f"{base_link} is not an ancestor of {tip_link}")
            joints.append(joint)
            link = joint.parent
        joints.reverse()
        return joints

    @staticmethod
    def joint_transform(joint: Joint, value: float) -> Matrix:
        """``T_parent_link_from_child_link`` for one joint at ``value`` (radians or metres)."""
        if joint.kind in ("revolute", "continuous"):
            motion = homogeneous(axis_angle_to_rotation(joint.axis, value), [0.0, 0.0, 0.0])
        elif joint.kind == "prismatic":
            motion = homogeneous(np.eye(3), joint.axis * value)
        elif joint.kind == "fixed":
            motion = np.eye(4)
        else:
            raise ValueError(f"unsupported joint type {joint.kind!r} on {joint.name}")
        return joint.origin @ motion

    def forward(
        self, joint_positions: Mapping[str, float], base_link: str, tip_link: str
    ) -> Matrix:
        """Return ``T_base_link_from_tip_link`` (4x4, metres) for the given joint positions.

        Every movable joint on the chain must be present in ``joint_positions``; a missing
        value is an error, never an assumed zero.
        """
        transform = np.eye(4)
        for joint in self.chain(base_link, tip_link):
            if joint.kind == "fixed":
                value = 0.0
            else:
                if joint.name not in joint_positions:
                    raise KeyError(f"no position given for joint {joint.name}")
                value = float(joint_positions[joint.name])
            transform = transform @ self.joint_transform(joint, value)
        return transform

    def root_link(self) -> str:
        """The one link that is no joint's child."""
        roots = [link for link in self.links if link not in self._parent_joint]
        if len(roots) != 1:
            raise ValueError(f"expected one root link, found {roots}")
        return roots[0]

    def relative(
        self, joint_positions: Mapping[str, float], reference_link: str, link: str
    ) -> Matrix:
        """Return ``T_reference_link_from_link`` for any two links of the tree."""
        root = self.root_link()
        T_root_from_reference = self.forward(joint_positions, root, reference_link)
        T_root_from_link = self.forward(joint_positions, root, link)
        return np.linalg.inv(T_root_from_reference) @ T_root_from_link


def pose_error(actual: Matrix, expected: Matrix) -> tuple[float, float]:
    """Return (position error in metres, rotation error in radians) between two 4x4 poses."""
    position_error = float(np.linalg.norm(actual[:3, 3] - expected[:3, 3]))
    relative = expected[:3, :3].T @ actual[:3, :3]
    cos_angle = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    skew = [
        relative[2, 1] - relative[1, 2],
        relative[0, 2] - relative[2, 0],
        relative[1, 0] - relative[0, 1],
    ]
    sin_angle = float(np.linalg.norm(skew) / 2.0)
    return position_error, float(np.arctan2(sin_angle, cos_angle))
