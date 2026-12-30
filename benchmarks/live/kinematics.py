"""Where the reported joints put the pointer, computed apart from the product and from ROS.

The service, the bridge and MoveIt all take the pointer pose from the same robot stack. The
endpoint gates need a pose that did not come from there, so this module reads the robot
description (URDF) with the standard library and multiplies the joint transforms with the
benchmarks' own arithmetic. It shares no code with the product's kinematics.

Lengths are metres and angles radians. ``T_A_from_B`` maps column vectors in B into A.
"""

from __future__ import annotations

import xml.etree.ElementTree as ElementTree
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from benchmarks import metrics
from benchmarks.metrics import Array

__all__ = ["PointerChain", "endpoint_error", "ray_distance"]


@dataclass(frozen=True)
class _Joint:
    """A joint of the chain: its fixed placement in the parent link and how it moves."""

    name: str
    turns: bool
    T_parent_from_joint: Array
    axis: tuple[float, float, float]


def _triple(element: ElementTree.Element | None, name: str, default: str) -> Array:
    text = default if element is None else element.get(name, default)
    values = np.array([float(part) for part in text.split()], dtype=np.float64)
    if values.shape != (3,):
        raise ValueError(f"{name}={text!r} of the robot description is not three numbers")
    return values


def _placement(origin: ElementTree.Element | None) -> Array:
    """The transform of a URDF origin: roll, pitch and yaw about fixed axes, then a shift."""
    roll, pitch, yaw = _triple(origin, "rpy", "0 0 0")
    rotation = (
        metrics.axis_angle_matrix((0.0, 0.0, 1.0), float(yaw))
        @ metrics.axis_angle_matrix((0.0, 1.0, 0.0), float(pitch))
        @ metrics.axis_angle_matrix((1.0, 0.0, 0.0), float(roll))
    )
    return metrics.rigid(rotation, _triple(origin, "xyz", "0 0 0"))


class PointerChain:
    """The joints from the robot's base to the pointer tip."""

    def __init__(self, urdf: str, base: str, tip: str) -> None:
        """Read the chain between two links; raises ``ValueError`` when there is none."""
        children = {}
        for element in ElementTree.fromstring(urdf).findall("joint"):
            child, parent = element.find("child"), element.find("parent")
            if child is not None and parent is not None:
                children[child.get("link")] = (parent.get("link"), element)
        chain: list[_Joint] = []
        link: str | None = tip
        while link != base:
            if link not in children or len(chain) > len(children):
                raise ValueError(f"the robot description has no chain from {base} to {tip}")
            link, element = children[link]
            kind = element.get("type")
            if kind not in ("revolute", "continuous", "fixed"):
                raise ValueError(f"joint {element.get('name')} is {kind}, which is not computed")
            axis = _triple(element.find("axis"), "xyz", "1 0 0")
            chain.append(
                _Joint(
                    name=str(element.get("name")),
                    turns=kind != "fixed",
                    T_parent_from_joint=_placement(element.find("origin")),
                    axis=(float(axis[0]), float(axis[1]), float(axis[2])),
                )
            )
        self._joints = tuple(reversed(chain))

    @property
    def joint_names(self) -> tuple[str, ...]:
        """The joints that turn, from the base to the tip."""
        return tuple(joint.name for joint in self._joints if joint.turns)

    def tip(self, joints_rad: Mapping[str, float]) -> Array:
        """``T_base_from_tip`` for the given joint angles; every joint must have one."""
        pose: Array = np.eye(4)
        for joint in self._joints:
            pose = pose @ joint.T_parent_from_joint
            if joint.turns:
                turn = metrics.axis_angle_matrix(joint.axis, joints_rad[joint.name])
                pose = pose @ metrics.rigid(turn, (0.0, 0.0, 0.0))
        return pose


def endpoint_error(achieved: Array, commanded: Array) -> tuple[float, float]:
    """Distance (m) and angle (rad) between two poses in the same parent frame."""
    distance = float(np.linalg.norm(achieved[:3, 3] - commanded[:3, 3]))
    return distance, metrics.rotation_difference(achieved, commanded)


def ray_distance(T_base_from_tip: Array, target_m: Array) -> float:
    """Distance in metres from a point to the pointer's ray.

    The ray starts at the tip and runs along the tip's +z axis. A point behind the tip is
    measured to the tip itself, so a pointer that faces away cannot score well.
    """
    to_target = np.asarray(target_m, dtype=np.float64) - T_base_from_tip[:3, 3]
    along = max(0.0, float(to_target @ T_base_from_tip[:3, 2]))
    return float(np.linalg.norm(to_target - along * T_base_from_tip[:3, 2]))
