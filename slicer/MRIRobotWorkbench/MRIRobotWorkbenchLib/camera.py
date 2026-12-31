"""Where to put the camera of a 3D view so that a set of points fills it.

Plain geometry on lists of numbers, without VTK, so that the choice of the view can be
tested on its own. All positions are millimetres in the scene's world frame; ``up`` and the
other directions need not be of unit length.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = ["CameraPose", "frame_points", "side_view_direction"]

FILL = 0.92
"""Share of the view's half height that the bounding sphere of the points takes up."""
ELEVATION_RAD = math.radians(18.0)
"""How far the camera looks down on the scene."""
MIN_RADIUS_MM = 20.0
"""A single point is framed as if it were a sphere of this radius."""


@dataclass(frozen=True)
class CameraPose:
    """A camera: where it is, what it looks at (millimetres) and which way is up."""

    position_mm: tuple[float, float, float]
    focal_point_mm: tuple[float, float, float]
    view_up: tuple[float, float, float]


def _unit(vector: Sequence[float]) -> np.ndarray | None:
    values = np.asarray(vector, dtype=float)
    length = float(np.linalg.norm(values))
    return None if length < 1e-9 else values / length


def _tuple(values: np.ndarray) -> tuple[float, float, float]:
    return (float(values[0]), float(values[1]), float(values[2]))


def side_view_direction(
    up: Sequence[float], approach: Sequence[float] | None, away_from: Sequence[float]
) -> tuple[float, float, float]:
    """The direction from the scene to the camera, seen level, before it is raised.

    The approach line is seen from the side, so that its length and the gap to the surface
    can be read. Of the two sides the one facing ``away_from`` is taken: a vector from the
    robot base towards the scene, so that the arm does not stand in front of the phantom.
    Without an approach, or with one along ``up``, the camera looks along ``away_from``.
    """
    vertical = _unit(up)
    if vertical is None:
        vertical = np.array([0.0, 0.0, 1.0])
    outward = np.asarray(away_from, dtype=float)
    level = _unit(outward - vertical * float(outward @ vertical))
    if level is None:
        # The robot base is straight below or above; any level direction will do.
        helper = np.array([1.0, 0.0, 0.0]) if abs(vertical[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        level = _unit(np.cross(vertical, helper))
        assert level is not None
    line = None if approach is None else _unit(approach)
    side = None if line is None else np.cross(vertical, line)
    if side is None or float(np.linalg.norm(side)) < 0.2:
        return _tuple(level)
    side = side / np.linalg.norm(side)
    return _tuple(side if float(side @ level) >= 0.0 else -side)


def frame_points(
    points_mm: Sequence[Sequence[float]],
    *,
    up: Sequence[float],
    toward_camera: Sequence[float],
    view_angle_deg: float,
    aspect: float = 1.0,
) -> CameraPose:
    """Return the camera that shows all points, looking slightly down on them.

    ``toward_camera`` is a level direction from the scene to the camera, ``view_angle_deg``
    the vertical opening angle of the camera and ``aspect`` the width of the view divided
    by its height; in a view narrower than it is high the width decides the distance.
    """
    points = np.asarray(points_mm, dtype=float).reshape(-1, 3)
    if len(points) == 0:
        raise ValueError("at least one point is needed to frame a view")
    vertical = _unit(up)
    level = _unit(toward_camera)
    if vertical is None or level is None:
        raise ValueError("the up direction and the direction to the camera must not be zero")
    centre = (points.min(axis=0) + points.max(axis=0)) / 2.0
    radius = max(float(np.linalg.norm(points - centre, axis=1).max()), MIN_RADIUS_MM)
    half_angle = math.radians(view_angle_deg) / 2.0
    if aspect < 1.0:
        half_angle = math.atan(math.tan(half_angle) * aspect)
    distance = radius / (math.sin(half_angle) * FILL)
    direction = _unit(level * math.cos(ELEVATION_RAD) + vertical * math.sin(ELEVATION_RAD))
    assert direction is not None
    return CameraPose(_tuple(centre + direction * distance), _tuple(centre), _tuple(vertical))
