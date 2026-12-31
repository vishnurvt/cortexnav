"""Where the 3D camera is put: everything in view, the approach seen from the side.

Positions are millimetres in the scene's world frame. The scene is oblique: neither the
robot's vertical nor the approach lies along an axis.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from MRIRobotWorkbenchLib.camera import CameraPose, frame_points, side_view_direction

UP = np.array([0.12, -0.31, 0.943])
UP = UP / np.linalg.norm(UP)
APPROACH = np.array([-0.42, 0.55, -0.72])
FROM_BASE = np.array([431.0, 57.0, 88.0])
POINTS = [
    [12.4, -81.0, 37.5],
    [155.2, 96.3, 41.0],
    [80.1, 14.9, 160.7],
    [-20.6, 33.3, -58.2],
    [231.0, -12.5, 190.4],
]


def half_angles(pose: CameraPose, aspect: float) -> tuple[float, float]:
    """The largest angles, radians, at which any point is seen beside and above the centre."""
    position = np.array(pose.position_mm)
    forward = np.array(pose.focal_point_mm) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, pose.view_up)
    right /= np.linalg.norm(right)
    above = np.cross(right, forward)
    sideways, upward = [], []
    for point in POINTS:
        ray = np.array(point) - position
        assert ray @ forward > 0.0, "a point lies behind the camera"
        sideways.append(abs(math.atan2(ray @ right, ray @ forward)))
        upward.append(abs(math.atan2(ray @ above, ray @ forward)))
    return max(sideways), max(upward)


@pytest.mark.parametrize("aspect", [0.45, 1.0, 1.9])
def test_every_point_is_inside_the_view(aspect: float) -> None:
    toward = side_view_direction(UP, APPROACH, FROM_BASE)
    pose = frame_points(POINTS, up=UP, toward_camera=toward, view_angle_deg=30.0, aspect=aspect)
    vertical = math.radians(15.0)
    sideways, upward = half_angles(pose, aspect)
    assert upward <= vertical
    assert sideways <= math.atan(math.tan(vertical) * aspect)
    assert max(upward / vertical, sideways / vertical) > 0.25, "the scene is lost in the view"
    assert pose.view_up == pytest.approx(tuple(UP))


def test_the_approach_is_seen_from_the_side_away_from_the_robot() -> None:
    toward = np.array(side_view_direction(UP, APPROACH, FROM_BASE))
    assert np.linalg.norm(toward) == pytest.approx(1.0)
    assert toward @ UP == pytest.approx(0.0, abs=1e-12)
    assert toward @ APPROACH == pytest.approx(0.0, abs=1e-12)
    assert toward @ FROM_BASE > 0.0
    mirrored = np.array(side_view_direction(UP, APPROACH, -FROM_BASE))
    assert mirrored == pytest.approx(-toward)


@pytest.mark.parametrize("approach", [None, (0.0, 0.0, 0.0), tuple(-3.0 * UP)])
def test_without_a_line_to_see_the_camera_looks_back_at_the_robot(approach: object) -> None:
    toward = np.array(side_view_direction(UP, approach, FROM_BASE))
    level = FROM_BASE - UP * (FROM_BASE @ UP)
    assert toward == pytest.approx(level / np.linalg.norm(level))


def test_a_base_below_the_scene_still_gives_a_level_direction() -> None:
    toward = np.array(side_view_direction(UP, None, 250.0 * UP))
    assert np.linalg.norm(toward) == pytest.approx(1.0)
    assert toward @ UP == pytest.approx(0.0, abs=1e-12)


def test_one_point_gives_a_finite_distance_and_no_point_is_refused() -> None:
    toward = side_view_direction(UP, APPROACH, FROM_BASE)
    pose = frame_points([POINTS[1]], up=UP, toward_camera=toward, view_angle_deg=30.0)
    distance = np.linalg.norm(np.subtract(pose.position_mm, pose.focal_point_mm))
    assert 60.0 < distance < 120.0
    with pytest.raises(ValueError, match="at least one point"):
        frame_points([], up=UP, toward_camera=toward, view_angle_deg=30.0)
    with pytest.raises(ValueError, match="must not be zero"):
        frame_points(POINTS, up=(0, 0, 0), toward_camera=toward, view_angle_deg=30.0)
