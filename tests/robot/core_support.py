"""The navigation core's workcell, phantom and approach poses, as the robot tests use them.

The acceptance tests in this folder otherwise build their scenes by hand, so that they do
not depend on the code that will later call the bridge. The tests that join the two sides
build everything through ``mri_robot_core`` with the helpers here and send it unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from robot_support import Matrix

from mri_robot_core.geometry import (
    ApproachDirection,
    PhantomSurfaces,
    compute_approach,
    transform_approach,
)
from mri_robot_core.models import ApproachPose, Point, Transform
from mri_robot_core.phantom_spec import load_phantom_spec
from mri_robot_core.workcell import Workcell, load_workcell, tracking_geometry
from mri_robot_tracking.manifest import load_tracking_manifest


def bare_cell() -> tuple[Workcell, PhantomSurfaces]:
    """The shipped workcell and phantom without the tracking hardware."""
    spec = load_phantom_spec()
    phantom = PhantomSurfaces.ellipsoid_on_plate(
        semi_axes_m=spec.body.semi_axes_m,
        plate_size_m=spec.base_plate.size_m,
        plate_top_z_m=spec.base_plate.top_z_m,
    )
    return load_workcell(), phantom


def equipped_cell() -> tuple[Workcell, PhantomSurfaces]:
    """The shipped workcell with the camera and the phantom with its marker plate."""
    workcell, phantom = bare_cell()
    return tracking_geometry(workcell, load_tracking_manifest()).install(workcell, phantom)


def approach_in_base_link(
    workcell: Workcell,
    phantom: PhantomSurfaces,
    T_base_link_from_phantom: Transform,
    target: Point,
    direction_phantom: Sequence[float] | None = None,
) -> ApproachPose:
    """The standoff pose for a target of the phantom, expressed in ``base_link``.

    ``direction_phantom`` points from the target outward and need not be normalised; without
    it the core's default rule chooses the direction. The standoff is the workcell's.
    """
    direction = None
    if direction_phantom is not None:
        vector = np.asarray(direction_phantom, dtype=np.float64)
        direction = ApproachDirection(vector=vector / np.linalg.norm(vector))
    computed = compute_approach(
        target, phantom, standoff_m=workcell.default_standoff_m, direction=direction
    )
    return transform_approach(computed.approach, T_base_link_from_phantom)


def target_matrix(approach: ApproachPose) -> Matrix:
    """``T_base_link_from_pointer_tip`` of an approach as a 4x4 array, metres."""
    pose = approach.tcp_pose
    assert (pose.parent_frame, pose.child_frame) == ("base_link", "pointer_tip")
    return np.asarray(pose.matrix, dtype=np.float64)
