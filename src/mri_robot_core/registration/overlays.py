"""Before-and-after overlay data for inspecting an image registration.

:func:`build_inspection_overlays` produces arrays that a viewer or a report can show
directly: the fixed image, the moving image resampled onto the fixed grid before and after
registration, a checkerboard of the two, and their absolute difference. Everything is on
the fixed grid, indexed ``[i, j, k]``, as ``float32``.

Intensities are rescaled to the range 0 to 1 between each image's 1st and 99th percentile so
that two contrasts can share one display. The checkerboard is meaningful for any pair of
contrasts: structures should run unbroken across tile borders when the images are aligned.
The difference image is meaningful only when both images have the same contrast; for
different contrasts a non-zero difference is expected even at perfect alignment.

These arrays are for visual inspection. They are not an accuracy measurement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from mri_robot_core.coordinates import Matrix
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import Transform
from mri_robot_core.registration.images import resample_moving_to_fixed_grid
from mri_robot_core.registration.sitk_adapter import GridImage

__all__ = ["InspectionOverlays", "build_inspection_overlays", "checkerboard"]

_LOW_PERCENTILE: Final = 1.0
_HIGH_PERCENTILE: Final = 99.0

Float32Array = NDArray[np.float32]


@dataclass(frozen=True)
class InspectionOverlays:
    """Display arrays on the fixed grid, all ``float32`` in the range 0 to 1.

    Attributes
    ----------
    affine_ras_m_from_voxel:
        The fixed grid's affine; every array below is on this grid, indexed ``[i, j, k]``.
    fixed:
        The fixed image, rescaled for display.
    moving_before, moving_after:
        The moving image resampled onto the fixed grid with the two image frames taken to
        coincide (before) and through ``T_image_moving_from_image_reference`` (after).
    checkerboard_before, checkerboard_after:
        Alternating tiles of the fixed image and the resampled moving image.
    difference_before, difference_after:
        Absolute difference of the rescaled images.
    tile_voxels:
        Edge length of a checkerboard tile in voxels.
    mean_abs_difference_before, mean_abs_difference_after:
        Means of the two difference arrays. Comparable only for images of the same contrast.
    """

    affine_ras_m_from_voxel: Matrix
    fixed: Float32Array
    moving_before: Float32Array
    moving_after: Float32Array
    checkerboard_before: Float32Array
    checkerboard_after: Float32Array
    difference_before: Float32Array
    difference_after: Float32Array
    tile_voxels: int
    mean_abs_difference_before: float
    mean_abs_difference_after: float


def _rescale(data: NDArray[np.generic]) -> Float32Array:
    """Map the 1st to 99th percentile of ``data`` onto 0 to 1, clipping outside."""
    values = np.asarray(data, dtype=np.float64)
    low, high = np.percentile(values, [_LOW_PERCENTILE, _HIGH_PERCENTILE])
    if high <= low:
        low, high = float(values.min()), float(values.max())
    if high <= low:
        return np.zeros(values.shape, dtype=np.float32)
    scaled: Float32Array = np.clip((values - low) / (high - low), 0.0, 1.0).astype(np.float32)
    return scaled


def checkerboard(
    first_ijk: NDArray[np.generic], second_ijk: NDArray[np.generic], tile_voxels: int
) -> NDArray[np.generic]:
    """Interleave two arrays of the same shape in cubic tiles of ``tile_voxels`` voxels.

    The tile that contains voxel ``(0, 0, 0)`` shows ``first_ijk``; tiles alternate along
    all three axes.
    """
    if first_ijk.shape != second_ijk.shape or first_ijk.ndim != 3:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"A checkerboard needs two 3D arrays of one shape; got {first_ijk.shape} and "
            f"{second_ijk.shape}.",
            "second_ijk",
        )
    if tile_voxels < 1:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"tile_voxels must be at least 1; got {tile_voxels}.",
            "tile_voxels",
        )
    i, j, k = np.indices(first_ijk.shape, sparse=True)
    parity = (i // tile_voxels + j // tile_voxels + k // tile_voxels) % 2
    return np.where(parity == 0, first_ijk, second_ijk)


def build_inspection_overlays(
    fixed: GridImage,
    moving: GridImage,
    T_image_moving_from_image_reference: Transform,
    *,
    tiles: int = 6,
    interpolator: str = "linear",
) -> InspectionOverlays:
    """Build before-and-after overlay arrays for an image registration.

    Parameters
    ----------
    fixed, moving:
        The two volumes that were registered.
    T_image_moving_from_image_reference:
        The registration result in the resampling direction. A transform marked invalid is
        accepted, because inspecting a doubtful result is the purpose of these overlays.
    tiles:
        Number of checkerboard tiles along the longest axis of the fixed grid.
    interpolator:
        Interpolator used to resample the moving image.

    Raises ``CortexNavError``: ``INVALID_INPUT`` for a bad tile count and ``FRAME_MISMATCH``
    for a transform in the wrong direction.
    """
    if tiles < 1:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT, f"tiles must be at least 1; got {tiles}.", "tiles"
        )
    before = resample_moving_to_fixed_grid(fixed, moving, None, interpolator=interpolator)
    after = resample_moving_to_fixed_grid(
        fixed, moving, T_image_moving_from_image_reference, interpolator=interpolator
    )
    fixed_display = _rescale(np.asarray(fixed.data_ijk))
    low, high = np.percentile(
        np.asarray(moving.data_ijk, dtype=np.float64), [_LOW_PERCENTILE, _HIGH_PERCENTILE]
    )
    span = high - low if high > low else 1.0

    def moving_display(data: NDArray[np.generic]) -> Float32Array:
        scaled: Float32Array = np.clip(
            (np.asarray(data, dtype=np.float64) - low) / span, 0.0, 1.0
        ).astype(np.float32)
        return scaled

    before_display = moving_display(before.data_ijk)
    after_display = moving_display(after.data_ijk)
    tile_voxels = max(1, int(np.ceil(max(fixed.shape_ijk) / tiles)))
    difference_before = np.abs(fixed_display - before_display)
    difference_after = np.abs(fixed_display - after_display)
    return InspectionOverlays(
        affine_ras_m_from_voxel=np.array(fixed.affine_ras_m_from_voxel, dtype=np.float64),
        fixed=fixed_display,
        moving_before=before_display,
        moving_after=after_display,
        checkerboard_before=np.asarray(
            checkerboard(fixed_display, before_display, tile_voxels), dtype=np.float32
        ),
        checkerboard_after=np.asarray(
            checkerboard(fixed_display, after_display, tile_voxels), dtype=np.float32
        ),
        difference_before=difference_before,
        difference_after=difference_after,
        tile_voxels=tile_voxels,
        mean_abs_difference_before=float(difference_before.mean()),
        mean_abs_difference_after=float(difference_after.mean()),
    )
