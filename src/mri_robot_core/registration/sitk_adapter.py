"""The SimpleITK boundary: LPS millimetres and KJI arrays on one side, the core on the other.

The core stores a volume as ``data_ijk[i, j, k]`` with an affine that maps ``(i, j, k)``
indices to RAS metres. SimpleITK describes the same grid by an origin, a spacing and a
direction matrix in LPS millimetres, and exposes voxels to NumPy as ``[k, j, i]``. Every
conversion between the two goes through the functions here, which use
:mod:`mri_robot_core.coordinates` for the axis, unit and index-order changes.

Transforms
----------
A SimpleITK registration returns the transform that maps points of the fixed image to
points of the moving image, in LPS millimetres. In this code base that transform is
``T_image_moving_from_image_reference`` and nothing else;
:func:`rigid_ras_m_from_sitk_transform` converts it to RAS metres by conjugation
(``rigid_lps_mm_to_ras_m``). The direction is never inferred from a file name or a file
extension.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import SimpleITK as sitk  # noqa: N813 - the library's conventional alias
from numpy.typing import ArrayLike, NDArray

from mri_robot_core.coordinates import (
    Matrix,
    affine_lps_mm_to_ras_m,
    affine_ras_m_to_lps_mm,
    ijk_to_kji_array,
    kji_to_ijk_array,
    orthonormalize_rotation,
    require_affine,
    require_rigid,
    rigid_lps_mm_to_ras_m,
    rigid_ras_m_to_lps_mm,
)
from mri_robot_core.errors import CortexNavError, ErrorCode

__all__ = [
    "GRID_SHEAR_ATOL",
    "GridImage",
    "grid_image_from_sitk",
    "itk_transform_text",
    "rigid_ras_m_from_itk_transform_text",
    "rigid_ras_m_from_sitk_transform",
    "sitk_image_from_grid",
    "sitk_transform_from_rigid_ras_m",
]

GRID_SHEAR_ATOL: Final = 1e-4
"""Largest allowed cosine between two voxel axes.

SimpleITK registration assumes an orthogonal grid. Affines read from single-precision
headers have axis cosines near 1e-7; a sheared grid is orders of magnitude beyond this
tolerance and is refused instead of being silently squared up.
"""


@dataclass(frozen=True)
class GridImage:
    """A scalar volume on a regular grid, in the core's conventions.

    Attributes
    ----------
    data_ijk:
        Voxel values indexed ``[i, j, k]``.
    affine_ras_m_from_voxel:
        4x4 affine mapping ``(i, j, k)`` indices to RAS metres in the volume's image frame.
    volume_id:
        Identifier of the volume. For a moving image it names the frame
        ``image_moving:<volume_id>``.
    """

    data_ijk: NDArray[Any]
    affine_ras_m_from_voxel: Matrix
    volume_id: str

    @property
    def shape_ijk(self) -> tuple[int, int, int]:
        """Number of voxels along ``i``, ``j`` and ``k``."""
        shape = self.data_ijk.shape
        return (int(shape[0]), int(shape[1]), int(shape[2]))


def _grid_geometry_lps_mm(
    affine_ras_m_from_voxel: ArrayLike,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Split a RAS-metre voxel affine into SimpleITK origin, spacing and direction (LPS, mm)."""
    A_lps_mm_from_voxel = affine_ras_m_to_lps_mm(
        require_affine(affine_ras_m_from_voxel, name="affine_ras_m_from_voxel")
    )
    linear = A_lps_mm_from_voxel[:3, :3]
    spacing = np.linalg.norm(linear, axis=0)
    direction = linear / spacing
    gram = direction.T @ direction
    shear = float(np.max(np.abs(gram - np.eye(3))))
    if shear > GRID_SHEAR_ATOL:
        raise CortexNavError(
            ErrorCode.UNSUPPORTED_IMAGE,
            f"The voxel axes are not orthogonal: the largest cosine between two axes is "
            f"{shear:.3g} (tolerance {GRID_SHEAR_ATOL:.0e}). Registration needs an orthogonal "
            "voxel grid.",
            "affine_ras_m_from_voxel",
            details={"largest_axis_cosine": shear},
        )
    origin = A_lps_mm_from_voxel[:3, 3]
    return (
        tuple(float(value) for value in origin),
        tuple(float(value) for value in spacing),
        tuple(float(value) for value in direction.ravel()),
    )


def sitk_image_from_grid(image: GridImage, *, pixel_type: int = sitk.sitkFloat32) -> Any:
    """Build a SimpleITK image from a core volume.

    The array is reordered from ``[i, j, k]`` to ``[k, j, i]``, and the RAS-metre affine is
    converted to an LPS-millimetre origin, spacing and direction. The physical position of
    every voxel is unchanged.

    Raises ``CortexNavError``: ``INVALID_INPUT`` for an array that is not 3D and real,
    ``NON_FINITE_VALUE`` for NaN or infinite voxels, ``INVALID_TRANSFORM`` for a singular
    affine and ``UNSUPPORTED_IMAGE`` for a sheared grid.
    """
    data = np.asarray(image.data_ijk)
    if data.ndim != 3 or data.dtype.kind not in "fiu":
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"Volume {image.volume_id!r} must be a real-valued 3D array; got shape "
            f"{data.shape} and type {data.dtype}.",
            f"volume:{image.volume_id}",
        )
    if data.dtype.kind == "f" and not np.isfinite(data).all():
        raise CortexNavError(
            ErrorCode.NON_FINITE_VALUE,
            f"Volume {image.volume_id!r} contains {int((~np.isfinite(data)).sum())} NaN or "
            "infinite voxel(s).",
            f"volume:{image.volume_id}",
        )
    origin, spacing, direction = _grid_geometry_lps_mm(image.affine_ras_m_from_voxel)
    result = sitk.GetImageFromArray(ijk_to_kji_array(data))
    result.SetOrigin(origin)
    result.SetSpacing(spacing)
    result.SetDirection(direction)
    return sitk.Cast(result, pixel_type)


def grid_image_from_sitk(image: Any, *, volume_id: str) -> GridImage:
    """Convert a SimpleITK image back to the core's array order and affine.

    Returns ``data_ijk`` (a new array) and ``affine_ras_m_from_voxel`` built from the
    image's origin, spacing and direction.
    """
    direction = np.array(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    A_lps_mm_from_voxel = np.eye(4)
    A_lps_mm_from_voxel[:3, :3] = direction * np.array(image.GetSpacing(), dtype=np.float64)
    A_lps_mm_from_voxel[:3, 3] = image.GetOrigin()
    return GridImage(
        data_ijk=kji_to_ijk_array(sitk.GetArrayFromImage(image)),
        affine_ras_m_from_voxel=affine_lps_mm_to_ras_m(A_lps_mm_from_voxel),
        volume_id=volume_id,
    )


def _matrix_lps_mm_of(sitk_transform: Any) -> Matrix:
    """Return the 4x4 matrix of an affine SimpleITK transform, in its own LPS millimetres.

    The matrix is measured by mapping the origin and the three unit points, which works for
    every linear transform class and for composites of them.
    """
    origin = np.array(sitk_transform.TransformPoint((0.0, 0.0, 0.0)))
    T_lps_mm = np.eye(4)
    for axis in range(3):
        unit = [0.0, 0.0, 0.0]
        unit[axis] = 1.0
        T_lps_mm[:3, axis] = np.array(sitk_transform.TransformPoint(tuple(unit))) - origin
    T_lps_mm[:3, 3] = origin
    return T_lps_mm


def rigid_ras_m_from_sitk_transform(T_lps_mm_moving_from_fixed: Any) -> Matrix:
    """Convert a rigid SimpleITK transform (LPS, mm) to a rigid 4x4 matrix in RAS metres.

    The SimpleITK transform maps fixed-image points to moving-image points; the result maps
    ``image_reference`` points to ``image_moving`` points, so it is
    ``T_image_moving_from_image_reference``. Round-off in the rotation is removed with
    ``orthonormalize_rotation``, which refuses anything larger than numerical drift.

    Raises ``CortexNavError(INVALID_TRANSFORM)`` when the transform is not rigid.
    """
    T_lps_mm = _matrix_lps_mm_of(T_lps_mm_moving_from_fixed)
    T_lps_mm[:3, :3] = orthonormalize_rotation(T_lps_mm[:3, :3], name="SimpleITK rotation")
    return rigid_lps_mm_to_ras_m(T_lps_mm, name="SimpleITK transform")


def sitk_transform_from_rigid_ras_m(T_image_moving_from_image_reference: ArrayLike) -> Any:
    """Build the SimpleITK transform (LPS, mm) of a rigid RAS-metre matrix.

    The argument maps ``image_reference`` points to ``image_moving`` points; the returned
    ``sitk.Euler3DTransform`` maps fixed-image points to moving-image points and can be given
    to ``sitk.Resample`` to bring the moving image onto the fixed grid.
    """
    T_lps_mm = rigid_ras_m_to_lps_mm(
        require_rigid(
            T_image_moving_from_image_reference, name="T_image_moving_from_image_reference"
        )
    )
    result = sitk.Euler3DTransform()
    result.SetMatrix(tuple(float(value) for value in T_lps_mm[:3, :3].ravel()))
    result.SetTranslation(tuple(float(value) for value in T_lps_mm[:3, 3]))
    return result


def itk_transform_text(T_image_moving_from_image_reference: ArrayLike) -> str:
    """Return the ITK transform file (``.tfm`` text) of a rigid RAS-metre matrix.

    The file holds the fixed-to-moving point transform in LPS millimetres, which is what ITK
    tools and 3D Slicer expect in a transform file: the transform that resamples the moving
    image onto the fixed grid. The text is produced by SimpleITK's own writer through a
    temporary directory that is removed before returning; nothing else is written.
    """
    sitk_moving_from_fixed = sitk_transform_from_rigid_ras_m(T_image_moving_from_image_reference)
    with tempfile.TemporaryDirectory(prefix="cortexnav-tfm-") as directory:
        path = Path(directory) / "T_image_moving_from_image_reference.tfm"
        sitk.WriteTransform(sitk_moving_from_fixed, str(path))
        return path.read_text(encoding="ascii")


def rigid_ras_m_from_itk_transform_text(text: str) -> Matrix:
    """Read an ITK transform file's text back into ``T_image_moving_from_image_reference``.

    This is the inverse of :func:`itk_transform_text`. The file is taken to hold the
    fixed-to-moving point transform in LPS millimetres, as written by this package.

    Raises ``CortexNavError(INVALID_TRANSFORM)`` when the text is not a readable rigid
    transform.
    """
    with tempfile.TemporaryDirectory(prefix="cortexnav-tfm-") as directory:
        path = Path(directory) / "transform.tfm"
        path.write_text(text, encoding="ascii")
        try:
            sitk_moving_from_fixed = sitk.ReadTransform(str(path))
        except RuntimeError as exc:
            raise CortexNavError(
                ErrorCode.INVALID_TRANSFORM,
                f"The text is not a readable ITK transform file: {str(exc).strip()[:200]}",
                "transform_file",
            ) from exc
    return rigid_ras_m_from_sitk_transform(sitk_moving_from_fixed)
