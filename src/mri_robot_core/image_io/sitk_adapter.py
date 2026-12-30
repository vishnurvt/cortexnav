"""Explicit conversion between the core's volumes and SimpleITK images.

The two sides use different conventions and nothing here relies on a library to bridge them
implicitly:

===================  ==============================  ===============================
                     Core                            SimpleITK
===================  ==============================  ===============================
World coordinates    RAS, metres                     LPS, millimetres
Voxel array          ``data_ijk[i, j, k]``           ``GetArrayFromImage`` gives
                                                     ``data_kji[k, j, i]``
Geometry             one 4x4 voxel affine            origin, spacing, direction
===================  ==============================  ===============================

A SimpleITK index ``(x, y, z)`` is the core's ``(i, j, k)``: ``image.GetPixel(i, j, k)``
equals ``data_ijk[i, j, k]`` and ``image.GetSize()`` equals ``data_ijk.shape``. Only the
NumPy view of the image reverses the axes.

The geometry is related by

    ``A_lps_mm_from_voxel = [ direction @ diag(spacing) | origin ]``

where ``direction`` is SimpleITK's 3x3 direction matrix (its columns are the unit vectors
of the i, j and k axes in LPS), and

    ``A_ras_m_from_voxel = S_MM_TO_M @ C_LPS_TO_RAS @ A_lps_mm_from_voxel``.

The direction matrix is passed exactly as derived from the affine. It is not
re-orthonormalised, so converting to SimpleITK and back reproduces the affine to round-off.
A left-handed index space gives a direction matrix with determinant -1, which SimpleITK
accepts.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import SimpleITK as sitk  # noqa: N813
from numpy.typing import ArrayLike, NDArray

from mri_robot_core.coordinates import (
    ORTHONORMALIZE_MAX_DRIFT,
    Matrix,
    affine_lps_mm_to_ras_m,
    affine_ras_m_to_lps_mm,
    ijk_to_kji_array,
    kji_to_ijk_array,
    rigidity_report,
)
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io.volume import ImportedVolume, VolumeData, canonical_voxels

__all__ = [
    "array_from_sitk_image",
    "sitk_image_from_array",
    "to_sitk_image",
]


def sitk_image_from_array(
    data_ijk: ArrayLike, affine_ras_m_from_voxel: ArrayLike, *, name: str = "volume"
) -> sitk.Image:
    """Build a SimpleITK image (LPS, millimetres) from a core voxel array and its affine.

    ``data_ijk`` is indexed ``[i, j, k]`` and ``affine_ras_m_from_voxel`` maps ``(i, j, k)``
    to RAS metres. The returned image has size ``data_ijk.shape``, the same voxel type, and
    origin, spacing and direction such that every voxel keeps its physical position.

    Raises ``CortexNavError(UNSUPPORTED_IMAGE)`` when the voxel axes are not orthogonal
    within :data:`mri_robot_core.coordinates.ORTHONORMALIZE_MAX_DRIFT`, because SimpleITK
    describes geometry by a direction matrix and a spacing and cannot hold shear; and as
    :func:`~mri_robot_core.image_io.volume.canonical_voxels` for an unusable array.
    """
    data = canonical_voxels(data_ijk, affected=name)
    A_lps_mm = affine_ras_m_to_lps_mm(affine_ras_m_from_voxel, name=f"{name} affine")
    report = rigidity_report(A_lps_mm, name=f"{name} affine")
    if report.shear > ORTHONORMALIZE_MAX_DRIFT:
        raise CortexNavError(
            ErrorCode.UNSUPPORTED_IMAGE,
            f"The voxel axes of {name} are sheared (largest cosine between axes "
            f"{report.shear:.3g}); a SimpleITK image needs orthogonal axes.",
            name,
            details={"shear": report.shear},
        )
    spacing_mm = np.array(report.scale_factors)
    direction = A_lps_mm[:3, :3] / spacing_mm
    image = sitk.GetImageFromArray(ijk_to_kji_array(data))
    image.SetSpacing([float(value) for value in spacing_mm])
    image.SetOrigin([float(value) for value in A_lps_mm[:3, 3]])
    image.SetDirection([float(value) for value in direction.ravel()])
    return image


def array_from_sitk_image(image: sitk.Image) -> tuple[NDArray[Any], Matrix]:
    """Return ``(data_ijk, affine_ras_m_from_voxel)`` of a 3D scalar SimpleITK image.

    ``data_ijk`` is a canonical voxel array indexed ``[i, j, k]`` and the affine maps
    ``(i, j, k)`` to RAS metres. Inverse of :func:`sitk_image_from_array`.

    Raises ``CortexNavError(UNSUPPORTED_IMAGE)`` when the image is not three-dimensional or
    has more than one component per voxel.
    """
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise CortexNavError(
            ErrorCode.UNSUPPORTED_IMAGE,
            f"The SimpleITK image has {image.GetDimension()} dimension(s) and "
            f"{image.GetNumberOfComponentsPerPixel()} component(s) per voxel; a 3D scalar "
            "image is required.",
            "sitk_image",
        )
    data_ijk = canonical_voxels(
        kji_to_ijk_array(sitk.GetArrayFromImage(image)), affected="sitk_image"
    )
    direction = np.array(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    A_lps_mm = np.eye(4)
    A_lps_mm[:3, :3] = direction * np.array(image.GetSpacing(), dtype=np.float64)
    A_lps_mm[:3, 3] = image.GetOrigin()
    return data_ijk, affine_lps_mm_to_ras_m(A_lps_mm, name="sitk_image affine")


def to_sitk_image(volume: VolumeData | ImportedVolume) -> sitk.Image:
    """Build a SimpleITK image from a volume; see :func:`sitk_image_from_array`."""
    name = f"volume:{volume.id}" if isinstance(volume, VolumeData) else "imported_volume"
    return sitk_image_from_array(volume.data_ijk, volume.affine_ras_m_from_voxel, name=name)
