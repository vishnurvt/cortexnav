"""Reading a project's stored volumes, and the NIfTI copy that 3D Slicer loads.

A volume is stored twice, as two artifacts:

* ``voxels``: the canonical array (``.npy``, ``data_ijk[i, j, k]``), which every computation
  of the service reads. Its geometry is the volume record's ``affine_ras_m_from_voxel``.
* ``nifti``: the same array as a NIfTI-1 file (``.nii.gz``) whose header carries the same
  geometry in RAS millimetres, for 3D Slicer and other viewers.

The NIfTI header is checked against the record with SimpleITK, whose ITK reader is the one
3D Slicer uses, before the file is offered as an output.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import SimpleITK as sitk  # noqa: N813 - the library's conventional alias

from mri_robot_core.coordinates import Matrix, affine_lps_mm_to_ras_m
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io import VolumeData, load_data_ijk, max_corner_distance_m
from mri_robot_core.models import FRAME_IMAGE_REFERENCE, Volume
from mri_robot_core.project import ProjectManifest, object_key
from mri_robot_core.registration import GridImage

__all__ = [
    "MEDIA_JSON",
    "MEDIA_NIFTI",
    "MEDIA_NPY",
    "MEDIA_PNG",
    "MEDIA_TRANSFORM",
    "NIFTI_EXTENSION",
    "NIFTI_GEOMETRY_TOLERANCE_M",
    "ROLE_NIFTI",
    "ROLE_VOXELS",
    "fixed_volume",
    "grid_image",
    "load_volume",
    "nifti_header_geometry",
    "require_nifti_geometry",
    "require_volume",
    "volume_artifact_ids",
    "volume_of_frame",
]

ROLE_VOXELS: Final = "voxels"
ROLE_NIFTI: Final = "nifti"
NIFTI_EXTENSION: Final = "nii.gz"
MEDIA_NPY: Final = "application/x-npy"
MEDIA_NIFTI: Final = "application/x-nifti"
MEDIA_JSON: Final = "application/json"
MEDIA_PNG: Final = "image/png"
MEDIA_TRANSFORM: Final = "text/plain"

NIFTI_GEOMETRY_TOLERANCE_M: Final = 1e-6
"""Largest distance in metres, at any corner voxel, between where a written NIfTI header
puts the grid and where the volume record puts it. NIfTI-1 stores its geometry in single
precision, which moves a head-sized grid by about 1e-8 m; one micrometre is far above that
and far below a voxel."""


def require_volume(manifest: ProjectManifest, volume_id: str) -> Volume:
    """Return a stored volume; raises ``CortexNavError(NOT_FOUND)`` when there is none."""
    volume = manifest.volumes.get(volume_id)
    if volume is None:
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"The project has no volume {volume_id!r}.",
            object_key("volume", volume_id),
            action="Import the volume first, or correct the volume id.",
        )
    return volume


def fixed_volume(manifest: ProjectManifest) -> Volume | None:
    """The volume whose frame is ``image_reference``, or ``None`` when none is imported."""
    return volume_of_frame(manifest, FRAME_IMAGE_REFERENCE)


def volume_of_frame(manifest: ProjectManifest, frame: str) -> Volume | None:
    """The volume that lives in the image frame ``frame``, or ``None``."""
    return next((item for item in manifest.volumes.values() if item.frame == frame), None)


def load_volume(directory: Path, manifest: ProjectManifest, volume_id: str) -> VolumeData:
    """Read a stored volume's voxels and check them against its record.

    Raises ``NOT_FOUND`` for an unknown volume, ``ARTIFACT_MISSING`` when the file is gone
    and ``ARTIFACT_CORRUPTED`` when the voxels are not the ones the record describes.
    """
    volume = require_volume(manifest, volume_id)
    return VolumeData(
        volume=volume, data_ijk=load_data_ijk(directory / volume.artifact.relative_path)
    )


def grid_image(volume: VolumeData) -> GridImage:
    """The volume as the registration package's grid image (array, affine in RAS metres, id)."""
    return GridImage(
        data_ijk=volume.data_ijk,
        affine_ras_m_from_voxel=volume.volume.affine_array(),
        volume_id=volume.volume.id,
    )


def volume_artifact_ids(manifest: ProjectManifest, volume: Volume) -> dict[str, str]:
    """Map ``voxels`` and, when stored, ``nifti`` to the artifact ids of a volume."""
    found = {ROLE_VOXELS: volume.artifact.id}
    lineage = manifest.lineage.get(object_key("volume", volume.id))
    for artifact_id in () if lineage is None else lineage.artifact_ids:
        ref = manifest.artifacts.get(artifact_id)
        if ref is not None and ref.relative_path.endswith(f".{NIFTI_EXTENSION}"):
            found[ROLE_NIFTI] = artifact_id
            break
    return found


def nifti_header_geometry(path: Path) -> tuple[Matrix, tuple[int, int, int]]:
    """Read a NIfTI header with SimpleITK and return its affine in RAS metres and its shape.

    Only the header is read. SimpleITK reports origin, spacing and direction in LPS
    millimetres; they are converted with the core's conversion.

    Raises ``CortexNavError(ARTIFACT_CORRUPTED)`` when the file cannot be read as a 3D image.
    """
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    try:
        reader.ReadImageInformation()
    except RuntimeError as exc:
        raise CortexNavError(
            ErrorCode.ARTIFACT_CORRUPTED,
            f"The NIfTI file {path.name} cannot be read back.",
            "nifti_file",
            details={"reader": "SimpleITK", "problem": str(exc).strip().splitlines()[-1][:300]},
        ) from exc
    if reader.GetDimension() != 3:
        raise CortexNavError(
            ErrorCode.ARTIFACT_CORRUPTED,
            f"The NIfTI file {path.name} reads back with {reader.GetDimension()} dimensions.",
            "nifti_file",
        )
    direction = np.array(reader.GetDirection(), dtype=np.float64).reshape(3, 3)
    A_lps_mm_from_voxel = np.eye(4)
    A_lps_mm_from_voxel[:3, :3] = direction * np.array(reader.GetSpacing(), dtype=np.float64)
    A_lps_mm_from_voxel[:3, 3] = reader.GetOrigin()
    size = reader.GetSize()
    shape_ijk = (int(size[0]), int(size[1]), int(size[2]))
    return affine_lps_mm_to_ras_m(A_lps_mm_from_voxel, name="nifti header affine"), shape_ijk


def require_nifti_geometry(
    path: Path, affine_ras_m_from_voxel: Matrix, shape_ijk: tuple[int, int, int]
) -> float:
    """Require a written NIfTI file to put the grid where the record puts it.

    Returns the largest corner distance in metres. Raises
    ``CortexNavError(ARTIFACT_CORRUPTED)`` when the shape differs or the distance exceeds
    :data:`NIFTI_GEOMETRY_TOLERANCE_M`.
    """
    header_affine, header_shape = nifti_header_geometry(path)
    if header_shape != tuple(shape_ijk):
        raise CortexNavError(
            ErrorCode.ARTIFACT_CORRUPTED,
            f"The NIfTI file {path.name} reads back with shape {header_shape}, not "
            f"{tuple(shape_ijk)}.",
            "nifti_file",
        )
    distance_m = max_corner_distance_m(header_affine, affine_ras_m_from_voxel, shape_ijk)
    if distance_m > NIFTI_GEOMETRY_TOLERANCE_M:
        raise CortexNavError(
            ErrorCode.ARTIFACT_CORRUPTED,
            f"The NIfTI file {path.name} puts the grid {distance_m * 1000.0:.6f} mm away from "
            "the volume record.",
            "nifti_file",
            details={"max_corner_distance_m": distance_m},
        )
    return distance_m
