"""NIfTI files that must be refused: each gives a structured error and no volume."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io import import_volume, read_nifti

pytestmark = pytest.mark.failure_scenario


def _mm(affine_m: np.ndarray) -> np.ndarray:
    scaled = affine_m.copy()
    scaled[:3] *= 1000.0
    return scaled


def _refused(path: Path) -> CortexNavError:
    """Import through both entry points; both must raise the same error and return nothing."""
    with pytest.raises(CortexNavError) as direct:
        read_nifti(path)
    with pytest.raises(CortexNavError) as dispatched:
        import_volume(path)
    assert dispatched.value.code is direct.value.code
    assert direct.value.affected == "nifti_file"
    assert direct.value.action
    return direct.value


def test_4d_image_is_refused(tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any) -> None:
    data = np.stack([landmark_volume.data_ijk] * 4, axis=-1)
    path = write_raw_nifti(
        tmp_path / "series.nii", data, sform=_mm(landmark_volume.affine_ras_m_from_voxel)
    )
    error = _refused(path)
    assert error.code is ErrorCode.UNSUPPORTED_IMAGE
    assert "4D image with 4 volumes" in error.message
    assert "one time point" in error.action
    assert error.details["shape"] == [12, 17, 9, 4]


def test_vector_image_is_refused(
    tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any
) -> None:
    data = np.stack([landmark_volume.data_ijk] * 3, axis=-1)[:, :, :, np.newaxis, :]
    path = write_raw_nifti(
        tmp_path / "vector.nii", data, sform=_mm(landmark_volume.affine_ras_m_from_voxel)
    )
    error = _refused(path)
    assert error.code is ErrorCode.UNSUPPORTED_IMAGE
    assert "vector image with 3 components" in error.message
    assert "single scalar component" in error.action


def test_rgb_image_is_refused(tmp_path: Path, landmark_volume: Any) -> None:
    rgb = np.zeros(landmark_volume.shape_ijk, dtype=[("R", "u1"), ("G", "u1"), ("B", "u1")])
    path = tmp_path / "rgb.nii"
    nib.Nifti1Image(rgb, _mm(landmark_volume.affine_ras_m_from_voxel)).to_filename(str(path))
    error = _refused(path)
    assert error.code is ErrorCode.UNSUPPORTED_IMAGE
    assert "several components per voxel" in error.message


def test_complex_image_is_refused(
    tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any
) -> None:
    data = landmark_volume.data_ijk.astype(np.complex64) * (1.0 + 0.5j)
    path = write_raw_nifti(
        tmp_path / "complex.nii", data, sform=_mm(landmark_volume.affine_ras_m_from_voxel)
    )
    error = _refused(path)
    assert error.code is ErrorCode.UNSUPPORTED_IMAGE
    assert "complex-valued" in error.message
    assert "magnitude" in error.action


def test_sheared_affine_is_refused(
    tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any
) -> None:
    sheared = _mm(landmark_volume.affine_ras_m_from_voxel)
    sheared[:3, 1] += 0.15 * sheared[:3, 0]
    path = write_raw_nifti(tmp_path / "sheared.nii", landmark_volume.data_ijk, sform=sheared)
    error = _refused(path)
    assert error.code is ErrorCode.UNSUPPORTED_IMAGE
    assert "sheared geometry" in error.message
    assert "Resample" in error.action
    assert error.details["shear"] > error.details["shear_tolerance"]


def test_non_finite_voxels_are_refused_with_their_count(
    tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any
) -> None:
    data = landmark_volume.data_ijk.astype(np.float32)
    data[3, 4, 5] = np.nan
    data[7, 1, 2] = -np.inf
    data[7, 1, 3] = np.inf
    path = write_raw_nifti(
        tmp_path / "nan.nii", data, sform=_mm(landmark_volume.affine_ras_m_from_voxel)
    )
    error = _refused(path)
    assert error.code is ErrorCode.NON_FINITE_VALUE
    assert error.details["count"] == 3
    assert error.details["first_index_ijk"] == [3, 4, 5]
    assert "3 non-finite" in error.message
    assert "Replace NaN" in error.action


def test_singular_affine_is_refused(
    tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any
) -> None:
    flat = _mm(landmark_volume.affine_ras_m_from_voxel)
    flat[:3, 2] = flat[:3, 1]
    path = write_raw_nifti(tmp_path / "flat.nii", landmark_volume.data_ijk, sform=flat)
    assert _refused(path).code is ErrorCode.UNSUPPORTED_IMAGE


def test_truncated_file_is_refused(
    tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any
) -> None:
    path = write_raw_nifti(
        tmp_path / "whole.nii",
        landmark_volume.data_ijk,
        sform=_mm(landmark_volume.affine_ras_m_from_voxel),
    )
    short = tmp_path / "short.nii"
    short.write_bytes(path.read_bytes()[:1000])
    error = _refused(short)
    assert error.code is ErrorCode.UNSUPPORTED_IMAGE
    assert "truncated" in error.message


def test_file_that_is_not_nifti_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "text.nii"
    path.write_bytes(b"this is not an image" * 40)
    assert _refused(path).code is ErrorCode.UNSUPPORTED_IMAGE


def test_errors_do_not_name_the_file(
    tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any
) -> None:
    data = np.stack([landmark_volume.data_ijk] * 2, axis=-1)
    path = write_raw_nifti(
        tmp_path / "DOE_JANE_19700101.nii", data, sform=_mm(landmark_volume.affine_ras_m_from_voxel)
    )
    error = _refused(path)
    text = f"{error.message} {error.action} {error.affected} {error.details}"
    assert "DOE" not in text
    assert str(tmp_path) not in text

    broken = tmp_path / "DOE_JANE_broken.nii"
    broken.write_bytes(b"not an image" * 50)
    error = _refused(broken)
    assert error.__cause__ is None
    assert "DOE" not in f"{error.message} {error.details}"
