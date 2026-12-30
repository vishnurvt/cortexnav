"""The explicit SimpleITK adapters: LPS millimetres and KJI arrays on one side, RAS metres
and IJK arrays on the other."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import SimpleITK as sitk  # noqa: N813

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io import (
    array_from_sitk_image,
    read_nifti,
    sitk_image_from_array,
    to_sitk_image,
    write_nifti,
)


def _lps_mm(points_ras_m: np.ndarray) -> np.ndarray:
    return points_ras_m * np.array([-1000.0, -1000.0, 1000.0])


def test_landmarks_keep_their_physical_position_in_simpleitk(landmark_volume: Any) -> None:
    image = sitk_image_from_array(landmark_volume.data_ijk, landmark_volume.affine_ras_m_from_voxel)
    assert image.GetSize() == landmark_volume.shape_ijk
    assert image.GetSpacing() == pytest.approx(tuple(landmark_volume.spacing_m * 1000.0), abs=1e-9)
    expected_lps_mm = _lps_mm(landmark_volume.landmark_positions_m())
    for index, value, expected in zip(
        landmark_volume.landmarks_ijk,
        landmark_volume.landmark_values(),
        expected_lps_mm,
        strict=True,
    ):
        position = [int(n) for n in index]
        # SimpleITK indexes (x, y, z) = (i, j, k) and reports LPS millimetres.
        assert image.GetPixel(*position) == int(value)
        physical = image.TransformIndexToPhysicalPoint(position)
        assert np.linalg.norm(np.array(physical) - expected) < 1e-6  # millimetres


def test_simpleitk_array_view_is_kji(landmark_volume: Any) -> None:
    image = sitk_image_from_array(landmark_volume.data_ijk, landmark_volume.affine_ras_m_from_voxel)
    kji = sitk.GetArrayViewFromImage(image)
    assert kji.shape == landmark_volume.shape_ijk[::-1]
    assert kji[5, 11, 2] == landmark_volume.data_ijk[2, 11, 5]


@pytest.mark.gate
def test_round_trip_through_simpleitk_preserves_landmarks(
    landmark_volume: Any, located_landmarks_m: Any
) -> None:
    image = sitk_image_from_array(landmark_volume.data_ijk, landmark_volume.affine_ras_m_from_voxel)
    data_ijk, affine = array_from_sitk_image(image)
    assert np.array_equal(data_ijk, landmark_volume.data_ijk)
    assert data_ijk.dtype == landmark_volume.data_ijk.dtype

    class Returned:
        def __init__(self) -> None:
            self.data_ijk = data_ijk

        def voxel_to_physical(self, indices: np.ndarray) -> np.ndarray:
            return indices @ affine[:3, :3].T + affine[:3, 3]

    located = located_landmarks_m(Returned(), landmark_volume)
    errors = np.linalg.norm(located - landmark_volume.landmark_positions_m(), axis=1)
    assert errors.max() < 1e-9


def test_round_trip_keeps_a_left_handed_index_space(make_landmark_volume: Any) -> None:
    # i to the right, j to anterior, k to inferior: det < 0. Nothing may be flipped to fix it.
    volume = make_landmark_volume(base=np.diag([1.0, 1.0, -1.0]))
    assert np.linalg.det(volume.direction) < 0
    image = sitk_image_from_array(volume.data_ijk, volume.affine_ras_m_from_voxel)
    data_ijk, affine = array_from_sitk_image(image)
    assert np.array_equal(data_ijk, volume.data_ijk)
    assert np.allclose(affine, volume.affine_ras_m_from_voxel, atol=1e-12)


def test_imported_volume_converts_directly(tmp_path: Path, landmark_volume: Any) -> None:
    path = tmp_path / "volume.nii.gz"
    write_nifti(path, landmark_volume.data_ijk, landmark_volume.affine_ras_m_from_voxel)
    image = to_sitk_image(read_nifti(path))
    physical = image.TransformIndexToPhysicalPoint([2, 11, 5])
    expected = _lps_mm(landmark_volume.landmark_positions_m()[5])
    assert np.linalg.norm(np.array(physical) - expected) < 1e-3  # 1 micrometre, in millimetres


def test_resampling_in_simpleitk_samples_the_expected_voxel(landmark_volume: Any) -> None:
    """A point given in physical space is read back from the voxel that holds it."""
    image = sitk_image_from_array(landmark_volume.data_ijk, landmark_volume.affine_ras_m_from_voxel)
    for position, value in zip(
        _lps_mm(landmark_volume.landmark_positions_m()),
        landmark_volume.landmark_values(),
        strict=True,
    ):
        index = image.TransformPhysicalPointToIndex([float(v) for v in position])
        assert image.GetPixel(*index) == int(value)


@pytest.mark.failure_scenario
def test_sheared_geometry_is_not_handed_to_simpleitk(landmark_volume: Any) -> None:
    sheared = landmark_volume.affine_ras_m_from_voxel.copy()
    sheared[:3, 1] += 0.2 * sheared[:3, 0]
    with pytest.raises(CortexNavError) as caught:
        sitk_image_from_array(landmark_volume.data_ijk, sheared)
    assert caught.value.code is ErrorCode.UNSUPPORTED_IMAGE


@pytest.mark.failure_scenario
def test_vector_and_2d_simpleitk_images_are_refused() -> None:
    with pytest.raises(CortexNavError) as caught:
        array_from_sitk_image(sitk.Image(4, 5, sitk.sitkInt16))
    assert caught.value.code is ErrorCode.UNSUPPORTED_IMAGE
    with pytest.raises(CortexNavError) as caught:
        array_from_sitk_image(sitk.Image([4, 5, 6], sitk.sitkVectorFloat32, 3))
    assert caught.value.code is ErrorCode.UNSUPPORTED_IMAGE
