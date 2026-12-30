"""The boundary to SimpleITK: array order, LPS millimetres and transform direction.

Expected values are worked out here by hand (negate x and y, multiply by 1000) and not with
the conversion functions under test.
"""

from __future__ import annotations

import numpy as np
import pytest
import SimpleITK as sitk  # noqa: N813 - the library's conventional alias

from mri_robot_core.coordinates import make_rigid, rotation_from_euler_xyz
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.registration import (
    GridImage,
    grid_image_from_sitk,
    itk_transform_text,
    rigid_ras_m_from_itk_transform_text,
    rigid_ras_m_from_sitk_transform,
    sitk_image_from_grid,
    sitk_transform_from_rigid_ras_m,
)

SHAPE = (7, 5, 9)
SPACING_M = (0.0011, 0.0023, 0.0037)
MARKED_VOXELS = {(6, 0, 0): 11.0, (0, 4, 0): 22.0, (0, 0, 8): 33.0, (2, 3, 5): 44.0}
"""Voxels ``(i, j, k)`` with unique values; no two share an index pattern under a swap."""

T_MOVING_FROM_REFERENCE = make_rigid(
    rotation_from_euler_xyz(0.31, -0.52, 0.77), [0.041, -0.027, 0.063]
)


def _lps_mm(point_ras_m):
    x, y, z = point_ras_m
    return np.array([-1000.0 * x, -1000.0 * y, 1000.0 * z])


@pytest.fixture(params=[False, True], ids=["right_handed", "first_axis_flipped"])
def volume(request, volume_tools):
    affine = volume_tools.oblique_grid(
        SHAPE,
        SPACING_M,
        (0.48, -0.36, 0.8),
        0.83,
        (0.031, -0.044, 0.052),
        flip_first_axis=request.param,
    )
    data = np.arange(np.prod(SHAPE), dtype=np.float32).reshape(SHAPE) / 1000.0
    for index, value in MARKED_VOXELS.items():
        data[index] = value
    return GridImage(data, affine, "vol_adapter")


def test_every_marked_voxel_keeps_its_value_and_physical_position(volume):
    image = sitk_image_from_grid(volume)

    assert image.GetSize() == SHAPE
    np.testing.assert_allclose(image.GetSpacing(), np.array(SPACING_M) * 1000.0, rtol=1e-12)
    for (i, j, k), value in MARKED_VOXELS.items():
        assert image.GetPixel(i, j, k) == value
        expected = _lps_mm((volume.affine_ras_m_from_voxel @ [i, j, k, 1.0])[:3])
        np.testing.assert_allclose(
            image.TransformIndexToPhysicalPoint((i, j, k)), expected, atol=1e-9
        )
    # SimpleITK hands arrays back indexed [k, j, i].
    as_kji = sitk.GetArrayViewFromImage(image)
    assert as_kji.shape == SHAPE[::-1]
    assert as_kji[5, 3, 2] == 44.0


def test_a_volume_survives_the_round_trip_unchanged(volume):
    restored = grid_image_from_sitk(sitk_image_from_grid(volume), volume_id="vol_adapter")

    np.testing.assert_array_equal(restored.data_ijk, volume.data_ijk)
    np.testing.assert_allclose(
        restored.affine_ras_m_from_voxel, volume.affine_ras_m_from_voxel, atol=1e-15
    )
    assert restored.shape_ijk == SHAPE
    assert restored.volume_id == "vol_adapter"


def test_a_physical_point_is_found_in_the_voxel_it_belongs_to(volume):
    image = sitk_image_from_grid(volume)
    point_ras_m = (volume.affine_ras_m_from_voxel @ [2.2, 2.9, 5.1, 1.0])[:3]

    index = image.TransformPhysicalPointToIndex(tuple(_lps_mm(point_ras_m)))

    assert index == (2, 3, 5)
    assert image.GetPixel(*index) == 44.0


def test_integer_volumes_are_accepted_and_cast(volume_tools):
    affine = volume_tools.oblique_grid(SHAPE, SPACING_M, (0.0, 0.0, 1.0), 0.2, (0.0, 0.0, 0.0))
    data = np.arange(np.prod(SHAPE), dtype=np.int16).reshape(SHAPE)

    image = sitk_image_from_grid(GridImage(data, affine, "vol_int"))

    assert image.GetPixelID() == sitk.sitkFloat32
    assert image.GetPixel(6, 4, 8) == float(data[6, 4, 8])


@pytest.mark.failure_scenario
@pytest.mark.parametrize(
    ("kind", "code"),
    [
        ("sheared", ErrorCode.UNSUPPORTED_IMAGE),
        ("non_finite", ErrorCode.NON_FINITE_VALUE),
        ("two_dimensional", ErrorCode.INVALID_INPUT),
        ("complex", ErrorCode.INVALID_INPUT),
        ("singular", ErrorCode.INVALID_TRANSFORM),
    ],
)
def test_volumes_simpleitk_cannot_represent_are_refused(volume_tools, kind, code):
    affine = volume_tools.oblique_grid(SHAPE, SPACING_M, (0.48, -0.36, 0.8), 0.83, (0, 0, 0))
    data = np.ones(SHAPE, dtype=np.float32)
    if kind == "sheared":
        affine = affine.copy()
        affine[:3, 1] += 0.2 * affine[:3, 0]
    elif kind == "non_finite":
        data[1, 2, 3] = np.inf
    elif kind == "two_dimensional":
        data = data[0]
    elif kind == "complex":
        data = data.astype(complex)
    else:
        affine = affine.copy()
        affine[:3, 2] = 0.0

    with pytest.raises(CortexNavError) as caught:
        sitk_image_from_grid(GridImage(data, affine, "vol_bad"))

    assert caught.value.code is code


def test_a_transform_maps_the_same_landmark_in_both_conventions():
    transform = sitk_transform_from_rigid_ras_m(T_MOVING_FROM_REFERENCE)
    landmark_reference_m = np.array([0.012, -0.034, 0.056])
    landmark_moving_m = (T_MOVING_FROM_REFERENCE @ [*landmark_reference_m, 1.0])[:3]

    mapped = transform.TransformPoint(tuple(_lps_mm(landmark_reference_m)))

    np.testing.assert_allclose(mapped, _lps_mm(landmark_moving_m), atol=1e-9)
    np.testing.assert_allclose(
        rigid_ras_m_from_sitk_transform(transform), T_MOVING_FROM_REFERENCE, atol=1e-12
    )


def test_a_centred_or_composite_transform_converts_to_the_same_matrix():
    plain = sitk_transform_from_rigid_ras_m(T_MOVING_FROM_REFERENCE)
    centred = sitk.Euler3DTransform()
    centred.SetCenter((12.0, -7.0, 31.0))
    centred.SetMatrix(plain.GetMatrix())
    centre = np.array(centred.GetCenter())
    rotation = np.array(plain.GetMatrix()).reshape(3, 3)
    centred.SetTranslation(tuple(rotation @ centre + plain.GetTranslation() - centre))
    composite = sitk.CompositeTransform([centred])

    for transform in (centred, composite):
        np.testing.assert_allclose(
            rigid_ras_m_from_sitk_transform(transform), T_MOVING_FROM_REFERENCE, atol=1e-12
        )


@pytest.mark.failure_scenario
def test_a_transform_that_is_not_rigid_is_refused():
    scaled = sitk.ScaleTransform(3, (1.1, 1.0, 1.0))

    with pytest.raises(CortexNavError) as caught:
        rigid_ras_m_from_sitk_transform(scaled)
    assert caught.value.code is ErrorCode.INVALID_TRANSFORM

    with pytest.raises(CortexNavError) as caught:
        sitk_transform_from_rigid_ras_m(np.diag([1.1, 1.0, 1.0, 1.0]))
    assert caught.value.code is ErrorCode.INVALID_TRANSFORM


def test_the_transform_file_is_standard_itk_text_and_reads_back():
    text = itk_transform_text(T_MOVING_FROM_REFERENCE)

    assert text.startswith("#Insight Transform File V1.0")
    assert "Transform: Euler3DTransform_double_3_3" in text
    np.testing.assert_allclose(
        rigid_ras_m_from_itk_transform_text(text), T_MOVING_FROM_REFERENCE, atol=1e-12
    )
    # The file holds LPS millimetres: its translation is the hand-converted one.
    parameters = [
        float(value)
        for value in next(
            line for line in text.splitlines() if line.startswith("Parameters:")
        ).split()[1:]
    ]
    np.testing.assert_allclose(parameters[3:], _lps_mm(T_MOVING_FROM_REFERENCE[:3, 3]), atol=1e-9)


@pytest.mark.failure_scenario
def test_unreadable_transform_text_is_refused():
    with pytest.raises(CortexNavError) as caught:
        rigid_ras_m_from_itk_transform_text("this is not a transform file\n")

    assert caught.value.code is ErrorCode.INVALID_TRANSFORM
