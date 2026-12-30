"""Before-and-after overlay data for inspecting an image registration."""

from __future__ import annotations

import numpy as np
import pytest

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.registration import (
    build_inspection_overlays,
    checkerboard,
    default_image_registration_parameters,
    register_images_rigid,
)


@pytest.fixture(scope="module")
def registered(image_case_factory):
    case = image_case_factory("overlay", rotation_deg=(9, -7, 11), translation_mm=(5, 6, -4))
    parameters = default_image_registration_parameters(additional={"probe_rotation_deg": 0.0})
    return case, register_images_rigid(case.fixed, case.moving, parameters)


def test_checkerboard_alternates_tiles_along_every_axis():
    first = np.zeros((4, 6, 5), dtype=np.float32)
    second = np.ones((4, 6, 5), dtype=np.float32)

    board = checkerboard(first, second, 2)

    assert board.shape == (4, 6, 5)
    assert board[0, 0, 0] == 0.0
    assert board[1, 1, 1] == 0.0
    assert board[2, 0, 0] == 1.0
    assert board[0, 2, 0] == 1.0
    assert board[0, 0, 2] == 1.0
    assert board[2, 2, 0] == 0.0
    assert board[2, 2, 2] == 1.0
    assert board[3, 5, 4] == 1.0  # tiles (1, 2, 2): an odd sum
    # With tiles of one voxel the parity of the index sum decides.
    fine = checkerboard(first, second, 1)
    i, j, k = np.indices(first.shape)
    np.testing.assert_array_equal(fine, (i + j + k) % 2)


@pytest.mark.parametrize(
    ("first_shape", "second_shape", "tile"),
    [((4, 4, 4), (4, 4, 5), 2), ((4, 4), (4, 4), 2), ((4, 4, 4), (4, 4, 4), 0)],
)
def test_checkerboard_rejects_mismatched_arrays_and_empty_tiles(first_shape, second_shape, tile):
    with pytest.raises(CortexNavError) as caught:
        checkerboard(np.zeros(first_shape), np.zeros(second_shape), tile)

    assert caught.value.code is ErrorCode.INVALID_INPUT


def test_overlays_are_display_arrays_on_the_fixed_grid(registered):
    case, outcome = registered

    overlays = build_inspection_overlays(
        case.fixed, case.moving, outcome.T_image_moving_from_image_reference
    )

    np.testing.assert_array_equal(
        overlays.affine_ras_m_from_voxel, case.fixed.affine_ras_m_from_voxel
    )
    for name in (
        "fixed",
        "moving_before",
        "moving_after",
        "checkerboard_before",
        "checkerboard_after",
        "difference_before",
        "difference_after",
    ):
        array = getattr(overlays, name)
        assert array.shape == case.fixed.shape_ijk, name
        assert array.dtype == np.float32, name
        assert 0.0 <= float(array.min()) <= float(array.max()) <= 1.0, name
    assert overlays.tile_voxels == 9  # ceil(52 / 6)
    np.testing.assert_array_equal(
        overlays.checkerboard_after,
        checkerboard(overlays.fixed, overlays.moving_after, overlays.tile_voxels),
    )
    np.testing.assert_array_equal(
        overlays.difference_before, np.abs(overlays.fixed - overlays.moving_before)
    )


def test_registration_removes_most_of_the_difference_for_one_contrast(registered):
    case, outcome = registered

    overlays = build_inspection_overlays(
        case.fixed, case.moving, outcome.T_image_moving_from_image_reference, tiles=4
    )

    assert overlays.mean_abs_difference_after < 0.25 * overlays.mean_abs_difference_before
    assert overlays.mean_abs_difference_after == pytest.approx(
        float(overlays.difference_after.mean())
    )
    assert overlays.tile_voxels == 13
    # Aligned images make a seamless checkerboard: it is close to the fixed image everywhere.
    seam_after = float(np.abs(overlays.checkerboard_after - overlays.fixed).mean())
    seam_before = float(np.abs(overlays.checkerboard_before - overlays.fixed).mean())
    assert seam_after < 0.3 * seam_before


def test_a_result_marked_invalid_can_still_be_inspected(registered):
    case, outcome = registered
    doubtful = outcome.T_image_moving_from_image_reference.updated(
        valid=False, invalid_reason="failed a quality check"
    )

    overlays = build_inspection_overlays(case.fixed, case.moving, doubtful)

    assert overlays.moving_after.shape == case.fixed.shape_ijk


@pytest.mark.failure_scenario
def test_overlays_refuse_the_inverse_direction_and_a_bad_tile_count(registered):
    case, outcome = registered

    with pytest.raises(CortexNavError) as caught:
        build_inspection_overlays(
            case.fixed, case.moving, outcome.T_image_reference_from_image_moving
        )
    assert caught.value.code is ErrorCode.FRAME_MISMATCH

    with pytest.raises(CortexNavError) as caught:
        build_inspection_overlays(
            case.fixed, case.moving, outcome.T_image_moving_from_image_reference, tiles=0
        )
    assert caught.value.code is ErrorCode.INVALID_INPUT


def test_a_constant_image_displays_as_zeros(registered):
    case, outcome = registered
    flat = type(case.fixed)(
        np.full(case.fixed.shape_ijk, 3.0, dtype=np.float32),
        case.fixed.affine_ras_m_from_voxel,
        "vol_fixed",
    )

    overlays = build_inspection_overlays(
        flat, case.moving, outcome.T_image_moving_from_image_reference
    )

    assert float(overlays.fixed.max()) == 0.0
