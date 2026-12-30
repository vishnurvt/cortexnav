"""Field-of-view measurement: foreground rule, cut faces and unmatched foreground.

Expected shares are counted here by slicing the arrays, not with the functions under test.
"""

from __future__ import annotations

import numpy as np
import pytest

from mri_robot_core.coordinates import make_rigid, rotation_from_euler_xyz
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.registration import (
    FIELD_OF_VIEW_FACES,
    FOREGROUND_RULE,
    GridImage,
    foreground_mask,
    measure_field_of_view,
)

SHAPE = (20, 24, 18)
SPACING_M = (0.0020, 0.0025, 0.0040)
BOX = (slice(4, 14), slice(6, 20), slice(5, 13))
"""A box of 10 x 14 x 8 voxels, off-centre, at least four voxels from every face."""
BOX_VOXELS = 10 * 14 * 8


def _box_volume(extra_noise: float = 0.0) -> np.ndarray:
    data = np.full(SHAPE, 0.05, dtype=np.float32)
    data[BOX] = 0.8
    if extra_noise:
        data += np.random.default_rng(4).normal(scale=extra_noise, size=SHAPE).astype(np.float32)
    return data


@pytest.fixture
def affine(volume_tools):
    return volume_tools.oblique_grid(
        SHAPE, SPACING_M, (0.36, -0.48, 0.8), 0.4, (0.012, -0.007, 0.021)
    )


def _shifted(affine: np.ndarray, voxels_ijk: tuple[float, float, float]) -> np.ndarray:
    """The same grid moved by a number of its own voxels along each array axis."""
    moved = affine.copy()
    moved[:3, 3] += affine[:3, :3] @ np.array(voxels_ijk, dtype=np.float64)
    return moved


# --------------------------------------------------------------------------------------
# Foreground rule
# --------------------------------------------------------------------------------------


def test_the_threshold_separates_object_from_background():
    data = _box_volume(extra_noise=0.02)

    mask, threshold = foreground_mask(data)

    assert 0.05 < threshold < 0.8
    expected = np.zeros(SHAPE, dtype=bool)
    expected[BOX] = True
    np.testing.assert_array_equal(mask, expected)
    assert "Otsu" in FOREGROUND_RULE


def test_a_few_very_bright_voxels_do_not_lift_the_threshold_above_the_object():
    data = _box_volume(extra_noise=0.02)
    data[0, 0, :3] = 50.0

    mask, threshold = foreground_mask(data)

    assert threshold < 0.7
    assert int(mask[BOX].sum()) == BOX_VOXELS


def test_an_image_with_one_intensity_has_no_foreground(affine):
    flat = np.full(SHAPE, 3.0, dtype=np.float32)

    mask, threshold = foreground_mask(flat)
    report = measure_field_of_view(
        GridImage(flat, affine, "vol_fixed"),
        GridImage(_box_volume(), affine, "vol_moving"),
        np.eye(4),
    )

    assert threshold is None
    assert not mask.any()
    assert report.fixed_threshold is None
    assert report.fixed_foreground_voxels == 0
    assert set(report.fixed_foreground_beyond_moving_face.values()) == {0.0}
    assert report.fixed_foreground_outside_moving == 0.0


# --------------------------------------------------------------------------------------
# Each image on its own
# --------------------------------------------------------------------------------------


def test_an_object_inside_both_grids_touches_no_face(affine):
    image = GridImage(_box_volume(extra_noise=0.02), affine, "vol_fixed")
    other = GridImage(_box_volume(extra_noise=0.02), affine, "vol_moving")

    report = measure_field_of_view(image, other, np.eye(4))

    assert tuple(report.fixed_face_foreground_share) == FIELD_OF_VIEW_FACES
    for shares in (
        report.fixed_face_foreground_share,
        report.moving_face_foreground_share,
        report.fixed_foreground_beyond_moving_face,
        report.moving_foreground_beyond_fixed_face,
    ):
        assert set(shares.values()) == {0.0}
    assert report.fixed_foreground_voxels == BOX_VOXELS
    assert report.worst_face_share[2] == 0.0
    assert report.worst_unmatched[2] == 0.0


@pytest.mark.parametrize(
    ("crop", "face", "expected"),
    [
        ((slice(8, None), slice(None), slice(None)), "i_low", (14 * 8) / (24 * 18)),
        ((slice(None, 10), slice(None), slice(None)), "i_high", (14 * 8) / (24 * 18)),
        ((slice(None), slice(10, None), slice(None)), "j_low", (10 * 8) / (20 * 18)),
        ((slice(None), slice(None, 15), slice(None)), "j_high", (10 * 8) / (20 * 18)),
        ((slice(None), slice(None), slice(9, None)), "k_low", (10 * 14) / (20 * 24)),
        ((slice(None), slice(None), slice(None, 9)), "k_high", (10 * 14) / (20 * 24)),
    ],
)
def test_a_grid_that_cuts_the_object_reports_the_cut_face_and_its_share(
    affine, crop, face, expected
):
    # Cropping the array makes one face of the grid pass through the box.
    whole = GridImage(_box_volume(), affine, "vol_moving")
    offset = [index.start or 0 for index in crop]
    cut = GridImage(_box_volume()[crop], _shifted(affine, tuple(offset)), "vol_fixed")

    report = measure_field_of_view(cut, whole, np.eye(4))

    shares = report.fixed_face_foreground_share
    assert shares[face] == pytest.approx(expected)
    assert {name: share for name, share in shares.items() if name != face} == dict.fromkeys(
        (name for name in FIELD_OF_VIEW_FACES if name != face), 0.0
    )
    assert report.worst_face_share == ("fixed", face, pytest.approx(expected))
    assert set(report.moving_face_foreground_share.values()) == {0.0}


# --------------------------------------------------------------------------------------
# Under a transform
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shift_voxels", "face", "beyond_voxels"),
    [
        ((7, 0, 0), "i_low", 3 * 14 * 8),
        ((-9, 0, 0), "i_high", 3 * 14 * 8),
        ((0, 11, 0), "j_low", 5 * 10 * 8),
        ((0, -8, 0), "j_high", 4 * 10 * 8),
        ((0, 0, 7), "k_low", 2 * 10 * 14),
        ((0, 0, -8), "k_high", 3 * 10 * 14),
    ],
)
def test_foreground_beyond_a_face_of_the_other_grid_is_counted_per_face(
    affine, shift_voxels, face, beyond_voxels
):
    # The moving grid is the fixed grid moved by whole voxels, and both images show the same
    # physical box: the part of it that the moving grid misses is known by counting.
    fixed = GridImage(_box_volume(), affine, "vol_fixed")
    moving_affine = _shifted(affine, shift_voxels)
    moving_data = np.full(SHAPE, 0.05, dtype=np.float32)
    lows = [max(0, s.start - d) for s, d in zip(BOX, shift_voxels, strict=True)]
    highs = [min(n, s.stop - d) for s, d, n in zip(BOX, shift_voxels, SHAPE, strict=True)]
    moving_data[lows[0] : highs[0], lows[1] : highs[1], lows[2] : highs[2]] = 0.8
    moving = GridImage(moving_data, moving_affine, "vol_moving")

    report = measure_field_of_view(fixed, moving, np.eye(4))

    expected = beyond_voxels / BOX_VOXELS
    shares = report.fixed_foreground_beyond_moving_face
    assert shares[face] == pytest.approx(expected)
    assert sum(shares.values()) == pytest.approx(expected)
    assert report.fixed_foreground_outside_moving == pytest.approx(expected)
    assert report.worst_unmatched == ("fixed", face, pytest.approx(expected))
    # Everything the moving image shows is inside the fixed grid.
    assert set(report.moving_foreground_beyond_fixed_face.values()) == {0.0}
    assert report.moving_face_foreground_share[face] > 0.0


def test_the_reverse_direction_counts_moving_foreground_beyond_the_fixed_grid(affine):
    # The fixed image is cropped to its first 11 slices along i: three of the box's ten
    # slices are missing from it and present in the moving image.
    moving = GridImage(_box_volume(), affine, "vol_moving")
    fixed = GridImage(_box_volume()[:11], affine, "vol_fixed")

    report = measure_field_of_view(fixed, moving, np.eye(4))

    assert report.moving_foreground_beyond_fixed_face["i_high"] == pytest.approx(0.3)
    assert report.moving_foreground_outside_fixed == pytest.approx(0.3)
    assert set(report.fixed_foreground_beyond_moving_face.values()) == {0.0}
    assert report.worst_unmatched == ("moving", "i_high", pytest.approx(0.3))
    assert "30.0 % of the moving image's foreground lies beyond face i_high of the fixed" in (
        report.describe()
    )


def test_the_transform_is_applied_in_the_stated_direction(affine):
    # Both grids coincide. The transform says the object sits 7 voxels further along +i in
    # the moving image, so the three highest box slices map beyond the moving grid.
    fixed = GridImage(_box_volume(), affine, "vol_fixed")
    moving = GridImage(_box_volume(), affine, "vol_moving")
    displacement_m = affine[:3, :3] @ np.array([7.0, 0.0, 0.0])
    T_image_moving_from_image_reference = make_rigid(np.eye(3), displacement_m)

    report = measure_field_of_view(fixed, moving, T_image_moving_from_image_reference)

    # Box slices i = 4..13 map to 11..20; the grid ends at 19, so one slice is beyond.
    assert report.fixed_foreground_beyond_moving_face["i_high"] == pytest.approx(0.1)
    assert report.fixed_foreground_beyond_moving_face["i_low"] == 0.0
    # In the other direction the moving box maps to i = -3..6: three slices are beyond i_low.
    assert report.moving_foreground_beyond_fixed_face["i_low"] == pytest.approx(0.3)


def test_a_voxel_beyond_two_faces_counts_for_both_and_once_in_the_total(affine):
    fixed = GridImage(_box_volume(), affine, "vol_fixed")
    moving = GridImage(_box_volume(), _shifted(affine, (7, 11, 0)), "vol_moving")

    report = measure_field_of_view(fixed, moving, np.eye(4))

    shares = report.fixed_foreground_beyond_moving_face
    assert shares["i_low"] == pytest.approx(0.3)
    assert shares["j_low"] == pytest.approx(5 / 14)
    union = 1.0 - (7 * 9 * 8) / BOX_VOXELS
    assert report.fixed_foreground_outside_moving == pytest.approx(union)
    assert union < shares["i_low"] + shares["j_low"]


def test_the_report_is_json_ready_and_names_the_worst_cases(affine):
    fixed = GridImage(_box_volume(), affine, "vol_fixed")
    moving = GridImage(_box_volume()[:, :15], affine, "vol_moving")

    report = measure_field_of_view(fixed, moving, np.eye(4)).as_dict()

    assert report["foreground_rule"] == FOREGROUND_RULE
    assert report["worst_unmatched"] == {
        "image": "fixed",
        "beyond_face_of_other_grid": "j_high",
        "share": pytest.approx(5 / 14),
    }
    assert report["worst_face"] == {
        "image": "moving",
        "face": "j_high",
        "share": pytest.approx((10 * 8) / (20 * 18)),
    }
    assert report["fixed_foreground_voxels"] == BOX_VOXELS
    assert report["moving_foreground_voxels"] == 10 * 9 * 8


@pytest.mark.failure_scenario
def test_a_matrix_that_is_not_rigid_is_refused(affine):
    image = GridImage(_box_volume(), affine, "vol_fixed")
    other = GridImage(_box_volume(), affine, "vol_moving")
    scaled = np.diag([1.2, 1.0, 1.0, 1.0])

    with pytest.raises(CortexNavError) as caught:
        measure_field_of_view(image, other, scaled)

    assert caught.value.code is ErrorCode.INVALID_TRANSFORM


def test_rotation_about_the_object_keeps_a_contained_object_inside(affine):
    # A rotation about the box centre by 10 degrees moves no foreground out of a grid that
    # leaves four voxels of margin.
    fixed = GridImage(_box_volume(), affine, "vol_fixed")
    moving = GridImage(_box_volume(), affine, "vol_moving")
    centre = (affine @ [8.5, 12.5, 8.5, 1.0])[:3]
    rotation = rotation_from_euler_xyz(0.0, 0.0, np.radians(10.0))
    T_image_moving_from_image_reference = make_rigid(rotation, centre - rotation @ centre)

    report = measure_field_of_view(fixed, moving, T_image_moving_from_image_reference)

    assert report.worst_unmatched[2] == 0.0
