"""Unit conversions, number formatting and colour rules of the Slicer module's library.

The geometric fixture is oblique and anisotropic: the rotation
``R = 1/3 [[2, -1, 2], [2, 2, -1], [-1, 2, 2]]`` turns every axis, the voxel spacing is
0.9 x 1.5 x 2.4 mm and the offset has three different components. The expected values below
were worked out by hand from those numbers.
"""

from __future__ import annotations

import numpy as np
import pytest
from MRIRobotWorkbenchLib import formatting, styles, units

AFFINE_RAS_M_FROM_VOXEL = [
    [0.0006, -0.0005, 0.0016, -0.0412],
    [0.0006, 0.0010, -0.0008, 0.0734],
    [-0.0003, 0.0010, 0.0016, -0.0257],
    [0.0, 0.0, 0.0, 1.0],
]
VOXEL = (5.0, 21.0, 12.0)
POSITION_M = (-0.0295, 0.0878, 0.0130)

ROTATION = [[2 / 3, -1 / 3, 2 / 3], [2 / 3, 2 / 3, -1 / 3], [-1 / 3, 2 / 3, 2 / 3]]
T_PARENT_FROM_CHILD_M = [
    [*ROTATION[0], 0.012],
    [*ROTATION[1], -0.034],
    [*ROTATION[2], 0.0055],
    [0.0, 0.0, 0.0, 1.0],
]


# Units -------------------------------------------------------------------------------------------


def test_points_scale_by_one_thousand_and_keep_their_axes() -> None:
    assert units.point_m_to_mm((0.0125, -0.031, 0.048)) == pytest.approx((12.5, -31.0, 48.0))
    assert units.point_mm_to_m((12.5, -31.0, 48.0)) == pytest.approx((0.0125, -0.031, 0.048))
    assert units.m_to_mm(0.05) == pytest.approx(50.0)
    assert units.mm_to_m(250.0) == pytest.approx(0.25)
    assert units.rad_to_deg(np.pi / 6) == pytest.approx(30.0)


@pytest.mark.parametrize("bad", [(1.0, 2.0), (1.0, 2.0, 3.0, 4.0), (1.0, float("nan"), 0.0)])
def test_a_point_needs_three_finite_components(bad: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="position_m"):
        units.point_m_to_mm(bad)


def test_rigid_transform_in_millimetres_scales_only_the_translation() -> None:
    converted = units.transform_m_to_mm(T_PARENT_FROM_CHILD_M)
    assert converted[:3, :3] == pytest.approx(np.array(ROTATION))
    assert converted[:3, 3] == pytest.approx([12.0, -34.0, 5.5])
    assert converted[3] == pytest.approx([0.0, 0.0, 0.0, 1.0])
    # The same physical point, once in millimetres and once in metres.
    in_mm = converted @ np.array([10.0, 20.0, -5.0, 1.0])
    assert in_mm[:3] == pytest.approx([26 / 3, -37 / 3, 73 / 6])
    in_m = units.transform_point_m(T_PARENT_FROM_CHILD_M, (0.010, 0.020, -0.005))
    assert np.array(in_m) * 1000.0 == pytest.approx(in_mm[:3])
    assert units.transform_mm_to_m(converted) == pytest.approx(np.array(T_PARENT_FROM_CHILD_M))


def test_scaling_a_whole_rigid_matrix_would_be_wrong() -> None:
    converted = units.transform_m_to_mm(T_PARENT_FROM_CHILD_M)
    naive = np.array(T_PARENT_FROM_CHILD_M) * 1000.0
    assert not np.allclose(converted[:3, :3], naive[:3, :3])


def test_voxel_affine_in_millimetres_scales_spacing_and_offset() -> None:
    ijk_to_ras_mm = units.affine_m_to_ijk_to_ras_mm(AFFINE_RAS_M_FROM_VOXEL)
    assert ijk_to_ras_mm == pytest.approx(
        np.array(
            [
                [0.6, -0.5, 1.6, -41.2],
                [0.6, 1.0, -0.8, 73.4],
                [-0.3, 1.0, 1.6, -25.7],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
    )
    assert (ijk_to_ras_mm @ np.array([*VOXEL, 1.0]))[:3] == pytest.approx([-29.5, 87.8, 13.0])
    assert np.linalg.norm(ijk_to_ras_mm[:3, :3], axis=0) == pytest.approx([0.9, 1.5, 2.4])


def test_voxel_index_of_a_physical_position() -> None:
    index = units.voxel_index_from_position_m(AFFINE_RAS_M_FROM_VOXEL, POSITION_M)
    assert index == pytest.approx(VOXEL, abs=1e-9)
    # Half a voxel along j is 0.75 mm along the j column, not along a world axis.
    shifted = (POSITION_M[0] - 0.00025, POSITION_M[1] + 0.0005, POSITION_M[2] + 0.0005)
    assert units.voxel_index_from_position_m(AFFINE_RAS_M_FROM_VOXEL, shifted) == pytest.approx(
        (5.0, 21.5, 12.0), abs=1e-9
    )


def test_a_singular_affine_is_refused() -> None:
    flat = [[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    with pytest.raises(ValueError, match="cannot be inverted"):
        units.voxel_index_from_position_m(flat, (0.0, 0.0, 0.0))


@pytest.mark.parametrize(
    "matrix",
    [
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.1, 1.0]],
        [[1.0, 0.0, 0.0, float("inf")], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]],
    ],
)
def test_a_malformed_transform_is_refused(matrix: list[list[float]]) -> None:
    with pytest.raises(ValueError, match="transform"):
        units.transform_m_to_mm(matrix)


def test_voxel_array_axes_are_reversed_for_slicer() -> None:
    array_ijk = np.fromfunction(lambda i, j, k: 100 * i + 10 * j + k, (2, 3, 4), dtype=np.int16)
    array_kji = units.array_ijk_to_kji(array_ijk)
    assert array_kji.shape == (4, 3, 2)
    assert array_kji.flags["C_CONTIGUOUS"]
    assert array_kji[3, 1, 0] == 13
    assert array_kji[0, 2, 1] == 120
    with pytest.raises(ValueError, match="three dimensions"):
        units.array_ijk_to_kji(np.zeros((2, 3)))


# Formatting --------------------------------------------------------------------------------------


def test_lengths_are_shown_in_millimetres_with_fixed_decimals() -> None:
    assert formatting.length_mm(0.0125) == "12.50"
    assert formatting.length_mm(-0.031) == "-31.00"
    assert formatting.length_mm(0.00012345, 3) == "0.123"
    assert formatting.length_mm(None) == formatting.MISSING
    assert formatting.length_mm(float("nan")) == formatting.MISSING


def test_a_value_that_rounds_to_zero_has_no_sign() -> None:
    assert formatting.length_mm(-0.000001) == "0.00"
    assert formatting.fixed(-0.004, 2) == "0.00"
    assert formatting.fixed(-0.006, 2) == "-0.01"


def test_angles_are_shown_in_degrees() -> None:
    assert formatting.angle_deg(np.pi / 6) == "30.00"
    assert formatting.angle_deg(-0.0174532925, 1) == "-1.0"
    assert formatting.angle_deg(None) == formatting.MISSING


def test_a_point_is_three_texts_of_equal_width() -> None:
    assert formatting.point_mm((0.0125, -0.131, 0.0048)) == ("  12.50", "-131.00", "   4.80")
    assert formatting.point_mm(None) == (formatting.MISSING,) * 3
    assert formatting.align(["1.0", "-12.5", "100.25"]) == ["   1.0", " -12.5", "100.25"]
    assert formatting.align([]) == []


def test_ages_name_their_unit() -> None:
    assert formatting.age(0.04) == "40 ms"
    assert formatting.age(0.9994) == "999 ms"
    assert formatting.age(1.26) == "1.3 s"
    assert formatting.age(119.0) == "119.0 s"
    assert formatting.age(160.0) == "3 min"
    assert formatting.age(7200.0) == "2.0 h"
    assert formatting.age(-0.2) == "0 ms"
    assert formatting.age(None) == formatting.MISSING


def test_other_readouts() -> None:
    assert formatting.index(21.4567) == "21.5"
    assert formatting.percent(0.4) == "40 %"
    assert formatting.percent(None) == formatting.MISSING
    assert formatting.byte_size(512) == "512 B"
    assert formatting.byte_size(4096) == "4.0 kB"
    assert formatting.byte_size(3 * 1024**2) == "3.0 MB"
    assert formatting.byte_size(5 * 1024**3) == "5.0 GB"
    assert formatting.byte_size(None) == formatting.MISSING
    assert formatting.utc_display("2026-03-04T10:15:02.118000Z") == "2026-03-04 10:15:02 UTC"
    assert formatting.utc_display(None) == formatting.MISSING


def test_a_rigid_matrix_is_shown_with_rotation_unitless_and_translation_in_millimetres() -> None:
    lines = formatting.matrix_lines(T_PARENT_FROM_CHILD_M)
    assert lines == [
        " 0.666667  -0.333333   0.666667   12.000",
        " 0.666667   0.666667  -0.333333  -34.000",
        "-0.333333   0.666667   0.666667    5.500",
        "        0          0          0        1",
    ]
    assert len({len(line) for line in lines}) == 1


def test_a_voxel_affine_is_shown_in_millimetres_per_index_step() -> None:
    lines = formatting.matrix_lines(AFFINE_RAS_M_FROM_VOXEL, voxel_affine=True)
    assert lines[0] == " 0.600000  -0.500000   1.600000  -41.200"
    assert lines[2] == "-0.300000   1.000000   1.600000  -25.700"
    with pytest.raises(ValueError, match="4x4"):
        formatting.matrix_lines([[1.0, 0.0], [0.0, 1.0]])


# Colours -----------------------------------------------------------------------------------------

THEME_WINDOWS = {"Slicer": "#efefef", "Light Slicer": "#ffffff", "Dark Slicer": "#323232"}
THEME_DISABLED_TEXT = {"Slicer": "#bebebe", "Light Slicer": "#bebebe", "Dark Slicer": "#6d6d6d"}


def test_contrast_ratio_matches_known_values() -> None:
    assert styles.contrast_ratio("#000000", "#FFFFFF") == pytest.approx(21.0)
    assert styles.contrast_ratio("#FFFFFF", "#000000") == pytest.approx(21.0)
    assert styles.contrast_ratio("#777777", "#FFFFFF") == pytest.approx(4.48, abs=0.01)
    assert styles.relative_luminance("#FFFFFF") == pytest.approx(1.0)
    assert styles.rgb_unit("#16B8D4") == pytest.approx((22 / 255, 184 / 255, 212 / 255))
    with pytest.raises(ValueError, match="RRGGBB"):
        styles.rgb_unit("#FFF")


@pytest.mark.parametrize("theme", sorted(THEME_WINDOWS))
@pytest.mark.parametrize("level", ["valid", "stale", "failed", "unavailable", "working"])
def test_status_colours_reach_text_and_icon_contrast_in_every_theme(theme: str, level: str) -> None:
    window = THEME_WINDOWS[theme]
    neutral = THEME_DISABLED_TEXT[theme]
    text = styles.status_color(level, window, neutral, styles.TEXT_CONTRAST)
    icon = styles.status_color(level, window, neutral, styles.ICON_CONTRAST)
    assert styles.contrast_ratio(text, window) >= styles.TEXT_CONTRAST
    assert styles.contrast_ratio(icon, window) >= styles.ICON_CONTRAST


def test_a_colour_that_passes_is_left_alone_and_one_that_fails_keeps_its_hue() -> None:
    assert styles.ensure_contrast(styles.COLOR_STALE, "#323232", 3.0) == styles.COLOR_STALE
    darker = styles.ensure_contrast(styles.COLOR_VALID, "#efefef", styles.TEXT_CONTRAST)
    assert darker != styles.COLOR_VALID
    red, green, blue = (int(darker[index : index + 2], 16) for index in (1, 3, 5))
    assert green > blue > red  # still the same green, only darker
    lighter = styles.ensure_contrast(styles.COLOR_FAILED, "#323232", 7.0)
    assert styles.relative_luminance(lighter) > styles.relative_luminance(styles.COLOR_FAILED)


def test_the_accent_follows_the_surface_and_is_readable_on_it() -> None:
    assert styles.accent("#323232") == styles.ACCENT_ON_DARK
    assert styles.accent("#efefef") == styles.ACCENT_ON_LIGHT
    assert styles.accent("#000000") == styles.ACCENT_ON_DARK
    assert styles.contrast_ratio(styles.ACCENT_ON_DARK, "#323232") >= styles.TEXT_CONTRAST
    assert styles.contrast_ratio(styles.ACCENT_ON_LIGHT, "#ffffff") >= styles.TEXT_CONTRAST
    assert styles.is_dark("#323232")
    assert not styles.is_dark("#efefef")


def test_scene_colours_are_distinct_and_all_in_the_legend() -> None:
    colours = [colour for _, colour in styles.LEGEND]
    assert len(set(colours)) == len(colours)
    assert styles.COLOR_EVALUATION in colours
    assert styles.COLOR_FIDUCIAL_INCLUDED in colours
    # A fitted fiducial and an evaluation-only point must not be mistaken for each other.
    assert styles.contrast_ratio(styles.COLOR_EVALUATION, styles.COLOR_FIDUCIAL_INCLUDED) > 1.5
    spacing = (styles.SPACE_1, styles.SPACE_2, styles.SPACE_3, styles.SPACE_4, styles.SPACE_6)
    assert spacing == (4, 8, 12, 16, 24)
