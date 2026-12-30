"""Fiducial localisation: sub-voxel centroids on an oblique anisotropic grid, clean failures."""

from __future__ import annotations

import numpy as np
import pytest

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import Point
from mri_robot_core.registration import DEFAULT_LOCALIZER_RADIUS_M, localize_fiducial

SHAPE = (48, 40, 22)
SPACING_M = (0.0010, 0.0012, 0.0025)
GRID_CENTRE_M = np.array([0.021, -0.034, 0.057])
MARKER_RADIUS_M = 0.003
MARKERS_M = GRID_CENTRE_M + np.array(
    [[-0.011, 0.006, 0.004], [0.009, -0.008, -0.006], [0.0031, 0.0102, 0.0117]]
)
"""Three marker centres at unrelated sub-voxel offsets, in ``image_reference`` metres."""


@pytest.fixture(scope="module")
def grid_affine(volume_tools):
    return volume_tools.oblique_grid(SHAPE, SPACING_M, (0.4, -0.3, 0.85), 0.31, GRID_CENTRE_M)


@pytest.fixture(scope="module")
def marker_volume(volume_tools, grid_affine):
    """Bright 6 mm spheres on noisy uniform tissue."""
    return volume_tools.render_markers(
        grid_affine, SHAPE, MARKERS_M, radius_m=MARKER_RADIUS_M, noise_sigma=0.02, seed=1
    )


def _click(position_m, frame="image_reference", point_id="click"):
    return Point(
        id=point_id,
        label="marker",
        frame=frame,
        position_m=tuple(float(value) for value in position_m),
        source_volume_id="vol_a",
    )


def test_centroids_are_sub_voxel_accurate_on_an_oblique_anisotropic_grid(
    marker_volume, grid_affine
):
    rng = np.random.default_rng(3)
    errors_m = []
    for centre in MARKERS_M:
        for _ in range(8):
            click = centre + rng.normal(scale=0.0012, size=3)
            found = localize_fiducial(marker_volume, grid_affine, _click(click))
            errors_m.append(float(np.linalg.norm(np.array(found.point.position_m) - centre)))
            assert found.converged
            assert found.shift_m == pytest.approx(
                float(np.linalg.norm(np.array(found.point.position_m) - click))
            )

    report = (
        f"localisation error over {len(errors_m)} clicks on {SPACING_M[0] * 1e3:g} x "
        f"{SPACING_M[1] * 1e3:g} x {SPACING_M[2] * 1e3:g} mm voxels: median "
        f"{1e3 * np.median(errors_m):.3f} mm, max {1e3 * max(errors_m):.3f} mm"
    )
    print(report)
    # A quarter of the smallest voxel edge, and a tenth of the largest.
    assert max(errors_m) < 0.25 * min(SPACING_M), report


def test_the_result_does_not_depend_on_where_the_marker_was_clicked(marker_volume, grid_affine):
    centre = MARKERS_M[0]
    results = [
        np.array(
            localize_fiducial(marker_volume, grid_affine, _click(centre + offset)).point.position_m
        )
        for offset in ([0.002, 0.0, 0.0], [-0.0015, 0.0015, 0.0], [0.0, -0.001, -0.002])
    ]

    assert np.linalg.norm(results[0] - results[1]) < 2e-5
    assert np.linalg.norm(results[0] - results[2]) < 2e-5


def test_the_refined_point_keeps_its_identity_and_reports_quality(marker_volume, grid_affine):
    click = _click(MARKERS_M[1] + [0.001, -0.0005, 0.0008], point_id="fid-7")

    found = localize_fiducial(marker_volume, grid_affine, click)

    assert found.point.id == "fid-7"
    assert found.point.frame == "image_reference"
    assert found.point.source_volume_id == "vol_a"
    assert found.initial_position_m == click.position_m
    assert found.radius_m == DEFAULT_LOCALIZER_RADIUS_M
    assert found.polarity == "bright"
    assert found.background == pytest.approx(0.2, abs=0.01)
    assert found.noise_sigma == pytest.approx(0.02, rel=0.25)
    assert found.peak_contrast == pytest.approx(0.8, abs=0.08)
    assert found.contrast_to_noise > 25.0
    assert found.support_voxels >= 20
    assert found.containment == pytest.approx(1.0)
    assert found.quality == pytest.approx(1.0)


def test_a_dark_marker_is_found_with_dark_polarity(volume_tools, grid_affine):
    volume = volume_tools.render_markers(
        grid_affine,
        SHAPE,
        MARKERS_M,
        radius_m=MARKER_RADIUS_M,
        marker_intensity=0.1,
        background=0.8,
        noise_sigma=0.02,
        seed=4,
    )
    click = _click(MARKERS_M[0] + [0.001, -0.0008, 0.0005])

    found = localize_fiducial(volume, grid_affine, click, polarity="dark")

    assert np.linalg.norm(np.array(found.point.position_m) - MARKERS_M[0]) < 0.25 * min(SPACING_M)
    with pytest.raises(CortexNavError) as caught:
        localize_fiducial(volume, grid_affine, click, polarity="bright")
    assert caught.value.code is ErrorCode.FIDUCIAL_NOT_FOUND


def test_a_marker_in_a_moving_image_frame_stays_in_that_frame(marker_volume, grid_affine):
    click = _click(MARKERS_M[2], frame="image_moving:vol_a")

    found = localize_fiducial(marker_volume, grid_affine, click)

    assert found.point.frame == "image_moving:vol_a"


@pytest.mark.failure_scenario
@pytest.mark.parametrize("noise_sigma", [0.0, 0.02])
def test_empty_tissue_fails_cleanly(volume_tools, grid_affine, noise_sigma):
    volume = volume_tools.render_markers(
        grid_affine, SHAPE, MARKERS_M, radius_m=MARKER_RADIUS_M, noise_sigma=noise_sigma, seed=1
    )
    rng = np.random.default_rng(12)

    for _ in range(10):
        click = _click(GRID_CENTRE_M + rng.uniform(-0.0015, 0.0015, size=3))
        with pytest.raises(CortexNavError) as caught:
            localize_fiducial(volume, grid_affine, click)
        assert caught.value.code is ErrorCode.FIDUCIAL_NOT_FOUND
        assert "No marker was found at 'click'" in str(caught.value)
        assert caught.value.details["radius_m"] == DEFAULT_LOCALIZER_RADIUS_M


@pytest.mark.failure_scenario
def test_a_marker_outside_the_search_radius_is_not_reached(marker_volume, grid_affine):
    direction = np.array([0.6, 0.0, 0.8])
    click = _click(MARKERS_M[0] + 0.0105 * direction)

    with pytest.raises(CortexNavError) as caught:
        localize_fiducial(marker_volume, grid_affine, click, radius_m=0.004)

    assert caught.value.code is ErrorCode.FIDUCIAL_NOT_FOUND


@pytest.mark.failure_scenario
def test_a_structure_larger_than_the_window_is_not_a_marker(image_case_factory):
    # A click inside one of the object's organs: bright tissue on every side, no marker.
    fixed = image_case_factory("localizer-object").fixed

    with pytest.raises(CortexNavError) as caught:
        localize_fiducial(
            fixed.data_ijk,
            fixed.affine_ras_m_from_voxel,
            _click([-0.024, 0.010, 0.022]),
            radius_m=0.012,
        )

    assert caught.value.code is ErrorCode.FIDUCIAL_NOT_FOUND


@pytest.mark.failure_scenario
def test_a_rod_crossing_the_window_is_not_a_marker(volume_tools, grid_affine):
    # A 4 mm thick rod, 36 mm long, through the middle of the volume: bright, sharp and well
    # above the noise, but it has no centre inside a 6 mm window.
    direction = np.array([0.8, 0.6, 0.0])
    rod = GRID_CENTRE_M + np.outer(np.linspace(-0.018, 0.018, 37), direction)
    volume = volume_tools.render_markers(
        grid_affine, SHAPE, rod, radius_m=0.002, noise_sigma=0.02, seed=2
    )

    for along_m in (0.0, 0.001, -0.0023):
        with pytest.raises(CortexNavError) as caught:
            localize_fiducial(volume, grid_affine, _click(GRID_CENTRE_M + along_m * direction))
        assert caught.value.code is ErrorCode.FIDUCIAL_NOT_FOUND
        # Either the weight reaches the edge of the window, or re-centring slides along the
        # rod until it leaves the search radius; both say that there is no marker here.
        message = str(caught.value)
        assert "larger than a marker" in message or "beyond the search radius" in message


@pytest.mark.failure_scenario
def test_weak_contrast_is_below_the_detection_limit(volume_tools, grid_affine):
    volume = volume_tools.render_markers(
        grid_affine,
        SHAPE,
        MARKERS_M,
        radius_m=MARKER_RADIUS_M,
        marker_intensity=0.26,
        noise_sigma=0.02,
        seed=1,
    )

    with pytest.raises(CortexNavError) as caught:
        localize_fiducial(volume, grid_affine, _click(MARKERS_M[0]))

    assert caught.value.code is ErrorCode.FIDUCIAL_NOT_FOUND
    assert caught.value.details["contrast_to_noise"] < 8.0
    assert "noise deviations" in str(caught.value)


@pytest.mark.parametrize(
    ("arguments", "code"),
    [
        ({"radius_m": 0.0}, ErrorCode.INVALID_INPUT),
        ({"radius_m": 0.0006}, ErrorCode.INVALID_INPUT),
        ({"threshold_fraction": 1.0}, ErrorCode.INVALID_INPUT),
        ({"min_contrast_to_noise": 0.0}, ErrorCode.INVALID_INPUT),
        ({"max_iterations": 0}, ErrorCode.INVALID_INPUT),
        ({"polarity": "grey"}, ErrorCode.INVALID_INPUT),
    ],
)
def test_bad_arguments_are_refused(marker_volume, grid_affine, arguments, code):
    with pytest.raises(CortexNavError) as caught:
        localize_fiducial(marker_volume, grid_affine, _click(MARKERS_M[0]), **arguments)

    assert caught.value.code is code


def test_a_click_outside_the_volume_or_in_another_frame_is_refused(marker_volume, grid_affine):
    with pytest.raises(CortexNavError) as caught:
        localize_fiducial(
            marker_volume, grid_affine, _click(GRID_CENTRE_M + np.array([0.2, 0.0, 0.0]))
        )
    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert "outside the volume" in str(caught.value)
    assert caught.value.details["face_margin_m"] < 0.0

    with pytest.raises(CortexNavError) as caught:
        localize_fiducial(marker_volume, grid_affine, _click(MARKERS_M[0], frame="phantom"))
    assert caught.value.code is ErrorCode.FRAME_MISMATCH


@pytest.mark.failure_scenario
def test_a_window_cut_by_the_edge_of_the_volume_is_refused(volume_tools, grid_affine):
    # A marker 4 mm inside the first face of the volume: bright and whole, but a 6 mm window
    # around it leaves the volume.
    inward = grid_affine[:3, 0] / np.linalg.norm(grid_affine[:3, 0])
    face_centre = (grid_affine @ [-0.5, (SHAPE[1] - 1) / 2, (SHAPE[2] - 1) / 2, 1.0])[:3]
    marker = face_centre + 0.004 * inward
    volume = volume_tools.render_markers(
        grid_affine, SHAPE, marker[None, :], radius_m=MARKER_RADIUS_M, noise_sigma=0.02, seed=5
    )

    with pytest.raises(CortexNavError) as caught:
        localize_fiducial(volume, grid_affine, _click(marker))

    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert "edge of the volume" in str(caught.value)
    assert caught.value.details["face_margin_m"] == pytest.approx(0.004, abs=1e-9)
    found = localize_fiducial(volume, grid_affine, _click(marker), radius_m=0.0038)
    assert np.linalg.norm(np.array(found.point.position_m) - marker) < 0.25 * min(SPACING_M)


def test_non_finite_voxels_near_the_click_are_refused(marker_volume, grid_affine):
    volume = marker_volume.copy()
    index = np.rint(np.linalg.solve(grid_affine, [*MARKERS_M[0], 1.0])[:3]).astype(int)
    volume[tuple(index)] = np.nan

    with pytest.raises(CortexNavError) as caught:
        localize_fiducial(volume, grid_affine, _click(MARKERS_M[0]))

    assert caught.value.code is ErrorCode.NON_FINITE_VALUE


def test_the_volume_must_be_a_real_three_dimensional_array(grid_affine):
    with pytest.raises(CortexNavError) as caught:
        localize_fiducial(np.zeros((4, 4)), grid_affine, _click(MARKERS_M[0]))
    assert caught.value.code is ErrorCode.INVALID_INPUT

    with pytest.raises(CortexNavError) as caught:
        localize_fiducial(np.zeros(SHAPE, dtype=complex), grid_affine, _click(MARKERS_M[0]))
    assert caught.value.code is ErrorCode.INVALID_INPUT
