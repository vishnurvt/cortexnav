"""Per-frame checks: candidates, ambiguity, reprojection, corner refinement."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mri_robot_core.coordinates import transform_delta
from mri_robot_core.models import TrackingValidity
from mri_robot_tracking.calibration import board_object_points, camera_arrays, project_points
from mri_robot_tracking.corners import refine_quads
from mri_robot_tracking.detector import (
    BoardDetector,
    BoardObservation,
    DetectionPolicy,
    PoseCandidate,
    judge_candidates,
    solve_planar_pose,
)
from mri_robot_tracking.manifest import TrackingManifest
from mri_robot_tracking.renderer import BoardRenderer, ImageConditions, OccluderRegion


def centred_pose(tilt_deg: float, spin_deg: float, depth_m: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("zx", [spin_deg, tilt_deg], degrees=True).as_matrix()
    T[:3, 3] = np.array([0.02, -0.01, depth_m]) - T[:3, :3] @ [0.091, 0.072, 0.0]
    return T


def observe(
    manifest: TrackingManifest,
    renderer: BoardRenderer,
    T: np.ndarray,
    *,
    noise: float,
    seed: int = 0,
    occluder: OccluderRegion | None = None,
) -> BoardObservation:
    conditions = ImageConditions(noise_sigma=noise, defocus_sigma_px=0.8)
    image = renderer.render([T], conditions, np.random.default_rng([seed, 3]), occluder=occluder)
    return BoardDetector(manifest.calibration, manifest.policy.detection).observe(image)


PHANTOM_IN_BOARD = np.array([0.08, 0.32, -0.08])


def candidate(
    rms: float, *, tilt: float = 0.0, depth: float = 0.5, turn_std: float = 1e-4
) -> PoseCandidate:
    covariance = np.diag([turn_std**2] * 3 + [1e-10] * 3)
    return PoseCandidate(centred_pose(tilt, 0, 0.7), rms, depth, covariance)


def test_clear_separation_is_accepted() -> None:
    judged = judge_candidates(
        [candidate(3.0, tilt=-30), candidate(0.2, tilt=30)], DetectionPolicy(), PHANTOM_IN_BOARD
    )
    assert judged.reason is TrackingValidity.VALID
    assert judged.reprojection_error_px == 0.2
    assert judged.ambiguity_ratio == pytest.approx(15.0)
    assert judged.T_camera_from_marker_board is not None
    np.testing.assert_array_equal(judged.T_camera_from_marker_board, centred_pose(30, 0, 0.7))


@pytest.mark.parametrize(
    ("candidates", "reason"),
    [
        ([], TrackingValidity.NON_FINITE_POSE),
        ([candidate(0.1, depth=-0.4)], TrackingValidity.BEHIND_CAMERA),
        ([candidate(0.30, tilt=8), candidate(0.45, tilt=-8)], TrackingValidity.AMBIGUOUS_POSE),
        # A near-perfect fit must not make a gap of 0.03 px look decisive.
        ([candidate(0.01, tilt=8), candidate(0.04, tilt=-8)], TrackingValidity.AMBIGUOUS_POSE),
        ([candidate(0.2, turn_std=0.02)], TrackingValidity.AMBIGUOUS_POSE),
        # Turning by 3 mrad moves the phantom, a third of a metre away, by over a millimetre.
        ([candidate(0.2, turn_std=0.003)], TrackingValidity.UNCERTAIN_POSE),
        ([candidate(1.2, tilt=30)], TrackingValidity.HIGH_REPROJECTION_ERROR),
        # The same pose found twice is one answer.
        ([candidate(0.2, tilt=30.0), candidate(0.2, tilt=30.2)], TrackingValidity.VALID),
        # An alternative behind the camera is no alternative.
        ([candidate(0.2, tilt=8), candidate(0.2, tilt=-8, depth=-1)], TrackingValidity.VALID),
    ],
)
def test_candidate_rules(candidates: list[PoseCandidate], reason: TrackingValidity) -> None:
    judged = judge_candidates(candidates, DetectionPolicy(), PHANTOM_IN_BOARD)
    assert judged.reason is reason
    assert bool(judged.detail) == (reason is not TrackingValidity.VALID)


def test_solver_returns_both_solutions_and_the_true_one_first(manifest: TrackingManifest) -> None:
    calibration = manifest.calibration
    K, distortion = camera_arrays(calibration.camera)
    objects = board_object_points(calibration.board).reshape(-1, 3)
    T = centred_pose(35, 25, 0.72)
    pixels = project_points(calibration.camera, objects @ T[:3, :3].T + T[:3, 3])
    first, second = solve_planar_pose(objects, pixels, K, distortion, noise_floor_px=0.1)
    moved, turned = transform_delta(first.T_camera_from_marker_board, T)
    assert moved < 1e-6
    assert turned < 1e-6
    assert first.rms_px < 1e-5
    assert second.rms_px > 1.0
    assert transform_delta(second.T_camera_from_marker_board, T)[1] > math.radians(40)


def test_solver_survives_degenerate_points(manifest: TrackingManifest) -> None:
    K, distortion = camera_arrays(manifest.calibration.camera)
    line = np.column_stack([np.linspace(0, 0.1, 8), np.zeros(8), np.zeros(8)])
    pixels = np.column_stack([np.linspace(100, 200, 8), np.full(8, 50.0)])
    solutions = solve_planar_pose(line, pixels, K, distortion, noise_floor_px=0.1)
    judged = judge_candidates(solutions, DetectionPolicy(), PHANTOM_IN_BOARD)
    assert judged.reason is not TrackingValidity.VALID


def test_predicted_covariance_matches_simulation(manifest: TrackingManifest) -> None:
    """Orientation and phantom position spread agree with a direct noise simulation."""
    calibration = manifest.calibration
    K, distortion = camera_arrays(calibration.camera)
    objects = board_object_points(calibration.board).reshape(-1, 3)[:32]  # part of the board
    phantom = calibration.T_marker_board_from_phantom.as_array()[:3, 3]
    T = centred_pose(30, 170, 0.8)  # nearly half a turn, where rotation vectors misbehave
    pixels = project_points(calibration.camera, objects @ T[:3, :3].T + T[:3, 3])
    rng = np.random.default_rng(5)
    sigma = 0.1  # per coordinate, so the RMS distance is sigma * sqrt(2)
    turns, offsets, predicted = [], [], []
    for _ in range(400):
        noisy = pixels + rng.normal(0, sigma, pixels.shape)
        best = solve_planar_pose(objects, noisy, K, distortion, noise_floor_px=1e-6)[0]
        E = best.T_camera_from_marker_board
        turns.append(Rotation.from_matrix(E[:3, :3] @ T[:3, :3].T).as_rotvec())
        offsets.append((E - T)[:3, :3] @ phantom + (E - T)[:3, 3])
        predicted.append(best.position_std_m(phantom))
    turn_std = math.sqrt(np.linalg.eigvalsh(np.cov(np.array(turns).T))[-1])
    position_std = math.sqrt(np.mean(np.sum(np.array(offsets) ** 2, axis=1)))
    # The noise level read off each frame's own residuals is right on average.
    assert np.sqrt(np.mean(np.square(predicted))) == pytest.approx(position_std, rel=0.1)
    # Without residuals the declared floor takes over.
    floor = sigma * math.sqrt(2)
    clean = solve_planar_pose(objects, pixels, K, distortion, noise_floor_px=floor)[0]
    assert clean.orientation_std_rad == pytest.approx(turn_std, rel=0.1)
    assert clean.position_std_m(phantom) == pytest.approx(position_std, rel=0.1)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize(("tilt", "depth"), [(0, 1.8), (3, 1.8)])
def test_far_frontal_noisy_views_are_rejected_as_ambiguous(
    manifest: TrackingManifest, renderer: BoardRenderer, tilt: float, depth: float, seed: int
) -> None:
    seen = observe(manifest, renderer, centred_pose(tilt, 23 * seed, depth), noise=12, seed=seed)
    assert seen.visible_marker_count >= manifest.policy.detection.min_markers
    assert seen.reason is TrackingValidity.AMBIGUOUS_POSE, seen.detail


def test_two_distinct_solutions_are_rejected_as_ambiguous(
    manifest: TrackingManifest, renderer: BoardRenderer
) -> None:
    """Slightly tilted and far: both mirror solutions survive refinement and fit equally."""
    ratios = []
    for seed in range(8):
        seen = observe(manifest, renderer, centred_pose(8, 17 * seed, 1.8), noise=12, seed=seed)
        assert seen.reason is not TrackingValidity.VALID
        if seen.ambiguity_ratio is not None and math.isfinite(seen.ambiguity_ratio):
            ratios.append(seen.ambiguity_ratio)
    assert ratios
    assert min(ratios) < manifest.policy.detection.min_ambiguity_ratio


@pytest.mark.parametrize(("tilt", "depth"), [(35, 0.72), (20, 1.0), (0, 0.7), (-40, 1.2)])
def test_views_that_separate_the_solutions_are_accepted(
    manifest: TrackingManifest, renderer: BoardRenderer, tilt: float, depth: float
) -> None:
    T = centred_pose(tilt, 40, depth)
    seen = observe(manifest, renderer, T, noise=2)
    assert seen.reason is TrackingValidity.VALID, seen.detail
    assert seen.T_camera_from_marker_board is not None
    moved, turned = transform_delta(seen.T_camera_from_marker_board, T)
    assert moved < 0.001
    assert turned < math.radians(0.2)


def test_view_too_uncertain_at_the_phantom_is_rejected(
    manifest: TrackingManifest, renderer: BoardRenderer
) -> None:
    """Head-on at 1 m the tilt is known to a fraction of a degree: too little at the phantom."""
    seen = observe(manifest, renderer, centred_pose(0, 40, 1.0), noise=2)
    assert seen.reason is TrackingValidity.UNCERTAIN_POSE
    assert "mm" in seen.detail
    assert seen.phantom_position_std_m is not None
    assert seen.phantom_position_std_m > manifest.policy.detection.max_phantom_position_std_m


def test_marker_beside_a_cover_is_not_measured(
    manifest: TrackingManifest, renderer: BoardRenderer
) -> None:
    """A cover that ends 1 mm from a marker would pull that side's line; it is left out."""
    image = renderer.render(
        [centred_pose(35, 20, 0.7)],
        ImageConditions(),
        np.random.default_rng(0),
        occluder=OccluderRegion(u_min=0.4, v_min=0, u_max=1, v_max=1),
    )
    detector = BoardDetector(manifest.calibration)
    raw = {int(i) for i in np.ravel(detector._detector.detectMarkers(image)[1])}
    assert raw == {n for n in range(20) if n % 5 < 2}
    assert set(detector.find_markers(image)) == {n for n in range(20) if n % 5 < 1}


def test_frames_without_enough_markers(manifest: TrackingManifest, renderer: BoardRenderer) -> None:
    T = centred_pose(35, 20, 0.7)
    hidden = OccluderRegion(u_min=0, v_min=0, u_max=1, v_max=1)
    nothing = observe(manifest, renderer, T, noise=2, occluder=hidden)
    assert nothing.reason is TrackingValidity.NO_DETECTION
    column = OccluderRegion(u_min=0.235, v_min=0, u_max=1, v_max=1)
    few = observe(manifest, renderer, T, noise=2, occluder=column)
    assert few.visible_marker_count == 4
    corner = observe(
        manifest,
        renderer,
        T,
        noise=2,
        occluder=OccluderRegion(u_min=0, v_min=0, u_max=1, v_max=0.8),
    )
    assert corner.reason in (TrackingValidity.NO_DETECTION, TrackingValidity.INSUFFICIENT_MARKERS)
    strict = DetectionPolicy(min_markers=5)
    image = renderer.render([T], ImageConditions(), np.random.default_rng(1), occluder=column)
    refused = BoardDetector(manifest.calibration, strict).observe(image)
    assert refused.reason is TrackingValidity.INSUFFICIENT_MARKERS
    assert refused.T_camera_from_marker_board is None


def test_wrong_board_layout_shows_up_as_reprojection_error(
    manifest: TrackingManifest, renderer: BoardRenderer
) -> None:
    """A calibration whose separation does not match the real board cannot fit the image."""
    calibration = manifest.calibration
    wrong = calibration.updated(board=calibration.board.updated(marker_separation_m=0.011))
    image = renderer.render(
        [centred_pose(35, 20, 0.7)], ImageConditions(), np.random.default_rng(0)
    )
    seen = BoardDetector(wrong).observe(image)
    assert seen.reason is TrackingValidity.HIGH_REPROJECTION_ERROR


def test_wrong_image_format_is_a_source_error(manifest: TrackingManifest) -> None:
    detector = BoardDetector(manifest.calibration)
    for image in (np.zeros((480, 640), np.uint8), np.zeros((720, 960), np.uint16)):
        assert detector.observe(image).reason is TrackingValidity.SOURCE_ERROR


def test_colour_images_and_repeated_ids(
    manifest: TrackingManifest, renderer: BoardRenderer
) -> None:
    detector = BoardDetector(manifest.calibration)
    gray = renderer.render([centred_pose(20, 10, 0.7)], ImageConditions(), np.random.default_rng(0))
    colour = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    assert set(detector.find_markers(colour)) == set(detector.find_markers(gray)) == set(range(20))
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for marker, left in ((7, 20), (33, 100)):  # a second marker 7, and one not on the board
        gray[15:85, left - 10 : left + 60] = 230
        gray[25:73, left : left + 48] = cv2.aruco.generateImageMarker(dictionary, marker, 48)
    assert set(detector.find_markers(gray)) == set(range(20)) - {7}


def test_side_fits_recover_a_perturbed_outline() -> None:
    """Refinement returns to the true corners from starts that are off by over a pixel."""
    scale = 8
    big = np.full((100 * scale, 120 * scale), 220, np.uint8)
    true = np.array([[30.3, 25.6], [78.1, 31.2], [71.7, 74.4], [26.9, 66.8]])
    cv2.fillConvexPoly(big, np.round((true + 0.5) * scale - 0.5).astype(np.int32), 25)
    image = cv2.GaussianBlur(cv2.resize(big, (120, 100), interpolation=cv2.INTER_AREA), (0, 0), 1.2)
    start = true + np.array([[1.2, -0.9], [-1.1, 0.8], [0.7, 1.3], [-0.6, -1.2]])
    solid = np.zeros((1, 6, 6), np.uint8)
    refined, good = refine_quads(image, start[None], solid)
    assert good.all()
    assert np.abs(refined[0] - true).max() < 0.12
    _, flat_good = refine_quads(np.full((100, 120), 128, np.uint8), start[None], solid)
    assert not flat_good.any()


@pytest.mark.parametrize("blur", [0.6, 1.4, 1.8])
def test_corner_bias_stays_small_under_blur(
    manifest: TrackingManifest, renderer: BoardRenderer, blur: float
) -> None:
    """Averaged over markers, no corner of the outline is shifted, however blurred the image."""
    calibration = manifest.calibration
    objects = dict(
        zip(calibration.board.marker_ids, board_object_points(calibration.board), strict=True)
    )
    T = centred_pose(35, 20, 0.7)
    image = renderer.render(
        [T], ImageConditions(defocus_sigma_px=blur, noise_sigma=0), np.random.default_rng(0)
    )
    errors = [
        quad - project_points(calibration.camera, objects[n] @ T[:3, :3].T + T[:3, 3])
        for n, quad in BoardDetector(calibration).find_markers(image).items()
    ]
    assert len(errors) >= 8
    assert np.abs(np.mean(errors, axis=0)).max() < 0.15


def test_marker_without_black_cells_behind_the_border_is_still_measured() -> None:
    white_inside = np.full((1, 6, 6), 255, np.uint8)
    white_inside[:, [0, -1], :] = white_inside[:, :, [0, -1]] = 0
    image = np.full((100, 100), 220, np.uint8)
    image[20:80, 20:80] = 25
    image[30:70, 30:70] = 220
    true = np.array([[19.5, 19.5], [79.5, 19.5], [79.5, 79.5], [19.5, 79.5]])
    refined, good = refine_quads(image, true[None] + 0.8, white_inside)
    assert good.all()
    assert np.abs(refined[0] - true).max() < 0.1
