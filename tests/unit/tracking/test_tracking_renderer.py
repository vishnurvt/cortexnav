"""The synthetic camera's geometry, conditions and reproducibility."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mri_robot_core.errors import CortexNavError
from mri_robot_core.models import CameraCalibration
from mri_robot_tracking.calibration import (
    TrackingCalibration,
    board_object_points,
    calibration_fingerprint,
    project_points,
    undistort_pixels,
)
from mri_robot_tracking.detector import BoardDetector
from mri_robot_tracking.manifest import SequenceSpec, TrackingManifest
from mri_robot_tracking.motion import (
    DriftMotion,
    LivePhantom,
    StartPose,
    StaticMotion,
    StepMotion,
    SweepMotion,
)
from mri_robot_tracking.renderer import (
    BoardAppearance,
    BoardRenderer,
    ImageConditions,
    OccluderRegion,
)
from mri_robot_tracking.synthetic import SyntheticScene, make_renderer

SHARP = ImageConditions(defocus_sigma_px=0.5, noise_sigma=0.0, illumination_gradient=0.0)


def board_pose(
    *, tilt_deg: float, spin_deg: float, centre_m: tuple[float, float, float]
) -> np.ndarray:
    """``T_camera_from_marker_board`` with the middle of the default board at ``centre_m``."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("zx", [spin_deg, tilt_deg], degrees=True).as_matrix()
    T[:3, 3] = np.array(centre_m) - T[:3, :3] @ [0.091, 0.072, 0.0]
    return T


def corner_errors(
    calibration: TrackingCalibration, image: np.ndarray, T: np.ndarray
) -> dict[int, np.ndarray]:
    objects = dict(
        zip(calibration.board.marker_ids, board_object_points(calibration.board), strict=True)
    )
    found = BoardDetector(calibration).find_markers(image)
    return {
        marker: quad - project_points(calibration.camera, objects[marker] @ T[:3, :3].T + T[:3, 3])
        for marker, quad in found.items()
    }


POSES = [
    board_pose(tilt_deg=35, spin_deg=20, centre_m=(0.01, 0.02, 0.70)),
    board_pose(tilt_deg=-28, spin_deg=-65, centre_m=(-0.22, 0.12, 0.66)),
    board_pose(tilt_deg=15, spin_deg=160, centre_m=(0.23, -0.17, 0.75)),
]


@pytest.mark.parametrize("T", POSES)
def test_rendered_corners_are_where_projection_puts_them(
    manifest: TrackingManifest, renderer: BoardRenderer, T: np.ndarray
) -> None:
    image = renderer.render([T], SHARP, np.random.default_rng(0))
    errors = corner_errors(manifest.calibration, image, T)
    assert len(errors) == 20
    stacked = np.stack(list(errors.values())).reshape(-1, 2)
    assert np.median(np.linalg.norm(stacked, axis=1)) < 0.1
    assert np.sqrt((stacked**2).sum(axis=1).mean()) < 0.15
    assert np.abs(stacked.mean(axis=0)).max() < 0.05  # no half-pixel offset


def test_distortion_moves_the_rendered_board(
    manifest: TrackingManifest, renderer: BoardRenderer
) -> None:
    """An ideal camera's prediction misses by pixels; the declared lens model does not."""
    T = POSES[2]
    image = renderer.render([T], SHARP, np.random.default_rng(0))
    camera = manifest.calibration.camera
    ideal: CameraCalibration = camera.updated(distortion_coefficients=())
    corner = board_object_points(manifest.calibration.board)[:1, 0] @ T[:3, :3].T + T[:3, 3]
    shift = np.linalg.norm(project_points(ideal, corner) - project_points(camera, corner))
    measured = corner_errors(manifest.calibration.updated(camera=ideal), image, T)[0][0]
    assert shift > 3.0
    assert np.linalg.norm(measured) == pytest.approx(shift, abs=0.3)


def test_undistortion_inverts_projection_over_the_whole_image(manifest: TrackingManifest) -> None:
    camera = manifest.calibration.camera
    u, v = np.meshgrid(np.linspace(0, 959, 23), np.linspace(0, 719, 19))
    pixels = np.column_stack([u.ravel(), v.ravel()])
    rays = undistort_pixels(camera, pixels)
    back = project_points(camera, np.column_stack([rays, np.ones(len(rays))]) * 0.63)
    np.testing.assert_allclose(back, pixels, atol=1e-5)


def test_blur_noise_and_light_do_what_they_say(renderer: BoardRenderer) -> None:
    T = POSES[0]

    def render(**changes: float) -> np.ndarray:
        conditions = SHARP.updated(**changes)
        return renderer.render([T], conditions, np.random.default_rng(3)).astype(float)

    sharp = render()
    assert np.abs(np.diff(render(defocus_sigma_px=2.5))).max() < 0.6 * np.abs(np.diff(sharp)).max()
    assert np.std(render(noise_sigma=9.0) - sharp) == pytest.approx(9.0, rel=0.05)
    np.testing.assert_allclose(render(brightness=0.5), 0.5 * sharp, atol=1.01)
    lit = render(illumination_gradient=0.3) / np.maximum(sharp, 1)
    assert lit[360, 950] > 1.25
    assert lit[360, 5] < 0.75


def test_a_kept_scene_never_changes_a_frame(manifest: TrackingManifest) -> None:
    """Whatever was drawn before, a frame equals the one a new renderer draws."""
    cover = OccluderRegion(u_min=0.1, v_min=0.1, u_max=0.6, v_max=0.6)
    noisy, dim = SHARP.updated(noise_sigma=4.0), SHARP.updated(noise_sigma=4.0, brightness=0.6)
    frames = [
        (POSES[0], noisy, None),
        (POSES[0], noisy, None),
        (POSES[0], dim, None),
        (POSES[0], dim, cover),
        (POSES[1], dim, cover),
        (POSES[0], noisy, None),
    ]
    used = make_renderer(manifest)
    for index, (pose, conditions, occluder) in enumerate(frames):
        kept, fresh = (
            renderer.render([pose], conditions, np.random.default_rng(index), occluder=occluder)
            for renderer in (used, make_renderer(manifest))
        )
        np.testing.assert_array_equal(kept, fresh)


def test_motion_blur_averages_the_exposure(renderer: BoardRenderer) -> None:
    before, after = POSES[0], POSES[0].copy()
    after[0, 3] += 0.01
    rng = np.random.default_rng(0)
    separate = [renderer.render([T], SHARP, rng).astype(float) for T in (before, after)]
    together = renderer.render([before, after], SHARP, rng).astype(float)
    np.testing.assert_allclose(together, (separate[0] + separate[1]) / 2, atol=1.01)
    with pytest.raises(CortexNavError, match="at least one pose"):
        renderer.render([], SHARP, rng)


def test_board_is_invisible_from_behind_and_behind_the_camera(
    manifest: TrackingManifest, renderer: BoardRenderer
) -> None:
    detector = BoardDetector(manifest.calibration)
    turned = board_pose(tilt_deg=180, spin_deg=0, centre_m=(0, 0, 0.7))
    behind = POSES[0].copy()
    behind[2, 3] = -0.7
    empty = renderer.render([behind], SHARP, np.random.default_rng(0))
    for T in (turned, behind):
        assert not detector.find_markers(renderer.render([T], SHARP, np.random.default_rng(0)))
    edge_on = board_pose(tilt_deg=90, spin_deg=0, centre_m=(0, 0, 0.7))
    edge_on[:3, 3] = edge_on[:3, 0] * -0.09 + edge_on[:3, 1] * 0.7
    np.testing.assert_array_equal(
        renderer.render([edge_on], SHARP, np.random.default_rng(0)), empty
    )


def test_occluder_hides_the_markers_under_it(
    manifest: TrackingManifest, renderer: BoardRenderer
) -> None:
    half = OccluderRegion(u_min=0.5, v_min=0.0, u_max=1.0, v_max=1.0)
    image = renderer.render([POSES[0]], SHARP, np.random.default_rng(0), occluder=half)
    found = BoardDetector(manifest.calibration).find_markers(image)
    assert set(found) == {n for n in range(20) if n % 5 < 2}


def test_board_that_cannot_be_drawn_exactly_is_refused(manifest: TrackingManifest) -> None:
    with pytest.raises(CortexNavError, match="texels"):
        BoardRenderer(manifest.calibration, BoardAppearance(margin_m=0.01201))


def test_sequence_generation_is_reproducible(
    manifest: TrackingManifest, specs: dict[str, SequenceSpec], renderer: BoardRenderer
) -> None:
    spec = specs["combined-stress"]
    first = SyntheticScene.from_spec(manifest, spec, renderer=renderer)
    second = SyntheticScene.from_spec(manifest, spec)
    for index in (31, 2):  # out of order on purpose
        a, b = first.capture(index, index / 20), second.capture(index, index / 20)
        assert a.truth == b.truth
        assert a.image is not None
        np.testing.assert_array_equal(a.image, b.image)
    other = SyntheticScene.from_spec(manifest, spec.updated(seed=spec.seed + 1), renderer=renderer)
    changed, same = other.capture(2, 0.1).image, first.capture(2, 0.1).image
    assert changed is not None
    assert not np.array_equal(changed, same)
    drops = [
        [scene.capture(k, k / 20).image is None for k in range(12)] for scene in (first, other)
    ]
    assert drops[0] != drops[1]


def test_truth_follows_the_calibration_chain(
    manifest: TrackingManifest, specs: dict[str, SequenceSpec], renderer: BoardRenderer
) -> None:
    truth = (
        SyntheticScene.from_spec(manifest, specs["clean-turned"], renderer=renderer)
        .capture(7, 0.35)
        .truth
    )
    calibration = manifest.calibration
    rebuilt = (
        calibration.T_base_link_from_camera.as_array()
        @ np.array(truth.T_camera_from_marker_board)
        @ calibration.T_marker_board_from_phantom.as_array()
    )
    np.testing.assert_allclose(rebuilt, truth.T_base_link_from_phantom, atol=1e-12)


START = StartPose(position_m=(0.4, 0.1, 0.105), rotation_vector_rad=(0.0, 0.1, 0.3))


def test_declared_motions() -> None:
    static = StaticMotion(start=START).pose_at(3.0)
    np.testing.assert_allclose(static[:3, 3], START.position_m)
    np.testing.assert_allclose(
        static[:3, :3], Rotation.from_rotvec(START.rotation_vector_rad).as_matrix()
    )
    step = StepMotion(start=START, step_at_s=1.0, displacement_m=(0.03, 0.0, -0.01))
    np.testing.assert_array_equal(step.pose_at(0.999), static)
    np.testing.assert_allclose(step.pose_at(1.0)[:3, 3], [0.43, 0.1, 0.095])
    sweep = SweepMotion(
        start=START, displacement_m=(0.2, 0.0, 0.0), rotation_vector_rad=(0, 0, 0.4), period_s=2.0
    )
    np.testing.assert_allclose(sweep.pose_at(2.0), static, atol=1e-12)
    far = sweep.pose_at(1.0)
    np.testing.assert_allclose(far[:3, 3], [0.6, 0.1, 0.105])
    np.testing.assert_allclose(
        far[:3, :3], Rotation.from_rotvec([0, 0, 0.4]).as_matrix() @ static[:3, :3]
    )
    drift = DriftMotion(
        start=START, amplitude_m=(0.01, 0.02, 0.0), amplitude_rad=(0, 0, 0.1), period_s=3, seed=4
    )
    np.testing.assert_allclose(drift.pose_at(0.0), static, atol=1e-12)
    assert abs(drift.pose_at(1.0)[1, 3] - 0.1) <= 0.04
    np.testing.assert_array_equal(drift.pose_at(1.0), drift.updated().pose_at(1.0))
    assert not np.array_equal(drift.pose_at(1.0), drift.updated(seed=5).pose_at(1.0))


def test_live_phantom_moves_smoothly_from_where_it_is() -> None:
    start, goal = START.displaced(np.zeros(3), np.zeros(3)), START.displaced([0.1, 0, 0], [0, 0, 1])
    phantom = LivePhantom(start)
    np.testing.assert_allclose(phantom.pose_at(5.0), start, atol=1e-12)
    phantom.move_to(goal, duration_s=2.0)
    np.testing.assert_allclose(phantom.pose_at(5.0), start, atol=1e-12)
    halfway = phantom.pose_at(6.0)
    assert halfway[0, 3] == pytest.approx(0.45)
    turn = Rotation.from_matrix(halfway[:3, :3] @ start[:3, :3].T).magnitude()
    assert turn == pytest.approx(0.5)
    phantom.move_to(start)  # at once, from the middle of a move
    np.testing.assert_allclose(phantom.pose_at(6.05), start, atol=1e-12)
    phantom.move_to(goal, duration_s=0.5)
    np.testing.assert_allclose(phantom.pose_at(60.0), goal, atol=1e-12)


def test_declared_visibility_comes_from_geometry(
    manifest: TrackingManifest, renderer: BoardRenderer
) -> None:
    def truth(x: float, cover: OccluderRegion | None = None):
        start = StartPose(position_m=(x, 0.0, 0.105))
        scene = SyntheticScene(manifest, StaticMotion(start=start), seed=1, renderer=renderer)
        scene.set_cover(cover)
        return scene.capture(0, 0.0).truth

    seen = truth(0.45)
    assert (seen.declared_visible, seen.visible_marker_count) == (True, 20)
    assert 25 < seen.shortest_marker_side_px < 40
    assert 30 < math.degrees(seen.view_angle_rad) < 45
    gone = truth(1.3)
    assert (gone.declared_visible, gone.visible_marker_count) == (False, 0)
    strip = truth(0.45, OccluderRegion(u_min=0.0, v_min=0.0, u_max=1.0, v_max=0.8))
    assert (strip.declared_visible, strip.visible_marker_count) == (False, 0)


def test_frozen_fixture_is_unchanged(manifest: TrackingManifest) -> None:
    """The board, camera and regime are frozen; changing them needs a new calibration id."""
    assert calibration_fingerprint(manifest.calibration) == manifest.calibration_sha256
    assert manifest.calibration.camera.id == "camera-synthetic-1"
    assert (manifest.frame_rate_hz, manifest.max_sample_age_s) == (20.0, 0.25)
