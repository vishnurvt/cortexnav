"""Motion consistency, re-acquisition, smoothing and sample contents."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mri_robot_core.coordinates import transform_delta
from mri_robot_core.models import TrackingSample, TrackingValidity
from mri_robot_tracking import tracker as tracker_module
from mri_robot_tracking.detector import BoardObservation, DetectionPolicy
from mri_robot_tracking.manifest import TrackingManifest
from mri_robot_tracking.sources import CameraFrame
from mri_robot_tracking.tracker import BoardTracker, PoseFilter, sample_quality

MS = 1_000_000
UTC = "2026-03-01T12:00:00.000000Z"
IMAGE = np.zeros((720, 960), np.uint8)


def pose(x_mm: float, turn_deg: float = 0.0) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [20, 5, 30 + turn_deg], degrees=True).as_matrix()
    T[:3, 3] = (x_mm * 1e-3, 0.04, 0.7)
    return T


class Feed:
    """Feeds poses straight into the tracker's history logic, bypassing the image stage."""

    def __init__(
        self,
        manifest: TrackingManifest,
        monkeypatch: pytest.MonkeyPatch,
        filter_time_constant_s: float | None = None,
    ) -> None:
        self.observation = BoardObservation(TrackingValidity.NO_DETECTION, "none")
        monkeypatch.setattr(
            tracker_module.BoardDetector, "observe", lambda _self, _image: self.observation
        )
        self.tracker = BoardTracker(
            manifest.calibration,
            manifest.policy,
            filter_time_constant_s=filter_time_constant_s,
            clock=lambda: 10**15,
        )

    def __call__(self, t_ms: float, T: np.ndarray | None) -> TrackingSample:
        if T is None:
            self.observation = BoardObservation(TrackingValidity.NO_DETECTION, "none")
        else:
            corners = {n: np.zeros((4, 2)) for n in range(20)}
            self.observation = BoardObservation(
                TrackingValidity.VALID, "", T, 0.1, 40.0, 0.001, 0.0001, corners
            )
        return self.tracker.process(CameraFrame(0, IMAGE, 10**9 + round(t_ms * MS), UTC))


@pytest.fixture
def feed(manifest: TrackingManifest, monkeypatch: pytest.MonkeyPatch) -> Feed:
    return Feed(manifest, monkeypatch)


def test_plausible_motion_is_accepted(feed: Feed) -> None:
    assert all(feed(50 * k, pose(18 * k, 4 * k)).valid for k in range(8))


@pytest.mark.parametrize("jump", [pose(40), pose(0, 12)])
def test_jump_is_rejected_until_three_frames_agree(feed: Feed, jump: np.ndarray) -> None:
    assert feed(0, pose(0)).valid
    outcomes = [feed(50 * k, jump) for k in (1, 2, 3, 4)]
    assert [s.valid for s in outcomes] == [False, False, True, True]
    first = outcomes[0]
    assert first.validity_reason is TrackingValidity.INCONSISTENT_MOTION
    assert "plausible" in first.validity_detail
    assert first.T_camera_from_marker_board_raw is not None  # kept for inspection
    assert first.quality == 0.0
    assert "2 of 3" in outcomes[1].validity_detail


def test_single_outlier_does_not_break_the_track(feed: Feed) -> None:
    assert feed(0, pose(0)).valid
    assert not feed(50, pose(90)).valid
    assert feed(100, pose(3)).valid
    assert feed(150, pose(6)).valid


def test_scattered_poses_never_reacquire(feed: Feed) -> None:
    assert feed(0, pose(0)).valid
    assert not any(feed(50 * k, pose(200 * (-1) ** k)).valid for k in range(1, 15))


def test_growing_time_does_not_excuse_a_jump(feed: Feed) -> None:
    """40 mm in 50 ms is a jump, although 40 mm in 100 ms would be below the speed limit."""
    assert feed(0, pose(0)).valid
    assert not feed(50, pose(40)).valid
    assert not feed(100, pose(40)).valid


def test_slow_move_during_a_gap_is_accepted_and_old_history_expires(feed: Feed) -> None:
    assert feed(0, pose(0)).valid
    assert not feed(50, None).valid
    assert feed(400, pose(100)).valid  # 0.25 m/s
    assert not feed(450, pose(300)).valid
    assert feed(2000, pose(300)).valid is False  # still needs agreement after a jump
    assert not feed(2050, pose(301)).valid
    assert feed(2100, pose(302)).valid
    assert feed(3500, pose(-200)).valid  # nothing recent left to contradict it


def test_late_and_repeated_frames_do_not_rewrite_history(feed: Feed) -> None:
    assert feed(0, pose(0)).valid
    assert feed(100, pose(30)).valid
    repeated = feed(100, pose(30))
    assert repeated.valid
    assert repeated.acquisition_monotonic_ns == 10**9 + 100 * MS
    assert feed(50, pose(15)).valid
    assert not feed(50, pose(-60)).valid
    assert feed(150, pose(45)).valid  # judged against 100 ms, not against the late frames


def test_frames_older_than_the_run_do_not_count_towards_it(feed: Feed) -> None:
    assert feed(0, pose(0)).valid
    assert not feed(50, pose(80)).valid
    assert not feed(100, pose(80)).valid
    assert not feed(100, pose(80)).valid  # the same frame again is not a third opinion
    assert feed(150, pose(80)).valid


def test_samples_carry_ids_stamps_and_reasons(manifest: TrackingManifest) -> None:
    tracker = BoardTracker(manifest.calibration, clock=lambda: 900, utc_clock=lambda: UTC)
    dropped = tracker.process(CameraFrame(7, None, 400, UTC))
    blank = tracker.process(CameraFrame(8, IMAGE, 500, UTC))
    failed = tracker.source_error(600, UTC, "cable pulled")
    assert [s.validity_reason.value for s in (dropped, blank, failed)] == [
        "dropped_frame",
        "no_detection",
        "source_error",
    ]
    assert [s.sequence for s in (dropped, blank, failed)] == [0, 1, 2]
    assert [s.source_frame_index for s in (dropped, blank, failed)] == [7, 8, None]
    assert (dropped.acquisition_monotonic_ns, dropped.processing_monotonic_ns) == (400, 900)
    assert failed.validity_detail == "cable pulled"
    assert dropped.camera_calibration_id == "camera-synthetic-1"
    assert dropped.board_calibration_id == "board-grid-5x4-1"


def test_quality_is_the_weakest_margin() -> None:
    corners = {n: np.zeros((4, 2)) for n in range(10)}

    def score(error: float, ratio: float, std_m: float) -> float:
        seen = BoardObservation(
            TrackingValidity.VALID, "", pose(0), error, ratio, 0.001, std_m, corners
        )
        return sample_quality(seen, 20, DetectionPolicy())

    assert score(0.1, math.inf, 0.0001) == pytest.approx(0.5)
    assert score(0.8, math.inf, 0.0001) == pytest.approx(0.2)
    assert score(0.1, 2.4, 0.0001) == pytest.approx(0.1)
    assert score(0.1, math.inf, 0.0004) == pytest.approx(0.2)
    rejected = BoardObservation(
        TrackingValidity.AMBIGUOUS_POSE, "x", pose(0), 0.1, 1.1, 0.1, 0.01, corners
    )
    assert sample_quality(rejected, 20, DetectionPolicy()) == 0.0


def test_samples_report_the_predicted_uncertainty(
    manifest: TrackingManifest, monkeypatch: pytest.MonkeyPatch
) -> None:
    feed = Feed(manifest, monkeypatch)
    assert feed(0, pose(0)).phantom_position_std_m == 0.0001
    assert feed(50, None).phantom_position_std_m is None
    unbounded = BoardObservation(
        TrackingValidity.AMBIGUOUS_POSE, "x", pose(0), 0.1, 1.1, math.inf, math.inf
    )
    monkeypatch.setattr(tracker_module.BoardDetector, "observe", lambda _self, _image: unbounded)
    sample = feed.tracker.process(CameraFrame(1, IMAGE, 2 * 10**9, UTC))
    assert sample.phantom_position_std_m is None  # samples hold finite numbers only


def test_filter_trades_jitter_for_lag(
    manifest: TrackingManifest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Measures both effects of smoothing with a 100 ms time constant at 20 Hz."""
    tau, dt = 0.1, 0.05
    gain = 1 - math.exp(-dt / tau)
    rng = np.random.default_rng(11)
    feed = Feed(manifest, monkeypatch, filter_time_constant_s=tau)
    raw, smooth = [], []
    for k in range(600):
        T = pose(0)
        T[:3, 3] += rng.normal(0, 0.5e-3, 3)
        sample = feed(50 * k, T)
        assert sample.valid
        raw.append(np.array(sample.T_camera_from_marker_board_raw)[:3, 3])
        smooth.append(np.array(sample.T_camera_from_marker_board_filtered)[:3, 3])
    ratio = np.std(smooth[50:], axis=0).mean() / np.std(raw[50:], axis=0).mean()
    assert ratio == pytest.approx(math.sqrt(gain / (2 - gain)), rel=0.12)

    feed = Feed(manifest, monkeypatch, filter_time_constant_s=tau)
    speed = 0.2
    for k in range(60):
        sample = feed(50 * k, pose(speed * 50 * k))
    behind = (
        np.array(sample.T_camera_from_marker_board_raw)[0, 3]
        - np.array(sample.T_camera_from_marker_board_filtered)[0, 3]
    )
    lag_s = behind / speed
    assert lag_s == pytest.approx(dt * (1 - gain) / gain, rel=0.02)


def test_filter_restarts_after_a_jump_and_ignores_late_frames(
    manifest: TrackingManifest, monkeypatch: pytest.MonkeyPatch
) -> None:
    feed = Feed(manifest, monkeypatch, filter_time_constant_s=0.2)
    feed(0, pose(0))
    feed(50, pose(5))
    assert feed(20, pose(2)).T_camera_from_marker_board_filtered is None
    for t in (100, 150):
        assert feed(t, pose(90)).T_camera_from_marker_board_filtered is None
    back = feed(200, pose(90))
    moved, turned = transform_delta(back.T_camera_from_marker_board_filtered, pose(90))
    assert moved < 1e-12
    assert turned < 1e-7


def test_filter_smooths_rotation_along_the_geodesic() -> None:
    smoother = PoseFilter(0.1)
    smoother.update(pose(0, 0), 0)
    halfway = smoother.update(pose(0, 10), round(0.1 * math.log(2) * 1e9))
    assert transform_delta(halfway, pose(0, 5))[1] < 1e-6
    with pytest.raises(ValueError, match="time_constant_s"):
        PoseFilter(0.0)
