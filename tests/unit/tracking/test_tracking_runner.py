"""Sources, pacing and the runner, in real time."""

from __future__ import annotations

import itertools
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest

from mri_robot_core.clock import monotonic_ns
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import TrackingSample
from mri_robot_tracking.calibration import TrackingCalibration
from mri_robot_tracking.manifest import SequenceSpec, TrackingManifest
from mri_robot_tracking.motion import LivePhantom
from mri_robot_tracking.renderer import BoardRenderer
from mri_robot_tracking.runner import TrackingRunner
from mri_robot_tracking.sources import (
    CameraFrame,
    CaptureSource,
    RecordedSequence,
    ReplaySource,
    utc_of,
)
from mri_robot_tracking.state import TrackingState
from mri_robot_tracking.synthetic import SyntheticScene, SyntheticSource, write_sequence
from mri_robot_tracking.tracker import BoardTracker

MS = 1_000_000


class SlowTracker(BoardTracker):
    """A tracker that takes at least ``delay_s`` per frame."""

    delay_s = 0.0

    def process(self, frame: CameraFrame) -> TrackingSample:
        time.sleep(self.delay_s)
        return super().process(frame)


class ListSource:
    """Hands out prepared frames, or fails, without pacing."""

    def __init__(self, count: int | None, *, fail: Exception | None = None) -> None:
        self._numbers = itertools.count() if count is None else iter(range(count))
        self._fail = fail
        self.closed = 0
        self.skipped_frames = 0

    def read(self, stop: threading.Event) -> CameraFrame | None:
        for index in self._numbers:
            time.sleep(0.002)
            now = monotonic_ns()
            return CameraFrame(index, np.zeros((720, 960), np.uint8), now, utc_of(now))
        if self._fail is not None:
            raise self._fail
        return None

    def close(self) -> None:
        self.closed += 1


@pytest.fixture
def short_sequence(
    manifest: TrackingManifest,
    specs: dict[str, SequenceSpec],
    renderer: BoardRenderer,
    tmp_path: Path,
) -> RecordedSequence:
    """Ten frames, of which number 4 is dropped."""
    spec = specs["clean-drift"].updated(duration_s=0.5, dropped_frames=(4,))
    paths = write_sequence(manifest, spec, tmp_path, renderer=renderer)
    return RecordedSequence(paths.observation_dir, manifest.calibration)


def test_replay_keeps_the_recorded_cadence(
    manifest: TrackingManifest, short_sequence: RecordedSequence
) -> None:
    samples: list[TrackingSample] = []
    state = TrackingState(manifest.calibration)

    def take(sample: TrackingSample) -> None:
        samples.append(sample)
        state.update(sample)

    began = monotonic_ns()
    stats = TrackingRunner(
        ReplaySource(short_sequence), BoardTracker(manifest.calibration), take
    ).run()
    elapsed_s = (monotonic_ns() - began) / 1e9
    assert elapsed_s > 0.45
    assert stats.received + stats.source_skipped == 10
    assert stats.processed + stats.overload_dropped == stats.received
    assert stats.processed == len(samples) >= 8
    # Acquisition stamps are the recorded schedule, exactly, however late a frame was read.
    first = samples[0]
    for sample in samples:
        frames = sample.source_frame_index - first.source_frame_index
        spacing = sample.acquisition_monotonic_ns - first.acquisition_monotonic_ns
        assert abs(spacing - frames * 50 * MS) <= 1
    assert stats.processed_rate_hz == pytest.approx(20.0, rel=0.25)
    assert stats.latency_p50_ms is not None
    assert 0.0 < stats.latency_p50_ms <= stats.latency_p95_ms <= stats.latency_max_ms
    assert stats.rejected_by_reason in ({}, {"dropped_frame": 1})
    assert state.latest_accepted is not None


def test_looped_replay_keeps_counting(short_sequence: RecordedSequence) -> None:
    source, stop = ReplaySource(short_sequence, loop=True), threading.Event()
    frames = [source.read(stop) for _ in range(13)]
    assert all(frame is not None for frame in frames)
    indices = [frame.index for frame in frames if frame is not None]
    assert indices == sorted(set(indices))
    assert indices[-1] >= 12
    last, before = frames[-1], frames[-2]
    assert (last.acquisition_monotonic_ns - before.acquisition_monotonic_ns) / (
        50 * MS
    ) == pytest.approx(last.index - before.index)


def test_reader_that_falls_behind_skips_and_counts(short_sequence: RecordedSequence) -> None:
    source, stop = ReplaySource(short_sequence), threading.Event()
    assert source.read(stop).index == 0
    time.sleep(0.25)
    late = source.read(stop)
    assert late.index >= 3
    assert source.skipped_frames == late.index - 1
    # Late or not, the frame is stamped with when it was due.
    assert monotonic_ns() >= late.acquisition_monotonic_ns


def test_synthetic_source_streams_a_live_phantom(
    manifest: TrackingManifest, renderer: BoardRenderer
) -> None:
    start = np.eye(4)
    start[:3, 3] = (0.45, 0.0, 0.105)
    goal = start.copy()
    goal[0, 3] += 0.03
    phantom = LivePhantom(start)
    scene = SyntheticScene(manifest, phantom, seed=5, renderer=renderer)
    source = SyntheticSource(scene, duration_s=1.2)
    state = TrackingState(manifest.calibration)
    seen: list[TrackingSample] = []

    def take(sample: TrackingSample) -> None:
        seen.append(sample)
        state.update(sample)
        if len(seen) == 3:
            phantom.move_to(goal, duration_s=0.3)

    stats = TrackingRunner(source, BoardTracker(manifest.calibration), take).run()
    assert stats.accepted == stats.processed > 5
    last = seen[-1]
    resolved = state.phantom_pose(last.acquisition_monotonic_ns)
    np.testing.assert_allclose(resolved.as_array()[:3, 3], goal[:3, 3], atol=0.001)
    assert stats.received + stats.source_skipped <= 24


def test_overload_drops_frames_instead_of_queueing(manifest: TrackingManifest) -> None:
    tracker = SlowTracker(manifest.calibration)
    tracker.delay_s = 0.05
    ages: list[float] = []
    runner = TrackingRunner(
        ListSource(60),
        tracker,
        lambda s: ages.append((s.processing_monotonic_ns - s.acquisition_monotonic_ns) / MS),
    )
    stats = runner.run()
    assert stats.received == 60
    assert stats.overload_dropped > 30
    assert stats.processed + stats.overload_dropped == 60
    # The backlog does not grow: the last frames are no older than the first ones were.
    assert np.median(ages[-3:]) < np.median(ages[:3]) + 60


def test_stop_is_prompt_and_closes_the_source(
    manifest: TrackingManifest, renderer: BoardRenderer, specs: dict[str, SequenceSpec]
) -> None:
    scene = SyntheticScene.from_spec(manifest, specs["clean-static"], renderer=renderer)
    runner = TrackingRunner(
        SyntheticSource(scene), BoardTracker(manifest.calibration), lambda _s: None
    )
    thread = threading.Thread(target=runner.run)
    thread.start()
    time.sleep(0.3)
    asked = monotonic_ns()
    runner.stop()
    thread.join(3)
    assert not thread.is_alive()
    assert (monotonic_ns() - asked) / MS < 500
    assert runner.stats().processed > 0
    with pytest.raises(RuntimeError, match="once"):
        runner.run()

    source = ListSource(None)
    stopping: list[TrackingRunner] = []
    inner = TrackingRunner(
        source, BoardTracker(manifest.calibration), lambda _s: stopping[0].stop()
    )
    stopping.append(inner)
    assert inner.run().processed == 1  # stopped from its own callback
    assert source.closed == 1


@pytest.mark.failure_scenario
@pytest.mark.parametrize(
    "failure",
    [
        OSError("device lost"),
        CortexNavError(ErrorCode.TRACKING_UNAVAILABLE, "device lost", "camera_source"),
    ],
)
def test_source_failure_is_reported_and_raised(
    manifest: TrackingManifest, failure: Exception
) -> None:
    source, samples = ListSource(3, fail=failure), []
    runner = TrackingRunner(source, BoardTracker(manifest.calibration), samples.append)
    with pytest.raises(CortexNavError, match="device lost") as caught:
        runner.run()
    assert caught.value.code is ErrorCode.TRACKING_UNAVAILABLE
    assert samples[-1].validity_reason.value == "source_error"
    assert not samples[-1].valid
    assert source.closed == 1


def test_callback_failure_still_closes_the_source(manifest: TrackingManifest) -> None:
    source = ListSource(None)

    def broken(_sample: TrackingSample) -> None:
        raise KeyError("consumer bug")

    with pytest.raises(KeyError):
        TrackingRunner(source, BoardTracker(manifest.calibration), broken).run()
    assert source.closed == 1


@pytest.mark.failure_scenario
def test_damaged_recordings_are_refused(
    manifest: TrackingManifest, short_sequence: RecordedSequence, tmp_path: Path
) -> None:
    calibration = manifest.calibration

    def damaged(change: Callable[[Path], None]) -> RecordedSequence:
        copy = tmp_path / "copy"
        shutil.rmtree(copy, ignore_errors=True)
        shutil.copytree(short_sequence.directory, copy)
        change(copy)
        return RecordedSequence(copy, calibration)

    image = "frames/frame_000001.png"
    with pytest.raises(CortexNavError) as caught:
        list(damaged(lambda d: (d / image).unlink()).frames(0))
    assert caught.value.code is ErrorCode.ARTIFACT_MISSING
    with pytest.raises(CortexNavError) as caught:
        list(damaged(lambda d: (d / image).write_bytes(b"not an image")).frames(0))
    assert caught.value.code is ErrorCode.ARTIFACT_CORRUPTED

    def rewrite(old: str, new: str) -> Callable[[Path], None]:
        def change(directory: Path) -> None:
            path = directory / "sequence.json"
            path.write_text(path.read_text().replace(old, new))

        return change

    for change in (
        rewrite('"schema_version": 1', '"schema_version": 9'),
        rewrite("frames/frame_000001.png", "../secrets.png"),
        rewrite('"index": 3', '"index": 1'),
        rewrite("{", ""),
    ):
        with pytest.raises(CortexNavError) as caught:
            damaged(change)
        assert caught.value.code is ErrorCode.ARTIFACT_CORRUPTED


@pytest.mark.failure_scenario
def test_recording_made_with_another_calibration_is_refused(
    manifest: TrackingManifest, short_sequence: RecordedSequence
) -> None:
    calibration = manifest.calibration
    other: TrackingCalibration = calibration.updated(
        board=calibration.board.updated(marker_length_m=0.033)
    )
    with pytest.raises(CortexNavError) as caught:
        RecordedSequence(short_sequence.directory, other)
    assert caught.value.code is ErrorCode.CALIBRATION_INVALID


def test_capture_source_reads_a_video_file(tmp_path: Path) -> None:
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(
        str(path), cv2.CAP_OPENCV_MJPEG, cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (96, 64)
    )
    assert writer.isOpened()
    for level in (40, 120, 200):
        writer.write(np.full((64, 96, 3), level, np.uint8))
    writer.release()
    source, stop = CaptureSource(str(path)), threading.Event()
    before = monotonic_ns()
    frames = [source.read(stop) for _ in range(4)]
    source.close()
    assert frames[3] is None
    assert [frame.index for frame in frames[:3]] == [0, 1, 2]
    assert [round(float(frame.image.mean()), -1) for frame in frames[:3]] == [40, 120, 200]
    stamps = [before, *(frame.acquisition_monotonic_ns for frame in frames[:3])]
    assert stamps == sorted(stamps)
    stop.set()
    assert source.read(stop) is None


def test_capture_source_failures() -> None:
    with pytest.raises(CortexNavError) as caught:
        CaptureSource("/nonexistent/camera.avi")
    assert caught.value.code is ErrorCode.TRACKING_UNAVAILABLE

    class Unplugged:
        def isOpened(self) -> bool:
            return True

        def grab(self) -> bool:
            return False

    source = CaptureSource(0, open_capture=lambda _target: Unplugged())
    with pytest.raises(CortexNavError, match="stopped delivering"):
        source.read(threading.Event())
