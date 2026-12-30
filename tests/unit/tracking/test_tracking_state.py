"""Validity over time: the 250 ms rule, contradictions, delayed frames."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import pytest

from mri_robot_core.clock import monotonic_ns, sleep_until_ns
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import TrackingSample, TrackingValidity
from mri_robot_core.navigation import assess_tracking
from mri_robot_tracking.manifest import TrackingManifest
from mri_robot_tracking.sources import CameraFrame, utc_of
from mri_robot_tracking.state import TrackingState
from mri_robot_tracking.synthetic import SyntheticScene
from mri_robot_tracking.tracker import BoardTracker

MS = 1_000_000
MakeSample = Callable[..., TrackingSample]


def code_of(state: TrackingState, now_ns: int | None = None) -> ErrorCode | None:
    reason = state.status(now_ns).reason
    return None if reason is None else reason.code


@pytest.mark.gate
def test_validity_lapses_after_250_ms_on_an_injected_clock(
    manifest: TrackingManifest, make_sample: MakeSample
) -> None:
    now = [1_000 * MS]
    state = TrackingState(manifest.calibration, clock=lambda: now[0])
    state.update(make_sample(1_000 * MS))
    now[0] = 1_250 * MS
    assert state.status().usable
    now[0] += 1
    status = state.status()
    assert not status.usable
    assert code_of(state) is ErrorCode.TRACKING_STALE
    assert status.age_s == pytest.approx(0.25)
    with pytest.raises(CortexNavError) as caught:
        state.phantom_pose()
    assert caught.value.code is ErrorCode.TRACKING_STALE


@pytest.mark.gate
def test_hidden_board_cannot_stay_valid(
    manifest: TrackingManifest, make_sample: MakeSample
) -> None:
    """Rejected frames keep arriving; none of them renews the accepted pose."""
    state = TrackingState(manifest.calibration)
    state.update(make_sample(1_000 * MS))
    outcomes = []
    for t in range(1_050, 1_500, 50):
        state.update(make_sample(t * MS, TrackingValidity.NO_DETECTION, detail="No marker."))
        outcomes.append(state.status(t * MS).usable)
    assert outcomes == [True] * 5 + [False] * 4
    assert code_of(state, 1_450 * MS) is ErrorCode.TRACKING_STALE
    assert state.latest is not None
    assert state.latest.validity_reason is TrackingValidity.NO_DETECTION


@pytest.mark.gate
def test_validity_lapses_in_real_elapsed_time(
    manifest: TrackingManifest, make_sample: MakeSample
) -> None:
    state = TrackingState(manifest.calibration)
    start = monotonic_ns()
    state.update(make_sample(start))
    sleep_until_ns(start + 150 * MS)
    early = state.status()
    # Read the clock around the check, so a slow machine cannot make the test lie.
    assert early.usable == (early.age_s is not None and early.age_s <= 0.25)
    while state.status().usable:
        time.sleep(0.001)
        assert monotonic_ns() - start < 2_000 * MS
    assert monotonic_ns() - start > 250 * MS
    assert code_of(state) is ErrorCode.TRACKING_STALE


@pytest.mark.failure_scenario
def test_delayed_frame_keeps_its_acquisition_time_and_is_stale(
    manifest: TrackingManifest, renderer, specs
) -> None:
    """A good image that waited 400 ms gives an accepted pose that is already too old."""
    scene = SyntheticScene.from_spec(manifest, specs["clean-static"], renderer=renderer)
    image = scene.capture(0, 0.0).image
    tracker = BoardTracker(manifest.calibration, manifest.policy)
    state = TrackingState(manifest.calibration)
    acquired = monotonic_ns() - 400 * MS
    frame = CameraFrame(0, image, acquired, utc_of(acquired))
    for _ in range(2):  # processing it again changes nothing either
        sample = tracker.process(frame)
        state.update(sample)
        assert sample.valid
        assert sample.acquisition_monotonic_ns == acquired
        assert sample.processing_monotonic_ns - acquired >= 400 * MS
        assert code_of(state) is ErrorCode.TRACKING_STALE
        with pytest.raises(CortexNavError):
            state.require_valid()


def test_late_samples_never_replace_newer_ones(
    manifest: TrackingManifest, make_sample: MakeSample
) -> None:
    state = TrackingState(manifest.calibration)
    newer, older = make_sample(200 * MS), make_sample(100 * MS)
    state.update(newer)
    state.update(older)
    assert state.latest is newer
    assert state.latest_accepted is newer
    assert state.status(300 * MS).age_s == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("reason", "code"),
    [
        (TrackingValidity.AMBIGUOUS_POSE, ErrorCode.TRACKING_AMBIGUOUS),
        (TrackingValidity.UNCERTAIN_POSE, ErrorCode.TRACKING_UNAVAILABLE),
        (TrackingValidity.HIGH_REPROJECTION_ERROR, ErrorCode.TRACKING_UNAVAILABLE),
        (TrackingValidity.INCONSISTENT_MOTION, ErrorCode.TRACKING_UNAVAILABLE),
        (TrackingValidity.BEHIND_CAMERA, ErrorCode.TRACKING_UNAVAILABLE),
        (TrackingValidity.NON_FINITE_POSE, ErrorCode.TRACKING_UNAVAILABLE),
    ],
)
def test_a_rejected_pose_invalidates_at_once(
    manifest: TrackingManifest,
    make_sample: MakeSample,
    reason: TrackingValidity,
    code: ErrorCode,
) -> None:
    state = TrackingState(manifest.calibration)
    state.update(make_sample(100 * MS))
    state.update(make_sample(150 * MS, reason, detail="Say why."))
    status = state.status(151 * MS)
    assert not status.usable
    assert status.reason is not None
    assert status.reason.code is code
    assert "Say why." in status.reason.message
    with pytest.raises(CortexNavError) as caught:
        state.require_valid(151 * MS)
    assert (caught.value.code, caught.value.message) == (code, status.reason.message)
    state.update(make_sample(120 * MS))  # accepted, but from before the rejection
    assert not state.status(151 * MS).usable
    state.update(make_sample(200 * MS))
    assert state.status(210 * MS).usable


def test_a_rejection_stays_in_force_until_a_later_frame_is_accepted(
    manifest: TrackingManifest, make_sample: MakeSample
) -> None:
    state = TrackingState(manifest.calibration)
    state.update(make_sample(100 * MS))
    jump = make_sample(150 * MS, TrackingValidity.INCONSISTENT_MOTION, detail="Moved 60 mm.")
    state.update(jump)
    # A frame in which the board is not seen must not bring the pre-jump pose back.
    state.update(make_sample(200 * MS, TrackingValidity.NO_DETECTION))
    assert state.latest_rejected is jump
    status = state.status(201 * MS)
    assert not status.usable
    assert status.reason is not None
    assert "Moved 60 mm." in status.reason.message
    state.update(make_sample(250 * MS))
    assert state.status(251 * MS).usable
    state.set_calibration(manifest.calibration)
    assert state.latest_rejected is None


@pytest.mark.parametrize(
    "reason",
    [
        TrackingValidity.NO_DETECTION,
        TrackingValidity.INSUFFICIENT_MARKERS,
        TrackingValidity.DROPPED_FRAME,
        TrackingValidity.SOURCE_ERROR,
    ],
)
def test_a_missed_frame_only_lets_the_pose_age(
    manifest: TrackingManifest, make_sample: MakeSample, reason: TrackingValidity
) -> None:
    state = TrackingState(manifest.calibration)
    accepted = make_sample(100 * MS)
    state.update(accepted)
    state.update(make_sample(150 * MS, reason))
    assert state.require_valid(151 * MS) is accepted
    assert state.status(350 * MS).usable
    assert not state.status(350 * MS + 1).usable


def test_the_answer_is_the_shared_rule(manifest: TrackingManifest, make_sample: MakeSample) -> None:
    """At every moment, for every kind of newest frame, the state repeats the core's rule."""
    for reason in TrackingValidity:
        state = TrackingState(manifest.calibration, max_age_s=0.2)
        state.update(make_sample(100 * MS))
        state.update(make_sample(150 * MS, reason))
        for now in (0, 150 * MS, 299 * MS, 301 * MS, 900 * MS):
            assert state.status(now) == assess_tracking(
                state.latest, state.latest_accepted, now, 0.2
            )


def test_reasons_when_nothing_was_ever_accepted(
    manifest: TrackingManifest, make_sample: MakeSample
) -> None:
    state = TrackingState(None)
    assert code_of(state, 0) is ErrorCode.TRACKING_UNAVAILABLE
    with pytest.raises(CortexNavError) as caught:
        state.phantom_pose(0)
    assert caught.value.code is ErrorCode.CALIBRATION_MISSING
    state.set_calibration(manifest.calibration)
    state.update(make_sample(0, TrackingValidity.NO_DETECTION, detail="Nothing seen."))
    status = state.status(10)
    assert status.reason.code is ErrorCode.TRACKING_UNAVAILABLE
    assert "Nothing seen." in status.reason.message
    state.update(make_sample(20, TrackingValidity.AMBIGUOUS_POSE))
    assert code_of(state, 30) is ErrorCode.TRACKING_AMBIGUOUS


def test_future_stamps_are_not_trusted(manifest: TrackingManifest, make_sample: MakeSample) -> None:
    state = TrackingState(manifest.calibration)
    state.update(make_sample(500 * MS))
    assert code_of(state, 400 * MS) is ErrorCode.TRACKING_UNAVAILABLE


def test_phantom_pose_and_calibration_change(
    manifest: TrackingManifest, make_sample: MakeSample
) -> None:
    state = TrackingState(manifest.calibration)
    sample = make_sample(100 * MS)
    state.update(sample)
    resolved = state.phantom_pose(150 * MS)
    expected = (
        manifest.calibration.T_base_link_from_camera.as_array()
        @ np.array(sample.T_camera_from_marker_board_raw)
        @ manifest.calibration.T_marker_board_from_phantom.as_array()
    )
    np.testing.assert_allclose(resolved.as_array(), expected, atol=1e-12)
    assert resolved.age_s(150 * MS) == pytest.approx(0.05)
    state.set_calibration(manifest.calibration)
    assert state.latest is None
    assert code_of(state, 150 * MS) is ErrorCode.TRACKING_UNAVAILABLE
