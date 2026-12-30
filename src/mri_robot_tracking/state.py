"""The current tracking state: which samples count, and whether tracking is usable now.

:class:`TrackingState` keeps the newest sample and the newest accepted sample. Whether they
make tracking usable is decided by :func:`mri_robot_core.navigation.assess_tracking`, the
rule that navigation and execution monitoring use as well. Nothing is decided here, so the
two cannot disagree. The rule is applied at the moment of asking, on the raw monotonic clock:
validity lapses by itself when frames stop arriving.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

from mri_robot_core.clock import monotonic_ns
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.frames import ResolvedTransform
from mri_robot_core.models import DEFAULT_TRACKING_MAX_AGE_S, TrackingSample
from mri_robot_core.navigation import TrackingAssessment, assess_tracking, speaks_against_pose
from mri_robot_tracking.calibration import TrackingCalibration, base_link_from_phantom

__all__ = ["TrackingState"]


class TrackingState:
    """Thread-safe holder of the newest and the newest accepted sample."""

    def __init__(
        self,
        calibration: TrackingCalibration | None,
        *,
        max_age_s: float = DEFAULT_TRACKING_MAX_AGE_S,
        clock: Callable[[], int] = monotonic_ns,
    ) -> None:
        self._lock = threading.Lock()
        self._clock = clock
        self._max_age_s = max_age_s
        self._calibration = calibration
        self._latest: TrackingSample | None = None
        self._accepted: TrackingSample | None = None
        self._rejected: TrackingSample | None = None

    @property
    def latest_rejected(self) -> TrackingSample | None:
        """The newest sample that speaks against the pose (seen, but refused)."""
        with self._lock:
            return self._rejected

    @property
    def latest(self) -> TrackingSample | None:
        """The sample with the newest acquisition, accepted or not."""
        with self._lock:
            return self._latest

    @property
    def latest_accepted(self) -> TrackingSample | None:
        """The accepted sample with the newest acquisition."""
        with self._lock:
            return self._accepted

    def set_calibration(self, calibration: TrackingCalibration | None) -> None:
        """Replace the calibration. Samples made with the old one are discarded."""
        with self._lock:
            self._calibration = calibration
            self._latest = self._accepted = self._rejected = None

    def update(self, sample: TrackingSample) -> None:
        """Take in a sample. One acquired earlier than what is held never replaces it."""
        when = sample.acquisition_monotonic_ns
        with self._lock:
            if self._latest is None or when >= self._latest.acquisition_monotonic_ns:
                self._latest = sample
            if speaks_against_pose(sample) and (
                self._rejected is None or when >= self._rejected.acquisition_monotonic_ns
            ):
                self._rejected = sample
            if sample.valid and (
                self._accepted is None or when >= self._accepted.acquisition_monotonic_ns
            ):
                self._accepted = sample

    def status(self, now_monotonic_ns: int | None = None) -> TrackingAssessment:
        """Return the assessment at ``now_monotonic_ns``, by default this moment."""
        return self._assess(now_monotonic_ns)[0]

    def require_valid(self, now_monotonic_ns: int | None = None) -> TrackingSample:
        """Return the newest accepted sample if tracking is usable.

        Otherwise raises ``CortexNavError`` with the assessment's own reason.
        """
        return self._usable_sample(self._assess(now_monotonic_ns)[0])

    def phantom_pose(
        self, now_monotonic_ns: int | None = None, *, filtered: bool = False
    ) -> ResolvedTransform:
        """Return ``T_base_link_from_phantom`` from the newest accepted sample.

        Raises ``CortexNavError(CALIBRATION_MISSING)`` without a calibration, and as
        :meth:`require_valid` when tracking is not usable now.
        """
        assessment, calibration = self._assess(now_monotonic_ns)
        if calibration is None:
            raise CortexNavError(
                ErrorCode.CALIBRATION_MISSING,
                "No tracking calibration is loaded.",
                "transform:T_marker_board_from_phantom",
            )
        return base_link_from_phantom(
            self._usable_sample(assessment), calibration, filtered=filtered
        )

    def _assess(self, now_ns: int | None) -> tuple[TrackingAssessment, TrackingCalibration | None]:
        with self._lock:
            now = self._clock() if now_ns is None else now_ns
            assessment = assess_tracking(
                self._latest, self._accepted, now, self._max_age_s, self._rejected
            )
            return assessment, self._calibration

    @staticmethod
    def _usable_sample(assessment: TrackingAssessment) -> TrackingSample:
        if assessment.usable and assessment.sample is not None:
            return assessment.sample
        if assessment.reason is None:
            raise CortexNavError(
                ErrorCode.TRACKING_UNAVAILABLE, "Tracking is not usable.", "tracking"
            )
        raise assessment.reason.to_error()
