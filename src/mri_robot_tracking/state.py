"""Is tracking valid right now, and if not, why not.

:class:`TrackingState` keeps the newest sample and the newest accepted sample. Validity is
always worked out from the raw monotonic clock at the moment of asking, so it lapses by
itself when frames stop arriving; no message has to announce it.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

from mri_robot_core.clock import monotonic_ns
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.frames import ResolvedTransform
from mri_robot_core.models import (
    DEFAULT_TRACKING_MAX_AGE_S,
    CoreModel,
    TrackingSample,
    TrackingValidity,
)
from mri_robot_tracking.calibration import TrackingCalibration, base_link_from_phantom

__all__ = ["TrackingState", "TrackingStatus"]


class TrackingStatus(CoreModel):
    """The answer to "is tracking valid now".

    ``code`` and ``detail`` explain an invalid state. ``accepted_age_s`` is the age of the
    newest accepted acquisition, and ``latest_reason`` the outcome of the newest frame, which
    may be a rejection while an accepted pose is still young enough to use.
    """

    valid: bool
    code: ErrorCode | None = None
    detail: str = ""
    max_age_s: float
    accepted_age_s: float | None = None
    accepted_sequence: int | None = None
    latest_sequence: int | None = None
    latest_reason: TrackingValidity | None = None


class TrackingState:
    """Thread-safe holder of the current tracking state.

    Tracking is valid while all of these hold:

    * a calibration is loaded;
    * a frame has been accepted and its **acquisition** is at most ``max_age_s`` old;
    * no newer frame contradicts it. A rejected jump means the phantom may no longer be where
      the accepted pose says, so that rejection counts at once, until a frame is accepted.

    Any other rejected frame (hidden board, blur, ambiguity) simply does not renew the age.
    """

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
        self._contradiction: TrackingSample | None = None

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
            self._latest = self._accepted = self._contradiction = None

    def update(self, sample: TrackingSample) -> None:
        """Take in a sample. One acquired earlier than what is held never replaces it."""
        when = sample.acquisition_monotonic_ns
        with self._lock:
            if self._latest is None or when >= self._latest.acquisition_monotonic_ns:
                self._latest = sample
            if sample.valid:
                if self._accepted is None or when >= self._accepted.acquisition_monotonic_ns:
                    self._accepted = sample
                contradiction = self._contradiction
                if contradiction and when > contradiction.acquisition_monotonic_ns:
                    self._contradiction = None
            elif sample.validity_reason is TrackingValidity.INCONSISTENT_MOTION and (
                self._accepted is None or when > self._accepted.acquisition_monotonic_ns
            ):
                self._contradiction = sample

    def status(self, now_monotonic_ns: int | None = None) -> TrackingStatus:
        """Return the state at ``now_monotonic_ns``, by default this moment."""
        with self._lock:
            now = self._clock() if now_monotonic_ns is None else now_monotonic_ns
            return self._status(now)

    def _status(self, now: int) -> TrackingStatus:
        latest, accepted = self._latest, self._accepted
        age = None if accepted is None else accepted.age_s(now)
        code, detail = self._problem(age)
        return TrackingStatus(
            valid=code is None,
            code=code,
            detail=detail,
            max_age_s=self._max_age_s,
            accepted_age_s=age,
            accepted_sequence=None if accepted is None else accepted.sequence,
            latest_sequence=None if latest is None else latest.sequence,
            latest_reason=None if latest is None else latest.validity_reason,
        )

    def _problem(self, age: float | None) -> tuple[ErrorCode | None, str]:
        if self._calibration is None:
            return ErrorCode.CALIBRATION_MISSING, "No tracking calibration is loaded."
        latest = self._latest
        if latest is None:
            return ErrorCode.TRACKING_UNAVAILABLE, "No camera frame has been processed yet."
        rejected = "" if latest.valid else latest.validity_detail or latest.validity_reason.value
        ambiguous = latest.validity_reason is TrackingValidity.AMBIGUOUS_POSE
        if age is None:
            code = ErrorCode.TRACKING_AMBIGUOUS if ambiguous else ErrorCode.TRACKING_UNAVAILABLE
            return code, f"No frame has been accepted yet. {rejected}".strip()
        if age < 0.0:
            return (
                ErrorCode.TRACKING_STALE,
                "The accepted frame carries a time in the future, so its age is unknown.",
            )
        if age > self._max_age_s:
            text = (
                f"The newest accepted camera frame is {age * 1e3:.0f} ms old; the limit is "
                f"{self._max_age_s * 1e3:.0f} ms."
            )
            code = ErrorCode.TRACKING_AMBIGUOUS if ambiguous else ErrorCode.TRACKING_STALE
            return code, f"{text} {rejected}".strip()
        if self._contradiction is not None:
            return ErrorCode.TRACKING_STALE, self._contradiction.validity_detail
        return None, ""

    def require_valid(self, now_monotonic_ns: int | None = None) -> TrackingSample:
        """Return the newest accepted sample if tracking is valid, else raise.

        The ``CortexNavError`` code is ``CALIBRATION_MISSING``, ``TRACKING_UNAVAILABLE``,
        ``TRACKING_STALE`` or ``TRACKING_AMBIGUOUS``.
        """
        return self._require(now_monotonic_ns)[0]

    def phantom_pose(
        self, now_monotonic_ns: int | None = None, *, filtered: bool = False
    ) -> ResolvedTransform:
        """Return ``T_base_link_from_phantom`` from the newest accepted sample.

        Raises as :meth:`require_valid` when tracking is not valid now.
        """
        sample, calibration = self._require(now_monotonic_ns)
        return base_link_from_phantom(sample, calibration, filtered=filtered)

    def _require(self, now_ns: int | None) -> tuple[TrackingSample, TrackingCalibration]:
        with self._lock:
            status = self._status(self._clock() if now_ns is None else now_ns)
            sample, calibration = self._accepted, self._calibration
        if status.code is not None or sample is None or calibration is None:
            raise CortexNavError(
                status.code or ErrorCode.TRACKING_UNAVAILABLE,
                status.detail or "Tracking has no accepted frame.",
                "transform:T_camera_from_marker_board",
                details=status.model_dump(mode="json"),
            )
        return sample, calibration
