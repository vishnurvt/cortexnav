"""From camera frames to tracking samples.

:class:`BoardTracker` runs the detector on each frame, checks the pose against recent
accepted poses, optionally smooths it, and returns one
:class:`~mri_robot_core.models.TrackingSample` per frame, valid or not.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from mri_robot_core.clock import monotonic_ns, ns_to_s, utc_now_iso
from mri_robot_core.coordinates import Matrix, make_rigid, transform_delta
from mri_robot_core.models import CoreModel, PositiveFloat, TrackingSample, TrackingValidity
from mri_robot_tracking.calibration import TrackingCalibration
from mri_robot_tracking.detector import BoardDetector, BoardObservation, DetectionPolicy
from mri_robot_tracking.sources import CameraFrame

__all__ = ["BoardTracker", "MotionPolicy", "PoseFilter", "TrackingPolicy", "sample_quality"]


class MotionPolicy(CoreModel):
    """How far the board may plausibly move between two accepted frames.

    Over ``dt`` seconds the board origin may move ``max_speed_m_s * dt + position_margin_m``
    and turn ``max_angular_speed_rad_s * dt + angle_margin_rad``. The margins absorb pose
    noise. An accepted pose older than ``reference_max_age_s`` no longer constrains anything.
    After a jump, ``reacquire_frames`` consecutive frames that agree with one another are
    needed; the last of them is the first one accepted.
    """

    max_speed_m_s: PositiveFloat = 0.4
    max_angular_speed_rad_s: PositiveFloat = math.radians(90.0)
    position_margin_m: PositiveFloat = 0.003
    angle_margin_rad: PositiveFloat = math.radians(2.0)
    reference_max_age_s: PositiveFloat = 1.0
    reacquire_frames: int = Field(default=3, ge=2)


class TrackingPolicy(CoreModel):
    """Every threshold of the tracker."""

    detection: DetectionPolicy = DetectionPolicy()
    motion: MotionPolicy = MotionPolicy()


class PoseFilter:
    """First-order low-pass filter on SE(3) with a time constant in seconds.

    The translation is filtered linearly and the rotation along the geodesic, with the gain
    ``1 - exp(-dt / time_constant_s)`` so that uneven frame spacing is handled. Moving at a
    constant speed, the output trails the input by about ``time_constant_s``.
    """

    def __init__(self, time_constant_s: float) -> None:
        if not (math.isfinite(time_constant_s) and time_constant_s > 0.0):
            raise ValueError(f"time_constant_s must be positive; got {time_constant_s!r}")
        self.time_constant_s = time_constant_s
        self._state: Matrix | None = None
        self._time_ns = 0

    def reset(self) -> None:
        """Forget the past; the next pose passes through unchanged."""
        self._state = None

    def update(self, pose: Matrix, time_ns: int) -> Matrix:
        """Return the filtered pose at ``time_ns`` (acquisition time, never earlier ones)."""
        if self._state is None:
            self._state = pose.copy()
        else:
            gain = 1.0 - math.exp(-ns_to_s(time_ns - self._time_ns) / self.time_constant_s)
            before = Rotation.from_matrix(self._state[:3, :3])
            turn = (before.inv() * Rotation.from_matrix(pose[:3, :3])).as_rotvec()
            rotation = (before * Rotation.from_rotvec(gain * turn)).as_matrix()
            position = self._state[:3, 3] + gain * (pose[:3, 3] - self._state[:3, 3])
            self._state = make_rigid(rotation, position)
        self._time_ns = time_ns
        return self._state.copy()


def sample_quality(
    observation: BoardObservation, marker_total: int, policy: DetectionPolicy
) -> float:
    """Score an accepted observation from 0 to 1; a rejected one scores 0.

    The score is the smallest of four margins: the share of the board's markers seen, how far
    the reprojection error and the predicted uncertainty at the phantom are below their
    limits, and how far the ambiguity ratio is above its limit (full marks at three times the
    limit). It ranks samples for display and nothing is gated on it; the accuracy estimate is
    the sample's ``phantom_position_std_m``.
    """
    if observation.reason is not TrackingValidity.VALID:
        return 0.0
    error = observation.reprojection_error_px or 0.0
    ratio = math.inf if observation.ambiguity_ratio is None else observation.ambiguity_ratio
    std = observation.phantom_position_std_m or 0.0
    limit = policy.min_ambiguity_ratio
    margins = (
        observation.visible_marker_count / marker_total,
        1.0 - error / policy.max_reprojection_error_px,
        1.0 - std / policy.max_phantom_position_std_m,
        min((ratio - limit) / (2.0 * limit), 1.0),
    )
    return float(min(max(min(margins), 0.0), 1.0))


@dataclass(frozen=True)
class _TimedPose:
    time_ns: int
    pose: Matrix


class _MotionGate:
    """Decides whether a pose is consistent with the recent accepted ones."""

    def __init__(self, policy: MotionPolicy) -> None:
        self._policy = policy
        self._reference: _TimedPose | None = None
        self._run: list[_TimedPose] = []
        self._jump_gap_ns = 0
        self.restarted = False

    def _excess(self, a: _TimedPose, b: _TimedPose, gap_ns: int) -> str | None:
        """Return why ``a`` to ``b`` is too large a move for ``gap_ns``, or ``None``."""
        policy, dt = self._policy, ns_to_s(gap_ns)
        moved, turned = transform_delta(a.pose, b.pose)
        move_limit = policy.max_speed_m_s * dt + policy.position_margin_m
        turn_limit = policy.max_angular_speed_rad_s * dt + policy.angle_margin_rad
        if moved <= move_limit and turned <= turn_limit:
            return None
        return (
            f"The board moved {moved * 1e3:.1f} mm and turned {math.degrees(turned):.1f} degrees "
            f"in {dt * 1e3:.0f} ms; at most {move_limit * 1e3:.1f} mm and "
            f"{math.degrees(turn_limit):.1f} degrees are plausible."
        )

    def judge(self, new: _TimedPose) -> str | None:
        """Return ``None`` to accept ``new`` or the reason to reject it.

        A pose no newer than the last accepted one (a late or repeated frame) is compared
        with it but changes nothing. ``restarted`` tells whether this acceptance starts a new
        track, unconnected with the previous one.
        """
        self.restarted = False
        reference = self._reference
        if reference is not None and new.time_ns <= reference.time_ns:
            return self._excess(new, reference, reference.time_ns - new.time_ns)
        if reference is None:
            self._accept(new, restarted=True)
            return None
        gap = new.time_ns - reference.time_ns
        expired = ns_to_s(gap) > self._policy.reference_max_age_s
        if not self._run:
            excess = None if expired else self._excess(reference, new, gap)
            if excess is None:
                self._accept(new, restarted=expired)
                return None
            self._run, self._jump_gap_ns = [new], gap
            return excess
        # Reacquiring. The old track resumes only if the pose is where it could have been when
        # the jump was seen; otherwise the allowance would grow until any jump looked slow.
        if not expired and self._excess(reference, new, self._jump_gap_ns) is None:
            self._accept(new, restarted=False)
            return None
        last = self._run[-1]
        step = new.time_ns - last.time_ns
        if step <= 0:
            return "The frame is older than one already seen while re-acquiring after a jump."
        connected = ns_to_s(step) <= self._policy.reference_max_age_s
        if connected and self._excess(last, new, step) is None:
            self._run.append(new)
        else:
            self._run = [new]
        needed = self._policy.reacquire_frames
        if len(self._run) >= needed:
            self._accept(new, restarted=True)
            return None
        return (
            f"Re-acquiring after an implausible jump: {len(self._run)} of {needed} mutually "
            "consistent frames seen."
        )

    def _accept(self, new: _TimedPose, *, restarted: bool) -> None:
        self._reference, self._run = new, []
        self.restarted = restarted


class BoardTracker:
    """Turns camera frames into tracking samples, one sample per frame.

    Parameters
    ----------
    calibration, policy:
        What the camera and the board are, and the thresholds.
    filter_time_constant_s:
        Turns smoothing on. The raw pose is always in the sample as well, and every check
        uses the raw pose.
    clock, utc_clock:
        Raw monotonic time in nanoseconds and UTC text; replaceable for tests.
    """

    def __init__(
        self,
        calibration: TrackingCalibration,
        policy: TrackingPolicy | None = None,
        *,
        filter_time_constant_s: float | None = None,
        clock: Callable[[], int] = monotonic_ns,
        utc_clock: Callable[[], str] = utc_now_iso,
    ) -> None:
        self.calibration = calibration
        self.policy = policy or TrackingPolicy()
        self._detector = BoardDetector(calibration, self.policy.detection)
        self._gate = _MotionGate(self.policy.motion)
        self._filter = (
            None if filter_time_constant_s is None else PoseFilter(filter_time_constant_s)
        )
        self._clock = clock
        self._utc_clock = utc_clock
        self._sequence = 0
        self._newest_ns = -1

    def process(self, frame: CameraFrame) -> TrackingSample:
        """Process one frame. The frame's acquisition stamps are copied, never renewed."""
        if frame.image is None:
            observation = BoardObservation(
                TrackingValidity.DROPPED_FRAME, "The camera delivered no image for this frame."
            )
        else:
            observation = self._detector.observe(frame.image)
        return self._sample(frame, observation)

    def source_error(self, frame_time_ns: int, frame_utc: str, detail: str) -> TrackingSample:
        """Return the invalid sample that records a failure of the camera source."""
        frame = CameraFrame(None, None, frame_time_ns, frame_utc)
        return self._sample(frame, BoardObservation(TrackingValidity.SOURCE_ERROR, detail))

    def _sample(self, frame: CameraFrame, observation: BoardObservation) -> TrackingSample:
        pose = observation.T_camera_from_marker_board
        reason, detail = observation.reason, observation.detail
        std = observation.phantom_position_std_m
        filtered: Matrix | None = None
        newest = frame.acquisition_monotonic_ns > self._newest_ns
        if reason is TrackingValidity.VALID and pose is not None:
            problem = self._gate.judge(_TimedPose(frame.acquisition_monotonic_ns, pose))
            if problem is not None:
                reason, detail = TrackingValidity.INCONSISTENT_MOTION, problem
            elif self._filter is not None and newest:
                if self._gate.restarted:
                    self._filter.reset()
                filtered = self._filter.update(pose, frame.acquisition_monotonic_ns)
        self._newest_ns = max(self._newest_ns, frame.acquisition_monotonic_ns)
        valid = reason is TrackingValidity.VALID
        quality = (
            sample_quality(
                observation, len(self.calibration.board.marker_ids), self.policy.detection
            )
            if valid
            else 0.0
        )
        sample = TrackingSample(
            sequence=self._sequence,
            source_frame_index=frame.index,
            acquisition_utc=frame.acquisition_utc,
            acquisition_monotonic_ns=frame.acquisition_monotonic_ns,
            processing_utc=self._utc_clock(),
            processing_monotonic_ns=self._clock(),
            camera_calibration_id=self.calibration.camera.id,
            board_calibration_id=self.calibration.board.id,
            T_camera_from_marker_board_raw=None if pose is None else np.asarray(pose).tolist(),
            T_camera_from_marker_board_filtered=None if filtered is None else filtered.tolist(),
            valid=valid,
            validity_reason=reason,
            validity_detail=detail,
            quality=quality,
            reprojection_error_px=observation.reprojection_error_px,
            phantom_position_std_m=(
                None if std is None or not math.isfinite(std) else std  # unbounded: not a number
            ),
            visible_marker_count=observation.visible_marker_count,
        )
        self._sequence += 1
        return sample
