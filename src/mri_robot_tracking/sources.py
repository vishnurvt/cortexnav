"""Where camera frames come from.

A source hands out :class:`CameraFrame` objects. Each frame is stamped once, when it is
acquired, with a raw monotonic reading and the matching UTC time. Nothing downstream may
change those stamps, so a frame that waits in a queue or is processed again gets older.

``RecordedSequence`` and ``ReplaySource`` read an **observation** directory: images, frame
times and calibration ids. The true poses of a synthetic sequence are kept elsewhere and
nothing in this module knows about them.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any, Final, Literal, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import Field, StringConstraints, ValidationError, model_validator
from typing_extensions import Self

from mri_robot_core.clock import monotonic_ns, ns_to_s, s_to_ns
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import CoreModel, Identifier, PositiveFloat, Sha256Hex, format_utc
from mri_robot_tracking.calibration import (
    TrackingCalibration,
    calibration_fingerprint,
    read_json,
)

__all__ = [
    "SEQUENCE_FILE",
    "CameraFrame",
    "CameraSource",
    "CaptureSource",
    "ObservationManifest",
    "ObservedFrame",
    "RecordedSequence",
    "ReplaySource",
    "utc_of",
    "wait_until",
]

SEQUENCE_FILE: Final = "sequence.json"
"""Name of the manifest inside an observation directory."""

_POLL_S: Final = 0.005


@dataclass(frozen=True)
class CameraFrame:
    """One frame as acquired.

    ``index`` counts the source's frames, including any the source had to skip, so a gap in
    it is a lost frame. ``image`` is ``(H, W)`` grey or ``(H, W, 3)`` BGR, 8 bits, or ``None``
    when the camera reported a frame it could not deliver. ``acquisition_monotonic_ns`` is a
    reading of :func:`mri_robot_core.clock.monotonic_ns`; ``acquisition_utc`` is for display.
    """

    index: int | None
    image: NDArray[np.uint8] | None
    acquisition_monotonic_ns: int
    acquisition_utc: str


def utc_of(stamp_monotonic_ns: int) -> str:
    """Return the UTC time, for display, of a recent raw monotonic reading."""
    age = timedelta(seconds=ns_to_s(monotonic_ns() - stamp_monotonic_ns))
    return format_utc(datetime.now(timezone.utc) - age)


def wait_until(deadline_ns: int, stop: threading.Event) -> bool:
    """Wait for a raw monotonic deadline. Returns ``False`` at once when ``stop`` is set.

    The wait is cut into short slices and the raw clock is read again after each, because
    the operating system's sleep clock may run at another rate.
    """
    while not stop.is_set():
        remaining = ns_to_s(deadline_ns - monotonic_ns())
        if remaining <= 0.0:
            return True
        time.sleep(min(_POLL_S, remaining))
    return False


class CameraSource(Protocol):
    """A stream of camera frames, read by one thread."""

    @property
    def skipped_frames(self) -> int:
        """Frames the source itself could not produce in time."""
        ...

    def read(self, stop: threading.Event) -> CameraFrame | None:
        """Block until the next frame. ``None`` means the stream ended or ``stop`` was set.

        Raises ``CortexNavError`` when the source fails.
        """
        ...

    def close(self) -> None:
        """Release the source. Calling it twice is harmless."""
        ...


# --------------------------------------------------------------------------------------
# Recorded sequences
# --------------------------------------------------------------------------------------


class ObservedFrame(CoreModel):
    """One entry of a recorded sequence. ``file`` is ``None`` for a dropped frame."""

    index: int = Field(ge=0)
    acquisition_offset_ns: int = Field(ge=0)
    file: Annotated[str, StringConstraints(pattern=r"^frames/[A-Za-z0-9_]+\.png$")] | None
    sha256: Sha256Hex | None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if (self.file is None) != (self.sha256 is None):
            raise ValueError("a frame has both a file and its sha256, or neither")
        return self


class ObservationManifest(CoreModel):
    """``sequence.json``: what a camera recorded, without a word about the truth.

    ``acquisition_offset_ns`` of a frame counts from the start of the recording.
    """

    schema_version: Literal[1] = 1
    sequence_id: Identifier
    frame_rate_hz: PositiveFloat
    image_width_px: int = Field(gt=0)
    image_height_px: int = Field(gt=0)
    camera_calibration_id: Identifier
    board_calibration_id: Identifier
    calibration_sha256: Sha256Hex
    frames: tuple[ObservedFrame, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        for before, after in zip(self.frames, self.frames[1:], strict=False):
            if (
                after.index <= before.index
                or after.acquisition_offset_ns <= before.acquisition_offset_ns
            ):
                raise ValueError(
                    f"frame {after.index} does not come after frame {before.index} in index and "
                    "time"
                )
        return self


class RecordedSequence:
    """An observation directory on disk.

    Raises ``CortexNavError(ARTIFACT_CORRUPTED)`` for an unreadable manifest and
    ``CortexNavError(CALIBRATION_INVALID)`` when ``calibration`` is not the one the sequence
    was recorded with.
    """

    def __init__(self, directory: Path, calibration: TrackingCalibration) -> None:
        self.directory = Path(directory)
        path = self.directory / SEQUENCE_FILE
        data = read_json(path, what="image sequence", code=ErrorCode.ARTIFACT_CORRUPTED)
        try:
            self.manifest = ObservationManifest.model_validate(data)
        except ValidationError as exc:
            raise CortexNavError(
                ErrorCode.ARTIFACT_CORRUPTED,
                f"The image sequence {self.directory.name} has an invalid manifest: "
                f"{exc.errors()[0]['msg']}.",
                f"sequence:{self.directory.name}",
            ) from exc
        if self.manifest.calibration_sha256 != calibration_fingerprint(calibration):
            raise CortexNavError(
                ErrorCode.CALIBRATION_INVALID,
                f"Sequence {self.manifest.sequence_id} was recorded with another calibration "
                f"than {calibration.camera.id} and {calibration.board.id}.",
                f"sequence:{self.manifest.sequence_id}",
            )

    @property
    def period_ns(self) -> int:
        """Nominal time between frames in nanoseconds."""
        return s_to_ns(1.0 / self.manifest.frame_rate_hz)

    @property
    def span_ns(self) -> int:
        """Length of one pass through the sequence, including the last frame's period."""
        return self.manifest.frames[-1].acquisition_offset_ns + self.period_ns

    def load_image(self, frame: ObservedFrame) -> NDArray[np.uint8] | None:
        """Read one frame's image, or ``None`` for a dropped frame.

        Raises ``CortexNavError(ARTIFACT_MISSING)`` or ``CortexNavError(ARTIFACT_CORRUPTED)``.
        """
        if frame.file is None:
            return None
        affected = f"sequence:{self.manifest.sequence_id}/{frame.file}"
        try:
            data = (self.directory / frame.file).read_bytes()
        except OSError as exc:
            raise CortexNavError(
                ErrorCode.ARTIFACT_MISSING, f"Frame image {frame.file} is missing.", affected
            ) from exc
        if hashlib.sha256(data).hexdigest() != frame.sha256:
            raise CortexNavError(
                ErrorCode.ARTIFACT_CORRUPTED,
                f"Frame image {frame.file} does not match its recorded hash.",
                affected,
            )
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise CortexNavError(
                ErrorCode.ARTIFACT_CORRUPTED, f"{frame.file} is not a readable image.", affected
            )
        return np.asarray(image, dtype=np.uint8)

    def frames(self, start_monotonic_ns: int) -> Iterator[CameraFrame]:
        """Yield every frame without waiting, as if recording had begun at the given time.

        For evaluation. Choose a start at least :attr:`span_ns` in the past so that no frame
        lies in the future.
        """
        for frame in self.manifest.frames:
            stamp = start_monotonic_ns + frame.acquisition_offset_ns
            yield CameraFrame(frame.index, self.load_image(frame), stamp, utc_of(stamp))


class ReplaySource:
    """Replays a recorded sequence at its recorded cadence.

    Every frame has an absolute deadline on the raw monotonic clock and is stamped with that
    deadline, so replay neither drifts nor hides its own delays. When the reader falls more
    than a frame behind, the frames that are already superseded are skipped and counted. With
    ``loop=True`` the sequence starts over when it ends and frame indices keep rising.
    """

    def __init__(self, sequence: RecordedSequence, *, loop: bool = False) -> None:
        self._sequence = sequence
        self._loop = loop
        self._frames = sequence.manifest.frames
        self._position = 0
        self._start_ns: int | None = None
        self._skipped = 0

    @property
    def skipped_frames(self) -> int:
        """Frames skipped because their successor was already due."""
        return self._skipped

    def _scheduled(self, position: int) -> tuple[ObservedFrame, int] | None:
        """Return the frame at an ever-growing position and its deadline."""
        lap, within = divmod(position, len(self._frames))
        if lap > 0 and not self._loop:
            return None
        assert self._start_ns is not None
        frame = self._frames[within]
        return frame, (self._start_ns + lap * self._sequence.span_ns + frame.acquisition_offset_ns)

    def read(self, stop: threading.Event) -> CameraFrame | None:
        """Return the next frame at its deadline; see :class:`CameraSource`."""
        if self._start_ns is None:
            self._start_ns = monotonic_ns() + self._sequence.period_ns
        while not stop.is_set():
            current = self._scheduled(self._position)
            if current is None:
                return None
            following = self._scheduled(self._position + 1)
            if following is not None and following[1] <= monotonic_ns():
                self._position += 1
                self._skipped += 1
                continue
            frame, deadline = current
            image = self._sequence.load_image(frame)
            if not wait_until(deadline, stop):
                return None
            lap = self._position // len(self._frames)
            self._position += 1
            index = lap * (self._frames[-1].index + 1) + frame.index
            return CameraFrame(index, image, deadline, utc_of(deadline))
        return None

    def close(self) -> None:
        """Nothing to release."""


class CaptureSource:
    """A camera index, a video file or a stream URI, read through OpenCV.

    Frames are stamped when the grab returns, so the stamp includes the driver's own delay,
    which OpenCV does not report. This source is for trying real cameras; it is not
    reproducible and no accuracy statement is based on it.
    """

    def __init__(
        self,
        target: int | str,
        *,
        open_capture: Callable[..., Any] = cv2.VideoCapture,
    ) -> None:
        self._target = target
        self._is_file = isinstance(target, str) and Path(target).is_file()
        self._capture = open_capture(target)
        self._index = 0
        if not self._capture.isOpened():
            self._capture.release()
            raise CortexNavError(
                ErrorCode.TRACKING_UNAVAILABLE,
                f"The camera source {target!r} could not be opened.",
                "camera_source",
                action="Check the camera index or address and that no other program uses it.",
            )

    @property
    def skipped_frames(self) -> int:
        """Always zero: OpenCV does not report frames lost in the driver."""
        return 0

    def read(self, stop: threading.Event) -> CameraFrame | None:
        """Grab the next frame; ``None`` at the end of a video file."""
        if stop.is_set():
            return None
        grabbed = self._capture.grab()
        stamp = monotonic_ns()
        if not grabbed:
            if self._is_file:
                return None
            raise CortexNavError(
                ErrorCode.TRACKING_UNAVAILABLE,
                f"The camera source {self._target!r} stopped delivering frames.",
                "camera_source",
                action="Reconnect the camera and start tracking again.",
            )
        ok, image = self._capture.retrieve()
        index = self._index
        self._index += 1
        return CameraFrame(
            index, np.asarray(image, dtype=np.uint8) if ok else None, stamp, utc_of(stamp)
        )

    def close(self) -> None:
        """Release the capture device."""
        self._capture.release()
