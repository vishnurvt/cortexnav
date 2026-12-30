"""Runs a camera source through the tracker until told to stop.

Two threads and one slot. A reader thread takes frames from the source and puts each in a
slot that holds a single frame. The calling thread takes the frame out, processes it and
passes the sample on. A frame still in the slot when the next arrives is discarded and
counted: processing always works on the newest image, and no backlog can build up.
"""

from __future__ import annotations

import threading
from collections import Counter, deque
from collections.abc import Callable
from typing import Final

import numpy as np

from mri_robot_core.clock import monotonic_ns, ns_to_s
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import CoreModel, TrackingSample, TrackingValidity
from mri_robot_tracking.sources import CameraFrame, CameraSource, utc_of
from mri_robot_tracking.tracker import BoardTracker

__all__ = ["RunnerStats", "TrackingRunner"]

_LATENCY_WINDOW: Final = 2048
_READER_JOIN_S: Final = 2.0
_WAKE_S: Final = 0.05


class RunnerStats(CoreModel):
    """What a run did.

    ``latency_*`` is from a frame's acquisition stamp to its finished sample, over the last
    2048 frames that had an image. ``processed_rate_hz`` is the mean rate of processed
    frames by acquisition time, and ``accepted_rate_hz`` the accepted share of it.
    ``overload_dropped`` frames were superseded before processing; ``source_skipped`` never
    left the source.
    """

    received: int
    processed: int
    accepted: int
    overload_dropped: int
    source_skipped: int
    rejected_by_reason: dict[str, int]
    latency_samples: int
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    latency_max_ms: float | None
    processed_rate_hz: float | None
    accepted_rate_hz: float | None


class TrackingRunner:
    """Delivers one sample per processed frame to ``on_sample``, on the calling thread.

    ``run`` blocks; call :meth:`stop` from another thread or a signal handler, or from
    ``on_sample`` itself. The runner can be used once.
    """

    def __init__(
        self,
        source: CameraSource,
        tracker: BoardTracker,
        on_sample: Callable[[TrackingSample], None],
    ) -> None:
        self._source = source
        self._tracker = tracker
        self._on_sample = on_sample
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._slot: CameraFrame | None = None
        self._ended = False
        self._failure: Exception | None = None
        self._received = 0
        self._dropped = 0
        self._started = False
        self._processed = 0
        self._accepted = 0
        self._reasons: Counter[str] = Counter()
        self._latencies_ns: deque[int] = deque(maxlen=_LATENCY_WINDOW)
        self._first_ns: int | None = None
        self._last_ns: int | None = None

    def stop(self) -> None:
        """Ask the run to end. Returns at once; safe from a signal handler."""
        self._stop.set()

    def run(self) -> RunnerStats:
        """Process frames until the source ends or :meth:`stop` is called.

        When the source fails, a sample with reason ``SOURCE_ERROR`` is delivered and the
        failure is raised as ``CortexNavError``. The source is closed at the end, except when
        its driver is still blocked in a read after two seconds; closing it then is not safe
        and the process exit releases it.
        """
        if self._started:
            raise RuntimeError("A TrackingRunner can only be run once.")
        self._started = True
        reader = threading.Thread(target=self._read_loop, name="camera-reader", daemon=True)
        reader.start()
        try:
            while not self._stop.is_set():
                frame, ended = self._take()
                if frame is not None:
                    self._handle(frame)
                elif ended:
                    break
                else:
                    self._ready.wait(_WAKE_S)
            if self._failure is not None and not self._stop.is_set():
                self._report_failure(self._failure)
        finally:
            self._stop.set()
            reader.join(_READER_JOIN_S)
            if not reader.is_alive():
                self._source.close()
        return self.stats()

    def stats(self) -> RunnerStats:
        """Return the counts and timings so far; callable from any thread."""
        with self._lock:
            latencies = np.array(self._latencies_ns, dtype=np.float64) / 1e6
            elapsed = (
                0.0
                if self._first_ns is None or self._last_ns is None
                else ns_to_s(self._last_ns - self._first_ns)
            )
            has_latency = latencies.size > 0
            rate = (self._processed - 1) / elapsed if elapsed > 0.0 else None
            return RunnerStats(
                received=self._received,
                processed=self._processed,
                accepted=self._accepted,
                overload_dropped=self._dropped,
                source_skipped=self._source.skipped_frames,
                rejected_by_reason=dict(sorted(self._reasons.items())),
                latency_samples=int(latencies.size),
                latency_p50_ms=float(np.percentile(latencies, 50)) if has_latency else None,
                latency_p95_ms=float(np.percentile(latencies, 95)) if has_latency else None,
                latency_max_ms=float(latencies.max()) if has_latency else None,
                processed_rate_hz=rate,
                accepted_rate_hz=(
                    None if rate is None else rate * self._accepted / self._processed
                ),
            )

    # ------------------------------------------------------------------- internals

    def _read_loop(self) -> None:
        try:
            while not self._stop.is_set():
                frame = self._source.read(self._stop)
                if frame is None:
                    break
                with self._lock:
                    self._received += 1
                    if self._slot is not None:
                        self._dropped += 1
                    self._slot = frame
                self._ready.set()
        except Exception as exc:  # handed to the processing thread, which reports it
            self._failure = exc
        with self._lock:
            self._ended = True
        self._ready.set()

    def _take(self) -> tuple[CameraFrame | None, bool]:
        with self._lock:
            frame, self._slot = self._slot, None
            self._ready.clear()
            return frame, self._ended

    def _handle(self, frame: CameraFrame) -> None:
        sample = self._tracker.process(frame)
        with self._lock:
            self._processed += 1
            if sample.valid:
                self._accepted += 1
            else:
                self._reasons[sample.validity_reason.value] += 1
            if frame.image is not None:
                self._latencies_ns.append(
                    sample.processing_monotonic_ns - sample.acquisition_monotonic_ns
                )
            if self._first_ns is None:
                self._first_ns = sample.acquisition_monotonic_ns
            self._last_ns = sample.acquisition_monotonic_ns
        self._on_sample(sample)

    def _report_failure(self, failure: Exception) -> None:
        detail = failure.message if isinstance(failure, CortexNavError) else str(failure)
        now = monotonic_ns()
        self._on_sample(self._tracker.source_error(now, utc_of(now), detail))
        with self._lock:
            self._reasons[TrackingValidity.SOURCE_ERROR.value] += 1
        if isinstance(failure, CortexNavError):
            raise failure
        raise CortexNavError(
            ErrorCode.TRACKING_UNAVAILABLE,
            f"The camera source failed: {detail or type(failure).__name__}.",
            "camera_source",
        ) from failure
