"""The tracking process: one camera source and the board tracker, outside the service.

The camera loop has a deadline every frame. Run on a thread of the service it would share
the interpreter with every request handler, and a busy handler would make frames late. So
each tracking session runs this module in a process of its own, and the service only
receives finished samples.

The two processes exchange pickled tuples with a length prefix over the child's standard
input and output; nothing else is ever written to that output. The service sends:

* ``("config", WorkerConfig)`` once, first;
* ``("call", id, name, arguments)`` for ``simulate``, ``frame`` and ``markers``;
* ``("stop",)``.

The worker sends:

* ``("sample", TrackingSample)`` for every processed frame;
* ``("stats", RunnerStats)`` when the run starts and a few times a second after that;
* ``("reply", id, ok, value)`` for every call; ``value`` is the result or the error;
* ``("ended", Ended)`` once, last.

When the service's end of the channel closes, the service is gone and the worker ends by
itself, so a killed service leaves no tracking process behind.

Lengths are metres; ``T_A_from_B`` maps B into A. Acquisition stamps are on the raw
monotonic clock, which both processes read alike.
"""

from __future__ import annotations

import contextlib
import os
import pickle
import signal
import struct
import sys
import threading
import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Final

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from mri_robot_core.clock import s_to_ns
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import ErrorInfo, TrackingSample, Transform
from mri_robot_tracking.detector import BoardDetector
from mri_robot_tracking.manifest import TrackingManifest
from mri_robot_tracking.motion import LivePhantom
from mri_robot_tracking.renderer import ImageConditions, OccluderRegion
from mri_robot_tracking.runner import RunnerStats, TrackingRunner
from mri_robot_tracking.sources import (
    CameraFrame,
    CameraSource,
    RecordedSequence,
    ReplaySource,
    wait_until,
)
from mri_robot_tracking.synthetic import SyntheticScene, SyntheticSource
from mri_robot_tracking.tracker import BoardTracker

__all__ = [
    "SOURCE_REPLAY",
    "SOURCE_SYNTHETIC",
    "STATE_ENDED",
    "STATE_FAILED",
    "WORKER_COMMAND",
    "WORKER_ENVIRONMENT",
    "Channel",
    "Ended",
    "FrameMarkers",
    "LatestFrame",
    "SourceRequest",
    "WorkerConfig",
    "find_frame_markers",
    "main",
]

SOURCE_SYNTHETIC: Final = "synthetic"
SOURCE_REPLAY: Final = "replay"

STATE_ENDED: Final = "ended"
"""The source delivered its last frame by itself (a replay that is not looped)."""
STATE_FAILED: Final = "failed"

WORKER_COMMAND: Final = (
    "-c",
    "from mri_robot_service.live.tracking_worker import main; main()",
)
"""Interpreter arguments that run :func:`main`."""

WORKER_ENVIRONMENT: Final[Mapping[str, str]] = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}
"""Environment of the tracking process, on top of the service's own.

The numerical libraries are kept to one thread. Their thread pools make a frame faster on
an idle machine and much slower on a busy one, where the pool waits for cores; one thread
gives a frame time that changes little with the load, which is what a camera loop needs.
:func:`main` does the same for the image library.
"""

_HEADER: Final = struct.Struct(">I")
_ORPHAN_EXIT_S: Final = 2.0
_STATS_PERIOD_S: Final = 0.25


@dataclass(frozen=True)
class SourceRequest:
    """What a tracking session is started with.

    ``phantom_pose`` is ``T_base_link_from_phantom`` at the start of a synthetic session;
    ``None`` means the workcell's nominal placement. ``delivery_delay_s`` holds every frame
    back by that many seconds after its acquisition. ``sequence_directory`` is the resolved
    directory of a recorded sequence. ``sample_event_rate_hz`` bounds the sample events.
    """

    source: str
    seed: int = 0
    conditions: ImageConditions | None = None
    phantom_pose: Transform | None = None
    cover: OccluderRegion | None = None
    delivery_delay_s: float = 0.0
    sequence_directory: Path | None = None
    loop: bool = False
    sample_event_rate_hz: float = 2.0

    def describe(self) -> dict[str, JsonValue]:
        """The request as data, for the status document and for comparing two requests."""
        if self.source == SOURCE_REPLAY:
            return {
                "source": self.source,
                "sequence_directory": str(self.sequence_directory),
                "loop": self.loop,
                "sample_event_rate_hz": self.sample_event_rate_hz,
            }
        return {
            "source": self.source,
            "seed": self.seed,
            "conditions": (
                None if self.conditions is None else self.conditions.model_dump(mode="json")
            ),
            "phantom_pose": (
                None if self.phantom_pose is None else self.phantom_pose.model_dump(mode="json")
            ),
            "cover": None if self.cover is None else self.cover.model_dump(mode="json"),
            "delivery_delay_s": self.delivery_delay_s,
            "sample_event_rate_hz": self.sample_event_rate_hz,
        }


@dataclass(frozen=True)
class LatestFrame:
    """The newest camera image of a session: ``(H, W)`` or ``(H, W, 3)``, 8 bits."""

    index: int | None
    image: NDArray[np.uint8]
    acquisition_monotonic_ns: int
    acquisition_utc: str


@dataclass(frozen=True)
class FrameMarkers:
    """The board markers found in one camera image.

    ``corners_px`` maps a marker id to its four corners in pixels, in the order top-left,
    top-right, bottom-right, bottom-left on the marker.
    """

    frame: LatestFrame
    corners_px: Mapping[int, tuple[tuple[float, float], ...]]


@dataclass(frozen=True)
class WorkerConfig:
    """Everything the tracking process needs to run one session.

    ``start_pose`` is ``T_base_link_from_phantom`` of the synthetic phantom when the
    session starts, in metres; a replay does not use it.
    """

    manifest: TrackingManifest
    request: SourceRequest
    start_pose: Transform


@dataclass(frozen=True)
class Ended:
    """How a run ended: its state, the failure if any, its statistics and its last image."""

    state: str
    error: ErrorInfo | None
    stats: RunnerStats | None
    frame: LatestFrame | None


class Channel:
    """Pickled messages with a length prefix over two binary streams.

    Sending is safe from several threads. Receiving returns ``None`` when the other side
    has closed the stream.
    """

    def __init__(self, reader: IO[bytes], writer: IO[bytes]) -> None:
        self._reader = reader
        self._writer = writer
        self._send_lock = threading.Lock()

    def send(self, message: tuple[Any, ...]) -> None:
        """Send one message. Raises ``OSError`` when the other side is gone."""
        payload = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
        with self._send_lock:
            self._writer.write(_HEADER.pack(len(payload)))
            self._writer.write(payload)
            self._writer.flush()

    def receive(self) -> tuple[Any, ...] | None:
        """Wait for the next message; ``None`` at the end of the stream."""
        header = self._read_exactly(_HEADER.size)
        if header is None:
            return None
        payload = self._read_exactly(_HEADER.unpack(header)[0])
        if payload is None:
            return None
        message: tuple[Any, ...] = pickle.loads(payload)
        return message

    def _read_exactly(self, count: int) -> bytes | None:
        parts: list[bytes] = []
        while count > 0:
            try:
                part = self._reader.read(count)
            except (OSError, ValueError):
                return None
            if not part:
                return None
            parts.append(part)
            count -= len(part)
        return b"".join(parts)

    def close(self) -> None:
        """Close both streams; errors of an already broken stream are ignored."""
        for stream in (self._writer, self._reader):
            with contextlib.suppress(OSError):
                stream.close()


def find_frame_markers(detector: BoardDetector, frame: LatestFrame) -> FrameMarkers:
    """Detect the board's markers in one camera image."""
    found = detector.find_markers(frame.image)
    return FrameMarkers(
        frame=frame,
        corners_px={
            marker: tuple((float(u), float(v)) for u, v in quad)
            for marker, quad in sorted(found.items())
        },
    )


class _Tap:
    """A camera source that remembers its newest image and can hold frames back.

    ``delay_s`` may be changed while the source is read. A frame keeps its acquisition
    stamp, so a delayed frame arrives old.
    """

    def __init__(self, inner: CameraSource, delay_s: float) -> None:
        self._inner = inner
        self._lock = threading.Lock()
        self._latest: LatestFrame | None = None
        self.delay_s = delay_s

    @property
    def skipped_frames(self) -> int:
        return self._inner.skipped_frames

    @property
    def latest(self) -> LatestFrame | None:
        with self._lock:
            return self._latest

    def read(self, stop: threading.Event) -> CameraFrame | None:
        frame = self._inner.read(stop)
        if frame is None:
            return None
        delay_s = self.delay_s
        if delay_s > 0.0 and not wait_until(
            frame.acquisition_monotonic_ns + s_to_ns(delay_s), stop
        ):
            return None
        if frame.image is not None:
            with self._lock:
                self._latest = LatestFrame(
                    frame.index, frame.image, frame.acquisition_monotonic_ns, frame.acquisition_utc
                )
        return frame

    def close(self) -> None:
        self._inner.close()


class _Worker:
    """One session's camera source, tracker and simulation controls."""

    def __init__(self, channel: Channel, config: WorkerConfig) -> None:
        self._channel = channel
        calibration = config.manifest.calibration
        self._phantom: LivePhantom | None = None
        self._scene: SyntheticScene | None = None
        self._tap = _Tap(self._build_source(config), config.request.delivery_delay_s)
        self._runner = TrackingRunner(
            self._tap, BoardTracker(calibration, config.manifest.policy), self._on_sample
        )
        self._detector = BoardDetector(calibration, config.manifest.policy.detection)
        self._markers: FrameMarkers | None = None
        self._service_gone = threading.Event()

    def _build_source(self, config: WorkerConfig) -> CameraSource:
        request = config.request
        if request.source == SOURCE_REPLAY:
            assert request.sequence_directory is not None, "a replay names its directory"
            sequence = RecordedSequence(request.sequence_directory, config.manifest.calibration)
            return ReplaySource(sequence, loop=request.loop)
        self._phantom = LivePhantom(config.start_pose.as_array())
        self._scene = SyntheticScene(
            config.manifest, self._phantom, seed=request.seed, conditions=request.conditions
        )
        self._scene.set_cover(request.cover)
        return SyntheticSource(self._scene)

    def _on_sample(self, sample: TrackingSample) -> None:
        self._channel.send(("sample", sample))

    # ------------------------------------------------------------------ the run

    def run(self) -> None:
        """Process frames until the source ends, a stop arrives or the service is gone."""
        for target in (self._commands, self._report_stats):
            threading.Thread(target=target, name=target.__name__, daemon=True).start()
        state, error = STATE_ENDED, None
        try:
            self._runner.run()
        except CortexNavError as exc:
            state, error = STATE_FAILED, ErrorInfo.from_error(exc)
        except OSError:
            return  # the channel broke: nobody is left to report to
        except Exception as exc:  # the service must learn that the run ended, whatever failed
            state, error = STATE_FAILED, _internal_failure(exc)
        if self._service_gone.is_set():
            return
        with contextlib.suppress(OSError):  # the service may go away while the run ends
            self._channel.send(
                ("ended", Ended(state, error, self._runner.stats(), self._tap.latest))
            )

    def _report_stats(self) -> None:
        """Send the run's statistics now and then, so that nobody has to ask for them."""
        with contextlib.suppress(OSError):
            while True:
                self._channel.send(("stats", self._runner.stats()))
                if self._service_gone.wait(_STATS_PERIOD_S):
                    return

    def _commands(self) -> None:
        while True:
            message = self._channel.receive()
            if message is None:
                # The service closed its end or died: stop, and do not outlive it.
                self._service_gone.set()
                self._runner.stop()
                last_resort = threading.Timer(_ORPHAN_EXIT_S, os._exit, args=(1,))
                last_resort.daemon = True
                last_resort.start()
                return
            if message[0] == "stop":
                self._runner.stop()
            elif message[0] == "call":
                self._answer(*message[1:])

    def _answer(self, call_id: int, name: str, arguments: Mapping[str, Any]) -> None:
        try:
            value: Any = getattr(self, f"_call_{name}")(**arguments)
            ok = True
        except CortexNavError as exc:
            ok, value = False, exc
        except Exception as exc:  # a failed call must not end the command thread
            ok, value = False, _internal_failure(exc).to_error()
        self._channel.send(("reply", call_id, ok, value))

    # ------------------------------------------------------------------ calls

    def _call_frame(self) -> LatestFrame | None:
        return self._tap.latest

    def _call_markers(self) -> FrameMarkers | None:
        frame = self._tap.latest
        if frame is None:
            return None
        cached = self._markers
        if cached is None or cached.frame is not frame:
            cached = self._markers = find_frame_markers(self._detector, frame)
        return cached

    def _call_simulate(
        self,
        *,
        phantom_pose: Transform | None,
        duration_s: float,
        change_cover: bool,
        cover: OccluderRegion | None,
        delivery_delay_s: float | None,
    ) -> None:
        phantom, scene = self._phantom, self._scene
        if phantom is None or scene is None:
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                "This tracking session replays a recording; it has no simulation controls.",
                "tracking.simulation",
            )
        if phantom_pose is not None:
            phantom.move_to(phantom_pose.as_array(), duration_s=duration_s)
        if change_cover:
            scene.set_cover(cover)
        if delivery_delay_s is not None:
            self._tap.delay_s = delivery_delay_s


def _internal_failure(exc: Exception) -> ErrorInfo:
    return ErrorInfo.from_error(
        CortexNavError(
            ErrorCode.TRACKING_UNAVAILABLE,
            f"Tracking stopped on an internal failure: {type(exc).__name__}: {exc}",
            "tracking",
        )
    )


def main() -> None:
    """Run one tracking session in this process; the service is on standard input and output.

    The process leaves through ``os._exit``: a thread of it is still waiting for the
    service's next message on standard input, and an interpreter that shuts down in the
    ordinary way would wait for that thread's hold on the stream.
    """
    # The service decides when this process ends; an interrupt typed at its terminal
    # reaches both and must not end the camera before the service has stopped the robot.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    cv2.setNumThreads(1)  # see WORKER_ENVIRONMENT
    reader = sys.stdin.buffer
    # Keep the message stream private: anything printed from here on goes to standard error.
    writer = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    channel = Channel(reader, writer)
    code = 0
    try:
        first = channel.receive()
        if first is not None and first[0] == "config":
            _run_session(channel, first[1])
    except Exception:  # reported on standard error; the service sees the exit code
        traceback.print_exc()
        code = 1
    with contextlib.suppress(OSError, ValueError):
        writer.flush()
    sys.stderr.flush()
    os._exit(code)


def _run_session(channel: Channel, config: WorkerConfig) -> None:
    try:
        worker = _Worker(channel, config)
    except CortexNavError as exc:
        channel.send(("ended", Ended(STATE_FAILED, ErrorInfo.from_error(exc), None, None)))
        return
    worker.run()
