"""Camera tracking sessions of the running service.

One :class:`TrackingSession` per project runs a camera source and the board tracker in a
process of its own (:mod:`mri_robot_service.live.tracking_worker`); no frame is ever read
or processed in a request handler, and a busy handler cannot make a frame late. The
session receives the finished samples, keeps the newest ones and publishes samples and
state changes as project events at a bounded rate. The tracking process reports the run's
statistics a few times a second; the newest camera image and its markers are asked from it
when a request needs them.

Two sources exist: ``synthetic`` renders the calibrated marker board on a phantom that can
be moved while the camera runs, and ``replay`` plays a recorded image sequence at its
recorded cadence. Only the synthetic source accepts simulation controls.

Every age is measured on :func:`mri_robot_core.clock.monotonic_ns`. Lengths are metres and
``T_A_from_B`` maps B into A.
"""

from __future__ import annotations

import contextlib
import itertools
import os
import queue
import subprocess
import sys
import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final

from pydantic import JsonValue

from mri_robot_core.clock import monotonic_ns, ns_to_s, s_to_ns, sleep_until_ns, utc_now_iso
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import (
    FRAME_BASE_LINK,
    FRAME_PHANTOM,
    ErrorInfo,
    TrackingSample,
    Transform,
)
from mri_robot_core.navigation import TrackingAssessment
from mri_robot_service.live.cell import Cell
from mri_robot_service.live.inputs import TrackingTriple
from mri_robot_service.live.tracking_worker import (
    SOURCE_REPLAY,
    SOURCE_SYNTHETIC,
    STATE_ENDED,
    STATE_FAILED,
    WORKER_COMMAND,
    WORKER_ENVIRONMENT,
    Channel,
    Ended,
    FrameMarkers,
    LatestFrame,
    SourceRequest,
    WorkerConfig,
    find_frame_markers,
)
from mri_robot_service.logging_setup import get_logger
from mri_robot_tracking.calibration import base_link_from_phantom
from mri_robot_tracking.detector import BoardDetector
from mri_robot_tracking.renderer import OccluderRegion
from mri_robot_tracking.runner import RunnerStats
from mri_robot_tracking.sources import RecordedSequence
from mri_robot_tracking.state import TrackingState

__all__ = [
    "MAX_SAMPLE_EVENT_RATE_HZ",
    "SOURCE_REPLAY",
    "SOURCE_SYNTHETIC",
    "STATE_ENDED",
    "STATE_FAILED",
    "STATE_RUNNING",
    "STATE_STOPPED",
    "STOP_TIMEOUT_S",
    "FrameMarkers",
    "LatestFrame",
    "SourceRequest",
    "TrackingManager",
    "TrackingSession",
]

STATE_RUNNING: Final = "running"
STATE_STOPPED: Final = "stopped"

MAX_SAMPLE_EVENT_RATE_HZ: Final = 10.0
"""Upper limit of the rate at which samples are published as events."""

STOP_TIMEOUT_S: Final = 5.0
"""How long a session's tracking process gets to end after a stop request, in seconds.
After that it is terminated."""

_STATE_EVENT_MIN_INTERVAL_S: Final = 0.1
_WATCH_INTERVAL_S: Final = 0.05
_CALL_TIMEOUT_S: Final = 5.0
_TERMINATE_WAIT_S: Final = 2.0

_log = get_logger("tracking")

Publish = Callable[[str, str, Mapping[str, JsonValue]], None]
"""Publishes one project event: project id, event type, payload."""


@dataclass
class _Simulation:
    """What the simulation controls of a synthetic session were last set to."""

    commanded_pose: Transform
    cover: OccluderRegion | None
    delivery_delay_s: float


@dataclass(frozen=True)
class _Announced:
    usable: bool
    code: str | None
    validity_reason: str | None


@dataclass
class _Counters:
    samples: int = 0
    accepted: int = 0
    last_sample_event_ns: int | None = None
    last_state_event_ns: int | None = None
    announced: _Announced | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


def _nominal_pose(cell: Cell) -> Transform:
    return cell.workcell.nominal_phantom_pose()


def _require_phantom_pose(pose: Transform) -> Transform:
    if (pose.parent_frame, pose.child_frame) != (FRAME_BASE_LINK, FRAME_PHANTOM):
        raise CortexNavError(
            ErrorCode.FRAME_MISMATCH,
            f"The phantom pose must be T_{FRAME_BASE_LINK}_from_{FRAME_PHANTOM}; got {pose.name}.",
            "phantom_pose",
            action="Send the pose of the phantom frame expressed in base_link, in metres.",
        )
    return pose


def _process_lost(detail: str) -> CortexNavError:
    return CortexNavError(
        ErrorCode.TRACKING_UNAVAILABLE,
        f"The tracking process {detail}.",
        "tracking",
        action="Start tracking again.",
    )


class TrackingSession:
    """One run of a camera source and the tracker for one project, in its own process.

    Building the session checks the request against the calibration: a recorded sequence
    made with another calibration is refused with ``CALIBRATION_INVALID``, an unreadable
    one with ``ARTIFACT_CORRUPTED``. The session can be started once.
    """

    def __init__(
        self,
        project_id: str,
        cell: Cell,
        request: SourceRequest,
        publish: Publish,
        *,
        setup_revision: int,
    ) -> None:
        self.project_id = project_id
        self.session_id = f"trk_{uuid.uuid4().hex[:12]}"
        self.request = request
        self.cell = cell
        self.setup_revision = setup_revision
        self.started_utc = utc_now_iso()
        self.started_monotonic_ns = monotonic_ns()
        self._publish = publish
        self._calibration = cell.tracking.calibration
        self._max_age_s = cell.workcell.thresholds.policy.max_tracking_age_s
        self._state = TrackingState(self._calibration, max_age_s=self._max_age_s)
        self._simulation: _Simulation | None = None
        self._config = self._checked_config()
        self._detector = BoardDetector(self._calibration, cell.tracking.policy.detection)
        self._lock = threading.Lock()
        self._counters = _Counters()
        self._process: subprocess.Popen[bytes] | None = None
        self._channel: Channel | None = None
        self._calls = itertools.count(1)
        self._pending: dict[int, queue.SimpleQueue[tuple[bool, Any]]] = {}
        self._reader = threading.Thread(
            target=self._read, name=f"tracking-{project_id}", daemon=True
        )
        self._run_state = STATE_RUNNING
        self._stop_reason: str | None = None
        self._error: ErrorInfo | None = None
        self._stats: RunnerStats | None = None
        self._final_frame: LatestFrame | None = None
        self._final_markers: FrameMarkers | None = None
        self._stopped_utc: str | None = None

    # ------------------------------------------------------------------ construction

    def _checked_config(self) -> WorkerConfig:
        """Check the request here, so that a bad one is refused before anything starts."""
        request = self.request
        pose = _nominal_pose(self.cell)
        if request.source == SOURCE_REPLAY:
            assert request.sequence_directory is not None, "a replay names its directory"
            RecordedSequence(request.sequence_directory, self._calibration)
        else:
            pose = _require_phantom_pose(request.phantom_pose or pose)
            self._simulation = _Simulation(pose, request.cover, request.delivery_delay_s)
        return WorkerConfig(manifest=self.cell.tracking, request=request, start_pose=pose)

    # ------------------------------------------------------------------ running

    @property
    def worker_pid(self) -> int | None:
        """Process id of the session's tracking process; ``None`` before the start."""
        process = self._process
        return None if process is None else process.pid

    def start(self) -> None:
        """Start the tracking process and announce the session."""
        process = subprocess.Popen(
            [sys.executable, *WORKER_COMMAND],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env={**os.environ, **WORKER_ENVIRONMENT},
        )
        assert process.stdin is not None, "the tracking process is started with pipes"
        assert process.stdout is not None, "the tracking process is started with pipes"
        self._process = process
        self._channel = Channel(process.stdout, process.stdin)
        self._send(("config", self._config))
        self._reader.start()
        self._publish(
            self.project_id,
            "tracking.started",
            {
                "session_id": self.session_id,
                "source": self.request.describe(),
                "camera_calibration_id": self._calibration.camera.id,
                "board_calibration_id": self._calibration.board.id,
                "calibration_sha256": self.cell.tracking.calibration_sha256,
            },
        )

    def _send(self, message: tuple[Any, ...]) -> bool:
        """Send a message to the tracking process; false when it is gone."""
        channel = self._channel
        if channel is None:
            return False
        try:
            channel.send(message)
        except (OSError, ValueError):
            return False
        return True

    def _read(self) -> None:
        """Receive what the tracking process sends until it ends."""
        channel = self._channel
        assert channel is not None, "the reader starts after the process"
        ended: Ended | None = None
        while ended is None:
            try:
                message = channel.receive()
            except Exception:  # an unreadable message ends the session like a lost process
                _log.exception("tracking message unreadable", extra={"project": self.project_id})
                message = None
            if message is None:
                break
            if message[0] == "sample":
                self._on_sample(message[1])
            elif message[0] == "stats":
                with self._lock:
                    self._stats = message[1]
            elif message[0] == "reply":
                waiting = self._pending.get(message[1])
                if waiting is not None:
                    waiting.put((message[2], message[3]))
            elif message[0] == "ended":
                ended = message[1]
        self._finish(ended)

    def _finish(self, ended: Ended | None) -> None:
        exit_code = self._reap()
        with self._lock:
            requested = self._stop_reason is not None
        outcome, error = STATE_ENDED, None
        if ended is not None:
            outcome, error = ended.state, ended.error
        elif not requested:
            outcome = STATE_FAILED
            error = ErrorInfo.from_error(
                _process_lost(f"ended unexpectedly with exit code {exit_code}")
            )
        counters = self._counters
        with counters.lock:
            processed, accepted = counters.samples, counters.accepted
        with self._lock:
            if self._stop_reason is not None and error is None:
                outcome = STATE_STOPPED
            elif self._stop_reason is None and error is None:
                self._stop_reason = "source_ended"
            elif self._stop_reason is None:
                self._stop_reason = "source_error"
            self._run_state = outcome
            if ended is not None:
                self._final_frame = ended.frame
                self._stats = ended.stats or self._stats
            self._error = self._error or error
            self._stopped_utc = utc_now_iso()
            reason, final_error = self._stop_reason, self._error
            pending = list(self._pending.values())
        for waiting in pending:
            waiting.put((False, _process_lost("has ended")))
        self._publish(
            self.project_id,
            "tracking.stopped",
            {
                "session_id": self.session_id,
                "state": outcome,
                "reason": reason,
                "error": None if final_error is None else final_error.model_dump(mode="json"),
                "processed": processed,
                "accepted": accepted,
            },
        )

    def _reap(self) -> int | None:
        """Wait for the tracking process to exit, by force if it does not; returns its code."""
        process, channel = self._process, self._channel
        assert process is not None, "the reader starts after the process"
        assert channel is not None, "the reader starts after the process"
        if process.stdin is not None:
            with contextlib.suppress(OSError):
                process.stdin.close()  # tells the process that nothing more will be asked
        try:
            process.wait(_TERMINATE_WAIT_S)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        channel.close()
        return process.returncode

    def stop(self, reason: str, error: ErrorInfo | None = None) -> None:
        """Stop the session and wait for its process. Safe to call more than once.

        The tracking process gets :data:`STOP_TIMEOUT_S` to end by itself and is terminated
        after that.
        """
        with self._lock:
            if self._stop_reason is None:
                self._stop_reason = reason
                self._error = error
        self._send(("stop",))
        if not self._reader.is_alive() or threading.current_thread() is self._reader:
            return
        self._reader.join(STOP_TIMEOUT_S)
        process = self._process
        if self._reader.is_alive() and process is not None:
            _log.warning("tracking process terminated", extra={"project_id": self.project_id})
            process.terminate()
            self._reader.join(2.0 * _TERMINATE_WAIT_S)

    @property
    def run_state(self) -> str:
        """``running``, ``ended``, ``stopped`` or ``failed``."""
        with self._lock:
            return self._run_state

    @property
    def is_running(self) -> bool:
        """True while the tracking process works."""
        return self.run_state == STATE_RUNNING

    @property
    def stop_reason(self) -> str | None:
        """Why the session is not running, or ``None`` while it is."""
        with self._lock:
            return self._stop_reason if self._run_state != STATE_RUNNING else None

    @property
    def stopped_utc(self) -> str | None:
        """When the session stopped, for display."""
        with self._lock:
            return self._stopped_utc

    @property
    def error(self) -> ErrorInfo | None:
        """The structured error of a failed or forcibly stopped session."""
        with self._lock:
            return self._error

    # ------------------------------------------------------------------ asking the process

    def _call(self, name: str, **arguments: Any) -> Any:
        """Ask the tracking process for something and wait for its answer.

        Raises ``CortexNavError``: what the process reports, or ``TRACKING_UNAVAILABLE``
        when it has ended or does not answer.
        """
        call_id = next(self._calls)
        waiting: queue.SimpleQueue[tuple[bool, Any]] = queue.SimpleQueue()
        with self._lock:
            running = self._run_state == STATE_RUNNING
            if running:
                self._pending[call_id] = waiting
        if not running or not self._send(("call", call_id, name, arguments)):
            self._pending.pop(call_id, None)
            raise _process_lost("is not running")
        try:
            ok, value = waiting.get(timeout=_CALL_TIMEOUT_S)
        except queue.Empty:
            raise _process_lost(f"did not answer within {_CALL_TIMEOUT_S:g} s") from None
        finally:
            self._pending.pop(call_id, None)
        if not ok:
            assert isinstance(value, CortexNavError), "a failed call carries its error"
            raise value
        return value

    # ------------------------------------------------------------------ samples

    def _on_sample(self, sample: TrackingSample) -> None:
        self._state.update(sample)
        counters = self._counters
        now = monotonic_ns()
        with counters.lock:
            counters.samples += 1
            counters.accepted += int(sample.valid)
            period_ns = s_to_ns(1.0 / self.request.sample_event_rate_hz)
            last = counters.last_sample_event_ns
            due = last is None or now - last >= period_ns
            if due:
                counters.last_sample_event_ns = now
        if due:
            self._publish(self.project_id, "tracking.sample", self._sample_payload(sample, now))

    def _sample_payload(self, sample: TrackingSample, now_ns: int) -> dict[str, JsonValue]:
        payload: dict[str, JsonValue] = {
            "session_id": self.session_id,
            "sequence": sample.sequence,
            "source_frame_index": sample.source_frame_index,
            "valid": sample.valid,
            "validity_reason": sample.validity_reason.value,
            "age_s": sample.age_s(now_ns),
            "acquisition_monotonic_ns": sample.acquisition_monotonic_ns,
            "quality": sample.quality,
            "reprojection_error_px": sample.reprojection_error_px,
            "phantom_position_std_m": sample.phantom_position_std_m,
            "visible_marker_count": sample.visible_marker_count,
            "T_base_link_from_phantom": None,
        }
        if sample.valid:
            pose = base_link_from_phantom(sample, self._calibration).to_transform(
                id="T_base_link_from_phantom"
            )
            payload["T_base_link_from_phantom"] = pose.model_dump(mode="json")
        return payload

    def triple(self) -> TrackingTriple:
        """The newest, newest accepted and newest rejecting samples."""
        return TrackingTriple(
            latest=self._state.latest,
            accepted=self._state.latest_accepted,
            rejected=self._state.latest_rejected,
        )

    def assess(self, now_monotonic_ns: int | None = None) -> TrackingAssessment:
        """Whether tracking is usable at the given raw monotonic time, by default now."""
        return self._state.status(now_monotonic_ns)

    def phantom_pose(self, sample: TrackingSample) -> Transform:
        """``T_base_link_from_phantom`` of a sample that carries a pose, in metres."""
        return base_link_from_phantom(sample, self._calibration).to_transform(
            id="T_base_link_from_phantom"
        )

    def stats(self) -> RunnerStats | None:
        """Counts, rates and latency of the run, as the tracking process last reported them.

        The process reports them a few times a second and once more when the run ends.
        ``None`` before the first report.
        """
        with self._lock:
            return self._stats

    def watch(self, now_ns: int) -> None:
        """Publish a state change when the usability of tracking changed since the last one."""
        assessment = self.assess(now_ns)
        sample = assessment.sample
        reason = assessment.reason
        seen = _Announced(
            usable=assessment.usable,
            code=None if reason is None else reason.code.value,
            validity_reason=(
                None
                if reason is None or not isinstance(reason.details.get("validity_reason"), str)
                else str(reason.details["validity_reason"])
            ),
        )
        counters = self._counters
        with counters.lock:
            last = counters.last_state_event_ns
            if seen == counters.announced:
                return
            if last is not None and ns_to_s(now_ns - last) < _STATE_EVENT_MIN_INTERVAL_S:
                return  # announced on a later tick, so a flapping source cannot flood
            counters.announced, counters.last_state_event_ns = seen, now_ns
        self._publish(
            self.project_id,
            "tracking.state_changed",
            {
                "session_id": self.session_id,
                "usable": seen.usable,
                "code": seen.code,
                "validity_reason": seen.validity_reason,
                "message": None if reason is None else reason.message,
                "age_s": assessment.age_s,
                "sequence": None if sample is None else sample.sequence,
            },
        )

    # ------------------------------------------------------------------ the image

    def latest_frame(self) -> LatestFrame | None:
        """The newest camera image, or ``None`` before the first one."""
        if self.is_running:
            try:
                frame: LatestFrame | None = self._call("frame")
                return frame
            except CortexNavError:
                if self.is_running:
                    raise
        with self._lock:
            return self._final_frame

    def frame_markers(self) -> FrameMarkers | None:
        """The board markers in the newest camera image; detected once per image."""
        if self.is_running:
            try:
                markers: FrameMarkers | None = self._call("markers")
                return markers
            except CortexNavError:
                if self.is_running:
                    raise
        with self._lock:
            frame, cached = self._final_frame, self._final_markers
        if frame is None or cached is not None:
            return cached
        markers = find_frame_markers(self._detector, frame)
        with self._lock:
            self._final_markers = markers
        return markers

    # ------------------------------------------------------------------ simulation

    @property
    def simulation(self) -> dict[str, JsonValue] | None:
        """State of the simulation controls; ``None`` for a source that has none."""
        simulation = self._simulation
        if simulation is None:
            return None
        cover = simulation.cover
        return {
            "commanded_phantom_pose": simulation.commanded_pose.model_dump(mode="json"),
            "cover": None if cover is None else cover.model_dump(mode="json"),
            "delivery_delay_s": simulation.delivery_delay_s,
        }

    def simulate(
        self,
        *,
        phantom_pose: Transform | None,
        duration_s: float,
        cover: OccluderRegion | None,
        clear_cover: bool,
        delivery_delay_s: float | None,
    ) -> None:
        """Change the simulated world of a running synthetic session.

        ``phantom_pose`` moves the phantom to ``T_base_link_from_phantom`` over
        ``duration_s`` seconds (zero means at once). ``cover`` hides part of the marker
        plate and ``clear_cover`` uncovers it. ``delivery_delay_s`` holds frames back.

        Raises ``CortexNavError(INVALID_STATE)`` for a source that is not synthetic or a
        session that is not running, ``FRAME_MISMATCH`` for a pose in other frames and
        ``TRACKING_UNAVAILABLE`` when the tracking process does not answer.
        """
        simulation = self._simulation
        if simulation is None:
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"Simulation controls exist only for the synthetic source; this session "
                f"plays the source {self.request.source!r}.",
                "tracking.simulation",
                action="Start tracking with the synthetic source to move the phantom.",
                details={"source": self.request.source},
            )
        if not self.is_running:
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                "The synthetic tracking session is not running, so nothing can be simulated.",
                "tracking.simulation",
                action="Start tracking first.",
            )
        pose = None if phantom_pose is None else _require_phantom_pose(phantom_pose)
        change_cover = cover is not None or clear_cover
        self._call(
            "simulate",
            phantom_pose=pose,
            duration_s=duration_s,
            change_cover=change_cover,
            cover=None if clear_cover else cover,
            delivery_delay_s=delivery_delay_s,
        )
        if pose is not None:
            simulation.commanded_pose = pose
        if change_cover:
            simulation.cover = None if clear_cover else cover
        if delivery_delay_s is not None:
            simulation.delivery_delay_s = delivery_delay_s
        self._publish(
            self.project_id,
            "tracking.simulation_changed",
            {"session_id": self.session_id, **(self.simulation or {})},
        )


class TrackingManager:
    """The tracking sessions of the service, at most one per project."""

    def __init__(self, publish: Publish) -> None:
        self._publish = publish
        self._lock = threading.Lock()
        self._sessions: dict[str, TrackingSession] = {}
        self._closing = threading.Event()
        self._watcher = threading.Thread(target=self._watch, name="tracking-watch", daemon=True)
        self._watcher.start()

    def session(self, project_id: str) -> TrackingSession | None:
        """The project's session, running or not; ``None`` when none was started."""
        with self._lock:
            return self._sessions.get(project_id)

    def start(
        self, project_id: str, cell: Cell, request: SourceRequest, *, setup_revision: int
    ) -> tuple[TrackingSession, bool]:
        """Start tracking for a project; returns the session and whether it is new.

        Starting again with the same request while the session runs returns that session.
        Raises ``CortexNavError(INVALID_STATE)`` when a session with another request is
        running, and what building the source reports (see :class:`TrackingSession`).
        """
        if self._closing.is_set():
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                "The service is shutting down and starts no tracking session.",
                "tracking",
                recoverable=False,
            )
        with self._lock:
            current = self._sessions.get(project_id)
            if current is not None and current.is_running:
                same = (
                    current.request.describe() == request.describe()
                    and current.setup_revision == setup_revision
                )
                if same:
                    return current, False
                raise CortexNavError(
                    ErrorCode.INVALID_STATE,
                    "Tracking is already running for this project with another source or "
                    "other settings.",
                    "tracking",
                    action="Stop tracking, then start it with the new source.",
                    details={"running": current.request.describe()},
                )
            session = TrackingSession(
                project_id, cell, request, self._publish, setup_revision=setup_revision
            )
            self._sessions[project_id] = session
        session.start()
        return session, True

    def stop(
        self, project_id: str, reason: str = "requested", error: ErrorInfo | None = None
    ) -> bool:
        """Stop a project's session; returns whether one was running."""
        session = self.session(project_id)
        if session is None or not session.is_running:
            return False
        session.stop(reason, error)
        return True

    def triple(self, project_id: str) -> TrackingTriple:
        """The newest samples of a project; empty when no session was started."""
        session = self.session(project_id)
        return TrackingTriple() if session is None else session.triple()

    def shutdown(self) -> None:
        """Stop every session and the watcher."""
        self._closing.set()
        with self._lock:
            sessions = list(self._sessions.values())
        for session in sessions:
            if session.is_running:
                session.stop("shutdown")
        self._watcher.join(STOP_TIMEOUT_S)

    def _watch(self) -> None:
        deadline = monotonic_ns()
        while not self._closing.is_set():
            deadline += s_to_ns(_WATCH_INTERVAL_S)
            sleep_until_ns(deadline)
            now = monotonic_ns()
            deadline = max(deadline, now - s_to_ns(_WATCH_INTERVAL_S))
            with self._lock:
                sessions = list(self._sessions.values())
            for session in sessions:
                try:
                    session.watch(now)
                except Exception:  # one project's failure must not end the watcher
                    _log.exception(
                        "tracking watch failed", extra={"project_id": session.project_id}
                    )
