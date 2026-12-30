"""Reader of a project's event stream (Server-Sent Events), on the standard library only.

The reader runs on its own thread. It reconnects after every disconnect with the sequence
number of the last event it delivered in ``Last-Event-ID``, so nothing is missed and
nothing is delivered twice. Waits between attempts grow up to a limit and start again from
the shortest once a connection is open. Every change of connection state is reported.

Callbacks run on the reader's thread. The module passes callbacks that only put the value
on its main-thread queue.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import socket
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urlsplit

from .api_client import (
    CODE_SERVICE_BAD_ANSWER,
    CODE_SERVICE_NO_ANSWER,
    CODE_SERVICE_UNREACHABLE,
    ApiError,
    error_from_response,
)
from .clock import monotonic_ns

__all__ = [
    "PHASE_CONNECTING",
    "PHASE_OPEN",
    "PHASE_STOPPED",
    "PHASE_WAITING",
    "Backoff",
    "EventStreamReader",
    "SseParser",
    "StreamEvent",
    "StreamStatus",
]

PHASE_CONNECTING = "connecting"
PHASE_OPEN = "open"
PHASE_WAITING = "waiting"
PHASE_STOPPED = "stopped"


@dataclass(frozen=True)
class StreamEvent:
    """One event as received.

    ``sequence`` is the stream's event id. ``data`` is the decoded event document (with
    ``payload``, ``job_id``, ``timestamp_utc`` and ``trace_id``). ``emitted_ns`` is the
    service's raw monotonic clock at commit, when it sent one; ``received_ns`` is this
    process's raw monotonic clock at receipt. Both are nanoseconds on the same clock.
    """

    sequence: int
    type: str
    data: dict[str, Any]
    emitted_ns: int | None
    received_ns: int

    @property
    def payload(self) -> dict[str, Any]:
        """The event's payload object (empty when it has none)."""
        found = self.data.get("payload")
        return found if isinstance(found, dict) else {}

    @property
    def job_id(self) -> str | None:
        """The job the event belongs to, when there is one."""
        found = self.data.get("job_id")
        return found if isinstance(found, str) else None


@dataclass(frozen=True)
class StreamStatus:
    """Connection state of the stream.

    ``attempt`` counts connection attempts since the stream was last open (0 while open).
    ``retry_in_s`` is the wait before the next attempt while ``phase`` is ``waiting``.
    ``error`` says why the stream is not open.
    """

    phase: str
    attempt: int
    last_event_id: int
    retry_in_s: float = 0.0
    error: ApiError | None = None


class SseParser:
    """Turns the lines of an event stream into events.

    Feed one line at a time, without its line ending. An empty line ends an event. Lines
    that start with a colon are comments (the service's keep-alive) and are counted.
    """

    def __init__(self, clock: Callable[[], int] = monotonic_ns) -> None:
        self._clock = clock
        self._fields: dict[str, str] = {}
        self._data: list[str] = []
        self.comments = 0
        self.retry_ms: int | None = None
        self.malformed = 0

    def feed(self, line: str) -> StreamEvent | None:
        """Take one line; return the event it completes, if any."""
        if line == "":
            return self._finish()
        if line.startswith(":"):
            self.comments += 1
            return None
        name, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if name == "data":
            self._data.append(value)
        elif name == "retry":
            if value.isdigit():
                self.retry_ms = int(value)
        else:
            self._fields[name] = value
        return None

    def _finish(self) -> StreamEvent | None:
        fields, data = self._fields, "\n".join(self._data)
        self._fields, self._data = {}, []
        if "id" not in fields:
            return None
        try:
            sequence = int(fields["id"])
            document = json.loads(data) if data else {}
            emitted = fields.get("emitted-ns")
            emitted_ns = None if emitted is None else int(emitted)
        except ValueError:
            self.malformed += 1
            return None
        if not isinstance(document, dict):
            self.malformed += 1
            return None
        return StreamEvent(
            sequence=sequence,
            type=fields.get("event") or str(document.get("type", "message")),
            data=document,
            emitted_ns=emitted_ns,
            received_ns=self._clock(),
        )


class Backoff:
    """Waits between reconnection attempts: ``initial_s``, then multiplied up to ``max_s``."""

    def __init__(self, initial_s: float = 0.5, factor: float = 2.0, max_s: float = 8.0) -> None:
        if initial_s <= 0 or factor < 1 or max_s < initial_s:
            raise ValueError("backoff needs initial_s > 0, factor >= 1 and max_s >= initial_s")
        self.initial_s = initial_s
        self.factor = factor
        self.max_s = max_s
        self._next = initial_s

    def next_wait_s(self) -> float:
        """Return the wait before the next attempt and lengthen the one after."""
        wait = self._next
        self._next = min(self.max_s, self._next * self.factor)
        return wait

    def reset(self) -> None:
        """Start again from the shortest wait."""
        self._next = self.initial_s


class EventStreamReader:
    """Follows ``GET /projects/{project_id}/events`` until stopped.

    ``last_event_id`` is where to continue: the stream delivers only events with a higher
    sequence. ``open_timeout_s`` bounds the wait for the connection and for the first bytes
    of the answer; ``idle_timeout_s`` is the longest silence accepted on an open stream
    (the service sends a keep-alive comment well within it), after which the connection is
    taken for dead and opened again. All durations are seconds.
    """

    def __init__(
        self,
        base_url: str,
        project_id: str,
        *,
        on_event: Callable[[StreamEvent], None],
        on_status: Callable[[StreamStatus], None],
        last_event_id: int = 0,
        open_timeout_s: float = 5.0,
        idle_timeout_s: float = 45.0,
        backoff: Backoff | None = None,
        clock: Callable[[], int] = monotonic_ns,
    ) -> None:
        parts = urlsplit(base_url)
        self._host = parts.hostname or "127.0.0.1"
        self._port = parts.port or 80
        self._base_url = base_url.rstrip("/")
        self._path = f"/projects/{quote(project_id, safe='')}/events"
        self.project_id = project_id
        self._on_event = on_event
        self._on_status = on_status
        self._last_event_id = last_event_id
        self._open_timeout_s = open_timeout_s
        self._idle_timeout_s = idle_timeout_s
        self._backoff = backoff or Backoff()
        self._clock = clock
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._socket: socket.socket | None = None
        self._thread = threading.Thread(
            target=self._run, name=f"cortexnav-events-{project_id}", daemon=True
        )
        self.connections_opened = 0
        self.repeats_skipped = 0

    @property
    def last_event_id(self) -> int:
        """Sequence of the last event delivered."""
        return self._last_event_id

    @property
    def is_alive(self) -> bool:
        """True while the reader thread runs."""
        return self._thread.is_alive()

    def start(self) -> None:
        """Start following the stream."""
        self._thread.start()

    def stop(self, timeout_s: float = 5.0) -> bool:
        """Stop the reader, also while it waits in a read. Returns true once its thread ended."""
        self._stop.set()
        self._wake.set()
        with self._lock:
            held = self._socket
        if held is not None:
            # shutdown() wakes a read that is blocked on the reader's thread.
            with contextlib.suppress(OSError):
                held.shutdown(socket.SHUT_RDWR)
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=timeout_s)
        return not self._thread.is_alive()

    def reconnect_now(self) -> None:
        """Cut a wait between attempts short, for example when the service answers again."""
        self._wake.set()

    # ------------------------------------------------------------------ reader thread

    def _report(self, phase: str, attempt: int, retry_in_s: float = 0.0, error: Any = None) -> None:
        self._on_status(
            StreamStatus(
                phase=phase,
                attempt=attempt,
                last_event_id=self._last_event_id,
                retry_in_s=retry_in_s,
                error=error,
            )
        )

    def _run(self) -> None:
        attempt = 0
        while not self._stop.is_set():
            attempt += 1
            self._report(PHASE_CONNECTING, attempt)
            error = self._follow_once()
            if self._stop.is_set():
                break
            if error is None:
                # The stream was open and ended (service shutdown or a dead connection).
                attempt = 0
                self._backoff.reset()
                error = ApiError(
                    CODE_SERVICE_NO_ANSWER,
                    "The event stream ended; the service closed the connection.",
                    affected="event stream",
                    recoverable=True,
                    action="The module reconnects by itself and continues after the last event.",
                    origin="client",
                )
            wait_s = self._backoff.next_wait_s()
            self._report(PHASE_WAITING, attempt, retry_in_s=wait_s, error=error)
            self._wake.wait(wait_s)
            self._wake.clear()
        self._report(PHASE_STOPPED, 0)

    def _failure(self, code: str, reason: str) -> ApiError:
        return ApiError(
            code,
            f"The event stream of the service at {self._base_url} is not available ({reason}).",
            affected="event stream",
            recoverable=True,
            action="The module keeps trying. Start the service if it is not running.",
            details={"reason": reason},
            origin="client",
            request_sent=code != CODE_SERVICE_UNREACHABLE,
        )

    def _follow_once(self) -> ApiError | None:
        """Open the stream and deliver events until it ends.

        Returns ``None`` when the stream was open and then ended, and the error when it
        could not be opened.
        """
        connection = http.client.HTTPConnection(
            self._host, self._port, timeout=self._open_timeout_s
        )
        opened = False
        try:
            try:
                connection.connect()
            except OSError as exc:
                reason = (
                    "connection refused" if isinstance(exc, ConnectionRefusedError) else str(exc)
                )
                return self._failure(CODE_SERVICE_UNREACHABLE, reason or type(exc).__name__)
            # Keep the socket: for a stream without a length, getresponse() clears connection.sock.
            with self._lock:
                self._socket = connection.sock
            held = connection.sock
            if self._stop.is_set():
                return None
            headers = {"Accept": "text/event-stream", "Cache-Control": "no-cache"}
            if self._last_event_id > 0:
                headers["Last-Event-ID"] = str(self._last_event_id)
            connection.request("GET", self._path, headers=headers)
            response = connection.getresponse()
            if response.status != 200:
                return error_from_response(response.status, response.read(1 << 20))
            content_type = response.getheader("Content-Type", "")
            if "text/event-stream" not in content_type:
                return self._failure(CODE_SERVICE_BAD_ANSWER, f"unexpected type {content_type!r}")
            held.settimeout(self._idle_timeout_s)
            opened = True
            self.connections_opened += 1
            self._backoff.reset()
            self._report(PHASE_OPEN, 0)
            parser = SseParser(self._clock)
            for raw in response:
                if self._stop.is_set():
                    break
                event = parser.feed(raw.decode("utf-8", "replace").rstrip("\r\n"))
                if event is None:
                    continue
                if event.sequence <= self._last_event_id:
                    # The service continues after Last-Event-ID, so this is never expected.
                    self.repeats_skipped += 1
                    continue
                self._last_event_id = event.sequence
                self._on_event(event)
            return None
        except socket.timeout:
            if opened:
                return None
            return self._failure(
                CODE_SERVICE_NO_ANSWER, f"no answer within {self._open_timeout_s:g} s"
            )
        except (http.client.HTTPException, OSError) as exc:
            if opened or self._stop.is_set():
                return None
            return self._failure(CODE_SERVICE_NO_ANSWER, f"connection lost: {type(exc).__name__}")
        finally:
            with self._lock:
                self._socket = None
            connection.close()
