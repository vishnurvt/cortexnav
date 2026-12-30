"""A reader of the service's event stream that notes when each event arrived.

The service writes the raw monotonic time at which it committed an event into the stream.
The reader takes the same clock on receipt, so the difference is the delivery latency.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import socket
import threading
from collections.abc import Callable
from dataclasses import dataclass
from types import TracebackType
from typing import Any
from urllib.parse import urlsplit

from mri_robot_core.clock import monotonic_ns, ns_to_s, s_to_ns
from mri_robot_core.errors import CortexNavError, ErrorCode

__all__ = ["EventReader", "ReceivedEvent"]


@dataclass(frozen=True)
class ReceivedEvent:
    """One event as it came in. ``emitted_ns`` is empty for an event replayed from storage."""

    sequence: int
    type: str
    job_id: str | None
    payload: dict[str, Any]
    emitted_ns: int | None
    received_ns: int

    @property
    def latency_s(self) -> float | None:
        """Seconds from the commit in the service to the receipt here."""
        return None if self.emitted_ns is None else ns_to_s(self.received_ns - self.emitted_ns)


class EventReader:
    """Reads a project's events in a thread. Use it as a context manager.

    ``after`` is the sequence number after which events are delivered.
    """

    def __init__(self, base_url: str, project_id: str, *, after: int) -> None:
        address = urlsplit(base_url)
        # Without a timeout: an open stream may be quiet for as long as nothing happens.
        self._connection = http.client.HTTPConnection(str(address.hostname), address.port)
        self._path = f"/projects/{project_id}/events"
        self._after = after
        self._arrived = threading.Condition()
        self._opened = threading.Event()
        self._ended = threading.Event()
        self._status: int | None = None
        self._thread = threading.Thread(target=self._read, name="event-reader", daemon=True)
        self.events: list[ReceivedEvent] = []

    def __enter__(self) -> EventReader:
        self._thread.start()
        if not self._opened.wait(timeout=30) or self._status != 200:
            self.close()
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"The event stream did not open (status {self._status}).",
                "service",
            )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Drop the connection, also while the reader waits for data."""
        if self._connection.sock is not None:
            with contextlib.suppress(OSError):
                self._connection.sock.shutdown(socket.SHUT_RDWR)
        if self._thread.is_alive():
            self._thread.join(timeout=10)
        self._connection.close()

    def _read(self) -> None:
        try:
            self._connection.request(
                "GET",
                self._path,
                headers={"Accept": "text/event-stream", "Last-Event-ID": str(self._after)},
            )
            response = self._connection.getresponse()
            self._status = response.status
            if response.status == 200:
                self._opened.set()
                self._parse(response)
        except (http.client.HTTPException, OSError, ValueError, AttributeError):
            pass  # The service went away; whoever waits for an event finds the stream ended.
        finally:
            self._opened.set()
            self._ended.set()
            with self._arrived:
                self._arrived.notify_all()

    def _parse(self, response: http.client.HTTPResponse) -> None:
        fields: dict[str, str] = {}
        for raw in response:
            line = raw.decode("utf-8").rstrip("\r\n")
            if line == "":
                if "id" in fields and "data" in fields:
                    self._keep(fields, monotonic_ns())
                fields = {}
            elif not line.startswith(":"):
                name, _, value = line.partition(":")
                fields[name] = value.removeprefix(" ")

    def _keep(self, fields: dict[str, str], received_ns: int) -> None:
        data = json.loads(fields["data"])
        emitted = fields.get("emitted-ns")
        event = ReceivedEvent(
            sequence=int(fields["id"]),
            type=fields["event"],
            job_id=data.get("job_id"),
            payload=data["payload"],
            emitted_ns=None if emitted is None else int(emitted),
            received_ns=received_ns,
        )
        with self._arrived:
            self.events.append(event)
            self._arrived.notify_all()

    def wait_for(
        self, condition: Callable[[ReceivedEvent], bool], *, what: str, timeout_s: float = 60.0
    ) -> ReceivedEvent:
        """The first event that meets ``condition``, received already or still to come."""
        deadline = monotonic_ns() + s_to_ns(timeout_s)
        checked = 0
        with self._arrived:
            while True:
                for event in self.events[checked:]:
                    if condition(event):
                        return event
                checked = len(self.events)
                left_s = ns_to_s(deadline - monotonic_ns())
                if left_s <= 0 or self._ended.is_set():
                    raise CortexNavError(
                        ErrorCode.INVALID_STATE,
                        f"The event stream did not deliver {what}.",
                        "service",
                    )
                self._arrived.wait(timeout=min(left_s, 0.1))
