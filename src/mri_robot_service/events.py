"""Live delivery of the event stream as Server-Sent Events.

The event table is the source of truth. A connected client is a loop that reads the events
after its own position from the table and, when there are none, waits to be woken. A client
that reads slowly therefore only delays itself: nothing is queued for it in memory and no
other client or writer waits on it. Reconnecting with the last received sequence number
continues exactly after it, so nothing is lost and nothing is repeated.

Frame format::

    id: <sequence>
    event: <type>
    emitted-ns: <monotonic nanoseconds>      (only for events of the running session)
    data: <the event as one line of JSON>

``emitted-ns`` is the service's ``CLOCK_MONOTONIC_RAW`` reading at commit. A client on the
same machine can subtract it from its own raw monotonic reading to measure delivery latency.
Standard SSE parsers ignore the line.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import AsyncIterator
from typing import Final

from starlette.concurrency import run_in_threadpool

from mri_robot_core.clock import monotonic_ns, ns_to_s, s_to_ns
from mri_robot_core.models import Event
from mri_robot_service.database import StateDatabase

__all__ = [
    "KEEP_ALIVE_FRAME",
    "RETRY_MS",
    "EventBroker",
    "format_sse",
    "stream_events",
]

RETRY_MS: Final = 2000
"""Reconnection delay, in milliseconds, suggested to clients."""

KEEP_ALIVE_FRAME: Final = b": keep-alive\n\n"
_WAIT_SLICE_S: Final = 1.0
_OPENING_FRAME: Final = f"retry: {RETRY_MS}\n: connected\n\n".encode()
_CLOSING_FRAME: Final = b": the service is shutting down; reconnect with Last-Event-ID\n\n"


def format_sse(event: Event, emitted_ns: int | None = None) -> bytes:
    """Encode one event as an SSE frame."""
    lines = [f"id: {event.sequence}", f"event: {event.type}"]
    if emitted_ns is not None:
        lines.append(f"emitted-ns: {emitted_ns}")
    lines.append(f"data: {event.model_dump_json()}")
    return ("\n".join(lines) + "\n\n").encode("utf-8")


class _Subscriber:
    """One connected client: an asyncio wake-up flag owned by the server's event loop."""

    def __init__(self, project_id: str, loop: asyncio.AbstractEventLoop) -> None:
        self.project_id = project_id
        self._loop = loop
        self.wakeup = asyncio.Event()

    def wake(self) -> None:
        """Wake the client's loop; safe to call from any thread."""
        # A closed loop raises: the server is gone and so is the client.
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(self.wakeup.set)


class EventBroker:
    """Wakes connected clients when an event is committed. Holds no events itself."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: set[_Subscriber] = set()
        self._closed = False

    @property
    def closed(self) -> bool:
        """True once the service is shutting down and streams must end."""
        return self._closed

    @property
    def subscriber_count(self) -> int:
        """Number of connected clients."""
        with self._lock:
            return len(self._subscribers)

    def subscribe(self, project_id: str, loop: asyncio.AbstractEventLoop) -> _Subscriber:
        """Register a client of one project's stream."""
        subscriber = _Subscriber(project_id, loop)
        with self._lock:
            self._subscribers.add(subscriber)
        return subscriber

    def unsubscribe(self, subscriber: _Subscriber) -> None:
        """Forget a client."""
        with self._lock:
            self._subscribers.discard(subscriber)

    def publish(self, event: Event) -> None:
        """Wake every client of the event's project. Safe to call from any thread."""
        with self._lock:
            targets = [item for item in self._subscribers if item.project_id == event.project_id]
        for subscriber in targets:
            subscriber.wake()

    def close(self) -> None:
        """End every stream: mark the broker closed and wake all clients."""
        self._closed = True
        with self._lock:
            targets = list(self._subscribers)
        for subscriber in targets:
            subscriber.wake()


async def stream_events(
    *,
    database: StateDatabase,
    broker: EventBroker,
    project_id: str,
    after: int,
    keepalive_s: float,
    batch_size: int,
) -> AsyncIterator[bytes]:
    """Yield SSE frames: every stored event after ``after``, then new ones as they come.

    A comment frame is sent after ``keepalive_s`` seconds without an event. When the broker
    is closed the stream delivers what is already stored, then ends.
    """
    subscriber = broker.subscribe(project_id, asyncio.get_running_loop())
    try:
        yield _OPENING_FRAME
        position = after
        while True:
            # Read both flags before the query: an event committed after the query sets the
            # wake-up flag again, and events committed before a close are still delivered.
            closing = broker.closed
            subscriber.wakeup.clear()
            batch = await run_in_threadpool(database.events_after, project_id, position, batch_size)
            if batch:
                for event in batch:
                    yield format_sse(event, database.emitted_monotonic_ns(event.sequence))
                position = batch[-1].sequence
                continue
            if closing:
                break
            if not await _wait_for_wakeup(subscriber, keepalive_s):
                yield KEEP_ALIVE_FRAME
        yield _CLOSING_FRAME
    finally:
        broker.unsubscribe(subscriber)


async def _wait_for_wakeup(subscriber: _Subscriber, limit_s: float) -> bool:
    """Wait until the client is woken or ``limit_s`` seconds have passed; True when woken.

    The limit is measured on the raw monotonic clock. The event loop's own timer may run at
    a slightly different rate, so the wait is taken in short slices and the raw clock is
    read again after each.
    """
    deadline_ns = monotonic_ns() + s_to_ns(limit_s)
    while not subscriber.wakeup.is_set():
        remaining_s = ns_to_s(deadline_ns - monotonic_ns())
        if remaining_s <= 0:
            return False
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(
                subscriber.wakeup.wait(), timeout=min(remaining_s, _WAIT_SLICE_S)
            )
    return True
