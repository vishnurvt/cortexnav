"""Blocking work on worker threads, results on the main thread.

A :class:`TaskRunner` runs callables on a small pool of daemon threads. What they return or
raise is not applied by the worker: it is wrapped in a callable and put on a
:class:`MainThreadQueue`. The owner of the queue drains it on the main thread (the module
does so from a Qt timer), which is therefore the only thread that touches widgets or the
MRML scene.
"""

from __future__ import annotations

import queue
import threading
import traceback
from collections.abc import Callable
from typing import Any

from .api_client import ApiError
from .clock import monotonic_ns, seconds_between

__all__ = ["CODE_MODULE_ERROR", "MainThreadQueue", "TaskRunner"]

CODE_MODULE_ERROR = "MODULE_ERROR"


class MainThreadQueue:
    """Callables waiting to run on the main thread. ``put`` is safe from any thread."""

    def __init__(self) -> None:
        self._items: queue.Queue[Callable[[], None]] = queue.Queue()
        self._latest: dict[str, Callable[[], None]] = {}
        self._lock = threading.Lock()

    def put(self, item: Callable[[], None]) -> None:
        """Queue ``item`` for the next drain."""
        self._items.put(item)

    def put_latest(self, key: str, item: Callable[[], None]) -> None:
        """Queue ``item`` in place of an item of the same ``key`` that has not run yet.

        For news that only counts while it is the newest, such as a tracked pose: however
        fast it arrives, at most one item of a key waits.
        """
        with self._lock:
            waiting = key in self._latest
            self._latest[key] = item
        if not waiting:
            self._items.put(lambda: self._run_latest(key))

    def _run_latest(self, key: str) -> None:
        with self._lock:
            item = self._latest.pop(key)
        item()

    def drain(self, limit: int = 500, budget_s: float | None = None) -> int:
        """Run up to ``limit`` queued callables in order; return how many ran.

        Call this on the main thread only. ``limit``, and ``budget_s`` seconds when it is
        given, keep one drain short however fast new items arrive; the rest runs on the
        next drain. One item always runs.
        """
        done, started_ns = 0, monotonic_ns()
        while done < limit:
            spent = budget_s is not None and done > 0
            if spent and seconds_between(started_ns, monotonic_ns()) >= (budget_s or 0.0):
                break
            try:
                item = self._items.get_nowait()
            except queue.Empty:
                break
            done += 1
            item()
        return done

    def pending(self) -> int:
        """Approximate number of callables waiting."""
        return self._items.qsize()


class TaskRunner:
    """Runs blocking work on ``workers`` daemon threads.

    Results and errors are delivered through ``deliver`` (normally
    :meth:`MainThreadQueue.put`). A task submitted with a ``key`` is dropped while another
    task with the same key is waiting or running, so periodic work never piles up behind a
    slow service.
    """

    def __init__(self, deliver: Callable[[Callable[[], None]], None], workers: int = 4) -> None:
        self._deliver = deliver
        self._tasks: queue.Queue[tuple[Any, ...] | None] = queue.Queue()
        self._lock = threading.Lock()
        self._keys: set[str] = set()
        self._stopping = False
        self._in_flight = 0
        self._threads = [
            threading.Thread(target=self._work, name=f"cortexnav-worker-{index}", daemon=True)
            for index in range(workers)
        ]
        for thread in self._threads:
            thread.start()

    def submit(
        self,
        work: Callable[[], Any],
        on_result: Callable[[Any], None],
        on_error: Callable[[ApiError], None],
        *,
        key: str | None = None,
    ) -> bool:
        """Queue ``work`` for a worker thread; return false when it was dropped.

        ``on_result`` receives what ``work`` returned and ``on_error`` the
        :class:`ApiError` it raised; exactly one of them runs, on the main thread. Any
        other exception is a defect of the module and is delivered as an error with code
        ``MODULE_ERROR`` that carries the traceback.
        """
        with self._lock:
            if self._stopping or (key is not None and key in self._keys):
                return False
            if key is not None:
                self._keys.add(key)
            self._in_flight += 1
        self._tasks.put((work, on_result, on_error, key))
        return True

    def busy(self, key: str) -> bool:
        """True while a task with this key is waiting or running."""
        with self._lock:
            return key in self._keys

    @property
    def in_flight(self) -> int:
        """Tasks waiting or running."""
        with self._lock:
            return self._in_flight

    def _work(self) -> None:
        while True:
            task = self._tasks.get()
            if task is None:
                return
            work, on_result, on_error, key = task
            outcome: Callable[[], None]
            try:
                value = work()
            except ApiError as error:
                outcome = _bind(on_error, error)
            except Exception as exc:
                outcome = _bind(on_error, _defect(exc))
            else:
                outcome = _bind(on_result, value)
            with self._lock:
                if key is not None:
                    self._keys.discard(key)
                self._in_flight -= 1
                stopping = self._stopping
            if not stopping:
                self._deliver(outcome)

    def stop(self, timeout_s: float = 5.0) -> bool:
        """Stop taking work and end the threads. Returns true when every thread has ended.

        Work already running is not interrupted here; end its request first (for the
        service client, with ``ApiClient.abort``) so that the thread comes back.
        """
        with self._lock:
            self._stopping = True
        for _ in self._threads:
            self._tasks.put(None)
        for thread in self._threads:
            thread.join(timeout=timeout_s)
        return not any(thread.is_alive() for thread in self._threads)


def _bind(callback: Callable[[Any], None], value: Any) -> Callable[[], None]:
    return lambda: callback(value)


def _defect(exc: Exception) -> ApiError:
    return ApiError(
        CODE_MODULE_ERROR,
        f"The module failed while handling a request: {type(exc).__name__}: {exc}",
        affected="module",
        recoverable=False,
        action="Report this with the text from the log section.",
        details={
            "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        },
        origin="client",
    )
