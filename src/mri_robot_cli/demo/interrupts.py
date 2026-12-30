"""Turning Ctrl+C and SIGTERM into an orderly end of the demonstration.

The first signal raises :class:`DemoInterruptedError` in the main thread, wherever it is. Two
places must not be cut in half: starting a process and remembering it, and stopping what
was started. Inside :meth:`InterruptGuard.deferred` a signal is kept until the block ends;
after :meth:`InterruptGuard.ignore` further signals only print a line.
"""

from __future__ import annotations

import contextlib
import signal
import threading
from collections.abc import Callable, Iterator
from types import FrameType, TracebackType
from typing import Final

__all__ = ["DemoInterruptedError", "InterruptGuard"]

_SIGNALS: Final = (signal.SIGINT, signal.SIGTERM)


class DemoInterruptedError(Exception):
    """The run was asked to stop by a signal."""

    def __init__(self, signal_name: str) -> None:
        self.signal_name = signal_name
        super().__init__(f"interrupted by {signal_name}")


class InterruptGuard:
    """Handles SIGINT and SIGTERM while it is active. Use it as a context manager.

    Outside the main thread, where Python delivers no signals, it changes nothing.
    """

    def __init__(self, notify: Callable[[str], None] = lambda _message: None) -> None:
        self._notify = notify
        self._previous: dict[signal.Signals, object] = {}
        self._depth = 0
        self._pending: str | None = None
        self._ignoring = False

    def __enter__(self) -> InterruptGuard:
        if threading.current_thread() is threading.main_thread():
            for number in _SIGNALS:
                self._previous[number] = signal.signal(number, self._handle)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        for number, handler in self._previous.items():
            signal.signal(number, handler)  # type: ignore[arg-type]
        self._previous.clear()

    def _handle(self, number: int, _frame: FrameType | None) -> None:
        name = signal.Signals(number).name
        if self._ignoring:
            self._notify(f"{name} received; still stopping what the demonstration started")
            return
        if self._depth > 0:
            self._pending = self._pending or name
            return
        raise DemoInterruptedError(name)

    def ignore(self) -> None:
        """From now on only report signals: the run is already ending."""
        self._ignoring = True
        self._pending = None

    @contextlib.contextmanager
    def deferred(self) -> Iterator[None]:
        """Keep a signal that arrives inside the block until the block has ended."""
        self._depth += 1
        try:
            yield
        finally:
            self._depth -= 1
        if self._depth == 0 and self._pending is not None:
            name, self._pending = self._pending, None
            raise DemoInterruptedError(name)
