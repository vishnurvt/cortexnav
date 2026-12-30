"""The clock behind every age and timeout decision of the module.

``CLOCK_MONOTONIC_RAW`` is read directly. It is not steered by time synchronisation, and on
one machine its readings can be compared between processes, so an acquisition time stamped
by the service can be subtracted from a reading taken here. Wall time is used for display
only.
"""

from __future__ import annotations

import time

__all__ = ["NS_PER_S", "monotonic_ns", "seconds_between"]

NS_PER_S = 1_000_000_000

_RAW = getattr(time, "CLOCK_MONOTONIC_RAW", None)


def monotonic_ns() -> int:
    """Return the raw monotonic clock in nanoseconds.

    Falls back to :func:`time.monotonic_ns` on a platform without ``CLOCK_MONOTONIC_RAW``.
    """
    if _RAW is not None:
        return time.clock_gettime_ns(_RAW)
    return time.monotonic_ns()


def seconds_between(earlier_ns: int, later_ns: int) -> float:
    """Return ``later_ns - earlier_ns`` in seconds."""
    return (later_ns - earlier_ns) / NS_PER_S
