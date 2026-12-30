"""Time sources for age, timeout and duration decisions.

Two kinds of time are kept strictly apart:

* **Monotonic time** (integer nanoseconds from :func:`monotonic_ns`) is used for every age,
  timeout and duration decision inside a process. It has no meaning outside the machine that
  produced it and is never shown to a person as a date.
* **UTC wall time** (ISO-8601 strings from :func:`utc_now_iso`) is for display and provenance
  only. It is never subtracted to decide whether something is fresh.

On Linux the monotonic source is ``CLOCK_MONOTONIC_RAW``: the hardware counter without the
kernel's rate discipline. ``CLOCK_MONOTONIC`` follows the disciplined rate, and on some virtual
machines that rate is wrong by several percent (a mis-set timer tick), which would silently
stretch or shrink every measured duration and every staleness threshold. The raw clock is
immune to that. :func:`clock_discipline` reports the kernel's current rate adjustment so that
reports can record whether the two clocks agreed when measurements were taken.

Note that :func:`time.sleep` and every blocking timeout in the standard library run on the
disciplined clock. Code that needs a real-time cadence should compute absolute deadlines with
:func:`monotonic_ns` and use :func:`sleep_until_ns`.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import sys
import time
from datetime import datetime, timezone
from typing import TypedDict

__all__ = [
    "MONOTONIC_SOURCE",
    "ClockDiscipline",
    "clock_discipline",
    "monotonic_ns",
    "monotonic_s",
    "ns_to_s",
    "s_to_ns",
    "sleep_until_ns",
    "utc_now_iso",
]

_NS_PER_S = 1_000_000_000

_RAW_CLOCK_ID: int | None = getattr(time, "CLOCK_MONOTONIC_RAW", None)

MONOTONIC_SOURCE: str = "CLOCK_MONOTONIC_RAW" if _RAW_CLOCK_ID is not None else "time.monotonic"
"""Name of the clock behind :func:`monotonic_ns` on this platform."""


def monotonic_ns() -> int:
    """Return monotonic time in integer nanoseconds from an undisciplined hardware clock."""
    if _RAW_CLOCK_ID is not None:
        return time.clock_gettime_ns(_RAW_CLOCK_ID)
    return time.monotonic_ns()


def monotonic_s() -> float:
    """Return :func:`monotonic_ns` in seconds. Use only for differences, never as a date."""
    return monotonic_ns() / _NS_PER_S


def ns_to_s(nanoseconds: int) -> float:
    """Convert a nanosecond count to seconds."""
    return nanoseconds / _NS_PER_S


def s_to_ns(seconds: float) -> int:
    """Convert seconds to a whole number of nanoseconds."""
    return round(seconds * _NS_PER_S)


def sleep_until_ns(deadline_ns: int, *, max_slice_s: float = 0.02) -> None:
    """Block until :func:`monotonic_ns` reaches ``deadline_ns``.

    Sleeps in short slices and re-reads the raw clock each time, so the wake-up time is right
    even when the operating system's sleep clock runs at a different rate.
    """
    while True:
        remaining_ns = deadline_ns - monotonic_ns()
        if remaining_ns <= 0:
            return
        time.sleep(min(max_slice_s, remaining_ns / _NS_PER_S))


def utc_now_iso() -> str:
    """Return the current UTC wall time as an ISO-8601 string with millisecond precision."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class ClockDiscipline(TypedDict):
    """The kernel's clock rate adjustment, as reported by ``adjtimex``."""

    source: str
    tick_us: int | None
    tick_offset_ppm: float | None
    frequency_ppm: float | None
    disciplined_rate_error_ppm: float | None
    nominal: bool | None


class _Timex(ctypes.Structure):
    _fields_ = (
        ("modes", ctypes.c_uint),
        ("offset", ctypes.c_long),
        ("freq", ctypes.c_long),
        ("maxerror", ctypes.c_long),
        ("esterror", ctypes.c_long),
        ("status", ctypes.c_int),
        ("constant", ctypes.c_long),
        ("precision", ctypes.c_long),
        ("tolerance", ctypes.c_long),
        ("time_sec", ctypes.c_long),
        ("time_usec", ctypes.c_long),
        ("tick", ctypes.c_long),
        ("_reserved", ctypes.c_long * 20),
    )


_NOMINAL_TICK_US = 10_000
_NOMINAL_TOLERANCE_PPM = 500.0


def clock_discipline() -> ClockDiscipline:
    """Report how far the kernel is steering the disciplined clocks from the hardware rate.

    ``disciplined_rate_error_ppm`` is the rate of ``CLOCK_MONOTONIC`` relative to
    ``CLOCK_MONOTONIC_RAW`` implied by the tick and frequency settings; ``nominal`` is true when
    its magnitude is below 500 ppm, the range ordinary time synchronisation stays within. On
    platforms without ``adjtimex`` every numeric field is ``None``.
    """
    unknown: ClockDiscipline = {
        "source": MONOTONIC_SOURCE,
        "tick_us": None,
        "tick_offset_ppm": None,
        "frequency_ppm": None,
        "disciplined_rate_error_ppm": None,
        "nominal": None,
    }
    if not sys.platform.startswith("linux"):
        return unknown
    library = ctypes.util.find_library("c") or "libc.so.6"
    try:
        libc = ctypes.CDLL(library, use_errno=True)
        timex = _Timex()
        if libc.adjtimex(ctypes.byref(timex)) < 0:
            return unknown
    except (OSError, AttributeError):
        return unknown
    tick_offset_ppm = (timex.tick - _NOMINAL_TICK_US) / _NOMINAL_TICK_US * 1e6
    frequency_ppm = timex.freq / 65536.0
    rate_error_ppm = tick_offset_ppm + frequency_ppm
    return {
        "source": MONOTONIC_SOURCE,
        "tick_us": int(timex.tick),
        "tick_offset_ppm": tick_offset_ppm,
        "frequency_ppm": frequency_ppm,
        "disciplined_rate_error_ppm": rate_error_ppm,
        "nominal": abs(rate_error_ppm) < _NOMINAL_TOLERANCE_PPM,
    }
