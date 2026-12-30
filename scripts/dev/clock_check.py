"""Report the kernel's clock-discipline state and compare the Linux clocks over a short interval.

Usage: python3 scripts/dev/clock_check.py [seconds]
"""

from __future__ import annotations

import ctypes
import sys
import time


class Timex(ctypes.Structure):
    _fields_ = [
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
        ("pad", ctypes.c_long * 20),
    ]


def main() -> None:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    tx = Timex()
    state = ctypes.CDLL("libc.so.6", use_errno=True).adjtimex(ctypes.byref(tx))
    ppm = tx.freq / 65536.0
    tick_ppm = (tx.tick - 10000) / 10000 * 1e6
    print(
        f"adjtimex state={state} status=0x{tx.status:x} tick={tx.tick} us ({tick_ppm:+.0f} ppm) "
        f"freq={ppm:+.1f} ppm offset={tx.offset}"
    )
    m0 = time.clock_gettime(time.CLOCK_MONOTONIC)
    r0 = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
    b0 = time.clock_gettime(time.CLOCK_BOOTTIME)
    w0 = time.time()
    deadline = r0 + seconds
    while time.clock_gettime(time.CLOCK_MONOTONIC_RAW) < deadline:
        time.sleep(0.05)
    m = time.clock_gettime(time.CLOCK_MONOTONIC) - m0
    r = time.clock_gettime(time.CLOCK_MONOTONIC_RAW) - r0
    b = time.clock_gettime(time.CLOCK_BOOTTIME) - b0
    w = time.time() - w0
    print(f"over {r:.3f} s of CLOCK_MONOTONIC_RAW:")
    for name, value in (("MONOTONIC", m), ("BOOTTIME", b), ("REALTIME", w)):
        print(f"  {name:<9} {value:.3f} s ({(value / r - 1) * 100:+.2f}%)")


if __name__ == "__main__":
    main()
