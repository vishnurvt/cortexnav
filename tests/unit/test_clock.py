"""Tests for the time sources used in age, timeout and duration decisions."""

from __future__ import annotations

import itertools
import re
import time

import pytest

from mri_robot_core import clock


def test_monotonic_ns_never_goes_backwards() -> None:
    readings = [clock.monotonic_ns() for _ in range(2000)]
    assert all(b >= a for a, b in itertools.pairwise(readings))
    assert isinstance(readings[0], int)


def test_monotonic_source_is_the_raw_clock_on_linux() -> None:
    if hasattr(time, "CLOCK_MONOTONIC_RAW"):
        assert clock.MONOTONIC_SOURCE == "CLOCK_MONOTONIC_RAW"
        raw = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
        assert abs(clock.monotonic_ns() - raw) < clock.s_to_ns(0.5)
    else:
        assert clock.MONOTONIC_SOURCE == "time.monotonic"


def test_seconds_and_nanoseconds_convert_both_ways() -> None:
    assert clock.s_to_ns(0.25) == 250_000_000
    assert clock.ns_to_s(250_000_000) == pytest.approx(0.25)
    assert clock.s_to_ns(clock.ns_to_s(123_456_789)) == 123_456_789


def test_sleep_until_reaches_the_deadline_on_the_raw_clock() -> None:
    start = clock.monotonic_ns()
    deadline = start + clock.s_to_ns(0.12)
    clock.sleep_until_ns(deadline)
    finished = clock.monotonic_ns()
    assert finished >= deadline
    # Overshoot is bounded by one sleep slice plus scheduling noise.
    assert finished - deadline < clock.s_to_ns(0.1)


def test_sleep_until_a_past_deadline_returns_at_once() -> None:
    start = clock.monotonic_ns()
    clock.sleep_until_ns(start - clock.s_to_ns(5.0))
    assert clock.monotonic_ns() - start < clock.s_to_ns(0.05)


def test_utc_now_iso_is_utc_with_milliseconds() -> None:
    stamp = clock.utc_now_iso()
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z", stamp)


def test_clock_discipline_reports_a_consistent_rate() -> None:
    report = clock.clock_discipline()
    assert report["source"] == clock.MONOTONIC_SOURCE
    if report["tick_us"] is None:
        assert report["nominal"] is None
        return
    assert report["tick_offset_ppm"] == pytest.approx((report["tick_us"] - 10_000) * 100.0)
    assert report["disciplined_rate_error_ppm"] == pytest.approx(
        report["tick_offset_ppm"] + report["frequency_ppm"]
    )
    assert report["nominal"] == (abs(report["disciplined_rate_error_ppm"]) < 500.0)
