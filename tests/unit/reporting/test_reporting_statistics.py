"""Summary statistics: what is reported for few and for many samples, and for failures."""

from __future__ import annotations

import math

import pytest

from mri_robot_core.reporting import (
    PERCENTILE_MIN_SAMPLES,
    median_counting_failures,
    summarize,
)


def test_few_samples_give_median_and_extremes_but_no_percentiles() -> None:
    summary = summarize([0.4, 0.1, 0.3, 0.2, 0.9])

    assert summary.count == 5
    assert summary.median == pytest.approx(0.3)
    assert (summary.minimum, summary.maximum) == (0.1, 0.9)
    assert summary.p50 is None
    assert summary.p95 is None


def test_percentiles_appear_exactly_at_the_declared_sample_count() -> None:
    values = [float(value) for value in range(1, PERCENTILE_MIN_SAMPLES + 1)]

    below = summarize(values[:-1])
    at = summarize(values)

    assert PERCENTILE_MIN_SAMPLES == 20
    assert below.p95 is None
    # Linear interpolation over 1..20: p50 = 10.5 and p95 = 1 + 0.95 * 19.
    assert at.p50 == pytest.approx(10.5)
    assert at.p95 == pytest.approx(19.05)
    assert at.median == pytest.approx(10.5)


def test_worst_cases_are_named_largest_first_and_never_dropped() -> None:
    summary = summarize([0.2, 5.0, 0.3, 0.1], ["a", "outlier", "c", "d"], worst=2)

    assert [(case.case_id, case.value) for case in summary.worst] == [("outlier", 5.0), ("c", 0.3)]
    assert summary.maximum == 5.0


def test_failures_are_counted_beside_the_values() -> None:
    summary = summarize([0.2, 0.4], failures=3)

    assert summary.count == 2
    assert summary.failures == 3
    assert summary.cases == 5
    assert summary.median == pytest.approx(0.3)


def test_no_values_give_no_statistics() -> None:
    summary = summarize([], failures=2)

    assert summary.count == 0
    assert summary.median is None
    assert summary.minimum is None
    assert summary.maximum is None
    assert summary.worst == ()


@pytest.mark.parametrize(
    ("values", "ids", "failures", "message"),
    [
        ([0.1, math.nan], None, 0, "finite"),
        ([0.1, math.inf], None, 0, "finite"),
        ([0.1], None, -1, "negative"),
        ([0.1, 0.2], ["only-one"], 0, "case ids"),
    ],
)
def test_invalid_input_is_refused(
    values: list[float], ids: list[str] | None, failures: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        summarize(values, ids, failures=failures)


@pytest.mark.parametrize(
    ("values", "failures", "expected"),
    [
        ([1.0, 2.0, 3.0], 0, 2.0),
        ([3.0, 1.0, 2.0], 2, 3.0),  # 1 2 [3] fail fail
        ([1.0, 2.0, 3.0], 3, math.inf),  # 1 2 [3 fail] fail fail: upper middle is a failure
        ([1.0, 2.0], 0, 1.5),
        ([1.0], 1, math.inf),
        ([], 2, math.inf),
    ],
)
def test_median_counts_a_failure_as_larger_than_any_value(
    values: list[float], failures: int, expected: float
) -> None:
    assert median_counting_failures(values, failures) == expected


def test_median_of_nothing_is_nothing() -> None:
    assert median_counting_failures([], 0) is None


def test_median_refuses_a_non_finite_value() -> None:
    with pytest.raises(ValueError, match="finite"):
        median_counting_failures([1.0, math.inf])
