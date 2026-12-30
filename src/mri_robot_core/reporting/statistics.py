"""Summary statistics for result tables.

Rules
-----
* **Nothing is dropped.** A case that produced no value (a failed registration, a frame
  that was not accepted) is a *failure*. Failures are counted next to the values, and in a
  median that decides a gate each failure counts as larger than every measured value
  (:func:`median_counting_failures`), so leaving difficult cases unsolved can only make a
  result worse.
* **Median, minimum and maximum** are given for any sample of one value or more.
* **p50 and p95** are given only for :data:`PERCENTILE_MIN_SAMPLES` values or more. With
  fewer than twenty values the 95th percentile lies above the second-largest value and is
  set by the single largest one, so it would be the maximum under another name; the
  maximum is reported instead. Percentiles use linear interpolation between order
  statistics (NumPy's default).
* **Worst cases** are named by id, largest value first, so a tail can be traced to its case.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

__all__ = [
    "PERCENTILE_MIN_SAMPLES",
    "Summary",
    "WorstCase",
    "median_counting_failures",
    "summarize",
]

PERCENTILE_MIN_SAMPLES: Final = 20
"""Fewest values for which p50 and p95 are reported."""


@dataclass(frozen=True)
class WorstCase:
    """A case id with its value."""

    case_id: str
    value: float


@dataclass(frozen=True)
class Summary:
    """Summary of one quantity over a set of cases.

    ``count`` is the number of values and ``failures`` the number of cases without one.
    Every statistic is ``None`` when it is not supported by the sample: all of them with no
    values, ``p50`` and ``p95`` below :data:`PERCENTILE_MIN_SAMPLES` values.
    """

    count: int
    failures: int
    median: float | None
    p50: float | None
    p95: float | None
    minimum: float | None
    maximum: float | None
    worst: tuple[WorstCase, ...]

    @property
    def cases(self) -> int:
        """Number of cases: values and failures together."""
        return self.count + self.failures


def summarize(
    values: Sequence[float],
    case_ids: Sequence[str] | None = None,
    *,
    failures: int = 0,
    worst: int = 3,
) -> Summary:
    """Summarise ``values``; ``failures`` cases produced none.

    ``case_ids`` names the case of each value and is used for the worst-case list; without
    it the cases are named by position. Raises ``ValueError`` for a non-finite value, a
    negative failure count or ids that do not match the values.
    """
    array = np.asarray(list(values), dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("values must be a flat sequence of numbers")
    if not np.all(np.isfinite(array)):
        raise ValueError("values must be finite; record a case without a value as a failure")
    if failures < 0:
        raise ValueError("failures cannot be negative")
    ids = [str(index) for index in range(array.size)] if case_ids is None else list(case_ids)
    if len(ids) != array.size:
        raise ValueError(f"{len(ids)} case ids were given for {array.size} values")
    if array.size == 0:
        return Summary(0, failures, None, None, None, None, None, ())
    supported = array.size >= PERCENTILE_MIN_SAMPLES
    order = np.argsort(-array, kind="stable")[: max(worst, 0)]
    return Summary(
        count=int(array.size),
        failures=failures,
        median=float(np.median(array)),
        p50=float(np.percentile(array, 50)) if supported else None,
        p95=float(np.percentile(array, 95)) if supported else None,
        minimum=float(array.min()),
        maximum=float(array.max()),
        worst=tuple(WorstCase(ids[int(index)], float(array[int(index)])) for index in order),
    )


def median_counting_failures(values: Sequence[float], failures: int = 0) -> float | None:
    """Median of ``values`` with each failure counted as larger than any value.

    Returns ``None`` when there are neither values nor failures and ``math.inf`` when the
    median falls on a failure. With an even number of cases the median is the mean of the
    two middle ones, so it is infinite as soon as the upper one is a failure.
    """
    array = np.sort(np.asarray(list(values), dtype=np.float64))
    if not np.all(np.isfinite(array)):
        raise ValueError("values must be finite; record a case without a value as a failure")
    if failures < 0:
        raise ValueError("failures cannot be negative")
    total = array.size + failures
    if total == 0:
        return None
    upper = total // 2
    lower = upper if total % 2 else upper - 1
    if upper >= array.size:
        return math.inf
    return float((array[lower] + array[upper]) / 2.0)
