"""Body length and response number rules of the robot bridge adapter."""

from __future__ import annotations

import json
import math
from types import ModuleType
from typing import Any

import pytest

LIMIT = 64 * 1024 * 1024


@pytest.mark.parametrize(
    ("header", "length"),
    [(None, 0), ("0", 0), ("17", 17), (" 42 ", 42), ("007", 7), (str(LIMIT), LIMIT)],
)
def test_declared_length(payload: ModuleType, header: str | None, length: int) -> None:
    assert payload.declared_body_length(header) == length


@pytest.mark.parametrize("header", [str(LIMIT + 1), "70000000", "9" * 40])
def test_oversized_body_is_refused_before_it_is_read(payload: ModuleType, header: str) -> None:
    with pytest.raises(payload.ApiError) as info:
        payload.declared_body_length(header)
    error = info.value
    assert (error.code, error.status, error.affected) == ("PAYLOAD_TOO_LARGE", 413, "body")
    assert str(LIMIT) in error.message
    assert header in error.message
    assert error.recoverable is True


@pytest.mark.parametrize(
    ("header", "fragment"),
    [
        ("-1", "negative"),
        ("-70000000", "negative"),
        ("", "not a number"),
        ("abc", "not a number"),
        ("1.5", "not a number"),
        ("1e3", "not a number"),
        ("+5", "not a number"),
        ("12 34", "not a number"),
        ("0x10", "not a number"),
        ("\u0661\u0662", "not a number"),
        ("--1", "not a number"),
    ],
)
def test_length_that_is_not_a_count(payload: ModuleType, header: str, fragment: str) -> None:
    with pytest.raises(payload.ApiError) as info:
        payload.declared_body_length(header)
    assert (info.value.code, info.value.status, info.value.affected) == (
        "INVALID_INPUT",
        400,
        "body",
    )
    assert fragment in info.value.message


def test_non_finite_numbers_become_null(payload: ModuleType) -> None:
    value: dict[str, Any] = {
        "position_error_m": float("nan"),
        "duration_s": 1.25,
        "limits": [float("inf"), -float("inf"), 0.0, -0.0],
        "nested": {"rows": ((1.0, float("nan")), (2, "nan"))},
        "flag": True,
        "count": 3,
        "nothing": None,
    }
    cleaned = payload.finite_json(value)
    assert cleaned == {
        "position_error_m": None,
        "duration_s": 1.25,
        "limits": [None, None, 0.0, -0.0],
        "nested": {"rows": [[1.0, None], [2, "nan"]]},
        "flag": True,
        "count": 3,
        "nothing": None,
    }
    assert math.isnan(value["position_error_m"])
    with pytest.raises(ValueError, match="Out of range float"):
        json.dumps(value, allow_nan=False)
    assert json.loads(json.dumps(cleaned, allow_nan=False)) == cleaned
