"""Small shared helpers: JSON conversion, length formatting, settings parsing."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np
import pytest

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import RegistrationStatus
from mri_robot_core.registration._common import (
    duplicates,
    format_mm,
    json_safe,
    settings_from_additional,
)


def test_json_safe_converts_numpy_enums_and_non_finite_values():
    value = {
        "array": np.array([[1.5, 2.5], [3.5, np.inf]]),
        "scalar": np.float32(0.25),
        "count": np.int64(7),
        "flag": np.bool_(True),
        "status": RegistrationStatus.VALID,
        "tuple": (1, "a", None),
        "set": {"b", "a"},
        "nan": math.nan,
        3: "integer key",
        "other": object,
    }

    converted = json_safe(value)

    assert converted["array"] == [[1.5, 2.5], [3.5, None]]
    assert converted["scalar"] == 0.25
    assert converted["count"] == 7
    assert isinstance(converted["count"], int)
    assert converted["flag"] is True
    assert converted["status"] == "valid"
    assert converted["tuple"] == [1, "a", None]
    assert converted["set"] == ["a", "b"]
    assert converted["nan"] is None
    assert converted["3"] == "integer key"
    assert isinstance(converted["other"], str)
    json.dumps(converted, allow_nan=False)


@pytest.mark.parametrize(
    ("length_m", "text"),
    [(0.00125, "1.25 mm"), (0.042, "42 mm"), (0.5, "500 mm"), (1.0, "1 m"), (73.78, "73.8 m")],
)
def test_lengths_are_formatted_in_millimetres_below_a_metre(length_m, text):
    assert format_mm(length_m) == text


def test_duplicates_are_listed_once_and_sorted():
    assert duplicates(["b", "a", "b", "c", "a", "b"]) == ["a", "b"]
    assert duplicates(["a", "b"]) == []


@dataclass(frozen=True)
class _Settings:
    ratio: float = 0.5
    count: int = 3
    enabled: bool = True
    mode: str = "fast"


def test_settings_take_overrides_and_keep_defaults():
    settings = settings_from_additional(_Settings, {"ratio": 1, "mode": "slow"}, what="test")

    assert settings == _Settings(ratio=1.0, mode="slow")
    assert isinstance(settings.ratio, float)


@pytest.mark.parametrize(
    "additional",
    [
        {"ratios": 0.1},
        {"ratio": "0.1"},
        {"ratio": True},
        {"count": 2.0},
        {"count": True},
        {"enabled": 1},
        {"mode": 3},
    ],
)
def test_settings_reject_unknown_names_and_wrong_types(additional):
    with pytest.raises(CortexNavError) as caught:
        settings_from_additional(_Settings, additional, what="test")

    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert next(iter(additional)) in str(caught.value)
