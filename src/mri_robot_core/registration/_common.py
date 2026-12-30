"""Small helpers shared by the registration modules.

Nothing here is part of the public interface of :mod:`mri_robot_core.registration`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import fields
from enum import Enum
from typing import Any, TypeVar

import numpy as np

from mri_robot_core.coordinates import Matrix
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import Point

__all__ = [
    "duplicates",
    "format_mm",
    "json_safe",
    "positions_m",
    "require_frame",
    "require_setting",
    "settings_from_additional",
]

SettingsT = TypeVar("SettingsT")


def json_safe(value: Any) -> Any:
    """Convert ``value`` into plain JSON types.

    NumPy scalars and arrays become Python numbers and lists, enumerations become their
    values, tuples and sets become lists. A non-finite float becomes ``None``, because the
    result models accept finite numbers only.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, Enum):
        return json_safe(value.value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, np.bool_):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [json_safe(item) for item in sorted(value, key=str)]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    return str(value)


def format_mm(length_m: float) -> str:
    """Format a length given in metres for a message: ``1.25 mm``, or ``73.8 m`` from a metre up."""
    if abs(length_m) >= 1.0:
        return f"{length_m:.3g} m"
    return f"{length_m * 1000.0:.3g} mm"


def settings_from_additional(
    cls: type[SettingsT], additional: Mapping[str, Any], *, what: str
) -> SettingsT:
    """Build a settings dataclass from the ``additional`` mapping of a parameters record.

    Every field of ``cls`` has a default and may be overridden by a key of the same name. A
    key that is not a field, or a value of the wrong type, raises
    ``CortexNavError(INVALID_INPUT)`` naming it, so a misspelt setting is never ignored.
    Integers are accepted for float fields; booleans are accepted only for boolean fields.
    """
    defaults = cls()
    known = {field.name: getattr(defaults, field.name) for field in fields(cls)}  # type: ignore[arg-type]
    unknown = sorted(set(additional) - set(known))
    if unknown:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"Unknown {what} setting(s) {', '.join(unknown)}; the known settings are "
            f"{', '.join(sorted(known))}.",
            "parameters.additional",
            details={"unknown": unknown},
        )
    values: dict[str, Any] = {}
    for name, default in known.items():
        value = additional.get(name, default)
        if isinstance(default, bool):
            valid = isinstance(value, bool)
        elif isinstance(default, int):
            valid = isinstance(value, int) and not isinstance(value, bool)
        elif isinstance(default, float):
            valid = isinstance(value, (int, float)) and not isinstance(value, bool)
            value = float(value) if valid else value
        else:
            valid = isinstance(value, type(default))
        if not valid:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"The {what} setting {name} must be of type {type(default).__name__}; got "
                f"{value!r}.",
                f"parameters.additional.{name}",
            )
        values[name] = value
    return cls(**values)


def require_setting(ok: bool, name: str, value: Any, *, what: str) -> None:
    """Raise ``CortexNavError(INVALID_INPUT)`` when a setting is out of its allowed range."""
    if not ok:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The {what} setting {name} is out of range: {value!r}.",
            f"parameters.additional.{name}",
        )


def duplicates(values: Sequence[str]) -> list[str]:
    """Return the sorted values that occur more than once."""
    seen: set[str] = set()
    repeated: set[str] = set()
    for value in values:
        if value in seen:
            repeated.add(value)
        seen.add(value)
    return sorted(repeated)


def positions_m(points: Sequence[Point], *, name: str) -> Matrix:
    """Stack the positions of ``points`` into an ``(N, 3)`` array in metres.

    Raises ``CortexNavError(NON_FINITE_VALUE)`` naming the first point whose position is
    not finite. The models reject such values on construction; this guards objects built
    without validation.
    """
    array = np.array([point.position_m for point in points], dtype=np.float64).reshape(-1, 3)
    bad = ~np.isfinite(array).all(axis=1)
    if bad.any():
        first = points[int(np.argmax(bad))]
        raise CortexNavError(
            ErrorCode.NON_FINITE_VALUE,
            f"{name}: the position of point {first.id!r} contains a NaN or infinite value.",
            f"point:{first.id}",
            details={"point_ids": [points[int(index)].id for index in np.flatnonzero(bad)]},
        )
    return array


def require_frame(points: Sequence[Point], frame: str, *, what: str) -> None:
    """Raise ``CortexNavError(FRAME_MISMATCH)`` unless every point is expressed in ``frame``."""
    wrong = [point for point in points if point.frame != frame]
    if wrong:
        listed = ", ".join(f"{point.id} ({point.frame})" for point in wrong[:5])
        raise CortexNavError(
            ErrorCode.FRAME_MISMATCH,
            f"{what} must all be expressed in {frame!r}; {len(wrong)} are not: {listed}.",
            f"point:{wrong[0].id}",
            details={
                "expected_frame": frame,
                "found": {point.id: point.frame for point in wrong},
            },
        )
