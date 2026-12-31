"""Numbers as the interface shows them.

The service speaks metres and radians; people read millimetres and degrees. Every function
here takes the service's unit and returns text in the display unit, with a fixed number of
decimals so that a column of values lines up on the decimal point when it is right-aligned
in a fixed-width font. The unit itself is not part of the text: it belongs in the column
header or beside the value, where the caller puts it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from .units import MM_PER_M

__all__ = [
    "MISSING",
    "age",
    "age_ms",
    "align",
    "angle_deg",
    "byte_size",
    "fixed",
    "index",
    "length_mm",
    "limit_ms",
    "matrix_lines",
    "percent",
    "point_mm",
    "utc_display",
]

MISSING = "\u2014"
"""Shown where there is no value: an em dash, never a zero."""


def fixed(value: float | None, decimals: int) -> str:
    """Format ``value`` with exactly ``decimals`` decimals; ``MISSING`` when there is none.

    A value that rounds to zero is written without a sign, so "-0.00" never appears.
    """
    if value is None or not math.isfinite(value):
        return MISSING
    text = f"{value:.{decimals}f}"
    if float(text) == 0.0:
        text = text.lstrip("-")
    return text


def length_mm(value_m: float | None, decimals: int = 2) -> str:
    """Format a length given in metres as millimetres."""
    return fixed(None if value_m is None else value_m * MM_PER_M, decimals)


def angle_deg(value_rad: float | None, decimals: int = 2) -> str:
    """Format an angle given in radians as degrees."""
    return fixed(None if value_rad is None else math.degrees(value_rad), decimals)


def index(value: float | None, decimals: int = 1) -> str:
    """Format a continuous voxel index (no unit)."""
    return fixed(value, decimals)


def percent(fraction: float | None, decimals: int = 0) -> str:
    """Format a fraction between 0 and 1 as a percentage, with the sign."""
    if fraction is None or not math.isfinite(fraction):
        return MISSING
    return f"{fraction * 100.0:.{decimals}f} %"


def align(values: Sequence[str]) -> list[str]:
    """Pad the texts on the left to one width, so that they line up on the right."""
    width = max((len(value) for value in values), default=0)
    return [value.rjust(width) for value in values]


def point_mm(position_m: Sequence[float] | None, decimals: int = 2) -> tuple[str, str, str]:
    """Format a position given in metres as three millimetre texts of equal width."""
    if position_m is None:
        return (MISSING, MISSING, MISSING)
    x, y, z = align([length_mm(component, decimals) for component in position_m])
    return (x, y, z)


def age(seconds: float | None) -> str:
    """Format an age or duration given in seconds, with its unit.

    Below one second in milliseconds, below two minutes in seconds, then minutes and hours.
    """
    if seconds is None or not math.isfinite(seconds):
        return MISSING
    seconds = max(0.0, seconds)
    if seconds < 1.0:
        return f"{seconds * 1000.0:.0f} ms"
    if seconds < 120.0:
        return f"{seconds:.1f} s"
    minutes = seconds / 60.0
    if minutes < 120.0:
        return f"{minutes:.0f} min"
    return f"{minutes / 60.0:.1f} h"


def limit_ms(limit_s: float) -> str:
    """Format an age limit given in seconds as milliseconds, with every digit it has."""
    return f"{limit_s * 1000.0:.10g}"


def age_ms(age_s: float, limit_s: float) -> str:
    """Format an age in milliseconds so that the number never contradicts its limit.

    Both arguments are seconds. An age above the limit is rounded up and any other age
    down to a whole millisecond, so that 250.3 ms against a limit of 250 ms reads 251 and
    249.7 ms reads 249.
    """
    value = max(0.0, age_s) * 1000.0
    if age_s > limit_s:
        # With a limit that is not a whole number the next whole number is above it too.
        return str(math.ceil(value))
    return str(math.floor(value))


def byte_size(size_bytes: int | None) -> str:
    """Format a file size given in bytes, with its unit."""
    if size_bytes is None:
        return MISSING
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024**2:
        return f"{size_bytes / 1024.0:.1f} kB"
    if size_bytes < 1024**3:
        return f"{size_bytes / 1024.0**2:.1f} MB"
    return f"{size_bytes / 1024.0**3:.1f} GB"


def utc_display(timestamp_utc: Any) -> str:
    """Shorten an ISO UTC timestamp to ``YYYY-MM-DD HH:MM:SS UTC`` for display."""
    if not isinstance(timestamp_utc, str) or len(timestamp_utc) < 19:
        return MISSING
    return f"{timestamp_utc[:10]} {timestamp_utc[11:19]} UTC"


def matrix_lines(matrix_m: Any, *, voxel_affine: bool = False) -> list[str]:
    """Format a 4x4 matrix given in metres as four aligned lines with lengths in millimetres.

    For a rigid transform the rotation block has no unit (six decimals) and the last column
    is the translation in millimetres (three decimals). For a voxel affine
    (``voxel_affine=True``) the first three columns are millimetres per index step as well.
    """
    rows = [[float(value) for value in row] for row in matrix_m]
    if len(rows) != 4 or any(len(row) != 4 for row in rows):
        raise ValueError("a transform matrix is 4x4")
    columns: list[list[str]] = []
    for column in range(4):
        texts = []
        for row in range(4):
            value = rows[row][column]
            if row == 3:
                texts.append(fixed(value, 0))
            elif column == 3:
                texts.append(fixed(value * MM_PER_M, 3))
            elif voxel_affine:
                texts.append(fixed(value * MM_PER_M, 6))
            else:
                texts.append(fixed(value, 6))
        columns.append(align(texts))
    return ["  ".join(columns[column][row] for column in range(4)) for row in range(4)]
