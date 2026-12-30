"""Checks and conversions shared by the NIfTI and DICOM importers.

Both importers end the same way: a voxel-to-world affine in RAS metres that has to describe
an orthogonal grid of plausible size, and a voxel array that has to be finite and of a
supported type. The rules live here so that the two formats cannot drift apart.

Geometry rules
--------------
* **Orthogonal axes.** The largest cosine between two voxel axes must not exceed the
  ``shear_tolerance`` setting. The default is
  :data:`mri_robot_core.coordinates.ORTHONORMALIZE_MAX_DRIFT` (1e-4, about 0.006 degrees):
  the amount the core accepts as numerical drift of a rotation. Anything larger is a real
  shear, for example a gantry tilt stored in the affine, and is refused.
* **Plausible spacing.** Every voxel spacing must lie between ``min_spacing_m`` and
  ``max_spacing_m`` (defaults 10 micrometres and 50 millimetres). A spacing outside that
  range is almost always a length-unit error of a factor 1000 and is refused as
  ``UNIT_MISMATCH``.
* Oblique directions and unequal spacings are ordinary and accepted. A left-handed index
  space (negative determinant) is also accepted: the array is never flipped to "repair" it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from mri_robot_core.coordinates import (
    ORTHONORMALIZE_MAX_DRIFT,
    Matrix,
    require_affine,
    rigidity_report,
)
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import ImportPolicy, SpatialUnit

__all__ = [
    "DEFAULT_MAX_SPACING_M",
    "DEFAULT_MIN_SPACING_M",
    "DEFAULT_SHEAR_TOLERANCE",
    "METRES_PER_UNIT",
    "apply_rescale",
    "check_grid_geometry",
    "ras_affine_to_metres",
    "resolve_settings",
]

DEFAULT_SHEAR_TOLERANCE: Final[float] = ORTHONORMALIZE_MAX_DRIFT
"""Largest accepted cosine between two voxel axes (dimensionless)."""

DEFAULT_MIN_SPACING_M: Final[float] = 1e-5
"""Smallest plausible voxel spacing: 10 micrometres."""

DEFAULT_MAX_SPACING_M: Final[float] = 0.05
"""Largest plausible voxel spacing: 50 millimetres."""

METRES_PER_UNIT: Final[Mapping[SpatialUnit, float]] = {
    SpatialUnit.METRE: 1.0,
    SpatialUnit.MILLIMETRE: 1e-3,
    SpatialUnit.MICROMETRE: 1e-6,
}
"""Length of one file unit in metres, for every unit a file can declare."""


def resolve_settings(
    policy: ImportPolicy,
    defaults: Mapping[str, float],
    *,
    affected: str,
    text_keys: frozenset[str] = frozenset(),
) -> dict[str, JsonValue]:
    """Return the importer's settings with every default made explicit.

    ``defaults`` maps each numeric setting to its default. ``policy.settings`` may override
    any of them with a positive finite number. ``text_keys`` names settings that carry text
    (for example the selected DICOM series); they are passed through unchanged.

    Raises ``CortexNavError(INVALID_INPUT)`` for an unknown key, so that a misspelt setting
    is never ignored, and for a value that is not a positive finite number.
    """
    resolved: dict[str, JsonValue] = dict(defaults)
    for key, value in policy.settings.items():
        if key in text_keys:
            if not isinstance(value, str) or not value:
                raise CortexNavError(
                    ErrorCode.INVALID_INPUT,
                    f"The import setting {key!r} must be non-empty text.",
                    f"{affected}.import_policy.settings.{key}",
                )
            resolved[key] = value
            continue
        if key not in defaults:
            known = ", ".join(sorted([*defaults, *text_keys]))
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"Unknown import setting {key!r}. Known settings: {known}.",
                f"{affected}.import_policy.settings.{key}",
            )
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0.0
        ):
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"The import setting {key!r} must be a positive finite number; got {value!r}.",
                f"{affected}.import_policy.settings.{key}",
            )
        resolved[key] = float(value)
    return resolved


def ras_affine_to_metres(A_ras_from_voxel: Matrix, unit: SpatialUnit) -> Matrix:
    """Convert a RAS voxel affine whose output is in ``unit`` into RAS metres.

    Only the output side is scaled: ``A_ras_m_from_voxel = S @ A_ras_unit_from_voxel`` with
    ``S = diag(f, f, f, 1)`` and ``f`` the length of one unit in metres (for millimetres,
    ``S`` is :data:`mri_robot_core.coordinates.S_MM_TO_M`). The bottom row stays
    ``[0, 0, 0, 1]``. ``unit`` must be a real unit, not ``unknown``. The matrix is not
    validated here; :func:`check_grid_geometry` does that.
    """
    factor = METRES_PER_UNIT[unit]
    scaled: Matrix = np.diag([factor, factor, factor, 1.0]) @ np.asarray(A_ras_from_voxel)
    return scaled


def _fmt_mm(values_m: tuple[float, float, float]) -> str:
    return ", ".join(f"{value * 1000.0:.6g}" for value in values_m)


def check_grid_geometry(
    A_ras_m_from_voxel: Matrix,
    *,
    settings: Mapping[str, Any],
    affected: str,
    unsupported_code: ErrorCode,
    unit_note: str,
    unit_action: str,
) -> Matrix:
    """Validate a canonical voxel affine and return a ``float64`` copy.

    ``settings`` supplies ``shear_tolerance``, ``min_spacing_m`` and ``max_spacing_m``.
    ``unsupported_code`` is the format's "unsupported" code (``UNSUPPORTED_IMAGE`` or
    ``UNSUPPORTED_DICOM``). ``unit_note`` says where the length unit came from and
    ``unit_action`` what the user can do about a wrong one.

    Raises ``CortexNavError``:

    * ``unsupported_code`` when the affine is not invertible or its axes are sheared;
    * ``UNIT_MISMATCH`` when a voxel spacing is outside the plausible range.
    """
    try:
        affine = require_affine(A_ras_m_from_voxel, name="voxel affine")
    except CortexNavError as exc:
        raise CortexNavError(
            unsupported_code,
            f"The image geometry is not usable: {exc.message}",
            affected,
            details=exc.details,
        ) from exc
    report = rigidity_report(affine, name="voxel affine")
    shear_tolerance = float(settings["shear_tolerance"])
    if report.shear > shear_tolerance:
        angle_deg = math.degrees(math.asin(min(1.0, report.shear)))
        raise CortexNavError(
            unsupported_code,
            f"The image has sheared geometry: its voxel axes are {angle_deg:.4g} degrees away "
            f"from perpendicular (largest cosine between axes {report.shear:.3g}, limit "
            f"{shear_tolerance:.3g}). Only grids with orthogonal axes are supported.",
            affected,
            action="Resample the image onto a grid with orthogonal axes and import it again.",
            details={"shear": report.shear, "shear_tolerance": shear_tolerance},
        )
    spacing = report.scale_factors
    low, high = float(settings["min_spacing_m"]), float(settings["max_spacing_m"])
    if min(spacing) < low or max(spacing) > high:
        raise CortexNavError(
            ErrorCode.UNIT_MISMATCH,
            f"The voxel spacing would be ({_fmt_mm(spacing)}) mm, outside the plausible range "
            f"{low * 1000.0:g} mm to {high * 1000.0:g} mm. A value wrong by a factor of 1000 "
            f"usually means the length unit is wrong. {unit_note}",
            affected,
            action=unit_action,
            details={
                "spacing_m": list(spacing),
                "min_spacing_m": low,
                "max_spacing_m": high,
            },
        )
    return affine


def apply_rescale(
    stored: NDArray[Any], slope: float | NDArray[np.float64], intercept: float | NDArray[np.float64]
) -> NDArray[Any]:
    """Apply an intensity rescale: ``value = stored * slope + intercept``.

    With a slope of exactly 1 and an intercept of exactly 0 everywhere, the stored array is
    returned unchanged and keeps its dtype. Otherwise the result is ``float64``, computed in
    ``float64`` so that integer overflow cannot occur. ``slope`` and ``intercept`` are
    scalars or arrays that broadcast against ``stored`` (one value per slice, for example).
    """
    slope_array = np.asarray(slope, dtype=np.float64)
    intercept_array = np.asarray(intercept, dtype=np.float64)
    if np.all(slope_array == 1.0) and np.all(intercept_array == 0.0):
        return stored
    scaled: NDArray[Any] = stored.astype(np.float64) * slope_array + intercept_array
    return scaled
