"""NIfTI import and export.

Supported: 3D scalar real-valued ``.nii`` and ``.nii.gz`` volumes (NIfTI-1 and NIfTI-2,
single file) with orthogonal axes. Oblique directions, unequal spacings and left-handed
index spaces are ordinary and accepted. The array is kept in the file's index order
(``data_ijk[i, j, k]`` is the file's voxel ``(i, j, k)``); it is never reoriented.

Affine policy
-------------
A NIfTI header can carry two voxel-to-world matrices, the qform and the sform, each valid
when its code is greater than zero.

* Only one is valid: it is used.
* Both are valid and agree: the sform is used. "Agree" means that the two matrices place
  every corner voxel of the volume within ``affine_agreement_tolerance_m`` of each other
  (default 1e-5 m). A consistent header disagrees by far less, because the qform is stored
  as a single-precision quaternion.
* Both are valid and disagree: an unattended import is rejected with ``AMBIGUOUS_AFFINE``.
  The caller chooses with ``ImportPolicy.affine_selection`` (``sform`` or ``qform``); the
  choice is returned in the import policy and recorded as a non-automatic decision.
* Neither is valid: the file does not say how voxels map to anatomy. The import is rejected
  with ``UNSUPPORTED_IMAGE``; an orientation is never guessed.

Units policy
------------
The header's spatial unit (metre, millimetre or micrometre) is honoured. An unknown unit is
rejected with ``UNKNOWN_SPATIAL_UNITS`` unless ``ImportPolicy.unit_override`` names one. An
override always wins, also over a declared unit, and is recorded as a non-automatic
decision. Whatever the source of the unit, a voxel spacing outside the plausible range is
rejected with ``UNIT_MISMATCH`` (see :mod:`mri_robot_core.image_io.canonical`).

Intensity policy
----------------
``value = stored * scl_slope + scl_inter``. Without scaling (slope 0 or NaN, which the
format defines as "no scaling", or slope 1 with intercept 0) the stored dtype is kept.
With scaling the result is ``float64``. Non-finite voxels are rejected with
``NON_FINITE_VALUE``; they are never replaced.

Rejected with ``UNSUPPORTED_IMAGE``: 4D and higher-dimensional data with more than one
volume, vector and RGB data, complex data, extended-precision floats, 2D images, sheared
geometry, two-file (``.hdr``/``.img``) images.

Privacy: free-text header fields (``descrip``, ``aux_file``, ``intent_name``, ``db_name``)
are never read into the result, and file names never appear in errors or metadata.
"""

from __future__ import annotations

import gzip
import io
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, Literal

import nibabel as nib
import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import JsonValue

from mri_robot_core.coordinates import Matrix, affine_ras_m_to_ras_mm, require_affine
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io.canonical import (
    DEFAULT_MAX_SPACING_M,
    DEFAULT_MIN_SPACING_M,
    DEFAULT_SHEAR_TOLERANCE,
    METRES_PER_UNIT,
    apply_rescale,
    check_grid_geometry,
    ras_affine_to_metres,
    resolve_settings,
)
from mri_robot_core.image_io.volume import (
    ImportedVolume,
    canonical_voxels,
    max_corner_distance_m,
)
from mri_robot_core.models import (
    AffineSelection,
    AnatomicalConvention,
    ImportDecision,
    ImportPolicy,
    SpatialUnit,
    VolumeFormat,
)

__all__ = [
    "DEFAULT_AFFINE_AGREEMENT_TOLERANCE_M",
    "NIFTI_SETTING_DEFAULTS",
    "is_nifti_path",
    "nifti_bytes",
    "read_nifti",
    "write_nifti",
]

DEFAULT_AFFINE_AGREEMENT_TOLERANCE_M: Final[float] = 1e-5
"""Largest corner displacement, in metres, between a qform and an sform that still count as
the same geometry. Single-precision round-off of a consistent header is below 1e-6 m."""

NIFTI_SETTING_DEFAULTS: Final[dict[str, float]] = {
    "affine_agreement_tolerance_m": DEFAULT_AFFINE_AGREEMENT_TOLERANCE_M,
    "shear_tolerance": DEFAULT_SHEAR_TOLERANCE,
    "min_spacing_m": DEFAULT_MIN_SPACING_M,
    "max_spacing_m": DEFAULT_MAX_SPACING_M,
}
"""Numeric settings of the NIfTI importer and their defaults. ``ImportPolicy.settings`` may
override any of them."""

_AFFECTED: Final = "nifti_file"

_UNIT_FROM_HEADER: Final[dict[str, SpatialUnit]] = {
    "meter": SpatialUnit.METRE,
    "mm": SpatialUnit.MILLIMETRE,
    "micron": SpatialUnit.MICROMETRE,
    "unknown": SpatialUnit.UNKNOWN,
}

_NIFTI_UNIT_NAME: Final[dict[SpatialUnit, str]] = {
    SpatialUnit.METRE: "meter",
    SpatialUnit.MILLIMETRE: "mm",
    SpatialUnit.MICROMETRE: "micron",
}


def is_nifti_path(path: str | Path) -> bool:
    """True when the file name ends in ``.nii`` or ``.nii.gz`` (case-insensitive)."""
    name = Path(path).name.lower()
    return name.endswith(".nii") or name.endswith(".nii.gz")


def _unsupported(message: str, *, action: str | None = None, **details: Any) -> CortexNavError:
    return CortexNavError(
        ErrorCode.UNSUPPORTED_IMAGE, message, _AFFECTED, action=action, details=details
    )


def _load(path: Path) -> Any:
    if not path.is_file():
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            "The NIfTI file does not exist or is not a regular file.",
            _AFFECTED,
            action="Check the path of the image file.",
        )
    if not is_nifti_path(path):
        raise _unsupported(
            "The file name does not end in .nii or .nii.gz. Only single-file NIfTI images are "
            "imported through this path.",
            action="Convert the image to a single .nii or .nii.gz file.",
        )
    # Library exceptions are not chained to the errors raised here: their text can quote
    # the file's path.
    try:
        image = nib.load(str(path))
    except Exception as exc:
        raise _unsupported(
            f"The file cannot be read as NIfTI ({type(exc).__name__}).",
            action="Check that the file is a complete, uncorrupted NIfTI image.",
        ) from None
    if not isinstance(image, nib.Nifti1Image):
        raise _unsupported(
            f"The file was recognised as {type(image).__name__}, not as a single-file NIfTI image.",
            action="Convert the image to a single .nii or .nii.gz file.",
        )
    return image


def _check_voxel_type(header: Any) -> np.dtype[Any]:
    dtype = np.dtype(header.get_data_dtype())
    if dtype.kind == "c":
        raise _unsupported(
            f"The image is complex-valued ({dtype}). Only real-valued scalar images are supported.",
            action="Export the magnitude (or another real-valued component) and import that.",
            dtype=str(dtype),
        )
    if dtype.kind == "V" or dtype.names is not None:
        raise _unsupported(
            "The image stores several components per voxel (RGB or another vector type). "
            "Only scalar images are supported.",
            action="Extract a single scalar component and import that.",
            dtype=str(dtype),
        )
    if dtype.kind not in "iuf" or dtype.itemsize > 8:
        raise _unsupported(
            f"Voxel type {dtype} is not supported.",
            action="Convert the image to a real-valued scalar type such as int16 or float32.",
            dtype=str(dtype),
        )
    return dtype


def _check_dimensions(shape: tuple[int, ...]) -> tuple[bool, tuple[int, int, int]]:
    """Return whether trailing singleton axes are present, and the 3D shape."""
    if len(shape) < 3:
        raise _unsupported(
            f"The image has {len(shape)} dimension(s) with shape {shape}; a 3D volume is required.",
            shape=list(shape),
        )
    extra = shape[3:]
    if any(size != 1 for size in extra):
        if len(shape) >= 5 and shape[4] > 1:
            kind = f"a vector image with {shape[4]} components per voxel"
            action = "Extract a single scalar component and import that."
        else:
            kind = f"a 4D image with {shape[3]} volumes"
            action = "Extract a single 3D volume (one time point) and import that."
        raise _unsupported(
            f"The image is {kind} (shape {shape}). Only 3D scalar volumes are supported.",
            action=action,
            shape=list(shape),
        )
    return bool(extra), (int(shape[0]), int(shape[1]), int(shape[2]))


def _read_form(header: Any, which: Literal["qform", "sform"]) -> tuple[Matrix | None, int, str]:
    """Return ``(matrix or None, code, note)`` for the qform or the sform."""
    code = int(header[f"{which}_code"])
    if code <= 0:
        return None, code, "not set (code 0)"
    try:
        matrix, _ = (
            header.get_qform(coded=True) if which == "qform" else header.get_sform(coded=True)
        )
    except Exception as exc:
        return None, code, f"unreadable ({type(exc).__name__})"
    if matrix is None:
        return None, code, "not set"
    array = np.array(matrix, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        return None, code, "contains non-finite values"
    return array, code, "valid"


def _declared_unit(header: Any) -> tuple[SpatialUnit, str]:
    name = str(header.get_xyzt_units()[0])
    return _UNIT_FROM_HEADER.get(name, SpatialUnit.UNKNOWN), name


def _choose_unit(
    declared: SpatialUnit, declared_name: str, policy: ImportPolicy
) -> tuple[SpatialUnit, ImportDecision]:
    override = policy.unit_override
    if override is not None:
        return override, ImportDecision(
            topic="units",
            choice=override.value,
            reason=f"Unit override supplied; the header declares {declared_name!r}.",
            automatic=False,
        )
    if declared is SpatialUnit.UNKNOWN:
        raise CortexNavError(
            ErrorCode.UNKNOWN_SPATIAL_UNITS,
            "The NIfTI header does not declare a spatial unit (xyzt_units is "
            f"{declared_name!r}), so voxel sizes could be metres, millimetres or micrometres.",
            _AFFECTED,
            details={"declared": declared_name},
        )
    return declared, ImportDecision(
        topic="units",
        choice=declared.value,
        reason="Spatial unit declared in the header.",
        automatic=True,
    )


def _form_difference_m(
    qform: Matrix | None, sform: Matrix | None, unit: SpatialUnit, shape_ijk: tuple[int, int, int]
) -> float | None:
    """Largest distance in metres between where the qform and the sform put a corner voxel.

    ``None`` when only one of them is usable; infinity when they cannot be compared.
    """
    if qform is None or sform is None:
        return None
    factor = METRES_PER_UNIT[unit]
    scale = np.diag([factor, factor, factor, 1.0])
    try:
        return max_corner_distance_m(scale @ qform, scale @ sform, shape_ijk)
    except CortexNavError:
        return math.inf


def _choose_affine(
    header: Any,
    shape_ijk: tuple[int, int, int],
    unit: SpatialUnit,
    policy: ImportPolicy,
    tolerance_m: float,
) -> tuple[Matrix, str, ImportDecision, dict[str, JsonValue]]:
    """Apply the affine policy. Returns the matrix in file units, its name, the decision and
    the header facts worth keeping."""
    qform, qcode, qnote = _read_form(header, "qform")
    sform, scode, snote = _read_form(header, "sform")
    notes = {"qform": qnote, "sform": snote}
    selection = policy.affine_selection
    if qform is None and sform is None:
        raise _unsupported(
            f"Neither the qform ({qnote}) nor the sform ({snote}) is usable, so the file does "
            "not say how voxels map to anatomical coordinates. The orientation is never "
            "guessed.",
            action="Write a valid sform or qform into the header with the tool that produced "
            "the image, then import it again.",
            qform_code=qcode,
            sform_code=scode,
        )
    difference_m = _form_difference_m(qform, sform, unit, shape_ijk)
    facts: dict[str, JsonValue] = {
        "qform_code": qcode,
        "sform_code": scode,
        "qform_status": qnote,
        "sform_status": snote,
        "qform_from_voxel_file_units": None if qform is None else qform.tolist(),
        "sform_from_voxel_file_units": None if sform is None else sform.tolist(),
        "qform_sform_max_difference_m": (
            difference_m if difference_m is not None and math.isfinite(difference_m) else None
        ),
    }
    # Automatic selection prefers the sform and falls back to the qform when the sform is
    # not usable. An explicit selection is taken as given.
    use_qform = selection is AffineSelection.QFORM or (
        selection is AffineSelection.AUTOMATIC and sform is None
    )
    name, other = ("qform", "sform") if use_qform else ("sform", "qform")
    chosen = qform if use_qform else sform
    if chosen is None:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The {name} was selected, but in this file it is {notes[name]}.",
            f"{_AFFECTED}.import_policy.affine_selection",
            action="Select the other affine, or use automatic selection.",
            details={"qform_code": qcode, "sform_code": scode},
        )
    if selection is not AffineSelection.AUTOMATIC:
        detail = (
            "the other affine is not usable"
            if difference_m is None
            else f"qform and sform differ by up to {difference_m * 1000.0:.4g} mm"
        )
        reason, automatic = f"Selected explicitly; {detail}.", False
    elif difference_m is None:
        reason, automatic = f"Only the {name} is usable; the {other} is {notes[other]}.", True
    elif difference_m > tolerance_m:
        raise CortexNavError(
            ErrorCode.AMBIGUOUS_AFFINE,
            "The qform and the sform are both valid but describe different geometry: they "
            f"place a corner voxel up to {difference_m * 1000.0:.4g} mm apart (tolerance "
            f"{tolerance_m * 1000.0:g} mm). An unattended import cannot tell which one is "
            "right.",
            _AFFECTED,
            details={
                "max_difference_m": difference_m if math.isfinite(difference_m) else None,
                "tolerance_m": tolerance_m,
                "qform_code": qcode,
                "sform_code": scode,
            },
        )
    else:
        reason = (
            f"qform and sform agree within {difference_m * 1000.0:.3g} mm (tolerance "
            f"{tolerance_m * 1000.0:g} mm); the sform is used."
        )
        automatic = True
    decision = ImportDecision(topic="affine", choice=name, reason=reason, automatic=automatic)
    return chosen, name, decision, facts


def _read_scaling(image: Any) -> tuple[float, float]:
    """Return the slope and intercept of the file's intensity scaling.

    NiBabel moves ``scl_slope`` and ``scl_inter`` from the header to the data proxy when it
    loads a file, and reports a slope of 1 and an intercept of 0 when the header defines no
    scaling (a slope of zero or NaN).
    """
    try:
        slope, intercept = float(image.dataobj.slope), float(image.dataobj.inter)
    except (AttributeError, TypeError, ValueError) as exc:
        raise _unsupported(
            f"The intensity scaling in the header is not usable ({type(exc).__name__}).",
            action="Rewrite the image with a finite scl_slope and scl_inter.",
        ) from None
    if not (math.isfinite(slope) and math.isfinite(intercept)):
        raise _unsupported(
            "The intensity scaling in the header is not finite.",
            action="Rewrite the image with a finite scl_slope and scl_inter.",
        )
    return slope, intercept


def _read_stored(image: Any, shape_ijk: tuple[int, int, int]) -> NDArray[Any]:
    try:
        stored = np.asanyarray(image.dataobj.get_unscaled())
    except Exception as exc:
        raise _unsupported(
            f"The voxel data cannot be read ({type(exc).__name__}); the file may be truncated.",
            action="Check that the file is a complete, uncorrupted NIfTI image.",
        ) from None
    return stored.reshape(shape_ijk)


def read_nifti(path: str | Path, policy: ImportPolicy | None = None) -> ImportedVolume:
    """Import a 3D scalar NIfTI volume and return it in canonical form.

    ``policy`` carries the affine selection, an optional unit override and numeric settings
    (see :data:`NIFTI_SETTING_DEFAULTS`); without one, the import is unattended. The module
    docstring states the affine, units and intensity policies.

    The result's ``original_affine_from_voxel`` is the chosen header affine, RAS in the
    file's unit. ``affine_ras_m_from_voxel`` is the same matrix with its output in metres.

    Raises ``CortexNavError`` with one of: ``NOT_FOUND``, ``UNSUPPORTED_IMAGE``,
    ``AMBIGUOUS_AFFINE``, ``UNKNOWN_SPATIAL_UNITS``, ``UNIT_MISMATCH``, ``NON_FINITE_VALUE``,
    ``INVALID_INPUT`` (a bad setting, or a selected affine the file does not have). Nothing
    is returned when an error is raised.
    """
    policy = ImportPolicy() if policy is None else policy
    settings = resolve_settings(policy, NIFTI_SETTING_DEFAULTS, affected=_AFFECTED)
    numbers: Mapping[str, Any] = settings
    image = _load(Path(path))
    header = image.header
    stored_dtype = _check_voxel_type(header)
    full_shape = tuple(int(size) for size in header.get_data_shape())
    squeezed, shape_ijk = _check_dimensions(full_shape)
    declared, declared_name = _declared_unit(header)
    unit, unit_decision = _choose_unit(declared, declared_name, policy)
    affine_file, affine_name, affine_decision, facts = _choose_affine(
        header,
        shape_ijk,
        unit,
        policy,
        float(numbers["affine_agreement_tolerance_m"]),
    )
    affine_ras_m = check_grid_geometry(
        ras_affine_to_metres(affine_file, unit),
        settings=settings,
        affected=_AFFECTED,
        unsupported_code=ErrorCode.UNSUPPORTED_IMAGE,
        unit_note=f"The unit in use is {unit.value!r} ({unit_decision.reason})",
        unit_action="Supply a unit override naming the unit the file's coordinates are really "
        "in, and import the volume again.",
    )
    slope, intercept = _read_scaling(image)
    stored = _read_stored(image, shape_ijk)
    scaled = slope != 1.0 or intercept != 0.0
    data = canonical_voxels(apply_rescale(stored, slope, intercept), affected=_AFFECTED)

    decisions = [affine_decision, unit_decision]
    decisions.append(
        ImportDecision(
            topic="intensity_scaling",
            choice="applied" if scaled else "none",
            reason=(
                f"value = stored * {slope:.9g} + {intercept:.9g}, computed in float64."
                if scaled
                else "The header defines no scaling; the stored voxel type is kept."
            ),
            automatic=True,
        )
    )
    if squeezed:
        decisions.append(
            ImportDecision(
                topic="dimensions",
                choice="3D",
                reason=f"Trailing axes of length 1 were dropped from shape {full_shape}.",
                automatic=True,
            )
        )
    decisions.append(
        ImportDecision(
            topic="index_order",
            choice="file order",
            reason="data_ijk[i, j, k] is the file's voxel (i, j, k); no axis was flipped or "
            "permuted.",
            automatic=True,
        )
    )
    metadata: dict[str, JsonValue] = {
        "format": "NIfTI-2" if isinstance(image, nib.Nifti2Image) else "NIfTI-1",
        "stored_dtype": stored_dtype.newbyteorder("=").name,
        "stored_shape": list(full_shape),
        "affine_used": affine_name,
        "declared_spatial_unit": declared_name,
        "pixdim_file_units": [float(value) for value in header.get_zooms()[:3]],
        "scl_slope": slope,
        "scl_inter": intercept,
        "intensity_scaling_applied": scaled,
        "index_order": "data_ijk[i, j, k] is the file's voxel (i, j, k)",
        **facts,
    }
    return ImportedVolume(
        data_ijk=data,
        affine_ras_m_from_voxel=affine_ras_m,
        source_format=VolumeFormat.NIFTI,
        original_convention=AnatomicalConvention.RAS,
        original_units=declared,
        original_affine_from_voxel=require_affine(affine_file, name=affine_name),
        import_policy=ImportPolicy(
            affine_selection=policy.affine_selection,
            unit_override=policy.unit_override,
            settings=settings,
        ),
        import_decisions=tuple(decisions),
        metadata=metadata,
    )


# --------------------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------------------


def nifti_bytes(
    data_ijk: ArrayLike,
    affine_ras_m_from_voxel: ArrayLike,
    *,
    form_code: Literal["scanner", "aligned"] = "scanner",
) -> bytes:
    """Return an uncompressed single-file NIfTI-1 image as bytes.

    The header declares millimetres and carries the same matrix as both sform and qform
    (code ``scanner`` for an acquired image, ``aligned`` for a derived one). No intensity
    scaling is written and the voxel type is the array's own. The array is written in core
    order, so reading the file back gives the same ``data_ijk``.

    NIfTI-1 stores the sform in single precision and the qform as a single-precision
    quaternion, so the geometry read back differs from ``affine_ras_m_from_voxel`` by
    round-off: about 1e-8 m for a head-sized volume. The voxel values are exact. The bytes
    depend only on the arguments.
    """
    data = canonical_voxels(data_ijk, affected="data_ijk")
    affine_mm = affine_ras_m_to_ras_mm(affine_ras_m_from_voxel, name="affine_ras_m_from_voxel")
    image = nib.Nifti1Image(data, affine_mm, dtype=data.dtype)
    header = image.header
    header.set_data_dtype(data.dtype)
    header.set_xyzt_units(xyz=_NIFTI_UNIT_NAME[SpatialUnit.MILLIMETRE])
    header.set_sform(affine_mm, code=form_code)
    header.set_qform(affine_mm, code=form_code)
    return bytes(image.to_bytes())


def write_nifti(
    path: str | Path,
    data_ijk: ArrayLike,
    affine_ras_m_from_voxel: ArrayLike,
    *,
    form_code: Literal["scanner", "aligned"] = "scanner",
) -> None:
    """Write a canonical volume to ``path`` as ``.nii`` or ``.nii.gz``.

    See :func:`nifti_bytes` for what is written and with what precision. A ``.nii.gz`` file
    is compressed without a timestamp or file name in the gzip header, so equal inputs give
    byte-identical files.

    Raises ``CortexNavError(INVALID_INPUT)`` when ``path`` does not end in ``.nii`` or
    ``.nii.gz``, and as :func:`~mri_robot_core.image_io.volume.canonical_voxels` for an
    array that cannot be stored.
    """
    target = Path(path)
    if not is_nifti_path(target):
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            "A NIfTI file name must end in .nii or .nii.gz.",
            "nifti_file",
        )
    payload = nifti_bytes(data_ijk, affine_ras_m_from_voxel, form_code=form_code)
    if target.name.lower().endswith(".gz"):
        buffer = io.BytesIO()
        with gzip.GzipFile(filename="", fileobj=buffer, mode="wb", compresslevel=6, mtime=0) as gz:
            gz.write(payload)
        payload = buffer.getvalue()
    target.write_bytes(payload)
