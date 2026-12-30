"""DICOM import: classic single-frame MR image series.

This is a declared subset of DICOM, not general DICOM support.

Supported
---------
* SOP class *MR Image Storage* (classic, one frame per file), modality ``MR``.
* One series per import, chosen by ``SeriesInstanceUID``. Files of different series are
  never merged, whatever folder they share.
* Constant image orientation, constant pixel spacing and matrix size, regular slice spacing
  along the slice normal. Oblique orientations and unequal spacings are ordinary.
* Monochrome integer pixels, 8, 16 or 32 bits allocated, signed or unsigned.
* Transfer syntaxes in :data:`SUPPORTED_TRANSFER_SYNTAXES`: the uncompressed little-endian
  ones and RLE Lossless, which pydicom decodes itself, bit for bit.

Refused, each with a structured error
-------------------------------------
* Any other transfer syntax (JPEG, JPEG-LS, JPEG 2000 and the rest):
  ``UNSUPPORTED_TRANSFER_SYNTAX``. No decoder for them is a declared dependency of this
  project, so their pixels are never decoded.
* Enhanced multiframe MR, other multiframe objects and non-MR objects: ``UNSUPPORTED_DICOM``.
* Duplicate slice positions, missing slices, irregular spacing, slices displaced within
  their plane (a gantry-tilted or sheared stack), inconsistent orientation, spacing or
  matrix size, missing or malformed required attributes: ``UNSUPPORTED_DICOM``.
* More than one series under the path and none selected: ``AMBIGUOUS_SERIES``.

Geometry
--------
DICOM patient coordinates are LPS in millimetres. For one slice, the centre of the pixel in
row ``r`` and column ``c`` (both counted from zero) is at

    ``ImagePositionPatient + c * PixelSpacing[1] * X + r * PixelSpacing[0] * Y``

where ``X`` is the first triplet of ``ImageOrientationPatient`` (the direction along which
the column index grows, that is, along a row) and ``Y`` is the second triplet (the direction
along which the row index grows). ``PixelSpacing[0]`` is the spacing between rows and
``PixelSpacing[1]`` the spacing between columns.

Slices are sorted by the projection of ``ImagePositionPatient`` on the slice normal
``N = X x Y``. File names and ``InstanceNumber`` play no part in the order. The spacing
between slices is derived from those positions and verified: every consecutive pair must be
the same distance apart, and the stack must not drift within the slice plane.
``SliceThickness`` and ``SpacingBetweenSlices`` are recorded but never used as geometry
when positions are available.

Mapping to core indices
-----------------------
    ``i`` = column index ``c``;  ``j`` = row index ``r``;  ``k`` = slice index after sorting

so ``data_ijk[i, j, k] == pixel_array_of_slice_k[j, i]`` and ``shape_ijk`` is
``(Columns, Rows, number of slices)``. The LPS-millimetre affine has the columns
``PixelSpacing[1] * X``, ``PixelSpacing[0] * Y``, ``slice_spacing * N`` and the origin
``ImagePositionPatient`` of the first sorted slice. It is converted to RAS metres with
:func:`mri_robot_core.coordinates.affine_lps_mm_to_ras_m`. Because ``k`` grows along
``X x Y``, the index space of a DICOM import is always right-handed.

Intensity
---------
``value = stored * RescaleSlope + RescaleIntercept``, per slice. When every slice has slope
1 and intercept 0 (or none), the stored integer type is kept; otherwise the result is
``float64``. Bits above ``BitsStored`` are masked off (unsigned) or replaced by the sign
(signed).

Privacy
-------
Only the attributes in ``_HEADER_KEYWORDS`` are ever read from a file; patient, physician,
institution, date and free-text attributes are not loaded at all. A series is referred to
by its *series key*, the first 16 hexadecimal digits of the SHA-256 of its
``SeriesInstanceUID``; the UID itself, file names and paths never appear in results, errors
or metadata.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pydicom
from numpy.typing import NDArray
from pydantic import JsonValue
from pydicom.errors import InvalidDicomError
from pydicom.multival import MultiValue

from mri_robot_core.coordinates import Matrix, affine_lps_mm_to_ras_m
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io.canonical import (
    DEFAULT_MAX_SPACING_M,
    DEFAULT_MIN_SPACING_M,
    DEFAULT_SHEAR_TOLERANCE,
    apply_rescale,
    check_grid_geometry,
    resolve_settings,
)
from mri_robot_core.image_io.volume import ImportedVolume, canonical_voxels
from mri_robot_core.models import (
    AnatomicalConvention,
    CoreModel,
    ImportDecision,
    ImportPolicy,
    SpatialUnit,
    VolumeFormat,
)

__all__ = [
    "DICOM_SETTING_DEFAULTS",
    "ENHANCED_MR_IMAGE_STORAGE",
    "MR_IMAGE_STORAGE",
    "SERIES_KEY_SETTING",
    "SUPPORTED_TRANSFER_SYNTAXES",
    "DicomSeriesInfo",
    "list_dicom_series",
    "read_dicom_series",
    "series_key_for_uid",
]

MR_IMAGE_STORAGE: Final = "1.2.840.10008.5.1.4.1.1.4"
"""SOP class UID of the classic, single-frame MR image object: the one supported class."""

ENHANCED_MR_IMAGE_STORAGE: Final = "1.2.840.10008.5.1.4.1.1.4.1"
"""SOP class UID of the enhanced multiframe MR image object, which is refused."""

SUPPORTED_TRANSFER_SYNTAXES: Final[Mapping[str, str]] = {
    "1.2.840.10008.1.2": "Implicit VR Little Endian",
    "1.2.840.10008.1.2.1": "Explicit VR Little Endian",
    "1.2.840.10008.1.2.1.99": "Deflated Explicit VR Little Endian",
    "1.2.840.10008.1.2.5": "RLE Lossless",
}
"""Transfer syntaxes whose pixels are decoded. The first three store pixels uncompressed;
RLE Lossless is decoded by pydicom's own lossless decoder."""

SERIES_KEY_SETTING: Final = "dicom_series_key"
"""Key in ``ImportPolicy.settings`` that records which series was imported."""

DICOM_SETTING_DEFAULTS: Final[dict[str, float]] = {
    "orientation_tolerance": 1e-4,
    "slice_position_tolerance_m": 5e-5,
    "pixel_spacing_tolerance_m": 1e-7,
    "shear_tolerance": DEFAULT_SHEAR_TOLERANCE,
    "min_spacing_m": DEFAULT_MIN_SPACING_M,
    "max_spacing_m": DEFAULT_MAX_SPACING_M,
}
"""Numeric settings of the DICOM importer and their defaults.

* ``orientation_tolerance``: largest deviation of an orientation cosine vector from unit
  length, of two cosine vectors from perpendicular, and of any slice's orientation from the
  first slice's (dimensionless).
* ``slice_position_tolerance_m``: largest deviation of a slice from its place in a regular
  stack, along the normal or within the plane, in metres (default 0.05 mm).
* ``pixel_spacing_tolerance_m``: largest difference in ``PixelSpacing`` between slices.
* ``shear_tolerance``, ``min_spacing_m``, ``max_spacing_m``: as for every import.
"""

_HEADER_KEYWORDS: Final[tuple[str, ...]] = (
    "SeriesInstanceUID",
    "SOPClassUID",
    "Modality",
    "NumberOfFrames",
    "Rows",
    "Columns",
    "PixelSpacing",
    "ImageOrientationPatient",
    "ImagePositionPatient",
    "SliceThickness",
    "SpacingBetweenSlices",
    "BitsAllocated",
    "BitsStored",
    "HighBit",
    "PixelRepresentation",
    "SamplesPerPixel",
    "PhotometricInterpretation",
    "RescaleSlope",
    "RescaleIntercept",
    "InstanceNumber",
    "SeriesNumber",
    "ScanningSequence",
    "MRAcquisitionType",
    "EchoTime",
    "RepetitionTime",
    "MagneticFieldStrength",
)
"""The allow-list: the only attributes ever read from a DICOM file's data set. All are
technical. Nothing that names or dates a person, a physician or an institution is on it."""

_PIXEL_KEYWORDS: Final[tuple[str, ...]] = (
    "Rows",
    "Columns",
    "NumberOfFrames",
    "BitsAllocated",
    "BitsStored",
    "HighBit",
    "PixelRepresentation",
    "SamplesPerPixel",
    "PhotometricInterpretation",
    "PixelData",
)

_AFFECTED_DIRECTORY: Final = "dicom_directory"


def series_key_for_uid(series_instance_uid: str) -> str:
    """Return the series key of a ``SeriesInstanceUID``: 16 hex digits of its SHA-256.

    The key identifies a series in listings, errors and stored metadata without repeating
    the UID, which can encode a device, a date or a site.
    """
    return hashlib.sha256(str(series_instance_uid).strip().encode("utf-8")).hexdigest()[:16]


def _affected(series_key: str) -> str:
    return f"dicom_series:{series_key}"


def _unsupported(message: str, series_key: str, **details: Any) -> CortexNavError:
    return CortexNavError(
        ErrorCode.UNSUPPORTED_DICOM, message, _affected(series_key), details=details
    )


# --------------------------------------------------------------------------------------
# Reading headers
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Header:
    """The allow-listed attributes of one file, as plain Python values. ``None`` = absent."""

    path: Path
    series_uid: str
    transfer_syntax_uid: str
    sop_class_uid: str | None
    modality: str | None
    number_of_frames: int | None
    rows: int | None
    columns: int | None
    pixel_spacing_mm: tuple[float, ...] | None
    orientation: tuple[float, ...] | None
    position_mm: tuple[float, ...] | None
    slice_thickness_mm: float | None
    spacing_between_slices_mm: float | None
    bits_allocated: int | None
    bits_stored: int | None
    high_bit: int | None
    pixel_representation: int | None
    samples_per_pixel: int | None
    photometric: str | None
    rescale_slope: float | None
    rescale_intercept: float | None
    instance_number: int | None
    series_number: int | None
    scanning_sequence: str | None
    mr_acquisition_type: str | None
    echo_time_ms: float | None
    repetition_time_ms: float | None
    field_strength_t: float | None
    malformed: tuple[str, ...]


def _convert(dataset: Any, keyword: str, kind: str, malformed: list[str]) -> Any:
    """Read one attribute as ``int``, ``float``, ``str`` or a tuple of floats."""
    value = dataset.get(keyword)
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        if kind == "int":
            return int(value)
        if kind == "float":
            number = float(value)
            if not math.isfinite(number):
                raise ValueError("not finite")
            return number
        if kind == "floats":
            numbers = tuple(float(item) for item in value)
            if not all(math.isfinite(item) for item in numbers):
                raise ValueError("not finite")
            return numbers
        if isinstance(value, MultiValue):
            return "\\".join(str(item).strip() for item in value)
        return str(value).strip()
    except (TypeError, ValueError):
        malformed.append(keyword)
        return None


def _read_header(path: Path) -> _Header | None:
    """Read the allow-listed attributes of ``path``; ``None`` when it is not a DICOM image.

    A file without the DICOM preamble, without a transfer syntax or without a
    ``SeriesInstanceUID`` is not part of any image series and is skipped.
    """
    try:
        dataset = pydicom.dcmread(
            path, stop_before_pixels=True, specific_tags=list(_HEADER_KEYWORDS)
        )
    except (InvalidDicomError, OSError, EOFError, ValueError, KeyError, AttributeError):
        return None
    transfer_syntax = getattr(getattr(dataset, "file_meta", None), "TransferSyntaxUID", None)
    series_uid = dataset.get("SeriesInstanceUID")
    if transfer_syntax is None or series_uid is None or not str(series_uid).strip():
        return None
    malformed: list[str] = []

    def read(keyword: str, kind: str) -> Any:
        return _convert(dataset, keyword, kind, malformed)

    return _Header(
        path=path,
        series_uid=str(series_uid).strip(),
        transfer_syntax_uid=str(transfer_syntax),
        sop_class_uid=read("SOPClassUID", "str"),
        modality=read("Modality", "str"),
        number_of_frames=read("NumberOfFrames", "int"),
        rows=read("Rows", "int"),
        columns=read("Columns", "int"),
        pixel_spacing_mm=read("PixelSpacing", "floats"),
        orientation=read("ImageOrientationPatient", "floats"),
        position_mm=read("ImagePositionPatient", "floats"),
        slice_thickness_mm=read("SliceThickness", "float"),
        spacing_between_slices_mm=read("SpacingBetweenSlices", "float"),
        bits_allocated=read("BitsAllocated", "int"),
        bits_stored=read("BitsStored", "int"),
        high_bit=read("HighBit", "int"),
        pixel_representation=read("PixelRepresentation", "int"),
        samples_per_pixel=read("SamplesPerPixel", "int"),
        photometric=read("PhotometricInterpretation", "str"),
        rescale_slope=read("RescaleSlope", "float"),
        rescale_intercept=read("RescaleIntercept", "float"),
        instance_number=read("InstanceNumber", "int"),
        series_number=read("SeriesNumber", "int"),
        scanning_sequence=read("ScanningSequence", "str"),
        mr_acquisition_type=read("MRAcquisitionType", "str"),
        echo_time_ms=read("EchoTime", "float"),
        repetition_time_ms=read("RepetitionTime", "float"),
        field_strength_t=read("MagneticFieldStrength", "float"),
        malformed=tuple(malformed),
    )


def _scan(path: str | Path) -> tuple[dict[str, list[_Header]], int]:
    """Group the DICOM image files under ``path`` by series key.

    Returns the groups and the number of files that were not DICOM image files. Files are
    visited in sorted order so that results do not depend on the file system.
    """
    root = Path(path)
    if not root.exists():
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            "The DICOM folder does not exist.",
            _AFFECTED_DIRECTORY,
            action="Check the path of the DICOM folder.",
        )
    if not root.is_dir():
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            "A DICOM import takes the folder that holds the series, not a single file.",
            _AFFECTED_DIRECTORY,
            action="Pass the folder that contains the series' files.",
        )
    groups: dict[str, list[_Header]] = {}
    skipped = 0
    for directory, subdirectories, names in os.walk(root, followlinks=False):
        subdirectories.sort()
        for name in sorted(names):
            header = _read_header(Path(directory) / name)
            if header is None:
                skipped += 1
                continue
            groups.setdefault(series_key_for_uid(header.series_uid), []).append(header)
    return groups, skipped


# --------------------------------------------------------------------------------------
# Validating one series
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Slice:
    """One file whose required attributes are present and well formed."""

    header: _Header
    rows: int
    columns: int
    row_spacing_mm: float
    column_spacing_mm: float
    orientation: NDArray[np.float64]
    position_mm: NDArray[np.float64]
    bits_allocated: int
    bits_stored: int
    high_bit: int
    signed: bool

    @property
    def description(self) -> str:
        """The file in terms that carry no identity: its instance number, when it has one."""
        return _describe(self.header)


@dataclass(frozen=True)
class _Stack:
    """A validated series: sorted slices and the geometry derived from them."""

    slices: tuple[_Slice, ...]
    A_lps_mm_from_voxel: Matrix
    slice_positions_mm: tuple[float, ...]
    slice_spacing_mm: float
    spacing_source: str
    normal: tuple[float, float, float]
    max_position_deviation_mm: float


def _describe(header: _Header) -> str:
    if header.instance_number is None:
        return "a file without InstanceNumber"
    return f"the file with InstanceNumber {header.instance_number}"


def _check_object_class(headers: list[_Header], key: str) -> None:
    for header in headers:
        frames = header.number_of_frames
        if header.sop_class_uid == ENHANCED_MR_IMAGE_STORAGE or (frames is not None and frames > 1):
            raise _unsupported(
                "The series holds an enhanced or multiframe MR object "
                f"(SOP class {_uid_name(header.sop_class_uid)}, NumberOfFrames "
                f"{'absent' if frames is None else frames}). Only classic single-frame MR "
                "images, one slice per file, are supported.",
                key,
                sop_class_uid=header.sop_class_uid,
                number_of_frames=frames,
            )
        if header.sop_class_uid != MR_IMAGE_STORAGE or header.modality != "MR":
            raise _unsupported(
                f"The series is not an MR image series: modality {header.modality!r}, SOP "
                f"class {_uid_name(header.sop_class_uid)}. Only classic MR Image Storage "
                "objects are supported.",
                key,
                modality=header.modality,
                sop_class_uid=header.sop_class_uid,
            )


def _check_transfer_syntax(headers: list[_Header], key: str) -> None:
    for header in headers:
        uid = header.transfer_syntax_uid
        if uid not in SUPPORTED_TRANSFER_SYNTAXES:
            name = _uid_name(uid)
            raise CortexNavError(
                ErrorCode.UNSUPPORTED_TRANSFER_SYNTAX,
                f"The series uses the transfer syntax {name} ({uid}), whose pixels this "
                "project does not decode. Supported: "
                f"{', '.join(SUPPORTED_TRANSFER_SYNTAXES.values())}.",
                _affected(key),
                details={"transfer_syntax_uid": uid, "transfer_syntax_name": name},
            )


_REQUIRED: Final[tuple[tuple[str, str, int], ...]] = (
    ("rows", "Rows", 0),
    ("columns", "Columns", 0),
    ("pixel_spacing_mm", "PixelSpacing", 2),
    ("orientation", "ImageOrientationPatient", 6),
    ("position_mm", "ImagePositionPatient", 3),
    ("bits_allocated", "BitsAllocated", 0),
    ("bits_stored", "BitsStored", 0),
    ("high_bit", "HighBit", 0),
    ("pixel_representation", "PixelRepresentation", 0),
    ("samples_per_pixel", "SamplesPerPixel", 0),
    ("photometric", "PhotometricInterpretation", 0),
)
"""Required attributes: field of :class:`_Header`, DICOM keyword, and the number of values
a multi-valued attribute must have (0 for a single value)."""


def _require_attributes(header: _Header, key: str) -> _Slice:
    """Check that one file has every required attribute and return it as a slice."""
    if header.malformed:
        raise _unsupported(
            f"In {_describe(header)}, the attribute(s) {', '.join(header.malformed)} cannot "
            "be read as numbers.",
            key,
            attributes=list(header.malformed),
        )
    missing = [name for field, name, _ in _REQUIRED if getattr(header, field) is None]
    if missing:
        raise _unsupported(
            f"In {_describe(header)}, the required attribute(s) {', '.join(missing)} are missing.",
            key,
            attributes=missing,
        )
    for field, name, count in _REQUIRED:
        if count and len(getattr(header, field)) != count:
            raise _unsupported(
                f"In {_describe(header)}, {name} has {len(getattr(header, field))} value(s); "
                f"it must have {count}.",
                key,
                attributes=[name],
            )
    values: dict[str, Any] = {field: getattr(header, field) for field, _, _ in _REQUIRED}
    if values["samples_per_pixel"] != 1 or values["photometric"] != "MONOCHROME2":
        raise _unsupported(
            f"The pixels are not plain monochrome (SamplesPerPixel "
            f"{values['samples_per_pixel']}, PhotometricInterpretation "
            f"{values['photometric']!r}). Only MONOCHROME2 scalar images are supported.",
            key,
            photometric_interpretation=values["photometric"],
            samples_per_pixel=values["samples_per_pixel"],
        )
    allocated, stored, high = values["bits_allocated"], values["bits_stored"], values["high_bit"]
    representation = values["pixel_representation"]
    if (
        allocated not in (8, 16, 32)
        or not 1 <= stored <= allocated
        or high != stored - 1
        or representation not in (0, 1)
    ):
        raise _unsupported(
            f"The pixel encoding is not supported: BitsAllocated {allocated}, BitsStored "
            f"{stored}, HighBit {high}, PixelRepresentation {representation}. Supported: 8, "
            "16 or 32 bits allocated with the stored bits in the low bits.",
            key,
            bits_allocated=allocated,
            bits_stored=stored,
            high_bit=high,
        )
    if values["rows"] < 1 or values["columns"] < 1:
        raise _unsupported("Rows and Columns must both be at least 1.", key)
    if min(values["pixel_spacing_mm"]) <= 0.0:
        raise _unsupported(
            f"In {_describe(header)}, PixelSpacing is {values['pixel_spacing_mm']}; both "
            "values must be positive.",
            key,
            attributes=["PixelSpacing"],
        )
    return _Slice(
        header=header,
        rows=values["rows"],
        columns=values["columns"],
        row_spacing_mm=values["pixel_spacing_mm"][0],
        column_spacing_mm=values["pixel_spacing_mm"][1],
        orientation=np.array(values["orientation"], dtype=np.float64),
        position_mm=np.array(values["position_mm"], dtype=np.float64),
        bits_allocated=allocated,
        bits_stored=stored,
        high_bit=high,
        signed=representation == 1,
    )


def _check_consistency(slices: list[_Slice], key: str, settings: Mapping[str, Any]) -> None:
    """Every slice must share the first slice's matrix, encoding, spacing and orientation."""
    tolerance = float(settings["orientation_tolerance"])
    spacing_tolerance_mm = float(settings["pixel_spacing_tolerance_m"]) * 1000.0
    first = slices[0]
    for item in slices[1:]:
        same_format = (
            item.rows == first.rows
            and item.columns == first.columns
            and item.bits_allocated == first.bits_allocated
            and item.bits_stored == first.bits_stored
            and item.signed == first.signed
        )
        if not same_format:
            raise _unsupported(
                "The slices of the series do not share one matrix size and pixel encoding: "
                f"{item.columns} x {item.rows} px with {item.bits_stored} bits against "
                f"{first.columns} x {first.rows} px with {first.bits_stored} bits. Slices of "
                "different sizes cannot form one volume.",
                key,
                rows=[first.rows, item.rows],
                columns=[first.columns, item.columns],
            )
        deviation = float(np.max(np.abs(item.orientation - first.orientation)))
        if deviation > tolerance:
            raise _unsupported(
                "The slices of the series do not share one orientation: "
                f"ImageOrientationPatient of {item.description} differs from that of "
                f"{first.description} by {deviation:.3g} (tolerance {tolerance:g}). A series "
                "with a changing orientation is not one regular volume.",
                key,
                max_orientation_difference=deviation,
            )
        spacing_deviation = max(
            abs(item.row_spacing_mm - first.row_spacing_mm),
            abs(item.column_spacing_mm - first.column_spacing_mm),
        )
        if spacing_deviation > spacing_tolerance_mm:
            raise _unsupported(
                f"The slices of the series do not share one PixelSpacing: {item.description} "
                f"differs from {first.description} by {spacing_deviation:.3g} mm.",
                key,
                max_pixel_spacing_difference_mm=spacing_deviation,
            )


def _orientation_axes(
    first: _Slice, key: str, tolerance: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return the unit vectors ``X`` (along a row), ``Y`` (along a column) and ``N = X x Y``."""
    x_axis, y_axis = first.orientation[:3], first.orientation[3:]
    length_error = float(max(abs(np.linalg.norm(x_axis) - 1.0), abs(np.linalg.norm(y_axis) - 1.0)))
    cosine = abs(float(x_axis @ y_axis))
    if length_error > tolerance or cosine > tolerance:
        raise _unsupported(
            "ImageOrientationPatient is not a pair of perpendicular unit vectors (length "
            f"error {length_error:.3g}, cosine between them {cosine:.3g}, tolerance "
            f"{tolerance:g}).",
            key,
            length_error=length_error,
            cosine=cosine,
        )
    normal = np.cross(x_axis, y_axis)
    return x_axis, y_axis, normal / np.linalg.norm(normal)


def _single_slice_spacing(first: _Slice, key: str) -> tuple[float, str]:
    """Slice spacing of a one-slice series, which has no second position to derive it from."""
    between, thickness = first.header.spacing_between_slices_mm, first.header.slice_thickness_mm
    if between is not None and between > 0.0:
        return between, "SpacingBetweenSlices (single slice)"
    if thickness is not None and thickness > 0.0:
        return thickness, "SliceThickness (single slice)"
    raise _unsupported(
        "The series has a single slice and neither SpacingBetweenSlices nor SliceThickness, "
        "so the extent of its voxels along the slice normal is unknown.",
        key,
    )


def _check_slice_positions(
    ordered: list[_Slice],
    projections_mm: NDArray[np.float64],
    normal: NDArray[np.float64],
    key: str,
    tolerance_mm: float,
) -> tuple[float, float]:
    """Verify that the sorted slices form a regular stack along the normal.

    Returns the slice spacing and the largest deviation of a slice from its place in the
    regular stack, both in millimetres.
    """
    gaps = np.diff(projections_mm)
    closest = int(np.argmin(gaps))
    if gaps[closest] <= tolerance_mm:
        raise _unsupported(
            "Two slices of the series are at the same position along the slice normal "
            f"({ordered[closest].description} and {ordered[closest + 1].description}, "
            f"{gaps[closest]:.4g} mm apart). The series may hold several echoes, time points "
            "or repeated acquisitions, which cannot form one volume.",
            key,
            gap_mm=float(gaps[closest]),
        )
    usual = float(np.median(gaps))
    worst = int(np.argmax(np.abs(gaps - usual)))
    gap = float(gaps[worst])
    if abs(gap - usual) > tolerance_mm:
        between = f"between {ordered[worst].description} and {ordered[worst + 1].description}"
        multiple = round(gap / usual)
        if multiple >= 2 and abs(gap - multiple * usual) <= tolerance_mm * multiple:
            raise _unsupported(
                f"The series has a gap: {multiple - 1} slice(s) are missing {between} (the "
                f"gap is {gap:.4g} mm where the slice spacing is {usual:.4g} mm).",
                key,
                gap_mm=gap,
                slice_spacing_mm=usual,
                missing_slices=multiple - 1,
            )
        raise _unsupported(
            f"The slice spacing is irregular: {gap:.4g} mm {between}, where the usual spacing "
            f"is {usual:.4g} mm (tolerance {tolerance_mm:g} mm).",
            key,
            gap_mm=gap,
            slice_spacing_mm=usual,
        )
    count = len(ordered)
    spacing = float((projections_mm[-1] - projections_mm[0]) / (count - 1))
    along = np.abs(projections_mm - (projections_mm[0] + np.arange(count) * spacing))
    if float(along.max()) > tolerance_mm:
        raise _unsupported(
            "The slice spacing is irregular: the slice positions drift by up to "
            f"{float(along.max()):.4g} mm from a regular stack with spacing {spacing:.4g} mm "
            f"(tolerance {tolerance_mm:g} mm).",
            key,
            max_drift_mm=float(along.max()),
            slice_spacing_mm=spacing,
        )
    offsets = np.array([item.position_mm for item in ordered]) - ordered[0].position_mm
    in_plane = np.linalg.norm(offsets - np.outer(offsets @ normal, normal), axis=1)
    furthest = int(np.argmax(in_plane))
    if float(in_plane[furthest]) > tolerance_mm:
        raise _unsupported(
            "The slices are displaced within their plane as the stack advances: "
            f"{ordered[furthest].description} lies {float(in_plane[furthest]):.4g} mm off the "
            "line through the first slice along the slice normal (tolerance "
            f"{tolerance_mm:g} mm). A gantry-tilted or sheared stack is not supported.",
            key,
            in_plane_offset_mm=float(in_plane[furthest]),
        )
    return spacing, float(max(along.max(), in_plane.max()))


def _validate_series(headers: list[_Header], key: str, settings: Mapping[str, Any]) -> _Stack:
    """Run every header check on one series and derive its geometry. Reads no pixels."""
    _check_object_class(headers, key)
    _check_transfer_syntax(headers, key)
    slices = [_require_attributes(header, key) for header in headers]
    _check_consistency(slices, key, settings)
    x_axis, y_axis, normal = _orientation_axes(
        slices[0], key, float(settings["orientation_tolerance"])
    )
    projections = np.array([float(item.position_mm @ normal) for item in slices])
    order = np.argsort(projections, kind="stable")
    ordered = [slices[int(index)] for index in order]
    projections = projections[order]
    if len(ordered) == 1:
        spacing, source = _single_slice_spacing(ordered[0], key)
        deviation = 0.0
    else:
        tolerance_mm = float(settings["slice_position_tolerance_m"]) * 1000.0
        spacing, deviation = _check_slice_positions(ordered, projections, normal, key, tolerance_mm)
        source = "slice positions"
    first = ordered[0]
    affine = np.eye(4)
    affine[:3, 0] = first.column_spacing_mm * x_axis
    affine[:3, 1] = first.row_spacing_mm * y_axis
    affine[:3, 2] = spacing * normal
    affine[:3, 3] = first.position_mm
    return _Stack(
        slices=tuple(ordered),
        A_lps_mm_from_voxel=affine,
        slice_positions_mm=tuple(float(value) for value in projections),
        slice_spacing_mm=spacing,
        spacing_source=source,
        normal=(float(normal[0]), float(normal[1]), float(normal[2])),
        max_position_deviation_mm=deviation,
    )


def _canonical_affine(stack: _Stack, key: str, settings: Mapping[str, Any]) -> Matrix:
    return check_grid_geometry(
        affine_lps_mm_to_ras_m(stack.A_lps_mm_from_voxel, name="A_lps_mm_from_voxel"),
        settings=settings,
        affected=_affected(key),
        unsupported_code=ErrorCode.UNSUPPORTED_DICOM,
        unit_note="DICOM defines PixelSpacing and ImagePositionPatient in millimetres, so the "
        "values in these files are not millimetres.",
        unit_action="Correct the spacing and position attributes at their source; DICOM "
        "lengths are always millimetres and cannot be overridden.",
    )


# --------------------------------------------------------------------------------------
# Listing series
# --------------------------------------------------------------------------------------


class DicomSeriesInfo(CoreModel):
    """What a user needs to choose a series, from technical attributes only.

    ``series_key`` selects the series in :func:`read_dicom_series`. Lengths state their unit
    in the field name. ``supported`` says whether the series passes every header check; when
    it does not, ``unsupported_code`` and ``unsupported_reason`` say why. No name, date,
    identifier or free-text description from the files is included.
    """

    series_key: str
    series_number: int | None
    file_count: int
    modality: str | None
    sop_class_uid: str | None
    sop_class_name: str
    transfer_syntax_uid: str
    transfer_syntax_name: str
    rows: int | None
    columns: int | None
    scanning_sequence: str | None
    mr_acquisition_type: str | None
    echo_time_ms: float | None
    repetition_time_ms: float | None
    magnetic_field_strength_t: float | None
    supported: bool
    shape_ijk: tuple[int, int, int] | None = None
    spacing_m: tuple[float, float, float] | None = None
    unsupported_code: ErrorCode | None = None
    unsupported_reason: str | None = None


def _uid_name(uid: str | None) -> str:
    """The standard's name for a UID, or the UID itself when it has none."""
    if uid is None:
        return "absent"
    try:
        return str(pydicom.uid.UID(uid).name)
    except (TypeError, ValueError):
        return str(uid)


def _series_info(key: str, headers: list[_Header], settings: Mapping[str, Any]) -> DicomSeriesInfo:
    first = headers[0]
    shape: tuple[int, int, int] | None = None
    spacing: tuple[float, float, float] | None = None
    code: ErrorCode | None = None
    reason: str | None = None
    try:
        stack = _validate_series(headers, key, settings)
        norms = np.linalg.norm(_canonical_affine(stack, key, settings)[:3, :3], axis=0)
        spacing = (float(norms[0]), float(norms[1]), float(norms[2]))
        shape = (stack.slices[0].columns, stack.slices[0].rows, len(stack.slices))
    except CortexNavError as exc:
        code, reason = exc.code, exc.message
    return DicomSeriesInfo(
        series_key=key,
        series_number=first.series_number,
        file_count=len(headers),
        modality=first.modality,
        sop_class_uid=first.sop_class_uid,
        sop_class_name=_uid_name(first.sop_class_uid),
        transfer_syntax_uid=first.transfer_syntax_uid,
        transfer_syntax_name=_uid_name(first.transfer_syntax_uid),
        rows=first.rows,
        columns=first.columns,
        scanning_sequence=first.scanning_sequence,
        mr_acquisition_type=first.mr_acquisition_type,
        echo_time_ms=first.echo_time_ms,
        repetition_time_ms=first.repetition_time_ms,
        magnetic_field_strength_t=first.field_strength_t,
        supported=code is None,
        shape_ijk=shape,
        spacing_m=spacing,
        unsupported_code=code,
        unsupported_reason=reason,
    )


def _sorted_infos(
    groups: dict[str, list[_Header]], settings: Mapping[str, Any]
) -> tuple[DicomSeriesInfo, ...]:
    infos = [_series_info(key, headers, settings) for key, headers in groups.items()]
    infos.sort(
        key=lambda info: (
            info.series_number is None,
            0 if info.series_number is None else info.series_number,
            info.series_key,
        )
    )
    return tuple(infos)


def _dicom_settings(policy: ImportPolicy) -> dict[str, JsonValue]:
    return resolve_settings(
        policy,
        DICOM_SETTING_DEFAULTS,
        affected=_AFFECTED_DIRECTORY,
        text_keys=frozenset({SERIES_KEY_SETTING}),
    )


def list_dicom_series(
    path: str | Path, policy: ImportPolicy | None = None
) -> tuple[DicomSeriesInfo, ...]:
    """List the DICOM image series found under ``path`` (searched recursively).

    Each series is described by technical attributes only and is checked against every
    header rule of the importer, without reading pixels, so the listing already says which
    series can be imported. The order is by ``SeriesNumber``, then by series key. An empty
    tuple means no DICOM image file was found.

    Raises ``CortexNavError(NOT_FOUND)`` when ``path`` does not exist and
    ``CortexNavError(INVALID_INPUT)`` when it is not a folder.
    """
    settings = _dicom_settings(ImportPolicy() if policy is None else policy)
    groups, _ = _scan(path)
    return _sorted_infos(groups, settings)


# --------------------------------------------------------------------------------------
# Decoding pixels
# --------------------------------------------------------------------------------------


def _stored_values(pixels: NDArray[Any], item: _Slice) -> NDArray[Any]:
    """Keep only the stored bits: mask the unused high bits, or extend the sign."""
    dtype = np.dtype(f"{'i' if item.signed else 'u'}{item.bits_allocated // 8}")
    values = pixels.astype(dtype, copy=False)
    unused = item.bits_allocated - item.bits_stored
    if unused == 0:
        return values
    if item.signed:
        extended: NDArray[Any] = np.right_shift(np.left_shift(values, unused), unused)
        return extended
    masked: NDArray[Any] = np.bitwise_and(values, dtype.type((1 << item.bits_stored) - 1))
    return masked


def _decode_slice(item: _Slice, key: str) -> NDArray[Any]:
    """Decode one slice to an integer array indexed ``[row, column]``."""
    try:
        dataset = pydicom.dcmread(item.header.path, specific_tags=list(_PIXEL_KEYWORDS))
        if "PixelData" not in dataset:
            raise ValueError("the PixelData attribute is missing")
        pixels = np.asarray(dataset.pixel_array)
    except Exception as exc:
        # The decoder's own exception is not chained: its text may quote the file.
        raise _unsupported(
            f"The pixel data of {item.description} cannot be decoded ({type(exc).__name__}). "
            "No volume was produced.",
            key,
        ) from None
    if pixels.shape != (item.rows, item.columns) or pixels.dtype.kind not in "iu":
        raise _unsupported(
            f"The decoded pixels of {item.description} have shape {pixels.shape} and type "
            f"{pixels.dtype}; expected {item.rows} x {item.columns} integers.",
            key,
        )
    return _stored_values(pixels, item)


def _decode_volume(stack: _Stack, key: str) -> tuple[NDArray[Any], bool]:
    """Decode every slice into ``data_ijk`` and apply the rescale.

    Returns the array and whether a rescale was applied. ``data_ijk[i, j, k]`` is the pixel
    in column ``i`` and row ``j`` of sorted slice ``k``.
    """
    first = stack.slices[0]
    decoded = [_decode_slice(item, key) for item in stack.slices]
    stored = np.empty((first.columns, first.rows, len(decoded)), dtype=decoded[0].dtype)
    for k, pixels in enumerate(decoded):
        stored[:, :, k] = pixels.T
    slopes = [
        1.0 if s.header.rescale_slope is None else s.header.rescale_slope for s in stack.slices
    ]
    intercepts = [
        0.0 if s.header.rescale_intercept is None else s.header.rescale_intercept
        for s in stack.slices
    ]
    values = apply_rescale(stored, np.array(slopes), np.array(intercepts))
    return values, values is not stored


# --------------------------------------------------------------------------------------
# Import
# --------------------------------------------------------------------------------------


def _select_series(
    groups: dict[str, list[_Header]],
    skipped: int,
    requested: str | None,
    settings: Mapping[str, Any],
) -> tuple[str, list[_Header], bool]:
    """Choose the series to import.

    Returns its key, its files and whether the choice was automatic. ``requested`` is a
    series key or a ``SeriesInstanceUID``.
    """
    if not groups:
        raise CortexNavError(
            ErrorCode.UNSUPPORTED_DICOM,
            f"No DICOM image file was found in the folder ({skipped} other file(s) were "
            "skipped). A DICOM file starts with the standard preamble and carries a "
            "SeriesInstanceUID.",
            _AFFECTED_DIRECTORY,
            action="Choose the folder that holds a classic MR series.",
            details={"skipped_files": skipped},
        )
    if requested is None:
        if len(groups) > 1:
            infos = _sorted_infos(groups, settings)
            raise CortexNavError(
                ErrorCode.AMBIGUOUS_SERIES,
                f"The folder holds {len(groups)} different series. Series are never merged, "
                "and an unattended import cannot tell which one is wanted.",
                _AFFECTED_DIRECTORY,
                details={"series": [info.model_dump(mode="json") for info in infos]},
            )
        key = next(iter(groups))
        return key, groups[key], True
    key = requested if requested in groups else series_key_for_uid(requested)
    if key not in groups:
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            "The selected series is not in the folder. The folder holds the series "
            f"{', '.join(sorted(groups))}.",
            _AFFECTED_DIRECTORY,
            action="Select one of the series returned by the series listing.",
            details={"available_series_keys": sorted(groups)},
        )
    return key, groups[key], False


def _decisions(
    stack: _Stack, key: str, automatic: bool, series_count: int, rescaled: bool
) -> tuple[ImportDecision, ...]:
    numbers = [item.header.instance_number for item in stack.slices]
    in_instance_order = all(
        a is not None and b is not None and a < b for a, b in itertools.pairwise(numbers)
    )
    return (
        ImportDecision(
            topic="series",
            choice=key,
            reason=(
                "The folder holds exactly one series."
                if automatic
                else f"Selected explicitly; the folder holds {series_count} series."
            ),
            automatic=automatic,
        ),
        ImportDecision(
            topic="slice_order",
            choice="position along the slice normal",
            reason=(
                "Slices sorted by ImagePositionPatient projected on the normal; this "
                f"{'matches' if in_instance_order else 'differs from'} InstanceNumber order."
            ),
            automatic=True,
        ),
        ImportDecision(
            topic="slice_spacing",
            choice=f"{stack.slice_spacing_mm:.9g} mm",
            reason=f"Derived from {stack.spacing_source}; largest deviation of a slice from a "
            f"regular stack is {stack.max_position_deviation_mm:.3g} mm.",
            automatic=True,
        ),
        ImportDecision(
            topic="intensity_scaling",
            choice="applied" if rescaled else "none",
            reason=(
                "value = stored * RescaleSlope + RescaleIntercept per slice, in float64."
                if rescaled
                else "No rescale is defined; the stored integer type is kept."
            ),
            automatic=True,
        ),
        ImportDecision(
            topic="index_order",
            choice="i = column, j = row, k = sorted slice",
            reason="data_ijk[i, j, k] is the pixel in column i and row j of sorted slice k.",
            automatic=True,
        ),
    )


def _constant_or_by_k(values: list[float | None]) -> JsonValue:
    """One value when every slice has the same, otherwise the list in ``k`` order."""
    if all(value == values[0] for value in values):
        return values[0]
    by_k: list[JsonValue] = list(values)
    return by_k


def _metadata(stack: _Stack, key: str, skipped: int, rescaled: bool) -> dict[str, JsonValue]:
    first = stack.slices[0]
    header = first.header
    instance_numbers: list[JsonValue] = [item.header.instance_number for item in stack.slices]
    return {
        "format": "DICOM classic MR Image Storage",
        "series_key": key,
        "modality": header.modality,
        "sop_class_uid": header.sop_class_uid,
        "transfer_syntax_uid": header.transfer_syntax_uid,
        "transfer_syntax_name": SUPPORTED_TRANSFER_SYNTAXES[header.transfer_syntax_uid],
        "rows": first.rows,
        "columns": first.columns,
        "number_of_slices": len(stack.slices),
        "pixel_spacing_between_rows_mm": first.row_spacing_mm,
        "pixel_spacing_between_columns_mm": first.column_spacing_mm,
        "slice_spacing_mm": stack.slice_spacing_mm,
        "slice_spacing_source": stack.spacing_source,
        "slice_thickness_mm": header.slice_thickness_mm,
        "spacing_between_slices_attribute_mm": header.spacing_between_slices_mm,
        "image_orientation_patient": first.orientation.tolist(),
        "slice_normal_lps": list(stack.normal),
        "first_slice_position_lps_mm": first.position_mm.tolist(),
        "slice_positions_along_normal_mm": list(stack.slice_positions_mm),
        "instance_number_by_k": instance_numbers,
        "bits_allocated": first.bits_allocated,
        "bits_stored": first.bits_stored,
        "pixel_representation": 1 if first.signed else 0,
        "photometric_interpretation": header.photometric,
        "rescale_slope": _constant_or_by_k([s.header.rescale_slope for s in stack.slices]),
        "rescale_intercept": _constant_or_by_k([s.header.rescale_intercept for s in stack.slices]),
        "intensity_scaling_applied": rescaled,
        "scanning_sequence": header.scanning_sequence,
        "mr_acquisition_type": header.mr_acquisition_type,
        "echo_time_ms": header.echo_time_ms,
        "repetition_time_ms": header.repetition_time_ms,
        "magnetic_field_strength_t": header.field_strength_t,
        "skipped_non_dicom_files": skipped,
        "index_order": (
            "i = column index (grows along the first ImageOrientationPatient triplet), "
            "j = row index (grows along the second triplet), "
            "k = slice index after sorting by position along the normal"
        ),
    }


def read_dicom_series(
    path: str | Path,
    policy: ImportPolicy | None = None,
    *,
    series_key: str | None = None,
) -> ImportedVolume:
    """Import one classic MR series from the folder ``path`` in canonical form.

    ``series_key`` selects the series: a key from :func:`list_dicom_series`, or the
    ``SeriesInstanceUID`` itself. It may also be given as
    ``policy.settings["dicom_series_key"]``. Without one, the folder must hold exactly one
    series. The key that was used is returned in ``import_policy.settings``, so the import
    can be repeated. ``policy.affine_selection`` does not apply to DICOM, and a unit override
    is refused, because the standard fixes both the geometry and the unit.

    The module docstring states the supported subset, the geometry, the index mapping and
    the intensity rules.

    Raises ``CortexNavError`` with one of: ``NOT_FOUND``, ``INVALID_INPUT``,
    ``AMBIGUOUS_SERIES``, ``UNSUPPORTED_DICOM``, ``UNSUPPORTED_TRANSFER_SYNTAX``,
    ``UNIT_MISMATCH``. Pixels are decoded only after every header check has passed, and
    nothing is returned when an error is raised.
    """
    policy = ImportPolicy() if policy is None else policy
    settings = _dicom_settings(policy)
    if policy.unit_override is not None:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            "A unit override does not apply to DICOM: the standard defines its lengths in "
            "millimetres.",
            f"{_AFFECTED_DIRECTORY}.import_policy.unit_override",
            action="Remove the unit override and import the series again.",
        )
    requested = series_key if series_key is not None else settings.get(SERIES_KEY_SETTING)
    groups, skipped = _scan(path)
    key, headers, automatic = _select_series(
        groups, skipped, None if requested is None else str(requested), settings
    )
    stack = _validate_series(headers, key, settings)
    affine_ras_m = _canonical_affine(stack, key, settings)
    values, rescaled = _decode_volume(stack, key)
    return ImportedVolume(
        data_ijk=canonical_voxels(values, affected=_affected(key)),
        affine_ras_m_from_voxel=affine_ras_m,
        source_format=VolumeFormat.DICOM,
        original_convention=AnatomicalConvention.LPS,
        original_units=SpatialUnit.MILLIMETRE,
        original_affine_from_voxel=stack.A_lps_mm_from_voxel,
        import_policy=ImportPolicy(
            affine_selection=policy.affine_selection,
            unit_override=None,
            settings={**settings, SERIES_KEY_SETTING: key},
        ),
        import_decisions=_decisions(stack, key, automatic, len(groups), rescaled),
        metadata=_metadata(stack, key, skipped, rescaled),
    )
