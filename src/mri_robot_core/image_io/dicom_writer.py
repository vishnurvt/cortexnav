"""Writer for synthetic classic MR series.

This writer exists for the project's own generated images: the phantom fixtures and the
test series. It is not a general DICOM exporter. Every file it writes carries the same
fixed, obviously synthetic patient and study attributes, which callers cannot change, so it
can never be used to write a real identity.

The series is the DICOM form of a core volume:

* slice ``k`` holds the pixels ``data_ijk[:, :, k]`` with ``i`` as the column index and
  ``j`` as the row index;
* ``ImageOrientationPatient`` is the unit ``i`` axis followed by the unit ``j`` axis, in LPS;
* ``PixelSpacing`` is ``[spacing along j, spacing along i]`` (between rows, between columns);
* ``ImagePositionPatient`` of slice ``k`` is the LPS-millimetre position of voxel
  ``(0, 0, k)``.

DICOM stores these numbers as decimal strings of at most 16 characters, so the geometry
read back agrees with the affine to about 1e-12 m, and the pixels exactly.

The index space must be right-handed in LPS (``k`` along ``i x j``), because that is the
only arrangement in which a reader that sorts slices along the normal recovers the same
``k`` order. Unique identifiers are derived from ``uid_seed`` by hashing, so equal inputs
give byte-identical files.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import ArrayLike
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import (
    UID,
    DeflatedExplicitVRLittleEndian,
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
    RLELossless,
)
from pydicom.valuerep import format_number_as_ds

from mri_robot_core.coordinates import (
    ORTHONORMALIZE_MAX_DRIFT,
    affine_ras_m_to_lps_mm,
    rigidity_report,
)
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io.dicom import MR_IMAGE_STORAGE, series_key_for_uid
from mri_robot_core.image_io.volume import canonical_voxels

__all__ = [
    "SYNTHETIC_PATIENT_ID",
    "SYNTHETIC_PATIENT_NAME",
    "SYNTHETIC_STATEMENT",
    "SyntheticSeries",
    "TransferSyntaxName",
    "synthetic_uid",
    "write_synthetic_mr_series",
]

SYNTHETIC_PATIENT_NAME: Final = "PHANTOM^SYNTHETIC"
"""``PatientName`` of every file this writer produces."""

SYNTHETIC_PATIENT_ID: Final = "SYNTHETIC-PHANTOM-0000"
"""``PatientID`` of every file this writer produces."""

SYNTHETIC_STATEMENT: Final = "Synthetic image generated for software testing. Not patient data."
"""``ImageComments`` of every file this writer produces."""

TransferSyntaxName = Literal[
    "explicit_vr_little_endian", "implicit_vr_little_endian", "deflated", "rle"
]

_TRANSFER_SYNTAXES: Final[dict[str, Any]] = {
    "explicit_vr_little_endian": ExplicitVRLittleEndian,
    "implicit_vr_little_endian": ImplicitVRLittleEndian,
    "deflated": DeflatedExplicitVRLittleEndian,
    "rle": RLELossless,
}

_PIXEL_TYPES: Final[dict[str, tuple[int, int]]] = {
    "uint8": (8, 0),
    "int8": (8, 1),
    "uint16": (16, 0),
    "int16": (16, 1),
}
"""Supported voxel types: bits allocated and pixel representation (0 unsigned, 1 signed)."""


def synthetic_uid(*parts: str) -> str:
    """Return a DICOM unique identifier derived from ``parts`` by hashing.

    The identifier has the form ``2.25.<integer>``, the standard's root for identifiers
    derived from 128-bit values, so it claims no organisation. Equal parts give equal
    identifiers.
    """
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return "2.25." + str(int.from_bytes(digest[:16], "big"))


@dataclass(frozen=True)
class SyntheticSeries:
    """What :func:`write_synthetic_mr_series` wrote.

    ``file_names[k]`` is the file that holds slice ``k``. ``series_key`` is the key under
    which the importer lists the series.
    """

    directory: Path
    series_key: str
    series_instance_uid: str
    transfer_syntax_uid: str
    file_names: tuple[str, ...]


def _invalid(message: str, affected: str) -> CortexNavError:
    return CortexNavError(ErrorCode.INVALID_INPUT, message, affected)


def _ds(value: float) -> str:
    return str(format_number_as_ds(float(value)))


def _order(values: Sequence[int] | None, count: int, name: str) -> list[int]:
    if values is None:
        return list(range(count))
    order = [int(value) for value in values]
    if len(order) != count or len(set(order)) != count:
        raise _invalid(f"{name} must give one distinct number per slice ({count} slices).", name)
    return order


def _base_dataset(
    *,
    study_uid: str,
    series_uid: str,
    frame_uid: str,
    series_number: int,
    series_description: str,
    scanning_sequence: str,
    echo_time_ms: float,
    repetition_time_ms: float,
) -> Dataset:
    """Attributes shared by every slice of the series, all of them synthetic."""
    dataset = Dataset()
    dataset.ImageType = ["DERIVED", "SECONDARY", "OTHER"]
    dataset.SOPClassUID = MR_IMAGE_STORAGE
    dataset.StudyDate = ""
    dataset.StudyTime = ""
    dataset.AccessionNumber = ""
    dataset.Modality = "MR"
    dataset.Manufacturer = "CortexNav synthetic phantom generator"
    dataset.ReferringPhysicianName = ""
    dataset.StudyDescription = "Synthetic phantom study"
    dataset.SeriesDescription = series_description
    dataset.PatientName = SYNTHETIC_PATIENT_NAME
    dataset.PatientID = SYNTHETIC_PATIENT_ID
    dataset.PatientBirthDate = ""
    dataset.PatientSex = "O"
    dataset.ScanningSequence = scanning_sequence
    dataset.SequenceVariant = "NONE"
    dataset.ScanOptions = ""
    dataset.MRAcquisitionType = "2D"
    dataset.RepetitionTime = _ds(repetition_time_ms)
    dataset.EchoTime = _ds(echo_time_ms)
    dataset.EchoTrainLength = 1
    dataset.PatientPosition = "HFS"
    dataset.StudyInstanceUID = study_uid
    dataset.SeriesInstanceUID = series_uid
    dataset.StudyID = "1"
    dataset.SeriesNumber = series_number
    dataset.FrameOfReferenceUID = frame_uid
    dataset.PositionReferenceIndicator = ""
    dataset.ImageComments = SYNTHETIC_STATEMENT
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    return dataset


def write_synthetic_mr_series(
    directory: str | Path,
    data_ijk: ArrayLike,
    affine_ras_m_from_voxel: ArrayLike,
    *,
    uid_seed: str,
    study_seed: str | None = None,
    series_number: int = 1,
    series_description: str = "Synthetic phantom image",
    scanning_sequence: str = "SE",
    echo_time_ms: float = 15.0,
    repetition_time_ms: float = 500.0,
    rescale_slope: float = 1.0,
    rescale_intercept: float = 0.0,
    instance_number_by_k: Sequence[int] | None = None,
    file_index_by_k: Sequence[int] | None = None,
    transfer_syntax: TransferSyntaxName = "explicit_vr_little_endian",
) -> SyntheticSeries:
    """Write a core volume as a classic single-frame MR series, one file per slice.

    Parameters
    ----------
    directory:
        Folder to write into. It is created when missing and must not already hold files of
        the same names.
    data_ijk, affine_ras_m_from_voxel:
        The volume: an integer array (``uint8``, ``int8``, ``uint16`` or ``int16``) indexed
        ``[i, j, k]`` and its affine to RAS metres. The stored pixels are the array's values.
    uid_seed, study_seed:
        Text from which the series, frame-of-reference and instance identifiers
        (``uid_seed``) and the study identifier (``study_seed``, by default ``uid_seed``)
        are derived. Series written with the same ``study_seed`` belong to one study.
    rescale_slope, rescale_intercept:
        Written as ``RescaleSlope`` and ``RescaleIntercept`` when they are not 1 and 0. A
        reader then reports ``stored * slope + intercept``.
    instance_number_by_k, file_index_by_k:
        ``InstanceNumber`` and file-name index of each slice, by default ``k + 1`` and ``k``.
        Passing a permutation produces a series whose file names and instance numbers do
        not follow the slice positions.
    transfer_syntax:
        ``explicit_vr_little_endian`` (default), ``implicit_vr_little_endian``, ``deflated``
        or ``rle`` (RLE Lossless).

    Raises ``CortexNavError(INVALID_INPUT)`` for a voxel type other than the four above, an
    affine whose axes are sheared or left-handed in LPS, or an output file that already
    exists.
    """
    data = canonical_voxels(data_ijk, affected="data_ijk")
    if data.dtype.name not in _PIXEL_TYPES:
        raise _invalid(
            f"A synthetic MR series stores 8- or 16-bit integers; the array is {data.dtype}.",
            "data_ijk",
        )
    bits, representation = _PIXEL_TYPES[data.dtype.name]
    A_lps_mm = affine_ras_m_to_lps_mm(affine_ras_m_from_voxel, name="affine_ras_m_from_voxel")
    report = rigidity_report(A_lps_mm, name="affine")
    if report.shear > ORTHONORMALIZE_MAX_DRIFT or report.is_reflection:
        raise _invalid(
            "A classic DICOM series needs orthogonal voxel axes with k along i x j in LPS; "
            f"the affine has shear {report.shear:.3g} and determinant {report.determinant:.3g}.",
            "affine_ras_m_from_voxel",
        )
    count = int(data.shape[2])
    instance_numbers = _order(instance_number_by_k, count, "instance_number_by_k")
    if instance_number_by_k is None:
        instance_numbers = [number + 1 for number in instance_numbers]
    file_indices = _order(file_index_by_k, count, "file_index_by_k")
    spacing = np.array(report.scale_factors)
    axes = A_lps_mm[:3, :3] / spacing
    study_uid = synthetic_uid("study", uid_seed if study_seed is None else study_seed)
    series_uid = synthetic_uid("series", uid_seed)
    syntax = _TRANSFER_SYNTAXES[transfer_syntax]

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    names = [f"IM{index + 1:04d}.dcm" for index in file_indices]
    if any((target / name).exists() for name in names):
        raise _invalid(
            "The output folder already holds slice files; a series is never overwritten.",
            "directory",
        )
    for k in range(count):
        dataset = _base_dataset(
            study_uid=study_uid,
            series_uid=series_uid,
            frame_uid=synthetic_uid("frame_of_reference", uid_seed),
            series_number=series_number,
            series_description=series_description,
            scanning_sequence=scanning_sequence,
            echo_time_ms=echo_time_ms,
            repetition_time_ms=repetition_time_ms,
        )
        dataset.SOPInstanceUID = synthetic_uid("instance", uid_seed, str(k))
        dataset.InstanceNumber = instance_numbers[k]
        position = A_lps_mm[:3, 3] + k * A_lps_mm[:3, 2]
        dataset.ImagePositionPatient = [_ds(value) for value in position]
        dataset.ImageOrientationPatient = [_ds(value) for value in (*axes[:, 0], *axes[:, 1])]
        dataset.PixelSpacing = [_ds(spacing[1]), _ds(spacing[0])]
        dataset.SliceThickness = _ds(spacing[2])
        dataset.SpacingBetweenSlices = _ds(spacing[2])
        dataset.Columns, dataset.Rows = int(data.shape[0]), int(data.shape[1])
        dataset.BitsAllocated = bits
        dataset.BitsStored = bits
        dataset.HighBit = bits - 1
        dataset.PixelRepresentation = representation
        if rescale_slope != 1.0 or rescale_intercept != 0.0:
            dataset.RescaleSlope = _ds(rescale_slope)
            dataset.RescaleIntercept = _ds(rescale_intercept)
        pixels = np.ascontiguousarray(data[:, :, k].T, dtype=data.dtype.newbyteorder("<"))
        meta = FileMetaDataset()
        meta.FileMetaInformationVersion = b"\x00\x01"
        meta.MediaStorageSOPClassUID = UID(MR_IMAGE_STORAGE)
        meta.MediaStorageSOPInstanceUID = dataset.SOPInstanceUID
        meta.ImplementationClassUID = UID(synthetic_uid("cortexnav.synthetic_dicom_writer"))
        meta.ImplementationVersionName = "CORTEXNAV_SYNTH"
        meta.TransferSyntaxUID = ExplicitVRLittleEndian if syntax == RLELossless else syntax
        dataset.file_meta = meta
        dataset.PixelData = pixels.tobytes()
        if syntax == RLELossless:
            dataset.compress(RLELossless, pixels, generate_instance_uid=False)
        dataset.save_as(target / names[k], enforce_file_format=True)
    return SyntheticSeries(
        directory=target,
        series_key=series_key_for_uid(series_uid),
        series_instance_uid=series_uid,
        transfer_syntax_uid=str(syntax),
        file_names=tuple(names),
    )
