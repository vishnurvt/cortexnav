"""DICOM import of classic MR series: ordering, geometry, intensity and series handling."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
import pytest
from pydicom.valuerep import format_number_as_ds

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io import (
    DICOM_SETTING_DEFAULTS,
    SERIES_KEY_SETTING,
    SUPPORTED_TRANSFER_SYNTAXES,
    import_volume,
    list_dicom_series,
    read_dicom_series,
    series_key_for_uid,
    write_synthetic_mr_series,
)
from mri_robot_core.models import AnatomicalConvention, ImportPolicy, SpatialUnit, VolumeFormat


def _ds(value: float) -> str:
    return str(format_number_as_ds(value))


def _decision(imported: Any, topic: str) -> Any:
    (decision,) = [item for item in imported.import_decisions if item.topic == topic]
    return decision


def _landmark_error_m(imported: Any, volume: Any, locate: Any) -> float:
    errors = np.linalg.norm(locate(imported, volume) - volume.landmark_positions_m(), axis=1)
    return float(errors.max())


# --------------------------------------------------------------------------------------
# Geometry and ordering
# --------------------------------------------------------------------------------------


def test_oblique_anisotropic_series_imports_at_its_analytic_position(
    landmark_volume: Any, write_series: Any, located_landmarks_m: Any
) -> None:
    series = write_series(landmark_volume)
    imported = read_dicom_series(series.directory)
    assert imported.shape_ijk == (12, 17, 9)
    assert imported.dtype == "int16"
    assert imported.source_format is VolumeFormat.DICOM
    assert imported.original_convention is AnatomicalConvention.LPS
    assert imported.original_units is SpatialUnit.MILLIMETRE
    assert np.array_equal(imported.data_ijk, landmark_volume.data_ijk)
    assert _landmark_error_m(imported, landmark_volume, located_landmarks_m) < 1e-6
    assert imported.spacing_m == pytest.approx((0.0011, 0.0019, 0.0027), abs=1e-9)
    # The original geometry is the LPS-millimetre form of the canonical one.
    original = imported.original_affine_from_voxel
    canonical = imported.affine_ras_m_from_voxel
    assert np.allclose(original[:3] * [[-1e-3], [-1e-3], [1e-3]], canonical[:3], atol=1e-12)


def test_rows_and_columns_are_not_swapped(
    landmark_volume: Any, write_series: Any, located_landmarks_m: Any
) -> None:
    """A non-square matrix with unequal in-plane spacings: i is the column index, with the
    spacing between columns, and j the row index, with the spacing between rows."""
    series = write_series(landmark_volume)
    first = pydicom.dcmread(series.directory / series.file_names[0])
    assert (first.Columns, first.Rows) == (12, 17)
    assert [float(v) for v in first.PixelSpacing] == pytest.approx([1.9, 1.1])  # rows, columns
    imported = read_dicom_series(series.directory)
    assert imported.shape_ijk[:2] == (12, 17)
    assert imported.spacing_m[0] == pytest.approx(0.0011, abs=1e-9)
    assert imported.spacing_m[1] == pytest.approx(0.0019, abs=1e-9)
    assert imported.metadata["pixel_spacing_between_rows_mm"] == pytest.approx(1.9)
    assert imported.metadata["pixel_spacing_between_columns_mm"] == pytest.approx(1.1)
    assert (imported.metadata["rows"], imported.metadata["columns"]) == (17, 12)
    # Pixel (row 14, column 7) of slice 1 is voxel (7, 14, 1).
    pixels = pydicom.dcmread(series.directory / series.file_names[1]).pixel_array
    assert pixels.shape == (17, 12)
    assert pixels[14, 7] == landmark_volume.data_ijk[7, 14, 1] == imported.data_ijk[7, 14, 1]
    assert _landmark_error_m(imported, landmark_volume, located_landmarks_m) < 1e-6


def test_swapping_the_pixel_spacing_values_would_be_caught_by_the_landmarks(
    landmark_volume: Any, write_series: Any, edit_series: Any, located_landmarks_m: Any
) -> None:
    """The mistake the previous test guards against, made on purpose in the file."""
    series = write_series(landmark_volume)

    def swap(dataset: pydicom.Dataset, k: int) -> None:
        dataset.PixelSpacing = list(reversed(dataset.PixelSpacing))

    edit_series(series, swap)
    imported = read_dicom_series(series.directory)
    assert _landmark_error_m(imported, landmark_volume, located_landmarks_m) > 0.005


def test_shuffled_file_names_and_instance_numbers_do_not_change_the_volume(
    landmark_volume: Any, write_series: Any, located_landmarks_m: Any
) -> None:
    ordered = read_dicom_series(write_series(landmark_volume, "ordered").directory)
    series = write_series(
        landmark_volume,
        "shuffled",
        instance_number_by_k=[5, 1, 9, 3, 7, 2, 8, 4, 6],
        file_index_by_k=[8, 2, 5, 0, 7, 3, 1, 6, 4],
    )
    shuffled = read_dicom_series(series.directory)
    assert shuffled.content_hash == ordered.content_hash
    assert np.array_equal(shuffled.data_ijk, landmark_volume.data_ijk)
    assert _landmark_error_m(shuffled, landmark_volume, located_landmarks_m) < 1e-6
    assert shuffled.metadata["instance_number_by_k"] == [5, 1, 9, 3, 7, 2, 8, 4, 6]
    decision = _decision(shuffled, "slice_order")
    assert decision.choice == "position along the slice normal"
    assert "differs from InstanceNumber order" in decision.reason
    assert "matches InstanceNumber order" in _decision(ordered, "slice_order").reason


def test_slice_spacing_comes_from_positions_not_from_header_hints(
    landmark_volume: Any, write_series: Any, edit_series: Any, located_landmarks_m: Any
) -> None:
    series = write_series(landmark_volume)

    def mislead(dataset: pydicom.Dataset, k: int) -> None:
        dataset.SliceThickness = "5.0"
        dataset.SpacingBetweenSlices = "7.5"

    edit_series(series, mislead)
    imported = read_dicom_series(series.directory)
    assert imported.spacing_m[2] == pytest.approx(0.0027, abs=1e-9)
    assert imported.metadata["slice_spacing_source"] == "slice positions"
    assert imported.metadata["slice_thickness_mm"] == 5.0
    assert imported.metadata["spacing_between_slices_attribute_mm"] == 7.5
    assert _landmark_error_m(imported, landmark_volume, located_landmarks_m) < 1e-6
    assert _decision(imported, "slice_spacing").choice == "2.7 mm"


def test_slices_stored_against_the_normal_are_sorted_along_it(
    make_landmark_volume: Any, tmp_path: Path, located_landmarks_m: Any
) -> None:
    """A series whose first file is the top slice: k still grows along X x Y."""
    volume = make_landmark_volume()
    series = write_synthetic_mr_series(
        tmp_path / "reversed",
        volume.data_ijk,
        volume.affine_ras_m_from_voxel,
        uid_seed="reversed",
        instance_number_by_k=list(range(9, 0, -1)),
        file_index_by_k=list(range(8, -1, -1)),
    )
    imported = read_dicom_series(series.directory)
    assert np.array_equal(imported.data_ijk, volume.data_ijk)
    assert _landmark_error_m(imported, volume, located_landmarks_m) < 1e-6
    positions = imported.metadata["slice_positions_along_normal_mm"]
    assert all(b > a for a, b in itertools.pairwise(positions))
    assert np.linalg.det(imported.original_affine_from_voxel[:3, :3]) > 0


def test_single_slice_series_uses_the_declared_spacing(
    landmark_volume: Any, tmp_path: Path
) -> None:
    series = write_synthetic_mr_series(
        tmp_path / "single",
        landmark_volume.data_ijk[:, :, 4:5],
        landmark_volume.affine_ras_m_from_voxel,
        uid_seed="single",
    )
    imported = read_dicom_series(series.directory)
    assert imported.shape_ijk == (12, 17, 1)
    assert imported.spacing_m[2] == pytest.approx(0.0027, abs=1e-9)
    assert imported.metadata["slice_spacing_source"] == "SpacingBetweenSlices (single slice)"


# --------------------------------------------------------------------------------------
# Intensity
# --------------------------------------------------------------------------------------


def test_rescale_slope_and_intercept_are_applied(landmark_volume: Any, write_series: Any) -> None:
    series = write_series(landmark_volume, rescale_slope=2.5, rescale_intercept=-100.0)
    imported = read_dicom_series(series.directory)
    assert imported.dtype == "float64"
    assert np.array_equal(
        imported.data_ijk, landmark_volume.data_ijk.astype(np.float64) * 2.5 - 100.0
    )
    assert _decision(imported, "intensity_scaling").choice == "applied"
    assert imported.metadata["rescale_slope"] == 2.5
    assert imported.metadata["rescale_intercept"] == -100.0
    assert imported.metadata["intensity_scaling_applied"] is True


def test_rescale_is_applied_slice_by_slice(
    landmark_volume: Any, write_series: Any, edit_series: Any
) -> None:
    series = write_series(landmark_volume)

    def scale(dataset: pydicom.Dataset, k: int) -> None:
        dataset.RescaleSlope = str(1.0 + 0.5 * k)
        dataset.RescaleIntercept = str(10.0 * k)

    edit_series(series, scale)
    imported = read_dicom_series(series.directory)
    k = np.arange(9)
    expected = landmark_volume.data_ijk.astype(np.float64) * (1.0 + 0.5 * k) + 10.0 * k
    assert np.array_equal(imported.data_ijk, expected)
    assert imported.metadata["rescale_slope"] == list(1.0 + 0.5 * k)


def test_identity_rescale_keeps_the_stored_integer_type(
    landmark_volume: Any, write_series: Any, edit_series: Any
) -> None:
    series = write_series(landmark_volume)

    def identity(dataset: pydicom.Dataset, k: int) -> None:
        dataset.RescaleSlope = "1"
        dataset.RescaleIntercept = "0"

    edit_series(series, identity)
    imported = read_dicom_series(series.directory)
    assert imported.dtype == "int16"
    assert _decision(imported, "intensity_scaling").choice == "none"


@pytest.mark.parametrize("dtype", ["uint8", "int8", "uint16", "int16"])
def test_integer_pixel_types_round_trip(landmark_volume: Any, tmp_path: Path, dtype: str) -> None:
    info = np.iinfo(dtype)
    span = int(info.max) - int(info.min) + 1
    data = ((landmark_volume.data_ijk.astype(np.int64) * 37) % span + int(info.min)).astype(dtype)
    assert data.min() == info.min
    series = write_synthetic_mr_series(
        tmp_path / dtype, data, landmark_volume.affine_ras_m_from_voxel, uid_seed=dtype
    )
    imported = read_dicom_series(series.directory)
    assert imported.dtype == dtype
    assert np.array_equal(imported.data_ijk, data)


def test_32_bit_pixels_are_read(landmark_volume: Any, tmp_path: Path, edit_series: Any) -> None:
    data = landmark_volume.data_ijk.astype(np.int32) * 70001
    assert data.max() > 2**16
    series = write_synthetic_mr_series(
        tmp_path / "wide",
        landmark_volume.data_ijk,
        landmark_volume.affine_ras_m_from_voxel,
        uid_seed="wide",
    )

    def widen(dataset: pydicom.Dataset, k: int) -> None:
        dataset.BitsAllocated = 32
        dataset.BitsStored = 32
        dataset.HighBit = 31
        dataset.PixelData = np.ascontiguousarray(data[:, :, k].T, dtype="<i4").tobytes()

    edit_series(series, widen)
    imported = read_dicom_series(series.directory)
    assert imported.dtype == "int32"
    assert np.array_equal(imported.data_ijk, data)


def test_bits_above_bits_stored_are_ignored(
    landmark_volume: Any, tmp_path: Path, edit_series: Any
) -> None:
    """12 bits stored in 16 allocated: the unused high bits carry no value."""
    data = (landmark_volume.data_ijk.astype(np.int64) % 4096).astype(np.uint16)
    series = write_synthetic_mr_series(
        tmp_path / "bits", data, landmark_volume.affine_ras_m_from_voxel, uid_seed="bits"
    )

    def twelve_bits(dataset: pydicom.Dataset, k: int) -> None:
        dataset.BitsStored = 12
        dataset.HighBit = 11
        pixels = np.frombuffer(dataset.PixelData, dtype="<u2") | np.uint16(0xA000)
        dataset.PixelData = pixels.astype("<u2").tobytes()

    edit_series(series, twelve_bits)
    imported = read_dicom_series(series.directory)
    assert np.array_equal(imported.data_ijk, data)
    assert imported.metadata["bits_stored"] == 12


def test_signed_values_narrower_than_the_allocation_are_sign_extended(
    landmark_volume: Any, tmp_path: Path, edit_series: Any
) -> None:
    data = (landmark_volume.data_ijk.astype(np.int64) % 4096 - 2048).astype(np.int16)
    series = write_synthetic_mr_series(
        tmp_path / "signed", data, landmark_volume.affine_ras_m_from_voxel, uid_seed="signed"
    )

    def twelve_bits(dataset: pydicom.Dataset, k: int) -> None:
        dataset.BitsStored = 12
        dataset.HighBit = 11
        pixels = np.frombuffer(dataset.PixelData, dtype="<u2") & np.uint16(0x0FFF)
        dataset.PixelData = pixels.astype("<u2").tobytes()

    edit_series(series, twelve_bits)
    imported = read_dicom_series(series.directory)
    assert np.array_equal(imported.data_ijk, data)


@pytest.mark.parametrize(
    "transfer_syntax", ["explicit_vr_little_endian", "implicit_vr_little_endian", "deflated", "rle"]
)
def test_every_supported_transfer_syntax_decodes_exactly(
    landmark_volume: Any, write_series: Any, transfer_syntax: str
) -> None:
    series = write_series(landmark_volume, transfer_syntax, transfer_syntax=transfer_syntax)
    assert series.transfer_syntax_uid in SUPPORTED_TRANSFER_SYNTAXES
    on_disk = pydicom.dcmread(series.directory / series.file_names[0], stop_before_pixels=True)
    assert str(on_disk.file_meta.TransferSyntaxUID) == series.transfer_syntax_uid
    imported = read_dicom_series(series.directory)
    assert np.array_equal(imported.data_ijk, landmark_volume.data_ijk)
    assert imported.metadata["transfer_syntax_uid"] == series.transfer_syntax_uid


# --------------------------------------------------------------------------------------
# Series
# --------------------------------------------------------------------------------------


def test_series_listing_describes_a_series_without_reading_pixels(
    landmark_volume: Any, write_series: Any
) -> None:
    series = write_series(landmark_volume, series_number=7, echo_time_ms=12.5)
    (info,) = list_dicom_series(series.directory)
    assert info.series_key == series.series_key == series_key_for_uid(series.series_instance_uid)
    assert len(info.series_key) == 16
    assert info.series_number == 7
    assert info.file_count == 9
    assert info.modality == "MR"
    assert info.sop_class_name == "MR Image Storage"
    assert info.transfer_syntax_name == "Explicit VR Little Endian"
    assert (info.rows, info.columns) == (17, 12)
    assert info.echo_time_ms == 12.5
    assert info.supported is True
    assert info.shape_ijk == (12, 17, 9)
    assert info.spacing_m == pytest.approx((0.0011, 0.0019, 0.0027), abs=1e-9)
    assert info.unsupported_code is None


def test_series_in_one_folder_are_never_merged(
    landmark_volume: Any, make_landmark_volume: Any, tmp_path: Path, located_landmarks_m: Any
) -> None:
    other = make_landmark_volume(shape=(10, 8, 5), spacing_m=(0.002, 0.0015, 0.003))
    folder = tmp_path / "study"
    first = write_synthetic_mr_series(
        folder,
        landmark_volume.data_ijk,
        landmark_volume.affine_ras_m_from_voxel,
        uid_seed="first",
        series_number=2,
    )
    for k, name in enumerate(first.file_names):
        (folder / name).rename(folder / f"A{k:03d}.dcm")
    second = write_synthetic_mr_series(
        folder, other.data_ijk, other.affine_ras_m_from_voxel, uid_seed="second", series_number=1
    )
    infos = list_dicom_series(folder)
    assert [info.series_key for info in infos] == [second.series_key, first.series_key]
    assert [info.file_count for info in infos] == [5, 9]

    with pytest.raises(CortexNavError) as caught:
        read_dicom_series(folder)
    error = caught.value
    assert error.code is ErrorCode.AMBIGUOUS_SERIES
    assert error.recoverable is True
    assert {item["series_key"] for item in error.details["series"]} == {
        first.series_key,
        second.series_key,
    }

    chosen = read_dicom_series(folder, series_key=first.series_key)
    assert chosen.shape_ijk == (12, 17, 9)
    assert _landmark_error_m(chosen, landmark_volume, located_landmarks_m) < 1e-6
    decision = _decision(chosen, "series")
    assert (decision.choice, decision.automatic) == (first.series_key, False)
    assert chosen.import_policy.settings[SERIES_KEY_SETTING] == first.series_key

    # The recorded policy repeats the import, and the series' own UID also selects it.
    assert read_dicom_series(folder, chosen.import_policy).content_hash == chosen.content_hash
    by_uid = read_dicom_series(folder, series_key=second.series_instance_uid)
    assert by_uid.shape_ijk == (10, 8, 5)
    assert import_volume(folder, series_key=second.series_key).content_hash == by_uid.content_hash


def test_files_in_subfolders_and_other_files_are_handled(
    landmark_volume: Any, write_series: Any, tmp_path: Path
) -> None:
    series = write_series(landmark_volume, "nested/deeper/series")
    (tmp_path / "nested" / "notes.txt").write_text("not a DICOM file", encoding="utf-8")
    (tmp_path / "nested" / "DICOMDIR").write_bytes(b"\x00" * 200)
    imported = read_dicom_series(tmp_path / "nested")
    assert imported.shape_ijk == (12, 17, 9)
    assert imported.metadata["skipped_non_dicom_files"] == 2
    assert _decision(imported, "series").automatic is True
    assert import_volume(series.directory).content_hash == imported.content_hash


def test_every_default_setting_is_recorded_with_the_import(
    landmark_volume: Any, write_series: Any
) -> None:
    series = write_series(landmark_volume)
    imported = read_dicom_series(series.directory)
    settings = imported.import_policy.settings
    assert {key: settings[key] for key in DICOM_SETTING_DEFAULTS} == dict(DICOM_SETTING_DEFAULTS)
    assert settings[SERIES_KEY_SETTING] == series.series_key


@pytest.mark.failure_scenario
def test_a_unit_override_is_refused_for_dicom(landmark_volume: Any, write_series: Any) -> None:
    series = write_series(landmark_volume)
    with pytest.raises(CortexNavError) as caught:
        read_dicom_series(series.directory, ImportPolicy(unit_override=SpatialUnit.METRE))
    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert "millimetres" in caught.value.message


@pytest.mark.failure_scenario
def test_a_factor_1000_error_in_dicom_spacing_is_detected(
    landmark_volume: Any, write_series: Any, edit_series: Any
) -> None:
    """Spacing and positions written in metres where DICOM requires millimetres."""
    series = write_series(landmark_volume)

    def metres(dataset: pydicom.Dataset, k: int) -> None:
        dataset.PixelSpacing = [_ds(float(v) / 1000.0) for v in dataset.PixelSpacing]
        dataset.ImagePositionPatient = [
            _ds(float(v) / 1000.0) for v in dataset.ImagePositionPatient
        ]

    edit_series(series, metres)
    with pytest.raises(CortexNavError) as caught:
        read_dicom_series(
            series.directory, ImportPolicy(settings={"slice_position_tolerance_m": 1e-9})
        )
    assert caught.value.code is ErrorCode.UNIT_MISMATCH
    assert "factor of 1000" in caught.value.message
    (info,) = list_dicom_series(
        series.directory, ImportPolicy(settings={"slice_position_tolerance_m": 1e-9})
    )
    assert info.supported is False
    assert info.unsupported_code is ErrorCode.UNIT_MISMATCH
