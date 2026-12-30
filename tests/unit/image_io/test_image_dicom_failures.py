"""DICOM series that must be refused: each gives a structured error and no volume."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
import pytest
from pydicom.encaps import encapsulate
from pydicom.uid import (
    UID,
    CTImageStorage,
    EnhancedMRImageStorage,
    JPEG2000Lossless,
    JPEGBaseline8Bit,
    JPEGLSLossless,
)
from pydicom.valuerep import format_number_as_ds

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io import import_volume, list_dicom_series, read_dicom_series

pytestmark = pytest.mark.failure_scenario


def _ds(value: float) -> str:
    return str(format_number_as_ds(float(value)))


def _refused(directory: Path, series_key: str) -> CortexNavError:
    """Import through both entry points and list the series.

    Both imports must raise the same error and return nothing, the error must name the
    series by its key, and the listing must report the series as unsupported for the same
    reason without raising.
    """
    with pytest.raises(CortexNavError) as direct:
        read_dicom_series(directory)
    with pytest.raises(CortexNavError) as dispatched:
        import_volume(directory)
    error = direct.value
    assert dispatched.value.code is error.code
    assert error.affected == f"dicom_series:{series_key}"
    assert error.action
    (info,) = list_dicom_series(directory)
    assert info.supported is False
    assert info.unsupported_code is error.code
    assert info.unsupported_reason == error.message
    assert info.shape_ijk is None
    return error


def test_duplicate_slice_positions_are_refused(
    landmark_volume: Any, write_series: Any, edit_series: Any
) -> None:
    series = write_series(landmark_volume)
    position_of_3: list[Any] = []

    def duplicate(dataset: pydicom.Dataset, k: int) -> None:
        if k == 3:
            position_of_3.extend(dataset.ImagePositionPatient)
        if k == 4:
            dataset.ImagePositionPatient = list(position_of_3)

    edit_series(series, duplicate)
    error = _refused(series.directory, series.series_key)
    assert error.code is ErrorCode.UNSUPPORTED_DICOM
    assert "same position" in error.message
    assert "InstanceNumber 4" in error.message
    assert "InstanceNumber 5" in error.message
    assert error.details["gap_mm"] == pytest.approx(0.0, abs=1e-9)


def test_a_repeated_acquisition_in_one_series_is_refused(
    landmark_volume: Any, write_series: Any, tmp_path: Path
) -> None:
    """Two echoes under one SeriesInstanceUID: every position occurs twice."""
    series = write_series(landmark_volume)
    for k, name in enumerate(series.file_names):
        dataset = pydicom.dcmread(series.directory / name)
        dataset.SOPInstanceUID = UID(f"2.25.{900000 + k}")
        dataset.file_meta.MediaStorageSOPInstanceUID = dataset.SOPInstanceUID
        dataset.InstanceNumber = 100 + k
        dataset.EchoTime = "80"
        dataset.save_as(series.directory / f"ECHO2_{k:03d}.dcm", enforce_file_format=True)
    error = _refused(series.directory, series.series_key)
    assert error.code is ErrorCode.UNSUPPORTED_DICOM
    assert "several echoes" in error.message


def test_a_missing_slice_is_refused(landmark_volume: Any, write_series: Any) -> None:
    series = write_series(landmark_volume)
    (series.directory / series.file_names[4]).unlink()
    error = _refused(series.directory, series.series_key)
    assert error.code is ErrorCode.UNSUPPORTED_DICOM
    assert "1 slice(s) are missing" in error.message
    assert "InstanceNumber 4" in error.message
    assert "InstanceNumber 6" in error.message
    assert error.details["missing_slices"] == 1
    assert error.details["gap_mm"] == pytest.approx(5.4, abs=1e-6)
    assert error.details["slice_spacing_mm"] == pytest.approx(2.7, abs=1e-6)


def test_irregular_slice_spacing_is_refused(
    landmark_volume: Any, write_series: Any, edit_series: Any
) -> None:
    series = write_series(landmark_volume)
    normal = np.cross(
        landmark_volume.direction[:, 0] * [-1, -1, 1], landmark_volume.direction[:, 1] * [-1, -1, 1]
    )

    def displace(dataset: pydicom.Dataset, k: int) -> None:
        if k == 5:
            position = np.array([float(v) for v in dataset.ImagePositionPatient]) + 0.4 * normal
            dataset.ImagePositionPatient = [_ds(v) for v in position]

    edit_series(series, displace)
    error = _refused(series.directory, series.series_key)
    assert error.code is ErrorCode.UNSUPPORTED_DICOM
    assert "slice spacing is irregular" in error.message
    assert error.details["slice_spacing_mm"] == pytest.approx(2.7, abs=1e-6)
    assert abs(error.details["gap_mm"] - 2.7) == pytest.approx(0.4, abs=1e-6)


def test_slowly_drifting_slice_spacing_is_refused(
    landmark_volume: Any, write_series: Any, edit_series: Any
) -> None:
    """Gaps that grow a little each slice: no single gap stands out, the stack still bends."""
    series = write_series(landmark_volume)
    normal = np.cross(
        landmark_volume.direction[:, 0] * [-1, -1, 1], landmark_volume.direction[:, 1] * [-1, -1, 1]
    )

    def stretch(dataset: pydicom.Dataset, k: int) -> None:
        position = np.array([float(v) for v in dataset.ImagePositionPatient])
        dataset.ImagePositionPatient = [_ds(v) for v in position + 0.02 * k * k * normal]

    edit_series(series, stretch)
    error = _refused(series.directory, series.series_key)
    assert error.code is ErrorCode.UNSUPPORTED_DICOM
    assert "irregular" in error.message


def test_a_gantry_tilted_stack_is_refused(
    landmark_volume: Any, write_series: Any, edit_series: Any
) -> None:
    """Each slice shifted within its plane in proportion to its index: a sheared stack."""
    series = write_series(landmark_volume)
    along_rows = landmark_volume.direction[:, 1] * [-1, -1, 1]  # LPS direction of the j axis

    def tilt(dataset: pydicom.Dataset, k: int) -> None:
        position = np.array([float(v) for v in dataset.ImagePositionPatient])
        dataset.ImagePositionPatient = [_ds(v) for v in position + 0.5 * k * along_rows]

    edit_series(series, tilt)
    error = _refused(series.directory, series.series_key)
    assert error.code is ErrorCode.UNSUPPORTED_DICOM
    assert "gantry-tilted or sheared" in error.message
    assert error.details["in_plane_offset_mm"] == pytest.approx(4.0, abs=1e-6)


def test_inconsistent_orientation_is_refused(
    landmark_volume: Any, write_series: Any, edit_series: Any
) -> None:
    series = write_series(landmark_volume)

    def turn(dataset: pydicom.Dataset, k: int) -> None:
        if k == 6:
            x, y = np.array([float(v) for v in dataset.ImageOrientationPatient]).reshape(2, 3)
            angle = np.deg2rad(3.0)
            turned_x = np.cos(angle) * x + np.sin(angle) * y
            turned_y = -np.sin(angle) * x + np.cos(angle) * y
            dataset.ImageOrientationPatient = [_ds(v) for v in (*turned_x, *turned_y)]

    edit_series(series, turn)
    error = _refused(series.directory, series.series_key)
    assert error.code is ErrorCode.UNSUPPORTED_DICOM
    assert "do not share one orientation" in error.message
    assert error.details["max_orientation_difference"] > 0.01


def test_orientation_that_is_not_orthonormal_is_refused(
    landmark_volume: Any, write_series: Any, edit_series: Any
) -> None:
    series = write_series(landmark_volume)

    def skew(dataset: pydicom.Dataset, k: int) -> None:
        x, y = np.array([float(v) for v in dataset.ImageOrientationPatient]).reshape(2, 3)
        dataset.ImageOrientationPatient = [_ds(v) for v in (*x, *(y + 0.1 * x))]

    edit_series(series, skew)
    error = _refused(series.directory, series.series_key)
    assert error.code is ErrorCode.UNSUPPORTED_DICOM
    assert "perpendicular unit vectors" in error.message


def test_inconsistent_pixel_spacing_is_refused(
    landmark_volume: Any, write_series: Any, edit_series: Any
) -> None:
    series = write_series(landmark_volume)

    def rescale(dataset: pydicom.Dataset, k: int) -> None:
        if k == 2:
            dataset.PixelSpacing = ["1.9", "1.2"]

    edit_series(series, rescale)
    error = _refused(series.directory, series.series_key)
    assert error.code is ErrorCode.UNSUPPORTED_DICOM
    assert "do not share one PixelSpacing" in error.message


def test_inconsistent_matrix_size_is_refused(
    landmark_volume: Any, write_series: Any, edit_series: Any
) -> None:
    series = write_series(landmark_volume)

    def crop(dataset: pydicom.Dataset, k: int) -> None:
        if k == 7:
            pixels = dataset.pixel_array[:16, :]
            dataset.Rows = 16
            dataset.PixelData = pixels.astype("<i2").tobytes()

    edit_series(series, crop)
    error = _refused(series.directory, series.series_key)
    assert error.code is ErrorCode.UNSUPPORTED_DICOM
    assert "do not share one matrix size" in error.message


@pytest.mark.parametrize(
    ("syntax", "name"),
    [
        (JPEGBaseline8Bit, "JPEG Baseline"),
        (JPEGLSLossless, "JPEG-LS Lossless"),
        (JPEG2000Lossless, "JPEG 2000"),
    ],
)
def test_compressed_transfer_syntax_is_refused_before_any_pixel_is_decoded(
    landmark_volume: Any, write_series: Any, edit_series: Any, syntax: UID, name: str
) -> None:
    series = write_series(landmark_volume)

    def compress(dataset: pydicom.Dataset, k: int) -> None:
        # The fragment is not a valid codestream; the import must stop at the header.
        dataset.file_meta.TransferSyntaxUID = syntax
        dataset.PixelData = encapsulate([b"\xff\xd8 not a real codestream \xff\xd9"])

    edit_series(series, compress)
    error = _refused(series.directory, series.series_key)
    assert error.code is ErrorCode.UNSUPPORTED_TRANSFER_SYNTAX
    assert error.details["transfer_syntax_uid"] == str(syntax)
    assert name in error.details["transfer_syntax_name"]
    assert "RLE Lossless" in error.message  # the message lists what is supported


def test_one_compressed_slice_among_plain_ones_is_refused(
    landmark_volume: Any, write_series: Any, edit_series: Any
) -> None:
    series = write_series(landmark_volume)

    def compress(dataset: pydicom.Dataset, k: int) -> None:
        if k == 8:
            dataset.file_meta.TransferSyntaxUID = JPEG2000Lossless
            dataset.PixelData = encapsulate([b"not a real codestream"])

    edit_series(series, compress)
    assert _refused(series.directory, series.series_key).code is (
        ErrorCode.UNSUPPORTED_TRANSFER_SYNTAX
    )


def test_enhanced_multiframe_mr_is_refused(
    landmark_volume: Any, write_series: Any, tmp_path: Path
) -> None:
    series = write_series(landmark_volume, "classic")
    dataset = pydicom.dcmread(series.directory / series.file_names[0])
    dataset.SOPClassUID = EnhancedMRImageStorage
    dataset.file_meta.MediaStorageSOPClassUID = EnhancedMRImageStorage
    dataset.NumberOfFrames = 9
    frames = np.transpose(landmark_volume.data_ijk, (2, 1, 0))
    dataset.PixelData = np.ascontiguousarray(frames, dtype="<i2").tobytes()
    folder = tmp_path / "enhanced"
    folder.mkdir()
    dataset.save_as(folder / "enhanced.dcm", enforce_file_format=True)
    error = _refused(folder, series.series_key)
    assert error.code is ErrorCode.UNSUPPORTED_DICOM
    assert "enhanced or multiframe" in error.message
    assert error.details["number_of_frames"] == 9
    assert error.details["sop_class_uid"] == str(EnhancedMRImageStorage)


def test_a_multiframe_object_of_the_classic_class_is_refused(
    landmark_volume: Any, write_series: Any, edit_series: Any
) -> None:
    series = write_series(landmark_volume)

    def frames(dataset: pydicom.Dataset, k: int) -> None:
        dataset.NumberOfFrames = 2
        dataset.PixelData = dataset.PixelData * 2

    edit_series(series, frames)
    error = _refused(series.directory, series.series_key)
    assert error.code is ErrorCode.UNSUPPORTED_DICOM
    assert "multiframe" in error.message


def test_a_non_mr_object_is_refused(
    landmark_volume: Any, write_series: Any, edit_series: Any
) -> None:
    series = write_series(landmark_volume)

    def as_ct(dataset: pydicom.Dataset, k: int) -> None:
        dataset.SOPClassUID = CTImageStorage
        dataset.file_meta.MediaStorageSOPClassUID = CTImageStorage
        dataset.Modality = "CT"

    edit_series(series, as_ct)
    error = _refused(series.directory, series.series_key)
    assert error.code is ErrorCode.UNSUPPORTED_DICOM
    assert "not an MR image series" in error.message
    assert error.details["modality"] == "CT"


def test_an_mr_class_with_another_modality_is_refused(
    landmark_volume: Any, write_series: Any, edit_series: Any
) -> None:
    series = write_series(landmark_volume)

    def relabel(dataset: pydicom.Dataset, k: int) -> None:
        dataset.Modality = "PT"

    edit_series(series, relabel)
    assert _refused(series.directory, series.series_key).code is ErrorCode.UNSUPPORTED_DICOM


@pytest.mark.parametrize(
    "keyword",
    ["ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing", "Rows", "BitsStored"],
)
def test_a_missing_required_attribute_is_refused(
    landmark_volume: Any, write_series: Any, edit_series: Any, keyword: str
) -> None:
    series = write_series(landmark_volume)

    def remove(dataset: pydicom.Dataset, k: int) -> None:
        if k == 2:
            del dataset[keyword]

    edit_series(series, remove)
    error = _refused(series.directory, series.series_key)
    assert error.code is ErrorCode.UNSUPPORTED_DICOM
    assert keyword in error.message
    assert error.details["attributes"] == [keyword]
    assert "InstanceNumber 3" in error.message


def test_colour_pixels_are_refused(
    landmark_volume: Any, write_series: Any, edit_series: Any
) -> None:
    series = write_series(landmark_volume)

    def colour(dataset: pydicom.Dataset, k: int) -> None:
        dataset.SamplesPerPixel = 3
        dataset.PhotometricInterpretation = "RGB"
        dataset.PlanarConfiguration = 0

    edit_series(series, colour)
    error = _refused(series.directory, series.series_key)
    assert error.code is ErrorCode.UNSUPPORTED_DICOM
    assert "MONOCHROME2" in error.message


def test_truncated_pixel_data_is_refused_without_a_partial_volume(
    landmark_volume: Any, write_series: Any, edit_series: Any
) -> None:
    series = write_series(landmark_volume)

    def truncate(dataset: pydicom.Dataset, k: int) -> None:
        if k == 8:
            dataset.PixelData = dataset.PixelData[:100]

    edit_series(series, truncate)
    with pytest.raises(CortexNavError) as caught:
        read_dicom_series(series.directory)
    assert caught.value.code is ErrorCode.UNSUPPORTED_DICOM
    assert "cannot be decoded" in caught.value.message
    assert "No volume was produced" in caught.value.message


def test_zero_pixel_spacing_is_refused(
    landmark_volume: Any, write_series: Any, edit_series: Any
) -> None:
    series = write_series(landmark_volume)

    def zero(dataset: pydicom.Dataset, k: int) -> None:
        dataset.PixelSpacing = ["0", "1.1"]

    edit_series(series, zero)
    error = _refused(series.directory, series.series_key)
    assert error.code is ErrorCode.UNSUPPORTED_DICOM
    assert "PixelSpacing" in error.message


def test_a_folder_without_dicom_files_is_refused(tmp_path: Path) -> None:
    (tmp_path / "readme.txt").write_text("nothing to import", encoding="utf-8")
    with pytest.raises(CortexNavError) as caught:
        read_dicom_series(tmp_path)
    assert caught.value.code is ErrorCode.UNSUPPORTED_DICOM
    assert caught.value.details == {"skipped_files": 1}
    assert list_dicom_series(tmp_path) == ()


def test_missing_folder_and_single_file_paths_are_input_errors(
    landmark_volume: Any, write_series: Any, tmp_path: Path
) -> None:
    with pytest.raises(CortexNavError) as caught:
        read_dicom_series(tmp_path / "absent")
    assert caught.value.code is ErrorCode.NOT_FOUND
    series = write_series(landmark_volume)
    with pytest.raises(CortexNavError) as caught:
        read_dicom_series(series.directory / series.file_names[0])
    assert caught.value.code is ErrorCode.INVALID_INPUT
    with pytest.raises(CortexNavError) as caught:
        import_volume(series.directory / series.file_names[0])
    assert caught.value.code is ErrorCode.UNSUPPORTED_IMAGE


def test_an_unknown_series_key_is_not_found(landmark_volume: Any, write_series: Any) -> None:
    series = write_series(landmark_volume)
    with pytest.raises(CortexNavError) as caught:
        read_dicom_series(series.directory, series_key="0000000000000000")
    assert caught.value.code is ErrorCode.NOT_FOUND
    assert caught.value.details == {"available_series_keys": [series.series_key]}


def test_one_bad_series_does_not_hide_a_good_one(
    landmark_volume: Any, write_series: Any, edit_series: Any, tmp_path: Path
) -> None:
    good = write_series(landmark_volume, "study/good")
    bad = write_series(landmark_volume, "study/bad", uid_seed="bad", series_number=2)
    (bad.directory / bad.file_names[3]).unlink()
    infos = {info.series_key: info for info in list_dicom_series(tmp_path / "study")}
    assert infos[good.series_key].supported is True
    assert infos[bad.series_key].supported is False
    assert infos[bad.series_key].unsupported_code is ErrorCode.UNSUPPORTED_DICOM
    imported = read_dicom_series(tmp_path / "study", series_key=good.series_key)
    assert np.array_equal(imported.data_ijk, landmark_volume.data_ijk)


def _change_one(keyword: str, value: Any) -> Callable[[pydicom.Dataset, int], None]:
    def change(dataset: pydicom.Dataset, k: int) -> None:
        setattr(dataset, keyword, value)

    return change


def test_unsupported_bit_depth_is_refused(
    landmark_volume: Any, write_series: Any, edit_series: Any
) -> None:
    series = write_series(landmark_volume)
    edit_series(series, _change_one("HighBit", 12))
    error = _refused(series.directory, series.series_key)
    assert error.code is ErrorCode.UNSUPPORTED_DICOM
    assert "pixel encoding is not supported" in error.message
