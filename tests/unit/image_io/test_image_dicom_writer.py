"""The writer of synthetic classic MR series used for the phantom fixtures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pydicom
import pytest

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io import (
    SYNTHETIC_PATIENT_ID,
    SYNTHETIC_PATIENT_NAME,
    write_synthetic_mr_series,
)
from mri_robot_core.image_io.dicom_writer import SYNTHETIC_STATEMENT, synthetic_uid


def test_written_files_are_classic_mr_with_synthetic_identity(
    landmark_volume: Any, write_series: Any
) -> None:
    series = write_series(landmark_volume, series_description="Landmark test image")
    assert series.file_names == tuple(f"IM{n:04d}.dcm" for n in range(1, 10))
    for k, name in enumerate(series.file_names):
        dataset = pydicom.dcmread(series.directory / name)
        assert dataset.SOPClassUID == "1.2.840.10008.5.1.4.1.1.4"
        assert dataset.file_meta.TransferSyntaxUID == "1.2.840.10008.1.2.1"
        assert dataset.Modality == "MR"
        assert str(dataset.PatientName) == SYNTHETIC_PATIENT_NAME == "PHANTOM^SYNTHETIC"
        assert dataset.PatientID == SYNTHETIC_PATIENT_ID
        assert dataset.PatientBirthDate == ""
        assert dataset.StudyDate == ""
        assert dataset.ImageComments == SYNTHETIC_STATEMENT
        assert "Not patient data" in dataset.ImageComments
        assert dataset.InstanceNumber == k + 1
        assert dataset.SeriesInstanceUID == series.series_instance_uid
        assert dataset.pixel_array.dtype == np.int16


def test_geometry_attributes_follow_the_affine(landmark_volume: Any, write_series: Any) -> None:
    series = write_series(landmark_volume)
    to_lps = np.array([-1.0, -1.0, 1.0])
    for k in (0, 5, 8):
        dataset = pydicom.dcmread(series.directory / series.file_names[k])
        orientation = np.array([float(v) for v in dataset.ImageOrientationPatient])
        assert np.allclose(orientation[:3], landmark_volume.direction[:, 0] * to_lps, atol=1e-12)
        assert np.allclose(orientation[3:], landmark_volume.direction[:, 1] * to_lps, atol=1e-12)
        expected = (
            (
                landmark_volume.origin_m
                + k * landmark_volume.spacing_m[2] * landmark_volume.direction[:, 2]
            )
            * to_lps
            * 1000.0
        )
        position = np.array([float(v) for v in dataset.ImagePositionPatient])
        assert np.allclose(position, expected, atol=1e-9)
        assert all(len(str(v)) <= 16 for v in dataset.ImagePositionPatient)


def test_equal_input_gives_byte_identical_files(landmark_volume: Any, tmp_path: Path) -> None:
    arguments = (landmark_volume.data_ijk, landmark_volume.affine_ras_m_from_voxel)
    first = write_synthetic_mr_series(tmp_path / "a", *arguments, uid_seed="same")
    second = write_synthetic_mr_series(tmp_path / "b", *arguments, uid_seed="same")
    other = write_synthetic_mr_series(tmp_path / "c", *arguments, uid_seed="other")
    assert first.series_key == second.series_key != other.series_key
    for name in first.file_names:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
        assert (tmp_path / "a" / name).read_bytes() != (tmp_path / "c" / name).read_bytes()


def test_series_of_one_study_share_the_study_identifier(
    landmark_volume: Any, tmp_path: Path
) -> None:
    arguments = (landmark_volume.data_ijk, landmark_volume.affine_ras_m_from_voxel)
    first = write_synthetic_mr_series(tmp_path / "a", *arguments, uid_seed="a", study_seed="s")
    second = write_synthetic_mr_series(tmp_path / "b", *arguments, uid_seed="b", study_seed="s")
    one = pydicom.dcmread(first.directory / "IM0001.dcm", stop_before_pixels=True)
    two = pydicom.dcmread(second.directory / "IM0001.dcm", stop_before_pixels=True)
    assert one.StudyInstanceUID == two.StudyInstanceUID
    assert one.SeriesInstanceUID != two.SeriesInstanceUID
    assert one.SOPInstanceUID != two.SOPInstanceUID


def test_derived_identifiers_are_valid_and_stable() -> None:
    uid = synthetic_uid("series", "seed")
    assert uid == synthetic_uid("series", "seed")
    assert uid != synthetic_uid("series", "other")
    assert uid.startswith("2.25.")
    assert len(uid) <= 64
    assert pydicom.uid.UID(uid).is_valid


@pytest.mark.failure_scenario
def test_writer_refuses_what_a_classic_series_cannot_hold(
    landmark_volume: Any, make_landmark_volume: Any, tmp_path: Path
) -> None:
    affine = landmark_volume.affine_ras_m_from_voxel
    with pytest.raises(CortexNavError) as caught:
        write_synthetic_mr_series(
            tmp_path / "float", landmark_volume.data_ijk.astype(np.float32), affine, uid_seed="x"
        )
    assert caught.value.code is ErrorCode.INVALID_INPUT

    left_handed = make_landmark_volume(base=np.diag([1.0, 1.0, -1.0]))
    with pytest.raises(CortexNavError) as caught:
        write_synthetic_mr_series(
            tmp_path / "left",
            left_handed.data_ijk,
            left_handed.affine_ras_m_from_voxel,
            uid_seed="x",
        )
    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert not (tmp_path / "left").exists()

    with pytest.raises(CortexNavError) as caught:
        write_synthetic_mr_series(
            tmp_path / "order",
            landmark_volume.data_ijk,
            affine,
            uid_seed="x",
            instance_number_by_k=[1, 1, 2, 3, 4, 5, 6, 7, 8],
        )
    assert caught.value.code is ErrorCode.INVALID_INPUT


@pytest.mark.failure_scenario
def test_writer_never_overwrites_a_series(landmark_volume: Any, tmp_path: Path) -> None:
    arguments = (landmark_volume.data_ijk, landmark_volume.affine_ras_m_from_voxel)
    write_synthetic_mr_series(tmp_path / "a", *arguments, uid_seed="first")
    before = (tmp_path / "a" / "IM0003.dcm").read_bytes()
    with pytest.raises(CortexNavError) as caught:
        write_synthetic_mr_series(tmp_path / "a", *arguments, uid_seed="second")
    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert (tmp_path / "a" / "IM0003.dcm").read_bytes() == before
