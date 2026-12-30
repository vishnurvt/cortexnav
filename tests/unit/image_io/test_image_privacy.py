"""No personal identifier from a DICOM file reaches results, errors, logs or metadata."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pydicom
import pytest
from pydicom.encaps import encapsulate
from pydicom.uid import JPEG2000Lossless

from mri_robot_core.errors import CortexNavError
from mri_robot_core.image_io import dicom as dicom_module
from mri_robot_core.image_io import import_volume, list_dicom_series, read_dicom_series
from mri_robot_core.models import FRAME_IMAGE_REFERENCE, ArtifactRef, DataOrigin

IDENTIFIERS = {
    "PatientName": "ZEBRAFISH^QUINCY",
    "PatientID": "MRN-88442211",
    "PatientBirthDate": "19630517",
    "PatientAddress": "17 Larkspur Crescent",
    "OtherPatientIDs": "NHS-5550001",
    "ReferringPhysicianName": "OKONKWO^ADAEZE",
    "OperatorsName": "VANTONGEREN^P",
    "InstitutionName": "Saint Wilgefortis Infirmary",
    "StationName": "MRSCANNER77",
    "AccessionNumber": "ACC-90210-77",
    "StudyDate": "20240229",
    "StudyDescription": "Follow-up for Quincy Zebrafish",
    "SeriesDescription": "t1 Zebrafish repeat",
    "ImageComments": "Patient Zebrafish moved during scan",
    "DeviceSerialNumber": "SN-4471-XQ",
}
NEEDLES = (
    "ZEBRAFISH",
    "Zebrafish",
    "QUINCY",
    "Quincy",
    "88442211",
    "19630517",
    "Larkspur",
    "5550001",
    "OKONKWO",
    "VANTONGEREN",
    "Wilgefortis",
    "MRSCANNER77",
    "90210",
    "20240229",
    "4471",
)


@pytest.fixture
def identified_series(landmark_volume: Any, write_series: Any, edit_series: Any) -> Any:
    """A series carrying invented personal identifiers in its header and its file names."""
    series = write_series(landmark_volume, "ZEBRAFISH_QUINCY_19630517")

    def identify(dataset: pydicom.Dataset, k: int) -> None:
        for keyword, value in IDENTIFIERS.items():
            setattr(dataset, keyword, value)
        dataset.add_new((0x0011, 0x0010), "LO", "PRIVATE CREATOR")
        dataset.add_new((0x0011, 0x1001), "LO", "Zebrafish private note")

    edit_series(series, identify)
    return series


def _uids(series: Any) -> list[str]:
    dataset = pydicom.dcmread(series.directory / series.file_names[0], stop_before_pixels=True)
    return [
        str(dataset.SeriesInstanceUID),
        str(dataset.StudyInstanceUID),
        str(dataset.SOPInstanceUID),
        str(dataset.FrameOfReferenceUID),
    ]


def _assert_clean(text: str, series: Any) -> None:
    for needle in (*NEEDLES, *_uids(series), str(series.directory), series.directory.name):
        assert needle not in text, f"{needle!r} leaked"
    for name in series.file_names:
        assert name not in text


def _error_text(error: CortexNavError) -> str:
    return json.dumps(
        {
            "message": error.message,
            "action": error.action,
            "affected": error.affected,
            "details": error.details,
            "text": str(error),
            "cause": repr(error.__cause__),
        }
    )


def test_fixture_really_holds_the_identifiers(identified_series: Any) -> None:
    dataset = pydicom.dcmread(identified_series.directory / identified_series.file_names[0])
    assert str(dataset.PatientName) == "ZEBRAFISH^QUINCY"
    assert dataset.InstitutionName == "Saint Wilgefortis Infirmary"


def test_import_result_holds_no_identifier(
    identified_series: Any, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG):
        imported = read_dicom_series(identified_series.directory)
    record = imported.to_volume(
        id="vol-fixed",
        label="Fixed volume",
        frame=FRAME_IMAGE_REFERENCE,
        data_origin=DataOrigin.IMPORTED,
        artifact=ArtifactRef(
            id="art-volume",
            sha256=imported.content_hash,
            relative_path="artifacts/volume.npy",
            size_bytes=1,
            media_type="application/x-npy",
            created_utc="2026-01-02T03:04:05Z",
        ),
        created_utc="2026-01-02T03:04:05Z",
    )
    text = record.model_dump_json() + json.dumps(imported.metadata)
    _assert_clean(text, identified_series)
    _assert_clean(caplog.text, identified_series)
    # The series is known only by a key derived from its identifier.
    assert imported.metadata["series_key"] == identified_series.series_key


def test_series_listing_holds_no_identifier(identified_series: Any) -> None:
    infos = list_dicom_series(identified_series.directory)
    text = json.dumps([info.model_dump(mode="json") for info in infos])
    _assert_clean(text, identified_series)


@pytest.mark.failure_scenario
def test_errors_hold_no_identifier(
    identified_series: Any, edit_series: Any, caplog: pytest.LogCaptureFixture
) -> None:
    series = identified_series
    texts = []
    with caplog.at_level(logging.DEBUG):
        # A missing slice.
        (series.directory / series.file_names[4]).rename(series.directory.parent / "held.dcm")
        with pytest.raises(CortexNavError) as caught:
            import_volume(series.directory)
        texts.append(_error_text(caught.value))
        (series.directory.parent / "held.dcm").rename(series.directory / series.file_names[4])

        # An unknown series key.
        with pytest.raises(CortexNavError) as caught:
            read_dicom_series(series.directory, series_key="ffffffffffffffff")
        texts.append(_error_text(caught.value))

        # Truncated pixel data, which fails inside the decoder.
        def truncate(dataset: pydicom.Dataset, k: int) -> None:
            if k == 2:
                dataset.PixelData = dataset.PixelData[:50]

        edit_series(series, truncate)
        with pytest.raises(CortexNavError) as caught:
            read_dicom_series(series.directory)
        texts.append(_error_text(caught.value))
        assert caught.value.__cause__ is None

        # A compressed transfer syntax.
        def compress(dataset: pydicom.Dataset, k: int) -> None:
            dataset.file_meta.TransferSyntaxUID = JPEG2000Lossless
            dataset.PixelData = encapsulate([b"not a real codestream"])

        edit_series(series, compress)
        with pytest.raises(CortexNavError) as caught:
            read_dicom_series(series.directory)
        texts.append(_error_text(caught.value))
    assert len(texts) == 4
    for text in texts:
        _assert_clean(text, series)
    _assert_clean(caplog.text, series)


@pytest.mark.failure_scenario
def test_ambiguous_series_error_lists_series_without_identifiers(
    identified_series: Any, landmark_volume: Any, write_series: Any, tmp_path: Path
) -> None:
    other = write_series(landmark_volume, "ZEBRAFISH_QUINCY_19630517/second", uid_seed="second")
    with pytest.raises(CortexNavError) as caught:
        read_dicom_series(identified_series.directory)
    assert len(caught.value.details["series"]) == 2
    _assert_clean(_error_text(caught.value), identified_series)
    assert other.series_instance_uid not in _error_text(caught.value)


def test_only_allow_listed_attributes_are_ever_loaded(
    identified_series: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every read of a file names the attributes it wants, and none is an identifier."""
    requested: list[set[str]] = []
    loaded: set[str] = set()
    real = pydicom.dcmread

    def recording(path: Any, *args: Any, **kwargs: Any) -> Any:
        requested.append(set(kwargs["specific_tags"]))
        dataset = real(path, *args, **kwargs)
        loaded.update(element.keyword for element in dataset)
        return dataset

    monkeypatch.setattr(dicom_module.pydicom, "dcmread", recording)
    read_dicom_series(identified_series.directory)
    list_dicom_series(identified_series.directory)
    monkeypatch.undo()

    assert requested
    forbidden = set(IDENTIFIERS) | {"StudyInstanceUID", "SOPInstanceUID", "FrameOfReferenceUID"}
    for tags in requested:
        assert not tags & forbidden
    assert not loaded & forbidden
    assert "PixelSpacing" in loaded
