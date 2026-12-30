"""Fetching the public sample: source checks, checksum, cache and conversion.

No test here uses the network. Downloads are replaced by a function that delivers a small
synthetic NRRD file, and a guard fails any test that tries to open a connection.
"""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import SimpleITK as sitk  # noqa: N813

from mri_robot_core import sample_data
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io import read_nifti, sitk_image_from_array
from mri_robot_core.sample_data import (
    SAMPLE_MANIFEST_NAME,
    SLICER_TESTING_DATA_URL,
    SampleSource,
    download_https,
    fetch_sample,
    sample_source,
    sample_sources,
    verify_source_url,
)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that reaches the point of opening a connection."""

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a test tried to use the network")

    monkeypatch.setattr(urllib.request, "build_opener", refuse)
    monkeypatch.setattr(urllib.request, "urlopen", refuse)


@pytest.fixture
def nrrd_bytes(tmp_path: Path, landmark_volume: Any) -> bytes:
    """The landmark volume as an NRRD file, the format of the public sample."""
    image = sitk_image_from_array(landmark_volume.data_ijk, landmark_volume.affine_ras_m_from_voxel)
    path = tmp_path / "source" / "landmarks.nrrd"
    path.parent.mkdir()
    sitk.WriteImage(image, str(path), useCompression=True)
    return path.read_bytes()


def _source(payload: bytes, **changes: Any) -> SampleSource:
    digest = hashlib.sha256(payload).hexdigest()
    fields: dict[str, Any] = {
        "name": "LandmarkSample",
        "title": "Synthetic landmark sample",
        "url": f"{SLICER_TESTING_DATA_URL}SHA256/{digest}",
        "file_name": "landmarks.nrrd",
        "sha256": digest,
        "nifti_file_name": "LandmarkSample.nii.gz",
        "description": "A synthetic stand-in for the public sample, used by the tests.",
        "terms": "Test data.",
        "attribution": "Test suite.",
        "documented_in": "Test suite.",
    }
    fields.update(changes)
    return SampleSource(**fields)


def _delivering(payload: bytes, calls: list[str]) -> Callable[[str, Path, int], None]:
    def download(url: str, destination: Path, max_bytes: int) -> None:
        calls.append(url)
        assert len(payload) <= max_bytes
        destination.write_bytes(payload)

    return download


def _never(url: str, destination: Path, max_bytes: int) -> None:
    raise AssertionError("the cache should have been used")


# --------------------------------------------------------------------------------------
# The documented source
# --------------------------------------------------------------------------------------


def test_mrhead_entry_is_the_documented_one() -> None:
    (source,) = sample_sources()
    assert source is sample_source("MRHead")
    checksum = "cc211f0dfd9a05ca3841ce1141b292898b2dd2d3f08286affadf823a7e58df93"
    assert source.sha256 == checksum
    assert source.url == (
        "https://github.com/Slicer/SlicerTestingData/releases/download/SHA256/" + checksum
    )
    assert source.file_name == "MR-head.nrrd"
    assert "donated" in source.terms
    assert "without any restrictions" in source.terms
    assert "3D Slicer" in source.attribution
    assert "SampleData.py" in source.documented_in
    # It is a real head MRI, and is described as such, never as a phantom.
    assert "real person" in source.description
    assert "not a synthetic phantom" in source.description
    verify_source_url(source)


def test_unknown_sample_name_is_not_found() -> None:
    with pytest.raises(CortexNavError) as caught:
        sample_source("CTChest")
    assert caught.value.code is ErrorCode.NOT_FOUND
    assert "MRHead" in caught.value.message


@pytest.mark.failure_scenario
@pytest.mark.parametrize(
    "url",
    [
        "https://example.org/SHA256/{sha}",
        "http://github.com/Slicer/SlicerTestingData/releases/download/SHA256/{sha}",
        "https://github.com/Slicer/SlicerTestingData/releases/download/SHA256/" + "0" * 64,
        "https://github.com/Slicer/SlicerTestingData/releases/download/MD5/{sha}",
    ],
    ids=["other-host", "not-https", "other-checksum", "other-layout"],
)
def test_an_undocumented_address_is_refused_before_any_download(
    tmp_path: Path, nrrd_bytes: bytes, url: str
) -> None:
    digest = hashlib.sha256(nrrd_bytes).hexdigest()
    source = _source(nrrd_bytes, url=url.format(sha=digest))
    calls: list[str] = []
    with pytest.raises(CortexNavError) as caught:
        fetch_sample(tmp_path / "cache", source, downloader=_delivering(nrrd_bytes, calls))
    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert "nothing was downloaded" in caught.value.message
    assert calls == []
    assert not (tmp_path / "cache").exists()


# --------------------------------------------------------------------------------------
# Fetching
# --------------------------------------------------------------------------------------


def test_fetch_downloads_verifies_converts_and_records_the_source(
    tmp_path: Path, nrrd_bytes: bytes, landmark_volume: Any, located_landmarks_m: Any
) -> None:
    source = _source(nrrd_bytes)
    calls: list[str] = []
    fetched = fetch_sample(tmp_path / "cache", source, downloader=_delivering(nrrd_bytes, calls))
    assert calls == [source.url]
    assert fetched.downloaded is True
    assert fetched.directory == tmp_path / "cache" / "LandmarkSample"
    assert sorted(path.name for path in fetched.directory.iterdir()) == [
        "LandmarkSample.nii.gz",
        "landmarks.nrrd",
        "source.json",
    ]
    assert fetched.original_path.read_bytes() == nrrd_bytes
    assert fetched.manifest_path.name == SAMPLE_MANIFEST_NAME

    manifest = json.loads(fetched.manifest_path.read_text("utf-8"))
    assert manifest == fetched.manifest
    assert manifest["schema"] == "cortexnav.sample_source"
    assert manifest["data_origin"] == "public_sample"
    assert manifest["source"] == source.model_dump(mode="json")
    assert manifest["source"]["terms"] == "Test data."
    assert manifest["source"]["attribution"] == "Test suite."
    assert manifest["original"] == {
        "file_name": "landmarks.nrrd",
        "sha256": source.sha256,
        "size_bytes": len(nrrd_bytes),
        "checksum_verified": True,
    }
    assert "no accuracy" in manifest["statement"].lower()
    assert manifest["recorded_utc"].endswith("Z")

    imported = read_nifti(fetched.nifti_path)
    derived = manifest["derived"]
    assert derived["content_hash"] == imported.content_hash
    assert derived["shape_ijk"] == [12, 17, 9]
    assert derived["dtype"] == "int16"
    assert derived["sha256"] == hashlib.sha256(fetched.nifti_path.read_bytes()).hexdigest()
    assert derived["header_geometry_difference_m"] < 1e-9
    # The conversion keeps every voxel and puts every landmark where it belongs.
    assert np.array_equal(imported.data_ijk, landmark_volume.data_ijk)
    errors = np.linalg.norm(
        located_landmarks_m(imported, landmark_volume) - landmark_volume.landmark_positions_m(),
        axis=1,
    )
    assert errors.max() < 1e-6


def test_second_fetch_uses_the_cache_without_a_download(tmp_path: Path, nrrd_bytes: bytes) -> None:
    source = _source(nrrd_bytes)
    first = fetch_sample(tmp_path / "cache", source, downloader=_delivering(nrrd_bytes, []))
    again = fetch_sample(tmp_path / "cache", source, downloader=_never)
    offline = fetch_sample(tmp_path / "cache", source, allow_download=False)
    assert again.downloaded is False
    assert offline.downloaded is False
    assert again.manifest == first.manifest == offline.manifest
    assert again.nifti_path.read_bytes() == first.nifti_path.read_bytes()


def test_a_missing_conversion_is_rebuilt_from_the_cached_original(
    tmp_path: Path, nrrd_bytes: bytes
) -> None:
    source = _source(nrrd_bytes)
    first = fetch_sample(tmp_path / "cache", source, downloader=_delivering(nrrd_bytes, []))
    converted = first.nifti_path.read_bytes()
    first.nifti_path.unlink()
    first.manifest_path.write_text("{ damaged", encoding="utf-8")
    again = fetch_sample(tmp_path / "cache", source, downloader=_never)
    assert again.nifti_path.read_bytes() == converted
    assert again.manifest["derived"] == first.manifest["derived"]


@pytest.mark.failure_scenario
def test_without_cache_and_without_download_the_sample_is_unavailable(
    tmp_path: Path, nrrd_bytes: bytes
) -> None:
    with pytest.raises(CortexNavError) as caught:
        fetch_sample(tmp_path / "cache", _source(nrrd_bytes), allow_download=False)
    error = caught.value
    assert error.code is ErrorCode.SAMPLE_UNAVAILABLE
    assert error.recoverable is True
    assert "phantom fixtures work offline" in error.action


@pytest.mark.failure_scenario
def test_a_failed_download_is_reported_and_leaves_no_file(
    tmp_path: Path, nrrd_bytes: bytes
) -> None:
    def failing(url: str, destination: Path, max_bytes: int) -> None:
        destination.write_bytes(nrrd_bytes[:100])
        raise CortexNavError(
            ErrorCode.SAMPLE_UNAVAILABLE, "The sample could not be downloaded: timed out.", "sample"
        )

    with pytest.raises(CortexNavError) as caught:
        fetch_sample(tmp_path / "cache", _source(nrrd_bytes), downloader=failing)
    assert caught.value.code is ErrorCode.SAMPLE_UNAVAILABLE
    assert list((tmp_path / "cache" / "LandmarkSample").iterdir()) == []


@pytest.mark.failure_scenario
def test_a_download_with_the_wrong_checksum_is_discarded(tmp_path: Path, nrrd_bytes: bytes) -> None:
    tampered = bytearray(nrrd_bytes)
    tampered[-1] ^= 0xFF
    with pytest.raises(CortexNavError) as caught:
        fetch_sample(
            tmp_path / "cache", _source(nrrd_bytes), downloader=_delivering(bytes(tampered), [])
        )
    error = caught.value
    assert error.code is ErrorCode.ARTIFACT_CORRUPTED
    assert "was discarded" in error.message
    assert list((tmp_path / "cache" / "LandmarkSample").iterdir()) == []


@pytest.mark.failure_scenario
def test_a_damaged_cached_file_is_reported_not_used(tmp_path: Path, nrrd_bytes: bytes) -> None:
    source = _source(nrrd_bytes)
    fetched = fetch_sample(tmp_path / "cache", source, downloader=_delivering(nrrd_bytes, []))
    fetched.original_path.write_bytes(nrrd_bytes + b"extra")
    with pytest.raises(CortexNavError) as caught:
        fetch_sample(tmp_path / "cache", source, downloader=_never)
    assert caught.value.code is ErrorCode.ARTIFACT_CORRUPTED
    assert "Delete the cached sample folder" in caught.value.action


@pytest.mark.failure_scenario
def test_an_image_without_a_stated_patient_space_is_not_converted(
    tmp_path: Path, landmark_volume: Any
) -> None:
    image = sitk_image_from_array(landmark_volume.data_ijk, landmark_volume.affine_ras_m_from_voxel)
    path = tmp_path / "plain.nrrd"
    sitk.WriteImage(image, str(path), useCompression=False)
    payload = path.read_bytes().replace(b"space: left-posterior-superior", b"space: scanner-xyz")
    assert b"scanner-xyz" in payload
    with pytest.raises(CortexNavError) as caught:
        fetch_sample(tmp_path / "cache", _source(payload), downloader=_delivering(payload, []))
    error = caught.value
    assert error.code is ErrorCode.UNSUPPORTED_IMAGE
    assert "patient space" in error.message
    assert not (tmp_path / "cache" / "LandmarkSample" / "LandmarkSample.nii.gz").exists()
    assert not (tmp_path / "cache" / "LandmarkSample" / "source.json").exists()


@pytest.mark.failure_scenario
def test_a_file_that_is_not_an_image_is_not_converted(tmp_path: Path) -> None:
    payload = b"NRRD0004\nthis is not a real image\n\n" + b"\x00" * 64
    with pytest.raises(CortexNavError) as caught:
        fetch_sample(tmp_path / "cache", _source(payload), downloader=_delivering(payload, []))
    assert caught.value.code is ErrorCode.UNSUPPORTED_IMAGE


# --------------------------------------------------------------------------------------
# The HTTPS download
# --------------------------------------------------------------------------------------


@pytest.mark.failure_scenario
@pytest.mark.parametrize(
    "url",
    [
        "https://example.org/file",
        "http://github.com/file",
        "https://github.com.example.org/file",
        "https://notgithub.com/file",
        "file:///etc/hostname",
    ],
)
def test_download_refuses_hosts_other_than_github(tmp_path: Path, url: str) -> None:
    with pytest.raises(CortexNavError) as caught:
        download_https(url, tmp_path / "out.bin", 1000)
    assert caught.value.code is ErrorCode.SAMPLE_UNAVAILABLE
    assert not (tmp_path / "out.bin").exists()


@pytest.mark.failure_scenario
def test_redirects_are_followed_only_to_github_hosts() -> None:
    handler = sample_data._GitHubOnlyRedirects()
    request = urllib.request.Request("https://github.com/Slicer/file")
    allowed = handler.redirect_request(
        request, None, 302, "Found", {}, "https://release-assets.githubusercontent.com/x"
    )
    assert allowed is not None
    assert allowed.full_url == "https://release-assets.githubusercontent.com/x"
    for target in ("https://example.org/x", "http://release-assets.githubusercontent.com/x"):
        with pytest.raises(urllib.error.URLError):
            handler.redirect_request(request, None, 302, "Found", {}, target)


@pytest.mark.failure_scenario
def test_network_failure_becomes_sample_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Unreachable:
        def open(self, request: Any, timeout: float) -> Any:
            raise urllib.error.URLError("Temporary failure in name resolution")

    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: Unreachable())
    with pytest.raises(CortexNavError) as caught:
        download_https("https://github.com/Slicer/file", tmp_path / "out.bin", 1000)
    error = caught.value
    assert error.code is ErrorCode.SAMPLE_UNAVAILABLE
    assert "name resolution" in error.message
    assert "phantom fixtures work offline" in error.action


@pytest.mark.failure_scenario
def test_an_oversized_download_is_stopped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Body:
        def __init__(self) -> None:
            self.sent = 0

        def read(self, size: int) -> bytes:
            self.sent += size
            return b"x" * size

        def __enter__(self) -> Body:
            return self

        def __exit__(self, *exc: Any) -> None:
            return None

    class Endless:
        def open(self, request: Any, timeout: float) -> Body:
            assert request.get_header("User-agent") == "sample-data-fetch"
            return Body()

    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: Endless())
    with pytest.raises(CortexNavError) as caught:
        download_https("https://github.com/Slicer/file", tmp_path / "out.bin", 200_000)
    assert caught.value.code is ErrorCode.SAMPLE_UNAVAILABLE
    assert "more than the 200000 bytes" in caught.value.message
