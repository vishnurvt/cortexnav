"""``cortexnav import`` on real NIfTI files and DICOM folders."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import nibabel
import numpy as np

from mri_robot_core.image_io import import_volume


def _images_manifest(observation: Path) -> dict[str, Any]:
    document: dict[str, Any] = json.loads(
        (observation / "image_manifest.json").read_text(encoding="utf-8")
    )
    return document


def test_a_nifti_file_is_described_with_geometry_decisions_and_hash(
    observation: Path, cli: Callable[..., Any]
) -> None:
    path = observation / "images" / "phantom_t1.nii.gz"
    outcome = cli("import", str(path), "--json")
    assert outcome.code == 0, outcome.stderr
    found = outcome.json()
    volume = import_volume(path)
    assert found["source_format"] == "nifti"
    assert found["shape_ijk"] == [44, 52, 46]
    assert found["content_hash"] == volume.content_hash
    np.testing.assert_allclose(found["spacing_m"], [0.0040, 0.0040, 0.0042], rtol=1e-5)
    np.testing.assert_allclose(
        found["affine_ras_m_from_voxel"], volume.affine_ras_m_from_voxel, rtol=0, atol=1e-12
    )
    assert found["axis_directions"] == list(
        nibabel.orientations.aff2axcodes(volume.affine_ras_m_from_voxel)
    )
    assert found["original_units"] == "mm"
    assert {item["topic"] for item in found["import_decisions"]} >= {"affine", "units"}
    assert all(item["reason"] for item in found["import_decisions"])


def test_the_text_output_states_units_axes_and_the_content_hash(
    observation: Path, cli: Callable[..., Any]
) -> None:
    path = observation / "images" / "phantom_t2.nii.gz"
    outcome = cli("import", str(path))
    assert outcome.code == 0, outcome.stderr
    assert "shape (i,j,k): 50 x 48 x 40 voxels" in outcome.stdout
    assert "spacing:       4.1 x 4 x 4.5 mm" in outcome.stdout
    assert "affine_ras_m_from_voxel (voxel indices i, j, k to RAS metres):" in outcome.stdout
    assert "decisions:" in outcome.stdout
    assert f"content hash:  {import_volume(path).content_hash}" in outcome.stdout


def test_a_folder_with_two_series_lists_them_and_fails(
    observation: Path, cli: Callable[..., Any]
) -> None:
    folder = observation / "images" / "dicom"
    outcome = cli("import", str(folder))
    assert outcome.code == 1
    assert "2 DICOM series:" in outcome.stdout
    assert outcome.stdout.count("--series ") == 2
    first, second = outcome.stderr.splitlines()
    assert first.startswith("error: [AMBIGUOUS_SERIES]")
    assert second.startswith("action: ")


def test_the_series_listing_in_json_carries_the_error_and_the_keys(
    observation: Path, cli: Callable[..., Any]
) -> None:
    folder = observation / "images" / "dicom"
    outcome = cli("import", str(folder), "--json")
    assert outcome.code == 1
    document = outcome.json()
    assert document["error"]["code"] == "AMBIGUOUS_SERIES"
    assert [item["file_count"] for item in document["series"]] == [46, 40]
    assert all(item["supported"] for item in document["series"])


def test_a_series_chosen_by_key_matches_its_nifti_twin(
    observation: Path, cli: Callable[..., Any]
) -> None:
    folder = observation / "images" / "dicom"
    listing = cli("import", str(folder), "--list-series", "--json")
    assert listing.code == 0, listing.stderr
    by_count = {item["file_count"]: item["series_key"] for item in listing.json()["series"]}
    outcome = cli("import", str(folder), "--series", by_count[46], "--json")
    assert outcome.code == 0, outcome.stderr
    found = outcome.json()
    twin = import_volume(observation / "images" / "phantom_t1.nii.gz")
    assert found["source_format"] == "dicom"
    assert found["shape_ijk"] == [44, 52, 46]
    np.testing.assert_allclose(
        found["affine_ras_m_from_voxel"], twin.affine_ras_m_from_voxel, rtol=0, atol=1e-6
    )
    assert _images_manifest(observation)["id"] == "phantom-images-default"


def test_a_single_series_folder_needs_no_key(observation: Path, cli: Callable[..., Any]) -> None:
    outcome = cli("import", str(observation / "images" / "dicom" / "phantom_t2"), "--json")
    assert outcome.code == 0, outcome.stderr
    assert outcome.json()["shape_ijk"] == [50, 48, 40]


def test_an_unknown_series_key_is_an_error(observation: Path, cli: Callable[..., Any]) -> None:
    outcome = cli("import", str(observation / "images" / "dicom"), "--series", "0000")
    assert outcome.code == 1
    assert outcome.stderr.startswith("error: [")


def test_a_missing_path_fails_with_the_corrective_action(
    tmp_path: Path, cli: Callable[..., Any]
) -> None:
    outcome = cli("import", str(tmp_path / "absent.nii.gz"))
    assert outcome.code == 1
    assert outcome.stdout == ""
    first, second = outcome.stderr.splitlines()
    assert first.startswith("error: [NOT_FOUND]")
    assert second.startswith("action: Check the path")


def test_a_file_that_is_not_an_image_is_rejected(tmp_path: Path, cli: Callable[..., Any]) -> None:
    path = tmp_path / "broken.nii"
    path.write_bytes(b"this is not a NIfTI header")
    outcome = cli("import", str(path), "--json")
    assert outcome.code == 1
    error = outcome.json()["error"]
    assert error["code"] != "INTERNAL"
    assert error["action"]


def test_an_unknown_unit_is_a_usage_error(observation: Path, cli: Callable[..., Any]) -> None:
    path = observation / "images" / "phantom_t1.nii.gz"
    outcome = cli("import", str(path), "--unit", "furlong")
    assert outcome.code == 2
    assert "--unit" in outcome.stderr
