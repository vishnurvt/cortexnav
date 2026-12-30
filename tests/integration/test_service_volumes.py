"""Volume import through the real service: what is stored, and every way it is refused.

The inputs are the generated phantom images (NIfTI and DICOM) and files derived from them
in the test's own data root. Each import runs as a real job in a worker process.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import struct
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pydicom
import pytest
import SimpleITK as sitk  # noqa: N813 - the library's conventional alias
from pydicom.encaps import encapsulate
from pydicom.uid import JPEGBaseline8Bit

from mri_robot_core.clock import monotonic_ns, ns_to_s

LPS_FROM_RAS = np.diag([-1.0, -1.0, 1.0])


@pytest.fixture(scope="module")
def data_root(shared_services) -> Path:
    root: Path = shared_services.data_root
    return root


@pytest.fixture(scope="module")
def project(plain_service) -> str:
    """A project that holds the fixed phantom image for the tests that only read."""
    created = plain_service.ok("POST", "/projects", status=201, json={"name": "Volumes"})
    project_id: str = created["id"]
    return project_id


@pytest.fixture(scope="module")
def fixed_job(plain_service, project, phantom_data, imaging, measurements) -> dict[str, Any]:
    """The finished import of the fixed phantom image from NIfTI."""
    started_ns = monotonic_ns()
    job = imaging.import_volume(
        plain_service,
        project,
        phantom_data.nifti(imaging.fixed_name),
        role="fixed",
        volume_id="vol_t1",
        label="Phantom T1",
    )
    measurements["volume import, NIfTI 108x116x88, request to SUCCEEDED (s)"] = round(
        ns_to_s(monotonic_ns() - started_ns), 3
    )
    assert job["state"] == "SUCCEEDED", job
    return job


@pytest.fixture(scope="module")
def moving_job(plain_service, project, phantom_data, imaging, measurements, fixed_job) -> dict:
    """The finished import of the second phantom sequence from its DICOM series."""
    started_ns = monotonic_ns()
    job = imaging.import_volume(
        plain_service,
        project,
        phantom_data.dicom(imaging.moving_name),
        role="moving",
        volume_id="vol_t2",
    )
    measurements["volume import, DICOM 72 slices, request to SUCCEEDED (s)"] = round(
        ns_to_s(monotonic_ns() - started_ns), 3
    )
    assert job["state"] == "SUCCEEDED", job
    return job


def fresh_project(service, name: str) -> str:
    project_id: str = service.ok("POST", "/projects", status=201, json={"name": name})["id"]
    return project_id


def itk_affine_ras_m(image: sitk.Image) -> np.ndarray:
    """The voxel-to-RAS-metre affine of an image as ITK read it (ITK reports LPS millimetres)."""
    direction = np.array(image.GetDirection()).reshape(3, 3)
    affine_lps_mm = np.eye(4)
    affine_lps_mm[:3, :3] = direction @ np.diag(image.GetSpacing())
    affine_lps_mm[:3, 3] = image.GetOrigin()
    affine = np.eye(4)
    affine[:3, :3] = LPS_FROM_RAS @ affine_lps_mm[:3, :3] / 1000.0
    affine[:3, 3] = LPS_FROM_RAS @ affine_lps_mm[:3, 3] / 1000.0
    return affine


def corner_distance_m(a: np.ndarray, b: np.ndarray, shape: tuple[int, ...]) -> float:
    """Largest distance between the two affines' images of the grid's eight corners."""
    corners = np.array(
        [
            [i, j, k, 1.0]
            for i in (0, shape[0] - 1)
            for j in (0, shape[1] - 1)
            for k in (0, shape[2] - 1)
        ]
    )
    return float(np.linalg.norm((corners @ a.T - corners @ b.T)[:, :3], axis=1).max())


# --------------------------------------------------------------------------------------
# What a successful import stores
# --------------------------------------------------------------------------------------


@pytest.mark.gate
def test_importing_a_nifti_file_stores_the_volume_with_its_geometry_and_provenance(
    plain_service, project, fixed_job, phantom_data, imaging
):
    """Gate: the stored volume carries geometry, conventions, decisions, origin and hash."""
    assert fixed_job["kind"] == "volume_import"
    assert fixed_job["output_ids"]["volume"] == "vol_t1"
    view = plain_service.ok("GET", f"/projects/{project}/volumes/vol_t1")
    volume = view["volume"]
    listed = phantom_data.listed(imaging.fixed_name)

    assert view["role"] == "fixed"
    assert volume["frame"] == "image_reference"
    assert volume["revision"] == 1
    assert volume["label"] == "Phantom T1"
    assert volume["source_format"] == "nifti"
    assert volume["shape_ijk"] == listed["shape_ijk"] == [108, 116, 88]
    assert volume["content_hash"] == listed["content_hash"]
    assert view["spacing_m"] == pytest.approx([0.0016, 0.0018, 0.0022], abs=1e-9)
    # The file's own affine is kept as read (RAS millimetres); the stored one is RAS metres.
    assert volume["original_convention"] == "RAS"
    assert volume["original_units"] == "mm"
    np.testing.assert_allclose(
        np.array(volume["original_affine_from_voxel"])[:3] / 1000.0,
        np.array(volume["affine_ras_m_from_voxel"])[:3],
        rtol=0,
        atol=1e-12,
    )
    assert np.linalg.det(np.array(volume["affine_ras_m_from_voxel"])[:3, :3]) != 0
    topics = {item["topic"]: item for item in volume["import_decisions"]}
    assert {"affine", "units", "data_origin"} <= set(topics)
    assert topics["units"]["choice"] == "mm"
    assert view["valid"] is True
    assert view["available"] is True
    assert view["import_job_id"] == fixed_job["id"]

    summary = plain_service.ok("GET", f"/projects/{project}")
    assert summary["object_revisions"]["volume:vol_t1"] == 1
    lineage = plain_service.ok(
        "GET", f"/projects/{project}/lineage", params={"key": "volume:vol_t1"}
    )
    assert lineage["job_id"] == fixed_job["id"]
    assert sorted(lineage["artifact_ids"]) == sorted(
        [fixed_job["output_ids"]["voxels"], fixed_job["output_ids"]["nifti"]]
    )


@pytest.mark.gate
def test_the_nifti_artifact_reads_back_at_the_stored_geometry_in_another_library(
    plain_service, project, fixed_job
):
    """Gate: ITK reads the stored NIfTI file at the place the volume record gives, in RAS mm.

    The file is written with nibabel. It is read back here with SimpleITK, the reader family
    3D Slicer uses, and once more by unpacking the header bytes by hand.
    """
    view = plain_service.ok("GET", f"/projects/{project}/volumes/vol_t1")
    volume = view["volume"]
    stored_affine = np.array(volume["affine_ras_m_from_voxel"])
    shape = tuple(volume["shape_ijk"])
    nifti = view["artifacts"]["nifti"]
    assert view["nifti_path"] == nifti["path"]
    assert nifti["path"].endswith(".nii.gz")
    assert nifti["artifact"]["media_type"] == "application/x-nifti"
    assert nifti["available"] is True

    image = sitk.ReadImage(nifti["path"])
    assert image.GetSize() == shape
    assert corner_distance_m(itk_affine_ras_m(image), stored_affine, shape) < 1e-7

    # The same voxels as the canonical array, index for index.
    voxels = np.load(view["artifacts"]["voxels"]["path"])
    assert voxels.shape == shape
    assert voxels.dtype.name == volume["dtype"]
    from_itk = sitk.GetArrayFromImage(image).transpose(2, 1, 0)
    np.testing.assert_array_equal(from_itk, voxels)
    assert (
        hashlib.sha256(Path(nifti["path"]).read_bytes()).hexdigest()
        == (nifti["artifact"]["sha256"])
    )

    # The header itself: millimetres, a valid sform, and the sform rows in RAS millimetres.
    header = gzip.decompress(Path(nifti["path"]).read_bytes())[:348]
    assert struct.unpack("<i", header[:4])[0] == 348
    assert header[123] & 0x07 == 2  # NIFTI_UNITS_MM
    qform_code, sform_code = struct.unpack("<hh", header[252:256])
    assert qform_code > 0
    assert sform_code > 0
    sform_mm = np.array(struct.unpack("<12f", header[280:328])).reshape(3, 4)
    np.testing.assert_allclose(sform_mm / 1000.0, stored_affine[:3], rtol=0, atol=2e-8)


def test_importing_a_dicom_series_stores_a_moving_volume_in_its_own_frame(
    plain_service, project, moving_job, phantom_data, imaging
):
    view = plain_service.ok("GET", f"/projects/{project}/volumes/vol_t2")
    volume = view["volume"]
    listed = phantom_data.listed(imaging.moving_name)
    assert view["role"] == "moving"
    assert volume["frame"] == "image_moving:vol_t2"
    assert volume["source_format"] == "dicom"
    assert volume["original_convention"] == "LPS"
    assert volume["original_units"] == "mm"
    assert volume["shape_ijk"] == listed["shape_ijk"]
    # The DICOM series and the NIfTI file of one sequence hold the same voxels.
    assert volume["content_hash"] == listed["content_hash"]
    assert volume["import_policy"]["settings"]["dicom_series_key"] == listed["dicom"]["series_key"]
    assert volume["label"] == imaging.moving_name

    image = sitk.ReadImage(view["nifti_path"])
    shape = tuple(volume["shape_ijk"])
    stored_affine = np.array(volume["affine_ras_m_from_voxel"])
    assert corner_distance_m(itk_affine_ras_m(image), stored_affine, shape) < 1e-7
    # nibabel agrees with ITK about where the file lies.
    nib_affine_m = nib.load(view["nifti_path"]).affine.copy()
    nib_affine_m[:3] /= 1000.0
    assert corner_distance_m(nib_affine_m, stored_affine, shape) < 1e-7

    listing = plain_service.ok("GET", f"/projects/{project}/volumes")
    assert [item["volume"]["id"] for item in listing["volumes"]] == ["vol_t1", "vol_t2"]
    assert listing["collection_revision"] == 2


def test_the_import_announces_itself_on_the_event_stream(
    plain_service, project, fixed_job, imaging
):
    mine = imaging.job_events(plain_service, project, fixed_job["id"])
    kinds = [event.type for event in mine]
    assert kinds[0] == "job.state_changed"
    assert mine[0].payload["to_state"] == "QUEUED"
    assert "job.started" in kinds
    assert "job.progress" in kinds
    summary = next(event for event in mine if event.type == "job.summary").payload["summary"]
    assert summary["volume_id"] == "vol_t1"
    assert summary["data_origin"] == "synthetic_phantom"
    assert summary["nifti_max_corner_distance_m"] < 1e-7
    assert summary["timing_s"]["total"] > 0


# --------------------------------------------------------------------------------------
# Where the data comes from
# --------------------------------------------------------------------------------------


@pytest.mark.gate
def test_generated_phantom_data_is_recorded_as_generated_with_its_evidence(
    plain_service, project, fixed_job, phantom_data
):
    """Gate: a generated image is stored as synthetic, with the manifest that says so."""
    volume = plain_service.ok("GET", f"/projects/{project}/volumes/vol_t1")["volume"]
    assert volume["data_origin"] == "synthetic_phantom"
    decision = next(item for item in volume["import_decisions"] if item["topic"] == "data_origin")
    assert decision["choice"] == "synthetic_phantom"
    assert decision["automatic"] is True
    assert "image_manifest.json" in decision["reason"]
    evidence = volume["metadata"]["data_origin_evidence"]
    manifest_path = phantom_data.observation / "image_manifest.json"
    assert evidence["kind"] == "image_manifest"
    assert evidence["manifest_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert evidence["image_set_id"] == phantom_data.manifest["id"]
    assert evidence["generator"] == phantom_data.manifest["generator"]
    assert "not patient images" in evidence["statement"]


@pytest.mark.gate
@pytest.mark.failure_scenario
def test_a_client_cannot_label_generated_data_as_an_imported_image(
    plain_service, phantom_data, imaging
):
    """Gate: declaring a generated image as imported fails the import and stores nothing."""
    project_id = fresh_project(plain_service, "Mislabel generated")
    job = imaging.import_volume(
        plain_service,
        project_id,
        phantom_data.nifti(imaging.fixed_name),
        role="fixed",
        volume_id="vol_t1",
        data_origin="imported",
    )
    assert job["state"] == "FAILED"
    error = job["error"]
    assert error["code"] == "INVALID_INPUT"
    assert error["affected"] == "data_origin"
    assert error["details"]["declared"] == "imported"
    assert error["details"]["established"] == "synthetic_phantom"
    assert error["details"]["evidence"]["kind"] == "image_manifest"
    assert plain_service.ok("GET", f"/projects/{project_id}/volumes")["volumes"] == []
    assert plain_service.ok("GET", f"/projects/{project_id}/artifacts")["artifacts"] == []


@pytest.mark.failure_scenario
def test_a_client_cannot_label_other_data_as_generated(
    plain_service, phantom_data, imaging, data_root
):
    """A file with no manifest that lists its voxels is never recorded as generated."""
    folder = data_root / "elsewhere"
    folder.mkdir()
    copied = folder / "scan.nii.gz"
    shutil.copyfile(phantom_data.nifti(imaging.fixed_name), copied)
    project_id = fresh_project(plain_service, "Mislabel other")

    refused = imaging.import_volume(
        plain_service,
        project_id,
        copied,
        role="fixed",
        volume_id="vol_a",
        data_origin="synthetic_phantom",
    )
    assert refused["state"] == "FAILED"
    assert refused["error"]["code"] == "INVALID_INPUT"
    assert refused["error"]["details"]["established"] == "imported"
    assert plain_service.ok("GET", f"/projects/{project_id}/volumes")["volumes"] == []

    # Without a declaration, and with the matching one, the same file is stored as imported.
    for volume_id, role, declared in (("vol_a", "fixed", None), ("vol_b", "moving", "imported")):
        body = {} if declared is None else {"data_origin": declared}
        job = imaging.import_volume(
            plain_service, project_id, copied, role=role, volume_id=volume_id, **body
        )
        assert job["state"] == "SUCCEEDED", job
        volume = plain_service.ok("GET", f"/projects/{project_id}/volumes/{volume_id}")["volume"]
        assert volume["data_origin"] == "imported"
        assert volume["metadata"]["data_origin_evidence"] == {
            "kind": "none",
            "image_manifest_found": False,
        }


def test_a_manifest_that_does_not_list_the_voxels_proves_nothing(
    plain_service, phantom_data, imaging
):
    """Other data placed inside a generated image set is still recorded as imported."""
    image = nib.load(phantom_data.nifti(imaging.fixed_name))
    changed = np.asarray(image.dataobj).copy()
    changed[5, 6, 7] += 9
    planted = phantom_data.observation / "images" / "planted.nii.gz"
    nib.save(nib.Nifti1Image(changed, image.affine, image.header), planted)
    project_id = fresh_project(plain_service, "Planted")
    job = imaging.import_volume(plain_service, project_id, planted, role="fixed", volume_id="v")
    assert job["state"] == "SUCCEEDED", job
    volume = plain_service.ok("GET", f"/projects/{project_id}/volumes/v")["volume"]
    assert volume["data_origin"] == "imported"
    assert volume["metadata"]["data_origin_evidence"]["image_manifest_found"] is True
    decision = next(item for item in volume["import_decisions"] if item["topic"] == "data_origin")
    assert "lists no volume with these voxels" in decision["reason"]


def test_a_public_sample_is_recognised_by_the_manifest_written_when_it_was_fetched(
    plain_service, phantom_data, imaging, data_root
):
    folder = data_root / "sample"
    folder.mkdir()
    sample = folder / "sample.nii.gz"
    shutil.copyfile(phantom_data.nifti(imaging.moving_name), sample)
    source = {
        "schema": "cortexnav.sample_source",
        "source": {
            "name": "test sample",
            "url": "https://example.org/sample.nrrd",
            "terms": "test terms",
            "attribution": "test attribution",
        },
        "derived": {"sha256": hashlib.sha256(sample.read_bytes()).hexdigest()},
    }
    (folder / "source.json").write_text(json.dumps(source), encoding="utf-8")
    project_id = fresh_project(plain_service, "Sample")
    job = imaging.import_volume(plain_service, project_id, sample, role="fixed", volume_id="s")
    assert job["state"] == "SUCCEEDED", job
    volume = plain_service.ok("GET", f"/projects/{project_id}/volumes/s")["volume"]
    assert volume["data_origin"] == "public_sample"
    evidence = volume["metadata"]["data_origin_evidence"]
    assert evidence["kind"] == "sample_manifest"
    assert evidence["sample_name"] == "test sample"
    assert evidence["attribution"] == "test attribution"


# --------------------------------------------------------------------------------------
# Imports that are refused
# --------------------------------------------------------------------------------------


def derived_nifti(source: Path, target: Path, edit) -> Path:
    """Write a copy of a NIfTI file whose header ``edit`` has changed."""
    image = nib.load(source)
    copy = nib.Nifti1Image(np.asarray(image.dataobj), image.affine, image.header)
    edit(copy)
    nib.save(copy, target)
    return target


@pytest.mark.gate
@pytest.mark.failure_scenario
def test_disagreeing_affines_fail_the_import_until_one_is_chosen(
    plain_service, phantom_data, imaging, data_root
):
    """Gate: qform and sform that disagree are refused, then imported with an explicit choice."""

    def shift_qform(image: nib.Nifti1Image) -> None:
        moved = image.affine.copy()
        moved[:3, 3] += (3.0, -2.0, 1.5)  # millimetres
        image.set_qform(moved, code=1)
        image.set_sform(image.affine, code=1)

    path = derived_nifti(
        phantom_data.nifti(imaging.fixed_name), data_root / "two_affines.nii.gz", shift_qform
    )
    project_id = fresh_project(plain_service, "Ambiguous affine")
    refused = imaging.import_volume(plain_service, project_id, path, role="fixed", volume_id="v")
    assert refused["state"] == "FAILED"
    error = refused["error"]
    assert error["code"] == "AMBIGUOUS_AFFINE"
    assert error["recoverable"] is True
    assert error["details"]["max_difference_m"] == pytest.approx(
        float(np.linalg.norm([3.0, -2.0, 1.5])) / 1000.0, rel=1e-3
    )
    assert plain_service.ok("GET", f"/projects/{project_id}/volumes")["volumes"] == []

    stored = {}
    for volume_id, role, choice in (("v_s", "fixed", "sform"), ("v_q", "moving", "qform")):
        job = imaging.import_volume(
            plain_service, project_id, path, role=role, volume_id=volume_id, affine_selection=choice
        )
        assert job["state"] == "SUCCEEDED", job
        volume = plain_service.ok("GET", f"/projects/{project_id}/volumes/{volume_id}")["volume"]
        decision = next(item for item in volume["import_decisions"] if item["topic"] == "affine")
        assert decision["choice"] == choice
        assert decision["automatic"] is False
        assert volume["import_policy"]["affine_selection"] == choice
        stored[choice] = np.array(volume["affine_ras_m_from_voxel"])
    # The two choices put the volume 3.9 mm apart, as the file says.
    np.testing.assert_allclose(
        stored["qform"][:3, 3] - stored["sform"][:3, 3], [0.003, -0.002, 0.0015], atol=1e-7
    )


@pytest.mark.gate
@pytest.mark.failure_scenario
def test_undeclared_units_fail_the_import_until_the_unit_is_named(
    plain_service, phantom_data, imaging, data_root
):
    """Gate: a file that does not declare its spatial unit is refused, then imported as told."""
    path = derived_nifti(
        phantom_data.nifti(imaging.fixed_name),
        data_root / "no_units.nii.gz",
        lambda image: image.header.set_xyzt_units(xyz="unknown", t="unknown"),
    )
    project_id = fresh_project(plain_service, "Unknown units")
    refused = imaging.import_volume(plain_service, project_id, path, role="fixed", volume_id="v")
    assert refused["state"] == "FAILED"
    assert refused["error"]["code"] == "UNKNOWN_SPATIAL_UNITS"
    assert plain_service.ok("GET", f"/projects/{project_id}/volumes")["volumes"] == []

    job = imaging.import_volume(
        plain_service, project_id, path, role="fixed", volume_id="v", unit_override="mm"
    )
    assert job["state"] == "SUCCEEDED", job
    view = plain_service.ok("GET", f"/projects/{project_id}/volumes/v")
    decision = next(item for item in view["volume"]["import_decisions"] if item["topic"] == "units")
    assert decision["choice"] == "mm"
    assert decision["automatic"] is False
    assert view["spacing_m"] == pytest.approx([0.0016, 0.0018, 0.0022], abs=1e-9)


@pytest.mark.gate
@pytest.mark.failure_scenario
def test_a_folder_with_two_series_needs_an_explicit_choice(plain_service, phantom_data, imaging):
    """Gate: mixed DICOM series are refused, listed, and imported once one is named."""
    project_id = fresh_project(plain_service, "Mixed series")
    refused = imaging.import_volume(
        plain_service, project_id, phantom_data.dicom(), role="fixed", volume_id="v"
    )
    assert refused["state"] == "FAILED"
    assert refused["error"]["code"] == "AMBIGUOUS_SERIES"
    assert plain_service.ok("GET", f"/projects/{project_id}/volumes")["volumes"] == []

    listing = plain_service.ok(
        "GET",
        f"/projects/{project_id}/volumes/series",
        params={"path": str(phantom_data.dicom())},
    )
    assert listing["path"] == str(phantom_data.dicom().resolve())
    series = {item["series_key"]: item for item in listing["series"]}
    wanted = phantom_data.listed(imaging.moving_name)["dicom"]["series_key"]
    assert set(series) == {
        phantom_data.listed(name)["dicom"]["series_key"]
        for name in (imaging.fixed_name, imaging.moving_name)
    }
    assert series[wanted]["supported"] is True
    assert series[wanted]["file_count"] == 72
    assert series[wanted]["shape_ijk"] == [108, 112, 72]
    assert series[wanted]["modality"] == "MR"
    # Technical attributes only: nothing that names a person, a date or an institution.
    assert not {"patient_name", "patient_id", "study_date", "series_description"} & set(
        series[wanted]
    )

    job = imaging.import_volume(
        plain_service,
        project_id,
        phantom_data.dicom(),
        role="fixed",
        volume_id="v",
        series_key=wanted,
    )
    assert job["state"] == "SUCCEEDED", job
    volume = plain_service.ok("GET", f"/projects/{project_id}/volumes/v")["volume"]
    assert volume["content_hash"] == phantom_data.listed(imaging.moving_name)["content_hash"]


@pytest.mark.gate
@pytest.mark.failure_scenario
def test_unsupported_dicom_series_are_refused_with_the_reason(
    plain_service, phantom_data, imaging, data_root
):
    """Gate: a series with a missing slice, and one with compressed pixels, store nothing."""
    project_id = fresh_project(plain_service, "Unsupported DICOM")
    source = phantom_data.dicom(imaging.moving_name)

    gap = data_root / "series_with_gap"
    shutil.copytree(source, gap)
    sorted(gap.iterdir())[30].unlink()
    refused = imaging.import_volume(plain_service, project_id, gap, role="fixed", volume_id="v")
    assert refused["state"] == "FAILED"
    assert refused["error"]["code"] == "UNSUPPORTED_DICOM"
    assert "missing" in refused["error"]["message"]

    compressed = data_root / "series_compressed"
    shutil.copytree(source, compressed)
    for path in compressed.iterdir():
        dataset = pydicom.dcmread(path)
        dataset.file_meta.TransferSyntaxUID = JPEGBaseline8Bit
        dataset.PixelData = encapsulate([b"\xff\xd8 not a real codestream \xff\xd9"])
        dataset.save_as(path, enforce_file_format=True)
    refused = imaging.import_volume(
        plain_service, project_id, compressed, role="fixed", volume_id="v"
    )
    assert refused["state"] == "FAILED"
    assert refused["error"]["code"] == "UNSUPPORTED_TRANSFER_SYNTAX"
    assert refused["error"]["details"]["transfer_syntax_uid"] == str(JPEGBaseline8Bit)

    # The listing says the same before any import is tried.
    for folder, code in ((gap, "UNSUPPORTED_DICOM"), (compressed, "UNSUPPORTED_TRANSFER_SYNTAX")):
        listing = plain_service.ok(
            "GET", f"/projects/{project_id}/volumes/series", params={"path": str(folder)}
        )
        assert [item["supported"] for item in listing["series"]] == [False]
        assert listing["series"][0]["unsupported_code"] == code
        assert listing["series"][0]["unsupported_reason"]

    assert plain_service.ok("GET", f"/projects/{project_id}/volumes")["volumes"] == []
    assert plain_service.ok("GET", f"/projects/{project_id}/artifacts")["artifacts"] == []


@pytest.mark.failure_scenario
def test_a_file_that_is_not_an_image_fails_the_import(plain_service, imaging, data_root):
    text = data_root / "notes.nii"
    text.write_text("not an image", encoding="utf-8")
    other = data_root / "notes.txt"
    other.write_text("not an image", encoding="utf-8")
    project_id = fresh_project(plain_service, "Not an image")
    for path in (text, other):
        job = imaging.import_volume(plain_service, project_id, path, role="fixed", volume_id="v")
        assert job["state"] == "FAILED"
        assert job["error"]["code"] == "UNSUPPORTED_IMAGE"
    log = plain_service.ok("GET", f"/jobs/{job['id']}/log")
    assert log["exists"] is True
    assert any("UNSUPPORTED_IMAGE" in line for line in log["lines"])


@pytest.mark.gate
@pytest.mark.failure_scenario
def test_paths_outside_the_data_roots_are_refused_before_any_job_exists(
    plain_service, project, phantom_data, imaging, data_root, expect_error, tmp_path_factory
):
    """Gate: traversal, an outside path and a link that leaves the roots are all refused."""
    outside = tmp_path_factory.mktemp("outside")
    secret = outside / "elsewhere.nii.gz"
    shutil.copyfile(phantom_data.nifti(imaging.fixed_name), secret)
    link = data_root / "link_out.nii.gz"
    link.symlink_to(secret)
    folder_link = data_root / "folder_out"
    folder_link.symlink_to(outside, target_is_directory=True)
    jobs_before = plain_service.ok("GET", f"/projects/{project}/jobs")["jobs"]

    candidates = [
        str(secret),
        str(data_root / ".." / outside.name / secret.name),
        f"{data_root}/../../{outside.parent.name}/{outside.name}/{secret.name}",
        str(link),
        str(folder_link / secret.name),
        "/etc/hostname",
    ]
    for candidate in candidates:
        response = plain_service.post(
            f"/projects/{project}/volumes/import",
            json={"path": candidate, "role": "moving", "volume_id": "vol_out"},
        )
        error = expect_error(response, 403, "PATH_NOT_ALLOWED")
        assert secret.name not in json.dumps(error["details"])
        response = plain_service.get(
            f"/projects/{project}/volumes/series", params={"path": str(Path(candidate).parent)}
        )
        if Path(candidate).parent.resolve() != data_root.resolve():
            expect_error(response, 403, "PATH_NOT_ALLOWED")

    assert plain_service.ok("GET", f"/projects/{project}/jobs")["jobs"] == jobs_before
    response = plain_service.get(f"/projects/{project}/volumes/vol_out")
    expect_error(response, 404, "NOT_FOUND")


@pytest.mark.failure_scenario
def test_requests_that_cannot_be_queued_are_refused_at_once(
    plain_service, project, fixed_job, phantom_data, imaging, data_root, expect_error
):
    path = str(phantom_data.nifti(imaging.fixed_name))
    url = f"/projects/{project}/volumes/import"

    missing = plain_service.post(
        url, json={"path": str(data_root / "absent.nii.gz"), "role": "moving", "volume_id": "x"}
    )
    expect_error(missing, 404, "NOT_FOUND")

    second_fixed = plain_service.post(url, json={"path": path, "role": "fixed", "volume_id": "x"})
    error = expect_error(second_fixed, 409, "INVALID_STATE")
    assert error["details"]["fixed_volume_id"] == "vol_t1"

    exists = plain_service.post(url, json={"path": path, "role": "fixed", "volume_id": "vol_t1"})
    error = expect_error(exists, 409, "REVISION_CONFLICT")
    assert error["details"] == {"expected_revision": 0, "current_revision": 1}

    moved = plain_service.post(
        url, json={"path": path, "role": "moving", "volume_id": "vol_t1", "expected_revision": 1}
    )
    expect_error(moved, 409, "INVALID_STATE")

    for body in (
        {"path": path, "role": "sideways", "volume_id": "x"},
        {"path": path, "role": "moving", "volume_id": "series"},
        {"path": path, "role": "moving", "volume_id": "x", "settings": {"no_such_setting": 1}},
        {"path": path, "role": "moving", "volume_id": "x", "unit_override": "furlong"},
        {"path": path, "role": "moving", "volume_id": "x", "unknown_field": True},
    ):
        expect_error(plain_service.post(url, json=body), 422, "INVALID_INPUT")

    expect_error(
        plain_service.post(
            "/projects/prj_absent/volumes/import", json={"path": path, "role": "fixed"}
        ),
        404,
        "NOT_FOUND",
    )
    not_a_folder = plain_service.get(f"/projects/{project}/volumes/series", params={"path": path})
    expect_error(not_a_folder, 422, "INVALID_INPUT")
    expect_error(plain_service.get(f"/projects/{project}/volumes/series"), 422, "INVALID_INPUT")


def test_replacing_a_volume_stores_a_new_revision_and_keeps_the_old_files(
    plain_service, phantom_data, imaging
):
    project_id = fresh_project(plain_service, "Replace")
    first = imaging.import_volume(
        plain_service,
        project_id,
        phantom_data.nifti(imaging.moving_name),
        role="moving",
        volume_id="vol_m",
    )
    assert first["state"] == "SUCCEEDED", first
    second = imaging.import_volume(
        plain_service,
        project_id,
        phantom_data.nifti(imaging.fixed_name),
        role="moving",
        volume_id="vol_m",
        expected_revision=1,
    )
    assert second["state"] == "SUCCEEDED", second
    view = plain_service.ok("GET", f"/projects/{project_id}/volumes/vol_m")
    assert view["volume"]["revision"] == 2
    assert view["volume"]["frame"] == "image_moving:vol_m"
    assert view["volume"]["content_hash"] == phantom_data.listed(imaging.fixed_name)["content_hash"]
    assert view["import_job_id"] == second["id"]
    # Artifacts are immutable: the files of revision 1 are still in the project.
    kept = {
        item["artifact"]["id"]
        for item in plain_service.ok("GET", f"/projects/{project_id}/artifacts")["artifacts"]
    }
    assert {first["output_ids"]["voxels"], first["output_ids"]["nifti"]} <= kept
    assert {second["output_ids"]["voxels"], second["output_ids"]["nifti"]} <= kept

    # Running the first import again is refused when it commits: the volume has moved on.
    rerun = plain_service.ok("POST", f"/jobs/{first['id']}/rerun", status=202)
    finished = plain_service.wait_for_job(rerun["id"], imaging.finished_states)
    assert finished["state"] == "FAILED"
    assert finished["error"]["code"] == "REVISION_CONFLICT"
    assert (
        plain_service.ok("GET", f"/projects/{project_id}/volumes/vol_m")["volume"]["revision"] == 2
    )
