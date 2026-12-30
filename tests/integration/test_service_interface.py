"""The exported interface file, the capabilities and the job log route.

``interfaces/service_v1.json`` is what clients are written against. The first test fails
when it is not the document the running service serves.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

import pytest

from mri_robot_core.phantom_spec import load_phantom_spec

INTERFACE_FILE = Path(__file__).resolve().parents[2] / "interfaces" / "service_v1.json"
REGENERATE = "python -m mri_robot_service.interface interfaces/service_v1.json"


@pytest.fixture(scope="module")
def exported() -> str:
    """What the exporter prints, run as its own process as a developer would run it."""
    done = subprocess.run(
        [sys.executable, "-m", "mri_robot_service.interface"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.mark.gate
def test_the_exported_interface_file_is_the_document_the_service_serves(plain_service, exported):
    """Gate: the file in the source tree equals ``/openapi.json`` of the running service."""
    assert INTERFACE_FILE.is_file(), f"missing; write it with: {REGENERATE}"
    stored_text = INTERFACE_FILE.read_text(encoding="utf-8")
    served = plain_service.ok("GET", "/openapi.json")
    stored = json.loads(stored_text)
    changed = sorted(
        path
        for path in set(served["paths"]) | set(stored["paths"])
        if served["paths"].get(path) != stored["paths"].get(path)
    )
    assert changed == [], f"routes differ from the file; write it again with: {REGENERATE}"
    assert served == stored, f"schemas differ from the file; write it again with: {REGENERATE}"
    # The file is kept in the exporter's own form, so writing it again changes nothing.
    assert stored_text == exported, REGENERATE


def test_the_exporter_writes_the_same_document_to_a_file_and_to_standard_output(tmp_path, exported):
    target = tmp_path / "nested" / "service.json"
    written = subprocess.run(
        [sys.executable, "-m", "mri_robot_service.interface", str(target)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert written.returncode == 0, written.stderr
    assert written.stdout == ""
    assert target.read_bytes() == exported.encode("utf-8")
    assert b"\r" not in target.read_bytes()
    document = json.loads(exported)
    assert list(document) == sorted(document), "keys are sorted, so a change is a small diff"
    assert document["info"]["title"] == "CortexNav service"
    assert "/projects/{project_id}/volumes/import" in document["paths"]
    # Building the description opens no home directory.
    assert not (Path(tempfile.gettempdir()) / "cortexnav-interface-export").exists()


def test_every_route_is_in_the_route_table_of_the_service_documentation(plain_service):
    """The desktop module and the command line are written from that table."""
    documentation = (INTERFACE_FILE.parents[1] / "docs" / "service.md").read_text(encoding="utf-8")
    table = documentation[documentation.index("\n## Routes\n") :]
    rows = {
        line.split("|")[1].strip().strip("`")
        for line in table.splitlines()
        if line.startswith("| `")
    }
    served = {
        f"{method.upper()} {path}"
        for path, item in plain_service.ok("GET", "/openapi.json")["paths"].items()
        for method in item
        if method in ("get", "put", "post", "delete", "patch")
    }
    assert served - rows == set(), "routes missing from docs/service.md"
    assert rows - served == set(), "docs/service.md lists routes the service does not have"


def test_capabilities_list_formats_backends_and_versions(plain_service):
    body = plain_service.ok("GET", "/capabilities")

    imaging = body["imaging"]
    assert set(imaging["formats"]) == {"nifti", "dicom"}
    assert imaging["affine_selections"] == ["automatic", "sform", "qform"]
    assert imaging["unit_overrides"] == ["m", "mm", "um"]
    assert imaging["nifti_setting_defaults"]["affine_agreement_tolerance_m"] > 0
    assert imaging["dicom_setting_defaults"]["slice_position_tolerance_m"] > 0
    assert imaging["dicom_sop_classes"] == {"1.2.840.10008.5.1.4.1.1.4": "MR Image Storage"}
    assert "1.2.840.10008.1.2.1" in imaging["dicom_transfer_syntaxes"]
    assert {"int16", "uint16", "float32"} <= set(imaging["voxel_types"])
    assert imaging["data_origins"] == ["synthetic_phantom", "public_sample", "imported"]
    assert imaging["stored_artifacts"] == {
        "voxels": "application/x-npy",
        "nifti": "application/x-nifti",
    }
    assert imaging["world"] == "RAS, metres"

    registration = body["registration"]
    assert registration["point_methods"] == [
        "weighted_least_squares",
        "ransac_weighted_refinement",
    ]
    assert registration["point_defaults"]["max_fre_m"] == pytest.approx(0.002)
    assert registration["image_transform"] == "rigid"
    assert registration["image_metric"] == "mattes_mutual_information"
    assert registration["image_optimizer"] == "regular_step_gradient_descent"
    assert registration["image_interpolators"] == ["linear", "bspline"]
    assert registration["image_defaults"]["shrink_factors"] == [4, 2, 1]
    assert registration["image_backend"] == f"SimpleITK {metadata.version('SimpleITK')}"
    assert registration["statuses"] == [
        "valid",
        "insufficient_data",
        "degenerate_geometry",
        "excessive_residual",
        "failed_computation",
    ]
    assert "not_converged" in registration["quality_flags"]
    assert {"resampled_volume", "checkerboard_after", "overlay_preview"} <= set(
        registration["image_artifacts"]
    )
    assert registration["fiducial_localizer_default_radius_m"] == pytest.approx(0.006)

    assert body["reports"] == {
        "formats": {
            "html": "text/html",
            "markdown": "text/markdown",
            "registration_table": "text/csv",
            "gates": "application/json",
            "environment": "application/json",
        },
        "renderer": "mri_robot_core.reporting",
    }
    design = load_phantom_spec()
    assert body["phantom_design"]["id"] == design.id
    assert body["phantom_design"]["revision"] == design.revision
    for name in ("SimpleITK", "nibabel", "pydicom", "numpy", "jinja2", "matplotlib"):
        assert body["runtime_versions"][name] == metadata.version(name)


# --------------------------------------------------------------------------------------
# The job log
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def logged_job(plain_service, phantom_data, imaging):
    """A finished import whose handler wrote to the job log."""
    project_id = plain_service.ok("POST", "/projects", status=201, json={"name": "Logs"})["id"]
    job = imaging.import_volume(
        plain_service,
        project_id,
        phantom_data.nifti(imaging.fixed_name),
        role="fixed",
        volume_id="vol_t1",
    )
    assert job["state"] == "SUCCEEDED", job
    return job


def test_the_log_route_returns_the_end_of_what_the_worker_wrote(plain_service, logged_job):
    log = plain_service.ok("GET", f"/jobs/{logged_job['id']}/log")
    assert log["job_id"] == logged_job["id"]
    assert log["exists"] is True
    assert log["truncated"] is False
    path = Path(log["path"])
    assert path.name == f"{logged_job['id']}.log"
    assert path.parent == plain_service.home / "logs" / "jobs"
    text = path.read_text(encoding="utf-8")
    assert log["size_bytes"] == len(text.encode("utf-8"))
    assert log["lines"] == text.splitlines()
    assert any("data origin: synthetic_phantom" in line for line in log["lines"])
    assert log["lines"][0].startswith(
        f"=== job {logged_job['id']} kind=volume_import project={logged_job['project_id']} "
    )
    assert f"[worker] job {logged_job['id']} kind=volume_import" in log["lines"][1]
    assert log["lines"][-1] == f"[worker] job {logged_job['id']} finished"

    last_two = plain_service.ok("GET", f"/jobs/{logged_job['id']}/log", params={"lines": 2})
    assert last_two["lines"] == log["lines"][-2:]
    assert last_two["truncated"] is True
    assert last_two["size_bytes"] == log["size_bytes"]


def test_the_log_route_reads_only_the_end_of_a_long_log(plain_service, logged_job):
    """A long log is cut at a line boundary and the route says that it was cut."""
    path = Path(plain_service.ok("GET", f"/jobs/{logged_job['id']}/log")["path"])
    original = path.read_bytes()
    try:
        added = "".join(f"line {index:05d} with an e-acute \u00e9\n" for index in range(4000))
        path.write_bytes(original + added.encode("utf-8"))
        log = plain_service.ok(
            "GET", f"/jobs/{logged_job['id']}/log", params={"lines": 5000, "max_bytes": 2048}
        )
        assert log["truncated"] is True
        assert log["size_bytes"] == len(original) + len(added.encode("utf-8"))
        assert log["lines"][-1] == "line 03999 with an e-acute \u00e9"
        # Only whole lines are returned: the cut line at the start of the window is dropped.
        assert all(line.startswith("line ") and line.endswith("\u00e9") for line in log["lines"])
        assert 50 < len(log["lines"]) < 80
        numbers = [int(line.split()[1]) for line in log["lines"]]
        assert numbers == list(range(numbers[0], 4000))
    finally:
        path.write_bytes(original)


@pytest.mark.failure_scenario
def test_the_log_of_a_failed_job_holds_the_reason(plain_service, logged_job, shared_services):
    bad = shared_services.data_root / "broken.nii"
    bad.write_bytes(b"this is not a NIfTI file")
    failed = plain_service.ok(
        "POST",
        f"/projects/{logged_job['project_id']}/volumes/import",
        status=202,
        json={"path": str(bad), "role": "moving", "volume_id": "vol_bad"},
    )
    finished = plain_service.wait_for_job(failed["id"], ("FAILED", "SUCCEEDED"))
    assert finished["state"] == "FAILED"
    log = plain_service.ok("GET", f"/jobs/{failed['id']}/log")
    assert log["exists"] is True
    text = "\n".join(log["lines"])
    assert "Traceback" in text
    assert finished["error"]["code"] in text


@pytest.mark.failure_scenario
def test_a_job_that_never_started_has_no_log_and_unknown_jobs_are_not_found(
    plain_service, phantom_data, imaging, expect_error
):
    project_id = imaging.phantom_project(plain_service, phantom_data, "Queued", moving=False)
    url = f"/projects/{project_id}/registrations/points"
    # Two registrations occupy both workers; the third is cancelled while it waits.
    busy = [plain_service.ok("POST", url, status=202, json={}) for _ in range(2)]
    queued = plain_service.ok("POST", url, status=202, json={})
    cancelled = plain_service.ok("POST", f"/jobs/{queued['id']}/cancel", status=202)
    assert cancelled["state"] == "CANCELLED"
    log = plain_service.ok("GET", f"/jobs/{queued['id']}/log")
    assert log == {
        "job_id": queued["id"],
        "path": str(plain_service.home / "logs" / "jobs" / f"{queued['id']}.log"),
        "exists": False,
        "size_bytes": 0,
        "truncated": False,
        "lines": [],
    }
    for job in busy:
        assert plain_service.wait_for_job(job["id"], imaging.finished_states)["state"] == (
            "SUCCEEDED"
        )

    expect_error(plain_service.get("/jobs/job_absent/log"), 404, "NOT_FOUND")
    expect_error(
        plain_service.get(f"/jobs/{queued['id']}/log", params={"lines": 0}), 422, "INVALID_INPUT"
    )
    expect_error(
        plain_service.get(f"/jobs/{queued['id']}/log", params={"max_bytes": 10}),
        422,
        "INVALID_INPUT",
    )
