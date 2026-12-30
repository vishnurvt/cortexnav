"""Project reports through the real service: rendered from stored results and nothing else."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from mri_robot_core.clock import monotonic_ns, ns_to_s
from mri_robot_core.reporting import RegistrationRow, read_rows

FAST = {"probe_flips": False, "probe_rotation_deg": 0.0}
ROLES = {"html", "markdown", "registration_table", "gates", "environment"}
INPUTS = {"volumes", "fiducials", "targets", "point_registrations", "image_registrations"}


@pytest.fixture(scope="module")
def project(plain_service, phantom_data, imaging) -> str:
    """A phantom project with a valid point registration, one that failed its quality
    check, and an image registration that did not converge."""
    project_id: str = imaging.phantom_project(plain_service, phantom_data, "Reported study")
    requests = (
        ("points", {"registration_id": "preg_ok"}),
        ("points", {"registration_id": "preg_strict", "max_fre_m": 0.00002}),
        (
            "images",
            {
                "registration_id": "ireg_short",
                "moving_volume_id": "vol_t2",
                "max_iterations": 3,
                "additional": FAST,
            },
        ),
    )
    for kind, body in requests:
        job = imaging.run_job(plain_service, f"/projects/{project_id}/registrations/{kind}", body)
        assert job["state"] == "SUCCEEDED", job
    return project_id


@pytest.fixture(scope="module")
def report_job(plain_service, project, imaging, measurements) -> dict[str, Any]:
    started_ns = monotonic_ns()
    job = imaging.run_job(plain_service, f"/projects/{project}/reports", {"report_id": "rep_main"})
    measurements["project report, 3 registrations, request to SUCCEEDED (s)"] = round(
        ns_to_s(monotonic_ns() - started_ns), 2
    )
    assert job["state"] == "SUCCEEDED", job
    return job


def report(service, project_id: str, report_id: str) -> dict[str, Any]:
    found: dict[str, Any] = service.ok("GET", f"/projects/{project_id}/reports/{report_id}")
    return found


def table(view: dict[str, Any]) -> dict[str, RegistrationRow]:
    rows = read_rows(view["artifacts"]["registration_table"]["path"], RegistrationRow)
    return {row.case_id: row for row in rows}


@pytest.mark.gate
def test_a_report_is_stored_with_its_files_and_the_revisions_it_was_rendered_from(
    plain_service, project, report_job
):
    """Gate: the report job stores five files and names exactly what it measured."""
    assert report_job["kind"] == "report"
    assert set(report_job["input_revisions"]) == INPUTS
    assert report_job["output_ids"]["report"] == "rep_main"
    view = report(plain_service, project, "rep_main")
    stored = view["report"]
    assert stored["revision"] == 1
    assert stored["kind"] == "project"
    assert stored["title"] == "Project report: Reported study"
    assert stored["job_id"] == report_job["id"]
    assert stored["input_revisions"] == report_job["input_revisions"]
    assert view["current"] is True
    assert view["changed_inputs"] == []
    assert set(view["artifacts"]) == ROLES
    media = {role: link["artifact"]["media_type"] for role, link in view["artifacts"].items()}
    assert media == {
        "html": "text/html",
        "markdown": "text/markdown",
        "registration_table": "text/csv",
        "gates": "application/json",
        "environment": "application/json",
    }
    for link in view["artifacts"].values():
        assert link["available"] is True
        assert Path(link["path"]).is_file()
    summary = stored["summary"]
    assert summary["data_origin"] == "synthetic"
    assert summary["registration_rows"] == 3
    assert summary["point_registrations"] == 2
    assert summary["image_registrations"] == 1
    assert summary["valid_registrations"] == 1
    assert summary["rows_with_independent_error"] == 2
    assert summary["html_bytes"] == view["artifacts"]["html"]["artifact"]["size_bytes"]
    listing = plain_service.ok("GET", f"/projects/{project}/reports")["reports"]
    assert [item["report"]["id"] for item in listing] == ["rep_main"]
    lineage = plain_service.ok(
        "GET", f"/projects/{project}/lineage", params={"key": "report:rep_main"}
    )
    assert lineage["job_id"] == report_job["id"]
    assert lineage["inputs_changed"] is False


@pytest.mark.gate
def test_every_figure_in_the_report_table_is_a_stored_figure(plain_service, project, report_job):
    """Gate: the table rows equal the stored registrations; nothing is filled in beside them."""
    rows = table(report(plain_service, project, "rep_main"))
    assert set(rows) == {"preg_ok v1", "preg_strict v1", "ireg_short v1"}
    listing = plain_service.ok("GET", f"/projects/{project}/registrations")
    stored = {item["id"]: item for item in listing["point_registrations"]}

    good = rows["preg_ok v1"]
    assert (good.kind, good.group, good.status) == ("point", "project", "valid")
    assert good.failure_code == ""
    assert good.transform_returned is True
    assert good.method == "weighted_least_squares"
    assert good.pair_count == stored["preg_ok"]["fitted_pair_count"] == 9
    assert good.inlier_count == 9
    assert good.outlier_count == 0
    assert good.fre_rms_m == pytest.approx(stored["preg_ok"]["fre_rms_m"], rel=1e-9)
    error = stored["preg_ok"]["independent_error"]
    assert good.tre_count == error["count"] == 9
    assert good.tre_rms_m == pytest.approx(error["rms_m"], rel=1e-9)
    assert good.tre_median_m == pytest.approx(error["median_m"], rel=1e-9)
    assert good.tre_max_m == pytest.approx(error["max_m"], rel=1e-9)
    assert good.wall_time_s == pytest.approx(stored["preg_ok"]["elapsed_s"], rel=1e-9)
    assert "3 held-out pair(s) and 6 design target(s)" in good.detail
    # A project holds no true transform, so nothing is compared with one.
    assert good.rotation_error_rad is None
    assert good.translation_error_m is None

    strict = rows["preg_strict v1"]
    assert strict.status == "excessive_residual"
    assert strict.failure_code == "REGISTRATION_QUALITY_FAILED"
    assert strict.transform_returned is True
    assert strict.fre_rms_m == pytest.approx(stored["preg_strict"]["fre_rms_m"], rel=1e-9)

    image = rows["ireg_short v1"]
    stored_image = listing["image_registrations"][0]
    assert (image.kind, image.group, image.status) == ("image", "project", "excessive_residual")
    assert image.failure_code == "REGISTRATION_QUALITY_FAILED"
    assert image.modality == "vol_t2 onto vol_t1"
    assert image.wall_time_s == pytest.approx(stored_image["elapsed_s"], rel=1e-9)
    assert "not_converged" in image.detail
    assert f"{stored_image['iterations']} iteration(s)" in image.detail
    # No landmark error exists for a stored image registration.
    assert image.fre_rms_m is None
    assert image.tre_rms_m is None
    assert image.pair_count is None


@pytest.mark.gate
def test_the_html_report_is_one_standalone_page_about_this_project(
    plain_service, project, report_job
):
    """Gate: the page names the project and its results and loads nothing from outside."""
    view = report(plain_service, project, "rep_main")
    html = Path(view["artifacts"]["html"]["path"]).read_text(encoding="utf-8")
    assert html.lstrip().lower().startswith("<!doctype html>")
    assert "CortexNav project report: Reported study" in html
    assert project in html
    assert "synthetic fixtures" in html
    for text in ("preg_ok v1", "preg_strict v1", "ireg_short v1", "Project registrations"):
        assert text in html, text
    assert "REGISTRATION_QUALITY_FAILED" in html
    # Nothing is fetched: no script, linked sheet, font, image or frame by address. The one
    # script of the page is inline.
    assert not re.search(r"<script\b[^>]*\bsrc\s*=", html, flags=re.IGNORECASE)
    assert not re.search(r"<link\b", html, flags=re.IGNORECASE)
    assert not re.search(r"<iframe\b", html, flags=re.IGNORECASE)
    assert not re.search(r"\b(?:src|href)\s*=\s*[\"']\s*(?:https?:)?//", html, flags=re.IGNORECASE)
    assert not re.search(r"@import|url\(\s*[\"']?https?:", html, flags=re.IGNORECASE)

    markdown = Path(view["artifacts"]["markdown"]["path"]).read_text(encoding="utf-8")
    assert markdown.startswith("# CortexNav project report: Reported study")
    assert "Project registrations" in markdown

    gates = json.loads(Path(view["artifacts"]["gates"]["path"]).read_text(encoding="utf-8"))
    counted = view["report"]["summary"]["gates"]
    assert sum(counted.values()) == len(gates["gates"])
    # A project holds no benchmark evidence: no gate is claimed as passed.
    assert counted["passed"] == 0

    environment = json.loads(
        Path(view["artifacts"]["environment"]["path"]).read_text(encoding="utf-8")
    )
    configuration = environment["test_configuration"]
    assert configuration["mode"] == "project_report"
    assert configuration["project_id"] == project
    assert configuration["input_revisions"] == view["report"]["input_revisions"]
    assert (
        configuration["phantom_design"]
        == plain_service.ok("GET", "/capabilities")["phantom_design"]
    )
    assert environment["python"]["version"]

    inline = plain_service.get(
        f"/projects/{project}/artifacts/{view['artifacts']['html']['artifact']['id']}/content"
    )
    assert inline.status_code == 200
    assert inline.headers["content-type"].startswith("text/html")
    assert inline.text == html


def test_a_report_becomes_a_record_of_an_earlier_state_when_its_inputs_change(
    plain_service, project, report_job, imaging
):
    """Runs after the tests that read ``rep_main`` as current: it edits a target."""
    target = plain_service.ok("GET", f"/projects/{project}/targets")["targets"][0]
    plain_service.ok(
        "PUT",
        f"/projects/{project}/targets/{target['id']}",
        json={
            "expected_revision": target["revision"],
            "label": "Renamed target",
            "frame": target["frame"],
            "position_m": target["position_m"],
            "source_volume_id": target["source_volume_id"],
            "role": target["role"],
        },
    )
    view = report(plain_service, project, "rep_main")
    assert view["current"] is False
    assert view["changed_inputs"] == ["targets"]
    # The stored report itself is untouched: it still describes the revisions it names.
    assert view["report"]["revision"] == 1
    assert Path(view["artifacts"]["html"]["path"]).is_file()

    again = imaging.run_job(
        plain_service, f"/projects/{project}/reports", {"report_id": "rep_main"}
    )
    assert again["state"] == "SUCCEEDED", again
    renewed = report(plain_service, project, "rep_main")
    assert renewed["report"]["revision"] == 2
    assert renewed["current"] is True
    assert renewed["report"]["input_revisions"]["targets"] == (
        view["report"]["input_revisions"]["targets"] + 1
    )
    other = imaging.run_job(plain_service, f"/projects/{project}/reports", {})
    assert other["state"] == "SUCCEEDED", other
    listing = plain_service.ok("GET", f"/projects/{project}/reports")["reports"]
    assert {item["report"]["id"] for item in listing} == {"rep_main", other["output_ids"]["report"]}
    assert listing[0]["report"]["created_utc"] >= listing[1]["report"]["created_utc"]


def test_a_report_on_imported_images_states_no_accuracy(
    plain_service, phantom_data, imaging, shared_services
):
    """The same images without the manifest that proves them generated: error columns empty."""
    folder = shared_services.data_root / "unlabelled"
    folder.mkdir()
    copied = folder / "scan.nii.gz"
    shutil.copyfile(phantom_data.nifti(imaging.fixed_name), copied)
    project_id = plain_service.ok("POST", "/projects", status=201, json={"name": "Imported"})["id"]
    job = imaging.import_volume(plain_service, project_id, copied, role="fixed", volume_id="vol_t1")
    assert job["state"] == "SUCCEEDED", job
    annotated = phantom_data.annotations(imaging.fixed_name)
    plain_service.ok(
        "PUT",
        f"/projects/{project_id}/fiducials",
        json={
            "expected_revision": 0,
            "pairs": imaging.pair_bodies(
                annotated["fiducials"], volume_id="vol_t1", evaluation_only=("F11", "F12")
            ),
        },
    )
    registered = imaging.run_job(
        plain_service, f"/projects/{project_id}/registrations/points", {"registration_id": "preg_i"}
    )
    assert registered["state"] == "SUCCEEDED", registered
    # The registration itself still measured its independent error...
    stored = plain_service.ok("GET", f"/projects/{project_id}/registrations/points/preg_i")
    assert stored["independent_error"]["count"] == 2

    job = imaging.run_job(plain_service, f"/projects/{project_id}/reports", {"report_id": "rep_i"})
    assert job["state"] == "SUCCEEDED", job
    view = report(plain_service, project_id, "rep_i")
    assert view["report"]["summary"]["data_origin"] == "imported"
    assert view["report"]["summary"]["rows_with_independent_error"] == 0
    row = table(view)["preg_i v1"]
    # ...but the report gives no accuracy for images that are not known to be generated.
    assert row.tre_rms_m is None
    assert row.tre_count is None
    assert row.fre_rms_m == pytest.approx(stored["registration"]["fre_rms_m"], rel=1e-9)
    assert "Not a generated phantom image" in row.detail
    html = Path(view["artifacts"]["html"]["path"]).read_text(encoding="utf-8")
    assert "none is given for imported images" in html
    assert "synthetic fixtures generated by this project" not in html


@pytest.mark.failure_scenario
def test_reports_that_cannot_be_rendered_are_refused(plain_service, project, expect_error):
    empty = plain_service.ok("POST", "/projects", status=201, json={"name": "Nothing yet"})["id"]
    error = expect_error(
        plain_service.post(f"/projects/{empty}/reports", json={}), 409, "INVALID_STATE"
    )
    assert error["affected"] == f"project:{empty}"
    assert plain_service.ok("GET", f"/projects/{empty}/reports") == {"reports": []}
    expect_error(plain_service.post("/projects/prj_absent/reports", json={}), 404, "NOT_FOUND")
    expect_error(plain_service.get(f"/projects/{project}/reports/rep_absent"), 404, "NOT_FOUND")
    expect_error(
        plain_service.post(f"/projects/{project}/reports", json={"title": "x"}),
        422,
        "INVALID_INPUT",
    )
