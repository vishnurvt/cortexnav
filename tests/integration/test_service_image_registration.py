"""Image registration through the real service: outputs, progress, cancellation, restart.

The two generated phantom sequences are imported (the fixed one from NIfTI, the moving one
from its DICOM series) and registered by a real job in a worker process. One full
registration with the default settings is shared by the tests that only read it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk  # noqa: N813 - the library's conventional alias

from mri_robot_core.clock import monotonic_ns, ns_to_s
from mri_robot_core.registration import rigid_ras_m_from_itk_transform_text

LPS_FROM_RAS = np.diag([-1.0, -1.0, 1.0])
FAST = {"probe_flips": False, "probe_rotation_deg": 0.0}
"""Settings that skip the capture-range probes, for the tests that need a short run."""

OVERLAYS = ("checkerboard_before", "checkerboard_after", "difference_before", "difference_after")


@pytest.fixture(scope="module")
def project(plain_service, phantom_data, imaging) -> str:
    project_id: str = imaging.phantom_project(plain_service, phantom_data, "Images")
    return project_id


@pytest.fixture(scope="module")
def registration(plain_service, project, shared_services, measurements) -> dict[str, Any]:
    """A finished registration with the default settings, and the events it published."""
    latest = plain_service.ok("GET", f"/projects/{project}")["latest_event_sequence"]
    stream = shared_services.track(plain_service.stream(project, last_event_id=latest))
    started_ns = monotonic_ns()
    job = plain_service.ok(
        "POST",
        f"/projects/{project}/registrations/images",
        status=202,
        json={"registration_id": "ireg_main", "moving_volume_id": "vol_t2"},
    )
    summary = stream.wait_for(
        lambda event: (
            event.job_id == job["id"]
            and (
                event.type == "job.summary"
                or (event.type == "job.state_changed" and event.payload["to_state"] == "FAILED")
            )
        ),
        timeout_s=300.0,
        what="the registration to finish",
    )
    measurements["image registration, default settings, request to SUCCEEDED (s)"] = round(
        ns_to_s(summary.received_ns - started_ns), 2
    )
    finished = plain_service.job(job["id"])
    assert finished["state"] == "SUCCEEDED", finished
    events = [event for event in stream.of_type_any() if event.job_id == job["id"]]
    measurements["image registration, optimiser and checks alone (s)"] = round(
        summary.payload["summary"]["elapsed_s"], 2
    )
    return {"job": finished, "events": events, "summary": summary.payload["summary"]}


def detail(service, project_id: str, registration_id: str) -> dict[str, Any]:
    found: dict[str, Any] = service.ok(
        "GET", f"/projects/{project_id}/registrations/images/{registration_id}"
    )
    return found


def itk_affine_ras_m(image: sitk.Image) -> np.ndarray:
    """The voxel-to-RAS-metre affine of an image as ITK read it (ITK reports LPS millimetres)."""
    direction = np.array(image.GetDirection()).reshape(3, 3)
    affine = np.eye(4)
    affine[:3, :3] = LPS_FROM_RAS @ direction @ np.diag(image.GetSpacing()) / 1000.0
    affine[:3, 3] = LPS_FROM_RAS @ np.array(image.GetOrigin()) / 1000.0
    return affine


def files_under(directory: Path) -> list[str]:
    if not directory.is_dir():
        return []
    return sorted(
        str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file()
    )


def landmark_rms_m(matrix: list[list[float]], phantom_data, imaging) -> float:
    """RMS distance between the fixed image's fiducials and the moving image's, mapped by
    ``matrix`` (which maps moving-image points into the fixed image). Metres."""
    in_fixed = {
        item["id"]: np.array(item["position_m"])
        for item in phantom_data.annotations(imaging.fixed_name)["fiducials"]
    }
    in_moving = {
        item["id"]: np.array(item["position_m"])
        for item in phantom_data.annotations(imaging.moving_name)["fiducials"]
    }
    assert set(in_fixed) == set(in_moving)
    squared = [
        float(np.sum(((np.array(matrix) @ [*in_moving[key], 1.0])[:3] - in_fixed[key]) ** 2))
        for key in in_fixed
    ]
    return float(np.sqrt(np.mean(squared)))


# --------------------------------------------------------------------------------------
# A finished registration
# --------------------------------------------------------------------------------------


@pytest.mark.gate
def test_an_image_registration_stores_both_directions_under_explicit_names(
    plain_service, project, registration, phantom_data, imaging
):
    """Gate: valid result, both transforms, exact inverses, and landmarks brought together."""
    job = registration["job"]
    assert job["kind"] == "image_registration"
    assert job["input_revisions"] == {"volume:vol_t1": 1, "volume:vol_t2": 1}
    view = detail(plain_service, project, "ireg_main")
    result = view["registration"]
    assert result["status"] == "valid"
    assert result["version"] == 1
    assert view["usable"] is True
    assert view["stale"] is False
    assert result["fixed_volume_id"] == "vol_t1"
    assert result["moving_volume_id"] == "vol_t2"
    assert result["input_revisions"] == job["input_revisions"]
    assert result["job_id"] == job["id"]
    assert result["iterations"] > 0
    assert len(result["metric_trace"]) == result["iterations"]
    assert result["stop_reason"]
    assert result["diagnostics"]["quality_flags"] == []

    resampling = view["T_image_moving_from_image_reference"]
    annotation = view["T_image_reference_from_image_moving"]
    assert resampling["id"] == "ireg_main.T_image_moving_from_image_reference"
    assert (resampling["parent_frame"], resampling["child_frame"]) == (
        "image_moving:vol_t2",
        "image_reference",
    )
    assert (annotation["parent_frame"], annotation["child_frame"]) == (
        "image_reference",
        "image_moving:vol_t2",
    )
    assert resampling["valid"] is True
    assert annotation["valid"] is True
    np.testing.assert_allclose(
        np.array(resampling["matrix"]) @ np.array(annotation["matrix"]), np.eye(4), atol=1e-12
    )

    # Independent of the optimiser's own metric: the fiducials annotated in each image.
    before_m = landmark_rms_m(np.eye(4).tolist(), phantom_data, imaging)
    after_m = landmark_rms_m(annotation["matrix"], phantom_data, imaging)
    wrong_way_m = landmark_rms_m(resampling["matrix"], phantom_data, imaging)
    assert before_m > 0.010
    assert after_m < 0.0015
    assert wrong_way_m > before_m  # the two directions are not interchangeable

    lineage = plain_service.ok(
        "GET", f"/projects/{project}/lineage", params={"key": "image_registration:ireg_main"}
    )
    assert lineage["inputs_changed"] is False
    assert sorted(lineage["artifact_ids"]) == sorted(result["artifact_ids"].values())


@pytest.mark.gate
def test_the_registration_reports_progress_while_it_runs(registration):
    """Gate: progress events arrive for every resolution level, in order, before the end."""
    events = registration["events"]
    progress = [event for event in events if event.type == "job.progress"]
    fractions = [event.payload["progress"] for event in progress]
    messages = [event.payload["message"] for event in progress]
    assert fractions == sorted(fractions)
    assert fractions[-1] == 1.0
    # Reports are merged to one event per tenth of a second, so the number of events at a
    # level depends on how long the level took; every level is announced at least once.
    for level in (1, 2, 3):
        at_level = [text for text in messages if text.startswith(f"optimising level {level} of 3")]
        assert at_level, level
        assert all(", iteration " in text and ", metric " in text for text in at_level)
    assert sum(text.startswith("optimising level") for text in messages) >= 5
    order = [text.split(",")[0] for text in messages]
    assert order.index("optimising level 1 of 3") < order.index("optimising level 2 of 3")
    assert order.index("optimising level 2 of 3") < order.index("optimising level 3 of 3")
    # The steps after the optimiser are long and silent; each is announced when it begins.
    assert order.index("optimising level 3 of 3") < messages.index(
        "checking the result against the quality criteria"
    )
    assert "building the inspection overlays" in messages
    assert messages[-1] == "registration finished: valid"
    # Progress is delivered while the job runs, not all at the end.
    succeeded = next(
        event
        for event in events
        if event.type == "job.state_changed" and event.payload["to_state"] == "SUCCEEDED"
    )
    first = progress[0]
    assert ns_to_s(succeeded.received_ns - first.received_ns) > 1.0
    assert len({event.received_ns for event in progress}) > 10

    summary = registration["summary"]
    assert summary["status"] == "valid"
    assert summary["usable"] is True
    assert summary["error"] is None
    assert summary["quality_flags"] == []
    assert summary["mean_abs_difference_after"] < summary["mean_abs_difference_before"]


@pytest.mark.gate
def test_the_resampled_volume_and_the_overlays_lie_on_the_fixed_grid(
    plain_service, project, registration
):
    """Gate: every image output loads in ITK at the fixed volume's geometry, in RAS mm."""
    view = detail(plain_service, project, "ireg_main")
    fixed = plain_service.ok("GET", f"/projects/{project}/volumes/vol_t1")["volume"]
    fixed_affine = np.array(fixed["affine_ras_m_from_voxel"])
    shape = tuple(fixed["shape_ijk"])
    artifacts = view["artifacts"]
    assert set(artifacts) == {
        "resampled_volume",
        "transform_file",
        "processing_configuration",
        "overlay_preview",
        *OVERLAYS,
    }
    assert view["registration"]["artifact_ids"] == {
        role: link["artifact"]["id"] for role, link in artifacts.items()
    }

    def corner_distance_m(image: sitk.Image) -> float:
        corners = np.array(
            [
                [i, j, k, 1.0]
                for i in (0, shape[0] - 1)
                for j in (0, shape[1] - 1)
                for k in (0, shape[2] - 1)
            ]
        )
        moved = corners @ itk_affine_ras_m(image).T - corners @ fixed_affine.T
        return float(np.linalg.norm(moved[:, :3], axis=1).max())

    resampled = sitk.ReadImage(artifacts["resampled_volume"]["path"])
    assert resampled.GetSize() == shape
    assert resampled.GetPixelIDTypeAsString() == "32-bit float"
    assert corner_distance_m(resampled) < 1e-7
    assert artifacts["resampled_volume"]["artifact"]["media_type"] == "application/x-nifti"

    # The resampled moving image now resembles the fixed image where both have signal.
    fixed_voxels = np.load(
        plain_service.ok("GET", f"/projects/{project}/volumes/vol_t1")["artifacts"]["voxels"][
            "path"
        ]
    ).astype(np.float64)
    moved_voxels = sitk.GetArrayFromImage(resampled).transpose(2, 1, 0).astype(np.float64)
    body = fixed_voxels > np.percentile(fixed_voxels, 60)
    inside = float((moved_voxels[body] > 0).mean())
    assert inside > 0.95

    volumes = {}
    for role in OVERLAYS:
        image = sitk.ReadImage(artifacts[role]["path"])
        assert image.GetSize() == shape, role
        assert image.GetPixelIDTypeAsString() == "8-bit unsigned integer", role
        assert corner_distance_m(image) < 1e-7, role
        volumes[role] = sitk.GetArrayFromImage(image).transpose(2, 1, 0).astype(np.float64) / 255.0
    # The stored difference volumes carry the difference the summary reports.
    summary = registration["summary"]
    assert volumes["difference_before"].mean() == pytest.approx(
        summary["mean_abs_difference_before"], abs=0.003
    )
    assert volumes["difference_after"].mean() == pytest.approx(
        summary["mean_abs_difference_after"], abs=0.003
    )
    assert volumes["difference_after"].mean() < 0.8 * volumes["difference_before"].mean()
    assert volumes["checkerboard_after"].max() > 0.5

    png = np.frombuffer(Path(artifacts["overlay_preview"]["path"]).read_bytes(), dtype=np.uint8)
    preview = cv2.imdecode(png, cv2.IMREAD_UNCHANGED)
    assert preview is not None
    assert preview.ndim == 2
    assert preview.dtype == np.uint8
    assert preview.shape[0] > 100
    assert preview.shape[1] > 100
    assert preview.max() > 128
    assert artifacts["overlay_preview"]["artifact"]["media_type"] == "image/png"


def test_the_transform_file_and_the_configuration_describe_the_stored_result(
    plain_service, project, registration
):
    view = detail(plain_service, project, "ireg_main")
    text = Path(view["artifacts"]["transform_file"]["path"]).read_text(encoding="ascii")
    assert text.startswith("#Insight Transform File")
    from_file = np.array(rigid_ras_m_from_itk_transform_text(text))
    np.testing.assert_allclose(
        from_file, np.array(view["T_image_moving_from_image_reference"]["matrix"]), atol=1e-9
    )
    configuration = json.loads(
        Path(view["artifacts"]["processing_configuration"]["path"]).read_text(encoding="utf-8")
    )
    assert configuration["measured"]["registration_s"] == pytest.approx(view["elapsed_s"])
    assert configuration["measured"]["output_s"] > 0
    assert configuration["overlays"]["tile_voxels"] > 0
    inline = plain_service.get(
        f"/projects/{project}/artifacts/"
        f"{view['artifacts']['processing_configuration']['artifact']['id']}/content"
    )
    assert inline.status_code == 200
    assert inline.json() == configuration

    rows = plain_service.ok("GET", f"/projects/{project}/registrations")["image_registrations"]
    row = next(item for item in rows if item["id"] == "ireg_main")
    assert row["status"] == "valid"
    assert row["usable"] is True
    assert row["iterations"] == view["registration"]["iterations"]
    assert row["final_metric"] == view["registration"]["final_metric"]
    assert row["quality_flags"] == []
    assert row["elapsed_s"] == pytest.approx(view["elapsed_s"])
    assert row["fixed_volume_id"] == "vol_t1"
    assert row["moving_volume_id"] == "vol_t2"


@pytest.mark.gate
@pytest.mark.failure_scenario
def test_a_run_that_fails_its_quality_checks_is_stored_as_failed_not_as_valid(
    plain_service, project, registration, imaging
):
    """Gate: three iterations per level cannot converge; the result says so and is unusable."""
    job = imaging.run_job(
        plain_service,
        f"/projects/{project}/registrations/images",
        {
            "registration_id": "ireg_short",
            "moving_volume_id": "vol_t2",
            "max_iterations": 3,
            "additional": FAST,
        },
    )
    assert job["state"] == "SUCCEEDED", job
    view = detail(plain_service, project, "ireg_short")
    assert view["registration"]["status"] == "excessive_residual"
    assert view["registration"]["diagnostics"]["quality_flags"] == ["not_converged"]
    assert "iteration limit" in view["registration"]["status_detail"]
    assert view["usable"] is False
    # Both transforms exist for inspection and both say that they must not be used.
    for name in ("T_image_moving_from_image_reference", "T_image_reference_from_image_moving"):
        assert view[name]["valid"] is False
        assert view[name]["invalid_reason"]
    assert set(view["artifacts"]) >= {"resampled_volume", "checkerboard_after"}
    summary = next(
        event.payload["summary"]
        for event in imaging.job_events(plain_service, project, job["id"])
        if event.type == "job.summary"
    )
    assert summary["usable"] is False
    assert summary["error"]["code"] == "REGISTRATION_QUALITY_FAILED"
    assert summary["quality_flags"] == ["not_converged"]

    rows = {
        row["id"]: row
        for row in plain_service.ok("GET", f"/projects/{project}/registrations")[
            "image_registrations"
        ]
    }
    assert rows["ireg_short"]["usable"] is False
    assert rows["ireg_short"]["quality_flags"] == ["not_converged"]
    assert rows["ireg_short"]["error_code"] == "REGISTRATION_QUALITY_FAILED"
    assert rows["ireg_main"]["usable"] is True
    assert rows["ireg_main"]["error_code"] is None
    assert view["error_code"] == "REGISTRATION_QUALITY_FAILED"


@pytest.mark.gate
@pytest.mark.failure_scenario
def test_a_field_of_view_that_cuts_the_object_is_stored_as_not_valid_with_its_own_code(
    plain_service, phantom_data, imaging, shared_services
):
    """Gate: a moving image that lacks an end of the phantom never gives a valid registration.

    The moving sequence is written again without its last twelve slices, which cuts the
    phantom. The optimiser converges; the result is still refused, and the code names the
    remedy that lies in the images and not in the settings.
    """
    source = nib.load(str(phantom_data.nifti(imaging.moving_name)))
    voxels = np.asarray(source.dataobj)
    kept = voxels.shape[2] - 12
    folder = shared_services.data_root / "cut-field-of-view"
    folder.mkdir()
    cut = folder / "moving_cut.nii.gz"
    nib.save(nib.Nifti1Image(voxels[:, :, :kept], source.affine, source.header), str(cut))

    project_id = imaging.phantom_project(
        plain_service, phantom_data, "Cut field of view", moving=False, target_count=0
    )
    imported = imaging.import_volume(
        plain_service, project_id, cut, role="moving", volume_id="vol_cut"
    )
    assert imported["state"] == "SUCCEEDED", imported
    job = imaging.run_job(
        plain_service,
        f"/projects/{project_id}/registrations/images",
        {"registration_id": "ireg_cut", "moving_volume_id": "vol_cut", "additional": FAST},
    )
    # The computation ran, so the job succeeded; what it found is that the result is unusable.
    assert job["state"] == "SUCCEEDED", job

    view = detail(plain_service, project_id, "ireg_cut")
    stored = view["registration"]
    assert stored["status"] == "excessive_residual"
    assert stored["diagnostics"]["quality_flags"] == ["field_of_view_cuts_object"]
    assert stored["diagnostics"]["error_code"] == "FIELD_OF_VIEW_TRUNCATED"
    assert view["error_code"] == "FIELD_OF_VIEW_TRUNCATED"
    assert view["usable"] is False
    assert view["stale"] is False
    worst = stored["diagnostics"]["field_of_view"]["worst_face"]
    assert (worst["image"], worst["face"]) == ("moving", "k_high")
    assert worst["share"] > 0.1
    assert "whole object with a margin" in stored["status_detail"]
    # Both transforms are kept for inspection and both say that they must not be used.
    for name in ("T_image_moving_from_image_reference", "T_image_reference_from_image_moving"):
        assert view[name]["valid"] is False
        assert "field of view" in view[name]["invalid_reason"]
    stored_transforms = plain_service.ok("GET", f"/projects/{project_id}")["manifest"]["transforms"]
    assert [item["valid"] for item in stored_transforms.values() if "ireg_cut" in item["id"]] == [
        False,
        False,
    ]
    # The overlays are still stored: they are how the operator sees the cut.
    assert set(view["artifacts"]) >= {"resampled_volume", "checkerboard_after", "overlay_preview"}

    summary = next(
        event.payload["summary"]
        for event in imaging.job_events(plain_service, project_id, job["id"])
        if event.type == "job.summary"
    )
    assert summary["status"] == "excessive_residual"
    assert summary["usable"] is False
    assert summary["quality_flags"] == ["field_of_view_cuts_object"]
    assert summary["error"]["code"] == "FIELD_OF_VIEW_TRUNCATED"
    assert "whole object" in summary["error"]["action"]

    rows = plain_service.ok("GET", f"/projects/{project_id}/registrations")["image_registrations"]
    assert [(row["id"], row["usable"], row["error_code"]) for row in rows] == [
        ("ireg_cut", False, "FIELD_OF_VIEW_TRUNCATED")
    ]
    flags = plain_service.ok("GET", "/capabilities")["registration"]["quality_flags"]
    assert "field_of_view_cuts_object" in flags

    # The report carries the same code and gives the registration no credit.
    report = imaging.run_job(plain_service, f"/projects/{project_id}/reports", {"report_id": "r"})
    assert report["state"] == "SUCCEEDED", report
    stored_report = plain_service.ok("GET", f"/projects/{project_id}/reports/r")
    assert stored_report["report"]["summary"]["valid_registrations"] == 0
    assert stored_report["report"]["summary"]["data_origin"] == "mixed"
    table = Path(stored_report["artifacts"]["registration_table"]["path"]).read_text(
        encoding="utf-8"
    )
    assert "FIELD_OF_VIEW_TRUNCATED" in table


@pytest.mark.failure_scenario
def test_requests_that_cannot_describe_an_image_registration_are_refused(
    plain_service, project, expect_error
):
    url = f"/projects/{project}/registrations/images"
    expect_error(
        plain_service.post(url, json={"moving_volume_id": "vol_t1"}), 422, "FRAME_MISMATCH"
    )
    expect_error(plain_service.post(url, json={"moving_volume_id": "vol_absent"}), 404, "NOT_FOUND")
    expect_error(
        plain_service.post(url, json={"moving_volume_id": "vol_t2", "fixed_volume_id": "vol_t2"}),
        422,
        "FRAME_MISMATCH",
    )
    error = expect_error(
        plain_service.post(url, json={"moving_volume_id": "vol_t2", "expected_moving_revision": 7}),
        409,
        "REVISION_CONFLICT",
    )
    assert error["affected"] == "volume:vol_t2"
    for body in (
        {"moving_volume_id": "vol_t2", "additional": {"no_such_setting": 1}},
        {"moving_volume_id": "vol_t2", "interpolator": "nearest"},
        {"moving_volume_id": "vol_t2", "shrink_factors": [4, 2], "smoothing_sigmas_m": [0.004]},
        {"moving_volume_id": "vol_t2", "sampling_fraction": 0.0},
        {
            "moving_volume_id": "vol_t2",
            "initial_T_image_moving_from_image_reference": [
                [2.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        },
        {},
    ):
        expect_error(plain_service.post(url, json=body), 422, "INVALID_INPUT")
    expect_error(
        plain_service.get(f"/projects/{project}/registrations/images/ireg_absent"), 404, "NOT_FOUND"
    )
    empty = plain_service.ok("POST", "/projects", status=201, json={"name": "No volumes"})["id"]
    expect_error(
        plain_service.post(
            f"/projects/{empty}/registrations/images", json={"moving_volume_id": "vol_t2"}
        ),
        404,
        "NOT_FOUND",
    )


# --------------------------------------------------------------------------------------
# Cancellation
# --------------------------------------------------------------------------------------


@pytest.mark.gate
@pytest.mark.failure_scenario
def test_cancelling_a_running_image_registration_ends_its_worker_and_stores_nothing(
    plain_service, phantom_data, imaging, shared_services, material, measurements
):
    """Gate: cancel during optimisation; the worker process is gone and nothing is stored."""
    project_id = imaging.phantom_project(plain_service, phantom_data, "Cancel", target_count=0)
    directory = Path(plain_service.ok("GET", f"/projects/{project_id}")["path"])
    artifacts_before = files_under(directory / "artifacts")
    latest = plain_service.ok("GET", f"/projects/{project_id}")["latest_event_sequence"]
    stream = shared_services.track(plain_service.stream(project_id, last_event_id=latest))

    job = plain_service.ok(
        "POST",
        f"/projects/{project_id}/registrations/images",
        status=202,
        json={"registration_id": "ireg_cancel", "moving_volume_id": "vol_t2"},
    )
    started = stream.wait_for(
        lambda event: event.type == "job.started" and event.job_id == job["id"],
        what="the worker to start",
    )
    worker = started.payload["pid"]
    # Progress reports are merged, so no particular iteration is sure to be announced; any
    # report of the optimiser shows that it is running.
    stream.wait_for(
        lambda event: (
            event.type == "job.progress"
            and event.job_id == job["id"]
            and event.payload["message"].startswith("optimising level")
        ),
        what="the optimiser to be running",
    )
    assert material.process_exists(worker)

    requested_ns = monotonic_ns()
    response = plain_service.ok("POST", f"/jobs/{job['id']}/cancel", status=202)
    assert response["state"] in ("CANCEL_REQUESTED", "CANCELLED")
    cancelled = stream.wait_for(
        lambda event: (
            event.type == "job.state_changed"
            and event.job_id == job["id"]
            and event.payload["to_state"] == "CANCELLED"
        ),
        what="the registration to be cancelled",
    )
    latency_s = ns_to_s(cancelled.received_ns - requested_ns)
    measurements["image registration, cancel request to CANCELLED (s)"] = round(latency_s, 3)

    # When CANCELLED is announced the worker process no longer exists.
    assert not material.process_exists(worker)
    # It stopped at its next optimiser iteration when asked; it was not terminated.
    history = plain_service.ok("GET", f"/jobs/{job['id']}/transitions")["transitions"]
    assert [item["to_state"] for item in history] == [
        "QUEUED",
        "RUNNING",
        "CANCEL_REQUESTED",
        "CANCELLED",
    ]
    assert history[-1]["reason"] == "the worker stopped when asked"
    assert latency_s < 1.0

    finished = plain_service.job(job["id"])
    assert finished["state"] == "CANCELLED"
    assert finished["output_ids"] == {}
    assert finished["artifact_ids"] == []
    assert finished["error"] is None
    listing = plain_service.ok("GET", f"/projects/{project_id}/registrations")
    assert listing["image_registrations"] == []
    manifest = plain_service.ok("GET", f"/projects/{project_id}")["manifest"]
    assert manifest["transforms"] == {}
    assert files_under(directory / "artifacts") == artifacts_before
    assert files_under(directory / "tmp") == []
    assert not [
        event
        for event in stream.of_type_any()
        if event.job_id == job["id"] and event.type == "job.summary"
    ]


# --------------------------------------------------------------------------------------
# Restart
# --------------------------------------------------------------------------------------


@pytest.mark.gate
@pytest.mark.failure_scenario
def test_a_restart_during_a_registration_keeps_what_was_finished_and_reruns_reproducibly(
    services, imaging, material
):
    """Gate: the service is killed mid-registration; finished results survive, the job is
    INTERRUPTED, and running it again gives the numbers of an uninterrupted run."""
    data = imaging.generate_phantom(services.data_root / "phantom")
    service = services.start(plain=True)
    project_id = imaging.phantom_project(service, data, "Restart")
    directory = Path(service.ok("GET", f"/projects/{project_id}")["path"])
    body = {"registration_id": "ireg_r", "moving_volume_id": "vol_t2", "additional": FAST}

    # Finished before the crash: a point registration and an uninterrupted image registration.
    points = imaging.run_job(
        service, f"/projects/{project_id}/registrations/points", {"registration_id": "preg_r"}
    )
    assert points["state"] == "SUCCEEDED", points
    reference = imaging.run_job(
        service,
        f"/projects/{project_id}/registrations/images",
        {**body, "registration_id": "ireg_reference"},
    )
    assert reference["state"] == "SUCCEEDED", reference
    point_before = service.ok("GET", f"/projects/{project_id}/registrations/points/preg_r")
    reference_before = detail(service, project_id, "ireg_reference")
    assert reference_before["registration"]["status"] == "valid"
    revisions_before = service.ok("GET", f"/projects/{project_id}")["object_revisions"]
    artifacts_before = files_under(directory / "artifacts")

    stream = services.track(service.stream(project_id, last_event_id=0))
    job = service.ok("POST", f"/projects/{project_id}/registrations/images", status=202, json=body)
    started = stream.wait_for(
        lambda event: event.type == "job.started" and event.job_id == job["id"],
        what="the worker to start",
    )
    worker = started.payload["pid"]
    stream.wait_for(
        lambda event: (
            event.type == "job.progress"
            and event.job_id == job["id"]
            and event.payload["message"].startswith("optimising")
        ),
        what="the optimiser to be running",
    )
    service.kill()

    restarted = services.start(home=service.home, plain=True)
    material.wait_until(
        lambda: not material.process_exists(worker), timeout_s=30.0, what="the worker to be gone"
    )
    interrupted = restarted.job(job["id"])
    assert interrupted["state"] == "INTERRUPTED"
    assert interrupted["output_ids"] == {}
    assert interrupted["artifact_ids"] == []
    assert interrupted["error"] is None
    assert interrupted["input_revisions"] == {"volume:vol_t1": 1, "volume:vol_t2": 1}
    assert interrupted["parameters"] == job["parameters"]

    # Everything that was finished is still there, unchanged, and its files are intact.
    project = restarted.ok("GET", f"/projects/{project_id}")
    assert project["object_revisions"] == revisions_before
    assert project["status"]["integrity_ok"] is True
    assert project["status"]["invalid_objects"] == []
    assert files_under(directory / "artifacts") == artifacts_before
    assert files_under(directory / "tmp") == []
    assert restarted.ok("GET", f"/projects/{project_id}/registrations/points/preg_r") == (
        point_before
    )
    assert detail(restarted, project_id, "ireg_reference") == reference_before
    checked = restarted.ok("GET", f"/projects/{project_id}/integrity", params={"mode": "hash"})
    assert checked["issues"] == []
    assert checked["artifact_count"] == len(artifacts_before)
    listing = restarted.ok("GET", f"/projects/{project_id}/registrations")
    assert [row["id"] for row in listing["image_registrations"]] == ["ireg_reference"]

    # The interrupted job runs again from its stored inputs and settings.
    rerun = restarted.ok("POST", f"/jobs/{job['id']}/rerun", status=202)
    finished = restarted.wait_for_job(rerun["id"], imaging.finished_states, timeout_s=300)
    assert finished["state"] == "SUCCEEDED", finished
    assert finished["rerun_of_job_id"] == job["id"]
    assert finished["parameters"] == job["parameters"]
    after = detail(restarted, project_id, "ireg_r")
    assert after["registration"]["status"] == "valid"
    assert after["registration"]["version"] == 1
    # Same inputs, same settings, same seed: the same transform as the uninterrupted run.
    for name in ("T_image_moving_from_image_reference", "T_image_reference_from_image_moving"):
        assert after[name]["matrix"] == reference_before[name]["matrix"]
    assert after["registration"]["final_metric"] == reference_before["registration"]["final_metric"]
    assert after["registration"]["iterations"] == reference_before["registration"]["iterations"]
    # Equal content is stored once: the rerun's image files are the reference run's files.
    for role in ("resampled_volume", *OVERLAYS):
        assert (
            after["artifacts"][role]["artifact"]["sha256"]
            == (reference_before["artifacts"][role]["artifact"]["sha256"])
        )


# --------------------------------------------------------------------------------------
# Invalidation
# --------------------------------------------------------------------------------------


def test_replacing_a_volume_marks_the_image_registration_and_its_transforms_invalid(
    plain_service, project, registration, phantom_data, imaging
):
    """Runs last in this module: it makes the shared registration stale."""
    job = imaging.import_volume(
        plain_service,
        project,
        phantom_data.nifti(imaging.moving_name),
        role="moving",
        volume_id="vol_t2",
        expected_revision=1,
    )
    assert job["state"] == "SUCCEEDED", job
    view = detail(plain_service, project, "ireg_main")
    assert view["stale"] is True
    assert view["usable"] is False
    assert view["registration"]["status"] == "valid"
    assert view["invalidation"]["caused_by"] == "volume:vol_t2"
    assert "vol_t2" in view["invalidation"]["reason"]
    for name in ("T_image_moving_from_image_reference", "T_image_reference_from_image_moving"):
        assert view[name]["valid"] is False
        assert "image_registration:ireg_main" in view[name]["invalid_reason"]
    rows = plain_service.ok("GET", f"/projects/{project}/registrations")["image_registrations"]
    assert all(row["stale"] and not row["usable"] for row in rows)
    refused = plain_service.post(f"/jobs/{registration['job']['id']}/rerun")
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "REVISION_CONFLICT"
