"""Fiducial refinement and point registration through the real service.

The project holds the generated fixed phantom image, the fiducials annotated on it paired
with the phantom design, and the first annotated targets. Registrations run as real jobs.
"""

from __future__ import annotations

import copy
import hashlib
from typing import Any

import numpy as np
import pytest

from mri_robot_core.clock import monotonic_ns, ns_to_s
from mri_robot_core.phantom_spec import default_phantom_spec_path

EVALUATION_PAIRS = ["F10", "F11", "F12"]
TARGET_COUNT = 6


@pytest.fixture(scope="module")
def annotated(phantom_data, imaging) -> dict[str, Any]:
    found: dict[str, Any] = phantom_data.annotations(imaging.fixed_name)
    return found


@pytest.fixture(scope="module")
def design(plain_service) -> dict[str, Any]:
    found: dict[str, Any] = plain_service.ok("GET", "/phantom/design")
    return found


@pytest.fixture(scope="module")
def project(plain_service, phantom_data, imaging) -> str:
    """The project every read-only test shares: 9 fitted pairs, 3 held out, 6 targets."""
    project_id: str = imaging.phantom_project(plain_service, phantom_data, "Points", moving=False)
    return project_id


@pytest.fixture(scope="module")
def registration_job(plain_service, project, imaging, measurements) -> dict[str, Any]:
    """A finished default registration with bootstrap dispersion, on the shared project."""
    started_ns = monotonic_ns()
    job = imaging.run_job(
        plain_service,
        f"/projects/{project}/registrations/points",
        {"registration_id": "preg_main", "bootstrap_samples": 300, "bootstrap_seed": 11},
    )
    measurements["point registration, 9 pairs + 300 bootstrap, request to SUCCEEDED (s)"] = round(
        ns_to_s(monotonic_ns() - started_ns), 3
    )
    assert job["state"] == "SUCCEEDED", job
    return job


def new_project(plain_service, phantom_data, imaging, name: str, **options: Any) -> str:
    project_id: str = imaging.phantom_project(
        plain_service, phantom_data, name, moving=False, **options
    )
    return project_id


def register(plain_service, imaging, project_id: str, **body: Any) -> dict[str, Any]:
    job: dict[str, Any] = imaging.run_job(
        plain_service, f"/projects/{project_id}/registrations/points", body
    )
    return job


def detail(plain_service, project_id: str, registration_id: str) -> dict[str, Any]:
    found: dict[str, Any] = plain_service.ok(
        "GET", f"/projects/{project_id}/registrations/points/{registration_id}"
    )
    return found


def stored_pairs(plain_service, project_id: str) -> tuple[int, list[dict[str, Any]]]:
    """The fiducial collection revision and the stored pairs as request bodies."""
    found = plain_service.ok("GET", f"/projects/{project_id}/fiducials")
    bodies = [
        {
            "id": pair["id"],
            "label": pair["label"],
            "image_point": {
                "frame": pair["image_point"]["frame"],
                "position_m": pair["image_point"]["position_m"],
                "covariance_m2": pair["image_point"]["covariance_m2"],
                "provenance": pair["image_point"]["provenance"],
                "source_volume_id": pair["image_point"]["source_volume_id"],
            },
            "phantom_fiducial_id": pair["phantom_fiducial_id"],
            "evaluation_only": pair["evaluation_only"],
            "included": pair["included"],
        }
        for pair in found["pairs"]
    ]
    return found["collection_revision"], bodies


def replace_pairs(plain_service, project_id: str, edit) -> int:
    """Apply ``edit`` to the stored pair bodies and store them; return the new revision."""
    revision, bodies = stored_pairs(plain_service, project_id)
    edited = copy.deepcopy(bodies)
    edit(edited)
    stored = plain_service.ok(
        "PUT",
        f"/projects/{project_id}/fiducials",
        json={"expected_revision": revision, "pairs": edited},
    )
    new_revision: int = stored["collection_revision"]
    return new_revision


def transformed(matrix: list[list[float]], point: list[float]) -> np.ndarray:
    moved: np.ndarray = (np.array(matrix) @ np.array([*point, 1.0]))[:3]
    return moved


# --------------------------------------------------------------------------------------
# The phantom design and fiducial pairs
# --------------------------------------------------------------------------------------


def test_the_phantom_design_is_served_with_its_identity(plain_service, design):
    assert design["frame"] == "phantom"
    assert [item["id"] for item in design["fiducials"]] == [f"F{n:02d}" for n in range(1, 13)]
    assert len(design["targets"]) == 24
    assert all(len(item["position_m"]) == 3 for item in design["fiducials"])
    assert design["sha256"] == hashlib.sha256(default_phantom_spec_path().read_bytes()).hexdigest()
    capabilities = plain_service.ok("GET", "/capabilities")
    assert capabilities["phantom_design"] == {
        "id": design["id"],
        "revision": design["revision"],
        "sha256": design["sha256"],
    }


def test_a_pair_that_names_a_design_fiducial_gets_the_design_position(
    plain_service, project, design
):
    stored = plain_service.ok("GET", f"/projects/{project}/fiducials")["pairs"]
    by_id = {item["id"]: item for item in design["fiducials"]}
    assert len(stored) == 12
    for pair in stored:
        assert pair["phantom_fiducial_id"] == pair["id"]
        assert pair["phantom_point"]["frame"] == "phantom"
        assert pair["phantom_point"]["position_m"] == by_id[pair["id"]]["position_m"]
        assert pair["phantom_point"]["provenance"] == "phantom_design"
        assert pair["evaluation_only"] is (pair["id"] in EVALUATION_PAIRS)


@pytest.mark.failure_scenario
def test_a_pair_must_give_its_phantom_side_exactly_once(
    plain_service, project, annotated, imaging, expect_error
):
    revision, _ = stored_pairs(plain_service, project)
    body = imaging.pair_bodies(annotated["fiducials"][:1], volume_id="vol_t1")[0]
    explicit = {"frame": "phantom", "position_m": [0.01, 0.02, 0.03], "provenance": "manual"}
    url = f"/projects/{project}/fiducials"

    both = {**body, "phantom_point": explicit}
    error = expect_error(
        plain_service.put(url, json={"expected_revision": revision, "pairs": [both]}),
        422,
        "INVALID_INPUT",
    )
    assert error["affected"] == "body.pairs.0.phantom_point"

    neither = {key: value for key, value in body.items() if key != "phantom_fiducial_id"}
    expect_error(
        plain_service.put(url, json={"expected_revision": revision, "pairs": [neither]}),
        422,
        "INVALID_INPUT",
    )

    unknown = {**body, "phantom_fiducial_id": "F99"}
    error = expect_error(
        plain_service.put(url, json={"expected_revision": revision, "pairs": [unknown]}),
        404,
        "NOT_FOUND",
    )
    assert error["details"]["phantom_fiducial_id"] == "F99"
    assert stored_pairs(plain_service, project)[0] == revision


# --------------------------------------------------------------------------------------
# Refining a click
# --------------------------------------------------------------------------------------


@pytest.mark.gate
def test_a_click_near_a_marker_is_refined_to_the_marker(
    plain_service, project, annotated, measurements
):
    """Gate: clicks 2 mm off in different directions refine to one point at the annotation."""
    marker = annotated["fiducials"][4]
    before = plain_service.ok("GET", f"/projects/{project}")["generation"]
    refined = []
    elapsed = []
    for offset in ((0.0012, 0.0012, 0.0012), (-0.0016, 0.0009, -0.0011), (0.0, -0.002, 0.0006)):
        click = [value + shift for value, shift in zip(marker["position_m"], offset, strict=True)]
        started_ns = monotonic_ns()
        view = plain_service.ok(
            "POST",
            f"/projects/{project}/fiducials/localize",
            json={"volume_id": "vol_t1", "position_m": click, "id": "F05", "label": "Fiducial 5"},
        )
        elapsed.append(ns_to_s(monotonic_ns() - started_ns))
        found = view["localization"]
        assert found["point"]["id"] == "F05"
        assert found["point"]["frame"] == "image_reference"
        assert found["point"]["source_volume_id"] == "vol_t1"
        assert found["initial_position_m"] == pytest.approx(click, abs=1e-12)
        assert found["shift_m"] == pytest.approx(
            float(np.linalg.norm(np.subtract(found["point"]["position_m"], click))), abs=1e-9
        )
        assert found["converged"] is True
        assert found["contrast_to_noise"] > 5
        assert 0 < found["quality"] <= 1
        assert view["volume_revision"] == 1
        assert view["elapsed_s"] > 0
        refined.append(np.array(found["point"]["position_m"]))
    # The three answers agree with each other and with the annotation of the marker.
    spread_m = max(float(np.linalg.norm(point - refined[0])) for point in refined)
    off_annotation_m = float(np.linalg.norm(refined[0] - np.array(marker["position_m"])))
    assert spread_m < 0.0002
    assert off_annotation_m < 0.001
    measurements["fiducial refinement, request to response, worst of 3 (s)"] = round(
        max(elapsed), 4
    )
    # Nothing was stored.
    assert plain_service.ok("GET", f"/projects/{project}")["generation"] == before


@pytest.mark.failure_scenario
def test_refinement_fails_with_a_structured_error_when_there_is_no_marker(
    plain_service, project, annotated, expect_error
):
    url = f"/projects/{project}/fiducials/localize"
    marker = annotated["fiducials"][0]["position_m"]
    volume = plain_service.ok("GET", f"/projects/{project}/volumes/vol_t1")["volume"]
    affine = np.array(volume["affine_ras_m_from_voxel"])
    centre_index = [(size - 1) / 2.0 for size in volume["shape_ijk"]]
    # Away from every marker: one search radius beside the first corner voxel.
    plain = (affine @ np.array([8.0, 8.0, 8.0, 1.0]))[:3].tolist()

    error = expect_error(
        plain_service.post(url, json={"volume_id": "vol_t1", "position_m": plain}),
        422,
        "FIDUCIAL_NOT_FOUND",
    )
    assert error["affected"] == "point:click"
    assert error["details"]["radius_m"] == pytest.approx(0.006)
    assert error["recoverable"] is True

    outside = (affine @ np.array([-40.0, centre_index[1], centre_index[2], 1.0]))[:3].tolist()
    expect_error(
        plain_service.post(url, json={"volume_id": "vol_t1", "position_m": outside}),
        422,
        "INVALID_INPUT",
    )
    expect_error(
        plain_service.post(
            url, json={"volume_id": "vol_t1", "position_m": marker, "frame": "phantom"}
        ),
        422,
        "FRAME_MISMATCH",
    )
    expect_error(
        plain_service.post(url, json={"volume_id": "vol_absent", "position_m": marker}),
        404,
        "NOT_FOUND",
    )
    expect_error(
        plain_service.post(
            url, json={"volume_id": "vol_t1", "position_m": marker, "radius_m": -0.001}
        ),
        422,
        "INVALID_INPUT",
    )
    # A marker that is bright is not found when a dark one is asked for.
    expect_error(
        plain_service.post(
            url, json={"volume_id": "vol_t1", "position_m": marker, "polarity": "dark"}
        ),
        422,
        "FIDUCIAL_NOT_FOUND",
    )


# --------------------------------------------------------------------------------------
# Point registration
# --------------------------------------------------------------------------------------


@pytest.mark.gate
def test_a_point_registration_stores_a_versioned_transform_with_its_evidence(
    plain_service, project, registration_job, design, annotated
):
    """Gate: the fit uses the nine fitted pairs; the result records inputs, residuals, lineage."""
    assert registration_job["kind"] == "point_registration"
    assert registration_job["input_revisions"] == {
        "fiducials": 1,
        "volume:vol_t1": 1,
        "targets": TARGET_COUNT,
    }
    assert registration_job["output_ids"]["registration"] == "preg_main"
    view = detail(plain_service, project, "preg_main")
    result = view["registration"]

    assert result["status"] == "valid"
    assert result["version"] == 1
    assert view["usable"] is True
    assert view["stale"] is False
    assert view["invalidation"] is None
    assert result["image_frame"] == "image_reference"
    # The fit depends on the pairs and the image; the targets were only measured against.
    assert result["input_revisions"] == {"fiducials": 1, "volume:vol_t1": 1}
    assert result["job_id"] == registration_job["id"]
    assert result["parameters"]["method"] == "weighted_least_squares"

    fitted = [item["pair_id"] for item in result["residuals"] if item["used_in_fit"]]
    assert fitted == [f"F{n:02d}" for n in range(1, 10)]
    assert result["inlier_ids"] == fitted
    assert result["outlier_ids"] == []
    held_out = [item["pair_id"] for item in result["residuals"] if not item["used_in_fit"]]
    assert held_out == EVALUATION_PAIRS

    transform = view["T_phantom_from_image"]
    assert transform["id"] == "preg_main.T_phantom_from_image"
    assert transform["parent_frame"] == "phantom"
    assert transform["child_frame"] == "image_reference"
    assert transform["valid"] is True
    rotation = np.array(transform["matrix"])[:3, :3]
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-12)

    # The reported residual is the residual: recompute it from the stored pairs.
    pairs = plain_service.ok("GET", f"/projects/{project}/fiducials")["pairs"]
    distances = {
        pair["id"]: float(
            np.linalg.norm(
                transformed(transform["matrix"], pair["image_point"]["position_m"])
                - np.array(pair["phantom_point"]["position_m"])
            )
        )
        for pair in pairs
    }
    for item in result["residuals"]:
        assert item["residual_m"] == pytest.approx(distances[item["pair_id"]], abs=1e-12)
    fre = float(np.sqrt(np.mean([distances[pair_id] ** 2 for pair_id in fitted])))
    assert result["fre_rms_m"] == pytest.approx(fre, abs=1e-12)
    assert 0 < result["fre_rms_m"] < 0.001

    lineage = plain_service.ok(
        "GET", f"/projects/{project}/lineage", params={"key": "point_registration:preg_main"}
    )
    assert lineage["job_id"] == registration_job["id"]
    assert lineage["inputs_changed"] is False
    used = {item["key"]: item["used_revision"] for item in lineage["inputs"]}
    assert used == registration_job["input_revisions"]
    assert lineage["valid"] is True
    assert lineage["artifact_ids"] == [registration_job["output_ids"]["measurements"]]
    assert view["phantom_design"] == {
        "id": design["id"],
        "revision": design["revision"],
        "sha256": design["sha256"],
    }
    assert view["elapsed_s"] > 0


@pytest.mark.gate
def test_independent_error_is_measured_only_at_points_that_took_no_part_in_the_fit(
    plain_service, project, registration_job, design, annotated, imaging
):
    """Gate: held-out pairs and design targets give the error; it matches a recomputation."""
    view = detail(plain_service, project, "preg_main")
    assert view["evaluation_pair_ids"] == EVALUATION_PAIRS
    target_ids = [item["id"] for item in annotated["targets"][:TARGET_COUNT]]
    assert view["evaluation_target_ids"] == target_ids
    error = view["independent_error"]
    assert error["count"] == len(EVALUATION_PAIRS) + TARGET_COUNT
    assert view["independent_error_absent_reason"] is None

    matrix = view["T_phantom_from_image"]["matrix"]
    design_fiducials = {item["id"]: item["position_m"] for item in design["fiducials"]}
    design_targets = {item["id"]: item["position_m"] for item in design["targets"]}
    annotated_fiducials = {item["id"]: item["position_m"] for item in annotated["fiducials"]}
    annotated_targets = {item["id"]: item["position_m"] for item in annotated["targets"]}
    distances = [
        float(np.linalg.norm(transformed(matrix, annotated_fiducials[i]) - design_fiducials[i]))
        for i in EVALUATION_PAIRS
    ] + [
        float(np.linalg.norm(transformed(matrix, annotated_targets[i]) - design_targets[i]))
        for i in target_ids
    ]
    assert error["rms_m"] == pytest.approx(float(np.sqrt(np.mean(np.square(distances)))), abs=1e-12)
    assert error["max_m"] == pytest.approx(max(distances), abs=1e-12)
    assert error["median_m"] == pytest.approx(float(np.median(distances)), abs=1e-12)
    # Sub-millimetre annotation noise gives sub-2 mm error at independent points.
    assert 0 < error["rms_m"] < 0.002

    events = [
        event.payload["summary"]
        for event in imaging.job_events(plain_service, project, registration_job["id"])
        if event.type == "job.summary"
    ]
    assert len(events) == 1
    summary = events[0]
    assert summary["status"] == "valid"
    assert summary["usable"] is True
    assert summary["error"] is None
    assert summary["fitted_pair_count"] == 9
    assert summary["independent_error"]["count"] == error["count"]
    assert summary["independent_error"]["rms_m"] == pytest.approx(error["rms_m"])


def test_bootstrap_dispersion_is_reported_for_the_targets(
    plain_service, project, registration_job, annotated
):
    result = detail(plain_service, project, "preg_main")["registration"]
    bootstrap = result["bootstrap"]
    assert bootstrap["samples_requested"] == 300
    assert 0 < bootstrap["samples_used"] <= 300
    assert [item["target_id"] for item in bootstrap["targets"]] == [
        item["id"] for item in annotated["targets"][:TARGET_COUNT]
    ]
    for target in bootstrap["targets"]:
        assert 0 < target["p95_radius_m"] < 0.003
    rows = plain_service.ok("GET", f"/projects/{project}/registrations")["point_registrations"]
    row = next(item for item in rows if item["id"] == "preg_main")
    assert row["bootstrap_max_p95_radius_m"] == pytest.approx(
        max(item["p95_radius_m"] for item in bootstrap["targets"])
    )
    assert row["fitted_pair_count"] == 9
    assert row["independent_error"]["count"] == 9
    assert row["usable"] is True
    assert row["elapsed_s"] > 0


def test_running_the_job_again_stores_a_new_version_with_the_same_numbers(
    plain_service, project, registration_job, imaging
):
    before = detail(plain_service, project, "preg_main")
    rerun = plain_service.ok("POST", f"/jobs/{registration_job['id']}/rerun", status=202)
    finished = plain_service.wait_for_job(rerun["id"], imaging.finished_states)
    assert finished["state"] == "SUCCEEDED", finished
    assert finished["rerun_of_job_id"] == registration_job["id"]
    assert finished["parameters"] == registration_job["parameters"]
    assert finished["input_revisions"] == registration_job["input_revisions"]
    after = detail(plain_service, project, "preg_main")
    assert after["registration"]["version"] == before["registration"]["version"] + 1
    assert after["registration"]["job_id"] == rerun["id"]
    assert after["T_phantom_from_image"]["matrix"] == before["T_phantom_from_image"]["matrix"]
    assert after["T_phantom_from_image"]["version"] == before["T_phantom_from_image"]["version"] + 1
    assert after["registration"]["fre_rms_m"] == before["registration"]["fre_rms_m"]
    assert after["registration"]["bootstrap"] == before["registration"]["bootstrap"]
    assert after["independent_error"]["registration_version"] == 2
    assert {**after["independent_error"], "registration_version": 1} == before["independent_error"]


def test_an_excluded_pair_is_left_out_of_the_fit_and_of_the_evaluation(
    plain_service, phantom_data, imaging
):
    project_id = new_project(plain_service, phantom_data, imaging, "Excluded")

    def exclude(bodies):
        bodies[2]["included"] = False
        bodies[5]["image_point"]["included"] = False

    replace_pairs(plain_service, project_id, exclude)
    job = register(plain_service, imaging, project_id, registration_id="preg_x")
    assert job["state"] == "SUCCEEDED", job
    view = detail(plain_service, project_id, "preg_x")
    fitted = [item["pair_id"] for item in view["registration"]["residuals"] if item["used_in_fit"]]
    assert fitted == ["F01", "F02", "F04", "F05", "F07", "F08", "F09"]
    assert view["registration"]["status"] == "valid"
    # An excluded pair is not an evaluation point either: only the marked ones are.
    assert view["evaluation_pair_ids"] == EVALUATION_PAIRS

    # An evaluation pair that is itself excluded is not used for the error.
    def exclude_evaluation(bodies):
        bodies[10]["included"] = False

    replace_pairs(plain_service, project_id, exclude_evaluation)
    job = register(plain_service, imaging, project_id, registration_id="preg_x")
    assert job["state"] == "SUCCEEDED", job
    view = detail(plain_service, project_id, "preg_x")
    assert view["evaluation_pair_ids"] == ["F10", "F12"]
    assert view["registration"]["version"] == 2


@pytest.mark.gate
@pytest.mark.failure_scenario
def test_a_registration_that_fails_its_quality_check_is_stored_as_failed_not_as_valid(
    plain_service, phantom_data, imaging
):
    """Gate: one misplaced fiducial: least squares is stored as excessive_residual, unusable."""
    project_id = new_project(plain_service, phantom_data, imaging, "Outlier")

    def misplace(bodies):
        position = bodies[3]["image_point"]["position_m"]
        bodies[3]["image_point"]["position_m"] = [
            position[0] + 0.011,
            position[1] - 0.009,
            position[2] + 0.013,
        ]

    replace_pairs(plain_service, project_id, misplace)

    job = register(plain_service, imaging, project_id, registration_id="preg_ls")
    assert job["state"] == "SUCCEEDED", job
    view = detail(plain_service, project_id, "preg_ls")
    assert view["registration"]["status"] == "excessive_residual"
    assert view["error_code"] == "REGISTRATION_QUALITY_FAILED"
    assert view["registration"]["status_detail"]
    assert view["usable"] is False
    assert view["registration"]["fre_rms_m"] > 0.002
    # The transform exists for inspection and says of itself that it must not be used.
    assert view["T_phantom_from_image"]["valid"] is False
    assert view["T_phantom_from_image"]["invalid_reason"]
    summary = next(
        event.payload["summary"]
        for event in imaging.job_events(plain_service, project_id, job["id"])
        if event.type == "job.summary"
    )
    assert summary["status"] == "excessive_residual"
    assert summary["usable"] is False
    assert summary["error"]["code"] == "REGISTRATION_QUALITY_FAILED"
    assert summary["error"]["action"]

    # The robust method finds the misplaced pair and fits the rest.
    job = register(
        plain_service,
        imaging,
        project_id,
        registration_id="preg_robust",
        method="ransac_weighted_refinement",
        ransac_seed=5,
    )
    assert job["state"] == "SUCCEEDED", job
    robust = detail(plain_service, project_id, "preg_robust")
    assert robust["registration"]["status"] == "valid"
    assert robust["registration"]["outlier_ids"] == ["F04"]
    assert robust["registration"]["inlier_ids"] == [
        "F01", "F02", "F03", "F05", "F06", "F07", "F08", "F09"
    ]  # fmt: skip
    assert robust["registration"]["fre_rms_m"] < 0.001
    assert robust["usable"] is True
    assert robust["T_phantom_from_image"]["valid"] is True
    assert robust["independent_error"]["rms_m"] < 0.002

    rows = {
        row["id"]: row
        for row in plain_service.ok("GET", f"/projects/{project_id}/registrations")[
            "point_registrations"
        ]
    }
    assert rows["preg_ls"]["status"] == "excessive_residual"
    assert rows["preg_ls"]["usable"] is False
    assert rows["preg_ls"]["error_code"] == "REGISTRATION_QUALITY_FAILED"
    assert rows["preg_robust"]["usable"] is True
    assert rows["preg_robust"]["error_code"] is None
    assert rows["preg_robust"]["method"] == "ransac_weighted_refinement"
    assert rows["preg_robust"]["outlier_count"] == 1
    assert rows["preg_robust"]["fre_rms_m"] < rows["preg_ls"]["fre_rms_m"]


@pytest.mark.failure_scenario
def test_too_few_pairs_store_a_result_without_a_transform_and_drop_the_older_one(
    plain_service, phantom_data, imaging
):
    project_id = new_project(plain_service, phantom_data, imaging, "Too few")
    first = register(plain_service, imaging, project_id, registration_id="preg_n")
    assert first["state"] == "SUCCEEDED", first
    assert detail(plain_service, project_id, "preg_n")["T_phantom_from_image"]["valid"] is True

    def keep_three(bodies):
        for body in bodies[3:9]:
            body["included"] = False

    replace_pairs(plain_service, project_id, keep_three)
    second = register(plain_service, imaging, project_id, registration_id="preg_n")
    assert second["state"] == "SUCCEEDED", second
    assert "T_phantom_from_image" not in second["output_ids"]
    view = detail(plain_service, project_id, "preg_n")
    assert view["registration"]["status"] == "insufficient_data"
    assert view["error_code"] == "INSUFFICIENT_FIDUCIALS"
    assert view["registration"]["version"] == 2
    assert view["registration"]["T_phantom_from_image_id"] is None
    assert view["T_phantom_from_image"] is None
    assert view["usable"] is False
    assert view["independent_error"] is None
    assert "no transform" in view["independent_error_absent_reason"]
    # The transform of version 1 is gone: nothing valid is left behind under this id.
    manifest = plain_service.ok("GET", f"/projects/{project_id}")["manifest"]
    assert "preg_n.T_phantom_from_image" not in manifest["transforms"]


@pytest.mark.failure_scenario
def test_requests_that_cannot_describe_a_registration_are_refused(
    plain_service, project, expect_error
):
    url = f"/projects/{project}/registrations/points"
    error = expect_error(
        plain_service.post(url, json={"expected_fiducials_revision": 99}), 409, "REVISION_CONFLICT"
    )
    assert error["affected"] == "fiducials"
    expect_error(plain_service.post(url, json={"image_frame": "phantom"}), 422, "FRAME_MISMATCH")
    expect_error(plain_service.post(url, json={"min_pairs": 2}), 422, "INVALID_INPUT")
    expect_error(plain_service.post(url, json={"method": "guess"}), 422, "INVALID_INPUT")
    expect_error(
        plain_service.post(url, json={"additional": {"no_such_setting": 1}}), 422, "INVALID_INPUT"
    )
    expect_error(
        plain_service.post("/projects/prj_absent/registrations/points", json={}), 404, "NOT_FOUND"
    )
    expect_error(
        plain_service.get(f"/projects/{project}/registrations/points/preg_absent"), 404, "NOT_FOUND"
    )
    empty = plain_service.ok("POST", "/projects", status=201, json={"name": "Empty"})["id"]
    expect_error(
        plain_service.post(f"/projects/{empty}/registrations/points", json={}),
        422,
        "INSUFFICIENT_FIDUCIALS",
    )


# --------------------------------------------------------------------------------------
# Invalidation
# --------------------------------------------------------------------------------------


@pytest.mark.gate
def test_placing_a_target_after_registering_keeps_the_registration_in_use(
    plain_service, phantom_data, imaging
):
    """Gate: register first, choose a target afterwards. The transform does not depend on it.

    The request uses the defaults, which measure the project's targets, plus a bootstrap over
    them. Both record the target revision with the measurement and not with the transform.
    """
    project_id = new_project(plain_service, phantom_data, imaging, "Target afterwards")
    job = register(
        plain_service, imaging, project_id, registration_id="preg_t", bootstrap_samples=50
    )
    assert job["state"] == "SUCCEEDED", job
    assert "targets" in job["input_revisions"]

    plain_service.ok(
        "POST",
        f"/projects/{project_id}/targets",
        status=201,
        json={
            "id": "chosen-later",
            "label": "Chosen later",
            "frame": "image_reference",
            "position_m": [0.0, 0.0, 0.0],
            "source_volume_id": "vol_t1",
        },
    )
    view = detail(plain_service, project_id, "preg_t")
    assert view["stale"] is False
    assert view["usable"] is True
    navigation = plain_service.ok(
        "GET", f"/projects/{project_id}/navigation", params={"target_id": "chosen-later"}
    )
    codes = {reason["code"] for reason in navigation["reasons"]}
    assert "REGISTRATION_QUALITY_FAILED" not in codes, navigation["reasons"]
    # The measurement still says which targets it saw: its lineage has moved on.
    lineage = plain_service.ok(
        "GET", f"/projects/{project_id}/lineage", params={"key": "point_registration:preg_t"}
    )
    assert lineage["inputs_changed"] is True
    assert lineage["valid"] is True


@pytest.mark.gate
def test_editing_the_fiducials_marks_the_registration_invalid_until_it_is_run_again(
    plain_service, phantom_data, imaging, shared_services
):
    """Gate: a fiducial edit makes the registration and its transform stale, with the reason."""
    project_id = new_project(plain_service, phantom_data, imaging, "Invalidate")
    first = register(plain_service, imaging, project_id, registration_id="preg_i")
    assert first["state"] == "SUCCEEDED", first
    latest = plain_service.ok("GET", f"/projects/{project_id}")["latest_event_sequence"]
    stream = shared_services.track(plain_service.stream(project_id, last_event_id=latest))

    def nudge(bodies):
        bodies[0]["image_point"]["position_m"][0] += 0.0004

    revision = replace_pairs(plain_service, project_id, nudge)
    assert revision == 2
    view = detail(plain_service, project_id, "preg_i")
    assert view["stale"] is True
    assert view["usable"] is False
    assert view["registration"]["status"] == "valid"  # what the fit found is not rewritten
    assert view["invalidation"]["caused_by"] == "fiducial_pair:F01"
    assert "fiducials" in view["invalidation"]["reason"]
    assert view["T_phantom_from_image"]["valid"] is False
    assert "point_registration:preg_i" in view["T_phantom_from_image"]["invalid_reason"]

    announced = stream.wait_for(
        lambda event: event.type == "results.invalidated", what="the invalidation event"
    )
    keys = {item["key"] for item in announced.payload["items"]}
    assert keys == {"point_registration:preg_i", "transform:preg_i.T_phantom_from_image"}
    status = plain_service.ok("GET", f"/projects/{project_id}")["status"]
    assert set(status["invalid_objects"]) == keys
    lineage = plain_service.ok(
        "GET", f"/projects/{project_id}/lineage", params={"key": "point_registration:preg_i"}
    )
    assert lineage["inputs_changed"] is True
    assert lineage["valid"] is False

    # The old job cannot be repeated against inputs that no longer exist...
    refused = plain_service.post(f"/jobs/{first['id']}/rerun")
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "REVISION_CONFLICT"
    # ...and running it against the current inputs stores a new, valid version.
    rerun = plain_service.ok(
        "POST", f"/jobs/{first['id']}/rerun", status=202, json={"use_current_inputs": True}
    )
    finished = plain_service.wait_for_job(rerun["id"], imaging.finished_states)
    assert finished["state"] == "SUCCEEDED", finished
    assert finished["input_revisions"]["fiducials"] == 2
    after = detail(plain_service, project_id, "preg_i")
    assert after["registration"]["version"] == 2
    assert after["registration"]["input_revisions"]["fiducials"] == 2
    assert after["stale"] is False
    assert after["usable"] is True
    assert after["T_phantom_from_image"]["valid"] is True
    assert plain_service.ok("GET", f"/projects/{project_id}")["status"]["invalid_objects"] == []


def test_replacing_the_volume_marks_the_registration_invalid(plain_service, phantom_data, imaging):
    project_id = new_project(plain_service, phantom_data, imaging, "Volume replaced")
    first = register(plain_service, imaging, project_id, registration_id="preg_v")
    assert first["state"] == "SUCCEEDED", first
    job = imaging.import_volume(
        plain_service,
        project_id,
        phantom_data.nifti(imaging.fixed_name),
        role="fixed",
        volume_id="vol_t1",
        expected_revision=1,
    )
    assert job["state"] == "SUCCEEDED", job
    view = detail(plain_service, project_id, "preg_v")
    assert view["stale"] is True
    assert view["invalidation"]["caused_by"] == "volume:vol_t1"
    assert view["T_phantom_from_image"]["valid"] is False


@pytest.mark.failure_scenario
def test_a_registration_whose_inputs_change_while_it_is_queued_stores_nothing(
    plain_service, phantom_data, imaging
):
    """Fiducials edited between the request and the worker's start: the job fails cleanly."""
    project_id = new_project(plain_service, phantom_data, imaging, "Raced")
    url = f"/projects/{project_id}/registrations/points"
    # The service runs two workers. Two registrations occupy them while their processes
    # start, so the third waits in the queue and the edit lands before it begins.
    busy = [
        plain_service.ok("POST", url, status=202, json={"registration_id": name})
        for name in ("preg_busy1", "preg_busy2")
    ]
    queued = plain_service.ok("POST", url, status=202, json={"registration_id": "preg_late"})
    assert plain_service.job(queued["id"])["state"] == "QUEUED"

    def nudge(bodies):
        bodies[1]["image_point"]["position_m"][2] -= 0.0003

    replace_pairs(plain_service, project_id, nudge)
    finished = plain_service.wait_for_job(queued["id"], imaging.finished_states, timeout_s=180)
    assert finished["state"] == "FAILED"
    assert finished["error"]["code"] == "REVISION_CONFLICT"
    assert finished["error"]["affected"] == "fiducials"
    for job in busy:
        ended = plain_service.wait_for_job(job["id"], imaging.finished_states, timeout_s=180)
        # They were requested before the edit and finish after it: their results are
        # refused too, when they start or when they try to store.
        assert ended["state"] == "FAILED"
        assert ended["error"]["code"] == "REVISION_CONFLICT"
    listing = plain_service.ok("GET", f"/projects/{project_id}/registrations")
    assert listing["point_registrations"] == []
    manifest = plain_service.ok("GET", f"/projects/{project_id}")["manifest"]
    assert manifest["transforms"] == {}
