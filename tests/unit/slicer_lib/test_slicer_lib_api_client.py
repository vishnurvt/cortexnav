"""The module's HTTP client against the real service process, and against dead addresses."""

from __future__ import annotations

import http.server
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from MRIRobotWorkbenchLib.api_client import (
    CODE_INVALID_SERVICE_URL,
    CODE_REQUEST_ABORTED,
    CODE_SERVICE_BAD_ANSWER,
    CODE_SERVICE_NO_ANSWER,
    CODE_SERVICE_UNREACHABLE,
    ApiClient,
    ApiError,
    error_from_response,
)
from MRIRobotWorkbenchLib.clock import monotonic_ns, seconds_between

IMAGE_POINT_M = (0.0125, -0.0310, 0.0480)


@pytest.fixture(scope="module")
def client(service: Any) -> ApiClient:
    return ApiClient(service.url)


def _target(label: str, position_m: tuple[float, float, float], **extra: Any) -> dict[str, Any]:
    return {
        "label": label,
        "frame": "image_reference",
        "position_m": list(position_m),
        "source_volume_id": "phantom_t1",
        **extra,
    }


def _pair(pair_id: str, image_m: tuple[float, float, float], **extra: Any) -> dict[str, Any]:
    return {
        "id": pair_id,
        "label": f"Fiducial {pair_id}",
        "image_point": {
            "frame": "image_reference",
            "position_m": list(image_m),
            "provenance": "slicer_markup",
            "source_volume_id": "phantom_t1",
        },
        "phantom_point": {
            "frame": "phantom",
            "position_m": [0.061, -0.012, 0.047],
            "provenance": "phantom_design",
        },
        **extra,
    }


# Health and capabilities -------------------------------------------------------------------------


def test_health_keeps_service_liveness_apart_from_robot_readiness(client: ApiClient) -> None:
    health = client.health()
    assert health["status"] == "ok"
    assert health["database"]["ok"] is True
    # No robot bridge runs in this test: the service is healthy all the same.
    assert health["robot"]["bridge_reachable"] is False
    assert health["robot"]["ready"] is None
    assert health["robot"]["problem"]


def test_capabilities_and_route_description(client: ApiClient) -> None:
    capabilities = client.capabilities()
    assert capabilities["length_unit"] == "metre"
    kinds = {item["kind"]: item["available"] for item in capabilities["job_kinds"]}
    assert kinds["report"] is True  # the integration tests' handler
    assert "point_registration" in kinds
    paths = client.openapi()["paths"]
    assert "/projects/{project_id}/targets" in paths


# Projects ----------------------------------------------------------------------------------------


def test_create_read_save_and_check_a_project(client: ApiClient) -> None:
    created = client.create_project("Client study", "prj_client")
    assert created["id"] == "prj_client"
    assert created["manifest"]["name"] == "Client study"
    assert Path(created["path"]).is_dir()
    assert any(item["id"] == "prj_client" for item in client.list_projects()["projects"])
    without = client.get_project("prj_client", include_manifest=False)
    assert without["manifest"] is None
    report = client.save_project("prj_client")
    assert report["project_id"] == "prj_client"
    assert len(report["manifest_sha256"]) == 64
    integrity = client.check_integrity("prj_client", "presence")
    assert integrity["mode"] == "presence"
    assert integrity["issues"] == []


def test_an_existing_project_directory_is_opened(client: ApiClient, phantom_project: str) -> None:
    detail = client.get_project(phantom_project)
    assert sorted(detail["manifest"]["volumes"]) == ["phantom_t1", "phantom_t2"]
    assert detail["status"]["integrity_ok"] is True
    reopened = client.open_project(detail["path"], verify="presence")
    assert reopened["id"] == phantom_project


def test_a_path_outside_the_data_roots_is_refused_with_the_service_error(
    client: ApiClient, tmp_path: Path
) -> None:
    with pytest.raises(ApiError) as caught:
        client.open_project(str(tmp_path / "elsewhere"))
    error = caught.value
    assert (error.code, error.http_status, error.origin) == ("PATH_NOT_ALLOWED", 403, "service")
    assert error.message
    assert error.action
    assert error.trace_id
    assert not error.is_transport


# Targets and fiducials ---------------------------------------------------------------------------


def test_targets_are_created_replaced_and_deleted_at_known_revisions(
    client: ApiClient, phantom_project: str
) -> None:
    created = client.create_target(phantom_project, _target("Entry A", IMAGE_POINT_M, id="T-a"))
    assert created["target"]["revision"] == 1
    assert created["target"]["position_m"] == pytest.approx(IMAGE_POINT_M)
    moved = client.update_target(
        phantom_project, "T-a", _target("Entry A", (0.0135, -0.0290, 0.0475)), expected_revision=1
    )
    assert moved["target"]["revision"] == 2
    listed = client.list_targets(phantom_project)
    assert [item["id"] for item in listed["targets"]] == ["T-a"]
    assert listed["targets"][0]["position_m"] == pytest.approx((0.0135, -0.0290, 0.0475))
    deleted = client.delete_target(phantom_project, "T-a", expected_revision=2)
    assert deleted["deleted_id"] == "T-a"
    assert client.list_targets(phantom_project)["targets"] == []


def test_a_stale_target_edit_is_a_conflict_and_writes_nothing(
    client: ApiClient, phantom_project: str
) -> None:
    client.create_target(phantom_project, _target("Entry B", IMAGE_POINT_M, id="T-b"))
    client.update_target(
        phantom_project, "T-b", _target("Entry B", (0.02, -0.03, 0.04)), expected_revision=1
    )
    with pytest.raises(ApiError) as caught:
        client.update_target(
            phantom_project, "T-b", _target("Stale", (0.09, 0.09, 0.09)), expected_revision=1
        )
    error = caught.value
    assert error.is_conflict
    assert error.http_status == 409
    assert error.affected == "target:T-b"
    assert error.details == {"expected_revision": 1, "current_revision": 2}
    assert error.recoverable is True
    stored = client.list_targets(phantom_project)["targets"][0]
    assert stored["label"] == "Entry B"
    assert stored["position_m"] == pytest.approx((0.02, -0.03, 0.04))
    client.delete_target(phantom_project, "T-b", expected_revision=2)


def test_fiducials_are_replaced_as_a_set_and_a_stale_set_is_a_conflict(
    client: ApiClient, phantom_project: str
) -> None:
    before = client.get_fiducials(phantom_project)["collection_revision"]
    pairs = [_pair("F1", (0.0865, -0.11225, -0.04)), _pair("F2", (0.0815, -0.19525, -0.008))]
    stored = client.replace_fiducials(phantom_project, pairs, expected_revision=before)
    assert [pair["id"] for pair in stored["pairs"]] == ["F1", "F2"]
    assert stored["collection_revision"] > before
    excluded = [pairs[0], {**pairs[1], "included": False, "measurement": {"use": "evaluation"}}]
    again = client.replace_fiducials(
        phantom_project, excluded, expected_revision=stored["collection_revision"]
    )
    assert again["pairs"][1]["included"] is False
    assert again["pairs"][1]["measurement"] == {"use": "evaluation"}
    with pytest.raises(ApiError) as caught:
        client.replace_fiducials(phantom_project, [], expected_revision=before)
    assert caught.value.is_conflict
    assert len(client.get_fiducials(phantom_project)["pairs"]) == 2
    client.replace_fiducials(phantom_project, [], expected_revision=again["collection_revision"])


# Error mapping -----------------------------------------------------------------------------------


def test_an_unknown_object_is_not_a_missing_route(client: ApiClient) -> None:
    with pytest.raises(ApiError) as caught:
        client.get_project("prj_never_created")
    assert caught.value.code == "NOT_FOUND"
    assert caught.value.http_status == 404
    assert not caught.value.is_route_missing


def test_a_route_the_service_does_not_have_is_recognised(client: ApiClient) -> None:
    with pytest.raises(ApiError) as caught:
        client.request("POST", "/projects/prj_client/no-such-feature", body={})
    assert caught.value.is_route_missing
    assert caught.value.origin == "service"
    assert "no route" in caught.value.message
    with pytest.raises(ApiError) as wrong_method:
        client.request("DELETE", "/health")
    assert wrong_method.value.http_status == 405
    assert wrong_method.value.is_route_missing


def test_an_invalid_body_names_the_field(client: ApiClient, phantom_project: str) -> None:
    with pytest.raises(ApiError) as caught:
        client.create_target(phantom_project, {"label": "No position", "frame": "image_reference"})
    error = caught.value
    assert (error.code, error.http_status) == ("INVALID_INPUT", 422)
    assert error.affected.startswith("body")


def test_an_envelope_keeps_every_field_and_a_foreign_answer_is_named() -> None:
    body = (
        b'{"error": {"code": "TRACKING_STALE", "message": "The last frame is 0.4 s old.", '
        b'"affected": "tracking", "recoverable": true, "action": "Wait for a new frame.", '
        b'"details": {"age_s": 0.4}, "trace_id": "abc123"}}'
    )
    error = error_from_response(409, body)
    assert error.to_dict() == {
        "code": "TRACKING_STALE",
        "message": "The last frame is 0.4 s old.",
        "affected": "tracking",
        "recoverable": True,
        "action": "Wait for a new frame.",
        "details": {"age_s": 0.4},
        "trace_id": "abc123",
        "http_status": 409,
        "origin": "service",
        "request_sent": True,
    }
    foreign = error_from_response(502, b"<html>Bad gateway</html>", "t1")
    assert foreign.code == CODE_SERVICE_BAD_ANSWER
    assert foreign.origin == "client"
    assert foreign.is_transport
    assert foreign.trace_id == "t1"
    assert error_from_response(500, b'{"error": "text"}').code == CODE_SERVICE_BAD_ANSWER


# Jobs and artifacts ------------------------------------------------------------------------------


def _wait_for_state(client: ApiClient, job_id: str, states: tuple[str, ...]) -> dict[str, Any]:
    deadline = monotonic_ns() + 60 * 10**9
    while monotonic_ns() < deadline:
        job = client.get_job(job_id)
        if job["state"] in states:
            return job
        threading.Event().wait(0.05)
    raise AssertionError(f"job {job_id} did not reach {states}")


def test_a_job_is_followed_and_its_artifacts_are_downloaded(
    client: ApiClient, service: Any
) -> None:
    client.create_project("Job study", "prj_jobs")
    submitted = service.submit_job(
        "prj_jobs", {"scenario": "compute", "steps": 2, "step_s": 0.05, "payload_bytes": 2048}
    )
    done = _wait_for_state(client, submitted["id"], ("SUCCEEDED", "FAILED"))
    assert done["state"] == "SUCCEEDED"
    assert done["progress"] == 1.0
    assert submitted["id"] in [job["id"] for job in client.list_jobs("prj_jobs")["jobs"]]
    history = [item["to_state"] for item in client.job_transitions(done["id"])["transitions"]]
    assert history == ["QUEUED", "RUNNING", "SUCCEEDED"]
    views = {
        item["artifact"]["id"]: item for item in client.list_artifacts("prj_jobs")["artifacts"]
    }
    assert set(done["artifact_ids"]) == set(views)
    for artifact_id in done["artifact_ids"]:
        view = client.get_artifact("prj_jobs", artifact_id)
        assert view["available"] is True
        assert client.download_artifact("prj_jobs", artifact_id) == Path(view["path"]).read_bytes()
    with pytest.raises(ApiError) as caught:
        client.cancel_job(done["id"])
    assert (caught.value.code, caught.value.http_status) == ("INVALID_STATE", 409)


def test_a_running_job_is_cancelled_and_a_finished_one_run_again(
    client: ApiClient, service: Any
) -> None:
    client.create_project("Cancel study", "prj_cancel")
    submitted = service.submit_job(
        "prj_cancel", {"scenario": "compute", "steps": 400, "step_s": 0.05}
    )
    _wait_for_state(client, submitted["id"], ("RUNNING",))
    requested = client.cancel_job(submitted["id"])
    assert requested["state"] in ("CANCEL_REQUESTED", "CANCELLED")
    cancelled = _wait_for_state(client, submitted["id"], ("CANCELLED",))
    assert cancelled["artifact_ids"] == []
    assert client.cancel_job(submitted["id"])["state"] == "CANCELLED"  # repeating is harmless
    again = client.rerun_job(submitted["id"])
    assert again["rerun_of_job_id"] == submitted["id"]
    assert again["id"] != submitted["id"]
    client.cancel_job(again["id"])
    _wait_for_state(client, again["id"], ("CANCELLED",))


# Addresses that are not the service --------------------------------------------------------------


def test_a_closed_port_fails_fast_and_says_the_request_was_never_sent(closed_port: int) -> None:
    client = ApiClient(f"http://127.0.0.1:{closed_port}", connect_timeout_s=1.0, timeout_s=5.0)
    started = monotonic_ns()
    with pytest.raises(ApiError) as caught:
        client.create_project("Never stored")
    elapsed_s = seconds_between(started, monotonic_ns())
    error = caught.value
    assert error.code == CODE_SERVICE_UNREACHABLE
    assert error.origin == "client"
    assert error.is_transport
    assert error.request_sent is False
    assert error.recoverable is True
    assert "connection refused" in error.message
    assert "Reconnect" in error.action
    assert elapsed_s < 1.0


def test_a_server_that_never_answers_times_out(silent_server: Any) -> None:
    client = ApiClient(silent_server.url, connect_timeout_s=0.5, timeout_s=0.5)
    started = monotonic_ns()
    with pytest.raises(ApiError) as caught:
        client.health()
    elapsed_s = seconds_between(started, monotonic_ns())
    assert caught.value.code == CODE_SERVICE_NO_ANSWER
    assert "no answer within 0.5 s" in caught.value.message
    assert 0.4 < elapsed_s < 3.0


def test_a_request_that_changes_something_is_never_repeated(silent_server: Any) -> None:
    client = ApiClient(silent_server.url, connect_timeout_s=0.5, timeout_s=0.3, get_retries=2)
    with pytest.raises(ApiError) as caught:
        client.create_project("Sent once")
    assert caught.value.code == CODE_SERVICE_NO_ANSWER
    assert caught.value.request_sent is True
    assert "may still have been received" in caught.value.message
    assert "not applied twice" in caught.value.action
    assert silent_server.accepted == 1


def test_a_read_is_repeated_after_a_transport_failure(silent_server: Any) -> None:
    client = ApiClient(silent_server.url, connect_timeout_s=0.5, timeout_s=0.2, get_retries=2)
    with pytest.raises(ApiError) as caught:
        client.list_projects()
    assert caught.value.code == CODE_SERVICE_NO_ANSWER
    assert silent_server.accepted == 3


def test_abort_ends_a_request_that_is_waiting(silent_server: Any) -> None:
    client = ApiClient(silent_server.url, connect_timeout_s=0.5, timeout_s=30.0, get_retries=0)
    caught: list[ApiError] = []

    def ask() -> None:
        try:
            client.list_projects()
        except ApiError as error:
            caught.append(error)

    thread = threading.Thread(target=ask)
    thread.start()
    deadline = monotonic_ns() + 5 * 10**9
    while silent_server.accepted == 0 and monotonic_ns() < deadline:
        threading.Event().wait(0.01)
    started = monotonic_ns()
    client.abort()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert seconds_between(started, monotonic_ns()) < 2.0
    assert caught[0].code == CODE_REQUEST_ABORTED
    with pytest.raises(ApiError) as refused:
        client.health()
    assert refused.value.code == CODE_REQUEST_ABORTED


@pytest.fixture
def other_program() -> Iterator[str]:
    """A real HTTP server that is not the CortexNav service (the standard library's own)."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    thread.join()


def test_another_program_on_the_port_is_not_taken_for_the_service(other_program: str) -> None:
    with pytest.raises(ApiError) as caught:
        ApiClient(other_program).health()
    error = caught.value
    assert error.code == CODE_SERVICE_BAD_ANSWER
    assert error.origin == "client"
    assert error.http_status == 501
    assert "not in the form of the CortexNav service" in error.message


@pytest.mark.parametrize(
    "address",
    [
        "https://127.0.0.1:8765",
        "http://192.0.2.10:8765",
        "http://example.org",
        "http://127.0.0.1:8765/api",
        "127.0.0.1:8765",
    ],
)
def test_only_a_loopback_http_address_is_accepted(address: str) -> None:
    with pytest.raises(ApiError) as caught:
        ApiClient(address)
    assert caught.value.code == CODE_INVALID_SERVICE_URL
    assert caught.value.request_sent is False
    assert "http://127.0.0.1:8765" in caught.value.action


def test_loopback_addresses_are_accepted() -> None:
    assert ApiClient("http://127.0.0.1:8765/").base_url == "http://127.0.0.1:8765"
    assert ApiClient("http://localhost:9000").base_url == "http://localhost:9000"
    assert ApiClient("http://[::1]:8765").base_url == "http://[::1]:8765"
