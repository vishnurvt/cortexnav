"""The service as ``python -m mri_robot_service`` starts it: liveness, description, binding."""

from __future__ import annotations

import json
import re
import sqlite3

import httpx
import psutil
import pytest
from openapi_spec_validator import validate

from mri_robot_core.errors import ErrorCode
from mri_robot_core.models import JobKind
from mri_robot_service.config import Settings

HTTP_METHODS = {"get", "post", "put", "delete", "patch"}


# --------------------------------------------------------------------------------------
# Liveness and capabilities
# --------------------------------------------------------------------------------------


def test_health_reports_the_process_and_keeps_the_robot_separate(plain_service):
    body = plain_service.ok("GET", "/health")

    assert body["status"] == "ok"
    assert body["service"] == "cortexnav"
    assert body["pid"] == plain_service.pid
    assert body["database"] == {"ok": True, "journal": "wal"}
    assert body["jobs"]["running"] == 0
    assert body["jobs"]["queued"] == 0
    assert body["jobs"]["max_workers"] == 2
    assert body["uptime_s"] > 0
    # Nothing listens at the configured bridge address, and the service is healthy all the same.
    robot = body["robot"]
    assert robot["bridge_url"] == "http://127.0.0.1:9"
    assert robot["bridge_reachable"] is False
    assert robot["ready"] is None
    assert robot["backend"] is None
    assert robot["not_ready_reasons"] == []
    assert robot["problem"] == "The robot bridge at http://127.0.0.1:9 does not accept connections."
    assert 0 <= robot["probe_s"] < 1.0
    assert plain_service.ok("GET", "/capabilities")["robot"] is None


def test_no_page_that_loads_scripts_from_another_host_is_served(plain_service, expect_error):
    for path in ("/docs", "/redoc", "/docs/oauth2-redirect"):
        expect_error(plain_service.get(path), 404, "NOT_FOUND", affected="route")
    assert plain_service.get("/openapi.json").status_code == 200


def test_robot_readiness_comes_from_the_bridge_and_never_makes_the_service_unhealthy(
    services, bridge_double
):
    service = services.start(plain=True, CORTEXNAV_BRIDGE_URL=bridge_double.url)
    asked_before = bridge_double.count("getHealth")

    ready = service.ok("GET", "/health")
    capabilities = service.ok("GET", "/capabilities")
    bridge_double.health_document["ready"] = False
    bridge_double.health_document["not_ready_reasons"] = ["no scene is loaded"]
    not_ready = service.ok("GET", "/health")
    bridge_double.fault("getHealth", "raw", 200, b"<html>another program</html>")
    wrong_program = service.ok("GET", "/health")
    bridge_double.fault("getHealth", "hang", 2.0)
    silent = service.ok("GET", "/health")

    assert ready["status"] == "ok"
    assert ready["robot"]["bridge_url"] == bridge_double.url
    assert (ready["robot"]["bridge_reachable"], ready["robot"]["ready"]) == (True, True)
    assert ready["robot"]["problem"] is None
    assert ready["robot"]["backend"] == {
        "hardware_plugin": "mock_components/GenericSystem",
        "expected_hardware_plugin": "mock_components/GenericSystem",
        "verified": True,
        "violation": False,
        "simulation": "kinematic simulation on ros2_control mock hardware",
        "detail": "1 described and 1 loaded hardware component(s), all "
        "'mock_components/GenericSystem'",
    }
    assert capabilities["robot"]["backend"] == ready["robot"]["backend"]
    assert capabilities["robot"]["bridge_api_version"] == "v1"
    assert capabilities["robot"]["ros_distro"] == "humble"
    assert "RRTConnectkConfigDefault" in capabilities["robot"]["planner_ids"]
    # A robot that is not ready, a wrong program on the port and a bridge that does not
    # answer are all reported in the robot field; the service itself stays healthy.
    assert (not_ready["status"], not_ready["robot"]["ready"]) == ("ok", False)
    assert not_ready["robot"]["not_ready_reasons"] == ["no scene is loaded"]
    assert (wrong_program["status"], wrong_program["robot"]["bridge_reachable"]) == ("ok", False)
    assert wrong_program["robot"]["ready"] is None
    assert "did not answer as the robot bridge does" in wrong_program["robot"]["problem"]
    assert (silent["status"], silent["robot"]["bridge_reachable"]) == ("ok", False)
    assert "did not answer within 0.25 s" in silent["robot"]["problem"]
    # The probe is quick: a silent bridge delays the health answer by the probe time only.
    assert 0.2 < silent["robot"]["probe_s"] < 1.0
    # One request to the bridge per answer, never a repeat.
    assert bridge_double.count("getHealth") - asked_before == 5


def test_health_uptime_advances_on_the_monotonic_clock(plain_service, material):
    first = plain_service.ok("GET", "/health")["uptime_s"]
    material.wait_until(
        lambda: plain_service.ok("GET", "/health")["uptime_s"] > first + 0.05,
        timeout_s=10,
        what="the uptime to advance",
    )


def test_capabilities_describe_the_installation(plain_service, shared_services):
    body = plain_service.ok("GET", "/capabilities")

    assert body["service"] == "cortexnav"
    assert body["api_version"] == "1"
    assert body["length_unit"] == "metre"
    assert body["backend"]["implementation"] == "mri_robot_service"
    assert body["backend"]["sqlite"] == sqlite3.sqlite_version
    assert re.fullmatch(r"3\.\d+\.\d+", body["backend"]["python"])
    for distribution in ("numpy", "pydantic", "fastapi", "uvicorn", "SimpleITK"):
        assert re.match(r"\d+\.\d+", body["runtime_versions"][distribution])
    assert body["clock"]["source"] == "CLOCK_MONOTONIC_RAW"
    assert set(body["clock"]) == {
        "source",
        "tick_us",
        "tick_offset_ppm",
        "frequency_ppm",
        "disciplined_rate_error_ppm",
        "nominal",
    }
    assert body["data_roots"] == [str(shared_services.data_root)]
    assert body["limits"]["max_workers"] == 2
    assert body["limits"]["event_payload_max_bytes"] == 65536


def test_capabilities_say_how_a_motion_is_run_since_it_is_not_a_job(plain_service):
    kinds = {item["kind"]: item for item in plain_service.ok("GET", "/capabilities")["job_kinds"]}
    motion = kinds["robot_execution"]
    assert motion["available"] is False
    routes = plain_service.ok("GET", "/openapi.json")["paths"]
    named = re.findall(r"POST (/\S+?)(?=[\s.]*(?:\s|$))", motion["note"])
    assert len(named) == 2
    for path in named:
        assert "post" in routes[path], path
    # Every kind that is queued as a job needs no such note.
    assert all(item["note"] == "" for item in kinds.values() if item["available"])


def test_capabilities_only_claim_what_a_handler_is_registered_for(plain_service, service):
    plain = plain_service.ok("GET", "/capabilities")
    # The installed service imports images, registers them and renders reports.
    assert plain["volume_formats"] == ["nifti", "dicom"]
    available = {item["kind"]: item["available"] for item in plain["job_kinds"]}
    assert set(available) == {kind.value for kind in JobKind}
    for kind in ("volume_import", "point_registration", "image_registration", "report"):
        assert available[kind] is True, kind
    assert plain["imaging"] is not None
    assert plain["registration"] is not None
    assert plain["reports"] is not None

    # A service started with a registry that holds none of the imaging kinds claims none of
    # them. (The planning kind is registered by the robot side when the service starts.)
    with_test_handler = service.ok("GET", "/capabilities")
    available = {item["kind"]: item["available"] for item in with_test_handler["job_kinds"]}
    assert available["report"] is True
    for kind in ("volume_import", "point_registration", "image_registration"):
        assert available[kind] is False, kind
    assert with_test_handler["volume_formats"] == []
    assert with_test_handler["imaging"] is None
    assert with_test_handler["registration"] is None
    assert with_test_handler["reports"] is not None


# --------------------------------------------------------------------------------------
# Trace identifiers
# --------------------------------------------------------------------------------------


def test_a_supplied_trace_id_is_returned(plain_service):
    response = plain_service.get("/health", headers={"X-Trace-Id": "slicer-session-7.42"})

    assert response.headers["x-trace-id"] == "slicer-session-7.42"


def test_a_missing_trace_id_is_created_and_differs_per_request(plain_service):
    first = plain_service.get("/health").headers["x-trace-id"]
    second = plain_service.get("/health").headers["x-trace-id"]

    assert re.fullmatch(r"[0-9a-f]{32}", first)
    assert re.fullmatch(r"[0-9a-f]{32}", second)
    assert first != second


@pytest.mark.parametrize("unusable", ["has spaces", "x" * 65, "semi;colon", '{"a":1}'])
def test_an_unusable_trace_id_is_replaced(plain_service, unusable):
    response = plain_service.get("/health", headers={"X-Trace-Id": unusable})

    assert re.fullmatch(r"[0-9a-f]{32}", response.headers["x-trace-id"])


# --------------------------------------------------------------------------------------
# Structured errors on paths that never reach a route function
# --------------------------------------------------------------------------------------


def test_an_unknown_route_is_a_structured_not_found(plain_service, expect_error):
    response = plain_service.get("/no/such/route", headers={"X-Trace-Id": "trace-404"})

    error = expect_error(response, 404, "NOT_FOUND", affected="route")
    assert error["trace_id"] == "trace-404"
    assert "GET /no/such/route" in error["message"]


def test_a_wrong_method_is_a_structured_error_with_the_allowed_methods(plain_service, expect_error):
    response = plain_service.delete("/health")

    expect_error(response, 405, "INVALID_INPUT", affected="method")
    assert response.headers["allow"] == "GET"


def test_a_malformed_body_is_a_structured_invalid_input(plain_service, expect_error):
    response = plain_service.post(
        "/projects", content=b"{not json", headers={"Content-Type": "application/json"}
    )

    error = expect_error(response, 422, "INVALID_INPUT")
    assert error["details"]["problem_count"] == 1


def test_a_body_that_breaks_the_schema_names_the_field(plain_service, expect_error):
    response = plain_service.post("/projects", json={"name": "", "colour": "blue"})

    error = expect_error(response, 422, "INVALID_INPUT")
    fields = {problem["field"] for problem in error["details"]["problems"]}
    assert fields == {"body.name", "body.colour"}
    assert error["details"]["problem_count"] == 2
    assert error["affected"] in fields


def test_unknown_identifiers_are_not_found_everywhere(plain_service, expect_error):
    requests = [
        ("GET", "/projects/prj_missing", None),
        ("POST", "/projects/prj_missing/save", None),
        ("GET", "/projects/prj_missing/targets", None),
        ("GET", "/projects/prj_missing/targets/T1", None),
        ("DELETE", "/projects/prj_missing/targets/T1?expected_revision=1", None),
        ("GET", "/projects/prj_missing/fiducials", None),
        ("PUT", "/projects/prj_missing/fiducials", {"expected_revision": 0, "pairs": []}),
        ("GET", "/projects/prj_missing/jobs", None),
        ("GET", "/projects/prj_missing/events", None),
        ("GET", "/projects/prj_missing/artifacts", None),
        ("GET", "/projects/prj_missing/artifacts/art_1", None),
        ("GET", "/projects/prj_missing/artifacts/art_1/content", None),
        ("GET", "/projects/prj_missing/integrity", None),
        ("GET", "/projects/prj_missing/lineage?key=target:T1", None),
        ("GET", "/jobs/job_missing", None),
        ("GET", "/jobs/job_missing/transitions", None),
        ("POST", "/jobs/job_missing/cancel", None),
        ("POST", "/jobs/job_missing/rerun", None),
    ]
    for method, path, body in requests:
        response = plain_service.request(method, path, json=body)
        error = expect_error(response, 404, "NOT_FOUND")
        assert "missing" in error["affected"], (method, path, error)


def test_an_unexpected_failure_is_internal_and_keeps_its_details_in_the_log(service, expect_error):
    response = service.get("/test/unexpected", headers={"X-Trace-Id": "trace-unexpected"})

    error = expect_error(response, 500, "INTERNAL", affected="service")
    assert error["recoverable"] is False
    assert "private" not in response.text
    assert "RuntimeError" not in response.text
    # The traceback is in the service log, under the same trace identifier.
    records = [
        json.loads(line)
        for line in (service.home / "logs" / "service.log").read_text().splitlines()
    ]
    logged = [record for record in records if record.get("trace_id") == "trace-unexpected"]
    assert any("RuntimeError" in record.get("exception", "") for record in logged)
    # The service is still healthy afterwards.
    assert service.ok("GET", "/health")["status"] == "ok"


# --------------------------------------------------------------------------------------
# The API description
# --------------------------------------------------------------------------------------


def test_the_openapi_description_is_valid(plain_service):
    document = plain_service.ok("GET", "/openapi.json")

    validate(document)
    assert document["info"]["title"] == "CortexNav service"
    assert document["info"]["license"]["name"] == "Apache-2.0"


def test_every_route_is_documented_and_declares_its_errors(plain_service):
    document = plain_service.ok("GET", "/openapi.json")
    operations = [
        (method.upper(), path, operation)
        for path, item in document["paths"].items()
        for method, operation in item.items()
        if method in HTTP_METHODS
    ]

    assert len(operations) >= 20
    for method, path, operation in operations:
        where = f"{method} {path}"
        assert operation.get("summary"), where
        assert len(operation.get("description", "")) > 40, where
        assert operation.get("tags"), where
        responses = operation["responses"]
        errors = {status: body for status, body in responses.items() if int(status) >= 400}
        # Any request can be malformed and any handler can fail.
        assert {"422", "500"} <= set(errors), where
        for status, body in errors.items():
            content = body["content"]["application/json"]
            assert content["schema"] == {"$ref": "#/components/schemas/ErrorBody"}, where
            assert content["examples"], where
            for code, example in content["examples"].items():
                assert ErrorCode(code).value == example["value"]["error"]["code"]
                assert f"`{code}`" in body["description"], (where, status)
        if "{project_id}" in path or "{job_id}" in path:
            assert "404" in errors, where
        for parameter in operation.get("parameters", []):
            assert parameter.get("description"), (where, parameter["name"])


def test_the_project_job_and_imaging_routes_are_documented(plain_service):
    """The whole route set is held against the exported interface file in its own test."""
    document = plain_service.ok("GET", "/openapi.json")
    routes = {
        f"{method.upper()} {path}"
        for path, item in document["paths"].items()
        for method in item
        if method in HTTP_METHODS
    }

    assert routes >= {
        "GET /health",
        "GET /capabilities",
        "POST /projects",
        "GET /projects",
        "POST /projects/open",
        "GET /projects/{project_id}",
        "POST /projects/{project_id}/save",
        "GET /projects/{project_id}/integrity",
        "GET /projects/{project_id}/lineage",
        "GET /projects/{project_id}/targets",
        "POST /projects/{project_id}/targets",
        "GET /projects/{project_id}/targets/{target_id}",
        "PUT /projects/{project_id}/targets/{target_id}",
        "DELETE /projects/{project_id}/targets/{target_id}",
        "GET /projects/{project_id}/fiducials",
        "PUT /projects/{project_id}/fiducials",
        "GET /projects/{project_id}/jobs",
        "GET /jobs/{job_id}",
        "GET /jobs/{job_id}/transitions",
        "POST /jobs/{job_id}/cancel",
        "POST /jobs/{job_id}/rerun",
        "GET /projects/{project_id}/events",
        "GET /projects/{project_id}/artifacts",
        "GET /projects/{project_id}/artifacts/{artifact_id}",
        "GET /projects/{project_id}/artifacts/{artifact_id}/content",
        "POST /projects/{project_id}/volumes/import",
        "GET /projects/{project_id}/volumes",
        "GET /projects/{project_id}/volumes/series",
        "GET /projects/{project_id}/volumes/{volume_id}",
        "GET /phantom/design",
        "POST /projects/{project_id}/fiducials/localize",
        "POST /projects/{project_id}/registrations/points",
        "POST /projects/{project_id}/registrations/images",
        "GET /projects/{project_id}/registrations",
        "GET /projects/{project_id}/registrations/points/{registration_id}",
        "GET /projects/{project_id}/registrations/images/{registration_id}",
        "POST /projects/{project_id}/reports",
        "GET /projects/{project_id}/reports",
        "GET /projects/{project_id}/reports/{report_id}",
        "GET /jobs/{job_id}/log",
    }


def test_request_bodies_carry_units_in_their_descriptions(plain_service):
    schemas = plain_service.ok("GET", "/openapi.json")["components"]["schemas"]

    position = schemas["TargetCreate"]["properties"]["position_m"]
    assert "metres" in position["description"]
    assert "expected_revision" in schemas["TargetUpdate"]["required"]
    assert "expected_revision" in schemas["FiducialsReplace"]["required"]


# --------------------------------------------------------------------------------------
# Binding
# --------------------------------------------------------------------------------------


def test_the_service_listens_on_loopback_only(plain_service):
    listening = [
        connection
        for connection in psutil.Process(plain_service.pid).net_connections(kind="inet")
        if connection.status == psutil.CONN_LISTEN
    ]

    assert [connection.laddr.port for connection in listening] == [plain_service.port]
    assert listening[0].laddr.ip == "127.0.0.1"


def test_cross_origin_requests_get_no_permission(plain_service):
    response = plain_service.get("/health", headers={"Origin": "http://example.org"})
    preflight = plain_service.request(
        "OPTIONS",
        "/projects",
        headers={"Origin": "http://example.org", "Access-Control-Request-Method": "POST"},
    )

    assert "access-control-allow-origin" not in response.headers
    assert "access-control-allow-origin" not in preflight.headers
    assert preflight.status_code == 405


def test_the_runtime_file_describes_the_running_service(plain_service):
    described = json.loads((plain_service.home / "service.json").read_text())

    assert described["pid"] == plain_service.pid
    assert described["host"] == "127.0.0.1"
    assert described["port"] == plain_service.port
    assert described["url"] == plain_service.url


def test_a_non_loopback_host_is_refused_at_start(services):
    result = services.run_to_exit(CORTEXNAV_HOST="0.0.0.0")

    assert result.returncode == 2
    error = json.loads(result.stderr.strip().splitlines()[-1])["error"]
    assert error["code"] == "INVALID_INPUT"
    assert error["affected"] == "settings.host"
    assert "CORTEXNAV_ALLOW_NON_LOOPBACK" in error["message"]
    assert "CORTEXNAV_HOST" in error["action"]


def test_a_non_loopback_host_needs_the_explicit_setting_and_carries_a_warning(tmp_path):
    allowed = Settings.build(home=tmp_path, host="192.0.2.10", allow_non_loopback=True)
    loopback = Settings.build(home=tmp_path)

    assert allowed.bind_warning is not None
    assert "192.0.2.10" in allowed.bind_warning
    assert "no authentication" in allowed.bind_warning
    assert loopback.host == "127.0.0.1"
    assert loopback.bind_warning is None


def test_a_second_service_on_the_same_home_is_refused(plain_service, shared_services):
    result = shared_services.run_to_exit(home=plain_service.home)

    assert result.returncode == 2
    error = json.loads(result.stderr.strip().splitlines()[-1])["error"]
    assert error["code"] == "INVALID_STATE"
    assert error["affected"] == "settings.home"
    # The first service is untouched.
    assert plain_service.ok("GET", "/health")["pid"] == plain_service.pid


def test_an_unusable_setting_names_its_variable(services):
    result = services.run_to_exit(CORTEXNAV_MAX_WORKERS="many")

    assert result.returncode == 2
    error = json.loads(result.stderr.strip().splitlines()[-1])["error"]
    assert error["code"] == "INVALID_INPUT"
    assert error["affected"] == "settings.max_workers"
    assert "CORTEXNAV_MAX_WORKERS" in error["action"]


def test_a_clean_shutdown_exits_with_zero_and_removes_the_runtime_file(services):
    service = services.start(plain=True)
    runtime_file = service.home / "service.json"
    assert runtime_file.is_file()

    code = service.stop()

    assert code == 0
    assert not runtime_file.exists()
    with pytest.raises(httpx.TransportError):
        httpx.get(f"{service.url}/health", trust_env=False, timeout=2.0)
    # The home can be used again at once.
    again = services.start(home=service.home, plain=True)
    assert again.ok("GET", "/health")["status"] == "ok"
