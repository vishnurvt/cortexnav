"""The interface document describes what the running adapter does.

``interfaces/robot_bridge_v1.yaml`` is checked three ways: it is a valid OpenAPI document,
each of its examples satisfies the schema of the place that uses it, and the bodies the
live adapter sends, successes and failures, satisfy the schema documented for their
operation and status.
"""

from __future__ import annotations

import json
import socket
import time
from collections.abc import Callable
from typing import Any

import pytest
from openapi_spec_validator import validate
from openapi_support import InterfaceDocument
from robot_support import (
    BASE_FRAME,
    BRIDGE_PORT,
    PARK_POSE,
    TIP_FRAME,
    Matrix,
    Reply,
    RobotClient,
    pointing_pose,
    standoff_pose,
    transform_json,
    workcell_scene,
)

pytestmark = pytest.mark.robot

DOWN = (0.0, 0.0, -1.0)
SERVED = {
    ("GET", "/v1/health"),
    ("GET", "/v1/state"),
    ("GET", "/v1/robot_model"),
    ("PUT", "/v1/scene"),
    ("POST", "/v1/plans"),
    ("POST", "/v1/plans/{plan_id}/execute"),
    ("POST", "/v1/stop"),
    ("GET", "/v1/events"),
}


@pytest.fixture(scope="module")
def interface() -> InterfaceDocument:
    return InterfaceDocument()


def conforms(interface: InterfaceDocument, method: str, path: str, reply: Reply) -> None:
    """Assert that a reply has a documented status and a body of the documented shape."""
    assert reply.status in interface.documented_statuses(method, path) or reply.status in (
        404,
        405,
        500,
    ), f"{method} {path} answered {reply.status}, which the document does not list"
    schema = interface.response_schema(method, path, reply.status)
    problems = interface.errors(schema, reply.body)
    assert not problems, f"{method} {path} -> {reply.status} does not match the document:\n" + (
        "\n".join(problems[:20])
    )


def test_document_is_valid_and_lists_exactly_the_served_operations(
    client: RobotClient, interface: InterfaceDocument, record_result: Callable[..., None]
) -> None:
    validate(interface.document)

    assert set(interface.operations()) == SERVED
    # Each documented path exists, and it refuses every method the document does not list.
    for path in interface.document["paths"]:
        concrete = path.replace("{plan_id}", "no-such-plan")
        documented = sorted(method for method, template in SERVED if template == path)
        for method in ("GET", "PUT", "POST", "DELETE", "PATCH"):
            if method in documented:
                continue
            reply = client.call(method, concrete, {} if method != "GET" else None)
            assert reply.status == 405, (method, path, reply.body)
            assert reply.headers["Allow"] == ", ".join(documented)
            conforms(interface, documented[0], path, reply)
    record_result("document and served operations", error_code="METHOD_NOT_ALLOWED")


def test_every_example_in_the_document_matches_its_schema(
    interface: InterfaceDocument, record_result: Callable[..., None]
) -> None:
    examples = list(interface.examples())

    assert len(examples) >= 40
    for example in examples:
        problems = interface.errors(example.schema, example.value)
        assert not problems, f"{example.where}:\n" + "\n".join(problems[:20])
    record_result(f"{len(examples)} documented examples")


def test_status_documents_match(
    idle_robot: RobotClient, interface: InterfaceDocument, record_result: Callable[..., None]
) -> None:
    client = idle_robot

    for path in ("/v1/health", "/v1/state", "/v1/robot_model"):
        reply = client.call("GET", path)
        assert reply.status == 200
        conforms(interface, "GET", path, reply)
    conforms(interface, "GET", "/v1/events", client.call("GET", "/v1/events?after=0"))
    conforms(interface, "GET", "/v1/events", client.call("GET", "/v1/events?after=x"))
    missing = client.call("GET", "/v1/nothing")
    assert missing.status == 404
    conforms(interface, "GET", "/v1/health", missing)
    record_result("status documents")


def test_scene_requests_and_replies_match(
    idle_robot: RobotClient,
    interface: InterfaceDocument,
    T_base_from_phantom: Matrix,
    new_revision: Callable[[str], str],
    record_result: Callable[..., None],
) -> None:
    client = idle_robot
    request = workcell_scene(new_revision("contract"), T_base_from_phantom)
    assert not interface.errors(interface.request_schema("PUT", "/v1/scene"), request)

    applied = client.put_scene(request)
    assert applied.status == 200, applied.body
    conforms(interface, "PUT", "/v1/scene", applied)

    reused = client.put_scene(dict(request, objects=request["objects"][:1]))
    assert reused.status == 400
    conforms(interface, "PUT", "/v1/scene", reused)

    negative = workcell_scene(new_revision("contract-bad"), None)
    negative["objects"][0]["size_m"][2] = -0.05
    assert interface.errors(interface.request_schema("PUT", "/v1/scene"), negative)
    refused = client.put_scene(negative)
    assert refused.status == 400
    conforms(interface, "PUT", "/v1/scene", refused)
    record_result("scene", error_code=refused.error_code)


def test_oversized_body_is_refused_as_documented(
    client: RobotClient, interface: InterfaceDocument, record_result: Callable[..., None]
) -> None:
    # Only the headers are sent: the adapter answers from the declared length.
    with socket.create_connection(("127.0.0.1", BRIDGE_PORT), timeout=10) as connection:
        connection.sendall(
            b"PUT /v1/scene HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\nContent-Length: 70000000\r\n\r\n"
        )
        received = b""
        while chunk := connection.recv(65536):
            received += chunk
    head, _, payload = received.partition(b"\r\n\r\n")
    reply = Reply(int(head.split()[1]), json.loads(payload), {})

    assert reply.status == 413
    assert reply.error_code == "PAYLOAD_TOO_LARGE"
    conforms(interface, "PUT", "/v1/scene", reply)
    assert client.get("/v1/health")["status"] == "ok"
    record_result("oversized body", error_code=reply.error_code)


def test_motion_requests_and_replies_match(
    idle_robot: RobotClient,
    interface: InterfaceDocument,
    phantom_scene: str,
    T_base_from_phantom: Matrix,
    record_result: Callable[..., None],
) -> None:
    client = idle_robot
    client.move_to(PARK_POSE)
    above = standoff_pose(T_base_from_phantom, (0.012, -0.018, 0.021), (0.2, -0.1, 1.0))
    request: dict[str, Any] = {
        "target": transform_json(BASE_FRAME, TIP_FRAME, above),
        "scene_revision": phantom_scene,
        "velocity_scaling": 0.05,
        "acceleration_scaling": 0.05,
    }
    assert not interface.errors(interface.request_schema("POST", "/v1/plans"), request)

    planned = client.call("POST", "/v1/plans", request)
    assert planned.status == 200, planned.body
    conforms(interface, "POST", "/v1/plans", planned)

    beyond = client.plan(pointing_pose((1.4, 0.2, 0.5), DOWN))
    assert beyond.status == 422
    conforms(interface, "POST", "/v1/plans", beyond)
    mismatch = client.plan(above, scene_revision="another-revision")
    assert mismatch.status == 409
    conforms(interface, "POST", "/v1/plans", mismatch)
    unknown_planner = client.plan(above, planner_id="NoSuchPlanner")
    assert unknown_planner.status == 400
    assert unknown_planner.body["error"]["affected"] == "planner_id"
    conforms(interface, "POST", "/v1/plans", unknown_planner)
    sheared = transform_json(BASE_FRAME, TIP_FRAME, above)
    sheared["matrix"][0][1] += 0.2
    not_rigid = client.call("POST", "/v1/plans", {"target": sheared})
    assert not_rigid.status == 400
    conforms(interface, "POST", "/v1/plans", not_rigid)

    execute = "/v1/plans/{plan_id}/execute"
    plan_id = planned.body["plan_id"]
    conforms(interface, "POST", execute, client.execute("no-such-plan"))
    conforms(interface, "POST", execute, client.call("POST", "/v1/plans/bad%20id/execute"))
    cursor = client.latest_event_seq()
    started = client.execute(plan_id)
    assert started.status == 202, started.body
    conforms(interface, "POST", execute, started)
    conforms(interface, "GET", "/v1/state", client.call("GET", "/v1/state"))
    busy_execute = client.execute(plan_id)
    assert busy_execute.status == 409
    conforms(interface, "POST", execute, busy_execute)
    busy_plan = client.plan(PARK_POSE)
    assert busy_plan.status == 409
    conforms(interface, "POST", "/v1/plans", busy_plan)
    busy_scene = client.put_scene(workcell_scene("contract-busy", None))
    assert busy_scene.status == 409
    conforms(interface, "PUT", "/v1/scene", busy_scene)

    time.sleep(0.5)
    stopping = client.stop("contract test")
    assert stopping.status == 202, stopping.body
    conforms(interface, "POST", "/v1/stop", stopping)
    client.wait_execution_finished(plan_id, cursor, 30.0)
    stopped_state = client.call("GET", "/v1/state")
    assert stopped_state.body["execution"]["state"] == "STOPPED"
    conforms(interface, "GET", "/v1/state", stopped_state)
    conforms(interface, "GET", "/v1/events", client.call("GET", f"/v1/events?after={cursor}"))

    idle_stop = client.stop("nothing to stop")
    assert idle_stop.status == 200
    conforms(interface, "POST", "/v1/stop", idle_stop)
    conforms(interface, "POST", "/v1/stop", client.call("POST", "/v1/stop", {"reason": 7}))
    stale = client.execute(plan_id)
    assert stale.status == 409
    assert stale.error_code == "PLAN_INVALIDATED"
    conforms(interface, "POST", execute, stale)
    record_result(
        "plan, execute and stop",
        plan_outcome="SUCCESS",
        final_state="STOPPED",
        stop_latency_s=stopped_state.body["execution"]["timing"]["stop_latency_s"],
        stop_to_rest_s=stopped_state.body["execution"]["timing"]["stop_to_rest_s"],
    )
