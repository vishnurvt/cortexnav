"""The HTTP surface itself: paths, methods, malformed requests and the event long-poll."""

from __future__ import annotations

import http.client
from collections.abc import Callable
from typing import Any

import pytest
from robot_support import (
    BASE_FRAME,
    BRIDGE_PORT,
    PARK_POSE,
    TIP_FRAME,
    RobotClient,
    mono_raw_ns,
    seconds_since,
    transform_json,
)

pytestmark = pytest.mark.robot


def plan_body(**changes: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"target": transform_json(BASE_FRAME, TIP_FRAME, PARK_POSE)}
    body.update(changes)
    return body


def test_unknown_paths_and_methods_are_refused(
    client: RobotClient, record_result: Callable[..., None]
) -> None:
    missing = client.call("GET", "/v1/trajectories")
    assert missing.status == 404
    assert missing.error_code == "NOT_FOUND"
    assert client.call("GET", "/v2/health").status == 404
    assert client.call("GET", "/").status == 404

    for method, path, allowed in [
        ("DELETE", "/v1/state", "GET"),
        ("POST", "/v1/health", "GET"),
        ("GET", "/v1/plans", "POST"),
        ("POST", "/v1/scene", "PUT"),
        ("GET", "/v1/stop", "POST"),
        ("PUT", "/v1/plans/some-plan/execute", "POST"),
    ]:
        reply = client.call(method, path, {} if method != "GET" else None)
        assert reply.status == 405, (method, path, reply.body)
        assert reply.error_code == "METHOD_NOT_ALLOWED"
        assert reply.headers["Allow"] == allowed
    options = client.call("OPTIONS", "/v1/plans")
    assert options.status == 405
    assert options.error_code == "METHOD_NOT_ALLOWED"

    # HEAD gets the same refusal, with headers only.
    connection = http.client.HTTPConnection("127.0.0.1", BRIDGE_PORT, timeout=10)
    try:
        connection.request("HEAD", "/v1/health")
        head = connection.getresponse()
        assert head.status == 405
        assert head.getheader("Allow") == "GET"
        assert head.read() == b""
    finally:
        connection.close()
    record_result("paths and methods", error_code="NOT_FOUND, METHOD_NOT_ALLOWED")


@pytest.mark.parametrize(
    ("raw", "affected"),
    [
        (b"", "body"),
        (b"{not json", "body"),
        (b"[1, 2, 3]", "body"),
        (b'{"target": 3}', "target"),
        (b"\xff\xfe", "body"),
    ],
)
def test_bodies_that_are_not_the_expected_json_are_refused(
    client: RobotClient, record_result: Callable[..., None], raw: bytes, affected: str
) -> None:
    reply = client.send("POST", "/v1/plans", raw)

    assert reply.status == 400, reply.body
    assert reply.error_code == "INVALID_INPUT"
    assert reply.body["error"]["affected"] == affected
    record_result(repr(raw), error_code=reply.error_code)


def _wrong_child(body: dict[str, Any]) -> None:
    body["target"]["child_frame"] = "tool0"


def _wrong_parent(body: dict[str, Any]) -> None:
    body["target"]["parent_frame"] = "world"


def _wrong_unit(body: dict[str, Any]) -> None:
    body["target"]["translation_unit"] = "mm"


def _unknown_field(body: dict[str, Any]) -> None:
    body["cartesian"] = True


def _zero_velocity(body: dict[str, Any]) -> None:
    body["velocity_scaling"] = 0.0


def _too_fast(body: dict[str, Any]) -> None:
    body["acceleration_scaling"] = 1.5


def _text_for_number(body: dict[str, Any]) -> None:
    body["planning_time_s"] = "2"


def _fractional_attempts(body: dict[str, Any]) -> None:
    body["planning_attempts"] = 1.5


def _boolean_for_number(body: dict[str, Any]) -> None:
    body["velocity_scaling"] = True


def _bad_plan_id(body: dict[str, Any]) -> None:
    body["plan_id"] = "has spaces"


@pytest.mark.parametrize(
    ("edit", "affected"),
    [
        (_wrong_child, "target.child_frame"),
        (_wrong_parent, "target.parent_frame"),
        (_wrong_unit, "target.translation_unit"),
        (_unknown_field, "cartesian"),
        (_zero_velocity, "velocity_scaling"),
        (_too_fast, "acceleration_scaling"),
        (_text_for_number, "planning_time_s"),
        (_fractional_attempts, "planning_attempts"),
        (_boolean_for_number, "velocity_scaling"),
        (_bad_plan_id, "plan_id"),
    ],
)
def test_invalid_plan_fields_are_refused_by_name(
    idle_robot: RobotClient,
    record_result: Callable[..., None],
    edit: Callable[[dict[str, Any]], None],
    affected: str,
) -> None:
    before = idle_robot.state()
    body = plan_body()
    edit(body)

    reply = idle_robot.call("POST", "/v1/plans", body)

    assert reply.status == 400, reply.body
    assert reply.error_code == "INVALID_INPUT"
    assert reply.body["error"]["affected"] == affected
    assert idle_robot.state()["stored_plan_ids"] == before["stored_plan_ids"]
    record_result(edit.__name__.strip("_"), error_code=reply.error_code)


def test_event_query_is_validated(client: RobotClient, record_result: Callable[..., None]) -> None:
    for query, affected in [
        ("after=abc", "after"),
        ("after=-1", "after"),
        ("timeout_s=31", "timeout_s"),
        ("timeout_s=soon", "timeout_s"),
        ("since=3", "since"),
    ]:
        reply = client.call("GET", f"/v1/events?{query}")
        assert reply.status == 400, (query, reply.body)
        assert reply.error_code == "INVALID_INPUT"
        assert reply.body["error"]["affected"] == affected
    record_result("event query", error_code="INVALID_INPUT")


def test_events_are_numbered_in_order_and_the_long_poll_waits(
    idle_robot: RobotClient, record_result: Callable[..., None]
) -> None:
    client = idle_robot
    everything = client.events(0)
    numbers = [event["seq"] for event in everything["events"]]
    assert numbers, "a running stack has at least its start-up events"
    assert numbers == list(range(numbers[0], numbers[0] + len(numbers)))
    assert numbers[0] == everything["oldest_retained_seq"]
    for event in everything["events"]:
        assert event["source"] in ("bridge", "adapter")
        assert event["stamp"]["mono_raw_ns"] > 0
        assert isinstance(event["message"], str)
    stamps = [e["stamp"]["mono_raw_ns"] for e in everything["events"] if e["source"] == "bridge"]
    assert stamps == sorted(stamps)

    # Nothing is happening, so a long-poll past the newest event waits out its timeout.
    latest = client.latest_event_seq()
    start_ns = mono_raw_ns()
    quiet = client.events(latest, timeout_s=1.0)
    waited_s = seconds_since(start_ns)
    assert quiet["events"] == []
    assert quiet["timed_out"] is True
    assert quiet["latest_seq"] == latest
    assert 0.9 < waited_s < 3.0

    # With something to report it returns at once.
    start_ns = mono_raw_ns()
    page = client.events(max(latest - 1, 0), timeout_s=5.0)
    assert seconds_since(start_ns) < 1.0
    assert [event["seq"] for event in page["events"]] == [latest]
    assert page["timed_out"] is False

    # A cursor from another adapter instance gets everything that is retained.
    beyond = client.events(latest + 1000)
    assert beyond["cursor_reset"] is True
    assert [event["seq"] for event in beyond["events"]][:1] == numbers[:1]
    record_result("ordering and long-poll", stop_observed_s=waited_s)


def test_stop_with_nothing_running_is_a_clean_no(
    idle_robot: RobotClient, record_result: Callable[..., None]
) -> None:
    before = idle_robot.state()

    reply = idle_robot.stop("nothing to stop")

    assert reply.status == 200
    assert reply.body["accepted"] is False
    assert reply.body["stop_requested_mono_raw_ns"] is None
    assert reply.body["state"] == before["execution"]["state"]
    bad = idle_robot.call("POST", "/v1/stop", {"reason": 7})
    assert bad.status == 400
    assert bad.error_code == "INVALID_INPUT"
    empty = idle_robot.call("POST", "/v1/stop")
    assert empty.status == 200
    record_result("stop while idle", final_state=reply.body["state"])
