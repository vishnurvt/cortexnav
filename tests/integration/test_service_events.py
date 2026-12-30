"""The event stream: replay, reconnection, keep-alive, many clients, slow clients, shutdown."""

from __future__ import annotations

import itertools
import re
import socket
import statistics
import threading

import httpx
import pytest

from mri_robot_core.clock import monotonic_ns, ns_to_s


@pytest.fixture(scope="module")
def project(plain_service, shared_services, material):
    directory = shared_services.data_root / "study-stream"
    material.build_project(directory, project_id="prj_stream")
    plain_service.ok("POST", "/projects/open", json={"path": str(directory)})
    plain_service.ok(
        "POST",
        "/projects/prj_stream/targets",
        status=201,
        json=material.target_body("Moving point", (0.01, -0.02, 0.03), target_id="T-move"),
    )
    return directory


def latest_sequence(service, project_id: str) -> int:
    return service.ok("GET", f"/projects/{project_id}", params={"include_manifest": "false"})[
        "latest_event_sequence"
    ]


def move_target(service, material, project_id: str = "prj_stream") -> int:
    """Edit the target once (one event) and return the event's collection revision."""
    current = service.ok("GET", f"/projects/{project_id}/targets/T-move")["target"]
    x = current["position_m"][0] + 0.0005
    body = material.target_body(
        "Moving point", (x, -0.02, 0.03), expected_revision=current["revision"]
    )
    return service.ok("PUT", f"/projects/{project_id}/targets/T-move", json=body)[
        "collection_revision"
    ]


# --------------------------------------------------------------------------------------
# The stream itself
# --------------------------------------------------------------------------------------


def test_the_stream_is_server_sent_events_with_ids_types_and_json_data(
    plain_service, shared_services, project, material
):
    stream = shared_services.track(plain_service.stream("prj_stream"))
    move_target(plain_service, material)
    event = stream.wait_for(lambda item: item.type == "target.updated", what="the edit")

    assert stream.status_code == 200
    assert stream.headers["content-type"].startswith("text/event-stream")
    assert stream.headers["cache-control"] == "no-cache"
    assert re.fullmatch(r"[0-9a-f]{32}", stream.headers["x-trace-id"])
    assert stream.retry_ms == 2000
    assert stream.comments[0] == "connected"
    # Without a position the whole history is replayed, from the first event of the project.
    assert stream.events[0].type == "project.opened"
    assert stream.events[1].type == "target.created"
    assert stream.sequences() == sorted(set(stream.sequences()))
    # The frame's id and event type repeat what the JSON data says.
    assert event.data["sequence"] == event.sequence
    assert event.data["type"] == "target.updated"
    assert event.data["project_id"] == "prj_stream"
    assert event.data["job_id"] is None
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}Z", event.data["timestamp_utc"])
    assert set(event.data) == {
        "sequence",
        "timestamp_utc",
        "project_id",
        "job_id",
        "type",
        "payload",
        "trace_id",
    }


def test_a_stream_keeps_alive_while_nothing_happens(
    plain_service, shared_services, project, material
):
    stream = shared_services.track(
        plain_service.stream(
            "prj_stream", last_event_id=latest_sequence(plain_service, "prj_stream")
        )
    )
    started = monotonic_ns()

    material.wait_until(
        lambda: stream.comments.count("keep-alive") >= 3,
        timeout_s=20,
        what="three keep-alive comments",
    )
    elapsed = ns_to_s(monotonic_ns() - started)
    assert plain_service.ok("GET", "/health")["status"] == "ok"

    # The service was started with a 0.5 s keep-alive: three comments take about 1.5 s.
    assert 1.4 <= elapsed < 6
    assert stream.events == []
    assert not stream.ended.is_set()


@pytest.mark.parametrize(
    ("headers", "parameters", "affected"),
    [
        ({"Last-Event-ID": "abc"}, {}, "header.Last-Event-ID"),
        ({"Last-Event-ID": "-4"}, {}, "header.Last-Event-ID"),
        ({"Last-Event-ID": "1.5"}, {}, "header.Last-Event-ID"),
        ({}, {"last_event_id": "-1"}, "query.last_event_id"),
        ({}, {"last_event_id": "soon"}, "query.last_event_id"),
    ],
)
def test_an_unusable_position_is_a_structured_error(
    plain_service, project, expect_error, headers, parameters, affected
):
    response = plain_service.get("/projects/prj_stream/events", headers=headers, params=parameters)

    expect_error(response, 422, "INVALID_INPUT", affected=affected)


# --------------------------------------------------------------------------------------
# Reconnection
# --------------------------------------------------------------------------------------


def test_reconnecting_with_the_last_event_id_loses_nothing_and_repeats_nothing(
    plain_service, shared_services, project, material
):
    reference = shared_services.track(plain_service.stream("prj_stream"))
    edits = 120
    done = threading.Event()

    def write() -> None:
        with httpx.Client(base_url=plain_service.url, trust_env=False, timeout=30.0) as client:
            for _ in range(edits):
                current = client.get("/projects/prj_stream/targets/T-move").json()["target"]
                body = material.target_body(
                    "Moving point",
                    (current["position_m"][0] + 0.0005, -0.02, 0.03),
                    expected_revision=current["revision"],
                )
                assert (
                    client.put("/projects/prj_stream/targets/T-move", json=body).status_code == 200
                )
        done.set()

    writer = threading.Thread(target=write, name="event-writer")
    writer.start()

    # A client that keeps dropping its connection while events are being written.
    segments = []
    position = None
    connections = 0
    while True:
        finished_before = done.is_set()
        stream = plain_service.stream(
            "prj_stream", last_event_id=position, as_query=connections % 2 == 1
        )
        connections += 1
        target = len(stream.events) + 7
        material.wait_until(
            lambda stream=stream, target=target: len(stream.events) >= target or done.is_set(),
            timeout_s=60,
            what="events to arrive on the reconnecting stream",
        )
        if finished_before:
            final = latest_sequence(plain_service, "prj_stream")
            if position != final:
                stream.wait_for(
                    lambda event, final=final: event.sequence == final, what="the last event"
                )
        stream.close()
        received = list(stream.events)
        segments.append(received)
        if received:
            position = received[-1].sequence
        if finished_before:
            break
    writer.join(timeout=60)
    final = latest_sequence(plain_service, "prj_stream")
    reference.wait_for(lambda event: event.sequence == final, what="the last event")

    combined = [event for segment in segments for event in segment]
    assert connections >= 5, "the test must actually reconnect while events are written"
    # Nothing lost, nothing repeated, everything in order, and identical to an unbroken stream.
    assert [event.sequence for event in combined] == reference.sequences()
    assert len({event.sequence for event in combined}) == len(combined)
    assert [event.data for event in combined] == [event.data for event in reference.events]
    assert len([event for event in combined if event.type == "target.updated"]) >= edits
    # Each segment began exactly after the position it was given.
    for earlier, later in itertools.pairwise(segments):
        if earlier and later:
            assert later[0].sequence > earlier[-1].sequence


def test_a_position_can_be_given_as_header_or_query_with_the_same_result(
    plain_service, shared_services, project, material
):
    for _ in range(3):
        move_target(plain_service, material)
    final = latest_sequence(plain_service, "prj_stream")
    position = final - 2

    by_header = shared_services.track(plain_service.stream("prj_stream", last_event_id=position))
    by_query = shared_services.track(
        plain_service.stream("prj_stream", last_event_id=position, as_query=True)
    )
    for stream in (by_header, by_query):
        stream.wait_for(lambda event: event.sequence == final, what="the replay")

    assert by_header.sequences() == by_query.sequences()
    assert by_header.sequences()[0] > position
    assert [event.data for event in by_header.events] == [event.data for event in by_query.events]


def test_a_position_at_the_end_replays_nothing_and_delivers_only_what_is_new(
    plain_service, shared_services, project, material
):
    final = latest_sequence(plain_service, "prj_stream")
    at_end = shared_services.track(plain_service.stream("prj_stream", last_event_id=final))
    beyond = shared_services.track(plain_service.stream("prj_stream", last_event_id=final + 1000))
    at_end.wait_for_comment("connected")
    beyond.wait_for_comment("connected")
    assert at_end.events == []

    move_target(plain_service, material)
    event = at_end.wait_for(lambda item: item.type == "target.updated", what="the new event")

    assert at_end.sequences() == [event.sequence]
    assert event.sequence > final
    # A position ahead of the stream never replays the past.
    assert all(item.sequence > final + 1000 for item in beyond.events)


# --------------------------------------------------------------------------------------
# Many clients, slow clients
# --------------------------------------------------------------------------------------


def test_many_clients_all_receive_every_event(plain_service, shared_services, project, material):
    clients_before = plain_service.ok("GET", "/health")["event_stream_clients"]
    position = latest_sequence(plain_service, "prj_stream")
    streams = [plain_service.stream("prj_stream", last_event_id=position) for _ in range(40)]
    try:
        assert plain_service.ok("GET", "/health")["event_stream_clients"] == clients_before + 40

        for _ in range(5):
            move_target(plain_service, material)
        final = latest_sequence(plain_service, "prj_stream")
        for stream in streams:
            stream.wait_for(lambda event: event.sequence == final, what="the last event")

        expected = streams[0].sequences()
        assert len(expected) == 5
        assert all(stream.sequences() == expected for stream in streams)
    finally:
        for stream in streams:
            stream.close()
    material.wait_until(
        lambda: plain_service.ok("GET", "/health")["event_stream_clients"] == clients_before,
        timeout_s=20,
        what="the service to forget the disconnected clients",
    )


def test_a_client_that_stops_reading_delays_only_itself(
    service, shared_services, material, measurements
):
    directory = shared_services.data_root / "study-slow"
    material.build_project(directory, project_id="prj_slow")
    service.ok("POST", "/projects/open", json={"path": str(directory)})
    service.ok(
        "POST",
        "/projects/prj_slow/targets",
        status=201,
        json=material.target_body("Moving point", (0.01, -0.02, 0.03), target_id="T-move"),
    )
    # Fill the history with about 10 MB of events, far more than socket buffers hold.
    job = service.submit("prj_slow", {"scenario": "chatter", "messages": 4500, "length": 1900})
    assert service.wait_for_job(job["id"], ("SUCCEEDED", "FAILED"), timeout_s=120)["state"] == (
        "SUCCEEDED"
    )
    history_end = latest_sequence(service, "prj_slow")
    assert history_end > 4500

    stalled = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    stalled.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    stalled.connect(("127.0.0.1", service.port))
    try:
        request = (
            f"GET /projects/prj_slow/events HTTP/1.1\r\nHost: 127.0.0.1:{service.port}\r\n\r\n"
        )
        stalled.sendall(request.encode())
        assert stalled.recv(12) == b"HTTP/1.1 200"
        # From here on the client reads nothing; the service fills the buffers and must wait.
        material.wait_until(
            lambda: service.ok("GET", "/health")["event_stream_clients"] >= 1,
            timeout_s=10,
            what="the stalled client to be connected",
        )
        threading.Event().wait(1.0)

        # Another client replays the same history without waiting for the stalled one.
        started = monotonic_ns()
        reader = shared_services.track(service.stream("prj_slow"))
        reader.wait_for(lambda event: event.sequence == history_end, what="the whole history")
        replay_s = ns_to_s(monotonic_ns() - started)
        # Writers are not held up, and their events reach the reading client promptly.
        started = monotonic_ns()
        move_target(service, material, "prj_slow")
        edit_s = ns_to_s(monotonic_ns() - started)
        live = reader.wait_for(lambda event: event.type == "target.updated", what="the live event")
        assert edit_s < 5
        assert live.latency_s is not None
        assert live.latency_s < 5
        assert service.ok("GET", "/health")["status"] == "ok"

        # When the stalled client finally reads, it gets the whole history, in order.
        stalled.settimeout(60)
        received = bytearray()
        marker = f"\nid: {live.sequence}\n".encode()
        while marker not in received:
            chunk = stalled.recv(1 << 20)
            assert chunk, "the service closed the stalled stream"
            received.extend(chunk)
        ids = [int(match) for match in re.findall(rb"\nid: (\d+)\r?\n", bytes(received))]
        assert ids == reader.sequences()
        assert len(received) > 9_000_000
    finally:
        stalled.close()
    measurements["event_history_replay"] = {
        "events": len(reader.events),
        "megabytes": round(len(received) / 1e6, 1),
        "seconds": round(replay_s, 2),
        "what": "full replay to a second client while a first client was not reading",
    }


# --------------------------------------------------------------------------------------
# Shutdown
# --------------------------------------------------------------------------------------


def test_streams_end_cleanly_when_the_service_shuts_down(services, material):
    service = services.start(plain=True)
    created = service.ok("POST", "/projects", status=201, json={"name": "Ending"})
    streams = [services.track(service.stream(created["id"])) for _ in range(3)]
    for stream in streams:
        stream.wait_for(lambda event: event.type == "project.created", what="the history")
    started = monotonic_ns()

    code = service.stop()

    assert code == 0
    assert ns_to_s(monotonic_ns() - started) < 10
    for stream in streams:
        assert stream.ended.wait(timeout=10)
        # The response was completed properly, not cut off, and said why it ended.
        assert stream.failure is None
        assert stream.comments[-1] == "the service is shutting down; reconnect with Last-Event-ID"


# --------------------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------------------


def test_event_delivery_latency_is_measured(
    plain_service, shared_services, project, material, measurements
):
    """From the event's commit in the service to its receipt by a connected client."""
    position = latest_sequence(plain_service, "prj_stream")
    stream = shared_services.track(plain_service.stream("prj_stream", last_event_id=position))
    stream.wait_for_comment("connected")

    for _ in range(100):
        move_target(plain_service, material)
    final = latest_sequence(plain_service, "prj_stream")
    stream.wait_for(lambda event: event.sequence == final, what="the last event")

    latencies = sorted(event.latency_s for event in stream.events)
    assert len(latencies) == 100
    assert all(latency is not None and latency > 0 for latency in latencies)
    measurements["event_delivery_latency_s"] = {
        "samples": len(latencies),
        "median": round(statistics.median(latencies), 5),
        "p95": round(latencies[94], 5),
        "max": round(latencies[-1], 5),
        "what": "commit in the service to receipt by an SSE client on loopback, raw clock",
    }
    assert statistics.median(latencies) < 1.0
