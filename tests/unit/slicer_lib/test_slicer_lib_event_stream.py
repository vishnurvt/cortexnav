"""The event stream reader and the worker-thread runner of the Slicer module's library."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest
from MRIRobotWorkbenchLib.api_client import (
    CODE_SERVICE_NO_ANSWER,
    CODE_SERVICE_UNREACHABLE,
    ApiClient,
    ApiError,
)
from MRIRobotWorkbenchLib.clock import monotonic_ns, seconds_between
from MRIRobotWorkbenchLib.event_stream import (
    PHASE_CONNECTING,
    PHASE_OPEN,
    PHASE_STOPPED,
    PHASE_WAITING,
    Backoff,
    EventStreamReader,
    SseParser,
    StreamEvent,
    StreamStatus,
)
from MRIRobotWorkbenchLib.tasks import CODE_MODULE_ERROR, MainThreadQueue, TaskRunner


class Recorder:
    """Collects what a reader reports, from the reader's thread."""

    def __init__(self) -> None:
        self.events: list[StreamEvent] = []
        self.statuses: list[StreamStatus] = []
        self._changed = threading.Condition()

    def on_event(self, event: StreamEvent) -> None:
        with self._changed:
            self.events.append(event)
            self._changed.notify_all()

    def on_status(self, status: StreamStatus) -> None:
        with self._changed:
            self.statuses.append(status)
            self._changed.notify_all()

    def wait(self, predicate: Any, what: str, timeout_s: float = 30.0) -> Any:
        deadline = monotonic_ns() + int(timeout_s * 1e9)
        with self._changed:
            while True:
                found = predicate()
                if found:
                    return found
                remaining = seconds_between(monotonic_ns(), deadline)
                if remaining <= 0:
                    phases = [status.phase for status in self.statuses]
                    raise AssertionError(f"timed out waiting for {what}; statuses {phases}")
                self._changed.wait(timeout=min(remaining, 0.1))

    def phases(self) -> list[str]:
        with self._changed:
            return [status.phase for status in self.statuses]

    def sequences(self) -> list[int]:
        with self._changed:
            return [event.sequence for event in self.events]

    def types(self) -> list[str]:
        with self._changed:
            return [event.type for event in self.events]


def _reader(url: str, project_id: str, recorder: Recorder, **options: Any) -> EventStreamReader:
    options.setdefault("backoff", Backoff(initial_s=0.05, factor=2.0, max_s=0.4))
    return EventStreamReader(
        url, project_id, on_event=recorder.on_event, on_status=recorder.on_status, **options
    )


def _target(label: str) -> dict[str, Any]:
    return {
        "label": label,
        "frame": "image_reference",
        "position_m": [0.0125, -0.031, 0.048],
        "source_volume_id": "phantom_t1",
    }


# Parsing -----------------------------------------------------------------------------------------


def test_the_documented_stream_is_parsed() -> None:
    parser = SseParser(clock=lambda: 73420019400000)
    lines = [
        "retry: 2000",
        ": connected",
        "",
        "id: 41",
        "event: job.progress",
        "emitted-ns: 73420019331245",
        'data: {"sequence":41,"timestamp_utc":"2026-03-04T10:15:02.118000Z",'
        '"project_id":"prj_phantom3","job_id":"job_3f2a9c0d1e4b","type":"job.progress",'
        '"payload":{"progress":0.4,"message":"level 2 of 3"},"trace_id":"5f0c2a9d8e7b4c1d"}',
        "",
        ": keep-alive",
        "",
    ]
    events = [event for event in map(parser.feed, lines) if event is not None]
    assert len(events) == 1
    event = events[0]
    assert (event.sequence, event.type, event.job_id) == (41, "job.progress", "job_3f2a9c0d1e4b")
    assert event.payload == {"progress": 0.4, "message": "level 2 of 3"}
    assert event.emitted_ns == 73420019331245
    assert event.received_ns - event.emitted_ns == 68755
    assert parser.comments == 2
    assert parser.retry_ms == 2000


def test_data_over_several_lines_and_a_replayed_event_without_clock() -> None:
    parser = SseParser()
    for line in ["id: 7", "event: project.saved", 'data: {"payload":', 'data: {"generation": 3}}']:
        assert parser.feed(line) is None
    event = parser.feed("")
    assert event is not None
    assert event.payload == {"generation": 3}
    assert event.emitted_ns is None
    assert event.job_id is None


def test_malformed_and_anonymous_blocks_are_not_events() -> None:
    parser = SseParser()
    for line in ["id: seven", "data: {}", "", "id: 8", "data: not json", "", "data: {}", ""]:
        assert parser.feed(line) is None
    assert parser.malformed == 2
    for line in ["id: 9", "data: [1, 2]"]:
        parser.feed(line)
    assert parser.feed("") is None
    assert parser.malformed == 3


def test_backoff_grows_to_its_limit_and_starts_again() -> None:
    backoff = Backoff(initial_s=0.5, factor=2.0, max_s=8.0)
    assert [backoff.next_wait_s() for _ in range(7)] == [0.5, 1.0, 2.0, 4.0, 8.0, 8.0, 8.0]
    backoff.reset()
    assert backoff.next_wait_s() == 0.5
    for arguments in ({"initial_s": 0.0}, {"factor": 0.5}, {"initial_s": 2.0, "max_s": 1.0}):
        with pytest.raises(ValueError, match="backoff"):
            Backoff(**arguments)


# Against the real service ------------------------------------------------------------------------


def test_events_arrive_in_order_with_a_measurable_latency(
    service: Any, phantom_project: str
) -> None:
    recorder = Recorder()
    position = service.call("GET", f"/projects/{phantom_project}")["latest_event_sequence"]
    reader = _reader(service.url, phantom_project, recorder, last_event_id=position)
    reader.start()
    try:
        recorder.wait(lambda: PHASE_OPEN in recorder.phases(), "the stream to open")
        client = ApiClient(service.url)
        created = client.create_target(phantom_project, _target("Stream A"))["target"]
        client.delete_target(phantom_project, created["id"], expected_revision=1)
        recorder.wait(lambda: "target.deleted" in recorder.types(), "the deletion event")
    finally:
        assert reader.stop()
    assert recorder.types() == ["target.created", "target.deleted"]
    sequences = recorder.sequences()
    assert sequences == sorted(sequences)
    assert sequences[0] > position
    assert reader.last_event_id == sequences[-1]
    for event in recorder.events:
        assert event.payload["target_id"] == created["id"]
        assert event.emitted_ns is not None
        assert 0 <= seconds_between(event.emitted_ns, event.received_ns) < 2.0
    assert recorder.phases()[:2] == [PHASE_CONNECTING, PHASE_OPEN]
    assert recorder.phases()[-1] == PHASE_STOPPED
    assert not reader.is_alive


def test_a_second_reader_continues_after_the_last_event_of_the_first(
    service: Any, phantom_project: str
) -> None:
    client = ApiClient(service.url)
    first = Recorder()
    reader = _reader(service.url, phantom_project, first)
    reader.start()
    one = client.create_target(phantom_project, _target("Resume A"))["target"]
    first.wait(
        lambda: any(event.payload.get("target_id") == one["id"] for event in first.events),
        "the first target's event",
    )
    assert reader.stop()
    position = reader.last_event_id
    assert first.sequences() == sorted(set(first.sequences()))

    # Events that happen while nobody listens.
    two = client.create_target(phantom_project, _target("Resume B"))["target"]
    client.delete_target(phantom_project, one["id"], expected_revision=1)
    client.delete_target(phantom_project, two["id"], expected_revision=1)

    second = Recorder()
    resumed = _reader(service.url, phantom_project, second, last_event_id=position)
    resumed.start()
    try:
        second.wait(lambda: len(second.events) >= 3, "the three missed events")
    finally:
        assert resumed.stop()
    assert second.types() == ["target.created", "target.deleted", "target.deleted"]
    assert second.sequences()[0] > position
    assert min(second.sequences()) > max(first.sequences())
    assert resumed.repeats_skipped == 0


def test_the_reader_reconnects_after_a_restart_and_misses_nothing(
    fresh_service: Any, service_process: Any, phantom_observation: Any
) -> None:
    directory = service_process.build_phantom_project(
        fresh_service.data_root / "restart_study", phantom_observation, project_id="prj_restart"
    )
    fresh_service.call("POST", "/projects/open", {"path": str(directory)})
    client = ApiClient(fresh_service.url)
    recorder = Recorder()
    reader = _reader(fresh_service.url, "prj_restart", recorder)
    reader.start()
    try:
        before = client.create_target("prj_restart", _target("Before restart"))["target"]
        recorder.wait(
            lambda: any(
                event.payload.get("target_id") == before["id"] for event in recorder.events
            ),
            "the event before the restart",
        )
        seen_before = len(recorder.events)
        port = fresh_service.port

        fresh_service.stop()
        waiting = recorder.wait(
            lambda: [s for s in recorder.statuses if s.phase == PHASE_WAITING and s.attempt >= 3],
            "repeated failed attempts while the service is down",
        )
        assert waiting[0].error is not None
        assert waiting[0].error.code == CODE_SERVICE_UNREACHABLE
        waits = [s.retry_in_s for s in recorder.statuses if s.phase == PHASE_WAITING][1:4]
        assert waits == sorted(waits)
        assert waits[-1] > waits[0]

        fresh_service.start(port=port)
        after = client.create_target("prj_restart", _target("After restart"))["target"]
        recorder.wait(
            lambda: any(event.payload.get("target_id") == after["id"] for event in recorder.events),
            "the event after the restart",
        )
    finally:
        assert reader.stop()
    sequences = recorder.sequences()
    assert sequences == sorted(set(sequences))
    assert reader.connections_opened == 2
    # The second connection continued after the last event: nothing was sent again.
    assert reader.repeats_skipped == 0
    assert len(recorder.events) > seen_before
    stored = fresh_service.call("GET", "/projects/prj_restart")["latest_event_sequence"]
    assert sequences[-1] == stored


def test_an_unknown_project_is_reported_with_the_service_error(service: Any) -> None:
    recorder = Recorder()
    reader = _reader(service.url, "prj_not_there", recorder)
    reader.start()
    try:
        waiting = recorder.wait(
            lambda: [s for s in recorder.statuses if s.phase == PHASE_WAITING], "a failed attempt"
        )
    finally:
        assert reader.stop()
    error = waiting[0].error
    assert isinstance(error, ApiError)
    assert (error.code, error.http_status, error.origin) == ("NOT_FOUND", 404, "service")
    assert PHASE_OPEN not in recorder.phases()


def test_stop_ends_a_reader_that_waits_in_a_read(service: Any, phantom_project: str) -> None:
    recorder = Recorder()
    position = service.call("GET", f"/projects/{phantom_project}")["latest_event_sequence"]
    reader = _reader(
        service.url, phantom_project, recorder, last_event_id=position, idle_timeout_s=60.0
    )
    reader.start()
    recorder.wait(lambda: PHASE_OPEN in recorder.phases(), "the stream to open")
    started = monotonic_ns()
    assert reader.stop(timeout_s=5.0)
    assert seconds_between(started, monotonic_ns()) < 1.0
    assert recorder.phases()[-1] == PHASE_STOPPED


def test_a_silent_stream_is_taken_for_dead_and_opened_again(
    service: Any, phantom_project: str
) -> None:
    """The service sends a keep-alive every 0.5 s here; a shorter limit makes every silence
    count as a dead connection, which the reader answers by opening the stream again."""
    recorder = Recorder()
    position = service.call("GET", f"/projects/{phantom_project}")["latest_event_sequence"]
    reader = _reader(
        service.url, phantom_project, recorder, last_event_id=position, idle_timeout_s=0.2
    )
    reader.start()
    try:
        recorder.wait(lambda: recorder.phases().count(PHASE_OPEN) >= 2, "a second connection")
    finally:
        assert reader.stop()
    assert reader.connections_opened >= 2
    assert recorder.events == []


# Addresses that are not the service --------------------------------------------------------------


def test_a_closed_port_is_retried_with_growing_waits(closed_port: int) -> None:
    recorder = Recorder()
    reader = _reader(f"http://127.0.0.1:{closed_port}", "prj_any", recorder)
    reader.start()
    try:
        recorder.wait(
            lambda: len([s for s in recorder.statuses if s.phase == PHASE_WAITING]) >= 5,
            "five failed attempts",
        )
    finally:
        assert reader.stop()
    waiting = [s for s in recorder.statuses if s.phase == PHASE_WAITING]
    assert [s.retry_in_s for s in waiting[:5]] == [0.05, 0.1, 0.2, 0.4, 0.4]
    assert [s.attempt for s in waiting[:5]] == [1, 2, 3, 4, 5]
    assert all(s.error is not None and s.error.code == CODE_SERVICE_UNREACHABLE for s in waiting)
    assert waiting[0].error is not None
    assert waiting[0].error.request_sent is False
    assert PHASE_OPEN not in recorder.phases()


def test_a_server_that_never_answers_does_not_hold_the_reader(silent_server: Any) -> None:
    recorder = Recorder()
    reader = _reader(silent_server.url, "prj_any", recorder, open_timeout_s=0.3)
    reader.start()
    try:
        waiting = recorder.wait(
            lambda: [s for s in recorder.statuses if s.phase == PHASE_WAITING], "the first timeout"
        )
        assert waiting[0].error is not None
        assert waiting[0].error.code == CODE_SERVICE_NO_ANSWER
        assert "no answer within 0.3 s" in waiting[0].error.message
    finally:
        started = monotonic_ns()
        assert reader.stop()
        assert seconds_between(started, monotonic_ns()) < 1.0


def test_a_wait_between_attempts_can_be_cut_short(closed_port: int) -> None:
    recorder = Recorder()
    reader = _reader(
        f"http://127.0.0.1:{closed_port}",
        "prj_any",
        recorder,
        backoff=Backoff(initial_s=30.0, factor=1.0, max_s=30.0),
    )
    reader.start()
    try:
        recorder.wait(lambda: PHASE_WAITING in recorder.phases(), "the first failed attempt")
        started = monotonic_ns()
        reader.reconnect_now()
        recorder.wait(lambda: recorder.phases().count(PHASE_CONNECTING) >= 2, "a second attempt")
        assert seconds_between(started, monotonic_ns()) < 2.0
    finally:
        assert reader.stop()


# Worker threads and the main-thread queue --------------------------------------------------------


def _drain_until(queue: MainThreadQueue, done: Any, timeout_s: float = 10.0) -> None:
    deadline = monotonic_ns() + int(timeout_s * 1e9)
    while not done():
        queue.drain()
        if monotonic_ns() > deadline:
            raise AssertionError("the expected results did not arrive")
        threading.Event().wait(0.005)


def test_of_news_that_replaces_itself_only_the_newest_runs() -> None:
    queue = MainThreadQueue()
    seen: list[Any] = []
    for number in range(1000):
        queue.put_latest("pose", lambda number=number: seen.append(number))
    queue.put(lambda: seen.append("answer"))
    assert queue.pending() == 2
    assert queue.drain() == 2
    assert seen == [999, "answer"]
    queue.put_latest("pose", lambda: seen.append(1000))  # a new one after that is queued again
    assert queue.drain() == 1
    assert seen[-1] == 1000


def test_a_drain_ends_in_time_although_every_item_brings_the_next() -> None:
    queue = MainThreadQueue()
    ran: list[int] = []

    def slow() -> None:
        time.sleep(0.02)
        ran.append(1)
        queue.put(slow)

    queue.put(slow)
    started = time.monotonic()
    queue.drain(budget_s=0.05)
    assert time.monotonic() - started < 1.0
    assert 1 <= len(ran) <= 4


def test_results_are_applied_only_by_the_thread_that_drains() -> None:
    queue = MainThreadQueue()
    runner = TaskRunner(queue.put)
    worked_on: list[int] = []
    applied_on: list[int] = []
    results: list[int] = []

    def work() -> int:
        worked_on.append(threading.get_ident())
        return 6 * 7

    def apply(value: int) -> None:
        applied_on.append(threading.get_ident())
        results.append(value)

    assert runner.submit(work, apply, lambda error: results.append(-1))
    deadline = monotonic_ns() + 5 * 10**9
    while queue.pending() == 0 and monotonic_ns() < deadline:
        threading.Event().wait(0.005)
    assert results == []  # nothing is applied before the main thread drains
    assert queue.drain() == 1
    assert results == [42]
    assert applied_on == [threading.get_ident()]
    assert worked_on != applied_on
    assert runner.stop()


def test_service_errors_and_defects_are_both_delivered_as_errors() -> None:
    queue = MainThreadQueue()
    runner = TaskRunner(queue.put)
    errors: list[ApiError] = []

    def refused() -> None:
        raise ApiError("REVISION_CONFLICT", "stale", affected="target:T1", http_status=409)

    def defect() -> None:
        raise KeyError("missing_field")

    runner.submit(refused, lambda value: None, errors.append)
    runner.submit(defect, lambda value: None, errors.append)
    _drain_until(queue, lambda: len(errors) == 2)
    codes = sorted(error.code for error in errors)
    assert codes == [CODE_MODULE_ERROR, "REVISION_CONFLICT"]
    module_error = next(error for error in errors if error.code == CODE_MODULE_ERROR)
    assert "KeyError" in module_error.message
    assert "missing_field" in module_error.details["traceback"]
    assert module_error.origin == "client"
    assert runner.stop()


def test_a_keyed_task_is_dropped_while_the_same_key_is_in_flight() -> None:
    queue = MainThreadQueue()
    runner = TaskRunner(queue.put)
    release = threading.Event()
    results: list[str] = []

    def slow() -> str:
        release.wait(10)
        return "first"

    assert runner.submit(slow, results.append, lambda error: None, key="health")
    assert runner.busy("health")
    assert not runner.submit(lambda: "second", results.append, lambda error: None, key="health")
    assert runner.submit(lambda: "other", results.append, lambda error: None, key="project")
    _drain_until(queue, lambda: results == ["other"])  # a slow task does not hold the others
    release.set()
    _drain_until(queue, lambda: len(results) == 2)
    assert results == ["other", "first"]
    assert not runner.busy("health")
    assert runner.submit(lambda: "third", results.append, lambda error: None, key="health")
    _drain_until(queue, lambda: len(results) == 3)
    assert runner.in_flight == 0
    assert runner.stop()


def test_drain_takes_a_bounded_number_and_keeps_the_order() -> None:
    queue = MainThreadQueue()
    seen: list[int] = []
    for number in range(7):
        queue.put(lambda number=number: seen.append(number))
    assert queue.drain(limit=3) == 3
    assert seen == [0, 1, 2]
    assert queue.pending() == 4
    assert queue.drain() == 4
    assert seen == list(range(7))
    assert queue.drain() == 0


def test_a_stopped_runner_takes_no_work_and_delivers_nothing_more() -> None:
    queue = MainThreadQueue()
    runner = TaskRunner(queue.put, workers=2)
    started, release = threading.Event(), threading.Event()
    results: list[str] = []
    stopped: list[bool] = []

    def slow() -> str:
        started.set()
        release.wait(10)
        return "late"

    assert runner.submit(slow, results.append, lambda error: None)
    assert started.wait(5)
    stopper = threading.Thread(target=lambda: stopped.append(runner.stop()))
    stopper.start()
    deadline = monotonic_ns() + 5 * 10**9
    while runner.submit(lambda: None, lambda value: None, lambda error: None):
        assert monotonic_ns() < deadline, "the runner kept taking work after stop()"
    release.set()
    stopper.join(timeout=10)
    assert stopped == [True]
    queue.drain()
    assert results == []
    assert not runner.submit(lambda: "refused", results.append, lambda error: None)
