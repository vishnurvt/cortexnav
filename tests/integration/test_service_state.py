"""The service's building blocks, driven in-process: state database, job rules, settings.

These tests use the real SQLite file, the real project store and real processes; only the
HTTP layer is left out.
"""

from __future__ import annotations

import contextlib
import os
import signal
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

import psutil
import pytest
from pydantic import ValidationError

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import EVENT_PAYLOAD_MAX_BYTES, ErrorInfo, Event, Job, JobKind, JobState
from mri_robot_core.project import job_temp_dir, read_project
from mri_robot_service.config import ENVIRONMENT_VARIABLES, Settings
from mri_robot_service.database import StateDatabase, read_job_record
from mri_robot_service.engine import JobEngine
from mri_robot_service.events import format_sse
from mri_robot_service.jobs import (
    ALLOWED_TRANSITIONS,
    SUMMARY_MAX_BYTES,
    JobContext,
    JobRegistry,
    JobResult,
    OutputFile,
    resolve_callable,
)
from mri_robot_service.project_registry import ProjectRegistry

NOW = "2026-03-04T09:30:00.125000Z"
REPO = Path(__file__).resolve().parents[2]

# The rules, written out here independently of the table in the service.
EXPECTED_TRANSITIONS = {
    "QUEUED": {"RUNNING", "CANCELLED", "FAILED", "INTERRUPTED"},
    "RUNNING": {"CANCEL_REQUESTED", "SUCCEEDED", "FAILED", "INTERRUPTED"},
    "CANCEL_REQUESTED": {"CANCELLED", "FAILED", "INTERRUPTED"},
    "CANCELLED": set(),
    "SUCCEEDED": set(),
    "FAILED": set(),
    "INTERRUPTED": set(),
}
PATH_TO = {
    "QUEUED": [],
    "RUNNING": ["RUNNING"],
    "CANCEL_REQUESTED": ["RUNNING", "CANCEL_REQUESTED"],
    "CANCELLED": ["CANCELLED"],
    "SUCCEEDED": ["RUNNING", "SUCCEEDED"],
    "FAILED": ["RUNNING", "FAILED"],
    "INTERRUPTED": ["INTERRUPTED"],
}
FAILURE = ErrorInfo(
    code=ErrorCode.REGISTRATION_FAILED,
    message="The optimiser diverged at level 2 of 3.",
    affected="image_registration",
    recoverable=True,
    action="Run it again.",
)


def new_job(job_id: str = "job_a", project_id: str = "prj_a") -> Job:
    return Job(
        id=job_id,
        project_id=project_id,
        kind=JobKind.REPORT,
        state=JobState.QUEUED,
        input_revisions={"targets": 2, "volume:vol_t1": 1},
        parameters={"seed": 3, "levels": [4, 2, 1]},
        created_utc=NOW,
        updated_utc=NOW,
        trace_id="trace-a",
    )


def move(database: StateDatabase, job_id: str, state: str) -> Job:
    target = JobState(state)
    return database.transition_job(
        job_id,
        target,
        reason=f"to {state}",
        error=FAILURE if target is JobState.FAILED else None,
        output_ids={"report": "report-1"} if target is JobState.SUCCEEDED else None,
        artifact_ids=["art_1"] if target is JobState.SUCCEEDED else None,
    )


@pytest.fixture
def database(tmp_path):
    opened = StateDatabase(tmp_path / "home" / "state.sqlite")
    yield opened
    opened.close()


# --------------------------------------------------------------------------------------
# Job states
# --------------------------------------------------------------------------------------


def test_the_states_are_exactly_the_seven_of_the_requirements():
    assert [state.value for state in JobState] == [
        "QUEUED",
        "RUNNING",
        "CANCEL_REQUESTED",
        "CANCELLED",
        "SUCCEEDED",
        "FAILED",
        "INTERRUPTED",
    ]
    assert {
        state.value: {target.value for target in targets}
        for state, targets in ALLOWED_TRANSITIONS.items()
    } == EXPECTED_TRANSITIONS


@pytest.mark.parametrize("current", list(EXPECTED_TRANSITIONS))
@pytest.mark.parametrize("requested", list(EXPECTED_TRANSITIONS))
def test_every_state_change_is_allowed_or_refused_by_the_rules(database, current, requested):
    database.insert_job(new_job(), handler="json:dumps", committer=None)
    for step in PATH_TO[current]:
        move(database, "job_a", step)
    before = database.get_job("job_a")
    history_before = database.job_transitions("job_a")
    events_before = database.latest_event_sequence()
    assert before.state.value == current

    if requested in EXPECTED_TRANSITIONS[current]:
        after = move(database, "job_a", requested)

        assert after.state.value == requested
        assert database.get_job("job_a") == after
        history = database.job_transitions("job_a")
        assert len(history) == len(history_before) + 1
        assert (history[-1].from_state.value, history[-1].to_state.value) == (current, requested)
        assert history[-1].reason == f"to {requested}"
        # Exactly one event announces the change, and the transition row points at it.
        assert database.latest_event_sequence() == events_before + 1
        assert history[-1].event_sequence == events_before + 1
        event = database.events_after("prj_a", events_before, 10)[0]
        assert event.type == "job.state_changed"
        assert event.job_id == "job_a"
        assert event.trace_id == "trace-a"
        assert (event.payload["from_state"], event.payload["to_state"]) == (current, requested)
        assert after.state.is_terminal == (after.finished_utc is not None)
    else:
        with pytest.raises(CortexNavError) as refused:
            move(database, "job_a", requested)

        assert refused.value.code is ErrorCode.INVALID_STATE
        assert refused.value.http_status == 409
        assert refused.value.details == {"state": current, "requested_state": requested}
        assert database.get_job("job_a") == before
        assert database.job_transitions("job_a") == history_before
        assert database.latest_event_sequence() == events_before


def test_each_state_keeps_what_the_job_model_requires(database):
    database.insert_job(new_job(), handler="json:dumps", committer=None)
    queued = database.get_job("job_a")
    assert (queued.started_utc, queued.finished_utc, queued.error) == (None, None, None)

    running = move(database, "job_a", "RUNNING")
    assert running.started_utc is not None
    assert running.finished_utc is None

    cancelling = move(database, "job_a", "CANCEL_REQUESTED")
    assert cancelling.cancel_requested_utc is not None
    assert cancelling.finished_utc is None

    cancelled = move(database, "job_a", "CANCELLED")
    assert cancelled.cancel_requested_utc == cancelling.cancel_requested_utc
    assert cancelled.finished_utc is not None
    assert cancelled.output_ids == {}

    database.insert_job(new_job("job_b"), handler="json:dumps", committer=None)
    move(database, "job_b", "RUNNING")
    succeeded = move(database, "job_b", "SUCCEEDED")
    assert succeeded.progress == 1.0
    assert succeeded.output_ids == {"report": "report-1"}
    assert succeeded.artifact_ids == ("art_1",)
    assert succeeded.input_revisions == {"targets": 2, "volume:vol_t1": 1}
    assert succeeded.parameters == {"seed": 3, "levels": [4, 2, 1]}

    database.insert_job(new_job("job_c"), handler="json:dumps", committer=None)
    move(database, "job_c", "RUNNING")
    failed = move(database, "job_c", "FAILED")
    assert failed.error == FAILURE
    assert failed.output_ids == {}


def test_a_failure_needs_its_error_and_nothing_else_may_carry_one(database):
    database.insert_job(new_job(), handler="json:dumps", committer=None)
    move(database, "job_a", "RUNNING")

    with pytest.raises(CortexNavError) as without:
        database.transition_job("job_a", JobState.FAILED)
    with pytest.raises(CortexNavError) as with_error:
        database.transition_job("job_a", JobState.SUCCEEDED, error=FAILURE)

    assert without.value.code is ErrorCode.INTERNAL
    assert with_error.value.code is ErrorCode.INTERNAL
    assert database.get_job("job_a").state is JobState.RUNNING
    assert len(database.job_transitions("job_a")) == 2


def test_a_new_job_must_be_queued_and_unknown_jobs_are_not_found(database):
    running = new_job().updated(state="RUNNING", started_utc=NOW)

    with pytest.raises(CortexNavError) as not_queued:
        database.insert_job(running, handler="json:dumps", committer=None)
    with pytest.raises(CortexNavError) as unknown:
        database.transition_job("job_nowhere", JobState.RUNNING)
    with pytest.raises(CortexNavError) as missing:
        database.get_job("job_nowhere")

    assert not_queued.value.code is ErrorCode.INVALID_STATE
    assert unknown.value.code is ErrorCode.NOT_FOUND
    assert missing.value.code is ErrorCode.NOT_FOUND
    assert missing.value.affected == "job:job_nowhere"
    assert database.latest_event_sequence() == 0


def test_a_state_change_its_history_and_its_event_are_one_transaction(database, monkeypatch):
    database.insert_job(new_job(), handler="json:dumps", committer=None)
    before = database.latest_event_sequence()
    announced = []
    database.add_listener(announced.append)

    def fail(*_arguments, **_named):
        raise RuntimeError("the disk is full")

    with monkeypatch.context() as patch:
        patch.setattr(StateDatabase, "_insert_event", staticmethod(fail))
        with pytest.raises(RuntimeError, match="the disk is full"):
            database.transition_job("job_a", JobState.RUNNING)

    # The event could not be written, so neither the state nor the history changed.
    assert database.get_job("job_a").state is JobState.QUEUED
    assert len(database.job_transitions("job_a")) == 1
    assert database.latest_event_sequence() == before
    assert announced == []
    # The database is usable afterwards, and now the change goes through whole.
    assert database.transition_job("job_a", JobState.RUNNING).state is JobState.RUNNING
    assert [event.type for event in announced] == ["job.state_changed"]
    assert database.job_transitions("job_a")[-1].event_sequence == announced[0].sequence


def test_listeners_are_called_after_the_commit(database):
    seen_inside_listener = []
    database.add_listener(
        lambda event: seen_inside_listener.append(
            [stored.sequence for stored in database.events_after(event.project_id, 0, 100)]
        )
    )

    database.insert_job(new_job(), handler="json:dumps", committer=None)
    database.transition_job("job_a", JobState.RUNNING)

    # Each listener call could already read its own event from the table.
    assert seen_inside_listener == [[1], [1, 2]]


def test_queued_jobs_are_claimed_once_in_order_and_a_cancelled_one_never(database):
    for name in ("job_1", "job_2", "job_3"):
        database.insert_job(new_job(name), handler=f"handlers:{name}", committer="handlers:commit")
    database.transition_job("job_1", JobState.CANCELLED)

    claimed = [database.claim_next_queued() for _ in range(3)]

    assert [None if record is None else record.job.id for record in claimed] == [
        "job_2",
        "job_3",
        None,
    ]
    assert claimed[0].job.state is JobState.RUNNING
    assert claimed[0].handler == "handlers:job_2"
    assert claimed[0].committer == "handlers:commit"
    assert database.get_job("job_1").started_utc is None
    assert database.count_jobs(JobState.QUEUED) == 0
    assert [record.job.id for record in database.unfinished_jobs()] == ["job_2", "job_3"]


def test_claims_from_many_threads_never_start_a_job_twice(database):
    for index in range(40):
        database.insert_job(new_job(f"job_{index:02d}"), handler="json:dumps", committer=None)
    claimed: list[str] = []
    lock = threading.Lock()

    def claim() -> None:
        while (record := database.claim_next_queued()) is not None:
            with lock:
                claimed.append(record.job.id)

    threads = [threading.Thread(target=claim) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(claimed) == [f"job_{index:02d}" for index in range(40)]
    assert all(len(database.job_transitions(job_id)) == 2 for job_id in claimed)


def test_progress_is_recorded_only_while_the_job_runs(database):
    database.insert_job(new_job(), handler="json:dumps", committer=None)
    assert database.update_progress("job_a", 0.5, "too early") is None
    move(database, "job_a", "RUNNING")
    events_before = database.latest_event_sequence()

    updated = database.update_progress("job_a", 0.375, "level 2 of 3")

    assert (updated.progress, updated.progress_message) == (0.375, "level 2 of 3")
    event = database.events_after("prj_a", events_before, 10)[0]
    assert event.type == "job.progress"
    assert event.payload == {"progress": 0.375, "message": "level 2 of 3"}
    move(database, "job_a", "CANCEL_REQUESTED")
    assert database.update_progress("job_a", 0.9, "too late") is None
    assert database.get_job("job_a").progress == 0.375
    assert database.update_progress("job_nowhere", 0.5, "") is None


# --------------------------------------------------------------------------------------
# Events
# --------------------------------------------------------------------------------------


def test_events_are_appended_with_growing_sequence_numbers_and_read_per_project(database):
    first = database.append_event("prj_a", "target.created", {"target_id": "T1"}, trace_id="t-1")
    other = database.append_event("prj_b", "project.saved", {"generation": 4})
    second = database.append_event("prj_a", "target.deleted", {"target_id": "T1"}, job_id="job_z")

    assert [first.sequence, other.sequence, second.sequence] == [1, 2, 3]
    assert database.events_after("prj_a", 0, 10) == [first, second]
    assert database.events_after("prj_a", 1, 10) == [second]
    assert database.events_after("prj_a", 3, 10) == []
    assert database.events_after("prj_a", 0, 1) == [first]
    assert database.events_after("prj_b", 0, 10) == [other]
    assert database.latest_event_sequence("prj_a") == 3
    assert database.latest_event_sequence("prj_b") == 2
    assert database.latest_event_sequence("prj_none") == 0
    assert first.timestamp_utc.endswith("Z")
    assert (first.trace_id, second.job_id) == ("t-1", "job_z")
    assert database.emitted_monotonic_ns(1) <= database.emitted_monotonic_ns(3)
    assert database.emitted_monotonic_ns(99) is None


def test_an_oversized_or_misnamed_event_is_refused_and_not_stored(database):
    too_big = {"text": "x" * EVENT_PAYLOAD_MAX_BYTES}

    with pytest.raises(ValidationError, match="the limit is 65536"):
        database.append_event("prj_a", "target.created", too_big)
    with pytest.raises(ValidationError):
        database.append_event("prj_a", "Target Created", {})
    with pytest.raises(ValidationError):
        Event(sequence=1, timestamp_utc=NOW, project_id="prj_a", type="a.b", payload=too_big)

    assert database.latest_event_sequence() == 0
    largest = {"text": "x" * (EVENT_PAYLOAD_MAX_BYTES - len('{"text":""}'))}
    assert database.append_event("prj_a", "target.created", largest).sequence == 1


def test_sequence_numbers_continue_after_the_database_is_reopened(tmp_path):
    path = tmp_path / "state.sqlite"
    first = StateDatabase(path)
    first.append_event("prj_a", "project.created", {})
    first.insert_job(new_job(), handler="json:dumps", committer=None)
    first.close()

    second = StateDatabase(path)
    try:
        assert second.journal_mode() == "wal"
        assert second.latest_event_sequence() == 2
        assert second.append_event("prj_a", "project.saved", {}).sequence == 3
        assert second.get_job("job_a").state is JobState.QUEUED
        # Readings of the previous process are not known to this one.
        assert second.emitted_monotonic_ns(1) is None
    finally:
        second.close()


def test_a_frame_of_the_stream_has_id_type_clock_reading_and_one_line_of_json():
    event = Event(
        sequence=41,
        timestamp_utc=NOW,
        project_id="prj_a",
        job_id="job_a",
        type="job.progress",
        payload={"progress": 0.4, "message": "line one\nline two"},
        trace_id="trace-a",
    )

    frame = format_sse(event, 73420019331245).decode()
    replayed = format_sse(event).decode()

    lines = frame.split("\n")
    assert lines[:3] == ["id: 41", "event: job.progress", "emitted-ns: 73420019331245"]
    assert lines[3].startswith("data: {")
    assert lines[4:] == ["", ""]
    assert Event.model_validate_json(lines[3].removeprefix("data: ")) == event
    assert "emitted-ns" not in replayed
    assert replayed.count("\n") == 4


# --------------------------------------------------------------------------------------
# The database file
# --------------------------------------------------------------------------------------


def test_a_database_of_another_schema_is_refused(tmp_path):
    path = tmp_path / "state.sqlite"
    StateDatabase(path).close()
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE meta SET value = '999' WHERE key = 'schema_version'")

    with pytest.raises(CortexNavError) as refused:
        StateDatabase(path)

    assert refused.value.code is ErrorCode.INVALID_STATE
    assert refused.value.recoverable is False
    assert "999" in refused.value.message


def test_a_worker_reads_its_job_without_write_access(database, tmp_path):
    database.register_project(
        project_id="prj_a", name="Study", path=tmp_path / "study", created_utc=NOW
    )
    database.insert_job(new_job(), handler="handlers:run", committer="handlers:commit")

    record, project = read_job_record(database.path, "job_a")

    assert record.job == database.get_job("job_a")
    assert (record.handler, record.committer) == ("handlers:run", "handlers:commit")
    assert project.path == tmp_path / "study"
    with pytest.raises(CortexNavError) as missing:
        read_job_record(database.path, "job_nowhere")
    assert missing.value.code is ErrorCode.NOT_FOUND
    connection = sqlite3.connect(f"file:{database.path}?mode=ro", uri=True)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        connection.execute("DELETE FROM jobs")
    connection.close()


def test_the_project_index_keeps_one_entry_per_directory(database, tmp_path):
    database.register_project(project_id="prj_a", name="A", path=tmp_path / "a", created_utc=NOW)
    database.register_project(project_id="prj_b", name="B", path=tmp_path / "b", created_utc=NOW)

    # The same project from a new place, then another project in the old place of the first.
    database.register_project(project_id="prj_a", name="A2", path=tmp_path / "c", created_utc=NOW)
    database.register_project(project_id="prj_d", name="D", path=tmp_path / "b", created_utc=NOW)

    listed = {record.id: (record.name, record.path) for record in database.list_projects()}
    assert listed == {"prj_a": ("A2", tmp_path / "c"), "prj_d": ("D", tmp_path / "b")}
    assert database.project_at_path(tmp_path / "b").id == "prj_d"
    assert database.project_at_path(tmp_path / "a") is None
    assert database.get_project("prj_b") is None


# --------------------------------------------------------------------------------------
# Handlers
# --------------------------------------------------------------------------------------


def test_the_registry_maps_kinds_to_importable_functions():
    registry = JobRegistry()
    assert registry.kinds() == ()
    registry.register(JobKind.REPORT, "json:dumps", committer="json:loads")
    registry.register(JobKind.VOLUME_IMPORT, "os.path:join")

    assert registry.kinds() == (JobKind.VOLUME_IMPORT, JobKind.REPORT)
    assert registry.has(JobKind.REPORT)
    assert not registry.has(JobKind.ROBOT_PLAN)
    assert registry.get(JobKind.REPORT).committer == "json:loads"
    assert registry.get(JobKind.VOLUME_IMPORT).committer is None
    with pytest.raises(CortexNavError) as twice:
        registry.register(JobKind.REPORT, "json:dump")
    assert twice.value.code is ErrorCode.INVALID_STATE
    assert registry.register(JobKind.REPORT, "json:dump", replace=True).handler == "json:dump"
    with pytest.raises(CortexNavError) as unknown:
        registry.get(JobKind.ROBOT_PLAN)
    assert unknown.value.code is ErrorCode.INVALID_INPUT
    assert "robot_plan" in unknown.value.message
    for malformed in ("json.dumps", "json:", ":dumps", "a:b:c"):
        with pytest.raises(CortexNavError) as refused:
            registry.register(JobKind.ROBOT_PLAN, malformed)
        assert refused.value.code is ErrorCode.INTERNAL


def test_a_handler_path_resolves_to_a_function_or_fails_clearly():
    assert resolve_callable("os.path:join") is os.path.join
    assert resolve_callable("json:JSONEncoder.encode") is __import__("json").JSONEncoder.encode

    for path, reason in [
        ("no_such_module_anywhere:run", "cannot be imported"),
        ("json:no_such_function", "has no attribute"),
        ("math:pi", "does not name a function"),
        ("json.dumps", "must have the form"),
    ]:
        with pytest.raises(CortexNavError) as failed:
            resolve_callable(path)
        assert failed.value.code is ErrorCode.INTERNAL
        assert reason in failed.value.message
        assert failed.value.details == {"path": path}


@pytest.mark.parametrize(
    "path", ["", "/etc/passwd", "../outside.bin", "a/../../b", "a\\b", "./a", "a//b", "a/./b"]
)
def test_an_output_file_must_stay_inside_the_jobs_temporary_directory(path):
    with pytest.raises(ValidationError, match="relative path inside"):
        OutputFile(role="answer", relative_path=path, media_type="text/plain", extension="txt")


def test_a_result_summary_is_small_and_bulk_goes_in_data():
    kept = JobResult(
        files=(
            OutputFile(
                role="answer", relative_path="out/a.json", media_type="text/plain", extension="json"
            ),
        ),
        data={"bulk": "x" * (SUMMARY_MAX_BYTES * 4)},
        summary={"fre_rms_m": 0.00031},
    )

    assert JobResult.model_validate_json(kept.model_dump_json()) == kept
    with pytest.raises(ValidationError, match="the limit is 16384"):
        JobResult(summary={"bulk": "x" * SUMMARY_MAX_BYTES})


class RecordingReporter:
    def __init__(self) -> None:
        self.progress_calls: list[tuple[float, str]] = []
        self.messages: list[str] = []

    def progress(self, fraction: float, message: str) -> None:
        self.progress_calls.append((fraction, message))

    def log(self, message: str) -> None:
        self.messages.append(message)


def test_the_handler_context_gives_read_access_progress_and_a_cancellation_check(tmp_path):
    settings = Settings.build(home=tmp_path / "home")
    database = StateDatabase(settings.state_database_path)
    try:
        store = ProjectRegistry(settings, database).create("Study", "prj_ctx")
    finally:
        database.close()
    reporter = RecordingReporter()
    cancel = threading.Event()
    job = new_job(project_id="prj_ctx")
    context = JobContext(
        job=job,
        project=read_project(store.directory),
        temp_dir=job_temp_dir(store.directory, job.id),
        reporter=reporter,
        cancel_event=cancel,
    )

    assert (context.job_id, context.project_id, context.kind) == (
        "job_a",
        "prj_ctx",
        JobKind.REPORT,
    )
    assert context.trace_id == "trace-a"
    assert dict(context.inputs) == {"targets": 2, "volume:vol_t1": 1}
    assert dict(context.parameters) == {"seed": 3, "levels": [4, 2, 1]}
    assert context.project.manifest.project_id == "prj_ctx"
    assert context.temp_dir == store.directory / "tmp" / "jobs" / "job_a"
    with pytest.raises(TypeError):
        context.inputs["targets"] = 9
    with pytest.raises(TypeError):
        context.parameters["seed"] = 9
    for fraction in (-0.5, 0.25, 7):
        context.report_progress(fraction, "step")
    context.log("a note")
    assert reporter.progress_calls == [(0.0, "step"), (0.25, "step"), (1.0, "step")]
    assert reporter.messages == ["a note"]

    assert context.cancel_requested() is False
    context.raise_if_cancelled()
    cancel.set()
    assert context.cancel_requested() is True
    with pytest.raises(CortexNavError) as cancelled:
        context.raise_if_cancelled()
    assert cancelled.value.code is ErrorCode.JOB_CANCELLED
    assert cancelled.value.affected == "job:job_a"


# --------------------------------------------------------------------------------------
# Recovery at start-up
# --------------------------------------------------------------------------------------


_DETACH = (
    "import subprocess, sys;"
    "command = [sys.executable, '-c', 'import time; time.sleep(600)', *sys.argv[1:]];"
    "quiet = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL);"
    "child = subprocess.Popen(command, start_new_session=True, **quiet);"
    "print(child.pid)"
)


def detached_sleeper(*markers: str) -> int:
    """Start a sleeping process that is not a child of this one; return its pid.

    A worker left behind by a crashed service is never a child of the next service, so the
    stand-in is started through an intermediate process that exits at once.
    """
    done = subprocess.run(
        [sys.executable, "-c", _DETACH, *markers], capture_output=True, text=True, check=True
    )
    return int(done.stdout)


def stop_if_running(pid: int) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)


def test_start_up_interrupts_unfinished_jobs_kills_a_leftover_worker_and_clears_its_files(
    tmp_path,
):
    settings = Settings.build(home=tmp_path / "home")
    database = StateDatabase(settings.state_database_path)
    registry = JobRegistry()
    registry.register(JobKind.REPORT, "json:dumps")
    projects = ProjectRegistry(settings, database)
    store = projects.create("Study", "prj_a")
    for name in ("job_orphan", "job_reused_pid", "job_no_worker", "job_queued", "job_done"):
        database.insert_job(new_job(name), handler="json:dumps", committer=None)
    for _ in range(3):
        database.claim_next_queued()
    database.insert_job(new_job("job_finished"), handler="json:dumps", committer=None)
    # A worker of the previous service that is somehow still alive, and an unrelated process
    # that now happens to have the pid another job recorded.
    orphan = detached_sleeper("mri_robot_service.worker", "--job-id", "job_orphan")
    bystander = detached_sleeper("something-else", "--job-id", "job_reused_pid")
    try:
        database.set_worker_pid("job_orphan", orphan)
        database.set_worker_pid("job_reused_pid", bystander)
        leftover = job_temp_dir(store.directory, "job_orphan")
        leftover.mkdir(parents=True)
        (leftover / "partial.bin").write_bytes(b"half of a result")
        database.transition_job("job_done", JobState.CANCELLED)
        events_before = database.latest_event_sequence()

        interrupted = JobEngine(settings, database, projects, registry).start()

        assert sorted(job.id for job in interrupted) == [
            "job_finished",
            "job_no_worker",
            "job_orphan",
            "job_queued",
            "job_reused_pid",
        ]
        assert all(job.state is JobState.INTERRUPTED for job in interrupted)
        assert all(job.finished_utc is not None and not job.artifact_ids for job in interrupted)
        reasons = {job.id: database.job_transitions(job.id)[-1].reason for job in interrupted}
        assert reasons["job_orphan"] == "the service restarted while the job was RUNNING"
        assert reasons["job_queued"] == "the service restarted while the job was QUEUED"
        assert database.get_job("job_done").state is JobState.CANCELLED
        assert database.latest_event_sequence() == events_before + 5
        # The leftover worker was killed; the unrelated process was left alone.
        assert not psutil.pid_exists(orphan)
        assert psutil.Process(bystander).is_running()
        assert not leftover.exists()
        assert database.unfinished_jobs() == []
        # A second start finds nothing to do.
        assert JobEngine(settings, database, projects, registry).start() == []
    finally:
        stop_if_running(orphan)
        stop_if_running(bystander)
        database.close()


def test_a_closing_engine_accepts_no_new_job(tmp_path):
    settings = Settings.build(home=tmp_path / "home")
    database = StateDatabase(settings.state_database_path)
    try:
        registry = JobRegistry()
        registry.register(JobKind.REPORT, "json:dumps")
        projects = ProjectRegistry(settings, database)
        projects.create("Study", "prj_a")
        engine = JobEngine(settings, database, projects, registry)
        with pytest.raises(CortexNavError) as no_handler:
            engine.submit(project_id="prj_a", kind=JobKind.ROBOT_PLAN)
        with pytest.raises(CortexNavError) as not_json:
            engine.submit(project_id="prj_a", kind=JobKind.REPORT, parameters={"x": float("nan")})

        engine.shutdown()
        with pytest.raises(CortexNavError) as closing:
            engine.submit(project_id="prj_a", kind=JobKind.REPORT)

        assert no_handler.value.code is ErrorCode.INVALID_INPUT
        assert not_json.value.code is ErrorCode.INVALID_INPUT
        assert closing.value.code is ErrorCode.INVALID_STATE
        assert database.list_jobs("prj_a") == []
    finally:
        database.close()


# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------


def test_settings_default_to_loopback_and_a_home_under_the_users_data_directory():
    settings = Settings.from_env({})

    assert settings.home == Path.home() / ".local" / "share" / "cortexnav"
    assert (settings.host, settings.port) == ("127.0.0.1", 8765)
    assert settings.bridge_url == "http://127.0.0.1:8766"
    assert (settings.bridge_connect_timeout_s, settings.bridge_timeout_s) == (0.5, 5.0)
    assert settings.data_roots == ()
    assert settings.allow_non_loopback is False
    assert settings.max_workers >= 1
    assert settings.state_database_path == settings.home / "state.sqlite"
    assert settings.projects_dir == settings.home / "projects"
    assert settings.job_logs_dir == settings.home / "logs" / "jobs"


def test_settings_are_read_from_the_environment_once(tmp_path):
    roots = os.pathsep.join([str(tmp_path / "scans"), str(tmp_path / "phantoms"), " "])
    settings = Settings.from_env(
        {
            "CORTEXNAV_HOME": str(tmp_path / "home"),
            "CORTEXNAV_DATA_ROOTS": roots,
            "CORTEXNAV_HOST": "::1",
            "CORTEXNAV_PORT": "9001",
            "CORTEXNAV_BRIDGE_URL": "http://localhost:9002",
            "CORTEXNAV_BRIDGE_CONNECT_TIMEOUT_S": "0.2",
            "CORTEXNAV_BRIDGE_TIMEOUT_S": "8",
            "CORTEXNAV_MAX_WORKERS": "3",
            "CORTEXNAV_CANCEL_GRACE_S": "2.5",
            "CORTEXNAV_TERMINATE_GRACE_S": "1",
            "CORTEXNAV_SHUTDOWN_GRACE_S": "0.25",
            "CORTEXNAV_SSE_KEEPALIVE_S": "4",
            "CORTEXNAV_ARTIFACT_INLINE_MAX_BYTES": "1024",
            "CORTEXNAV_VERIFY_ON_OPEN": "presence",
            "CORTEXNAV_LOG_LEVEL": "DEBUG",
            "CORTEXNAV_ALLOW_NON_LOOPBACK": "no",
            "CORTEXNAV_SOMETHING_ELSE": "ignored",
            "HOME": "/elsewhere",
        }
    )

    assert settings.home == tmp_path / "home"
    assert settings.data_roots == (tmp_path / "scans", tmp_path / "phantoms")
    assert (settings.host, settings.port) == ("::1", 9001)
    assert settings.bridge_url == "http://localhost:9002"
    assert (settings.bridge_connect_timeout_s, settings.bridge_timeout_s) == (0.2, 8.0)
    assert settings.max_workers == 3
    assert (settings.cancel_grace_s, settings.terminate_grace_s) == (2.5, 1.0)
    assert (settings.shutdown_grace_s, settings.sse_keepalive_s) == (0.25, 4.0)
    assert settings.artifact_inline_max_bytes == 1024
    assert settings.verify_on_open.value == "presence"
    assert settings.log_level == "DEBUG"
    assert settings.bind_warning is None
    assert set(ENVIRONMENT_VARIABLES.values()) <= set(Settings.model_fields)


@pytest.mark.parametrize(
    ("variable", "value", "field"),
    [
        ("CORTEXNAV_HOME", "relative/home", "home"),
        ("CORTEXNAV_DATA_ROOTS", "relative-root", "data_roots"),
        ("CORTEXNAV_HOST", "0.0.0.0", "host"),
        ("CORTEXNAV_HOST", "192.168.1.20", "host"),
        ("CORTEXNAV_HOST", "example.org", "host"),
        ("CORTEXNAV_PORT", "70000", "port"),
        ("CORTEXNAV_PORT", "http", "port"),
        ("CORTEXNAV_BRIDGE_URL", "http://192.168.1.20:8766", "bridge_url"),
        ("CORTEXNAV_BRIDGE_URL", "https://127.0.0.1:8766", "bridge_url"),
        ("CORTEXNAV_BRIDGE_TIMEOUT_S", "0", "bridge_timeout_s"),
        ("CORTEXNAV_BRIDGE_CONNECT_TIMEOUT_S", "soon", "bridge_connect_timeout_s"),
        ("CORTEXNAV_MAX_WORKERS", "0", "max_workers"),
        ("CORTEXNAV_CANCEL_GRACE_S", "-1", "cancel_grace_s"),
        ("CORTEXNAV_SSE_KEEPALIVE_S", "0", "sse_keepalive_s"),
        ("CORTEXNAV_VERIFY_ON_OPEN", "sometimes", "verify_on_open"),
        ("CORTEXNAV_LOG_LEVEL", "chatty", "log_level"),
        ("CORTEXNAV_ALLOW_NON_LOOPBACK", "maybe", "allow_non_loopback"),
    ],
)
def test_an_unusable_setting_is_refused_with_its_variable_named(tmp_path, variable, value, field):
    with pytest.raises(CortexNavError) as refused:
        Settings.from_env({"CORTEXNAV_HOME": str(tmp_path), variable: value})

    assert refused.value.code is ErrorCode.INVALID_INPUT
    assert refused.value.affected == f"settings.{field}"
    assert variable in refused.value.action


def test_binding_beyond_loopback_takes_the_explicit_setting(tmp_path):
    settings = Settings.from_env(
        {
            "CORTEXNAV_HOME": str(tmp_path),
            "CORTEXNAV_HOST": "0.0.0.0",
            "CORTEXNAV_ALLOW_NON_LOOPBACK": "1",
        }
    )

    assert settings.host == "0.0.0.0"
    assert "reachable from other machines" in settings.bind_warning


def test_every_environment_variable_is_documented():
    documentation = (REPO / "docs" / "service.md").read_text(encoding="utf-8")

    for variable in ENVIRONMENT_VARIABLES:
        assert f"`{variable}`" in documentation, variable
