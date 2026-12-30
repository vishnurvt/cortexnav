"""The service's state database: jobs, job transitions, events and the project index.

One SQLite file in WAL mode under ``CORTEXNAV_HOME``. The service process is the only
writer. It holds a single connection, and every statement runs under one lock, so API
threads and job supervisors can call in freely without ever interleaving a transaction. Job
workers never write here: they read their job specification through a separate read-only
connection (:func:`read_job_record`) and report back to the service over a pipe.

A job's state change, the row in ``job_transitions`` and the event that announces it are
written in one transaction: either all three exist or none does.

Timestamps stored here are UTC display strings. The monotonic reading kept for each event of
the current session lives in memory only; it is never stored.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from pydantic import JsonValue

from mri_robot_core.clock import monotonic_ns, utc_now_iso
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import ErrorInfo, Event, Job, JobKind, JobState
from mri_robot_service.jobs import UNFINISHED_STATES, require_transition

__all__ = [
    "SCHEMA_VERSION",
    "JobRecord",
    "JobTransition",
    "ProjectRecord",
    "StateDatabase",
    "read_job_record",
]

SCHEMA_VERSION: Final = 1

_EMITTED_KEPT: Final = 8192

_SCHEMA: Final = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    path TEXT NOT NULL UNIQUE,
    created_utc TEXT NOT NULL,
    registered_utc TEXT NOT NULL,
    last_opened_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    position INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT NOT NULL UNIQUE,
    project_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    state TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0,
    progress_message TEXT NOT NULL DEFAULT '',
    input_revisions TEXT NOT NULL,
    parameters TEXT NOT NULL,
    output_ids TEXT NOT NULL DEFAULT '{}',
    artifact_ids TEXT NOT NULL DEFAULT '[]',
    error TEXT,
    created_utc TEXT NOT NULL,
    started_utc TEXT,
    updated_utc TEXT NOT NULL,
    finished_utc TEXT,
    cancel_requested_utc TEXT,
    rerun_of_job_id TEXT,
    trace_id TEXT,
    handler TEXT NOT NULL,
    committer TEXT,
    worker_pid INTEGER
);
CREATE INDEX IF NOT EXISTS jobs_by_project ON jobs (project_id, position);
CREATE INDEX IF NOT EXISTS jobs_by_state ON jobs (state, position);
CREATE TABLE IF NOT EXISTS job_transitions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    from_state TEXT,
    to_state TEXT NOT NULL,
    timestamp_utc TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    event_sequence INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS job_transitions_by_job ON job_transitions (job_id, id);
CREATE TABLE IF NOT EXISTS events (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp_utc TEXT NOT NULL,
    project_id TEXT NOT NULL,
    job_id TEXT,
    type TEXT NOT NULL,
    payload TEXT NOT NULL,
    trace_id TEXT
);
CREATE INDEX IF NOT EXISTS events_by_project ON events (project_id, sequence);
"""


@dataclass(frozen=True)
class ProjectRecord:
    """One entry of the project index: where a project's directory is."""

    id: str
    name: str
    path: Path
    created_utc: str
    registered_utc: str
    last_opened_utc: str


@dataclass(frozen=True)
class JobRecord:
    """A stored job with what the service needs to run it."""

    job: Job
    handler: str
    committer: str | None
    worker_pid: int | None


@dataclass(frozen=True)
class JobTransition:
    """One recorded state change of a job, with the event that announced it."""

    job_id: str
    from_state: JobState | None
    to_state: JobState
    timestamp_utc: str
    reason: str
    event_sequence: int


def _job_from_row(row: sqlite3.Row) -> Job:
    return Job(
        id=row["id"],
        project_id=row["project_id"],
        kind=JobKind(row["kind"]),
        state=JobState(row["state"]),
        progress=float(row["progress"]),
        progress_message=row["progress_message"],
        input_revisions=json.loads(row["input_revisions"]),
        parameters=json.loads(row["parameters"]),
        output_ids=json.loads(row["output_ids"]),
        artifact_ids=tuple(json.loads(row["artifact_ids"])),
        error=None if row["error"] is None else ErrorInfo.model_validate_json(row["error"]),
        created_utc=row["created_utc"],
        started_utc=row["started_utc"],
        updated_utc=row["updated_utc"],
        finished_utc=row["finished_utc"],
        cancel_requested_utc=row["cancel_requested_utc"],
        rerun_of_job_id=row["rerun_of_job_id"],
        trace_id=row["trace_id"],
    )


def _record_from_row(row: sqlite3.Row) -> JobRecord:
    return JobRecord(
        job=_job_from_row(row),
        handler=row["handler"],
        committer=row["committer"],
        worker_pid=row["worker_pid"],
    )


def _event_from_row(row: sqlite3.Row) -> Event:
    return Event(
        sequence=row["sequence"],
        timestamp_utc=row["timestamp_utc"],
        project_id=row["project_id"],
        job_id=row["job_id"],
        type=row["type"],
        payload=json.loads(row["payload"]),
        trace_id=row["trace_id"],
    )


def _project_from_row(row: sqlite3.Row) -> ProjectRecord:
    return ProjectRecord(
        id=row["id"],
        name=row["name"],
        path=Path(row["path"]),
        created_utc=row["created_utc"],
        registered_utc=row["registered_utc"],
        last_opened_utc=row["last_opened_utc"],
    )


def _job_not_found(job_id: str) -> CortexNavError:
    return CortexNavError(ErrorCode.NOT_FOUND, f"There is no job {job_id!r}.", f"job:{job_id}")


def read_job_record(database_path: Path, job_id: str) -> tuple[JobRecord, ProjectRecord]:
    """Read one job and its project through a read-only connection.

    Used by job workers, which never write to the database. Raises
    ``CortexNavError(NOT_FOUND)`` when the job or its project is not there.
    """
    connection = sqlite3.connect(f"file:{database_path}?mode=ro", uri=True, timeout=30.0)
    connection.row_factory = sqlite3.Row
    try:
        row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise _job_not_found(job_id)
        project = connection.execute(
            "SELECT * FROM projects WHERE id = ?", (row["project_id"],)
        ).fetchone()
        if project is None:
            raise CortexNavError(
                ErrorCode.NOT_FOUND,
                f"Job {job_id} belongs to project {row['project_id']!r}, which is not known.",
                f"project:{row['project_id']}",
            )
        return _record_from_row(row), _project_from_row(project)
    finally:
        connection.close()


class StateDatabase:
    """The single writer of ``state.sqlite``.

    Listeners added with :meth:`add_listener` are called with every event after its
    transaction has committed.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.RLock()
        self._listeners: list[Callable[[Event], None]] = []
        self._emitted_ns: OrderedDict[int, int] = OrderedDict()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(
            path, isolation_level=None, check_same_thread=False, timeout=30.0
        )
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA journal_mode = WAL")
        self._connection.execute("PRAGMA synchronous = NORMAL")
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._create_schema()

    def _create_schema(self) -> None:
        with self._transaction() as connection:
            # One statement at a time: executescript would commit the transaction.
            for statement in _SCHEMA.split(";"):
                if statement.strip():
                    connection.execute(statement)
            row = connection.execute(
                "SELECT value FROM meta WHERE key = 'schema_version'"
            ).fetchone()
            if row is None:
                connection.execute(
                    "INSERT INTO meta (key, value) VALUES ('schema_version', ?)",
                    (str(SCHEMA_VERSION),),
                )
            elif int(row["value"]) != SCHEMA_VERSION:
                raise CortexNavError(
                    ErrorCode.INVALID_STATE,
                    f"The state database {self._path.name} uses schema {row['value']}; this "
                    f"service uses schema {SCHEMA_VERSION}.",
                    "state_database",
                    recoverable=False,
                    action="Start the CortexNav version that wrote this database, or point "
                    "CORTEXNAV_HOME at a new directory.",
                )

    # ------------------------------------------------------------------ plumbing

    @property
    def path(self) -> Path:
        """Location of the database file."""
        return self._path

    @contextlib.contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """Run the block as one write transaction, under the writer lock."""
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                yield self._connection
            except BaseException:
                self._connection.execute("ROLLBACK")
                raise
            self._connection.execute("COMMIT")

    def _query(self, sql: str, parameters: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._connection.execute(sql, parameters).fetchall()

    def add_listener(self, listener: Callable[[Event], None]) -> None:
        """Call ``listener`` with every event once it is committed."""
        self._listeners.append(listener)

    def _publish(self, events: Sequence[Event]) -> None:
        now = monotonic_ns()
        with self._lock:
            for event in events:
                self._emitted_ns[event.sequence] = now
            while len(self._emitted_ns) > _EMITTED_KEPT:
                self._emitted_ns.popitem(last=False)
        for event in events:
            for listener in self._listeners:
                listener(event)

    def emitted_monotonic_ns(self, sequence: int) -> int | None:
        """Monotonic time at which an event of this session was committed, if still known."""
        with self._lock:
            return self._emitted_ns.get(sequence)

    def journal_mode(self) -> str:
        """Return the journal mode in use; raises ``sqlite3.Error`` when the database fails."""
        return str(self._query("PRAGMA journal_mode")[0][0])

    def close(self) -> None:
        """Checkpoint the write-ahead log and close the connection."""
        with self._lock:
            with contextlib.suppress(sqlite3.Error):
                self._connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self._connection.close()

    # ------------------------------------------------------------------ events

    @staticmethod
    def _insert_event(
        connection: sqlite3.Connection,
        *,
        project_id: str,
        type: str,
        payload: Mapping[str, JsonValue],
        job_id: str | None,
        trace_id: str | None,
    ) -> Event:
        """Validate and insert one event inside the caller's transaction."""
        draft = Event(
            sequence=1,
            timestamp_utc=utc_now_iso(),
            project_id=project_id,
            job_id=job_id,
            type=type,
            payload=dict(payload),
            trace_id=trace_id,
        )
        cursor = connection.execute(
            "INSERT INTO events (timestamp_utc, project_id, job_id, type, payload, trace_id) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                draft.timestamp_utc,
                project_id,
                job_id,
                type,
                json.dumps(draft.payload, allow_nan=False),
                trace_id,
            ),
        )
        assert cursor.lastrowid is not None
        return draft.updated(sequence=cursor.lastrowid)

    def append_event(
        self,
        project_id: str,
        type: str,
        payload: Mapping[str, JsonValue],
        *,
        job_id: str | None = None,
        trace_id: str | None = None,
    ) -> Event:
        """Append one event to the stream and return it with its sequence number."""
        with self._transaction() as connection:
            event = self._insert_event(
                connection,
                project_id=project_id,
                type=type,
                payload=payload,
                job_id=job_id,
                trace_id=trace_id,
            )
        self._publish([event])
        return event

    def events_after(self, project_id: str, after: int, limit: int) -> list[Event]:
        """Return up to ``limit`` events of a project with a sequence above ``after``."""
        rows = self._query(
            "SELECT * FROM events WHERE project_id = ? AND sequence > ? ORDER BY sequence LIMIT ?",
            (project_id, after, limit),
        )
        return [_event_from_row(row) for row in rows]

    def latest_event_sequence(self, project_id: str | None = None) -> int:
        """Highest sequence number stored, for one project or overall (0 when none)."""
        if project_id is None:
            rows = self._query("SELECT COALESCE(MAX(sequence), 0) AS latest FROM events")
        else:
            rows = self._query(
                "SELECT COALESCE(MAX(sequence), 0) AS latest FROM events WHERE project_id = ?",
                (project_id,),
            )
        return int(rows[0]["latest"])

    # ------------------------------------------------------------------ project index

    def register_project(
        self, *, project_id: str, name: str, path: Path, created_utc: str
    ) -> ProjectRecord:
        """Add a project to the index, or update the entry of the same id."""
        now = utc_now_iso()
        with self._transaction() as connection:
            # A directory holds one project: an older entry for the same path is replaced.
            connection.execute(
                "DELETE FROM projects WHERE path = ? AND id != ?", (str(path), project_id)
            )
            connection.execute(
                "INSERT INTO projects (id, name, path, created_utc, registered_utc, "
                "last_opened_utc) VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (id) DO UPDATE SET name = excluded.name, path = excluded.path, "
                "last_opened_utc = excluded.last_opened_utc",
                (project_id, name, str(path), created_utc, now, now),
            )
            row = connection.execute(
                "SELECT * FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
        return _project_from_row(row)

    def get_project(self, project_id: str) -> ProjectRecord | None:
        """Return the index entry of a project, or ``None``."""
        rows = self._query("SELECT * FROM projects WHERE id = ?", (project_id,))
        return _project_from_row(rows[0]) if rows else None

    def project_at_path(self, path: Path) -> ProjectRecord | None:
        """Return the index entry whose directory is ``path``, or ``None``."""
        rows = self._query("SELECT * FROM projects WHERE path = ?", (str(path),))
        return _project_from_row(rows[0]) if rows else None

    def list_projects(self) -> list[ProjectRecord]:
        """Return every indexed project, most recently opened first."""
        rows = self._query("SELECT * FROM projects ORDER BY last_opened_utc DESC, id")
        return [_project_from_row(row) for row in rows]

    # ------------------------------------------------------------------ jobs: reading

    def get_job(self, job_id: str) -> Job:
        """Return a job; raises ``CortexNavError(NOT_FOUND)`` when there is none."""
        return self.get_job_record(job_id).job

    def get_job_record(self, job_id: str) -> JobRecord:
        """Return a job with its handler and worker; raises ``NOT_FOUND`` when there is none."""
        rows = self._query("SELECT * FROM jobs WHERE id = ?", (job_id,))
        if not rows:
            raise _job_not_found(job_id)
        return _record_from_row(rows[0])

    def list_jobs(
        self,
        project_id: str,
        *,
        states: Sequence[JobState] | None = None,
        limit: int = 100,
    ) -> list[Job]:
        """Return a project's jobs, newest first, optionally only those in ``states``."""
        sql = "SELECT * FROM jobs WHERE project_id = ?"
        parameters: list[Any] = [project_id]
        if states:
            sql += f" AND state IN ({', '.join('?' for _ in states)})"
            parameters.extend(state.value for state in states)
        sql += " ORDER BY position DESC LIMIT ?"
        parameters.append(limit)
        return [_job_from_row(row) for row in self._query(sql, parameters)]

    def unfinished_jobs(self) -> list[JobRecord]:
        """Return every job that is queued, running or being cancelled, oldest first."""
        marks = ", ".join("?" for _ in UNFINISHED_STATES)
        rows = self._query(
            f"SELECT * FROM jobs WHERE state IN ({marks}) ORDER BY position",
            [state.value for state in UNFINISHED_STATES],
        )
        return [_record_from_row(row) for row in rows]

    def count_jobs(self, state: JobState) -> int:
        """Return how many jobs are in ``state``."""
        rows = self._query("SELECT COUNT(*) AS n FROM jobs WHERE state = ?", (state.value,))
        return int(rows[0]["n"])

    def job_transitions(self, job_id: str) -> list[JobTransition]:
        """Return the recorded state changes of a job, in order."""
        rows = self._query("SELECT * FROM job_transitions WHERE job_id = ? ORDER BY id", (job_id,))
        return [
            JobTransition(
                job_id=row["job_id"],
                from_state=None if row["from_state"] is None else JobState(row["from_state"]),
                to_state=JobState(row["to_state"]),
                timestamp_utc=row["timestamp_utc"],
                reason=row["reason"],
                event_sequence=row["event_sequence"],
            )
            for row in rows
        ]

    # ------------------------------------------------------------------ jobs: writing

    @staticmethod
    def _state_payload(job: Job, previous: JobState | None, reason: str) -> dict[str, JsonValue]:
        return {
            "kind": job.kind.value,
            "from_state": None if previous is None else previous.value,
            "to_state": job.state.value,
            "progress": job.progress,
            "reason": reason,
            "error": None if job.error is None else job.error.model_dump(mode="json"),
            "output_ids": dict(job.output_ids),
            "artifact_ids": list(job.artifact_ids),
            "rerun_of_job_id": job.rerun_of_job_id,
        }

    def _record_transition(
        self,
        connection: sqlite3.Connection,
        job: Job,
        previous: JobState | None,
        reason: str,
    ) -> Event:
        """Write the transition row and its event inside the caller's transaction."""
        event = self._insert_event(
            connection,
            project_id=job.project_id,
            type="job.state_changed",
            payload=self._state_payload(job, previous, reason),
            job_id=job.id,
            trace_id=job.trace_id,
        )
        connection.execute(
            "INSERT INTO job_transitions (job_id, from_state, to_state, timestamp_utc, reason, "
            "event_sequence) VALUES (?, ?, ?, ?, ?, ?)",
            (
                job.id,
                None if previous is None else previous.value,
                job.state.value,
                job.updated_utc,
                reason,
                event.sequence,
            ),
        )
        return event

    def insert_job(self, job: Job, *, handler: str, committer: str | None) -> Job:
        """Store a new queued job, its first transition and the event, in one transaction."""
        if job.state is not JobState.QUEUED:
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"A new job starts as QUEUED; job {job.id} was given as {job.state.value}.",
                f"job:{job.id}",
                recoverable=False,
            )
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO jobs (id, project_id, kind, state, progress, progress_message, "
                "input_revisions, parameters, created_utc, updated_utc, rerun_of_job_id, "
                "trace_id, handler, committer) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    job.id,
                    job.project_id,
                    job.kind.value,
                    job.state.value,
                    job.progress,
                    job.progress_message,
                    json.dumps(job.input_revisions),
                    json.dumps(job.parameters, allow_nan=False),
                    job.created_utc,
                    job.updated_utc,
                    job.rerun_of_job_id,
                    job.trace_id,
                    handler,
                    committer,
                ),
            )
            event = self._record_transition(connection, job, None, "submitted")
        self._publish([event])
        return job

    def _apply_transition(
        self,
        connection: sqlite3.Connection,
        row: sqlite3.Row,
        to_state: JobState,
        *,
        reason: str,
        error: ErrorInfo | None,
        output_ids: Mapping[str, str] | None,
        artifact_ids: Sequence[str] | None,
    ) -> tuple[Job, Event]:
        """Change a job's state inside the caller's transaction, after checking the rules."""
        current = JobState(row["state"])
        require_transition(row["id"], current, to_state)
        if (to_state is JobState.FAILED) != (error is not None):
            raise CortexNavError(
                ErrorCode.INTERNAL,
                f"Job {row['id']} cannot become {to_state.value}: an error is recorded with a "
                "failure and with nothing else.",
                f"job:{row['id']}",
            )
        now = utc_now_iso()
        updates: dict[str, Any] = {"state": to_state.value, "updated_utc": now}
        if to_state is JobState.RUNNING:
            updates["started_utc"] = now
        if to_state.is_terminal:
            updates["finished_utc"] = now
            updates["worker_pid"] = None
        if to_state in (JobState.CANCEL_REQUESTED, JobState.CANCELLED) and (
            row["cancel_requested_utc"] is None
        ):
            updates["cancel_requested_utc"] = now
        if to_state is JobState.SUCCEEDED:
            updates["progress"] = 1.0
            updates["output_ids"] = json.dumps(dict(output_ids or {}))
            updates["artifact_ids"] = json.dumps(list(artifact_ids or ()))
        if error is not None:
            updates["error"] = error.model_dump_json()
        assignments = ", ".join(f"{column} = ?" for column in updates)
        connection.execute(
            f"UPDATE jobs SET {assignments} WHERE id = ?", (*updates.values(), row["id"])
        )
        stored = connection.execute("SELECT * FROM jobs WHERE id = ?", (row["id"],)).fetchone()
        job = _job_from_row(stored)
        return job, self._record_transition(connection, job, current, reason)

    def transition_job(
        self,
        job_id: str,
        to_state: JobState,
        *,
        reason: str = "",
        error: ErrorInfo | None = None,
        output_ids: Mapping[str, str] | None = None,
        artifact_ids: Sequence[str] | None = None,
    ) -> Job:
        """Change a job's state; the change, its transition row and its event are one transaction.

        Raises ``NOT_FOUND`` for an unknown job and ``INVALID_STATE`` when the change is not
        allowed from the job's current state.
        """
        with self._transaction() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise _job_not_found(job_id)
            job, event = self._apply_transition(
                connection,
                row,
                to_state,
                reason=reason,
                error=error,
                output_ids=output_ids,
                artifact_ids=artifact_ids,
            )
        self._publish([event])
        return job

    def claim_next_queued(self) -> JobRecord | None:
        """Turn the oldest queued job into ``RUNNING`` and return it, or ``None`` when idle.

        The choice and the state change are one transaction, so a job is claimed once and a
        job cancelled while queued is never claimed.
        """
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT * FROM jobs WHERE state = ? ORDER BY position LIMIT 1",
                (JobState.QUEUED.value,),
            ).fetchone()
            if row is None:
                return None
            job, event = self._apply_transition(
                connection,
                row,
                JobState.RUNNING,
                reason="worker starting",
                error=None,
                output_ids=None,
                artifact_ids=None,
            )
            record = JobRecord(
                job=job, handler=row["handler"], committer=row["committer"], worker_pid=None
            )
        self._publish([event])
        return record

    def set_worker_pid(self, job_id: str, pid: int) -> None:
        """Remember the process id of a job's worker."""
        with self._transaction() as connection:
            connection.execute("UPDATE jobs SET worker_pid = ? WHERE id = ?", (pid, job_id))

    def update_progress(self, job_id: str, progress: float, message: str) -> Job | None:
        """Store a running job's progress and announce it; ``None`` when it is not running."""
        with self._transaction() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None or row["state"] != JobState.RUNNING.value:
                return None
            now = utc_now_iso()
            connection.execute(
                "UPDATE jobs SET progress = ?, progress_message = ?, updated_utc = ? WHERE id = ?",
                (progress, message, now, job_id),
            )
            job = _job_from_row(
                connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            )
            event = self._insert_event(
                connection,
                project_id=job.project_id,
                type="job.progress",
                payload={"progress": job.progress, "message": job.progress_message},
                job_id=job.id,
                trace_id=job.trace_id,
            )
        self._publish([event])
        return job
