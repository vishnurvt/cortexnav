"""The job engine: a queue, one child process per running job, and real cancellation.

Life of a job
-------------
1. :meth:`JobEngine.submit` checks the inputs against the project, stores the job as
   ``QUEUED`` with its handler, and wakes the dispatcher.
2. The dispatcher claims the oldest queued job (``RUNNING``) while fewer than
   ``max_workers`` jobs run, and starts a supervisor thread for it.
3. The supervisor starts the worker process (:mod:`mri_robot_service.worker`), reads its
   progress from a pipe, and waits for it to exit.
4. After a clean exit the supervisor commits the outputs: every output file becomes an
   artifact and the kind's committer stores the result objects, all in one manifest save.
   Only then does the job become ``SUCCEEDED``.

Cancellation
------------
Cancelling a queued job marks it ``CANCELLED``; it never starts. Cancelling a running job
marks it ``CANCEL_REQUESTED`` and asks the worker to stop. If the process is still alive
after ``cancel_grace_s`` it is sent ``SIGTERM``, and after a further ``terminate_grace_s``
``SIGKILL``; the signals go to the worker's whole process group. The job becomes
``CANCELLED`` only after the process has been reaped and its temporary directory removed.
Outputs of a cancelled job are never committed, even if the worker finished its work before
it noticed the request.

Restart
-------
:meth:`JobEngine.start` turns every job found ``QUEUED``, ``RUNNING`` or
``CANCEL_REQUESTED`` into ``INTERRUPTED``, kills a worker that outlived the previous service
process, and removes the job's temporary directory. Nothing is resumed; :meth:`JobEngine.rerun`
creates a new job from the stored inputs and configuration.

All timeouts are measured on the raw monotonic clock.
"""

from __future__ import annotations

import contextlib
import json
import os
import selectors
import shutil
import signal
import subprocess
import sys
import threading
import uuid
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Any, Final

import psutil
from pydantic import JsonValue, TypeAdapter, ValidationError

from mri_robot_core.clock import monotonic_ns, ns_to_s, utc_now_iso
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import ArtifactRef, ErrorInfo, Identifier, Job, JobKind, JobState
from mri_robot_core.project import (
    ManifestEditor,
    ProjectManifest,
    ProjectStore,
    job_temp_dir,
    object_key,
    stage_file,
)
from mri_robot_service.config import Settings
from mri_robot_service.database import JobRecord, StateDatabase
from mri_robot_service.jobs import (
    RESULT_FILE,
    CommitContext,
    JobRegistry,
    JobResult,
    resolve_callable,
)
from mri_robot_service.logging_setup import error_fields, get_logger
from mri_robot_service.project_registry import ProjectRegistry

__all__ = ["JobEngine", "job_log_path"]

_log = get_logger("jobs")

_POLL_S: Final = 0.05
_KILL_CONFIRM_S: Final = 10.0
_MESSAGE_MAX_CHARS: Final = 2000
_OUTPUT_IDS = TypeAdapter(dict[str, Identifier])

# The worker is started with ``-c`` so that its working directory, where the handler writes
# its files, is not on the import path.
_WORKER_BOOTSTRAP: Final = (
    "import sys; sys.path.pop(0); from mri_robot_service.worker import main; sys.exit(main())"
)


def job_log_path(settings: Settings, job_id: str) -> Path:
    """Return the path of a job's log file under ``CORTEXNAV_HOME/logs/jobs``."""
    return settings.job_logs_dir / f"{job_id}.log"


class _Outcome(Enum):
    """What the worker said about how it ended."""

    NONE = "none"
    DONE = "done"
    ERROR = "error"
    CANCELLED = "cancelled"


class _Run:
    """The supervision state of one running job."""

    def __init__(self, record: JobRecord, claimed_ns: int) -> None:
        self.record = record
        self.job_id = record.job.id
        self.claimed_ns = claimed_ns
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.process: subprocess.Popen[bytes] | None = None
        self.stop_requested_ns: int | None = None
        self.cooperative_s = 0.0
        self.terminate_s = 0.0
        self.stage = 0  # 0 not asked, 1 asked to stop, 2 SIGTERM sent, 3 SIGKILL sent
        self.killed_ns: int | None = None
        self.finished = False
        self.outcome = _Outcome.NONE
        self.error: ErrorInfo | None = None
        self.summary: dict[str, JsonValue] = {}
        self.last_progress_ns = 0
        self.pending_progress: tuple[float, str] | None = None

    @property
    def stop_method(self) -> str:
        """How the worker was brought to a stop, for the transition record."""
        return {
            0: "the worker had already exited",
            1: "the worker stopped when asked",
            2: "the worker was terminated after it did not stop when asked",
            3: "the worker was killed after it ignored termination",
        }[self.stage]


def _exit_description(exit_code: int) -> str:
    if exit_code < 0:
        try:
            name = signal.Signals(-exit_code).name
        except ValueError:
            name = f"signal {-exit_code}"
        return f"it was ended by {name}"
    return f"it exited with code {exit_code}"


class JobEngine:
    """Runs persistent jobs in child processes."""

    def __init__(
        self,
        settings: Settings,
        database: StateDatabase,
        projects: ProjectRegistry,
        registry: JobRegistry,
    ) -> None:
        self._settings = settings
        self._database = database
        self._projects = projects
        self._registry = registry
        self._lock = threading.RLock()
        self._runs: dict[str, _Run] = {}
        self._submitted_ns: dict[str, int] = {}
        self._closing = False

    # ------------------------------------------------------------------ start and stop

    def start(self) -> list[Job]:
        """Recover from a previous service process and return the jobs it left unfinished.

        Each such job becomes ``INTERRUPTED``. A worker that is somehow still alive is
        killed first, and the job's temporary directory is removed. Completed outputs are
        untouched: they are in the project's manifest and artifacts.
        """
        interrupted: list[Job] = []
        for record in self._database.unfinished_jobs():
            job = record.job
            self._kill_leftover_worker(record)
            directory = self._projects.directory_of(job.project_id)
            if directory is not None:
                shutil.rmtree(job_temp_dir(directory, job.id), ignore_errors=True)
            interrupted.append(
                self._database.transition_job(
                    job.id,
                    JobState.INTERRUPTED,
                    reason=f"the service restarted while the job was {job.state.value}",
                )
            )
            _log.warning(
                "job interrupted by restart",
                extra={"job_id": job.id, "project_id": job.project_id, "was": job.state.value},
            )
        return interrupted

    @staticmethod
    def _kill_leftover_worker(record: JobRecord) -> None:
        """Kill the worker of a previous service process, if it is really still that worker."""
        if record.worker_pid is None:
            return
        try:
            process = psutil.Process(record.worker_pid)
            command = process.cmdline()
            if record.job.id not in command or not any("mri_robot_service" in p for p in command):
                return
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(record.worker_pid, signal.SIGKILL)
            process.wait(timeout=_KILL_CONFIRM_S)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.TimeoutExpired):
            return

    def shutdown(self) -> None:
        """Stop accepting jobs, stop the running ones and wait until their workers are gone.

        Queued jobs and running jobs become ``INTERRUPTED``; a job whose cancellation was
        already requested finishes that cancellation. Nothing is left running.
        """
        with self._lock:
            self._closing = True
            runs = list(self._runs.values())
            for job in self._queued_jobs():
                self._database.transition_job(
                    job.id,
                    JobState.INTERRUPTED,
                    reason="the service shut down while the job was queued",
                )
        for run in runs:
            with run.lock:
                if not run.finished:
                    self._request_stop(
                        run,
                        cooperative_s=self._settings.shutdown_grace_s,
                        terminate_s=self._settings.terminate_grace_s,
                    )
        limit_s = (
            max(self._settings.shutdown_grace_s, self._settings.cancel_grace_s)
            + self._settings.terminate_grace_s
            + _KILL_CONFIRM_S
            + 5.0
        )
        deadline = monotonic_ns() + int(limit_s * 1e9)
        for run in runs:
            while run.thread is not None and run.thread.is_alive() and monotonic_ns() < deadline:
                run.thread.join(timeout=_POLL_S)

    def _queued_jobs(self) -> list[Job]:
        return [
            record.job
            for record in self._database.unfinished_jobs()
            if record.job.state is JobState.QUEUED
        ]

    def stats(self) -> dict[str, int]:
        """Return the number of running and queued jobs and the worker limit."""
        with self._lock:
            running = len(self._runs)
        return {
            "running": running,
            "queued": self._database.count_jobs(JobState.QUEUED),
            "max_workers": self._settings.max_workers,
        }

    # ------------------------------------------------------------------ submitting

    @staticmethod
    def _check_inputs(manifest: ProjectManifest, inputs: Mapping[str, int]) -> None:
        """Require every named input to exist at the stated revision."""
        for key, revision in inputs.items():
            current = manifest.revision_of(key)
            if key not in manifest.collection_revisions and current == 0:
                raise CortexNavError(
                    ErrorCode.NOT_FOUND,
                    f"The job input {key!r} does not exist in the project.",
                    key,
                )
            if current != revision:
                raise CortexNavError(
                    ErrorCode.REVISION_CONFLICT,
                    f"The job was requested against revision {revision} of {key}, which is "
                    f"now at revision {current}.",
                    key,
                    details={"expected_revision": revision, "current_revision": current},
                )

    def submit(
        self,
        *,
        project_id: str,
        kind: JobKind,
        parameters: Mapping[str, JsonValue] | None = None,
        input_revisions: Mapping[str, int] | None = None,
        trace_id: str | None = None,
        rerun_of_job_id: str | None = None,
    ) -> Job:
        """Store a new job and queue it.

        ``input_revisions`` maps each input key (a collection name or an object key) to the
        revision the request was made against; each is checked against the project now and
        stored with the job.

        Raises ``NOT_FOUND`` for an unknown project or input, ``REVISION_CONFLICT`` when an
        input has moved on, ``INVALID_INPUT`` when no handler is registered for the kind or
        the parameters are not JSON values, and ``INVALID_STATE`` during shutdown.
        """
        if self._closing:
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                "The service is shutting down and accepts no new job.",
                "job_engine",
                action="Submit the job again once the service is running.",
            )
        spec = self._registry.get(kind)
        store = self._projects.get(project_id)
        inputs = dict(input_revisions or {})
        self._check_inputs(store.manifest, inputs)
        now = utc_now_iso()
        try:
            job = Job(
                id=f"job_{uuid.uuid4().hex[:12]}",
                project_id=project_id,
                kind=kind,
                state=JobState.QUEUED,
                input_revisions=inputs,
                parameters=dict(parameters or {}),
                created_utc=now,
                updated_utc=now,
                rerun_of_job_id=rerun_of_job_id,
                trace_id=trace_id,
            )
        except ValidationError as exc:
            first = exc.errors(include_url=False, include_input=False)[0]
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"The job cannot be stored: {first['msg']}.",
                "job." + ".".join(str(part) for part in first["loc"]),
            ) from exc
        with self._lock:
            self._submitted_ns[job.id] = monotonic_ns()
        self._database.insert_job(job, handler=spec.handler, committer=spec.committer)
        _log.info(
            "job queued",
            extra={"job_id": job.id, "project_id": project_id, "kind": kind.value},
        )
        self._dispatch()
        return self._database.get_job(job.id)

    def rerun(
        self,
        job_id: str,
        *,
        use_current_inputs: bool = False,
        trace_id: str | None = None,
    ) -> Job:
        """Create a new job from a finished job's stored inputs and configuration.

        The new job records ``rerun_of_job_id``. By default the stored input revisions are
        used unchanged, so the rerun is refused with ``REVISION_CONFLICT`` when an input
        has been edited since; with ``use_current_inputs`` the same input keys are taken at
        their present revisions instead.

        Raises ``NOT_FOUND`` for an unknown job and ``INVALID_STATE`` for one that has not
        finished.
        """
        record = self._database.get_job_record(job_id)
        job = record.job
        if not job.state.is_terminal:
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"Job {job_id} is {job.state.value}; only a finished job can be run again.",
                f"job:{job_id}",
                action="Wait for the job to finish, or cancel it first.",
                details={"state": job.state.value},
            )
        inputs: Mapping[str, int] = job.input_revisions
        if use_current_inputs:
            manifest = self._projects.get(job.project_id).manifest
            inputs = {key: manifest.revision_of(key) for key in job.input_revisions}
        return self.submit(
            project_id=job.project_id,
            kind=job.kind,
            parameters=job.parameters,
            input_revisions=inputs,
            trace_id=trace_id,
            rerun_of_job_id=job.id,
        )

    # ------------------------------------------------------------------ cancelling

    def cancel(self, job_id: str) -> Job:
        """Cancel a job and return its state right after the request.

        A queued job becomes ``CANCELLED`` at once. A running job becomes
        ``CANCEL_REQUESTED``; ``CANCELLED`` follows when its worker process is gone.
        Repeating the request for a job that is already being cancelled or was cancelled
        returns it unchanged.

        Raises ``NOT_FOUND`` for an unknown job and ``INVALID_STATE`` for one that has
        finished otherwise or is committing its results.
        """
        with self._lock:
            job = self._database.get_job(job_id)
            if job.state is JobState.QUEUED:
                return self._database.transition_job(
                    job_id, JobState.CANCELLED, reason="cancelled while queued; never started"
                )
            if job.state in (JobState.CANCEL_REQUESTED, JobState.CANCELLED):
                return job
            run = self._runs.get(job_id)
        if job.state.is_terminal or run is None:
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"Job {job_id} has already finished as {job.state.value}; there is nothing "
                "to cancel.",
                f"job:{job_id}",
                action="Nothing needs to be done; the job is no longer running.",
                details={"state": job.state.value},
            )
        with run.lock:
            if run.finished:
                raise CortexNavError(
                    ErrorCode.INVALID_STATE,
                    f"Job {job_id} has finished its work and is storing its results; it can "
                    "no longer be cancelled.",
                    f"job:{job_id}",
                    action="Nothing needs to be done; the job is no longer running.",
                )
            cancelled = self._database.transition_job(
                job_id, JobState.CANCEL_REQUESTED, reason="cancellation requested"
            )
            self._request_stop(
                run,
                cooperative_s=self._settings.cancel_grace_s,
                terminate_s=self._settings.terminate_grace_s,
            )
        _log.info("job cancellation requested", extra={"job_id": job_id})
        return cancelled

    @staticmethod
    def _ask_to_stop(run: _Run) -> None:
        """Write the stop request to the worker's standard input. Caller holds ``run.lock``."""
        if run.process is None or run.stage != 0:
            return
        run.stage = 1
        stream = run.process.stdin
        if stream is not None:
            with contextlib.suppress(OSError, ValueError):
                stream.write(b"cancel\n")
                stream.flush()

    def _request_stop(self, run: _Run, *, cooperative_s: float, terminate_s: float) -> None:
        """Start the stop sequence of a run, once. Caller holds ``run.lock``."""
        if run.stop_requested_ns is None:
            run.stop_requested_ns = monotonic_ns()
            run.cooperative_s = cooperative_s
            run.terminate_s = terminate_s
            self._ask_to_stop(run)

    @staticmethod
    def _signal_group(process: subprocess.Popen[bytes], signal_number: int) -> None:
        """Signal the worker's whole process group; a group that is gone is not an error."""
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal_number)

    def _escalate(self, run: _Run) -> None:
        """Advance the stop sequence: ask, then terminate, then kill."""
        note: str | None = None
        with run.lock:
            if run.stop_requested_ns is None or run.process is None:
                return
            now = monotonic_ns()
            elapsed_s = ns_to_s(now - run.stop_requested_ns)
            self._ask_to_stop(run)
            if run.stage == 1 and elapsed_s >= run.cooperative_s:
                self._signal_group(run.process, signal.SIGTERM)
                run.stage = 2
                note = (
                    f"The worker did not stop within {run.cooperative_s:g} s of being asked; "
                    "it was sent SIGTERM."
                )
            elif run.stage == 2 and elapsed_s >= run.cooperative_s + run.terminate_s:
                self._signal_group(run.process, signal.SIGKILL)
                run.stage = 3
                run.killed_ns = now
                note = f"The worker ignored SIGTERM for {run.terminate_s:g} s; it was sent SIGKILL."
            elif (
                run.stage == 3
                and run.killed_ns is not None
                and ns_to_s(now - run.killed_ns) > _KILL_CONFIRM_S
            ):
                raise CortexNavError(
                    ErrorCode.INTERNAL,
                    f"The worker of job {run.job_id} is still present {_KILL_CONFIRM_S:g} s "
                    "after it was killed; its end cannot be confirmed.",
                    f"job:{run.job_id}",
                    action="Check the machine for a stuck process, then restart the service.",
                    details={"pid": run.process.pid},
                )
        if note is not None:
            self._announce(run, note)

    def _announce(self, run: _Run, message: str) -> None:
        job = run.record.job
        self._database.append_event(
            job.project_id,
            "job.message",
            {"message": message[:_MESSAGE_MAX_CHARS], "source": "service"},
            job_id=job.id,
            trace_id=job.trace_id,
        )
        _log.info("job stop escalated", extra={"job_id": job.id, "stage": run.stage})

    # ------------------------------------------------------------------ dispatching

    def _dispatch(self) -> None:
        """Start queued jobs while there is a free worker slot."""
        with self._lock:
            while not self._closing and len(self._runs) < self._settings.max_workers:
                record = self._database.claim_next_queued()
                if record is None:
                    return
                run = _Run(record, monotonic_ns())
                self._runs[run.job_id] = run
                run.thread = threading.Thread(
                    target=self._supervise, args=(run,), name=f"job-{run.job_id}", daemon=True
                )
                run.thread.start()

    def _supervise(self, run: _Run) -> None:
        """Body of a supervisor thread: run the job, then free the slot."""
        try:
            self._execute(run)
        except Exception as exc:
            _log.exception("job supervision failed", extra={"job_id": run.job_id})
            if isinstance(exc, CortexNavError):
                error = exc
            else:
                error = CortexNavError(
                    ErrorCode.INTERNAL,
                    f"The service could not supervise job {run.job_id} ({type(exc).__name__}).",
                    f"job:{run.job_id}",
                )
            self._abandon(run, error)
        finally:
            with self._lock:
                self._runs.pop(run.job_id, None)
                self._submitted_ns.pop(run.job_id, None)
            self._dispatch()

    def _abandon(self, run: _Run, error: CortexNavError) -> None:
        """Last resort after a supervision failure: stop the worker and record ``FAILED``."""
        with run.lock:
            run.finished = True
        if run.process is not None and run.process.poll() is None:
            self._signal_group(run.process, signal.SIGKILL)
            with contextlib.suppress(subprocess.TimeoutExpired):
                run.process.wait(timeout=_KILL_CONFIRM_S)
        directory = self._projects.directory_of(run.record.job.project_id)
        if directory is not None:
            shutil.rmtree(job_temp_dir(directory, run.job_id), ignore_errors=True)
        job = self._database.get_job(run.job_id)
        if not job.state.is_terminal:
            self._finish_failed(run, error, "supervision failed")

    def _finish_failed(self, run: _Run, error: CortexNavError, reason: str) -> None:
        job = run.record.job
        error.trace_id = job.trace_id
        self._database.transition_job(
            job.id, JobState.FAILED, reason=reason, error=ErrorInfo.from_error(error)
        )
        _log.warning("job failed", extra={"job_id": job.id, **error_fields(error)})

    # ------------------------------------------------------------------ one job

    def _worker_environment(self) -> dict[str, str]:
        """The worker sees the service's environment and can import what the service can."""
        environment = dict(os.environ)
        environment["PYTHONUNBUFFERED"] = "1"
        environment["PYTHONPATH"] = os.pathsep.join(entry for entry in sys.path if entry)
        return environment

    def _execute(self, run: _Run) -> None:
        job = run.record.job
        store = self._projects.get(job.project_id)
        store.remove_temp(f"jobs/{job.id}")
        temp_dir = job_temp_dir(store.directory, job.id)
        temp_dir.mkdir(parents=True)
        log_path = job_log_path(self._settings, job.id)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        read_fd, write_fd = os.pipe()
        try:
            with open(log_path, "ab") as log:
                header = (
                    f"=== job {job.id} kind={job.kind.value} project={job.project_id} "
                    f"trace={job.trace_id} {utc_now_iso()} ===\n"
                )
                log.write(header.encode("utf-8"))
                log.flush()
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        _WORKER_BOOTSTRAP,
                        "--database",
                        str(self._settings.state_database_path),
                        "--job-id",
                        job.id,
                        "--report-fd",
                        str(write_fd),
                        "--parent-pid",
                        str(os.getpid()),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    pass_fds=(write_fd,),
                    start_new_session=True,
                    cwd=temp_dir,
                    env=self._worker_environment(),
                )
        except OSError as exc:
            os.close(read_fd)
            os.close(write_fd)
            store.remove_temp(f"jobs/{job.id}")
            with run.lock:
                run.finished = True
            self._finish_failed(
                run,
                CortexNavError(
                    ErrorCode.INTERNAL,
                    "The worker process of the job could not be started "
                    f"({exc.strerror or type(exc).__name__}).",
                    f"job:{job.id}",
                    recoverable=True,
                    action="Check the machine's free memory and process limits, then run the "
                    "job again.",
                ),
                "worker could not be started",
            )
            return
        os.close(write_fd)
        self._database.set_worker_pid(job.id, process.pid)
        with run.lock:
            run.process = process
            if run.stop_requested_ns is not None:
                self._ask_to_stop(run)
        try:
            exit_code = self._watch(run, process, read_fd)
        finally:
            os.close(read_fd)
            if process.stdin is not None:
                with contextlib.suppress(OSError):
                    process.stdin.close()
        # Whatever the worker left running in its process group goes with it.
        self._signal_group(process, signal.SIGKILL)
        self._flush_progress(run)
        self._finish(run, exit_code, store, temp_dir)

    def _watch(self, run: _Run, process: subprocess.Popen[bytes], read_fd: int) -> int:
        """Read the worker's messages and drive the stop sequence until it has exited."""
        os.set_blocking(read_fd, False)
        buffer = bytearray()
        pipe_open = True
        with selectors.DefaultSelector() as selector:
            selector.register(read_fd, selectors.EVENT_READ)
            while True:
                self._escalate(run)
                self._flush_due_progress(run)
                if pipe_open:
                    if selector.select(timeout=_POLL_S):
                        pipe_open = self._drain(run, read_fd, buffer)
                    if not pipe_open:
                        selector.unregister(read_fd)
                else:
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=_POLL_S)
                exit_code = process.poll()
                if exit_code is not None:
                    if pipe_open:
                        self._drain(run, read_fd, buffer)
                    return exit_code

    def _drain(self, run: _Run, read_fd: int, buffer: bytearray) -> bool:
        """Read what the report pipe holds. Returns False once the worker closed it."""
        while True:
            try:
                chunk = os.read(read_fd, 65536)
            except BlockingIOError:
                return True
            if not chunk:
                return False
            buffer.extend(chunk)
            while (end := buffer.find(b"\n")) >= 0:
                line = bytes(buffer[:end])
                del buffer[: end + 1]
                self._handle_message(run, line)

    def _handle_message(self, run: _Run, line: bytes) -> None:
        job = run.record.job
        try:
            message = json.loads(line)
            kind = message["type"]
        except (ValueError, KeyError, TypeError):
            _log.warning("unreadable worker message", extra={"job_id": job.id})
            return
        if kind == "started":
            self._announce_start(run, int(message.get("monotonic_ns", 0)))
        elif kind == "progress":
            run.pending_progress = (float(message["fraction"]), str(message.get("message", "")))
            now = monotonic_ns()
            interval_ns = int(self._settings.progress_min_interval_s * 1e9)
            if now - run.last_progress_ns >= interval_ns:
                self._flush_progress(run)
        elif kind == "log":
            self._database.append_event(
                job.project_id,
                "job.message",
                {"message": str(message.get("message", ""))[:_MESSAGE_MAX_CHARS], "source": "job"},
                job_id=job.id,
                trace_id=job.trace_id,
            )
        elif kind == "done":
            run.outcome = _Outcome.DONE
            summary = message.get("summary")
            run.summary = summary if isinstance(summary, dict) else {}
        elif kind == "cancelled":
            run.outcome = _Outcome.CANCELLED
        elif kind == "error":
            run.outcome = _Outcome.ERROR
            try:
                run.error = ErrorInfo.model_validate({**message["error"], "trace_id": job.trace_id})
            except (ValidationError, KeyError, TypeError):
                run.error = None

    def _flush_due_progress(self, run: _Run) -> None:
        """Publish the latest merged progress once the minimum interval has passed.

        Without this a report that arrived just after another would wait for the next
        report, which may be a long step away.
        """
        if run.pending_progress is None:
            return
        interval_ns = int(self._settings.progress_min_interval_s * 1e9)
        if monotonic_ns() - run.last_progress_ns >= interval_ns:
            self._flush_progress(run)

    def _flush_progress(self, run: _Run) -> None:
        if run.pending_progress is None:
            return
        fraction, text = run.pending_progress
        run.pending_progress = None
        run.last_progress_ns = monotonic_ns()
        self._database.update_progress(run.job_id, fraction, text[:_MESSAGE_MAX_CHARS])

    def _announce_start(self, run: _Run, worker_ns: int) -> None:
        """Publish how long the job waited: in the queue, and for its process to come up."""
        job = run.record.job
        with self._lock:
            submitted_ns = self._submitted_ns.get(job.id)
        payload: dict[str, JsonValue] = {
            "pid": None if run.process is None else run.process.pid,
            "spawn_s": ns_to_s(worker_ns - run.claimed_ns),
        }
        if submitted_ns is not None:
            payload["queue_wait_s"] = ns_to_s(run.claimed_ns - submitted_ns)
            payload["start_latency_s"] = ns_to_s(worker_ns - submitted_ns)
        self._database.append_event(
            job.project_id, "job.started", payload, job_id=job.id, trace_id=job.trace_id
        )

    # ------------------------------------------------------------------ finishing

    def _finish(self, run: _Run, exit_code: int, store: ProjectStore, temp_dir: Path) -> None:
        """Decide the job's final state from how the worker ended, and record it."""
        job = run.record.job
        with run.lock:
            state = self._database.get_job(job.id).state
            stopping = run.stop_requested_ns is not None
            commit = (
                not stopping
                and state is JobState.RUNNING
                and run.outcome is _Outcome.DONE
                and exit_code == 0
            )
            run.finished = True
        if stopping:
            self._finish_stopped(run, state, store)
            return
        if commit:
            self._finish_committed(run, store, temp_dir)
        elif run.outcome is _Outcome.ERROR and run.error is not None:
            self._database.transition_job(
                job.id, JobState.FAILED, reason="the handler failed", error=run.error
            )
            _log.warning(
                "job failed",
                extra={
                    "job_id": job.id,
                    "code": run.error.code.value,
                    "affected": run.error.affected,
                },
            )
        else:
            self._finish_failed(
                run,
                CortexNavError(
                    ErrorCode.INTERNAL,
                    f"The worker process of job {job.id} ended unexpectedly: "
                    f"{_exit_description(exit_code)}. The details are in the job's log.",
                    f"job:{job.id}",
                    recoverable=True,
                    action="Read the job's log, then run the job again.",
                    details={"exit_code": exit_code},
                ),
                "the worker ended unexpectedly",
            )
        self._remove_temp(store, job.id)

    def _remove_temp(self, store: ProjectStore, job_id: str) -> OSError | None:
        try:
            store.remove_temp(f"jobs/{job_id}")
        except OSError as exc:
            _log.error("job temporary directory not removed", extra={"job_id": job_id})
            return exc
        return None

    def _finish_stopped(self, run: _Run, state: JobState, store: ProjectStore) -> None:
        """Record the end of a job that was asked to stop. Its outputs are discarded."""
        job = run.record.job
        failure = self._remove_temp(store, job.id)
        if state is JobState.RUNNING:
            self._database.transition_job(
                job.id,
                JobState.INTERRUPTED,
                reason=f"the service shut down while the job was running; {run.stop_method}",
            )
            _log.info("job interrupted by shutdown", extra={"job_id": job.id})
        elif state is JobState.CANCEL_REQUESTED and failure is None:
            self._database.transition_job(job.id, JobState.CANCELLED, reason=run.stop_method)
            _log.info("job cancelled", extra={"job_id": job.id, "stage": run.stage})
        elif state is JobState.CANCEL_REQUESTED and failure is not None:
            self._finish_failed(
                run,
                CortexNavError(
                    ErrorCode.INTERNAL,
                    f"Job {job.id} was stopped, but its temporary outputs could not be removed "
                    f"({failure.strerror or type(failure).__name__}).",
                    f"job:{job.id}",
                    recoverable=True,
                    action="Remove the job's directory under the project's tmp/ folder; "
                    "nothing in it is referenced by the project.",
                ),
                "stopped, but cleanup failed",
            )

    def _finish_committed(self, run: _Run, store: ProjectStore, temp_dir: Path) -> None:
        """Commit a finished job's outputs, then mark it ``SUCCEEDED``."""
        job = run.record.job
        try:
            artifacts, output_ids = self._commit(run, store, temp_dir)
        except CortexNavError as error:
            _log.warning("job commit refused", extra={"job_id": job.id, **error_fields(error)})
            self._finish_failed(run, error, "the result could not be committed")
            return
        except Exception as exc:
            _log.exception("job commit failed", extra={"job_id": job.id})
            self._finish_failed(
                run,
                CortexNavError(
                    ErrorCode.INTERNAL,
                    f"The result of job {job.id} could not be stored ({type(exc).__name__}). "
                    "Nothing was committed.",
                    f"job:{job.id}",
                ),
                "the result could not be committed",
            )
            return
        artifact_ids = tuple(dict.fromkeys(ref.id for ref in artifacts.values()))
        self._database.transition_job(
            job.id,
            JobState.SUCCEEDED,
            reason="outputs committed",
            output_ids=output_ids,
            artifact_ids=artifact_ids,
        )
        if run.summary:
            self._database.append_event(
                job.project_id,
                "job.summary",
                {"summary": run.summary},
                job_id=job.id,
                trace_id=job.trace_id,
            )
        _log.info(
            "job succeeded",
            extra={"job_id": job.id, "artifacts": len(artifact_ids), "outputs": len(output_ids)},
        )

    def _commit(
        self, run: _Run, store: ProjectStore, temp_dir: Path
    ) -> tuple[dict[str, ArtifactRef], dict[str, str]]:
        """Turn the worker's result into artifacts and stored objects in one manifest save."""
        job = run.record.job
        result = JobResult.model_validate_json((temp_dir / RESULT_FILE).read_bytes())
        committer = None if run.record.committer is None else resolve_callable(run.record.committer)

        def edit(editor: ManifestEditor) -> tuple[dict[str, ArtifactRef], dict[str, str]]:
            artifacts: dict[str, ArtifactRef] = {}
            for item in result.files:
                staged = stage_file(
                    temp_dir / item.relative_path,
                    extension=item.extension,
                    media_type=item.media_type,
                )
                reference = editor.commit_artifact(staged, produced_by_job_id=job.id)
                artifacts[item.role] = reference
                if reference.produced_by_job_id == job.id:
                    editor.record_lineage(
                        object_key("artifact", reference.id),
                        input_revisions=job.input_revisions,
                        parameters=job.parameters,
                        job_id=job.id,
                    )
            output_ids: dict[str, str] = {}
            if committer is not None:
                produced: Any = committer(
                    CommitContext(
                        job=job,
                        editor=editor,
                        artifacts=artifacts,
                        data=result.data,
                        summary=result.summary,
                    )
                )
                try:
                    output_ids = _OUTPUT_IDS.validate_python(dict(produced or {}))
                except (ValidationError, TypeError, ValueError) as exc:
                    raise CortexNavError(
                        ErrorCode.INTERNAL,
                        f"The committer of {job.kind.value} jobs returned output ids that "
                        "cannot be stored.",
                        f"job:{job.id}",
                    ) from exc
            return artifacts, output_ids

        return self._projects.edit(
            store, edit, cause=f"job:{job.id}", trace_id=job.trace_id, job_id=job.id
        )
