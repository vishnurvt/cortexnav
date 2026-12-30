"""Entry point of a job's worker process.

The service starts one worker per running job::

    python -m mri_robot_service.worker --database <state.sqlite> --job-id <id> \
        --report-fd <n> --parent-pid <pid>

The worker reads its job specification from the state database (read-only), opens a
read-only snapshot of the project, imports the job's handler and runs it. It talks to the
service through three channels:

* **report pipe** (``--report-fd``): one JSON object per line, from worker to service:
  ``started``, ``progress``, ``log``, then exactly one of ``done``, ``error`` or
  ``cancelled``.
* **standard input**: the service writes ``cancel`` to ask the handler to stop.
* **standard output and error**: redirected by the service into the job's log file. A
  failing handler's traceback is written there and nowhere else.

The handler's files stay under the project's ``tmp/jobs/<job id>/`` directory; the worker
commits nothing. If the service process dies, the kernel kills the worker.

Exit codes: 0 finished, 1 the handler failed, 3 stopped on request, 4 the service is gone.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import os
import signal
import sys
import threading
import time
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from mri_robot_core.clock import monotonic_ns, ns_to_s
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.project import job_temp_dir, read_project
from mri_robot_service.database import read_job_record
from mri_robot_service.jobs import RESULT_FILE, JobContext, JobResult, resolve_callable

__all__ = [
    "EXIT_CANCELLED",
    "EXIT_FAILED",
    "EXIT_OK",
    "EXIT_ORPHANED",
    "main",
]

EXIT_OK: Final = 0
EXIT_FAILED: Final = 1
EXIT_CANCELLED: Final = 3
EXIT_ORPHANED: Final = 4

_PR_SET_PDEATHSIG: Final = 1
_STDIN_FD: Final = 0
_PROGRESS_MIN_INTERVAL_NS: Final = 20_000_000


def _die_with_parent(parent_pid: int) -> None:
    """Ask the kernel to kill this process when the service that started it dies.

    Linux only; elsewhere the closed standard input still requests a stop. If the service
    has already gone by the time this runs, exit at once.
    """
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
            libc.prctl(_PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0)
        except (OSError, AttributeError):
            pass
    if os.getppid() != parent_pid:
        os._exit(EXIT_ORPHANED)


class _PipeReporter:
    """Sends the worker's messages to the service, one JSON line each."""

    def __init__(self, descriptor: int) -> None:
        self._descriptor = descriptor
        self._lock = threading.Lock()
        self._progress_lock = threading.Lock()
        self._last_progress_ns = 0
        self._last_progress: tuple[float, str] | None = None
        self._pending_progress: tuple[float, str] | None = None
        self._has_pending = threading.Event()
        self._flusher: threading.Thread | None = None

    def send(self, message: dict[str, Any]) -> None:
        data = json.dumps(message, allow_nan=False).encode("utf-8") + b"\n"
        with self._lock:
            view = memoryview(data)
            try:
                while view:
                    view = view[os.write(self._descriptor, view) :]
            except BrokenPipeError:
                # Nobody is listening: the service is gone, so the work has no owner.
                os._exit(EXIT_ORPHANED)

    def progress(self, fraction: float, message: str) -> None:
        """Send a progress update; updates closer than 20 ms apart are merged.

        Merging keeps the latest update and sends it once the interval has passed, so the
        last thing a handler reported before a long silent step is always delivered.
        """
        update = (fraction, message)
        with self._progress_lock:
            if update == self._last_progress and self._pending_progress is None:
                return
            now = monotonic_ns()
            if fraction >= 1.0 or now - self._last_progress_ns >= _PROGRESS_MIN_INTERVAL_NS:
                self._send_progress(update, now)
                return
            self._pending_progress = update
            self._has_pending.set()
            if self._flusher is None:
                self._flusher = threading.Thread(
                    target=self._flush_when_due, name="progress-flush", daemon=True
                )
                self._flusher.start()

    def flush_progress(self) -> None:
        """Send a merged update that is still waiting for its interval."""
        with self._progress_lock:
            if self._pending_progress is not None:
                self._send_progress(self._pending_progress, monotonic_ns())

    def _send_progress(self, update: tuple[float, str], now_ns: int) -> None:
        """Send ``update`` now. The caller holds the progress lock."""
        self._pending_progress = None
        self._has_pending.clear()
        self._last_progress_ns = now_ns
        self._last_progress = update
        self.send({"type": "progress", "fraction": update[0], "message": update[1]})

    def _flush_when_due(self) -> None:
        """Deliver the waiting update as soon as the merge interval since the last one ends."""
        while True:
            self._has_pending.wait()
            with self._progress_lock:
                if self._pending_progress is None:
                    continue
                now = monotonic_ns()
                remaining_ns = _PROGRESS_MIN_INTERVAL_NS - (now - self._last_progress_ns)
                if remaining_ns <= 0:
                    self._send_progress(self._pending_progress, now)
                    continue
            time.sleep(ns_to_s(remaining_ns))

    def log(self, message: str) -> None:
        print(f"[handler] {message}", flush=True)
        self.send({"type": "log", "message": message})


def _watch_for_cancel(cancel_event: threading.Event) -> None:
    """Set ``cancel_event`` when the service writes ``cancel`` or closes standard input.

    Reads the descriptor directly. A thread blocked in a buffered read of ``sys.stdin``
    holds that object's lock, and the interpreter then cannot shut down cleanly.
    """
    pending = b""
    while True:
        try:
            chunk = os.read(_STDIN_FD, 4096)
        except OSError:
            break
        if not chunk:
            break
        pending += chunk
        *lines, pending = pending.split(b"\n")
        if any(line.strip() == b"cancel" for line in lines):
            break
    cancel_event.set()


def _checked_result(result: object, temp_dir: Path) -> JobResult:
    """Validate what the handler returned and that every named file is really there."""
    if result is None:
        return JobResult()
    if not isinstance(result, JobResult):
        raise TypeError(
            f"a job handler returns a JobResult or None; this one returned {type(result).__name__}"
        )
    roles = [item.role for item in result.files]
    duplicates = sorted({role for role in roles if roles.count(role) > 1})
    if duplicates:
        raise ValueError(f"the result names the output role(s) {', '.join(duplicates)} twice")
    root = temp_dir.resolve()
    for item in result.files:
        path = temp_dir / item.relative_path
        if path.is_symlink() or not path.is_file() or root not in path.resolve().parents:
            raise ValueError(
                f"the output {item.role!r} ({item.relative_path}) is not a regular file inside "
                "the job's temporary directory"
            )
    return result


def _run(arguments: argparse.Namespace) -> int:
    reporter = _PipeReporter(arguments.report_fd)
    cancel_event = threading.Event()
    threading.Thread(
        target=_watch_for_cancel, args=(cancel_event,), name="cancel-watch", daemon=True
    ).start()
    job_id: str = arguments.job_id
    try:
        record, project = read_job_record(Path(arguments.database), job_id)
        job = record.job
        print(f"[worker] job {job.id} kind={job.kind.value} pid={os.getpid()} started", flush=True)
        temp_dir = job_temp_dir(project.path, job.id)
        context = JobContext(
            job=job,
            project=read_project(project.path),
            temp_dir=temp_dir,
            reporter=reporter,
            cancel_event=cancel_event,
        )
        handler = resolve_callable(record.handler)
        reporter.send({"type": "started", "pid": os.getpid(), "monotonic_ns": monotonic_ns()})
        result = _checked_result(handler(context), temp_dir)
        (temp_dir / RESULT_FILE).write_text(result.model_dump_json(), encoding="utf-8")
        reporter.flush_progress()
        reporter.send({"type": "done", "summary": result.summary})
        print(f"[worker] job {job_id} finished", flush=True)
        return EXIT_OK
    except CortexNavError as error:
        if error.code is ErrorCode.JOB_CANCELLED and cancel_event.is_set():
            reporter.send({"type": "cancelled"})
            print(f"[worker] job {job_id} stopped on request", flush=True)
            return EXIT_CANCELLED
        traceback.print_exc()
        reporter.send({"type": "error", "error": error.to_dict()})
        return EXIT_FAILED
    except Exception as exc:
        traceback.print_exc()
        failure = CortexNavError(
            ErrorCode.INTERNAL,
            f"The job stopped on an unexpected error ({type(exc).__name__}). The details are "
            "in the job's log.",
            f"job:{job_id}",
            details={"exception_type": type(exc).__name__},
        )
        reporter.send({"type": "error", "error": failure.to_dict()})
        return EXIT_FAILED


def main(argv: Sequence[str] | None = None) -> int:
    """Run one job and return the process exit code."""
    parser = argparse.ArgumentParser(prog="mri_robot_service.worker", description=__doc__)
    parser.add_argument("--database", required=True, help="path of the service's state.sqlite")
    parser.add_argument("--job-id", required=True, help="identifier of the job to run")
    parser.add_argument(
        "--report-fd", required=True, type=int, help="descriptor of the report pipe"
    )
    parser.add_argument("--parent-pid", required=True, type=int, help="process id of the service")
    arguments = parser.parse_args(argv)
    _die_with_parent(arguments.parent_pid)
    return _run(arguments)


if __name__ == "__main__":
    sys.exit(main())
