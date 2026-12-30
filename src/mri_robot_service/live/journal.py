"""The executions a service started and has not seen end, kept in the service home.

An entry is written before an execute request leaves and removed when the robot bridge has
confirmed how the motion ended. A service that starts finds here the plans whose outcome it
has to reconcile with the bridge, without opening every project it knows.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
from pathlib import Path
from typing import Final

from mri_robot_service.logging_setup import get_logger

__all__ = ["JOURNAL_FILE_NAME", "ExecutionJournal"]

JOURNAL_FILE_NAME: Final = "robot_executions.json"
_SCHEMA: Final = "cortexnav.robot_executions"

_log = get_logger("robot")

Entry = tuple[str, str]
"""Project id and plan id."""


class ExecutionJournal:
    """A small file listing unfinished executions as ``(project_id, plan_id)``.

    Every change rewrites the file through a temporary file and a rename, so a reader
    never sees half a list. A file that cannot be read counts as empty and is logged.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()

    def entries(self) -> list[Entry]:
        """The unfinished executions, in the order they were started."""
        with self._lock:
            return self._read()

    def add(self, project_id: str, plan_id: str) -> None:
        """Record an execution that is about to be requested."""
        with self._lock:
            entries = self._read()
            if (project_id, plan_id) not in entries:
                self._write([*entries, (project_id, plan_id)])

    def remove(self, project_id: str, plan_id: str) -> None:
        """Forget an execution whose end the bridge has confirmed."""
        with self._lock:
            entries = self._read()
            if (project_id, plan_id) in entries:
                self._write([entry for entry in entries if entry != (project_id, plan_id)])

    def _read(self) -> list[Entry]:
        try:
            document = json.loads(self._path.read_text(encoding="utf-8"))
            return [
                (str(item["project_id"]), str(item["plan_id"])) for item in document["executions"]
            ]
        except FileNotFoundError:
            return []
        except (OSError, ValueError, KeyError, TypeError):
            _log.exception("execution journal unreadable", extra={"path": str(self._path)})
            return []

    def _write(self, entries: list[Entry]) -> None:
        document = {
            "schema": _SCHEMA,
            "schema_version": 1,
            "executions": [
                {"project_id": project_id, "plan_id": plan_id} for project_id, plan_id in entries
            ],
        }
        temporary = self._path.with_suffix(".json.tmp")
        try:
            temporary.write_text(json.dumps(document, indent=1), encoding="utf-8")
            os.replace(temporary, self._path)
        except OSError:
            _log.exception("execution journal not written", extra={"path": str(self._path)})
            with contextlib.suppress(OSError):
                temporary.unlink(missing_ok=True)
