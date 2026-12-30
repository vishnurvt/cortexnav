"""The projects the service knows: an index of directories and the stores opened from them.

A project is a directory (see :mod:`mri_robot_core.project`). The index in the state
database maps a project id to its directory, so a project may live under
``CORTEXNAV_HOME/projects`` or anywhere inside a configured data root. Stores are opened on
first use and kept; every caller in the service shares one store per project, which
serialises their edits.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final, TypeVar

from pydantic import JsonValue

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.project import (
    MANIFEST_FILE,
    InvalidationRule,
    ManifestEditor,
    ProjectManifest,
    ProjectStore,
    VerifyMode,
    read_project,
)
from mri_robot_service.config import Settings
from mri_robot_service.database import ProjectRecord, StateDatabase
from mri_robot_service.logging_setup import get_logger
from mri_robot_service.paths import resolve_allowed_path

__all__ = ["ProjectRegistry"]

_log = get_logger("projects")

T = TypeVar("T")

_INVALIDATIONS_LISTED: Final = 100
_REASON_MAX_CHARS: Final = 300


def _project_not_found(project_id: str) -> CortexNavError:
    return CortexNavError(
        ErrorCode.NOT_FOUND,
        f"There is no project {project_id!r}.",
        f"project:{project_id}",
        action="Check the project id, or open the project's directory first.",
    )


class ProjectRegistry:
    """Creates, opens and hands out project stores."""

    def __init__(
        self,
        settings: Settings,
        database: StateDatabase,
        *,
        invalidation_rule: InvalidationRule | None = None,
    ) -> None:
        self._settings = settings
        self._database = database
        self._rule = invalidation_rule
        self._lock = threading.RLock()
        self._stores: dict[str, ProjectStore] = {}
        self._edit_locks: dict[str, threading.Lock] = {}

    def create(self, name: str, project_id: str | None = None) -> ProjectStore:
        """Create an empty project under ``CORTEXNAV_HOME/projects`` and index it.

        Raises ``CortexNavError(REVISION_CONFLICT)`` when the id is already in use.
        """
        with self._lock:
            chosen = project_id or f"prj_{uuid.uuid4().hex[:12]}"
            if self._database.get_project(chosen) is not None:
                raise CortexNavError(
                    ErrorCode.REVISION_CONFLICT,
                    f"A project with the id {chosen!r} already exists.",
                    f"project:{chosen}",
                    action="Choose another project id, or leave it out to have one assigned.",
                )
            store = ProjectStore.create(
                self._settings.projects_dir.resolve() / chosen,
                name=name,
                project_id=chosen,
                invalidation_rule=self._rule,
            )
            self._index(store)
            self._stores[store.project_id] = store
            return store

    def open_directory(self, path: str, *, verify: VerifyMode | None = None) -> ProjectStore:
        """Open an existing project directory, check its artifacts and index it.

        The directory must lie under ``CORTEXNAV_HOME/projects`` or a configured data root.
        Opening a project that is already open checks its artifacts again and returns it.

        Raises ``PATH_NOT_ALLOWED`` or ``NOT_FOUND`` for the path, ``INVALID_INPUT`` for a
        manifest this installation cannot read, and ``INVALID_STATE`` when a different
        directory is already open under the same project id.
        """
        mode = self._settings.verify_on_open if verify is None else verify
        directory = resolve_allowed_path(
            path,
            (self._settings.projects_dir, *self._settings.data_roots),
            purpose="project directory",
            no_roots_action="Set CORTEXNAV_DATA_ROOTS to the directories that hold your projects.",
        )
        if not directory.is_dir():
            raise CortexNavError(
                ErrorCode.NOT_FOUND,
                f"{directory} is not a directory, so it cannot be opened as a project.",
                "path",
            )
        with self._lock:
            project_id = read_project(directory).manifest.project_id
            known = self._database.get_project(project_id)
            if (
                known is not None
                and known.path != directory
                and (known.path / MANIFEST_FILE).is_file()
            ):
                raise CortexNavError(
                    ErrorCode.INVALID_STATE,
                    f"Project {project_id} is already open from {known.path}; {directory} holds "
                    "a project with the same id.",
                    f"project:{project_id}",
                    action="Close or remove the other copy, or work with the one that is open.",
                    details={"open_path": str(known.path), "requested_path": str(directory)},
                )
            existing = self._stores.get(project_id)
            if existing is not None and existing.directory == directory:
                existing.verify(mode)
                self._index(existing)
                return existing
            store = ProjectStore.open(directory, verify=mode, invalidation_rule=self._rule)
            store.remove_temp()
            self._index(store)
            self._stores[project_id] = store
            return store

    def get(self, project_id: str) -> ProjectStore:
        """Return the store of an indexed project, opening it on first use.

        Raises ``CortexNavError(NOT_FOUND)`` when the id is not indexed or its directory no
        longer holds a project.
        """
        with self._lock:
            store = self._stores.get(project_id)
            if store is not None:
                return store
            record = self._database.get_project(project_id)
            if record is None:
                raise _project_not_found(project_id)
            if not record.path.is_dir():
                raise CortexNavError(
                    ErrorCode.NOT_FOUND,
                    f"The directory of project {project_id}, {record.path}, no longer exists.",
                    f"project:{project_id}",
                    action="Restore the project directory, or open it from its new location.",
                    details={"path": str(record.path)},
                )
            store = ProjectStore.open(
                record.path, verify=self._settings.verify_on_open, invalidation_rule=self._rule
            )
            # First use in this service session: no job of this session can be writing here
            # yet, so whatever is under tmp/ was left behind by an earlier one.
            store.remove_temp()
            self._stores[project_id] = store
            _log.info(
                "project opened",
                extra={"project_id": project_id, "integrity_ok": store.integrity.ok},
            )
            return store

    def edit(
        self,
        store: ProjectStore,
        change: Callable[[ManifestEditor], T],
        *,
        cause: str,
        trace_id: str | None,
        job_id: str | None = None,
        announce: Callable[[T, ProjectManifest], tuple[str, Mapping[str, JsonValue]]] | None = None,
    ) -> T:
        """Apply one atomic edit to a project and publish what it changed.

        ``change`` runs against the editor of one manifest save (see
        :meth:`mri_robot_core.project.ProjectStore.apply`). After the save, ``announce``
        turns the result and the saved manifest into the event to publish (type and
        payload). If the edit made stored results invalid, a ``results.invalidated`` event
        follows, naming each result, the reason and ``cause``.

        Every edit the service makes goes through here, one at a time per project, so the
        events appear in the order of the saves.
        """
        project_id = store.project_id
        with self._lock:
            lock = self._edit_locks.setdefault(project_id, threading.Lock())
        with lock:
            before = store.manifest.invalidations
            result = store.apply(change)
            manifest = store.manifest
            if announce is not None:
                event_type, payload = announce(result, manifest)
                self._database.append_event(
                    project_id, event_type, payload, job_id=job_id, trace_id=trace_id
                )
            marks = [
                mark for key, mark in manifest.invalidations.items() if before.get(key) != mark
            ]
            if marks:
                self._database.append_event(
                    project_id,
                    "results.invalidated",
                    {
                        "cause": cause,
                        "count": len(marks),
                        "items": [
                            {
                                "key": mark.object_key,
                                "revision": mark.object_revision,
                                "reason": mark.reason[:_REASON_MAX_CHARS],
                                "caused_by": mark.caused_by,
                            }
                            for mark in marks[:_INVALIDATIONS_LISTED]
                        ],
                    },
                    job_id=job_id,
                    trace_id=trace_id,
                )
        return result

    def record(self, project_id: str) -> ProjectRecord:
        """Return the index entry of a project; raises ``NOT_FOUND`` when there is none."""
        record = self._database.get_project(project_id)
        if record is None:
            raise _project_not_found(project_id)
        return record

    def list(self) -> list[ProjectRecord]:
        """Return every indexed project, most recently opened first."""
        return self._database.list_projects()

    def directory_of(self, project_id: str) -> Path | None:
        """Return an indexed project's directory without opening it, or ``None``."""
        record = self._database.get_project(project_id)
        return None if record is None else record.path

    def _index(self, store: ProjectStore) -> None:
        manifest = store.manifest
        self._database.register_project(
            project_id=manifest.project_id,
            name=manifest.name,
            path=store.directory,
            created_utc=manifest.created_utc,
        )
