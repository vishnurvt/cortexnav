"""The live parts of a running service: tracking sessions and the robot manager.

One :class:`LiveServices` object exists per running application, beside the core services.
It is stored on ``app.state.live`` and handed to route functions through :func:`get_live`.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Final

from fastapi import Depends, Request
from pydantic import JsonValue

from mri_robot_core.clock import monotonic_ns, ns_to_s
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import ErrorInfo
from mri_robot_core.project import ProjectStore, StagedArtifact
from mri_robot_service.live.cell import (
    ROLES,
    Cell,
    CellCache,
    ManifestFile,
    default_manifest_file,
    install_setup,
    load_cell,
    setup_of,
)
from mri_robot_service.live.robot import RobotManager
from mri_robot_service.live.tracking import TrackingManager
from mri_robot_service.logging_setup import get_logger
from mri_robot_service.services import Services

__all__ = ["STOP_LIMIT_S", "LiveDep", "LiveServices", "get_live"]

STOP_LIMIT_S: Final = 10.0
"""Longest time, in seconds, the live services take to stop when the service shuts down."""

_log = get_logger("live")


class LiveServices:
    """Tracking, navigation setup and the robot for one running application."""

    def __init__(self, services: Services) -> None:
        self.services = services
        self.cells = CellCache()
        self.tracking = TrackingManager(self._publish)
        self.robot = RobotManager(services, self.tracking, self.cells)

    def start(self) -> None:
        """Start the robot manager's threads. Tracking starts on request."""
        self.robot.start()

    def stop(self) -> None:
        """Stop a supervised motion, every tracking session and every thread.

        Returns within :data:`STOP_LIMIT_S`. What has not ended by then is left behind:
        the threads are daemons and a tracking process ends when the service does, so
        neither can keep the service from exiting.
        """
        started = monotonic_ns()
        stopper = threading.Thread(target=self._stop_all, name="live-stop", daemon=True)
        stopper.start()
        stopper.join(STOP_LIMIT_S)
        duration_s = ns_to_s(monotonic_ns() - started)
        if stopper.is_alive():
            _log.error(
                "the live services did not stop in time",
                extra={"limit_s": STOP_LIMIT_S, "duration_s": duration_s},
            )
        else:
            _log.info("live services stopped", extra={"duration_s": duration_s})

    def _stop_all(self) -> None:
        try:
            self.robot.shutdown()
        finally:
            self.tracking.shutdown()

    def _publish(self, project_id: str, event_type: str, payload: Mapping[str, JsonValue]) -> None:
        try:
            self.services.database.append_event(project_id, event_type, payload)
        except Exception:  # an event that cannot be stored must not end a tracking thread
            _log.exception("live event not stored", extra={"event_type": event_type})

    # ------------------------------------------------------------------ setup

    def cell(self, store: ProjectStore) -> Cell:
        """The project's navigation setup, loaded and checked against its hashes."""
        return load_cell(store, self.cells)

    def install_setup(
        self, store: ProjectStore, files: Mapping[str, ManifestFile], trace_id: str | None
    ) -> tuple[dict[str, dict[str, JsonValue]], bool]:
        """Store a navigation setup in a project; returns its record and whether it changed.

        A change of the setup ends a running tracking session of the project, because that
        session works with the calibration it was started with.
        """
        staged: dict[str, StagedArtifact] = {}
        try:
            for role in ROLES:
                with store.artifact_writer(
                    extension="json", media_type="application/json"
                ) as writer:
                    writer.write(files[role].data)
                staged[role] = writer.finish()
            record, changed = self.services.projects.edit(
                store,
                lambda editor: install_setup(editor, staged, files),
                cause="navigation.setup",
                trace_id=trace_id,
            )
        finally:
            for item in staged.values():
                with contextlib.suppress(OSError):
                    Path(item.path).unlink(missing_ok=True)
        if changed:
            self._setup_changed(store, record, trace_id)
        return record, changed

    def _setup_changed(
        self,
        store: ProjectStore,
        record: Mapping[str, Mapping[str, JsonValue]],
        trace_id: str | None,
    ) -> None:
        self.services.database.append_event(
            store.project_id,
            "navigation.setup_changed",
            {
                "tracking_revision": store.manifest.revision_of("tracking"),
                "setup": {role: dict(entry) for role, entry in record.items()},
            },
            trace_id=trace_id,
        )
        error = ErrorInfo.from_error(
            CortexNavError(
                ErrorCode.CALIBRATION_INVALID,
                "The navigation setup of the project changed while tracking was running; "
                "tracking was stopped because it used the earlier calibration.",
                "tracking",
                action="Start tracking again.",
            )
        )
        self.tracking.stop(store.project_id, "setup_changed", error)

    def ensure_setup(self, store: ProjectStore, trace_id: str | None) -> None:
        """Give a project that records no setup the installation's default manifests."""
        if setup_of(store.manifest) is None:
            self.install_setup(
                store, {role: default_manifest_file(role) for role in ROLES}, trace_id
            )


def get_live(request: Request) -> LiveServices:
    """Return the running application's live services (FastAPI dependency)."""
    live: LiveServices = request.app.state.live
    return live


LiveDep = Annotated[LiveServices, Depends(get_live)]
