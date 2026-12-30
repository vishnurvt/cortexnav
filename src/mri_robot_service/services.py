"""The long-lived parts of a running service and how they start and stop.

One :class:`Services` object exists per running application. It is built when the
application starts, stored on ``app.state.services``, and handed to route functions through
:func:`get_services`.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import Depends, Request

from mri_robot_core.clock import monotonic_ns, utc_now_iso
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.project import InvalidationRule
from mri_robot_service.bridge_client import BridgeClient
from mri_robot_service.config import Settings
from mri_robot_service.database import StateDatabase
from mri_robot_service.engine import JobEngine
from mri_robot_service.events import EventBroker
from mri_robot_service.jobs import JobRegistry
from mri_robot_service.logging_setup import get_logger
from mri_robot_service.project_registry import ProjectRegistry

__all__ = [
    "HomeLock",
    "Services",
    "ServicesDep",
    "get_services",
    "start_services",
    "stop_services",
]

_log = get_logger("service")


class HomeLock:
    """An exclusive lock on the service's home directory, held while the service runs.

    The state database has one writer. The lock makes a second service on the same home
    fail at start-up instead of interrupting the first one's jobs.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._descriptor: int | None = None

    def acquire(self) -> None:
        """Take the lock; raises ``CortexNavError(INVALID_STATE)`` when it is already held."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self._path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(descriptor)
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"Another CortexNav service is already running on the home directory "
                f"{self._path.parent}.",
                "settings.home",
                action="Stop the other service, or start this one with a different CORTEXNAV_HOME.",
            ) from exc
        self._descriptor = descriptor

    def release(self) -> None:
        """Give the lock up. Does nothing when it is not held."""
        if self._descriptor is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(self._descriptor, fcntl.LOCK_UN)
            os.close(self._descriptor)
            self._descriptor = None


@dataclass(frozen=True)
class Services:
    """Everything a request handler may need.

    ``started_ns`` is a raw monotonic reading for the uptime; ``started_utc`` is for display.
    ``interrupted_job_ids`` are the jobs a previous service process left unfinished, which
    this start marked ``INTERRUPTED``.
    """

    settings: Settings
    database: StateDatabase
    broker: EventBroker
    projects: ProjectRegistry
    registry: JobRegistry
    engine: JobEngine
    bridge: BridgeClient
    lock: HomeLock
    started_ns: int
    started_utc: str
    interrupted_job_ids: tuple[str, ...]


def start_services(
    settings: Settings,
    registry: JobRegistry,
    invalidation_rule: InvalidationRule | None = None,
) -> Services:
    """Open the state database, recover unfinished jobs and return the running parts.

    Raises ``CortexNavError(INVALID_STATE)`` when another service holds the home directory
    or the state database was written by a different schema.
    """
    lock = HomeLock(settings.lock_path)
    lock.acquire()
    try:
        for directory in (settings.projects_dir, settings.job_logs_dir):
            directory.mkdir(parents=True, exist_ok=True)
        database = StateDatabase(settings.state_database_path)
    except BaseException:
        lock.release()
        raise
    bridge: BridgeClient | None = None
    try:
        bridge = BridgeClient(
            settings.bridge_url,
            connect_timeout_s=settings.bridge_connect_timeout_s,
            timeout_s=settings.bridge_timeout_s,
        )
        broker = EventBroker()
        database.add_listener(broker.publish)
        projects = ProjectRegistry(settings, database, invalidation_rule=invalidation_rule)
        engine = JobEngine(settings, database, projects, registry)
        interrupted = engine.start()
    except BaseException:
        if bridge is not None:
            bridge.close()
        database.close()
        lock.release()
        raise
    _log.info(
        "service started",
        extra={
            "home": str(settings.home),
            "max_workers": settings.max_workers,
            "job_kinds": [kind.value for kind in registry.kinds()],
            "interrupted_jobs": len(interrupted),
        },
    )
    return Services(
        settings=settings,
        database=database,
        broker=broker,
        projects=projects,
        registry=registry,
        engine=engine,
        bridge=bridge,
        lock=lock,
        started_ns=monotonic_ns(),
        started_utc=utc_now_iso(),
        interrupted_job_ids=tuple(job.id for job in interrupted),
    )


def stop_services(services: Services) -> None:
    """End the event streams, stop every job, close what is open and release the home."""
    services.broker.close()
    try:
        services.engine.shutdown()
    finally:
        services.bridge.close()
        services.database.close()
        services.lock.release()
    _log.info("service stopped")


def get_services(request: Request) -> Services:
    """Return the running application's services (FastAPI dependency)."""
    services: Services = request.app.state.services
    return services


ServicesDep = Annotated[Services, Depends(get_services)]
