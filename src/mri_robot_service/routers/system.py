"""Liveness and capabilities."""

from __future__ import annotations

import os
import platform
import sqlite3
import sys
from importlib import metadata
from typing import Final

from fastapi import APIRouter

from mri_robot_core.clock import clock_discipline, monotonic_ns, ns_to_s
from mri_robot_core.errors import CortexNavError
from mri_robot_core.models import EVENT_PAYLOAD_MAX_BYTES, JobKind, VolumeFormat
from mri_robot_service.bridge_client import BridgeClient, BridgeHealth
from mri_robot_service.http_errors import error_responses
from mri_robot_service.schemas import (
    Capabilities,
    ClockStatus,
    DatabaseStatus,
    Health,
    JobEngineStatus,
    JobKindCapability,
    RobotBackendIdentity,
    RobotCapabilities,
    RobotStatus,
)
from mri_robot_service.services import ServicesDep

__all__ = ["API_VERSION", "SERVICE_NAME", "router", "service_version"]

SERVICE_NAME: Final = "cortexnav"
API_VERSION: Final = "1"

_BRIDGE_PROBE_TIMEOUT_S: Final = 0.25
_DISTRIBUTIONS: Final = (
    "numpy",
    "scipy",
    "SimpleITK",
    "nibabel",
    "pydicom",
    "pydantic",
    "opencv-contrib-python-headless",
    "fastapi",
    "starlette",
    "uvicorn",
    "httpx",
    "psutil",
)

router = APIRouter(tags=["service"])


def service_version() -> str:
    """Return the installed version of the CortexNav distribution."""
    try:
        return metadata.version(SERVICE_NAME)
    except metadata.PackageNotFoundError:
        return "0+unknown"


def _installed_version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _backend_identity(health: BridgeHealth) -> RobotBackendIdentity:
    backend = health.backend
    return RobotBackendIdentity(
        hardware_plugin=backend.hardware_plugin,
        expected_hardware_plugin=backend.expected_hardware_plugin,
        verified=backend.verified,
        violation=backend.violation,
        simulation=health.simulation,
        detail=backend.detail,
    )


def _robot_status(bridge: BridgeClient) -> RobotStatus:
    """Ask the bridge for its health once, quickly, and report what came back."""
    started = monotonic_ns()
    try:
        health = bridge.health(probe_timeout_s=_BRIDGE_PROBE_TIMEOUT_S)
    except CortexNavError as error:
        return RobotStatus(
            bridge_url=bridge.base_url,
            bridge_reachable=False,
            probe_s=ns_to_s(monotonic_ns() - started),
            ready=None,
            not_ready_reasons=[],
            backend=None,
            problem=error.message,
        )
    return RobotStatus(
        bridge_url=bridge.base_url,
        bridge_reachable=True,
        probe_s=ns_to_s(monotonic_ns() - started),
        ready=health.ready,
        not_ready_reasons=list(health.not_ready_reasons),
        backend=_backend_identity(health),
        problem=None,
    )


def _robot_capabilities(bridge: BridgeClient) -> RobotCapabilities | None:
    """Identity of the robot backend, or ``None`` when the bridge does not answer."""
    try:
        health = bridge.health(probe_timeout_s=_BRIDGE_PROBE_TIMEOUT_S)
    except CortexNavError:
        return None
    return RobotCapabilities(
        bridge_api_version=health.api_version,
        backend=_backend_identity(health),
        ros_distro=health.ros.distro,
        planner_ids=list(health.planner_ids),
    )


@router.get(
    "/health",
    response_model=Health,
    summary="Liveness of the service",
    description=(
        "Reports whether the service process can serve requests and whether its state "
        "database answers. The robot is reported in its own field, from one quick health "
        "request to the robot bridge, and never changes `status`: the service is healthy "
        "with the robot simulation stopped."
    ),
    responses=error_responses(),
)
def health(services: ServicesDep) -> Health:
    """Return the liveness of the process, the database, the job engine and the bridge."""
    try:
        journal = services.database.journal_mode()
        database = DatabaseStatus(ok=True, journal=journal)
        stats = services.engine.stats()
    except sqlite3.Error:
        database = DatabaseStatus(ok=False, journal="unknown")
        stats = {"running": 0, "queued": 0, "max_workers": services.settings.max_workers}
    return Health(
        status="ok" if database.ok else "degraded",
        service=SERVICE_NAME,
        version=service_version(),
        pid=os.getpid(),
        started_utc=services.started_utc,
        uptime_s=ns_to_s(monotonic_ns() - services.started_ns),
        database=database,
        jobs=JobEngineStatus(**stats),
        event_stream_clients=services.broker.subscriber_count,
        robot=_robot_status(services.bridge),
    )


@router.get(
    "/capabilities",
    response_model=Capabilities,
    summary="What this installation can do",
    description=(
        "Lists the image formats and job kinds this service can handle, the identity of "
        "the computation backend and of the robot backend, the versions of the runtime and "
        "its dependencies, the clock used for ages and timeouts, and the configured limits. "
        "All lengths in the API are metres."
    ),
    responses=error_responses(),
)
def capabilities(services: ServicesDep) -> Capabilities:
    """Return formats, job kinds, backend identities, versions, clock and limits."""
    settings = services.settings
    can_import = services.registry.has(JobKind.VOLUME_IMPORT)
    return Capabilities(
        service=SERVICE_NAME,
        version=service_version(),
        api_version=API_VERSION,
        backend={
            "implementation": "mri_robot_service",
            "python_implementation": platform.python_implementation(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "executable": sys.executable,
            "sqlite": sqlite3.sqlite_version,
        },
        runtime_versions={name: _installed_version(name) for name in _DISTRIBUTIONS},
        volume_formats=[item.value for item in VolumeFormat] if can_import else [],
        job_kinds=[
            JobKindCapability(kind=kind, available=services.registry.has(kind)) for kind in JobKind
        ],
        robot=_robot_capabilities(services.bridge),
        clock=ClockStatus(**clock_discipline()),
        limits={
            "max_workers": settings.max_workers,
            "cancel_grace_s": settings.cancel_grace_s,
            "terminate_grace_s": settings.terminate_grace_s,
            "artifact_inline_max_bytes": settings.artifact_inline_max_bytes,
            "event_payload_max_bytes": EVENT_PAYLOAD_MAX_BYTES,
            "sse_keepalive_s": settings.sse_keepalive_s,
        },
        data_roots=[str(root) for root in settings.data_roots],
        length_unit="metre",
    )
