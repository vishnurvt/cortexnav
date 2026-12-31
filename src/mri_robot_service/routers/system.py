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
from mri_robot_core.image_io import (
    DICOM_SETTING_DEFAULTS,
    NIFTI_SETTING_DEFAULTS,
    SUPPORTED_DTYPES,
    SUPPORTED_TRANSFER_SYNTAXES,
)
from mri_robot_core.image_io.dicom import MR_IMAGE_STORAGE
from mri_robot_core.models import (
    EVENT_PAYLOAD_MAX_BYTES,
    AffineSelection,
    DataOrigin,
    JobKind,
    PointRegistrationMethod,
    RegistrationStatus,
    SpatialUnit,
    VolumeFormat,
)
from mri_robot_core.registration import (
    DEFAULT_LOCALIZER_RADIUS_M,
    METRIC_MATTES,
    OPTIMIZER_REGULAR_STEP,
    QUALITY_FLAGS,
    default_image_registration_parameters,
    default_point_registration_parameters,
)
from mri_robot_service.bridge_client import BridgeClient, BridgeHealth
from mri_robot_service.http_errors import error_responses
from mri_robot_service.job_models import REPORT_ARTIFACTS
from mri_robot_service.jobs import JobRegistry
from mri_robot_service.phantom_design import phantom_design
from mri_robot_service.registration_jobs import IMAGE_ARTIFACT_ROLES
from mri_robot_service.schemas import (
    Capabilities,
    ClockStatus,
    DatabaseStatus,
    Health,
    ImagingCapabilities,
    JobEngineStatus,
    JobKindCapability,
    RegistrationCapabilities,
    ReportCapabilities,
    RobotBackendIdentity,
    RobotCapabilities,
    RobotStatus,
)
from mri_robot_service.services import ServicesDep
from mri_robot_service.volume_access import MEDIA_NIFTI, MEDIA_NPY, ROLE_NIFTI, ROLE_VOXELS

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
    "jinja2",
    "matplotlib",
)

_NOT_JOBS: Final = {
    JobKind.ROBOT_EXECUTION: (
        "A motion is not a queued job: the service supervises it itself while it runs. A "
        "stored plan is run with POST /projects/{project_id}/robot/plans/{plan_id}/execute "
        "and stopped with POST /projects/{project_id}/robot/stop."
    ),
}
"""Job kinds of the data model whose work this service offers without a job, and how."""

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


def _imaging_capabilities(registry: JobRegistry) -> ImagingCapabilities | None:
    if not registry.has(JobKind.VOLUME_IMPORT):
        return None
    return ImagingCapabilities(
        formats={
            VolumeFormat.NIFTI.value: "A .nii or .nii.gz file (NIfTI-1 or NIfTI-2), 3D.",
            VolumeFormat.DICOM.value: "A folder holding one classic single-frame MR series, "
            "or several with series_key naming one.",
        },
        affine_selections=[item.value for item in AffineSelection],
        unit_overrides=[item.value for item in SpatialUnit if item is not SpatialUnit.UNKNOWN],
        nifti_setting_defaults=dict(NIFTI_SETTING_DEFAULTS),
        dicom_setting_defaults=dict(DICOM_SETTING_DEFAULTS),
        dicom_sop_classes={MR_IMAGE_STORAGE: "MR Image Storage"},
        dicom_transfer_syntaxes=dict(SUPPORTED_TRANSFER_SYNTAXES),
        voxel_types=list(SUPPORTED_DTYPES),
        data_origins=[item.value for item in DataOrigin],
        stored_artifacts={ROLE_VOXELS: MEDIA_NPY, ROLE_NIFTI: MEDIA_NIFTI},
        world="RAS, metres",
    )


def _registration_capabilities(registry: JobRegistry) -> RegistrationCapabilities | None:
    if not (registry.has(JobKind.POINT_REGISTRATION) or registry.has(JobKind.IMAGE_REGISTRATION)):
        return None
    return RegistrationCapabilities(
        point_methods=[item.value for item in PointRegistrationMethod],
        point_defaults=default_point_registration_parameters().model_dump(mode="json"),
        image_transform="rigid",
        image_metric=METRIC_MATTES,
        image_optimizer=OPTIMIZER_REGULAR_STEP,
        image_interpolators=["linear", "bspline"],
        image_defaults=default_image_registration_parameters().model_dump(mode="json"),
        image_backend=f"SimpleITK {_installed_version('SimpleITK')}",
        statuses=[item.value for item in RegistrationStatus],
        quality_flags=dict(QUALITY_FLAGS),
        image_artifacts=list(IMAGE_ARTIFACT_ROLES),
        fiducial_localizer_default_radius_m=DEFAULT_LOCALIZER_RADIUS_M,
    )


def _report_capabilities(registry: JobRegistry) -> ReportCapabilities | None:
    if not registry.has(JobKind.REPORT):
        return None
    return ReportCapabilities(
        formats={role: media_type for role, (media_type, _) in REPORT_ARTIFACTS.items()},
        renderer="mri_robot_core.reporting",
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
        "Lists the image formats and job kinds this service can handle, the import "
        "settings and their defaults, the registration methods with their default "
        "parameters, the phantom design in use, the identity of the computation backend and "
        "of the robot backend, the versions of the runtime and its dependencies, the clock "
        "used for ages and timeouts, and the configured limits. All lengths in the API are "
        "metres."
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
            JobKindCapability(
                kind=kind,
                available=services.registry.has(kind),
                note="" if services.registry.has(kind) else _NOT_JOBS.get(kind, ""),
            )
            for kind in JobKind
        ],
        imaging=_imaging_capabilities(services.registry),
        registration=_registration_capabilities(services.registry),
        reports=_report_capabilities(services.registry),
        phantom_design=phantom_design().identity(),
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
