"""Projects: create, open, list, inspect, save, and check."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Path, Query
from pydantic import JsonValue

from mri_robot_core.errors import ErrorCode
from mri_robot_core.project import (
    IntegrityReport,
    LineageReport,
    ProjectStore,
    SaveReport,
    VerifyMode,
)
from mri_robot_service.http_errors import error_responses
from mri_robot_service.jobs import UNFINISHED_STATES
from mri_robot_service.logging_setup import current_trace_id
from mri_robot_service.schemas import (
    ProjectCreate,
    ProjectDetail,
    ProjectList,
    ProjectOpen,
    ProjectStatus,
    ProjectSummary,
)
from mri_robot_service.services import Services, ServicesDep

__all__ = ["ProjectId", "project_detail", "router"]

router = APIRouter(tags=["projects"])

ProjectId = Annotated[
    str, Path(description="Identifier of the project.", examples=["prj_phantom3"])
]


def project_detail(
    services: Services, store: ProjectStore, *, include_manifest: bool = True
) -> ProjectDetail:
    """Describe a project as the API returns it."""
    manifest = store.manifest
    integrity = store.integrity
    active = services.database.list_jobs(manifest.project_id, states=UNFINISHED_STATES, limit=10000)
    return ProjectDetail(
        id=manifest.project_id,
        name=manifest.name,
        path=str(store.directory),
        created_utc=manifest.created_utc,
        updated_utc=manifest.updated_utc,
        schema_version=manifest.schema_version,
        generation=manifest.generation,
        collection_revisions=dict(manifest.collection_revisions),
        object_revisions=dict(manifest.object_revisions),
        counts=manifest.counts(),
        status=ProjectStatus(
            integrity_ok=integrity.ok,
            artifact_issue_count=len(integrity.issues),
            unavailable_objects=list(integrity.unavailable_objects),
            invalid_objects=sorted(manifest.invalidations),
            recovered_from_backup=integrity.recovered_from_backup,
            active_jobs=len(active),
        ),
        integrity=integrity,
        invalidations=dict(manifest.invalidations),
        latest_event_sequence=services.database.latest_event_sequence(manifest.project_id),
        manifest=manifest if include_manifest else None,
    )


def _integrity_payload(report: IntegrityReport) -> dict[str, JsonValue]:
    return {
        "mode": report.mode.value,
        "integrity_ok": report.ok,
        "artifact_count": report.artifact_count,
        "artifact_issue_count": len(report.issues),
        "unavailable_objects": [*report.unavailable_objects[:200]],
        "recovered_from_backup": report.recovered_from_backup,
        "migrated_from_schema": report.migrated_from_schema,
    }


@router.post(
    "/projects",
    response_model=ProjectDetail,
    status_code=201,
    summary="Create a project",
    description=(
        "Creates an empty project in its own directory under the service's home and "
        "returns it. The project is saved before the response is sent."
    ),
    responses=error_responses(ErrorCode.REVISION_CONFLICT),
)
def create_project(body: ProjectCreate, services: ServicesDep) -> ProjectDetail:
    """Create an empty project and announce it on its event stream."""
    store = services.projects.create(body.name, body.project_id)
    services.database.append_event(
        store.project_id,
        "project.created",
        {"name": store.manifest.name, "path": str(store.directory)},
        trace_id=current_trace_id(),
    )
    return project_detail(services, store)


@router.get(
    "/projects",
    response_model=ProjectList,
    summary="List the known projects",
    description="Lists the projects in the service's index, most recently opened first.",
    responses=error_responses(),
)
def list_projects(services: ServicesDep) -> ProjectList:
    """Return the project index."""
    return ProjectList(
        projects=[
            ProjectSummary(
                id=record.id,
                name=record.name,
                path=str(record.path),
                created_utc=record.created_utc,
                last_opened_utc=record.last_opened_utc,
                directory_present=record.path.is_dir(),
            )
            for record in services.projects.list()
        ]
    )


@router.post(
    "/projects/open",
    response_model=ProjectDetail,
    summary="Open an existing project directory",
    description=(
        "Opens a project directory, for example one that was moved or copied here, checks "
        "its artifacts and adds it to the index. The project opens even when artifacts are "
        "missing or damaged: `integrity.issues` lists each one with the objects that depend "
        "on it, and those objects are reported in `status.unavailable_objects`. The path "
        "must lie under the service's projects directory or a configured data root."
    ),
    responses=error_responses(
        ErrorCode.PATH_NOT_ALLOWED, ErrorCode.NOT_FOUND, ErrorCode.INVALID_STATE
    ),
)
def open_project(body: ProjectOpen, services: ServicesDep) -> ProjectDetail:
    """Open a project directory and report its integrity."""
    store = services.projects.open_directory(body.path, verify=body.verify)
    services.database.append_event(
        store.project_id,
        "project.opened",
        _integrity_payload(store.integrity),
        trace_id=current_trace_id(),
    )
    return project_detail(services, store)


@router.get(
    "/projects/{project_id}",
    response_model=ProjectDetail,
    summary="Get a project",
    description=(
        "Returns the project's manifest, the current revision of every collection and "
        "object, and its status: artifact integrity, results marked invalid, and active jobs."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def get_project(
    project_id: ProjectId,
    services: ServicesDep,
    include_manifest: Annotated[
        bool, Query(description="Set to false to leave the full manifest out of the response.")
    ] = True,
) -> ProjectDetail:
    """Return a project with its revisions and status."""
    store = services.projects.get(project_id)
    return project_detail(services, store, include_manifest=include_manifest)


@router.post(
    "/projects/{project_id}/save",
    response_model=SaveReport,
    summary="Save a checkpoint",
    description=(
        "Writes the project's manifest to disk again in one atomic step and reports what "
        "was written. Every edit is already saved when its own request returns; this "
        "confirms the state on disk and measures the save."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND, ErrorCode.REVISION_CONFLICT),
)
def save_project(project_id: ProjectId, services: ServicesDep) -> SaveReport:
    """Checkpoint the project and announce the save."""
    report = services.projects.get(project_id).checkpoint()
    services.database.append_event(
        project_id,
        "project.saved",
        {
            "generation": report.generation,
            "manifest_sha256": report.manifest_sha256,
            "manifest_size_bytes": report.manifest_size_bytes,
            "duration_s": report.duration_s,
        },
        trace_id=current_trace_id(),
    )
    return report


@router.get(
    "/projects/{project_id}/integrity",
    response_model=IntegrityReport,
    summary="Check the project's artifacts",
    description=(
        "Checks every artifact file again and returns the report. Each missing or damaged "
        "file is listed with the objects that cannot be used without it."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def check_integrity(
    project_id: ProjectId,
    services: ServicesDep,
    mode: Annotated[
        VerifyMode,
        Query(description="`hash` reads every file; `presence` checks existence and size."),
    ] = VerifyMode.HASH,
) -> IntegrityReport:
    """Verify the artifacts and remember the result as the project's integrity status."""
    return services.projects.get(project_id).verify(mode)


@router.get(
    "/projects/{project_id}/lineage",
    response_model=LineageReport,
    summary="Where a stored object came from",
    description=(
        "Reports the inputs and configuration a stored object was made from, the revision "
        "of each input now, and whether the object is still valid and available."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def get_lineage(
    project_id: ProjectId,
    services: ServicesDep,
    key: Annotated[
        str,
        Query(
            description="Object key, `<kind>:<id>`.",
            examples=["point_registration:reg_1"],
            min_length=3,
            max_length=200,
        ),
    ],
) -> LineageReport:
    """Return the lineage of one stored object."""
    return services.projects.get(project_id).lineage(key)
