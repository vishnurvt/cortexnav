"""Reports: render a measured report of a project's stored results, and read the stored ones."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Path

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import Job, JobKind
from mri_robot_core.project import ProjectStore, ReportRecord, object_key
from mri_robot_service.http_errors import error_responses
from mri_robot_service.job_models import REPORT_INPUTS, ReportJob
from mri_robot_service.logging_setup import current_trace_id
from mri_robot_service.routers.projects import ProjectId
from mri_robot_service.routers.volumes import artifact_links
from mri_robot_service.schemas_imaging import ReportList, ReportRequest, ReportView
from mri_robot_service.services import ServicesDep

__all__ = ["router"]

router = APIRouter(tags=["reports"])

ReportId = Annotated[str, Path(description="Identifier of the report.", examples=["rep_1a2b3c4d"])]


def _view(store: ProjectStore, report: ReportRecord) -> ReportView:
    manifest = store.manifest
    changed = sorted(
        key
        for key, revision in report.input_revisions.items()
        if manifest.revision_of(key) != revision
    )
    return ReportView(
        report=report,
        current=not changed,
        changed_inputs=changed,
        artifacts=artifact_links(store, dict(report.artifact_ids)),
    )


@router.post(
    "/projects/{project_id}/reports",
    response_model=Job,
    status_code=202,
    summary="Render a report of the project's stored results",
    description=(
        "Queues a job that renders the project's report from what the project stores: one "
        "row per registration with its status, fitted pairs, inliers, fiducial registration "
        "error, measured duration and, for a point registration on a generated phantom "
        "image, the error measured at independent points. Nothing is computed again and no "
        "figure is estimated; a quantity the project does not hold is left empty, and the "
        "parts a project stores no table for (tracking frames, robot scenarios) are listed "
        "as not measured. The report states whether the data is generated or imported and "
        "gives no accuracy for imported images.\n\n"
        "The stored report has five files: `html` (one standalone page that loads nothing "
        "from outside itself and prints cleanly), `markdown` (the portable summary), "
        "`registration_table` (CSV with units in the column names), `gates` and "
        "`environment` (JSON). Its `input_revisions` are the revisions of the collections "
        "it was rendered from; `current` turns false when any of them changes. Naming an "
        "existing `report_id` stores a new revision.\n\n"
        "Refused with `INVALID_STATE` (409) when the project holds no registration: there "
        "would be nothing to report."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND, ErrorCode.INVALID_STATE),
)
def render_report(project_id: ProjectId, services: ServicesDep, body: ReportRequest) -> Job:
    """Queue the report job against the present revisions of the collections it reads."""
    manifest = services.projects.get(project_id).manifest
    if not manifest.point_registrations and not manifest.image_registrations:
        raise CortexNavError(
            ErrorCode.INVALID_STATE,
            "The project holds no registration, so there is nothing to report.",
            f"project:{project_id}",
            action="Run a point or image registration first.",
        )
    job = ReportJob(report_id=body.report_id or f"rep_{uuid.uuid4().hex[:8]}")
    return services.engine.submit(
        project_id=project_id,
        kind=JobKind.REPORT,
        parameters=job.as_parameters(),
        input_revisions={name: manifest.collection_revisions[name] for name in REPORT_INPUTS},
        trace_id=current_trace_id(),
    )


@router.get(
    "/projects/{project_id}/reports",
    response_model=ReportList,
    summary="List the reports of a project",
    description=(
        "Returns every stored report, newest first, with the paths of its files, the "
        "revisions it was rendered from and whether those are still the current ones."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def list_reports(project_id: ProjectId, services: ServicesDep) -> ReportList:
    """Return every stored report, newest first."""
    store = services.projects.get(project_id)
    reports = sorted(
        store.manifest.reports.values(), key=lambda item: item.created_utc, reverse=True
    )
    return ReportList(reports=[_view(store, report) for report in reports])


@router.get(
    "/projects/{project_id}/reports/{report_id}",
    response_model=ReportView,
    summary="Get a report",
    description=(
        "Returns one stored report. Open the file at `artifacts.html.path` to read it; the "
        "page needs no network access. `summary` holds the counts the report was rendered "
        "with, including how many gates were passed, failed or not measured."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def get_report(project_id: ProjectId, report_id: ReportId, services: ServicesDep) -> ReportView:
    """Return one stored report."""
    store = services.projects.get(project_id)
    report = store.manifest.reports.get(report_id)
    if report is None:
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"The project has no report {report_id!r}.",
            object_key("report", report_id),
        )
    return _view(store, report)
