"""Jobs: inspect, cancel and run again.

Jobs are created by the endpoints that start work (imports, registrations, plans, reports).
The routes here are the same for every kind.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Path, Query

from mri_robot_core.errors import ErrorCode
from mri_robot_core.models import Job, JobState
from mri_robot_service.http_errors import error_responses
from mri_robot_service.logging_setup import current_trace_id
from mri_robot_service.routers.projects import ProjectId
from mri_robot_service.schemas import JobList, JobRerun, JobTransitions, JobTransitionView
from mri_robot_service.services import ServicesDep

__all__ = ["router"]

router = APIRouter(tags=["jobs"])

JobId = Annotated[str, Path(description="Identifier of the job.", examples=["job_3f2a9c0d1e4b"])]


@router.get(
    "/projects/{project_id}/jobs",
    response_model=JobList,
    summary="List the jobs of a project",
    description="Returns the project's jobs, newest first, optionally only those in given states.",
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def list_jobs(
    project_id: ProjectId,
    services: ServicesDep,
    state: Annotated[
        list[JobState] | None,
        Query(description="Return only jobs in these states. Repeat the parameter for several."),
    ] = None,
    limit: Annotated[int, Query(ge=1, le=1000, description="Most jobs to return.")] = 100,
) -> JobList:
    """Return a project's jobs."""
    services.projects.record(project_id)
    return JobList(jobs=services.database.list_jobs(project_id, states=state, limit=limit))


@router.get(
    "/jobs/{job_id}",
    response_model=Job,
    summary="Get a job",
    description=(
        "Returns a job: its state, progress, the input revisions and configuration it was "
        "submitted with, and, once finished, its outputs or its structured error. A job "
        "that was running when the service stopped is `INTERRUPTED`, never `SUCCEEDED`."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def get_job(job_id: JobId, services: ServicesDep) -> Job:
    """Return one job."""
    return services.database.get_job(job_id)


@router.get(
    "/jobs/{job_id}/transitions",
    response_model=JobTransitions,
    summary="Get the state history of a job",
    description="Returns every recorded state change of the job, in order, with its reason.",
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def get_job_transitions(job_id: JobId, services: ServicesDep) -> JobTransitions:
    """Return a job's recorded state changes."""
    services.database.get_job(job_id)
    return JobTransitions(
        job_id=job_id,
        transitions=[
            JobTransitionView(
                from_state=item.from_state,
                to_state=item.to_state,
                timestamp_utc=item.timestamp_utc,
                reason=item.reason,
                event_sequence=item.event_sequence,
            )
            for item in services.database.job_transitions(job_id)
        ],
    )


@router.post(
    "/jobs/{job_id}/cancel",
    response_model=Job,
    status_code=202,
    summary="Cancel a job",
    description=(
        "Cancels a job. A queued job becomes `CANCELLED` at once and never starts. A "
        "running job becomes `CANCEL_REQUESTED`: its worker is asked to stop, terminated "
        "after the grace period if it does not, and killed if it ignores that. The job "
        "becomes `CANCELLED` only once the worker process is gone and its temporary outputs "
        "are removed; follow the event stream or poll the job to see it. No output of a "
        "cancelled job is kept. Repeating the request is harmless. A job that has already "
        "finished otherwise is refused with `INVALID_STATE` (409)."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND, ErrorCode.INVALID_STATE),
)
def cancel_job(job_id: JobId, services: ServicesDep) -> Job:
    """Request cancellation and return the job as it is right after the request."""
    return services.engine.cancel(job_id)


@router.post(
    "/jobs/{job_id}/rerun",
    response_model=Job,
    status_code=202,
    summary="Run a finished job again",
    description=(
        "Creates a new job from the stored inputs and configuration of a finished one "
        "(succeeded, failed, cancelled or interrupted). The new job names the old one in "
        "`rerun_of_job_id`; the old job is left as it is. By default the rerun uses exactly "
        "the input revisions of the original and is refused with `REVISION_CONFLICT` (409) "
        "if an input has been edited since."
    ),
    responses=error_responses(
        ErrorCode.NOT_FOUND, ErrorCode.INVALID_STATE, ErrorCode.REVISION_CONFLICT
    ),
)
def rerun_job(job_id: JobId, services: ServicesDep, body: JobRerun | None = None) -> Job:
    """Queue a new job with the stored inputs and configuration of a finished one."""
    options = body or JobRerun()
    return services.engine.rerun(
        job_id, use_current_inputs=options.use_current_inputs, trace_id=current_trace_id()
    )
