"""Start the real service with the integration tests' job handlers registered.

Run as a script by the integration tests. It builds the application through the same public
factory as ``python -m mri_robot_service`` and serves it the same way; the only differences
are the handlers registered for the ``report`` job kind (see ``service_test_handlers.py``)
and two routes under ``/test`` that submit such a job and raise an unexpected exception.
"""

from __future__ import annotations

import os
import sys

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from mri_robot_core.models import Job, JobKind
from mri_robot_service.app import create_app
from mri_robot_service.config import Settings
from mri_robot_service.jobs import JobRegistry
from mri_robot_service.logging_setup import configure_logging, current_trace_id
from mri_robot_service.server import serve
from mri_robot_service.services import ServicesDep

router = APIRouter(prefix="/test", tags=["test"])


class SubmitJob(BaseModel):
    """A job for the test handler."""

    model_config = ConfigDict(extra="forbid")

    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    input_revisions: dict[str, int] = Field(default_factory=dict)


@router.post("/projects/{project_id}/jobs", response_model=Job, status_code=202)
def submit_job(project_id: str, body: SubmitJob, services: ServicesDep) -> Job:
    """Queue a job of the test kind through the job engine."""
    return services.engine.submit(
        project_id=project_id,
        kind=JobKind.REPORT,
        parameters=body.parameters,
        input_revisions=body.input_revisions,
        trace_id=current_trace_id(),
    )


@router.get("/unexpected")
def unexpected() -> None:
    """Raise an exception no handler knows, to exercise the last-resort error path."""
    raise RuntimeError("an unexpected failure with private text /home/someone/private")


def main() -> int:
    """Serve the application with the test handlers until asked to stop."""
    settings = Settings.from_env(os.environ)
    configure_logging(settings.log_level, settings.logs_dir)
    registry = JobRegistry()
    registry.register(
        JobKind.REPORT, "service_test_handlers:run", committer="service_test_handlers:commit"
    )
    app = create_app(settings, registry=registry)
    app.include_router(router)
    return serve(app, settings)


if __name__ == "__main__":
    sys.exit(main())
