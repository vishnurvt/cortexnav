"""The application factory.

:func:`create_app` returns the FastAPI application for given settings. Its long-lived parts
(state database, job engine, event broker) start with the application and stop with it.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator

from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool

from mri_robot_core.project import InvalidationRule
from mri_robot_service import live
from mri_robot_service.config import Settings
from mri_robot_service.http_errors import TraceMiddleware, install_error_handlers
from mri_robot_service.invalidation import dependency_invalidation_rule
from mri_robot_service.jobs import JobRegistry, default_registry
from mri_robot_service.logging_setup import TRACE_HEADER, get_logger
from mri_robot_service.routers import (
    artifacts,
    events,
    fiducials,
    jobs,
    projects,
    registrations,
    reports,
    system,
    targets,
    volumes,
)
from mri_robot_service.services import start_services, stop_services

__all__ = ["create_app"]

_log = get_logger("service")

_DESCRIPTION = f"""
Local service of the CortexNav research navigation simulator. It keeps projects, runs long
computations as persistent jobs in their own processes, and publishes what happens on an
event stream.

**Units and frames.** Every length is in metres. Every position names the frame it is
expressed in.

**Edits.** An edit carries the revision it was made against (`expected_revision`). If the
object has changed since, the edit is refused with `REVISION_CONFLICT` (HTTP 409) and nothing
is written.

**Errors.** Every error response has the body
`{{"error": {{"code", "message", "affected", "recoverable", "action", "details", "trace_id"}}}}`.
The HTTP status follows from the code.

**Tracing.** Send `{TRACE_HEADER}` to name a request; the service creates an identifier
otherwise. It is returned in the `{TRACE_HEADER}` response header and stored with the jobs
and events the request creates.

**Scope.** The service listens on loopback only and has no authentication. It is research
software and is not a medical device.
"""

_TAGS = [
    {"name": "service", "description": "Liveness and capabilities."},
    {"name": "projects", "description": "Create, open, inspect and save projects."},
    {"name": "volumes", "description": "Import images and read the stored volumes."},
    {"name": "targets", "description": "Versioned targets annotated in an image."},
    {"name": "fiducials", "description": "Image-to-phantom landmark correspondences."},
    {
        "name": "registrations",
        "description": "Point and image registration jobs and their stored results.",
    },
    {"name": "reports", "description": "Measured reports of a project's stored results."},
    {"name": "jobs", "description": "Persistent jobs: state, cancellation, rerun."},
    {"name": "events", "description": "The project event stream."},
    {"name": "artifacts", "description": "Immutable, content-addressed project files."},
]


def create_app(
    settings: Settings,
    *,
    registry: JobRegistry | None = None,
    invalidation_rule: InvalidationRule | None = None,
) -> FastAPI:
    """Build the service application.

    ``registry`` holds the job kinds the service can run; it defaults to
    :func:`mri_robot_service.jobs.default_registry`. ``invalidation_rule`` decides which
    stored results an edit makes stale (see :mod:`mri_robot_core.project`); it defaults to
    :func:`mri_robot_service.invalidation.dependency_invalidation_rule`.

    Starting the application opens ``settings.home``; a second application on the same home
    fails to start with ``CortexNavError(INVALID_STATE)``.
    """
    job_registry = default_registry() if registry is None else registry
    rule = dependency_invalidation_rule if invalidation_rule is None else invalidation_rule

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if settings.bind_warning is not None:
            _log.warning(settings.bind_warning, extra={"host": settings.host})
        services = await run_in_threadpool(start_services, settings, job_registry, rule)
        app.state.services = services
        try:
            await run_in_threadpool(live.start, app, services)
            yield
        finally:
            await run_in_threadpool(live.stop, app)
            await run_in_threadpool(stop_services, services)

    app = FastAPI(
        title="CortexNav service",
        summary="Projects, persistent jobs and events for the CortexNav navigation simulator.",
        description=_DESCRIPTION,
        version=system.service_version(),
        license_info={"name": "Apache-2.0", "identifier": "Apache-2.0"},
        openapi_tags=_TAGS,
        # The stock documentation pages load their scripts from a public CDN. The service is
        # local only, so it serves the OpenAPI document and no such page.
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )
    install_error_handlers(app)
    app.add_middleware(TraceMiddleware)
    for module in (
        system,
        projects,
        volumes,
        targets,
        fiducials,
        registrations,
        reports,
        jobs,
        events,
        artifacts,
    ):
        app.include_router(module.router)
    live.include_routers(app)
    return app
