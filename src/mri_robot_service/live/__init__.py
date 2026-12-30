"""The live side of the service: camera tracking, navigation state and the robot.

* ``cell``: the navigation setup a project records (workcell, phantom design, tracking
  manifest), stored with hashes.
* ``inputs``: from a stored project and live state to the inputs of the navigation rules.
* ``tracking``: tracking sessions, each with a process of its own, samples as events.
* ``tracking_worker``: what runs in a session's tracking process.
* ``bridge_watch``: the robot bridge's answer, asked for when a request needs it.
* ``plan_job``: the planning job's worker function and committer.
* ``execution``: the supervised execution of a plan and the record it leaves.
* ``robot``: plan requests, execution checks, stop and reconciliation after a restart.
* ``display``: the geometry to draw for navigation.
* ``runtime``: the object that holds these for a running application.

The application calls :func:`include_routers` once when it is built, :func:`start` when
its core services are up and :func:`stop` before they go down. ``docs/service-live.md``
describes the routes and events.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastapi import FastAPI

    from mri_robot_service.services import Services

__all__ = ["TAGS", "include_routers", "start", "stop"]

TAGS = [
    {"name": "tracking", "description": "Camera tracking of the phantom's marker plate."},
    {"name": "navigation", "description": "Frame chain, target and approach at this instant."},
    {"name": "robot", "description": "Robot state, motion plans, execution and stop."},
]


def include_routers(app: FastAPI) -> None:
    """Add the tracking, navigation and robot routes and their tags to the application."""
    from mri_robot_service.routers.navigation import router as navigation_router
    from mri_robot_service.routers.robot import router as robot_router
    from mri_robot_service.routers.tracking import router as tracking_router

    app.openapi_tags = [*(app.openapi_tags or []), *TAGS]
    for router in (tracking_router, navigation_router, robot_router):
        app.include_router(router)


def start(app: FastAPI, services: Services) -> None:
    """Start the live services and store them on ``app.state.live``."""
    from mri_robot_service.live.runtime import LiveServices

    live = LiveServices(services)
    app.state.live = live
    live.start()


def stop(app: FastAPI) -> None:
    """Stop the live services of the application, if they were started."""
    live = getattr(app.state, "live", None)
    if live is not None:
        live.stop()
