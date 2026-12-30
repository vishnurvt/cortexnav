"""The project event stream (Server-Sent Events)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Header, Query
from starlette.responses import StreamingResponse

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_service.events import stream_events
from mri_robot_service.http_errors import error_responses
from mri_robot_service.routers.projects import ProjectId
from mri_robot_service.services import ServicesDep

__all__ = ["router"]

router = APIRouter(tags=["events"])

_STREAM_EXAMPLE = (
    "retry: 2000\n"
    ": connected\n"
    "\n"
    "id: 41\n"
    "event: job.progress\n"
    "emitted-ns: 73420019331245\n"
    'data: {"sequence":41,"timestamp_utc":"2026-03-04T10:15:02.118000Z",'
    '"project_id":"prj_phantom3","job_id":"job_3f2a9c0d1e4b","type":"job.progress",'
    '"payload":{"progress":0.4,"message":"level 2 of 3"},"trace_id":"5f0c2a9d8e7b4c1d"}\n'
    "\n"
    ": keep-alive\n"
    "\n"
)


def _resume_position(header: str | None, query: int | None) -> int:
    """Return the sequence to continue after: the query parameter, else the header, else 0."""
    if query is not None:
        return query
    if header is None or header.strip() == "":
        return 0
    text = header.strip()
    if not text.isascii() or not text.isdigit() or len(text) > 18:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            "The Last-Event-ID header must be the sequence number of the last event received "
            "(a non-negative integer).",
            "header.Last-Event-ID",
        )
    return int(text)


@router.get(
    "/projects/{project_id}/events",
    summary="Follow a project's events",
    description=(
        "Streams the project's events as Server-Sent Events: project edits, job state "
        "changes, progress and messages. Each event's `id` is its sequence number, which "
        "only ever grows. The stream first replays every stored event after the position "
        "given in the `Last-Event-ID` header (or the `last_event_id` query parameter), then "
        "delivers new events as they happen, so a client that reconnects with the last id "
        "it received misses nothing and sees nothing twice. Without a position the whole "
        "history is replayed; `latest_event_sequence` of the project gives the position "
        "for following only new events. A comment line is sent as a keep-alive while "
        "nothing happens. The stream ends when the service shuts down. Events of the "
        "running session also carry an `emitted-ns` line: the service's raw monotonic "
        "clock at commit, for measuring delivery latency on the same machine."
    ),
    response_class=StreamingResponse,
    responses={
        200: {
            "description": "The event stream.",
            "content": {
                "text/event-stream": {
                    "schema": {"type": "string"},
                    "example": _STREAM_EXAMPLE,
                }
            },
        },
        **error_responses(ErrorCode.NOT_FOUND),
    },
)
async def project_events(
    project_id: ProjectId,
    services: ServicesDep,
    last_event_id_header: Annotated[
        str | None,
        Header(
            alias="Last-Event-ID",
            description="Sequence number of the last event the client received.",
        ),
    ] = None,
    last_event_id: Annotated[
        int | None,
        Query(
            ge=0,
            description="Same as the `Last-Event-ID` header, for clients that cannot set "
            "headers. Takes precedence over the header.",
        ),
    ] = None,
) -> StreamingResponse:
    """Replay the events after the given position, then stream new ones."""
    services.projects.record(project_id)
    position = _resume_position(last_event_id_header, last_event_id)
    return StreamingResponse(
        stream_events(
            database=services.database,
            broker=services.broker,
            project_id=project_id,
            after=position,
            keepalive_s=services.settings.sse_keepalive_s,
            batch_size=services.settings.sse_batch_size,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
