"""Artifacts: metadata of a project's immutable files, and download of small ones."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Annotated

from fastapi import APIRouter, Path
from starlette.responses import Response

from mri_robot_core.errors import ErrorCode
from mri_robot_core.models import ArtifactRef
from mri_robot_core.project import ProjectStore
from mri_robot_service.http_errors import error_responses
from mri_robot_service.routers.projects import ProjectId
from mri_robot_service.schemas import ArtifactList, ArtifactView
from mri_robot_service.services import Services, ServicesDep

__all__ = ["router"]

router = APIRouter(tags=["artifacts"])

ArtifactId = Annotated[
    str, Path(description="Identifier of the artifact.", examples=["art_3f2a9c0d1e4b5a67"])
]


def _view(
    services: Services,
    store: ProjectStore,
    ref: ArtifactRef,
    dependants: dict[str, tuple[str, ...]],
) -> ArtifactView:
    issue = next((item for item in store.integrity.issues if item.artifact_id == ref.id), None)
    return ArtifactView(
        artifact=ref,
        path=str(store.directory / ref.relative_path),
        available=issue is None,
        problem=None if issue is None else issue.message,
        dependants=list(dependants.get(ref.id, ())),
        inline_download=ref.size_bytes <= services.settings.artifact_inline_max_bytes,
    )


@router.get(
    "/projects/{project_id}/artifacts",
    response_model=ArtifactList,
    summary="List the artifacts of a project",
    description=(
        "Returns the metadata of every artifact the project references: its path on this "
        "machine, SHA-256, size, media type, the job that produced it and the objects that "
        "need it."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def list_artifacts(project_id: ProjectId, services: ServicesDep) -> ArtifactList:
    """Return the metadata of every artifact."""
    store = services.projects.get(project_id)
    manifest = store.manifest
    dependants = manifest.artifact_dependants()
    return ArtifactList(
        artifacts=[_view(services, store, ref, dependants) for ref in manifest.artifacts.values()]
    )


@router.get(
    "/projects/{project_id}/artifacts/{artifact_id}",
    response_model=ArtifactView,
    summary="Get the metadata of an artifact",
    description=(
        "Returns one artifact's path, SHA-256, size and media type. Large files are read "
        "from disk at the returned path; small ones can be fetched from the content endpoint."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def get_artifact(
    project_id: ProjectId, artifact_id: ArtifactId, services: ServicesDep
) -> ArtifactView:
    """Return the metadata of one artifact."""
    store = services.projects.get(project_id)
    ref = store.artifact_ref(artifact_id)
    return _view(services, store, ref, store.manifest.artifact_dependants())


@router.get(
    "/projects/{project_id}/artifacts/{artifact_id}/content",
    summary="Download a small artifact",
    description=(
        "Returns the bytes of an artifact no larger than the inline limit reported by "
        "`GET /capabilities`. The content is checked against its recorded SHA-256 before it "
        "is sent, and the hash is returned as the `ETag`. A larger artifact is refused with "
        "`INVALID_INPUT`; read it from disk at the path in its metadata."
    ),
    response_class=Response,
    responses={
        200: {
            "description": "The artifact's bytes, with its own media type.",
            "content": {
                "application/octet-stream": {"schema": {"type": "string", "format": "binary"}}
            },
        },
        **error_responses(
            ErrorCode.NOT_FOUND, ErrorCode.ARTIFACT_MISSING, ErrorCode.ARTIFACT_CORRUPTED
        ),
    },
)
def download_artifact(
    project_id: ProjectId, artifact_id: ArtifactId, services: ServicesDep
) -> Response:
    """Return an artifact's verified bytes."""
    store = services.projects.get(project_id)
    ref = store.artifact_ref(artifact_id)
    data = store.read_artifact(artifact_id, max_bytes=services.settings.artifact_inline_max_bytes)
    filename = PurePosixPath(ref.relative_path).name
    return Response(
        content=data,
        media_type=ref.media_type,
        headers={
            "ETag": f'"{ref.sha256}"',
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Content-Type-Options": "nosniff",
        },
    )
