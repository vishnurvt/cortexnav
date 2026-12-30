"""Targets: versioned points annotated in an image. Positions are metres in the named frame."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Path, Query
from pydantic import JsonValue

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import Target
from mri_robot_core.project import ManifestEditor, ProjectManifest, object_key
from mri_robot_service.http_errors import build_model, error_responses
from mri_robot_service.logging_setup import current_trace_id
from mri_robot_service.routers.projects import ProjectId
from mri_robot_service.schemas import (
    TargetCreate,
    TargetDeleted,
    TargetEnvelope,
    TargetList,
    TargetUpdate,
)
from mri_robot_service.services import ServicesDep

__all__ = ["router"]

router = APIRouter(tags=["targets"])

TargetId = Annotated[str, Path(description="Identifier of the target.", examples=["T1"])]

_EDIT_ERRORS = (
    ErrorCode.NOT_FOUND,
    ErrorCode.REVISION_CONFLICT,
    ErrorCode.FRAME_MISMATCH,
)


def _target_event(
    kind: str, target: Target, manifest: ProjectManifest
) -> tuple[str, dict[str, JsonValue]]:
    return (
        f"target.{kind}",
        {
            "target_id": target.id,
            "revision": target.revision,
            "collection_revision": manifest.collection_revisions["targets"],
        },
    )


def _envelope(target: Target, manifest: ProjectManifest) -> TargetEnvelope:
    return TargetEnvelope(
        target=target,
        collection_revision=manifest.collection_revisions["targets"],
        valid=manifest.is_valid(object_key("target", target.id)),
    )


def _not_found(target_id: str) -> CortexNavError:
    return CortexNavError(
        ErrorCode.NOT_FOUND,
        f"The project has no target {target_id!r}.",
        object_key("target", target_id),
    )


def _stored_target(manifest: ProjectManifest, target_id: str) -> Target:
    target = manifest.targets.get(target_id)
    if target is None:
        raise _not_found(target_id)
    return target


@router.get(
    "/projects/{project_id}/targets",
    response_model=TargetList,
    summary="List the targets",
    description="Returns every target of the project and the revision of the target collection.",
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def list_targets(project_id: ProjectId, services: ServicesDep) -> TargetList:
    """Return the project's targets."""
    manifest = services.projects.get(project_id).manifest
    return TargetList(
        collection_revision=manifest.collection_revisions["targets"],
        targets=list(manifest.targets.values()),
    )


@router.post(
    "/projects/{project_id}/targets",
    response_model=TargetEnvelope,
    status_code=201,
    summary="Create a target",
    description=(
        "Stores a new target at revision 1. The position is in metres in an image frame, "
        "and the volume it names must exist in the project. Results that depended on the "
        "target collection are marked invalid in the same save."
    ),
    responses=error_responses(*_EDIT_ERRORS),
)
def create_target(
    project_id: ProjectId, body: TargetCreate, services: ServicesDep
) -> TargetEnvelope:
    """Create a target; an id that already exists is a ``REVISION_CONFLICT``."""
    store = services.projects.get(project_id)
    target = build_model(
        Target,
        "The target",
        "body",
        id=body.id or f"tgt_{uuid.uuid4().hex[:10]}",
        label=body.label,
        frame=body.frame,
        position_m=tuple(float(value) for value in body.position_m),
        source_volume_id=body.source_volume_id,
        source_markup_id=body.source_markup_id,
        role=body.role,
    )
    stored = services.projects.edit(
        store,
        lambda editor: editor.put(target, expected_revision=0),
        cause=object_key("target", target.id),
        trace_id=current_trace_id(),
        announce=lambda result, manifest: _target_event("created", result, manifest),
    )
    return _envelope(stored, store.manifest)


@router.get(
    "/projects/{project_id}/targets/{target_id}",
    response_model=TargetEnvelope,
    summary="Get a target",
    description="Returns one target with its current revision.",
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def get_target(project_id: ProjectId, target_id: TargetId, services: ServicesDep) -> TargetEnvelope:
    """Return one target."""
    manifest = services.projects.get(project_id).manifest
    return _envelope(_stored_target(manifest, target_id), manifest)


@router.put(
    "/projects/{project_id}/targets/{target_id}",
    response_model=TargetEnvelope,
    summary="Replace a target",
    description=(
        "Replaces a target. `expected_revision` must be the revision the edit was made "
        "against; if the target has changed since, the request is refused with "
        "`REVISION_CONFLICT` (409) and nothing is written. On success the revision advances "
        "by one and results that depended on the target are marked invalid."
    ),
    responses=error_responses(*_EDIT_ERRORS),
)
def update_target(
    project_id: ProjectId, target_id: TargetId, body: TargetUpdate, services: ServicesDep
) -> TargetEnvelope:
    """Replace a target against an expected revision."""
    store = services.projects.get(project_id)
    target = build_model(
        Target,
        "The target",
        "body",
        id=target_id,
        label=body.label,
        frame=body.frame,
        position_m=tuple(float(value) for value in body.position_m),
        source_volume_id=body.source_volume_id,
        source_markup_id=body.source_markup_id,
        role=body.role,
    )

    def change(editor: ManifestEditor) -> Target:
        if editor.get(object_key("target", target_id)) is None:
            raise _not_found(target_id)
        return editor.put(target, expected_revision=body.expected_revision)

    stored = services.projects.edit(
        store,
        change,
        cause=object_key("target", target_id),
        trace_id=current_trace_id(),
        announce=lambda result, manifest: _target_event("updated", result, manifest),
    )
    return _envelope(stored, store.manifest)


@router.delete(
    "/projects/{project_id}/targets/{target_id}",
    response_model=TargetDeleted,
    summary="Delete a target",
    description=(
        "Deletes a target. `expected_revision` must be its current revision. The id keeps "
        "its revision history: a target created later under the same id continues from it."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND, ErrorCode.REVISION_CONFLICT),
)
def delete_target(
    project_id: ProjectId,
    target_id: TargetId,
    services: ServicesDep,
    expected_revision: Annotated[
        int, Query(ge=1, description="The revision of the target this delete was made against.")
    ],
) -> TargetDeleted:
    """Delete a target against an expected revision."""
    store = services.projects.get(project_id)
    key = object_key("target", target_id)

    def change(editor: ManifestEditor) -> int:
        editor.remove(key, expected_revision=expected_revision)
        return expected_revision

    def announce(revision: int, manifest: ProjectManifest) -> tuple[str, dict[str, JsonValue]]:
        return (
            "target.deleted",
            {
                "target_id": target_id,
                "revision": revision,
                "collection_revision": manifest.collection_revisions["targets"],
            },
        )

    last = services.projects.edit(
        store, change, cause=key, trace_id=current_trace_id(), announce=announce
    )
    return TargetDeleted(
        deleted_id=target_id,
        last_revision=last,
        collection_revision=store.manifest.collection_revisions["targets"],
    )
