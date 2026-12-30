"""Fiducial correspondences: image landmark and phantom landmark pairs, in metres."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import JsonValue

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import Fiducial, FiducialPair
from mri_robot_core.project import ProjectManifest
from mri_robot_service.http_errors import build_model, error_responses
from mri_robot_service.logging_setup import current_trace_id
from mri_robot_service.phantom_design import design_phantom_point, phantom_design
from mri_robot_service.routers.projects import ProjectId
from mri_robot_service.schemas import (
    FiducialPairInput,
    FiducialPointInput,
    FiducialSet,
    FiducialsReplace,
)
from mri_robot_service.services import ServicesDep

__all__ = ["router"]

router = APIRouter(tags=["fiducials"])


def _point(pair: FiducialPairInput, point: FiducialPointInput, side: str, root: str) -> Fiducial:
    covariance = (
        None
        if point.covariance_m2 is None
        else tuple(tuple(float(value) for value in row) for row in point.covariance_m2)
    )
    return build_model(
        Fiducial,
        f"The {side} point of fiducial pair {pair.id}",
        f"{root}.{side}_point",
        id=f"{pair.id}.{side}",
        label=pair.label,
        frame=point.frame,
        position_m=tuple(float(value) for value in point.position_m),
        covariance_m2=covariance,
        provenance=point.provenance,
        included=point.included,
        source_volume_id=point.source_volume_id,
        source_markup_id=point.source_markup_id,
    )


def _phantom_point(pair: FiducialPairInput, root: str) -> Fiducial:
    """The phantom side of a pair: given explicitly, or taken from the phantom design."""
    if pair.phantom_point is not None and pair.phantom_fiducial_id is None:
        return _point(pair, pair.phantom_point, "phantom", root)
    if pair.phantom_fiducial_id is not None and pair.phantom_point is None:
        return design_phantom_point(phantom_design(), pair.id, pair.phantom_fiducial_id)
    raise CortexNavError(
        ErrorCode.INVALID_INPUT,
        f"Fiducial pair {pair.id} must give its phantom landmark exactly once: either "
        "phantom_point or phantom_fiducial_id.",
        f"{root}.phantom_point",
        action="Send phantom_fiducial_id to use a fiducial of the phantom design, or "
        "phantom_point with explicit coordinates.",
    )


def _pair(pair: FiducialPairInput, index: int) -> FiducialPair:
    root = f"body.pairs.{index}"
    return build_model(
        FiducialPair,
        f"Fiducial pair {pair.id}",
        root,
        id=pair.id,
        label=pair.label,
        image_point=_point(pair, pair.image_point, "image", root),
        phantom_point=_phantom_point(pair, root),
        included=pair.included,
        weight=float(pair.weight),
        measurement=pair.measurement,
        evaluation_only=pair.evaluation_only,
        phantom_fiducial_id=pair.phantom_fiducial_id,
    )


def _fiducial_set(manifest: ProjectManifest) -> FiducialSet:
    return FiducialSet(
        collection_revision=manifest.collection_revisions["fiducials"],
        pairs=list(manifest.fiducials.values()),
    )


@router.get(
    "/projects/{project_id}/fiducials",
    response_model=FiducialSet,
    summary="Get the fiducial correspondences",
    description=(
        "Returns the project's fiducial pairs in stored order and the revision of the "
        "fiducial collection."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def get_fiducials(project_id: ProjectId, services: ServicesDep) -> FiducialSet:
    """Return the fiducial correspondences."""
    return _fiducial_set(services.projects.get(project_id).manifest)


@router.put(
    "/projects/{project_id}/fiducials",
    response_model=FiducialSet,
    summary="Replace the fiducial correspondences",
    description=(
        "Replaces the whole set of fiducial pairs. `expected_revision` must be the revision "
        "of the fiducial collection the edit was made against; otherwise the request is "
        "refused with `REVISION_CONFLICT` (409) and nothing is written. A pair whose content "
        "is unchanged keeps its revision, a changed pair advances by one, and a pair left "
        "out is deleted. Sending the stored set again changes nothing. Each image point is "
        "in an image frame and each phantom point in `phantom`; all positions are metres. "
        "The phantom side of a pair is given either as `phantom_point` or by naming a "
        "fiducial of the phantom design in `phantom_fiducial_id`, in which case the service "
        "fills in the design position. A pair marked `evaluation_only` is never fitted. "
        "Registrations that used the previous set are marked invalid in the same save."
    ),
    responses=error_responses(
        ErrorCode.NOT_FOUND, ErrorCode.REVISION_CONFLICT, ErrorCode.FRAME_MISMATCH
    ),
)
def replace_fiducials(
    project_id: ProjectId, body: FiducialsReplace, services: ServicesDep
) -> FiducialSet:
    """Replace the fiducial set against an expected collection revision."""
    store = services.projects.get(project_id)
    pairs = [_pair(pair, index) for index, pair in enumerate(body.pairs)]

    def announce(
        stored: tuple[FiducialPair, ...], manifest: ProjectManifest
    ) -> tuple[str, dict[str, JsonValue]]:
        return (
            "fiducials.replaced",
            {
                "collection_revision": manifest.collection_revisions["fiducials"],
                "previous_collection_revision": body.expected_revision,
                "pair_count": len(stored),
                "used_pair_count": sum(
                    1 for pair in stored if pair.is_used and not pair.evaluation_only
                ),
                "evaluation_pair_count": sum(1 for pair in stored if pair.evaluation_only),
            },
        )

    services.projects.edit(
        store,
        lambda editor: editor.replace_fiducials(pairs, expected_revision=body.expected_revision),
        cause="fiducials",
        trace_id=current_trace_id(),
        announce=announce,
    )
    return _fiducial_set(store.manifest)
