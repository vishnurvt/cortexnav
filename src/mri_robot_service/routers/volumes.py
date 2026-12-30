"""Volumes: import an image, list DICOM series, and read what is stored."""

from __future__ import annotations

import uuid
from pathlib import Path as FilePath
from typing import Annotated

from fastapi import APIRouter, Path, Query
from pydantic import JsonValue

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io import (
    DICOM_SETTING_DEFAULTS,
    NIFTI_SETTING_DEFAULTS,
    list_dicom_series,
)
from mri_robot_core.models import FRAME_IMAGE_REFERENCE, ImportPolicy, Job, JobKind, Volume
from mri_robot_core.project import ProjectStore, object_key
from mri_robot_service.http_errors import build_model, error_responses
from mri_robot_service.job_models import ImportJob, frame_of_role, require_reference_frame_free
from mri_robot_service.logging_setup import current_trace_id
from mri_robot_service.paths import resolve_import_path
from mri_robot_service.routers.projects import ProjectId
from mri_robot_service.schemas_imaging import (
    ArtifactLink,
    DicomSeriesList,
    VolumeImport,
    VolumeList,
    VolumeView,
)
from mri_robot_service.services import ServicesDep
from mri_robot_service.volume_access import ROLE_NIFTI, require_volume, volume_artifact_ids

__all__ = ["VolumeId", "artifact_links", "router", "volume_view"]

router = APIRouter(tags=["volumes"])

VolumeId = Annotated[str, Path(description="Identifier of the volume.", examples=["vol_t1"])]


def artifact_links(store: ProjectStore, artifact_ids: dict[str, str]) -> dict[str, ArtifactLink]:
    """Describe the files of a stored object, by role. Unknown artifact ids are left out."""
    manifest = store.manifest
    damaged = {issue.artifact_id for issue in store.integrity.issues}
    links: dict[str, ArtifactLink] = {}
    for role, artifact_id in artifact_ids.items():
        ref = manifest.artifacts.get(artifact_id)
        if ref is not None:
            links[role] = ArtifactLink(
                role=role,
                artifact=ref,
                path=str(store.directory / ref.relative_path),
                available=ref.id not in damaged,
            )
    return links


def _require_known_settings(settings: dict[str, JsonValue]) -> None:
    """Refuse an importer setting that no importer has, or one that is not a number."""
    known = sorted({*NIFTI_SETTING_DEFAULTS, *DICOM_SETTING_DEFAULTS})
    for name, value in settings.items():
        if name not in known:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"There is no importer setting {name!r}.",
                f"body.settings.{name}",
                action=f"Use one of: {', '.join(known)}.",
                details={"known_settings": known},
            )
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"The importer setting {name!r} must be a number.",
                f"body.settings.{name}",
            )


def volume_view(store: ProjectStore, volume: Volume) -> VolumeView:
    """Describe a stored volume as the API returns it."""
    manifest = store.manifest
    key = object_key("volume", volume.id)
    links = artifact_links(store, volume_artifact_ids(manifest, volume))
    lineage = manifest.lineage.get(key)
    nifti = links.get(ROLE_NIFTI)
    return VolumeView(
        volume=volume,
        role="fixed" if volume.frame == FRAME_IMAGE_REFERENCE else "moving",
        spacing_m=volume.spacing_m,
        valid=manifest.is_valid(key),
        available=store.is_available(key),
        artifacts=links,
        nifti_path=None if nifti is None else nifti.path,
        import_job_id=None if lineage is None else lineage.job_id,
    )


@router.post(
    "/projects/{project_id}/volumes/import",
    response_model=Job,
    status_code=202,
    summary="Import an image as a volume",
    description=(
        "Checks that the path lies under a configured data root and queues an import job. "
        "The job reads the NIfTI file or DICOM series, establishes where the data comes "
        "from, and stores the volume with two files: the canonical voxel array and a NIfTI "
        "copy whose header carries the same geometry in RAS millimetres. Follow the job on "
        "the event stream or with `GET /jobs/{job_id}`; on success its `output_ids` name the "
        "volume.\n\n"
        "Refused at once: a path outside the data roots (`PATH_NOT_ALLOWED`, 403), a path "
        "that does not exist (`NOT_FOUND`), a second fixed volume (`INVALID_STATE`), and a "
        "volume that is not at `expected_revision` (`REVISION_CONFLICT`).\n\n"
        "Reported by the job, which then ends `FAILED` with the structured error in "
        "`error`: `AMBIGUOUS_AFFINE` (the qform and the sform disagree; name one in "
        "`affine_selection`), `UNKNOWN_SPATIAL_UNITS` (name the unit in `unit_override`), "
        "`UNSUPPORTED_IMAGE`, `UNSUPPORTED_DICOM`, `UNSUPPORTED_TRANSFER_SYNTAX`, "
        "`AMBIGUOUS_SERIES` (the folder holds several series; name one in `series_key`), and "
        "`INVALID_INPUT` when `data_origin` declares an origin the evidence does not "
        "support. A failed import stores nothing."
    ),
    responses=error_responses(
        ErrorCode.NOT_FOUND,
        ErrorCode.PATH_NOT_ALLOWED,
        ErrorCode.INVALID_STATE,
        ErrorCode.REVISION_CONFLICT,
    ),
)
def import_volume_route(project_id: ProjectId, body: VolumeImport, services: ServicesDep) -> Job:
    """Validate the request and queue the import."""
    store = services.projects.get(project_id)
    manifest = store.manifest
    roots = services.settings.data_roots
    path = resolve_import_path(body.path, roots)
    _require_known_settings(body.settings)
    policy = build_model(
        ImportPolicy,
        "The import policy",
        "body",
        affine_selection=body.affine_selection,
        unit_override=body.unit_override,
        settings=body.settings,
    )
    volume_id = body.volume_id or f"vol_{uuid.uuid4().hex[:8]}"
    if volume_id == "series":
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            "The volume id 'series' is reserved for the series listing route.",
            "body.volume_id",
            action="Choose another volume id.",
        )
    key = object_key("volume", volume_id)
    current = manifest.revision_of(key)
    if current != body.expected_revision:
        raise CortexNavError(
            ErrorCode.REVISION_CONFLICT,
            f"Volume {volume_id} is at revision {current}, but the import was requested "
            f"against revision {body.expected_revision}.",
            key,
            action="Send expected_revision 0 to create a volume, or the volume's current "
            "revision to replace it.",
            details={"expected_revision": body.expected_revision, "current_revision": current},
        )
    require_reference_frame_free(manifest.volumes, volume_id, frame_of_role(body.role, volume_id))
    job = build_model(
        ImportJob,
        "The import request",
        "body",
        path=str(path),
        data_roots=tuple(str(root.resolve()) for root in roots),
        volume_id=volume_id,
        label=body.label or path.name,
        role=body.role,
        declared_data_origin=body.data_origin,
        import_policy=policy,
        series_key=body.series_key,
        expected_revision=body.expected_revision,
    )
    return services.engine.submit(
        project_id=project_id,
        kind=JobKind.VOLUME_IMPORT,
        parameters=job.as_parameters(),
        trace_id=current_trace_id(),
    )


@router.get(
    "/projects/{project_id}/volumes/series",
    response_model=DicomSeriesList,
    summary="List the DICOM series under a folder",
    description=(
        "Searches a folder under a data root, recursively, and describes each DICOM image "
        "series by technical attributes only: no name, date, identifier or free-text "
        "description from the files is returned. Every series is checked against the "
        "importer's header rules without reading pixels, so `supported` already says whether "
        "it can be imported and, if not, why. Pass a series' `series_key` to the import."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND, ErrorCode.PATH_NOT_ALLOWED),
)
def list_series(
    project_id: ProjectId,
    services: ServicesDep,
    path: Annotated[
        str,
        Query(description="Absolute path of the folder to search, under a configured data root."),
    ],
) -> DicomSeriesList:
    """List the DICOM series found under a folder inside the data roots."""
    services.projects.record(project_id)
    resolved: FilePath = resolve_import_path(path, services.settings.data_roots)
    return DicomSeriesList(path=str(resolved), series=list(list_dicom_series(resolved)))


@router.get(
    "/projects/{project_id}/volumes",
    response_model=VolumeList,
    summary="List the volumes of a project",
    description=(
        "Returns every stored volume with its geometry, conventions, import decisions, data "
        "origin, content hash and the paths of its two files."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def list_volumes(project_id: ProjectId, services: ServicesDep) -> VolumeList:
    """Return every volume."""
    store = services.projects.get(project_id)
    manifest = store.manifest
    return VolumeList(
        collection_revision=manifest.collection_revisions["volumes"],
        volumes=[volume_view(store, volume) for volume in manifest.volumes.values()],
    )


@router.get(
    "/projects/{project_id}/volumes/{volume_id}",
    response_model=VolumeView,
    summary="Get a volume",
    description=(
        "Returns one volume: `affine_ras_m_from_voxel` maps `(i, j, k)` indices to RAS "
        "metres in the volume's frame; the original affine, convention and unit are kept as "
        "read from the file; `import_decisions` records every choice the import made, "
        "including how the data origin was established. To display the volume in 3D Slicer, "
        "load the file at `nifti_path`: its header places it in RAS millimetres at exactly "
        "the stored geometry."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def get_volume(project_id: ProjectId, volume_id: VolumeId, services: ServicesDep) -> VolumeView:
    """Return one volume."""
    store = services.projects.get(project_id)
    return volume_view(store, require_volume(store.manifest, volume_id))
