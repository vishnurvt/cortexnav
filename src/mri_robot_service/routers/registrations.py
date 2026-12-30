"""Registrations: point and image registration jobs, their stored results, and the two
helpers the annotation workflow needs (the phantom design and fiducial refinement)."""

from __future__ import annotations

import functools
import uuid
from pathlib import Path as FilePath
from typing import Annotated, Any

import numpy as np
from fastapi import APIRouter, Path
from numpy.typing import NDArray
from pydantic import ValidationError

from mri_robot_core.clock import monotonic_ns, ns_to_s
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io import VolumeData, load_data_ijk
from mri_robot_core.models import (
    FRAME_IMAGE_REFERENCE,
    ImageRegistrationParameters,
    ImageRegistrationResult,
    Job,
    JobKind,
    Point,
    PointRegistrationParameters,
    PointRegistrationResult,
    RegistrationStatus,
    Transform,
    Volume,
    image_moving_frame,
    is_image_frame,
)
from mri_robot_core.project import ProjectManifest, ProjectStore, object_key
from mri_robot_core.registration import (
    ImageFitSettings,
    PointFitSettings,
    default_image_registration_parameters,
    default_point_registration_parameters,
    localize_fiducial,
)
from mri_robot_service.http_errors import build_model, error_responses, validation_problem
from mri_robot_service.job_models import ImageRegistrationJob, PointRegistrationJob
from mri_robot_service.logging_setup import current_trace_id
from mri_robot_service.phantom_design import phantom_design
from mri_robot_service.registration_records import (
    image_registration_row,
    independent_error_of,
    point_registration_artifact_ids,
    point_registration_error_code,
    point_registration_measurements,
    point_registration_row,
)
from mri_robot_service.routers.projects import ProjectId
from mri_robot_service.routers.volumes import artifact_links
from mri_robot_service.schemas_imaging import (
    FiducialLocalizationView,
    FiducialLocalize,
    ImageRegistrationRequest,
    ImageRegistrationView,
    PhantomDesignPoint,
    PhantomDesignView,
    PointRegistrationRequest,
    PointRegistrationView,
    RegistrationList,
)
from mri_robot_service.services import ServicesDep
from mri_robot_service.volume_access import fixed_volume, require_volume, volume_of_frame

__all__ = ["router"]

router = APIRouter(tags=["registrations"])

RegistrationId = Annotated[
    str, Path(description="Identifier of the registration.", examples=["preg_1a2b3c4d"])
]

_NOT_A_RESULT = (
    "A registration that ran but did not pass its checks is still stored: the job ends "
    "`SUCCEEDED`, the stored registration carries the status (`insufficient_data`, "
    "`degenerate_geometry`, `excessive_residual` or `failed_computation`) with its "
    "diagnostics, its transform is absent or marked `valid=false`, and `usable` is false. "
    "The job's summary event names the status and the structured error it stands for. Only "
    "status `valid` is a registration to navigate with."
)


def _parameters(build: Any, what: str, root: str, /, **values: Any) -> Any:
    try:
        return build(**values)
    except ValidationError as exc:
        raise validation_problem(
            exc.errors(include_url=False, include_input=False), what=what, root=root
        ) from exc


def _transform(manifest: ProjectManifest, transform_id: str | None) -> Transform | None:
    return None if transform_id is None else manifest.transforms.get(transform_id)


# --------------------------------------------------------------------------------------
# The phantom design and fiducial refinement
# --------------------------------------------------------------------------------------


@router.get(
    "/phantom/design",
    response_model=PhantomDesignView,
    tags=["fiducials"],
    summary="Get the phantom design",
    description=(
        "Returns the fiducials and evaluation targets of the phantom design, in the "
        "`phantom` frame, in metres. A fiducial pair takes its phantom side from here by "
        "naming a fiducial in `phantom_fiducial_id`. The design is known before any image "
        "exists; it holds nothing about where the phantom lies in an image."
    ),
    responses=error_responses(),
)
def get_phantom_design() -> PhantomDesignView:
    """Return the phantom design this installation registers against."""
    design = phantom_design()
    spec = design.spec
    return PhantomDesignView(
        id=spec.id,
        revision=spec.revision,
        sha256=design.sha256,
        frame=spec.frame,
        description=spec.description,
        fiducials=[
            PhantomDesignPoint(id=item.id, label=item.label, position_m=item.position_m)
            for item in spec.fiducials
        ],
        targets=[
            PhantomDesignPoint(id=item.id, label=item.label, position_m=item.position_m)
            for item in spec.targets
        ],
    )


@functools.lru_cache(maxsize=2)
def _cached_voxels(path: str, sha256: str) -> NDArray[Any]:
    """The voxels of an artifact file, read once and kept read-only for the next clicks."""
    del sha256  # part of the cache key: a path always holds the content its hash names
    data = load_data_ijk(path)
    data.setflags(write=False)
    return data


def _volume_data(directory: FilePath, volume: Volume) -> VolumeData:
    path = directory / volume.artifact.relative_path
    try:
        data = _cached_voxels(str(path), volume.artifact.sha256)
    except CortexNavError:
        _cached_voxels.cache_clear()
        raise
    return VolumeData(volume=volume, data_ijk=np.asarray(data))


@router.post(
    "/projects/{project_id}/fiducials/localize",
    response_model=FiducialLocalizationView,
    tags=["fiducials"],
    summary="Refine an approximate click on a marker",
    description=(
        "Refines a click near a marker to the marker's centre, measured from the stored "
        "voxels as an intensity-weighted centroid in physical space. The answer comes with "
        "the measurements behind it (shift from the click, contrast to noise, containment, "
        "a quality between 0 and 1) so the operator can judge it; nothing is stored. Send "
        "the refined point back in `PUT /projects/{id}/fiducials` to use it.\n\n"
        "`FIDUCIAL_NOT_FOUND` (422) means no marker met the detection limits; its "
        "`details` hold the measured values. `INVALID_INPUT` means the search window does "
        "not lie inside the volume."
    ),
    responses=error_responses(
        ErrorCode.NOT_FOUND,
        ErrorCode.FIDUCIAL_NOT_FOUND,
        ErrorCode.FRAME_MISMATCH,
        ErrorCode.ARTIFACT_MISSING,
        ErrorCode.ARTIFACT_CORRUPTED,
    ),
)
def localize(
    project_id: ProjectId, body: FiducialLocalize, services: ServicesDep
) -> FiducialLocalizationView:
    """Refine a click in a stored volume; nothing is written."""
    store = services.projects.get(project_id)
    volume = require_volume(store.manifest, body.volume_id)
    if body.frame is not None and body.frame != volume.frame:
        raise CortexNavError(
            ErrorCode.FRAME_MISMATCH,
            f"The click is expressed in {body.frame!r}, but volume {volume.id} lives in "
            f"{volume.frame!r}.",
            "body.frame",
            action="Express the click in the frame of the volume it was made in.",
        )
    approximate = build_model(
        Point,
        "The click",
        "body",
        id=body.id,
        label=body.label,
        frame=volume.frame,
        position_m=tuple(float(value) for value in body.position_m),
        source_volume_id=volume.id,
    )
    data = _volume_data(store.directory, volume)
    started_ns = monotonic_ns()
    localization = localize_fiducial(
        data.data_ijk,
        volume.affine_array(),
        approximate,
        radius_m=float(body.radius_m),
        polarity=body.polarity,
    )
    return FiducialLocalizationView(
        localization=localization,
        volume_id=volume.id,
        volume_revision=volume.revision,
        elapsed_s=ns_to_s(monotonic_ns() - started_ns),
    )


# --------------------------------------------------------------------------------------
# Starting registrations
# --------------------------------------------------------------------------------------


def _image_frame(manifest: ProjectManifest, requested: str | None) -> str:
    """The image frame a point registration is made in."""
    if requested is not None:
        if not is_image_frame(requested):
            raise CortexNavError(
                ErrorCode.FRAME_MISMATCH,
                f"Fiducials are registered in an image frame; {requested!r} is not one.",
                "body.image_frame",
                action="Name image_reference or image_moving:<volume_id>.",
            )
        return requested
    frames = sorted({pair.image_point.frame for pair in manifest.fiducials.values()})
    if len(frames) == 1:
        return frames[0]
    if not frames:
        raise CortexNavError(
            ErrorCode.INSUFFICIENT_FIDUCIALS,
            "The project has no fiducial pairs to register.",
            "fiducials",
            action="Store fiducial pairs with PUT /projects/{id}/fiducials first.",
        )
    raise CortexNavError(
        ErrorCode.INVALID_INPUT,
        f"The project's fiducial pairs are in {len(frames)} image frames "
        f"({', '.join(frames)}); the request must say which one to register.",
        "body.image_frame",
        action="Name the image frame in image_frame.",
        details={"image_frames": frames},
    )


@router.post(
    "/projects/{project_id}/registrations/points",
    response_model=Job,
    status_code=202,
    summary="Register image fiducials to the phantom",
    description=(
        "Queues a point registration of the project's fiducial pairs in one image frame. "
        "It estimates `T_phantom_from_image` with a weighted rigid least-squares fit, or, "
        "with `method` `ransac_weighted_refinement`, inside a seeded consensus search.\n\n"
        "Which pairs take part: a pair is fitted only when the pair and both of its points "
        "are `included` and it is not `evaluation_only`. Pairs marked `evaluation_only` are "
        "held out of the fit and used to measure error at independent points, together "
        "with the project's evaluation targets that the phantom design knows. That error is "
        "target registration error; the residual of the fitted pairs (FRE) is reported "
        "separately and is not an error at a target. With `bootstrap_samples` the result "
        "also holds the bootstrap dispersion of the project's targets in this frame.\n\n"
        "The stored registration records its inputs' revisions, the settings, the transform, "
        "the residual of every pair, the inliers and the diagnostics. Naming an existing "
        "`registration_id`, or running the job again, stores a new version.\n\n" + _NOT_A_RESULT
    ),
    responses=error_responses(
        ErrorCode.NOT_FOUND,
        ErrorCode.REVISION_CONFLICT,
        ErrorCode.INSUFFICIENT_FIDUCIALS,
        ErrorCode.FRAME_MISMATCH,
    ),
)
def register_points_route(
    project_id: ProjectId, body: PointRegistrationRequest, services: ServicesDep
) -> Job:
    """Validate the request against the project and queue the point registration."""
    manifest = services.projects.get(project_id).manifest
    frame = _image_frame(manifest, body.image_frame)
    parameters: PointRegistrationParameters = _parameters(
        default_point_registration_parameters,
        "The point registration request",
        "body",
        method=body.method,
        min_pairs=body.min_pairs,
        max_fre_m=float(body.max_fre_m),
        ransac_threshold_m=float(body.ransac_threshold_m),
        ransac_iterations=body.ransac_iterations,
        ransac_seed=body.ransac_seed,
        bootstrap_samples=body.bootstrap_samples,
        bootstrap_seed=body.bootstrap_seed,
        additional=body.additional,
    )
    PointFitSettings.from_additional(parameters.additional)
    job = PointRegistrationJob(
        registration_id=body.registration_id or f"preg_{uuid.uuid4().hex[:8]}",
        image_frame=frame,
        parameters=parameters,
        evaluate_targets=body.evaluate_targets,
    )
    inputs = {
        "fiducials": (
            manifest.collection_revisions["fiducials"]
            if body.expected_fiducials_revision is None
            else body.expected_fiducials_revision
        )
    }
    volume = volume_of_frame(manifest, frame)
    if volume is not None:
        inputs[object_key("volume", volume.id)] = volume.revision
    if body.evaluate_targets or body.bootstrap_samples > 0:
        inputs["targets"] = manifest.collection_revisions["targets"]
    return services.engine.submit(
        project_id=project_id,
        kind=JobKind.POINT_REGISTRATION,
        parameters=job.as_parameters(),
        input_revisions=inputs,
        trace_id=current_trace_id(),
    )


def _registered_volumes(
    manifest: ProjectManifest, body: ImageRegistrationRequest
) -> tuple[Volume, Volume]:
    """The fixed and the moving volume of an image registration request."""
    fixed = fixed_volume(manifest)
    if fixed is None:
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            "The project has no fixed volume to register onto.",
            "volume",
            action="Import the reference image with the role fixed first.",
        )
    if body.fixed_volume_id is not None and body.fixed_volume_id != fixed.id:
        require_volume(manifest, body.fixed_volume_id)
        raise CortexNavError(
            ErrorCode.FRAME_MISMATCH,
            f"Volume {body.fixed_volume_id} is not the project's fixed volume; the reference "
            f"image is {fixed.id}.",
            "body.fixed_volume_id",
            action=f"Leave fixed_volume_id out, or name {fixed.id}.",
        )
    moving = require_volume(manifest, body.moving_volume_id)
    if moving.frame != image_moving_frame(moving.id):
        raise CortexNavError(
            ErrorCode.FRAME_MISMATCH,
            f"Volume {moving.id} lives in {moving.frame!r}; the moving volume of an image "
            f"registration lives in {image_moving_frame(moving.id)!r}.",
            "body.moving_volume_id",
            action="Name a volume that was imported with the role moving.",
        )
    return fixed, moving


@router.post(
    "/projects/{project_id}/registrations/images",
    response_model=Job,
    status_code=202,
    summary="Register a moving volume onto the fixed volume",
    description=(
        "Queues a rigid image registration (Mattes mutual information, regular-step "
        "gradient descent, multi-resolution) of a moving volume onto the project's fixed "
        "volume.\n\n"
        "Direction. Both transforms are stored under explicit names and each is the exact "
        "inverse of the other: `T_image_moving_from_image_reference` maps fixed-image "
        "points into the moving image and is the transform that resamples the moving volume "
        "onto the fixed grid; `T_image_reference_from_image_moving` carries an annotation "
        "made in the moving image into fixed-image coordinates. A starting transform, when "
        "given, is in the first direction.\n\n"
        "Progress. The job reports progress on every optimiser iteration (`job.progress` "
        "events with the level, iteration and metric). Cancelling stops the optimiser at "
        "its next iteration; a cancelled or failed run stores nothing.\n\n"
        "Outputs, as artifacts of the stored registration: the moving volume resampled onto "
        "the fixed grid (`resampled_volume`, NIfTI, RAS millimetres), the ITK transform file "
        "(`transform_file`, fixed to moving, LPS millimetres), the complete processing "
        "configuration (`processing_configuration`), four inspection overlays on the fixed "
        "grid as NIfTI volumes with display values 0 to 255 (`checkerboard_before`, "
        "`checkerboard_after`, `difference_before`, `difference_after`) and a PNG preview of "
        "the two checkerboards (`overlay_preview`).\n\n" + _NOT_A_RESULT
    ),
    responses=error_responses(
        ErrorCode.NOT_FOUND, ErrorCode.REVISION_CONFLICT, ErrorCode.FRAME_MISMATCH
    ),
)
def register_images_route(
    project_id: ProjectId, body: ImageRegistrationRequest, services: ServicesDep
) -> Job:
    """Validate the request against the project and queue the image registration."""
    manifest = services.projects.get(project_id).manifest
    fixed, moving = _registered_volumes(manifest, body)
    chosen = {
        name: value
        for name, value in (
            ("shrink_factors", None if body.shrink_factors is None else tuple(body.shrink_factors)),
            (
                "smoothing_sigmas_m",
                None
                if body.smoothing_sigmas_m is None
                else tuple(float(value) for value in body.smoothing_sigmas_m),
            ),
            (
                "sampling_fraction",
                None if body.sampling_fraction is None else float(body.sampling_fraction),
            ),
            ("seed", body.seed),
            ("max_iterations", body.max_iterations),
            ("interpolator", body.interpolator),
        )
        if value is not None
    }
    parameters: ImageRegistrationParameters = _parameters(
        default_image_registration_parameters,
        "The image registration request",
        "body",
        additional=body.additional,
        **chosen,
    )
    ImageFitSettings.from_additional(parameters.additional)
    registration_id = body.registration_id or f"ireg_{uuid.uuid4().hex[:8]}"
    initial = body.initial_T_image_moving_from_image_reference
    if initial is not None:
        build_model(
            Transform,
            "The initial transform",
            "body.initial_T_image_moving_from_image_reference",
            id=f"{registration_id}.initial",
            parent_frame=image_moving_frame(moving.id),
            child_frame=FRAME_IMAGE_REFERENCE,
            matrix=tuple(tuple(float(value) for value in row) for row in initial),
            source="image_registration_request",
        )
    job = _parameters(
        ImageRegistrationJob,
        "The image registration request",
        "body",
        registration_id=registration_id,
        fixed_volume_id=fixed.id,
        moving_volume_id=moving.id,
        parameters=parameters,
        initial_T_image_moving_from_image_reference=(
            None
            if initial is None
            else tuple(tuple(float(value) for value in row) for row in initial)
        ),
        overlay_tiles=body.overlay_tiles,
    )
    inputs = {
        object_key("volume", fixed.id): body.expected_fixed_revision or fixed.revision,
        object_key("volume", moving.id): body.expected_moving_revision or moving.revision,
    }
    return services.engine.submit(
        project_id=project_id,
        kind=JobKind.IMAGE_REGISTRATION,
        parameters=job.as_parameters(),
        input_revisions=inputs,
        trace_id=current_trace_id(),
    )


# --------------------------------------------------------------------------------------
# Stored registrations
# --------------------------------------------------------------------------------------


def _point_view(store: ProjectStore, result: PointRegistrationResult) -> PointRegistrationView:
    manifest = store.manifest
    key = object_key("point_registration", result.id)
    measurements = point_registration_measurements(store.directory, manifest, result.id)
    evaluation = {} if measurements is None else measurements.get("evaluation") or {}
    design = None if measurements is None else measurements.get("phantom_design")
    elapsed = None if measurements is None else measurements.get("elapsed_s")
    stale = not manifest.is_valid(key)
    return PointRegistrationView(
        registration=result,
        usable=result.status is RegistrationStatus.VALID and not stale,
        stale=stale,
        error_code=point_registration_error_code(measurements),
        invalidation=manifest.invalidations.get(key),
        T_phantom_from_image=_transform(manifest, result.T_phantom_from_image_id),
        independent_error=independent_error_of(measurements),
        independent_error_absent_reason=(
            None if measurements is None else measurements.get("independent_error_absent_reason")
        ),
        evaluation_pair_ids=[str(item) for item in evaluation.get("pair_ids", [])],
        evaluation_target_ids=[str(item) for item in evaluation.get("target_ids", [])],
        phantom_design=design if isinstance(design, dict) else None,
        elapsed_s=float(elapsed) if isinstance(elapsed, (int, float)) else None,
        artifacts=artifact_links(store, point_registration_artifact_ids(manifest, result.id)),
    )


def _image_view(store: ProjectStore, result: ImageRegistrationResult) -> ImageRegistrationView:
    manifest = store.manifest
    key = object_key("image_registration", result.id)
    stale = not manifest.is_valid(key)
    row = image_registration_row(store.directory, manifest, result)
    return ImageRegistrationView(
        registration=result,
        usable=result.status is RegistrationStatus.VALID and not stale,
        stale=stale,
        error_code=row.error_code,
        invalidation=manifest.invalidations.get(key),
        T_image_moving_from_image_reference=_transform(
            manifest, result.T_image_moving_from_image_reference_id
        ),
        T_image_reference_from_image_moving=_transform(
            manifest, result.T_image_reference_from_image_moving_id
        ),
        elapsed_s=row.elapsed_s,
        artifacts=artifact_links(store, dict(result.artifact_ids)),
    )


@router.get(
    "/projects/{project_id}/registrations",
    response_model=RegistrationList,
    summary="List the registrations of a project",
    description=(
        "Returns one row per stored registration, with its settings and metrics, for "
        "comparing experiments side by side. For point registrations: status, method, "
        "fitted pairs, inliers and outliers, RMS fiducial registration error, error at "
        "independent points, bootstrap dispersion and duration. For image registrations: "
        "status, iterations, final metric, stop reason, the quality checks that fired and "
        "duration. `usable` is true only for status `valid` with unchanged inputs. All "
        "lengths are metres and all durations seconds."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def list_registrations(project_id: ProjectId, services: ServicesDep) -> RegistrationList:
    """Return a comparison row for every stored registration."""
    store = services.projects.get(project_id)
    manifest = store.manifest
    return RegistrationList(
        point_registrations=[
            point_registration_row(store.directory, manifest, item)
            for item in manifest.point_registrations.values()
        ],
        image_registrations=[
            image_registration_row(store.directory, manifest, item)
            for item in manifest.image_registrations.values()
        ],
    )


@router.get(
    "/projects/{project_id}/registrations/points/{registration_id}",
    response_model=PointRegistrationView,
    summary="Get a point registration",
    description=(
        "Returns a stored point registration: the record with every pair's residual, the "
        "inliers, the diagnostics and the bootstrap summary; the transform "
        "`T_phantom_from_image`; the error measured at independent points with the ids of "
        "those points; the phantom design that was used; and whether an input has changed "
        "since (`stale`, with the reason)."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def get_point_registration(
    project_id: ProjectId, registration_id: RegistrationId, services: ServicesDep
) -> PointRegistrationView:
    """Return one point registration."""
    store = services.projects.get(project_id)
    result = store.manifest.point_registrations.get(registration_id)
    if result is None:
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"The project has no point registration {registration_id!r}.",
            object_key("point_registration", registration_id),
        )
    return _point_view(store, result)


@router.get(
    "/projects/{project_id}/registrations/images/{registration_id}",
    response_model=ImageRegistrationView,
    summary="Get an image registration",
    description=(
        "Returns a stored image registration: the record with the metric of every "
        "iteration, the stop reason and the diagnostics; both transforms under their "
        "explicit names; the paths of its files; and whether an input has changed since "
        "(`stale`, with the reason). To inspect the result in 3D Slicer, load the fixed "
        "volume's NIfTI file and the `resampled_volume`, `checkerboard_after` or "
        "`difference_after` file: all of them are on the fixed grid in RAS millimetres and "
        "need no transform."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def get_image_registration(
    project_id: ProjectId, registration_id: RegistrationId, services: ServicesDep
) -> ImageRegistrationView:
    """Return one image registration."""
    store = services.projects.get(project_id)
    result = store.manifest.image_registrations.get(registration_id)
    if result is None:
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"The project has no image registration {registration_id!r}.",
            object_key("image_registration", registration_id),
        )
    return _image_view(store, result)
