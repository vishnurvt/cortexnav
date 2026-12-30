"""The point registration and image registration jobs.

Each handler runs in the job's worker process, computes with
:mod:`mri_robot_core.registration` and writes its files to the job's temporary directory.
Each committer stores the result, its transforms and its artifacts in one save.

A registration that ran but did not pass its checks is a result, not a failed job: it is
stored with its status and diagnostics, its transform (when there is one) is stored marked
``valid=False``, and nothing presents it as usable. The job's summary carries the status
and the structured error that the status stands for.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from pydantic import JsonValue

from mri_robot_core.clock import monotonic_ns, ns_to_s, utc_now_iso
from mri_robot_core.errors import CortexNavError
from mri_robot_core.image_io import write_nifti
from mri_robot_core.models import (
    FRAME_IMAGE_REFERENCE,
    FRAME_PHANTOM,
    ArtifactRef,
    FiducialPair,
    ImageRegistrationResult,
    Point,
    PointRegistrationResult,
    TargetRole,
    Transform,
    image_moving_frame,
)
from mri_robot_core.project import ManifestEditor, ProjectManifest, object_key
from mri_robot_core.registration import (
    ImageRegistrationProgress,
    InspectionOverlays,
    TargetRegistrationError,
    build_inspection_overlays,
    evaluate_target_registration_error,
    register_images_rigid,
    register_points,
)
from mri_robot_service.job_models import (
    ImageRegistrationJob,
    PointRegistrationJob,
    json_object,
    parse_job_parameters,
    require_same_revisions,
)
from mri_robot_service.jobs import CommitContext, JobContext, JobResult, OutputFile
from mri_robot_service.phantom_design import (
    PhantomDesign,
    phantom_design,
    require_design_positions,
)
from mri_robot_service.png import encode_gray_png, preview_rows
from mri_robot_service.volume_access import (
    MEDIA_JSON,
    MEDIA_NIFTI,
    MEDIA_PNG,
    MEDIA_TRANSFORM,
    NIFTI_EXTENSION,
    grid_image,
    load_volume,
    require_nifti_geometry,
)

__all__ = [
    "IMAGE_ARTIFACT_ROLES",
    "MEASUREMENTS_SCHEMA",
    "OVERLAY_ROLES",
    "ROLE_MEASUREMENTS",
    "ROLE_OVERLAY_PREVIEW",
    "ROLE_PROCESSING_CONFIGURATION",
    "ROLE_RESAMPLED_VOLUME",
    "ROLE_TRANSFORM_FILE",
    "commit_image_registration",
    "commit_point_registration",
    "evaluation_points",
    "fit_input_revisions",
    "pairs_in_frame",
    "run_image_registration",
    "run_point_registration",
]

ROLE_MEASUREMENTS: Final = "measurements"
ROLE_RESAMPLED_VOLUME: Final = "resampled_volume"
ROLE_TRANSFORM_FILE: Final = "transform_file"
ROLE_PROCESSING_CONFIGURATION: Final = "processing_configuration"
ROLE_OVERLAY_PREVIEW: Final = "overlay_preview"
OVERLAY_ROLES: Final = (
    "checkerboard_before",
    "checkerboard_after",
    "difference_before",
    "difference_after",
)
"""Roles of the inspection overlays stored as NIfTI volumes on the fixed grid."""

IMAGE_ARTIFACT_ROLES: Final = (
    ROLE_RESAMPLED_VOLUME,
    ROLE_TRANSFORM_FILE,
    ROLE_PROCESSING_CONFIGURATION,
    *OVERLAY_ROLES,
    ROLE_OVERLAY_PREVIEW,
)

MEASUREMENTS_SCHEMA: Final = "cortexnav.point_registration_measurements"
_TARGETS_INPUT: Final = "targets"
_STATUS_DETAIL_MAX_CHARS: Final = 600


def _snapshot_inputs(context: JobContext) -> None:
    require_same_revisions(
        context.project.manifest.revision_of, context.inputs, when="when the job started"
    )


def _write_json(path: Path, document: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )


def _structured_error(error: CortexNavError | None) -> dict[str, JsonValue] | None:
    """The error a non-valid status stands for, short enough to travel in an event."""
    if error is None:
        return None
    return {
        "code": error.code.value,
        "message": error.message[:_STATUS_DETAIL_MAX_CHARS],
        "affected": error.affected,
        "recoverable": error.recoverable,
        "action": error.action,
    }


# --------------------------------------------------------------------------------------
# Point registration
# --------------------------------------------------------------------------------------


def pairs_in_frame(manifest: ProjectManifest, image_frame: str) -> list[FiducialPair]:
    """The project's fiducial pairs whose image point is expressed in ``image_frame``."""
    return [pair for pair in manifest.fiducials.values() if pair.image_point.frame == image_frame]


def _held_out(pairs: Sequence[FiducialPair]) -> list[FiducialPair]:
    """Pairs as handed to the fit: an evaluation-only pair is passed as not included."""
    return [pair.updated(included=False) if pair.evaluation_only else pair for pair in pairs]


def evaluation_points(
    manifest: ProjectManifest,
    design: PhantomDesign,
    pairs: Sequence[FiducialPair],
    image_frame: str,
    *,
    evaluate_targets: bool,
) -> tuple[list[Point], list[Point], dict[str, list[str]]]:
    """Collect the independent points of a point registration.

    Returns the evaluation points in ``image_frame``, their reference positions in
    ``phantom`` (same ids) and which ids came from where:

    * ``pair_ids``: pairs marked ``evaluation_only`` whose own inclusion flags are all true.
      The reference is the pair's phantom point.
    * ``target_ids``: with ``evaluate_targets``, targets of role ``evaluation`` in
      ``image_frame`` whose id names a target of the phantom design. The reference is the
      design position.

    None of them takes part in the fit. All lengths are metres.
    """
    points: list[Point] = []
    references: list[Point] = []
    sources: dict[str, list[str]] = {"pair_ids": [], "target_ids": []}
    for pair in pairs:
        if pair.evaluation_only and pair.is_used:
            points.append(
                Point(
                    id=pair.id,
                    label=pair.label,
                    frame=image_frame,
                    position_m=pair.image_point.position_m,
                )
            )
            references.append(
                Point(
                    id=pair.id,
                    label=pair.label,
                    frame=FRAME_PHANTOM,
                    position_m=pair.phantom_point.position_m,
                )
            )
            sources["pair_ids"].append(pair.id)
    if evaluate_targets:
        for target in manifest.targets.values():
            reference = design.target_point(target.id)
            if (
                target.role is TargetRole.EVALUATION
                and target.frame == image_frame
                and reference is not None
            ):
                points.append(
                    Point(
                        id=target.id,
                        label=target.label,
                        frame=image_frame,
                        position_m=target.position_m,
                    )
                )
                references.append(reference)
                sources["target_ids"].append(target.id)
    return points, references, sources


def fit_input_revisions(inputs: Mapping[str, int]) -> dict[str, int]:
    """The inputs the fitted transform depends on: every job input except the targets.

    Targets are only measured against. Placing or editing one does not change the fit, so it
    must not make the transform out of date. The job's lineage and the measurements keep the
    revision of the targets that were measured.
    """
    return {key: revision for key, revision in inputs.items() if key != _TARGETS_INPUT}


def _error_summary(error: TargetRegistrationError | None) -> dict[str, JsonValue] | None:
    if error is None:
        return None
    return {
        "count": error.count,
        "rms_m": error.rms_m,
        "median_m": error.median_m,
        "p95_m": error.p95_m,
        "max_m": error.max_m,
    }


def run_point_registration(context: JobContext) -> JobResult:
    """Fit ``T_phantom_from_image`` to the project's pairs and measure independent error.

    Pairs marked ``evaluation_only`` are passed to the fit as not included, so they cannot
    influence it; the error at them, and at evaluation targets the phantom design knows, is
    measured with :func:`mri_robot_core.registration.evaluate_target_registration_error`.

    Raises ``CortexNavError`` for input that does not describe a registration problem
    (``REVISION_CONFLICT`` when an input changed before the job started, ``INVALID_INPUT``,
    ``FRAME_MISMATCH``, ``NON_FINITE_VALUE``). A registration that ran returns its status in
    the result and does not raise.
    """
    job = parse_job_parameters(PointRegistrationJob, context.parameters, context.job_id)
    manifest = context.project.manifest
    _snapshot_inputs(context)
    design = phantom_design()
    pairs = pairs_in_frame(manifest, job.image_frame)
    require_design_positions(design, pairs)
    targets = [target for target in manifest.targets.values() if target.frame == job.image_frame]
    key = object_key("point_registration", job.registration_id)
    context.report_progress(0.1, f"fitting {sum(1 for pair in pairs if pair.is_used)} pairs")
    outcome = register_points(
        _held_out(pairs),
        job.parameters,
        registration_id=job.registration_id,
        version=manifest.object_revisions.get(key, 0) + 1,
        image_frame=job.image_frame,
        input_revisions=fit_input_revisions(context.inputs),
        targets=targets if job.parameters.bootstrap_samples > 0 else (),
        job_id=context.job_id,
        created_utc=utc_now_iso(),
    )
    context.raise_if_cancelled()
    context.report_progress(0.8, "measuring error at independent points")
    points, references, sources = evaluation_points(
        manifest, design, pairs, job.image_frame, evaluate_targets=job.evaluate_targets
    )
    independent: TargetRegistrationError | None = None
    absent_reason: str | None = None
    if outcome.T_phantom_from_image is None:
        absent_reason = "The registration produced no transform to evaluate."
    elif not points:
        absent_reason = (
            "The project holds no independent point for this image frame: no pair is marked "
            "evaluation_only and no evaluation target matches the phantom design."
        )
    else:
        independent = evaluate_target_registration_error(outcome, points, references)

    result = outcome.result
    transform = outcome.T_phantom_from_image
    status_error = outcome.error()
    measurements = {
        "schema": MEASUREMENTS_SCHEMA,
        "schema_version": 1,
        "registration_id": result.id,
        "registration_version": result.version,
        "status_error_code": None if status_error is None else status_error.code.value,
        "elapsed_s": outcome.elapsed_s,
        "phantom_design": design.identity(),
        "image_frame": job.image_frame,
        "evaluation": {
            **sources,
            "targets_revision": context.inputs.get(_TARGETS_INPUT),
            "reference": "phantom design positions, in the phantom frame, in metres",
        },
        "independent_error": None if independent is None else independent.model_dump(mode="json"),
        "independent_error_absent_reason": absent_reason,
    }
    _write_json(context.temp_dir / "measurements.json", measurements)
    context.report_progress(1.0, f"registration finished: {result.status.value}")
    return JobResult(
        files=(
            context.output_file(
                ROLE_MEASUREMENTS, "measurements.json", media_type=MEDIA_JSON, extension="json"
            ),
        ),
        data={
            "result": result.model_dump(mode="json"),
            "transform": None if transform is None else transform.model_dump(mode="json"),
        },
        summary={
            "registration_id": result.id,
            "status": result.status.value,
            "status_detail": result.status_detail[:_STATUS_DETAIL_MAX_CHARS],
            "usable": outcome.is_valid,
            "error": _structured_error(status_error),
            "image_frame": job.image_frame,
            "method": job.parameters.method.value,
            "fitted_pair_count": len(outcome.fitted_pair_ids),
            "inlier_count": len(result.inlier_ids),
            "outlier_count": len(result.outlier_ids),
            "fre_rms_m": result.fre_rms_m,
            "independent_error": _error_summary(independent),
            "bootstrap_samples_used": (
                None if result.bootstrap is None else result.bootstrap.samples_used
            ),
            "elapsed_s": outcome.elapsed_s,
        },
    )


def _replace_transform(
    editor: ManifestEditor, transform_id: str, transform: Transform | None
) -> str | None:
    """Store a registration's transform, or remove the one an earlier version left behind."""
    key = object_key("transform", transform_id)
    current = editor.revision_of(key)
    if transform is not None:
        return editor.put(transform, expected_revision=current).id
    if current > 0:
        editor.remove(key, expected_revision=current)
    return None


def _optional_transform(data: Mapping[str, JsonValue], name: str) -> Transform | None:
    value = data.get(name)
    return None if value is None else Transform.model_validate(value)


def commit_point_registration(context: CommitContext) -> Mapping[str, str]:
    """Store a point registration, its transform and its measurements.

    A transform is stored only when the registration produced one, and exactly as it was
    returned: marked ``valid=False`` with the reason when a check failed. A transform left by
    an earlier version of the same registration is removed when this version has none.

    Raises ``CortexNavError(REVISION_CONFLICT)`` when an input changed while the job ran.
    """
    job = context.job
    editor = context.editor
    require_same_revisions(editor.revision_of, job.input_revisions, when="when the job finished")
    result = PointRegistrationResult.model_validate(json_object(context.data, "result", job.id))
    transform = _optional_transform(context.data, "transform")
    transform_id = f"{result.id}.T_phantom_from_image"
    stored_transform_id = _replace_transform(editor, transform_id, transform)
    key = object_key("point_registration", result.id)
    stored = editor.put(result, expected_revision=editor.revision_of(key))
    measurements = context.artifacts[ROLE_MEASUREMENTS]
    editor.record_lineage(
        key,
        input_revisions=job.input_revisions,
        parameters=dict(job.parameters),
        job_id=job.id,
        artifact_ids=(measurements.id,),
    )
    output_ids = {"registration": stored.id, ROLE_MEASUREMENTS: measurements.id}
    if stored_transform_id is not None:
        output_ids["T_phantom_from_image"] = stored_transform_id
    return output_ids


# --------------------------------------------------------------------------------------
# Image registration
# --------------------------------------------------------------------------------------


_STAGE_MESSAGES: Final = {
    "checking": "checking the result against the quality criteria",
    "resampling": "resampling the moving volume onto the fixed grid",
}


def _progress_message(progress: ImageRegistrationProgress) -> str:
    if progress.stage != "optimising":
        return _STAGE_MESSAGES.get(progress.stage, progress.stage)
    metric = "" if progress.metric is None else f", metric {progress.metric:.5f}"
    return (
        f"optimising level {progress.level + 1} of {progress.level_count}, "
        f"iteration {progress.iteration}{metric}"
    )


def _display_volume(values: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """A display array with values 0 to 1 as ``uint8`` 0 to 255."""
    scaled: np.ndarray[Any, Any] = np.rint(np.clip(values, 0.0, 1.0) * 255.0).astype(np.uint8)
    return scaled


def _write_overlays(context: JobContext, overlays: InspectionOverlays) -> list[OutputFile]:
    """Write the overlay volumes and the preview image; return their output descriptions."""
    files: list[OutputFile] = []
    for role in OVERLAY_ROLES:
        name = f"{role}.{NIFTI_EXTENSION}"
        write_nifti(
            context.temp_dir / name,
            _display_volume(getattr(overlays, role)),
            overlays.affine_ras_m_from_voxel,
            form_code="aligned",
        )
        files.append(
            context.output_file(role, name, media_type=MEDIA_NIFTI, extension=NIFTI_EXTENSION)
        )
        context.raise_if_cancelled()
    preview = preview_rows(overlays.checkerboard_before, overlays.checkerboard_after)
    (context.temp_dir / "overlay_preview.png").write_bytes(encode_gray_png(preview))
    files.append(
        context.output_file(
            ROLE_OVERLAY_PREVIEW, "overlay_preview.png", media_type=MEDIA_PNG, extension="png"
        )
    )
    return files


def run_image_registration(context: JobContext) -> JobResult:
    """Register the moving volume onto the fixed volume and write every output file.

    Progress is reported on every optimiser iteration. Cancellation is polled by the
    optimiser itself, so a request stops the run at its next iteration and nothing is
    written or returned.

    Raises ``CortexNavError``: ``JOB_CANCELLED`` on cancellation, ``REVISION_CONFLICT`` when
    a volume changed before the job started, ``ARTIFACT_MISSING`` or ``ARTIFACT_CORRUPTED``
    when a volume's voxels cannot be used, and the input errors of
    :func:`mri_robot_core.registration.register_images_rigid`.
    """
    job = parse_job_parameters(ImageRegistrationJob, context.parameters, context.job_id)
    manifest = context.project.manifest
    _snapshot_inputs(context)
    context.report_progress(0.01, "reading the volumes")
    fixed = grid_image(load_volume(context.project.directory, manifest, job.fixed_volume_id))
    moving = grid_image(load_volume(context.project.directory, manifest, job.moving_volume_id))
    initial: Transform | None = None
    if job.initial_T_image_moving_from_image_reference is not None:
        initial = Transform(
            id=f"{job.registration_id}.initial",
            parent_frame=image_moving_frame(job.moving_volume_id),
            child_frame=FRAME_IMAGE_REFERENCE,
            matrix=job.initial_T_image_moving_from_image_reference,
            source="image_registration_request",
        )
    key = object_key("image_registration", job.registration_id)

    def report(progress: ImageRegistrationProgress) -> None:
        context.report_progress(0.02 + 0.83 * progress.fraction, _progress_message(progress))

    outcome = register_images_rigid(
        fixed,
        moving,
        job.parameters,
        registration_id=job.registration_id,
        version=manifest.object_revisions.get(key, 0) + 1,
        input_revisions=dict(context.inputs),
        initial_T_image_moving_from_image_reference=initial,
        progress=report,
        should_cancel=context.cancel_requested,
        job_id=context.job_id,
        created_utc=utc_now_iso(),
    )
    context.raise_if_cancelled()
    written_ns = monotonic_ns()
    files: list[OutputFile] = []
    result = outcome.result
    resampling = outcome.T_image_moving_from_image_reference
    if outcome.resampled_moving is not None:
        context.report_progress(0.87, "writing the resampled volume")
        name = f"resampled_moving.{NIFTI_EXTENSION}"
        write_nifti(
            context.temp_dir / name,
            outcome.resampled_moving.data_ijk,
            fixed.affine_ras_m_from_voxel,
            form_code="aligned",
        )
        require_nifti_geometry(
            context.temp_dir / name, fixed.affine_ras_m_from_voxel, fixed.shape_ijk
        )
        files.append(
            context.output_file(
                ROLE_RESAMPLED_VOLUME, name, media_type=MEDIA_NIFTI, extension=NIFTI_EXTENSION
            )
        )
        context.raise_if_cancelled()
    if outcome.transform_file_text is not None:
        (context.temp_dir / "transform.tfm").write_text(
            outcome.transform_file_text, encoding="utf-8", newline="\n"
        )
        files.append(
            context.output_file(
                ROLE_TRANSFORM_FILE, "transform.tfm", media_type=MEDIA_TRANSFORM, extension="tfm"
            )
        )
    overlay_means: dict[str, JsonValue] = {}
    if resampling is not None:
        context.report_progress(0.9, "building the inspection overlays")
        overlays = build_inspection_overlays(
            fixed,
            moving,
            resampling,
            tiles=job.overlay_tiles,
            interpolator=job.parameters.interpolator,
        )
        files.extend(_write_overlays(context, overlays))
        overlay_means = {
            "tile_voxels": overlays.tile_voxels,
            "mean_abs_difference_before": overlays.mean_abs_difference_before,
            "mean_abs_difference_after": overlays.mean_abs_difference_after,
        }
    output_s = ns_to_s(monotonic_ns() - written_ns)
    _write_json(
        context.temp_dir / "processing_configuration.json",
        {
            **outcome.processing_configuration,
            "measured": {"registration_s": outcome.elapsed_s, "output_s": output_s},
            "overlays": overlay_means,
        },
    )
    files.append(
        context.output_file(
            ROLE_PROCESSING_CONFIGURATION,
            "processing_configuration.json",
            media_type=MEDIA_JSON,
            extension="json",
        )
    )
    inverse = outcome.T_image_reference_from_image_moving
    flags = result.diagnostics.get("quality_flags")
    context.report_progress(1.0, f"registration finished: {result.status.value}")
    return JobResult(
        files=tuple(files),
        data={
            "result": result.model_dump(mode="json"),
            "T_image_moving_from_image_reference": (
                None if resampling is None else resampling.model_dump(mode="json")
            ),
            "T_image_reference_from_image_moving": (
                None if inverse is None else inverse.model_dump(mode="json")
            ),
        },
        summary={
            "registration_id": result.id,
            "status": result.status.value,
            "status_detail": result.status_detail[:_STATUS_DETAIL_MAX_CHARS],
            "usable": outcome.is_valid,
            "error": _structured_error(outcome.error()),
            "fixed_volume_id": result.fixed_volume_id,
            "moving_volume_id": result.moving_volume_id,
            "iterations": result.iterations,
            "final_metric": result.final_metric,
            "stop_reason": result.stop_reason[:_STATUS_DETAIL_MAX_CHARS],
            "quality_flags": list(flags) if isinstance(flags, list) else [],
            "elapsed_s": outcome.elapsed_s,
            "output_s": output_s,
            **overlay_means,
        },
    )


def commit_image_registration(context: CommitContext) -> Mapping[str, str]:
    """Store an image registration, both of its transforms and its artifacts.

    Both transform directions are stored, or neither. When a check failed they are stored
    marked ``valid=False``; when the computation failed, transforms left by an earlier
    version of the same registration are removed.

    Raises ``CortexNavError(REVISION_CONFLICT)`` when a volume changed while the job ran.
    """
    job = context.job
    editor = context.editor
    require_same_revisions(editor.revision_of, job.input_revisions, when="when the job finished")
    artifacts: Mapping[str, ArtifactRef] = context.artifacts
    computed = ImageRegistrationResult.model_validate(json_object(context.data, "result", job.id))
    result = computed.updated(artifact_ids={role: ref.id for role, ref in artifacts.items()})
    output_ids = {role: ref.id for role, ref in artifacts.items()}
    for name in ("T_image_moving_from_image_reference", "T_image_reference_from_image_moving"):
        stored_id = _replace_transform(
            editor, f"{result.id}.{name}", _optional_transform(context.data, name)
        )
        if stored_id is not None:
            output_ids[name] = stored_id
    key = object_key("image_registration", result.id)
    stored = editor.put(result, expected_revision=editor.revision_of(key))
    output_ids["registration"] = stored.id
    return output_ids
