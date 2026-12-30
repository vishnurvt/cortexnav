"""Reading stored registrations together with the measurements kept beside them.

A registration record holds what the fit itself produced. Two things measured around it are
kept in small JSON artifacts: for a point registration the error at independent points and
the duration (role ``measurements``), for an image registration the complete processing
configuration with the measured durations (role ``processing_configuration``). The functions
here read them from a project directory and build the rows the API and the reports show.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Final

from pydantic import ValidationError

from mri_robot_core.errors import ErrorCode
from mri_robot_core.models import (
    ArtifactRef,
    ImageRegistrationResult,
    PointRegistrationResult,
    RegistrationStatus,
)
from mri_robot_core.project import ProjectManifest, object_key
from mri_robot_core.registration import TargetRegistrationError
from mri_robot_service.registration_jobs import ROLE_MEASUREMENTS, ROLE_PROCESSING_CONFIGURATION
from mri_robot_service.schemas_imaging import (
    ErrorSummary,
    ImageRegistrationRow,
    PointRegistrationRow,
)
from mri_robot_service.volume_access import MEDIA_JSON

__all__ = [
    "image_registration_error_code",
    "image_registration_row",
    "independent_error_of",
    "point_registration_artifact_ids",
    "point_registration_error_code",
    "point_registration_measurements",
    "point_registration_row",
    "processing_configuration",
    "read_json_artifact",
]

_JSON_MAX_BYTES = 8 * 1024 * 1024
_CODE_OF_STATUS: Final = {
    RegistrationStatus.EXCESSIVE_RESIDUAL: ErrorCode.REGISTRATION_QUALITY_FAILED.value,
    RegistrationStatus.FAILED_COMPUTATION: ErrorCode.REGISTRATION_FAILED.value,
}
"""The code of a failed status whose stored result names none."""


def read_json_artifact(directory: Path, ref: ArtifactRef) -> dict[str, Any] | None:
    """Read a JSON artifact and return its object.

    Returns ``None`` when the file is missing, larger than 8 MiB, does not match its recorded
    hash or does not hold a JSON object: a damaged side file must not hide the record it
    belongs to.
    """
    path = directory / ref.relative_path
    try:
        if ref.size_bytes > _JSON_MAX_BYTES:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if hashlib.sha256(data).hexdigest() != ref.sha256:
        return None
    try:
        document = json.loads(data)
    except ValueError:
        return None
    return document if isinstance(document, dict) else None


def point_registration_artifact_ids(
    manifest: ProjectManifest, registration_id: str
) -> dict[str, str]:
    """Map ``measurements`` to the artifact id of a point registration's measurements file."""
    lineage = manifest.lineage.get(object_key("point_registration", registration_id))
    for artifact_id in () if lineage is None else lineage.artifact_ids:
        ref = manifest.artifacts.get(artifact_id)
        if ref is not None and ref.media_type == MEDIA_JSON:
            return {ROLE_MEASUREMENTS: artifact_id}
    return {}


def point_registration_measurements(
    directory: Path, manifest: ProjectManifest, registration_id: str
) -> dict[str, Any] | None:
    """The measurements document of a point registration, or ``None`` when it cannot be read."""
    artifact_id = point_registration_artifact_ids(manifest, registration_id).get(ROLE_MEASUREMENTS)
    if artifact_id is None:
        return None
    return read_json_artifact(directory, manifest.artifacts[artifact_id])


def independent_error_of(measurements: dict[str, Any] | None) -> TargetRegistrationError | None:
    """The independent error stored in a measurements document, or ``None``."""
    stored = None if measurements is None else measurements.get("independent_error")
    if not isinstance(stored, dict):
        return None
    try:
        return TargetRegistrationError.model_validate(stored)
    except ValidationError:
        return None


def processing_configuration(
    directory: Path, manifest: ProjectManifest, result: ImageRegistrationResult
) -> dict[str, Any] | None:
    """The processing configuration of an image registration, or ``None``."""
    artifact_id = result.artifact_ids.get(ROLE_PROCESSING_CONFIGURATION)
    ref = None if artifact_id is None else manifest.artifacts.get(artifact_id)
    return None if ref is None else read_json_artifact(directory, ref)


def point_registration_error_code(measurements: dict[str, Any] | None) -> str | None:
    """The error code a point registration's status stands for, as its job recorded it."""
    code = None if measurements is None else measurements.get("status_error_code")
    return code if isinstance(code, str) else None


def image_registration_error_code(result: ImageRegistrationResult) -> str | None:
    """The error code an image registration's status stands for; ``None`` when it is valid.

    The registration library stores the code with the diagnostics, because it depends on
    which checks failed: a result whose only fault is a field of view that cuts the object
    is ``FIELD_OF_VIEW_TRUNCATED``, any other failed check ``REGISTRATION_QUALITY_FAILED``.
    """
    if result.status is RegistrationStatus.VALID:
        return None
    stored = result.diagnostics.get("error_code")
    return stored if isinstance(stored, str) else _CODE_OF_STATUS.get(result.status)


def _number(document: dict[str, Any] | None, *path: str) -> float | None:
    value: Any = document
    for name in path:
        if not isinstance(value, dict):
            return None
        value = value.get(name)
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def point_registration_row(
    directory: Path, manifest: ProjectManifest, result: PointRegistrationResult
) -> PointRegistrationRow:
    """One point registration as a comparison row. Lengths are metres, durations seconds."""
    key = object_key("point_registration", result.id)
    measurements = point_registration_measurements(directory, manifest, result.id)
    error = independent_error_of(measurements)
    stale = not manifest.is_valid(key)
    radii = [] if result.bootstrap is None else [t.p95_radius_m for t in result.bootstrap.targets]
    return PointRegistrationRow(
        id=result.id,
        version=result.version,
        status=result.status,
        usable=result.status is RegistrationStatus.VALID and not stale,
        stale=stale,
        error_code=point_registration_error_code(measurements),
        image_frame=result.image_frame,
        method=result.parameters.method,
        fitted_pair_count=sum(1 for item in result.residuals if item.used_in_fit),
        inlier_count=len(result.inlier_ids),
        outlier_count=len(result.outlier_ids),
        fre_rms_m=result.fre_rms_m,
        independent_error=(
            None
            if error is None
            else ErrorSummary(
                count=error.count,
                rms_m=error.rms_m,
                median_m=error.median_m,
                p95_m=error.p95_m,
                max_m=error.max_m,
            )
        ),
        bootstrap_max_p95_radius_m=max(radii) if radii else None,
        elapsed_s=_number(measurements, "elapsed_s"),
        created_utc=result.created_utc,
        job_id=result.job_id,
    )


def image_registration_row(
    directory: Path, manifest: ProjectManifest, result: ImageRegistrationResult
) -> ImageRegistrationRow:
    """One image registration as a comparison row. Durations are seconds."""
    key = object_key("image_registration", result.id)
    stale = not manifest.is_valid(key)
    flags = result.diagnostics.get("quality_flags")
    configuration = processing_configuration(directory, manifest, result)
    return ImageRegistrationRow(
        id=result.id,
        version=result.version,
        status=result.status,
        usable=result.status is RegistrationStatus.VALID and not stale,
        stale=stale,
        error_code=image_registration_error_code(result),
        fixed_volume_id=result.fixed_volume_id,
        moving_volume_id=result.moving_volume_id,
        iterations=result.iterations,
        final_metric=result.final_metric,
        stop_reason=result.stop_reason,
        quality_flags=[str(item) for item in flags] if isinstance(flags, list) else [],
        elapsed_s=_number(configuration, "measured", "registration_s"),
        created_utc=result.created_utc,
        job_id=result.job_id,
    )
