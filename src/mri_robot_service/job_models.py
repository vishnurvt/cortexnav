"""The stored configuration of each scientific job kind, and checks shared by their handlers.

A route validates a request, resolves every default and stores the outcome as the job's
``parameters``. The handler parses the same model back, so a job, and a rerun of it, runs
with exactly what was stored and never with a default that has changed since.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Final, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import (
    FRAME_IMAGE_REFERENCE,
    DataOrigin,
    Identifier,
    ImageRegistrationParameters,
    ImportPolicy,
    Label,
    Matrix4x4,
    PointRegistrationParameters,
    Volume,
    image_moving_frame,
)

__all__ = [
    "REPORT_ARTIFACTS",
    "REPORT_INPUTS",
    "ImageRegistrationJob",
    "ImportJob",
    "JobParameters",
    "PointRegistrationJob",
    "ReportJob",
    "VolumeRole",
    "frame_of_role",
    "json_object",
    "parse_job_parameters",
    "require_reference_frame_free",
    "require_same_revisions",
]

VolumeRole = Literal["fixed", "moving"]
P = TypeVar("P", bound="JobParameters")

REPORT_INPUTS: Final = (
    "volumes",
    "fiducials",
    "targets",
    "point_registrations",
    "image_registrations",
)
"""The collections a report is rendered from. Their revisions are the report's inputs: an
edit of any of them makes the report a record of an earlier state."""

REPORT_ARTIFACTS: Final[Mapping[str, tuple[str, str]]] = {
    "html": ("text/html", "html"),
    "markdown": ("text/markdown", "md"),
    "registration_table": ("text/csv", "csv"),
    "gates": ("application/json", "json"),
    "environment": ("application/json", "json"),
}
"""Role of each file of a stored report, with its media type and file extension. They are
named here, apart from the job that writes them, so the service process can describe a
report without loading the rendering libraries."""


class JobParameters(BaseModel):
    """Base of the stored job configurations: immutable, unknown fields refused."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    def as_parameters(self) -> dict[str, JsonValue]:
        """The JSON object stored as the job's ``parameters``."""
        stored: dict[str, JsonValue] = self.model_dump(mode="json")
        return stored


class ImportJob(JobParameters):
    """Configuration of a volume import.

    ``path`` is the resolved file or series folder and ``data_roots`` the resolved roots it
    was accepted under; the worker checks the path against them again before opening it.
    ``expected_revision`` is 0 to create the volume and its current revision to replace it.
    """

    path: str
    data_roots: tuple[str, ...]
    volume_id: Identifier
    label: Label
    role: VolumeRole
    declared_data_origin: DataOrigin | None = None
    import_policy: ImportPolicy
    series_key: str | None = None
    expected_revision: int = 0


class PointRegistrationJob(JobParameters):
    """Configuration of a point registration of the pairs expressed in ``image_frame``."""

    registration_id: Identifier
    image_frame: str
    parameters: PointRegistrationParameters
    evaluate_targets: bool = True


class ImageRegistrationJob(JobParameters):
    """Configuration of a rigid image registration of a moving volume onto the fixed one.

    ``initial_T_image_moving_from_image_reference`` is an optional starting transform in the
    resampling direction: it maps ``image_reference`` points into
    ``image_moving:<moving_volume_id>``, in RAS metres.
    """

    registration_id: Identifier
    fixed_volume_id: Identifier
    moving_volume_id: Identifier
    parameters: ImageRegistrationParameters
    initial_T_image_moving_from_image_reference: Matrix4x4 | None = None
    overlay_tiles: int = 6


class ReportJob(JobParameters):
    """Configuration of a project report."""

    report_id: Identifier


def parse_job_parameters(model: type[P], parameters: Mapping[str, Any], job_id: str) -> P:
    """Parse a job's stored parameters.

    Raises ``CortexNavError(INVALID_INPUT)`` naming the first problem when they do not
    describe a job of this kind.
    """
    try:
        return model.model_validate(dict(parameters))
    except ValidationError as exc:
        first = exc.errors(include_url=False, include_input=False)[0]
        field = ".".join(str(part) for part in first["loc"]) or "parameters"
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The stored parameters of job {job_id} cannot be used: {field}: {first['msg']}.",
            f"job:{job_id}.parameters.{field}",
        ) from exc


def json_object(data: Mapping[str, JsonValue], key: str, job_id: str) -> dict[str, Any]:
    """Return the JSON object stored under ``key`` of a job result's data.

    Raises ``CortexNavError(INTERNAL)`` when the handler did not put an object there.
    """
    value = data.get(key)
    if not isinstance(value, dict):
        raise CortexNavError(
            ErrorCode.INTERNAL,
            f"The result of job {job_id} has no object {key!r}; nothing was stored.",
            f"job:{job_id}",
        )
    return dict(value)


def frame_of_role(role: VolumeRole, volume_id: str) -> str:
    """The physical frame of a volume: ``image_reference`` when fixed, else its own frame."""
    return FRAME_IMAGE_REFERENCE if role == "fixed" else image_moving_frame(volume_id)


def require_reference_frame_free(volumes: Mapping[str, object], volume_id: str, frame: str) -> None:
    """Require that storing volume ``volume_id`` in ``frame`` keeps the project consistent.

    A project has one fixed volume, the owner of ``image_reference``, and a stored volume
    keeps its frame when it is replaced, because targets and fiducials are expressed in it.

    Raises ``CortexNavError(INVALID_STATE)`` otherwise.
    """
    present = volumes.get(volume_id)
    if isinstance(present, Volume) and present.frame != frame:
        raise CortexNavError(
            ErrorCode.INVALID_STATE,
            f"Volume {volume_id} lives in {present.frame!r}; replacing it cannot move it to "
            f"{frame!r}, because targets and fiducials are expressed in its frame.",
            f"volume:{volume_id}",
            action="Import the data under a new volume id, or keep the volume's role.",
            details={"frame": present.frame, "requested_frame": frame},
        )
    if frame != FRAME_IMAGE_REFERENCE:
        return
    for other_id, other in volumes.items():
        if other_id != volume_id and isinstance(other, Volume) and other.frame == frame:
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"The project already has the fixed volume {other_id}; a second volume cannot "
                "also be the reference image.",
                f"volume:{volume_id}",
                action=f"Import this volume with the role moving, or replace volume {other_id}.",
                details={"fixed_volume_id": other_id},
            )


def require_same_revisions(
    revision_of: Callable[[str], int], inputs: Mapping[str, int], *, when: str
) -> None:
    """Require every job input to be at the revision the job was submitted against.

    ``revision_of`` returns the present revision of an input key and ``when`` says at which
    point the check runs (for example ``"when the job started"``).

    Raises ``CortexNavError(REVISION_CONFLICT)`` naming the first input that has moved on.
    """
    for key, revision in inputs.items():
        current = revision_of(key)
        if current != revision:
            raise CortexNavError(
                ErrorCode.REVISION_CONFLICT,
                f"The job was submitted against revision {revision} of {key}, which was at "
                f"revision {current} {when}. Its result would describe inputs that no longer "
                "exist, so nothing was stored.",
                key,
                action="Run the job again against the current inputs.",
                details={"expected_revision": revision, "current_revision": current},
            )
