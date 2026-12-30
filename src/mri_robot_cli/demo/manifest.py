"""The demonstration's manifest: every input, pose, seed and limit it uses.

``fixtures/manifests/demo_default.json`` is the default. Lengths are metres, angles are
radians and durations are seconds. Unknown keys are refused, so a misspelt setting cannot
be ignored silently.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Annotated, Any, Final, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from typing_extensions import Self

from mri_robot_core.errors import CortexNavError, ErrorCode

__all__ = [
    "DEMO_MANIFEST_NAME",
    "DemoLimits",
    "DemoManifest",
    "MotionSpeed",
    "Repeat",
    "RepeatTolerances",
    "TargetChoice",
    "load_demo_manifest",
    "shifted_pose",
]

DEMO_MANIFEST_NAME: Final = "demo_default.json"

Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
NonNegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Finite = Annotated[float, Field(allow_inf_nan=False)]
Port = Annotated[int, Field(ge=1, le=65535)]
Seed = Annotated[int, Field(ge=0)]
Vector3 = tuple[Finite, Finite, Finite]
Repeat = Literal[
    "exact",
    "computed_m",
    "computed_rad",
    "tracked_m",
    "tracked_rad",
    "endpoint_m",
    "endpoint_rad",
]
"""Which repeat tolerance applies to a number; see :class:`RepeatTolerances`."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ServiceChoice(_Section):
    """Preferred ports and ROS domain; a taken one is replaced by a free one."""

    preferred_port: Port
    preferred_bridge_port: Port
    preferred_ros_domain: int = Field(ge=0, le=101)
    robot_start_timeout_s: int = Field(ge=10, le=900)


class VolumeChoice(_Section):
    """One volume of the generated image set and the file format it is imported from."""

    volume_id: str
    source_format: Literal["dicom", "nifti"]


class VolumeChoices(_Section):
    """The reference image and the second image."""

    fixed: VolumeChoice
    moving: VolumeChoice


class FiducialChoice(_Section):
    """How clicks are refined, and which pairs are held out of the fit."""

    search_radius_m: Positive
    evaluation_only: tuple[str, ...] = Field(min_length=1)


class PointRegistrationChoice(_Section):
    """Settings of the point registration job.

    The service counts the project's targets among the inputs of a registration that
    evaluates them, and a target placed afterwards then makes the registration outdated.
    The demonstration measures at held-out pairs and places its targets later, so its
    manifest sets ``evaluate_targets`` to false.
    """

    registration_id: str
    method: Literal["weighted_least_squares", "ransac_weighted_refinement"]
    ransac_seed: Seed
    evaluate_targets: bool


class ImageRegistrationChoice(_Section):
    """Settings of the image registration job; everything else is the service's default."""

    registration_id: str
    seed: Seed


class TargetChoice(_Section):
    """A target of the simulated annotations, by its id."""

    id: str
    label: str


class TargetChoices(_Section):
    """One target marked in each image."""

    reference: TargetChoice
    moving: TargetChoice


class TrackingChoice(_Section):
    """The synthetic camera's seed and the pose the simulated phantom is placed at.

    The pose is the workcell's nominal one, turned by ``phantom_rotation_z_rad`` about the
    phantom's own z axis and shifted by ``phantom_translation_m`` in ``base_link``.
    """

    seed: Seed
    phantom_translation_m: Vector3
    phantom_rotation_z_rad: Finite
    observe_s: Positive


class PhantomMove(_Section):
    """How far the phantom is moved after planning, in the same terms, and how fast."""

    translation_m: Vector3
    rotation_z_rad: Finite
    duration_s: NonNegative


class MotionSpeed(_Section):
    """Fractions of the joint velocity and acceleration limits."""

    velocity_scaling: float = Field(gt=0, le=1)
    acceleration_scaling: float = Field(gt=0, le=1)


class MotionChoice(_Section):
    """Speeds, when the stopped motion is stopped, and how often a motion is tried.

    A motion that the service refuses or stops because the newest camera frame was too old
    is planned again, at most ``attempts`` times in total.
    """

    normal: MotionSpeed
    slow: MotionSpeed
    stop_after_joint_travel_rad: Positive
    attempts: int = Field(ge=1, le=10)


class DemoLimits(_Section):
    """Acceptance limits. A result beyond one of them fails its step."""

    status: str
    import_corner_error_m: Positive
    held_out_fiducial_error_m: Positive
    image_landmark_rms_m: Positive
    tracked_translation_error_m: Positive
    tracked_rotation_error_rad: Positive
    chain_closure_m: Positive
    target_error_m: Positive
    endpoint_translation_m: Positive
    endpoint_rotation_rad: Positive
    pointing_error_m: Positive
    at_rest_joint_change_rad: Positive


class RepeatTolerances(_Section):
    """How far the same number may differ between two runs with the same manifest."""

    statement: str
    exact: NonNegative
    computed_m: NonNegative
    computed_rad: NonNegative
    tracked_m: NonNegative
    tracked_rad: NonNegative
    endpoint_m: NonNegative
    endpoint_rad: NonNegative

    def value(self, kind: Repeat) -> float:
        """The tolerance of one kind of number, in that number's own unit."""
        return float(getattr(self, kind))


class DemoManifest(_Section):
    """The whole manifest."""

    schema_name: Literal["cortexnav.demo"] = Field(alias="schema")
    schema_version: Literal[1]
    id: str
    revision: int = Field(ge=1)
    description: str
    project_name: str = Field(min_length=1)
    service: ServiceChoice
    volumes: VolumeChoices
    fiducials: FiducialChoice
    point_registration: PointRegistrationChoice
    image_registration: ImageRegistrationChoice
    targets: TargetChoices
    tracking: TrackingChoice
    phantom_move: PhantomMove
    motion: MotionChoice
    limits: DemoLimits
    repeat_tolerances: RepeatTolerances

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.volumes.fixed.volume_id == self.volumes.moving.volume_id:
            raise ValueError("volumes.fixed and volumes.moving must be different volumes")
        if self.targets.reference.id == self.targets.moving.id:
            raise ValueError("targets.reference and targets.moving must be different targets")
        return self

    def seeds(self) -> dict[str, int]:
        """Every seed the demonstration passes on, by what it seeds."""
        return {
            "point_registration.ransac": self.point_registration.ransac_seed,
            "image_registration.sampling": self.image_registration.seed,
            "tracking.camera_noise": self.tracking.seed,
        }


def load_demo_manifest(path: Path) -> tuple[DemoManifest, str]:
    """Read a demonstration manifest; returns it with the SHA-256 of the file.

    Raises ``CortexNavError``: ``NOT_FOUND`` when there is no such file, ``INVALID_INPUT``
    naming the first bad field otherwise.
    """
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"The demonstration manifest {path.name} cannot be read ({type(exc).__name__}).",
            f"file:{path.name}",
            action="Name an existing manifest with --manifest.",
        ) from exc
    try:
        manifest = DemoManifest.model_validate_json(data)
    except ValidationError as exc:
        first: Any = exc.errors(include_url=False, include_input=False)[0]
        where = ".".join(str(part) for part in first["loc"]) or "document"
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The demonstration manifest {path.name} is not valid: {where}: {first['msg']}.",
            f"file:{path.name}",
            action="Correct that field; fixtures/manifests/demo_default.json is an example.",
        ) from exc
    return manifest, hashlib.sha256(data).hexdigest()


def shifted_pose(
    T_base_link_from_phantom: NDArray[np.float64],
    translation_m: tuple[float, float, float],
    rotation_z_rad: float,
) -> NDArray[np.float64]:
    """Turn a phantom pose about the phantom's own z axis, then shift it in ``base_link``.

    Takes and returns a 4x4 ``T_base_link_from_phantom``, metres.
    """
    cosine, sine = math.cos(rotation_z_rad), math.sin(rotation_z_rad)
    turn = np.eye(4)
    turn[:2, :2] = [[cosine, -sine], [sine, cosine]]
    moved: NDArray[np.float64] = np.asarray(T_base_link_from_phantom, dtype=np.float64) @ turn
    moved[:3, 3] += np.asarray(translation_m, dtype=np.float64)
    return moved
