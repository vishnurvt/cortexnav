"""The frozen tracking fixture and the library of synthetic sequences.

``fixtures/manifests/tracking_default.json`` holds the calibration, its checksum, the tracker
thresholds, the camera cadence and the visibility regime. ``tracking_sequences.json`` holds
the seeded sequences used for evaluation.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import Field, ValidationError, model_validator
from typing_extensions import Self

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import (
    CoreModel,
    Identifier,
    NonNegativeFloat,
    PositiveFloat,
    Sha256Hex,
    UtcTimestamp,
)
from mri_robot_tracking.calibration import (
    TrackingCalibration,
    calibration_from_dict,
    read_json,
)
from mri_robot_tracking.motion import Motion
from mri_robot_tracking.renderer import BoardAppearance, ImageConditions, OccluderRegion
from mri_robot_tracking.tracker import TrackingPolicy

__all__ = [
    "DEFAULT_MANIFEST_PATH",
    "DEFAULT_SEQUENCES_PATH",
    "OcclusionEpisode",
    "SequenceSpec",
    "TrackingManifest",
    "VisibilityRegime",
    "load_sequence_specs",
    "load_tracking_manifest",
]

_MANIFESTS: Final = Path(__file__).resolve().parents[2] / "fixtures" / "manifests"
DEFAULT_MANIFEST_PATH: Final = _MANIFESTS / "tracking_default.json"
DEFAULT_SEQUENCES_PATH: Final = _MANIFESTS / "tracking_sequences.json"


class VisibilityRegime(CoreModel):
    """What counts as a visible, non-degenerate view of the board.

    Decided from the true geometry alone, never from what the detector managed to do.
    A marker is visible when all four corners are inside the image by ``border_px`` and no
    part of it is covered. A view is declared visible when at least ``min_visible_markers``
    are, the shortest marker side in the image is at least ``min_marker_side_px``, and the
    angle between the board's normal and the line of sight is at most ``max_view_angle_rad``.
    """

    min_visible_markers: int = Field(ge=1)
    min_marker_side_px: PositiveFloat
    max_view_angle_rad: PositiveFloat = Field(lt=math.pi / 2)
    border_px: NonNegativeFloat


class TrackingManifest(CoreModel):
    """The contents of ``tracking_default.json``."""

    schema_version: Literal[1] = 1
    id: Identifier
    description: str
    created_utc: UtcTimestamp
    calibration: TrackingCalibration
    calibration_sha256: Sha256Hex
    appearance: BoardAppearance
    policy: TrackingPolicy
    frame_rate_hz: PositiveFloat
    max_sample_age_s: PositiveFloat
    visibility: VisibilityRegime
    background_seed: int = Field(ge=0)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if 2.0 / self.frame_rate_hz > self.max_sample_age_s:
            raise ValueError(
                f"at {self.frame_rate_hz:g} Hz a single lost frame would make tracking stale "
                f"after {self.max_sample_age_s:g} s"
            )
        return self


class OcclusionEpisode(CoreModel):
    """Part of the plate is covered from ``start_s`` up to, but not including, ``end_s``."""

    start_s: NonNegativeFloat
    end_s: PositiveFloat
    region: OccluderRegion

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.end_s <= self.start_s:
            raise ValueError("an occlusion must end after it starts")
        return self


class SequenceSpec(CoreModel):
    """A synthetic sequence, reproducible from this record and the tracking manifest.

    ``clean`` marks the sequences the accuracy gate applies to. ``dropped_frames`` lists
    frame indices that are lost for certain; each other frame is lost with probability
    ``drop_probability``, drawn from ``seed``. ``seed`` also drives the pixel noise.
    """

    id: Identifier
    description: str
    clean: bool
    seed: int = Field(ge=0)
    duration_s: PositiveFloat
    motion: Motion
    conditions: ImageConditions = ImageConditions()
    occlusions: tuple[OcclusionEpisode, ...] = ()
    dropped_frames: tuple[int, ...] = ()
    drop_probability: float = Field(default=0.0, ge=0.0, lt=1.0)

    def frame_count(self, frame_rate_hz: float) -> int:
        """Number of frames in the sequence at the given cadence."""
        return max(round(self.duration_s * frame_rate_hz), 1)


class _SequenceLibrary(CoreModel):
    schema_version: Literal[1] = 1
    id: Identifier
    description: str
    sequences: tuple[SequenceSpec, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        ids = [spec.id for spec in self.sequences]
        if len(set(ids)) != len(ids):
            raise ValueError("sequence ids must be unique")
        return self


def _invalid(path: Path, exc: ValidationError) -> CortexNavError:
    first = exc.errors()[0]
    where = ".".join(str(part) for part in first["loc"]) or path.name
    return CortexNavError(
        ErrorCode.INVALID_INPUT,
        f"{path.name} is not valid at {where}: {first['msg']}.",
        f"file:{path.name}",
        details={"problems": exc.error_count()},
    )


def load_tracking_manifest(path: Path | None = None) -> TrackingManifest:
    """Load and validate the tracking fixture, by default the one in the repository.

    Raises ``CortexNavError(CALIBRATION_MISSING)`` when the file cannot be read or holds no
    calibration, ``CALIBRATION_INVALID`` when the calibration is corrupted or implausible,
    and ``INVALID_INPUT`` for any other bad field.
    """
    source = DEFAULT_MANIFEST_PATH if path is None else Path(path)
    data: dict[str, Any] = read_json(
        source, what="tracking manifest", code=ErrorCode.CALIBRATION_MISSING
    )
    if not isinstance(data.get("calibration"), dict):
        raise CortexNavError(
            ErrorCode.CALIBRATION_MISSING,
            f"{source.name} holds no calibration.",
            f"file:{source.name}",
        )
    # Checked first and on its own, so that a bad calibration is reported as one.
    calibration = calibration_from_dict(
        data["calibration"], expected_sha256=str(data.get("calibration_sha256"))
    )
    try:
        return TrackingManifest.model_validate({**data, "calibration": calibration})
    except ValidationError as exc:
        raise _invalid(source, exc) from exc


def load_sequence_specs(path: Path | None = None) -> dict[str, SequenceSpec]:
    """Load the sequence library: sequence id to specification, in file order."""
    source = DEFAULT_SEQUENCES_PATH if path is None else Path(path)
    data = read_json(source, what="sequence library", code=ErrorCode.INVALID_INPUT)
    try:
        library = _SequenceLibrary.model_validate(data)
    except ValidationError as exc:
        raise _invalid(source, exc) from exc
    return {spec.id: spec for spec in library.sequences}
