"""Typed data objects shared by the core, the service, tracking and the command line.

Every model here is a frozen Pydantic v2 model that forbids unknown fields and survives a
JSON round trip unchanged. Models are data with validation: they open no files and make no
network calls.

Units and frames
----------------
* Distances are metres and angles are radians. A field name ends in ``_m``, ``_m2``,
  ``_rad``, ``_s``, ``_px`` or ``_ns`` when it carries a unit. The only exceptions are
  original image metadata, described on :class:`Volume`.
* Every point and transform names its frame. Frame identifiers are validated by
  :func:`validate_frame_id`.
* A transform is ``T_<parent>_from_<child>``: it maps a point expressed in the child frame
  into the parent frame, as a homogeneous column-vector 4x4 matrix.
* All numbers are finite. NaN and infinity are rejected everywhere.

Timestamps
----------
Two kinds of time appear and they are never mixed:

* Fields ending in ``_utc`` are UTC ISO-8601 strings such as
  ``2026-03-01T12:00:00.250000Z``. They are for display, provenance and ordering in logs.
  They are never used to decide whether data is fresh.
* Fields ending in ``_monotonic_ns`` are readings of the host's monotonic clock in
  nanoseconds, taken with :func:`mri_robot_core.clock.monotonic_ns` and with nothing else,
  so that every reading comes from the same clock. They are for age and timeout decisions.
  They are comparable only between processes on the same host since the same boot, and are
  never stored for later sessions.

This module reads no clock itself. :func:`format_utc` and :func:`parse_utc` only convert
between ``datetime`` objects and the display form.

Validation failures raise ``pydantic.ValidationError``; its messages name the field and the
size of the problem.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from datetime import datetime, timezone
from enum import Enum
from pathlib import PurePosixPath
from typing import Annotated, Any, Final, Literal

import numpy as np
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    model_validator,
)
from pydantic_core import to_json
from typing_extensions import Self

from mri_robot_core.coordinates import (
    Matrix,
    invert_rigid,
    require_affine,
    require_rigid,
)
from mri_robot_core.errors import CortexNavError, ErrorCode

__all__ = [
    "APPROACH_CONSISTENCY_ATOL",
    "DEFAULT_PLAN_MAX_ROTATION_RAD",
    "DEFAULT_PLAN_MAX_START_JOINT_DELTA_RAD",
    "DEFAULT_PLAN_MAX_TRANSLATION_M",
    "DEFAULT_STANDOFF_M",
    "DEFAULT_TRACKING_MAX_AGE_S",
    "EVENT_PAYLOAD_MAX_BYTES",
    "FIXED_FRAMES",
    "FRAME_BASE_LINK",
    "FRAME_CAMERA",
    "FRAME_IMAGE_REFERENCE",
    "FRAME_MARKER_BOARD",
    "FRAME_PHANTOM",
    "FRAME_POINTER_TIP",
    "FRAME_TOOL0",
    "IMAGE_MOVING_PREFIX",
    "TRANSFORM_CONVENTION",
    "VOXEL_PREFIX",
    "AffineSelection",
    "AnatomicalConvention",
    "ApproachPose",
    "ArtifactRef",
    "BoardCalibration",
    "BootstrapSummary",
    "BootstrapTargetSummary",
    "CameraCalibration",
    "CoreModel",
    "Count",
    "DataOrigin",
    "ErrorInfo",
    "Event",
    "Fiducial",
    "FiducialPair",
    "FiducialResidual",
    "FiniteFloat",
    "FrameId",
    "Identifier",
    "ImageRegistrationParameters",
    "ImageRegistrationResult",
    "ImportDecision",
    "ImportPolicy",
    "Job",
    "JobKind",
    "JobState",
    "Label",
    "Matrix3x3",
    "Matrix4x4",
    "MetricTracePoint",
    "MonotonicNs",
    "NonNegativeFloat",
    "PhysicalFrameId",
    "PlanSnapshot",
    "PlanValidityPolicy",
    "Point",
    "PointRegistrationMethod",
    "PointRegistrationParameters",
    "PointRegistrationResult",
    "PositiveFloat",
    "Ray",
    "RegistrationStatus",
    "Revision",
    "RobotActionState",
    "RobotJointState",
    "RobotPlan",
    "Sha256Hex",
    "SpatialUnit",
    "Target",
    "TargetRole",
    "Text",
    "TrackingSample",
    "TrackingValidity",
    "Transform",
    "TransformKind",
    "TransformLifetime",
    "UnitInterval",
    "UnitVector3",
    "UtcTimestamp",
    "Vector3",
    "Volume",
    "VolumeFormat",
    "VoxelDtype",
    "VoxelFrameId",
    "format_utc",
    "frame_volume_id",
    "image_moving_frame",
    "is_image_frame",
    "is_physical_frame",
    "is_voxel_frame",
    "parse_utc",
    "transform_name",
    "validate_frame_id",
    "voxel_frame",
]

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

TRANSFORM_CONVENTION: Final = "column_vector_T_parent_from_child"
"""The only transform convention in the system."""

FRAME_IMAGE_REFERENCE: Final = "image_reference"
"""Canonical physical coordinates (RAS, metres) of the fixed image."""
FRAME_PHANTOM: Final = "phantom"
"""The rigid phantom's own geometry and fiducial frame."""
FRAME_CAMERA: Final = "camera"
"""Camera optical frame, OpenCV axes: +x right, +y down, +z forward along the optical axis."""
FRAME_MARKER_BOARD: Final = "marker_board"
"""The calibrated marker board rigidly attached to the phantom."""
FRAME_BASE_LINK: Final = "base_link"
"""Robot base frame."""
FRAME_TOOL0: Final = "tool0"
"""Robot flange frame from the robot model."""
FRAME_POINTER_TIP: Final = "pointer_tip"
"""Tool centre point of the virtual navigation pointer; its +z axis is the pointing axis."""

IMAGE_MOVING_PREFIX: Final = "image_moving:"
"""Prefix of the physical frame (RAS, metres) of an additional image sequence."""
VOXEL_PREFIX: Final = "voxel:"
"""Prefix of the index space of a volume: dimensionless ``(i, j, k)`` voxel indices."""

FIXED_FRAMES: Final[frozenset[str]] = frozenset(
    {
        FRAME_IMAGE_REFERENCE,
        FRAME_PHANTOM,
        FRAME_CAMERA,
        FRAME_MARKER_BOARD,
        FRAME_BASE_LINK,
        FRAME_TOOL0,
        FRAME_POINTER_TIP,
    }
)
"""The seven physical frames with a fixed name. ``image_moving:<volume_id>`` is the eighth."""

DEFAULT_TRACKING_MAX_AGE_S: Final = 0.25
"""Tracking is valid only while the newest accepted acquisition is at most this old."""
DEFAULT_PLAN_MAX_TRANSLATION_M: Final = 0.002
"""Phantom translation since planning beyond which a plan is invalid (research-demo value)."""
DEFAULT_PLAN_MAX_ROTATION_RAD: Final = math.radians(1.0)
"""Phantom rotation since planning beyond which a plan is invalid (research-demo value)."""
DEFAULT_PLAN_MAX_START_JOINT_DELTA_RAD: Final = 0.01
"""Largest joint difference between the planned start state and the robot at execution."""
DEFAULT_STANDOFF_M: Final = 0.05
"""Default distance of the pointer tip beyond the phantom surface."""

APPROACH_CONSISTENCY_ATOL: Final = 1e-6
"""Tolerance (metres for positions, dimensionless for unit vectors) used when an
:class:`ApproachPose` checks that its target, surface point, tool pose and ray agree. It is
three orders below the 1 mm pointing gate and far above float64 round-off."""

EVENT_PAYLOAD_MAX_BYTES: Final = 65536
"""Largest JSON size of an event payload. Events carry references to artifacts, never bulk
data."""

_ID_BODY = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}"
_ID_RE = re.compile(_ID_BODY)
_UTC_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z")

# --------------------------------------------------------------------------------------
# Time helpers
# --------------------------------------------------------------------------------------


def format_utc(moment: datetime) -> str:
    """Format an aware ``datetime`` as ``YYYY-MM-DDTHH:MM:SS.ffffffZ`` in UTC.

    Raises ``ValueError`` for a naive ``datetime``, because its zone would be a guess.
    """
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("format_utc needs a timezone-aware datetime.")
    as_utc = moment.astimezone(timezone.utc)
    return as_utc.strftime("%Y-%m-%dT%H:%M:%S.") + f"{as_utc.microsecond:06d}Z"


def parse_utc(text: str) -> datetime:
    """Parse a UTC ISO-8601 string with a ``Z`` suffix into an aware ``datetime``.

    Raises ``ValueError`` when the text is not of the form ``YYYY-MM-DDTHH:MM:SS[.ffffff]Z``
    or does not name a real calendar moment.
    """
    if not isinstance(text, str) or not _UTC_RE.fullmatch(text):
        raise ValueError(
            f"must be a UTC ISO-8601 timestamp such as 2026-03-01T12:00:00.250000Z (got {text!r})"
        )
    head, _, fraction = text[:-1].partition(".")
    moment = datetime.strptime(head, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    return moment.replace(microsecond=int(fraction.ljust(6, "0")) if fraction else 0)


# --------------------------------------------------------------------------------------
# Frame identifiers
# --------------------------------------------------------------------------------------


def _require_volume_id(volume_id: str) -> str:
    if not isinstance(volume_id, str) or not _ID_RE.fullmatch(volume_id):
        raise ValueError(
            f"volume id {volume_id!r} is not valid: use 1 to 64 letters, digits, '_', '.' "
            "or '-', starting with a letter or digit"
        )
    return volume_id


def image_moving_frame(volume_id: str) -> str:
    """Return the physical frame name ``image_moving:<volume_id>`` of a moving image.

    Raises ``ValueError`` when ``volume_id`` does not match the identifier grammar.
    """
    return IMAGE_MOVING_PREFIX + _require_volume_id(volume_id)


def voxel_frame(volume_id: str) -> str:
    """Return the index-space name ``voxel:<volume_id>`` of a volume's voxel grid.

    Raises ``ValueError`` when ``volume_id`` does not match the identifier grammar.
    """
    return VOXEL_PREFIX + _require_volume_id(volume_id)


def is_voxel_frame(frame: str) -> bool:
    """True when ``frame`` is a voxel index space, ``voxel:<volume_id>``."""
    return (
        isinstance(frame, str)
        and frame.startswith(VOXEL_PREFIX)
        and _ID_RE.fullmatch(frame[len(VOXEL_PREFIX) :]) is not None
    )


def is_physical_frame(frame: str) -> bool:
    """True when ``frame`` is one of the eight physical frames (metres, right-handed)."""
    if not isinstance(frame, str):
        return False
    if frame in FIXED_FRAMES:
        return True
    return (
        frame.startswith(IMAGE_MOVING_PREFIX)
        and _ID_RE.fullmatch(frame[len(IMAGE_MOVING_PREFIX) :]) is not None
    )


def is_image_frame(frame: str) -> bool:
    """True for ``image_reference`` and for ``image_moving:<volume_id>``."""
    return is_physical_frame(frame) and (
        frame == FRAME_IMAGE_REFERENCE or frame.startswith(IMAGE_MOVING_PREFIX)
    )


def frame_volume_id(frame: str) -> str | None:
    """Return the volume id inside ``image_moving:<id>`` or ``voxel:<id>``, else ``None``."""
    if is_voxel_frame(frame):
        return frame[len(VOXEL_PREFIX) :]
    if is_physical_frame(frame) and frame.startswith(IMAGE_MOVING_PREFIX):
        return frame[len(IMAGE_MOVING_PREFIX) :]
    return None


_FRAME_HELP = (
    "expected one of image_reference, phantom, camera, marker_board, base_link, tool0, "
    "pointer_tip, or image_moving:<volume_id>"
)


def validate_frame_id(frame: str) -> str:
    """Return ``frame`` if it names a physical frame or a voxel index space.

    Raises ``ValueError`` otherwise. Frame names are exact and case-sensitive.
    """
    if is_physical_frame(frame) or is_voxel_frame(frame):
        return frame
    raise ValueError(f"unknown frame {frame!r}: {_FRAME_HELP}, or voxel:<volume_id>")


def _validate_physical_frame(frame: str) -> str:
    if is_physical_frame(frame):
        return frame
    raise ValueError(f"{frame!r} is not a physical frame: {_FRAME_HELP}")


def _validate_voxel_frame(frame: str) -> str:
    if is_voxel_frame(frame):
        return frame
    raise ValueError(f"{frame!r} is not a voxel index space: expected voxel:<volume_id>")


def transform_name(parent_frame: str, child_frame: str) -> str:
    """Return the canonical name ``T_<parent>_from_<child>`` of a transform."""
    return f"T_{parent_frame}_from_{child_frame}"


# --------------------------------------------------------------------------------------
# Field types
# --------------------------------------------------------------------------------------


def _array_to_lists(value: Any) -> Any:
    """Let NumPy arrays be passed where nested tuples are expected."""
    tolist = getattr(value, "tolist", None)
    return tolist() if callable(tolist) else value


def _require_unit_vector(value: tuple[float, float, float]) -> tuple[float, float, float]:
    norm = math.sqrt(sum(component * component for component in value))
    if abs(norm - 1.0) > 1e-9:
        raise ValueError(f"must be a unit vector; its length is {norm:.12g}")
    return value


Identifier = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")]
"""Object identifier: 1 to 128 letters, digits, ``_``, ``.`` or ``-``; starts alphanumeric.

A volume id is limited to 64 characters because it also appears inside frame names.
"""

Text = Annotated[str, StringConstraints(min_length=1)]
"""Free text that is never empty."""

Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
"""Short human-readable text that is never empty."""

Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
"""Lower-case hexadecimal SHA-256 digest."""

Revision = Annotated[int, Field(ge=1, strict=True)]
"""Revision or version of a stored object. The first stored revision is 1."""

Count = Annotated[int, Field(ge=0, strict=True)]
"""A non-negative integer: a sequence number, a count, or a collection revision (0 = empty)."""

MonotonicNs = Annotated[int, Field(ge=0, strict=True)]
"""A reading of :func:`mri_robot_core.clock.monotonic_ns`. Only for age decisions."""

FiniteFloat = Annotated[float, Field(allow_inf_nan=False, strict=True)]
"""A finite real number. Strings and booleans are not converted."""

NonNegativeFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False, strict=True)]
"""A finite real number that is zero or positive."""

PositiveFloat = Annotated[float, Field(gt=0.0, allow_inf_nan=False, strict=True)]
"""A finite real number greater than zero."""

UnitInterval = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False, strict=True)]
"""A finite real number from 0 to 1 inclusive."""

UtcTimestamp = Annotated[str, AfterValidator(lambda text: format_utc(parse_utc(text)))]
"""UTC ISO-8601 display timestamp, normalised to microseconds with a ``Z`` suffix."""

FrameId = Annotated[str, AfterValidator(validate_frame_id)]
"""A physical frame or a voxel index space."""

PhysicalFrameId = Annotated[str, AfterValidator(_validate_physical_frame)]
"""One of the eight physical frames. Coordinates in it are metres."""

VoxelFrameId = Annotated[str, AfterValidator(_validate_voxel_frame)]
"""A voxel index space, ``voxel:<volume_id>``."""

Vector3 = Annotated[tuple[FiniteFloat, FiniteFloat, FiniteFloat], BeforeValidator(_array_to_lists)]
"""Three finite numbers. The field name states what they are and their unit."""

UnitVector3 = Annotated[Vector3, AfterValidator(_require_unit_vector)]
"""A direction of unit length (within 1e-9)."""

_Row3 = tuple[FiniteFloat, FiniteFloat, FiniteFloat]
_Row4 = tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]

Matrix3x3 = Annotated[tuple[_Row3, _Row3, _Row3], BeforeValidator(_array_to_lists)]
"""A 3x3 matrix as three rows."""

Matrix4x4 = Annotated[tuple[_Row4, _Row4, _Row4, _Row4], BeforeValidator(_array_to_lists)]
"""A homogeneous 4x4 matrix as four rows."""


def _checked(check: Callable[..., Matrix], value: Any, name: str) -> Matrix:
    """Run a coordinate check and turn its structured error into a validation message."""
    try:
        return check(value, name=name)
    except CortexNavError as exc:
        raise ValueError(exc.message) from exc


def _tuple4x4(matrix: Matrix) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(value) for value in row) for row in matrix)


def _require_covariance(value: Any, name: str) -> None:
    covariance = np.array(value, dtype=np.float64)
    asymmetry = float(np.max(np.abs(covariance - covariance.T)))
    scale = max(float(np.max(np.abs(covariance))), 1e-300)
    if asymmetry > 1e-9 * scale:
        raise ValueError(f"{name} must be symmetric; largest asymmetry is {asymmetry:.3g}")
    smallest = float(np.linalg.eigvalsh(0.5 * (covariance + covariance.T))[0])
    if smallest < -1e-9 * scale:
        raise ValueError(
            f"{name} must be positive semi-definite; its smallest eigenvalue is {smallest:.3g}"
        )


class CoreModel(BaseModel):
    """Base of every model: frozen, no unknown fields, finite numbers only."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
        validate_default=True,
    )

    def updated(self, **changes: Any) -> Self:
        """Return a copy with ``changes`` applied and every validator run again.

        Use this in place of ``model_copy(update=...)``, which skips validation.
        """
        return type(self).model_validate({**self.model_dump(), **changes})


# --------------------------------------------------------------------------------------
# Enumerations
# --------------------------------------------------------------------------------------


class TransformKind(str, Enum):
    """Whether a transform is rigid or a voxel affine."""

    RIGID = "rigid"
    AFFINE = "affine"


class TransformLifetime(str, Enum):
    """How long a transform lives.

    ``VERSIONED`` transforms are long-lived and identified by id and version: calibrations,
    registration results, image geometry, tool definitions. ``TRANSIENT`` transforms are
    samples identified by their acquisition time: tracking poses and robot state.
    """

    VERSIONED = "versioned"
    TRANSIENT = "transient"


class AnatomicalConvention(str, Enum):
    """Axis convention of anatomical world coordinates."""

    RAS = "RAS"
    LPS = "LPS"


class SpatialUnit(str, Enum):
    """Length unit declared by an image file."""

    METRE = "m"
    MILLIMETRE = "mm"
    MICROMETRE = "um"
    UNKNOWN = "unknown"


class VolumeFormat(str, Enum):
    """File format a volume was imported from."""

    NIFTI = "nifti"
    DICOM = "dicom"


class DataOrigin(str, Enum):
    """Where a volume's data came from. The interface shows this next to every volume."""

    SYNTHETIC_PHANTOM = "synthetic_phantom"
    PUBLIC_SAMPLE = "public_sample"
    IMPORTED = "imported"


class AffineSelection(str, Enum):
    """Which NIfTI affine an import uses."""

    AUTOMATIC = "automatic"
    SFORM = "sform"
    QFORM = "qform"


class TargetRole(str, Enum):
    """What a target is for.

    ``NAVIGATION`` targets are what the robot points at. ``EVALUATION`` targets are
    independent points used only to measure error; they are never used for fitting.
    """

    NAVIGATION = "navigation"
    EVALUATION = "evaluation"


class RegistrationStatus(str, Enum):
    """Outcome of a registration computation."""

    VALID = "valid"
    INSUFFICIENT_DATA = "insufficient_data"
    DEGENERATE_GEOMETRY = "degenerate_geometry"
    EXCESSIVE_RESIDUAL = "excessive_residual"
    FAILED_COMPUTATION = "failed_computation"


class PointRegistrationMethod(str, Enum):
    """Point registration algorithm."""

    WEIGHTED_LEAST_SQUARES = "weighted_least_squares"
    RANSAC_WEIGHTED_REFINEMENT = "ransac_weighted_refinement"


class TrackingValidity(str, Enum):
    """Why a tracking sample is valid or not."""

    VALID = "valid"
    NO_DETECTION = "no_detection"
    INSUFFICIENT_MARKERS = "insufficient_markers"
    HIGH_REPROJECTION_ERROR = "high_reprojection_error"
    AMBIGUOUS_POSE = "ambiguous_pose"
    UNCERTAIN_POSE = "uncertain_pose"
    INCONSISTENT_MOTION = "inconsistent_motion"
    BEHIND_CAMERA = "behind_camera"
    NON_FINITE_POSE = "non_finite_pose"
    DROPPED_FRAME = "dropped_frame"
    CALIBRATION_MISSING = "calibration_missing"
    SOURCE_ERROR = "source_error"


class JobState(str, Enum):
    """State of a persistent job."""

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    CANCEL_REQUESTED = "CANCEL_REQUESTED"
    CANCELLED = "CANCELLED"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"

    @property
    def is_terminal(self) -> bool:
        """True once the job can no longer change state."""
        return self in (
            JobState.CANCELLED,
            JobState.SUCCEEDED,
            JobState.FAILED,
            JobState.INTERRUPTED,
        )


class RobotActionState(str, Enum):
    """State of a robot plan or execution.

    ``STOPPING`` holds until the underlying action acknowledges; ``UNKNOWN`` marks an
    execution whose end was not observed, until the bridge confirms the robot's state.
    """

    PLANNING = "PLANNING"
    READY = "READY"
    EXECUTING = "EXECUTING"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    SUCCEEDED = "SUCCEEDED"
    ABORTED = "ABORTED"
    UNKNOWN = "UNKNOWN"

    @property
    def is_terminal(self) -> bool:
        """True for ``STOPPED``, ``SUCCEEDED`` and ``ABORTED``."""
        return self in (
            RobotActionState.STOPPED,
            RobotActionState.SUCCEEDED,
            RobotActionState.ABORTED,
        )


class JobKind(str, Enum):
    """What a job does. Keep one member per line."""

    VOLUME_IMPORT = "volume_import"
    POINT_REGISTRATION = "point_registration"
    IMAGE_REGISTRATION = "image_registration"
    ROBOT_PLAN = "robot_plan"
    ROBOT_EXECUTION = "robot_execution"
    REPORT = "report"


# --------------------------------------------------------------------------------------
# Artifacts and errors
# --------------------------------------------------------------------------------------


def _require_relative_posix_path(path: str) -> str:
    pure = PurePosixPath(path)
    if (
        not path
        or "\\" in path
        or ":" in path
        or pure.is_absolute()
        or any(part in ("", ".", "..") for part in path.split("/"))
    ):
        raise ValueError(
            f"{path!r} is not a clean relative path: use forward slashes, no leading '/', "
            "no '.' or '..' segments, no drive letters"
        )
    return path


class ArtifactRef(CoreModel):
    """Reference to an immutable, content-addressed file inside a project directory.

    ``relative_path`` is relative to the project directory, with forward slashes, for
    example ``artifacts/3f/3f2a...e1.nii.gz``. The reference is data only; presence and hash
    are checked by the project store.
    """

    id: Identifier
    sha256: Sha256Hex
    relative_path: Annotated[str, AfterValidator(_require_relative_posix_path)]
    size_bytes: Count
    media_type: Label
    created_utc: UtcTimestamp
    produced_by_job_id: Identifier | None = None


class ErrorInfo(CoreModel):
    """The wire form of a :class:`~mri_robot_core.errors.CortexNavError`."""

    code: ErrorCode
    message: Text
    affected: Text
    recoverable: bool
    action: str
    details: dict[str, JsonValue] = Field(default_factory=dict)
    trace_id: str | None = None

    @classmethod
    def from_error(cls, error: CortexNavError) -> ErrorInfo:
        """Build the record from a raised error."""
        return cls.model_validate(error.to_dict())

    def to_error(self) -> CortexNavError:
        """Rebuild the exception this record describes."""
        return CortexNavError.from_dict(self.model_dump(mode="json"))


# --------------------------------------------------------------------------------------
# Transforms
# --------------------------------------------------------------------------------------


class Transform(CoreModel):
    """A named transform ``T_<parent_frame>_from_<child_frame>``.

    ``matrix`` maps a homogeneous column vector expressed in ``child_frame`` into
    ``parent_frame``. Translation is in metres.

    * ``kind="rigid"``: both frames are physical frames; the matrix must be a proper rigid
      transform (no scale, shear or reflection).
    * ``kind="affine"``: a voxel affine. ``child_frame`` is ``voxel:<volume_id>`` and
      ``parent_frame`` is that volume's image frame; the matrix maps ``(i, j, k)`` indices
      to RAS metres and only has to be invertible.

    ``lifetime`` separates long-lived, versioned transforms (calibration, registration,
    image geometry) from transient samples (tracking, robot state). A transient transform
    carries ``acquisition_monotonic_ns`` for age decisions and ``timestamp_utc`` for
    display; a versioned one never carries a monotonic time.

    ``valid=False`` marks a transform that must not be used; ``invalid_reason`` then says
    why. A chain that contains it is invalid.
    """

    id: Identifier
    parent_frame: FrameId
    child_frame: FrameId
    convention: Literal["column_vector_T_parent_from_child"] = TRANSFORM_CONVENTION
    translation_unit: Literal["m"] = "m"
    kind: TransformKind = TransformKind.RIGID
    matrix: Matrix4x4
    version: Revision = 1
    source: Label
    lifetime: TransformLifetime = TransformLifetime.VERSIONED
    calibration_id: Identifier | None = None
    timestamp_utc: UtcTimestamp | None = None
    acquisition_monotonic_ns: MonotonicNs | None = None
    valid: bool = True
    invalid_reason: str | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.parent_frame == self.child_frame:
            raise ValueError(
                f"parent_frame and child_frame are both {self.parent_frame!r}; a transform "
                "connects two different frames"
            )
        if self.kind is TransformKind.RIGID:
            for role, frame in (
                ("parent_frame", self.parent_frame),
                ("child_frame", self.child_frame),
            ):
                if not is_physical_frame(frame):
                    raise ValueError(
                        f"a rigid transform connects physical frames, but {role} is {frame!r}; "
                        "a voxel index space is reached through an affine"
                    )
            _checked(require_rigid, self.matrix, self.name)
        else:
            volume_id = frame_volume_id(self.child_frame)
            if not is_voxel_frame(self.child_frame) or volume_id is None:
                raise ValueError(
                    "an affine transform maps voxel indices to an image frame, so child_frame "
                    f"must be voxel:<volume_id>; got {self.child_frame!r}"
                )
            if self.parent_frame not in (FRAME_IMAGE_REFERENCE, image_moving_frame(volume_id)):
                raise ValueError(
                    f"the affine of {self.child_frame!r} must have parent_frame "
                    f"'image_reference' or {image_moving_frame(volume_id)!r}; got "
                    f"{self.parent_frame!r}"
                )
            _checked(require_affine, self.matrix, self.name)
        if self.valid and self.invalid_reason is not None:
            raise ValueError("invalid_reason must be empty while valid is true")
        if not self.valid and not (self.invalid_reason and self.invalid_reason.strip()):
            raise ValueError("an invalid transform must state its invalid_reason")
        if self.lifetime is TransformLifetime.TRANSIENT:
            if self.acquisition_monotonic_ns is None or self.timestamp_utc is None:
                raise ValueError(
                    "a transient transform needs acquisition_monotonic_ns (for age decisions) "
                    "and timestamp_utc (for display)"
                )
            if self.calibration_id is not None:
                raise ValueError("a transient sample is not a calibration; drop calibration_id")
            if self.kind is not TransformKind.RIGID:
                raise ValueError("a transient transform must be rigid")
        elif self.acquisition_monotonic_ns is not None:
            raise ValueError(
                "a versioned transform is long-lived and must not carry a monotonic clock "
                "reading; use timestamp_utc"
            )
        return self

    @property
    def name(self) -> str:
        """Canonical name, ``T_<parent_frame>_from_<child_frame>``."""
        return transform_name(self.parent_frame, self.child_frame)

    def as_array(self) -> Matrix:
        """Return the matrix as a new ``(4, 4)`` ``float64`` array (translation in metres)."""
        return np.array(self.matrix, dtype=np.float64)

    @classmethod
    def from_array(
        cls,
        matrix: Any,
        *,
        id: str,
        parent_frame: str,
        child_frame: str,
        source: str,
        kind: TransformKind = TransformKind.RIGID,
        version: int = 1,
        lifetime: TransformLifetime = TransformLifetime.VERSIONED,
        calibration_id: str | None = None,
        timestamp_utc: str | None = None,
        acquisition_monotonic_ns: int | None = None,
        valid: bool = True,
        invalid_reason: str | None = None,
    ) -> Transform:
        """Build ``T_<parent_frame>_from_<child_frame>`` from a 4x4 array in metres."""
        return cls(
            id=id,
            parent_frame=parent_frame,
            child_frame=child_frame,
            kind=kind,
            matrix=matrix,
            version=version,
            source=source,
            lifetime=lifetime,
            calibration_id=calibration_id,
            timestamp_utc=timestamp_utc,
            acquisition_monotonic_ns=acquisition_monotonic_ns,
            valid=valid,
            invalid_reason=invalid_reason,
        )

    def inverse(self, *, id: str | None = None) -> Transform:
        """Return ``T_<child_frame>_from_<parent_frame>``: frames swapped, matrix inverted.

        Version, source, calibration, timestamps and validity carry over. The new id is
        ``id`` or, by default, this id followed by ``.inv``.

        Only rigid transforms have a stored inverse. A voxel affine is always recorded as
        image-from-voxel; raises ``CortexNavError(INVALID_TRANSFORM)`` for it. The frame
        graph inverts affines numerically when a chain needs it.
        """
        if self.kind is not TransformKind.RIGID:
            raise CortexNavError(
                ErrorCode.INVALID_TRANSFORM,
                f"{self.name} is a voxel affine and is only stored as image-from-voxel. Use "
                "the frame graph, or coordinates.invert_affine, to map physical points to "
                "voxel indices.",
                f"transform:{self.id}",
            )
        return self.updated(
            id=f"{self.id}.inv" if id is None else id,
            parent_frame=self.child_frame,
            child_frame=self.parent_frame,
            matrix=_tuple4x4(invert_rigid(self.matrix, name=self.name)),
        )

    def invalidated(self, reason: str) -> Transform:
        """Return a copy marked ``valid=False`` with the given reason."""
        return self.updated(valid=False, invalid_reason=reason)


# --------------------------------------------------------------------------------------
# Volumes
# --------------------------------------------------------------------------------------


class ImportPolicy(CoreModel):
    """The choices an import was asked to make.

    ``settings`` holds the importer's numeric settings (for example the qform/sform
    agreement tolerance) so the import can be repeated exactly.
    """

    affine_selection: AffineSelection = AffineSelection.AUTOMATIC
    unit_override: SpatialUnit | None = None
    settings: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.unit_override is SpatialUnit.UNKNOWN:
            raise ValueError("unit_override must name a real unit, not 'unknown'")
        return self


class ImportDecision(CoreModel):
    """One decision taken during an import, kept for provenance.

    ``topic`` is what was decided (for example ``affine`` or ``units``), ``choice`` the
    outcome, ``reason`` why, and ``automatic`` is false when the user supplied the choice.
    """

    topic: Label
    choice: Label
    reason: Label
    automatic: bool


VoxelDtype = Literal[  # the NumPy dtype names a stored volume may have
    "uint8", "int8", "uint16", "int16", "uint32", "int32", "uint64", "int64", "float32", "float64"
]

_PositiveInt = Annotated[int, Field(ge=1, strict=True)]


class Volume(CoreModel):
    """A 3D scalar image volume in the core's canonical geometry.

    The voxel data is the array ``data_ijk`` with ``i`` as the first dimension, stored in
    the referenced artifact. ``affine_ras_m_from_voxel`` maps ``(i, j, k)`` indices to RAS
    metres in ``frame``, which is ``image_reference`` for the fixed image and
    ``image_moving:<id>`` for an additional sequence.

    The original geometry is kept as read from the file: ``original_affine_from_voxel`` is
    in ``original_convention`` axes and ``original_units``; those two fields carry its
    convention and unit. Entries of ``metadata`` are source values whose keys name their
    unit where one applies.
    """

    id: Identifier
    revision: Revision = 1
    label: Label
    frame: PhysicalFrameId
    data_origin: DataOrigin
    source_format: VolumeFormat
    shape_ijk: tuple[_PositiveInt, _PositiveInt, _PositiveInt]
    dtype: VoxelDtype
    affine_ras_m_from_voxel: Matrix4x4
    original_convention: AnatomicalConvention
    original_units: SpatialUnit
    original_affine_from_voxel: Matrix4x4
    import_policy: ImportPolicy
    import_decisions: tuple[ImportDecision, ...] = ()
    content_hash: Sha256Hex
    artifact: ArtifactRef
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    created_utc: UtcTimestamp

    @model_validator(mode="after")
    def _check(self) -> Self:
        _require_volume_id(self.id)
        if self.frame != FRAME_IMAGE_REFERENCE and self.frame != image_moving_frame(self.id):
            raise ValueError(
                f"a volume's frame is 'image_reference' or {image_moving_frame(self.id)!r}; "
                f"got {self.frame!r}"
            )
        _checked(require_affine, self.affine_ras_m_from_voxel, "affine_ras_m_from_voxel")
        _checked(require_affine, self.original_affine_from_voxel, "original_affine_from_voxel")
        if self.original_units is SpatialUnit.UNKNOWN and self.import_policy.unit_override is None:
            raise ValueError(
                "original_units is unknown, so import_policy.unit_override must record the "
                "unit the user supplied"
            )
        return self

    @property
    def voxel_frame(self) -> str:
        """Index space of this volume, ``voxel:<id>``."""
        return voxel_frame(self.id)

    @property
    def spacing_m(self) -> tuple[float, float, float]:
        """Voxel spacing along i, j and k in metres: the affine's column lengths."""
        linear = np.array(self.affine_ras_m_from_voxel, dtype=np.float64)[:3, :3]
        norms = np.linalg.norm(linear, axis=0)
        return (float(norms[0]), float(norms[1]), float(norms[2]))

    def affine_array(self) -> Matrix:
        """Return ``affine_ras_m_from_voxel`` as a new ``(4, 4)`` ``float64`` array."""
        return np.array(self.affine_ras_m_from_voxel, dtype=np.float64)

    def affine_transform(self) -> Transform:
        """Return the voxel affine as the transform ``T_<frame>_from_voxel:<id>``.

        Its id is ``<id>.affine`` and its version is this volume's revision.
        """
        return Transform(
            id=f"{self.id}.affine",
            parent_frame=self.frame,
            child_frame=self.voxel_frame,
            kind=TransformKind.AFFINE,
            matrix=self.affine_ras_m_from_voxel,
            version=self.revision,
            source="image_geometry",
            timestamp_utc=self.created_utc,
        )


# --------------------------------------------------------------------------------------
# Points, fiducials and targets
# --------------------------------------------------------------------------------------


class Point(CoreModel):
    """A physical point: ``position_m`` in metres, expressed in ``frame``."""

    id: Identifier
    label: Label
    frame: PhysicalFrameId
    position_m: Vector3
    source_volume_id: Identifier | None = None
    source_markup_id: str | None = None
    revision: Revision = 1

    def as_array(self) -> Matrix:
        """Return ``position_m`` as a new ``(3,)`` ``float64`` array."""
        return np.array(self.position_m, dtype=np.float64)


class Fiducial(Point):
    """A registration landmark measured in one frame.

    ``covariance_m2`` is an optional 3x3 measurement covariance in square metres, in the
    axes of ``frame``. ``provenance`` says where the coordinates came from (for example
    ``slicer_markup`` or ``phantom_design``). ``included`` is the fiducial's own inclusion
    status.
    """

    covariance_m2: Matrix3x3 | None = None
    provenance: Label
    included: bool = True

    @model_validator(mode="after")
    def _check_covariance(self) -> Self:
        if self.covariance_m2 is not None:
            _require_covariance(self.covariance_m2, "covariance_m2")
        return self


class FiducialPair(CoreModel):
    """An explicit correspondence between an image landmark and a phantom landmark.

    ``image_point`` is expressed in an image frame and ``phantom_point`` in ``phantom``.
    ``weight`` is the dimensionless weight in the least-squares fit. ``measurement`` holds
    measurement metadata. The pair takes part in a fit only when :attr:`is_used` is true.

    ``evaluation_only`` marks a pair that is held out: the service keeps it out of every
    fit and uses it only to measure error at an independent point. ``phantom_fiducial_id``
    names the fiducial of the phantom design that ``phantom_point`` was taken from, when it
    was.
    """

    id: Identifier
    label: Label
    image_point: Fiducial
    phantom_point: Fiducial
    included: bool = True
    weight: PositiveFloat = 1.0
    measurement: dict[str, JsonValue] = Field(default_factory=dict)
    evaluation_only: bool = False
    phantom_fiducial_id: Identifier | None = None
    revision: Revision = 1

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not is_image_frame(self.image_point.frame):
            raise ValueError(
                "image_point must be expressed in image_reference or image_moving:<volume_id>; "
                f"got {self.image_point.frame!r}"
            )
        if self.phantom_point.frame != FRAME_PHANTOM:
            raise ValueError(
                f"phantom_point must be expressed in 'phantom'; got {self.phantom_point.frame!r}"
            )
        return self

    @property
    def is_used(self) -> bool:
        """True when the pair and both of its points are included."""
        return self.included and self.image_point.included and self.phantom_point.included


class Target(Point):
    """A versioned target annotated in an image.

    ``frame`` is an image frame and ``source_volume_id`` names the volume it was placed in.
    A target placed in a moving image can reach the robot only through that volume's image
    registration.
    """

    role: TargetRole = TargetRole.NAVIGATION

    @model_validator(mode="after")
    def _check_target(self) -> Self:
        if not is_image_frame(self.frame):
            raise ValueError(
                "a target is annotated in image_reference or image_moving:<volume_id>; "
                f"got {self.frame!r}"
            )
        if self.source_volume_id is None:
            raise ValueError("a target must name the volume it was placed in (source_volume_id)")
        moving_id = frame_volume_id(self.frame)
        if moving_id is not None and moving_id != self.source_volume_id:
            raise ValueError(
                f"frame {self.frame!r} belongs to volume {moving_id!r}, but source_volume_id "
                f"is {self.source_volume_id!r}"
            )
        return self


# --------------------------------------------------------------------------------------
# Registration results
# --------------------------------------------------------------------------------------


class PointRegistrationParameters(CoreModel):
    """Settings of a point registration, kept so the run can be repeated exactly.

    ``max_fre_m`` is the aggregate residual above which the status is
    ``excessive_residual``. The three ``ransac_*`` fields are required for the RANSAC
    method. ``additional`` holds further method settings, such as the conditioning
    criterion.
    """

    method: PointRegistrationMethod
    min_pairs: Annotated[int, Field(ge=3, strict=True)]
    max_fre_m: PositiveFloat
    ransac_threshold_m: PositiveFloat | None = None
    ransac_iterations: _PositiveInt | None = None
    ransac_seed: Count | None = None
    bootstrap_samples: Count = 0
    bootstrap_seed: Count | None = None
    additional: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.method is PointRegistrationMethod.RANSAC_WEIGHTED_REFINEMENT and (
            self.ransac_threshold_m is None
            or self.ransac_iterations is None
            or self.ransac_seed is None
        ):
            raise ValueError(
                "the RANSAC method needs ransac_threshold_m, ransac_iterations and ransac_seed"
            )
        if self.bootstrap_samples > 0 and self.bootstrap_seed is None:
            raise ValueError("bootstrap resampling needs bootstrap_seed to be reproducible")
        return self


class FiducialResidual(CoreModel):
    """Residual of one fiducial pair after registration, in the phantom frame.

    ``residual_vector_m`` is ``phantom_point - T_phantom_from_image @ image_point`` and
    ``residual_m`` is its length. This is fiducial registration error, not target
    registration error.
    """

    pair_id: Identifier
    residual_vector_m: Vector3
    residual_m: NonNegativeFloat
    used_in_fit: bool
    inlier: bool

    @model_validator(mode="after")
    def _check(self) -> Self:
        length = math.sqrt(sum(value * value for value in self.residual_vector_m))
        if abs(length - self.residual_m) > 1e-9:
            raise ValueError(
                f"residual_m is {self.residual_m:.9g} but residual_vector_m has length {length:.9g}"
            )
        return self


class BootstrapTargetSummary(CoreModel):
    """Spread of one target's estimated position over bootstrap resamples.

    Positions are in ``frame``, in metres. ``rms_radius_m`` is the RMS distance of the
    resampled positions from their mean and ``p95_radius_m`` its 95th percentile.
    """

    target_id: Identifier
    frame: PhysicalFrameId
    mean_position_m: Vector3
    covariance_m2: Matrix3x3
    rms_radius_m: NonNegativeFloat
    p95_radius_m: NonNegativeFloat

    @model_validator(mode="after")
    def _check(self) -> Self:
        _require_covariance(self.covariance_m2, "covariance_m2")
        return self


class BootstrapSummary(CoreModel):
    """Bootstrap variability of estimated target locations.

    This is a model-dependent uncertainty summary. It is not a validated confidence
    interval. ``samples_used`` can be lower than ``samples_requested`` when a resample was
    degenerate and had to be discarded.
    """

    method: Label
    seed: Count
    samples_requested: _PositiveInt
    samples_used: Count
    targets: tuple[BootstrapTargetSummary, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.samples_used > self.samples_requested:
            raise ValueError("samples_used cannot exceed samples_requested")
        return self


_NO_TRANSFORM_STATUSES = (
    RegistrationStatus.INSUFFICIENT_DATA,
    RegistrationStatus.DEGENERATE_GEOMETRY,
    RegistrationStatus.FAILED_COMPUTATION,
)


def _require_unique(values: tuple[str, ...], name: str) -> None:
    if len(set(values)) != len(values):
        duplicates = sorted({value for value in values if values.count(value) > 1})
        raise ValueError(f"{name} contains duplicates: {', '.join(duplicates)}")


class PointRegistrationResult(CoreModel):
    """Result of registering image fiducials to phantom fiducials.

    ``input_revisions`` maps each input (for example ``fiducials`` or ``volume:<id>``) to
    the revision that was used; a later edit of any of them makes this result stale.
    ``T_phantom_from_image_id`` names the stored transform that maps ``image_frame`` into
    ``phantom``. It is present when the status is ``valid``, may be present for inspection
    when the status is ``excessive_residual``, and is absent otherwise.

    ``fre_rms_m`` is the RMS fiducial registration error over the pairs used in the final
    fit. Target registration error is never stored here: it needs independent points with
    known positions and belongs to the evaluation code.
    """

    id: Identifier
    version: Revision = 1
    status: RegistrationStatus
    status_detail: str = ""
    image_frame: PhysicalFrameId
    input_revisions: dict[str, Count]
    parameters: PointRegistrationParameters
    T_phantom_from_image_id: Identifier | None = None
    residuals: tuple[FiducialResidual, ...] = ()
    inlier_ids: tuple[Identifier, ...] = ()
    outlier_ids: tuple[Identifier, ...] = ()
    fre_rms_m: NonNegativeFloat | None = None
    diagnostics: dict[str, JsonValue] = Field(default_factory=dict)
    bootstrap: BootstrapSummary | None = None
    job_id: Identifier | None = None
    created_utc: UtcTimestamp

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not is_image_frame(self.image_frame):
            raise ValueError(
                "image_frame must be image_reference or image_moving:<volume_id>; got "
                f"{self.image_frame!r}"
            )
        if self.status is RegistrationStatus.VALID and (
            self.T_phantom_from_image_id is None or self.fre_rms_m is None
        ):
            raise ValueError(
                "a valid registration must name T_phantom_from_image_id and report fre_rms_m"
            )
        if self.status in _NO_TRANSFORM_STATUSES and self.T_phantom_from_image_id is not None:
            raise ValueError(
                f"a registration with status {self.status.value!r} has no usable transform; "
                "T_phantom_from_image_id must be empty"
            )
        _require_unique(tuple(r.pair_id for r in self.residuals), "residuals")
        _require_unique(self.inlier_ids, "inlier_ids")
        _require_unique(self.outlier_ids, "outlier_ids")
        overlap = sorted(set(self.inlier_ids) & set(self.outlier_ids))
        if overlap:
            raise ValueError(f"pairs listed as both inlier and outlier: {', '.join(overlap)}")
        return self

    @property
    def output_transform_ids(self) -> tuple[str, ...]:
        """Ids of the transforms this registration produced."""
        return () if self.T_phantom_from_image_id is None else (self.T_phantom_from_image_id,)


class ImageRegistrationParameters(CoreModel):
    """Settings of a rigid image-to-image registration.

    ``smoothing_sigmas_m`` are in metres, one per resolution level, like
    ``shrink_factors``. ``additional`` holds further optimiser settings.
    """

    metric: Label
    interpolator: Label
    optimizer: Label
    shrink_factors: tuple[_PositiveInt, ...]
    smoothing_sigmas_m: tuple[NonNegativeFloat, ...]
    sampling_fraction: Annotated[float, Field(gt=0.0, le=1.0, strict=True)]
    seed: Count
    max_iterations: _PositiveInt
    additional: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not self.shrink_factors or len(self.shrink_factors) != len(self.smoothing_sigmas_m):
            raise ValueError(
                "shrink_factors and smoothing_sigmas_m need one entry per resolution level "
                f"(got {len(self.shrink_factors)} and {len(self.smoothing_sigmas_m)})"
            )
        return self


class MetricTracePoint(CoreModel):
    """One optimiser iteration: resolution level, iteration number and metric value."""

    level: Count
    iteration: Count
    metric: FiniteFloat


class ImageRegistrationResult(CoreModel):
    """Result of rigidly registering a moving image onto the fixed image.

    Both directions are stored and named:

    * ``T_image_moving_from_image_reference_id``: maps fixed-image points into the moving
      image. It is the point transform used to resample the moving image onto the fixed
      grid.
    * ``T_image_reference_from_image_moving_id``: its inverse. It maps annotations made in
      the moving image into fixed-image coordinates.

    Both are present when the status is ``valid`` and absent when no transform was
    produced. ``artifact_ids`` maps a role (for example ``resampled_volume``,
    ``transform_file``, ``checkerboard``) to an artifact id.
    """

    id: Identifier
    version: Revision = 1
    status: RegistrationStatus
    status_detail: str = ""
    fixed_volume_id: Identifier
    moving_volume_id: Identifier
    input_revisions: dict[str, Count]
    parameters: ImageRegistrationParameters
    T_image_moving_from_image_reference_id: Identifier | None = None
    T_image_reference_from_image_moving_id: Identifier | None = None
    iterations: Count = 0
    final_metric: FiniteFloat | None = None
    stop_reason: str = ""
    metric_trace: tuple[MetricTracePoint, ...] = ()
    diagnostics: dict[str, JsonValue] = Field(default_factory=dict)
    artifact_ids: dict[str, Identifier] = Field(default_factory=dict)
    job_id: Identifier | None = None
    created_utc: UtcTimestamp

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.fixed_volume_id == self.moving_volume_id:
            raise ValueError("fixed_volume_id and moving_volume_id must differ")
        both = (
            self.T_image_moving_from_image_reference_id,
            self.T_image_reference_from_image_moving_id,
        )
        if (both[0] is None) != (both[1] is None):
            raise ValueError(
                "store both transform directions or neither: "
                "T_image_moving_from_image_reference_id and T_image_reference_from_image_moving_id"
            )
        if both[0] is not None and both[0] == both[1]:
            raise ValueError("the two transform directions must be stored under different ids")
        if self.status is RegistrationStatus.VALID and both[0] is None:
            raise ValueError("a valid image registration must name both transform directions")
        if self.status in _NO_TRANSFORM_STATUSES and both[0] is not None:
            raise ValueError(
                f"a registration with status {self.status.value!r} has no usable transform; "
                "both transform ids must be empty"
            )
        return self

    @property
    def moving_frame(self) -> str:
        """Physical frame of the moving image, ``image_moving:<moving_volume_id>``."""
        return image_moving_frame(self.moving_volume_id)

    @property
    def output_transform_ids(self) -> tuple[str, ...]:
        """Ids of the transforms this registration produced (both directions, or none)."""
        return tuple(
            transform_id
            for transform_id in (
                self.T_image_reference_from_image_moving_id,
                self.T_image_moving_from_image_reference_id,
            )
            if transform_id is not None
        )


# --------------------------------------------------------------------------------------
# Calibration and tracking
# --------------------------------------------------------------------------------------


class CameraCalibration(CoreModel):
    """Camera intrinsics and a reference to the camera's extrinsic calibration.

    The camera frame uses OpenCV axes: origin at the optical centre, +x right, +y down,
    +z forward along the optical axis. ``camera_matrix`` is
    ``[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`` in pixels. ``distortion_coefficients`` are in
    OpenCV order ``(k1, k2, p1, p2[, k3[, k4, k5, k6[, ...]]])``.
    ``T_base_link_from_camera_id`` names the versioned extrinsic transform; anatomical axis
    flips are never applied to camera coordinates.
    """

    id: Identifier
    version: Revision = 1
    image_width_px: _PositiveInt
    image_height_px: _PositiveInt
    camera_matrix: Matrix3x3
    distortion_coefficients: tuple[FiniteFloat, ...] = ()
    T_base_link_from_camera_id: Identifier | None = None
    source: Label
    created_utc: UtcTimestamp

    @model_validator(mode="after")
    def _check(self) -> Self:
        (fx, skew, cx), (zero_10, fy, cy), bottom = self.camera_matrix
        if fx <= 0.0 or fy <= 0.0:
            raise ValueError(f"focal lengths must be positive; got fx={fx:g}, fy={fy:g}")
        if skew != 0.0 or zero_10 != 0.0 or bottom != (0.0, 0.0, 1.0):
            raise ValueError(
                "camera_matrix must have the form [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]"
            )
        if not (0.0 <= cx <= self.image_width_px and 0.0 <= cy <= self.image_height_px):
            raise ValueError(
                f"the principal point ({cx:g}, {cy:g}) px lies outside the "
                f"{self.image_width_px} x {self.image_height_px} px image"
            )
        if len(self.distortion_coefficients) not in (0, 4, 5, 8, 12, 14):
            raise ValueError(
                "distortion_coefficients must have 0, 4, 5, 8, 12 or 14 entries in OpenCV "
                f"order; got {len(self.distortion_coefficients)}"
            )
        return self


class BoardCalibration(CoreModel):
    """Geometry of the ArUco grid board and a reference to its pose on the phantom.

    ``marker_length_m`` and ``marker_separation_m`` are in metres. ``marker_ids`` lists the
    ids in the board's own order, ``markers_x * markers_y`` of them.
    ``T_marker_board_from_phantom_id`` names the versioned calibration transform.
    """

    id: Identifier
    version: Revision = 1
    dictionary: Annotated[str, StringConstraints(pattern=r"^DICT_[A-Z0-9_]+$")]
    markers_x: _PositiveInt
    markers_y: _PositiveInt
    marker_length_m: PositiveFloat
    marker_separation_m: PositiveFloat
    marker_ids: tuple[Count, ...]
    T_marker_board_from_phantom_id: Identifier | None = None
    source: Label
    created_utc: UtcTimestamp

    @model_validator(mode="after")
    def _check(self) -> Self:
        expected = self.markers_x * self.markers_y
        if len(self.marker_ids) != expected:
            raise ValueError(
                f"a {self.markers_x} x {self.markers_y} board has {expected} markers, but "
                f"marker_ids has {len(self.marker_ids)}"
            )
        if len(set(self.marker_ids)) != len(self.marker_ids):
            raise ValueError("marker_ids must be unique")
        return self


class TrackingSample(CoreModel):
    """One processed camera frame.

    ``acquisition_*`` is when the frame was acquired by its source and ``processing_*``
    when the detector finished with it. Reprocessing an old frame never changes its
    acquisition time. Age decisions use ``acquisition_monotonic_ns``; the ``_utc`` fields
    are for display.

    The pose is ``T_camera_from_marker_board``: it maps board coordinates into the camera's
    OpenCV frame, in metres. ``T_camera_from_marker_board_raw`` is the per-frame estimate;
    ``T_camera_from_marker_board_filtered`` is the smoothed one, when smoothing is on.

    ``valid`` is true only with ``validity_reason == "valid"``; then the raw pose, the
    reprojection error and at least one visible marker are present and the board origin is
    in front of the camera. An invalid sample may still carry its rejected raw pose for
    inspection. ``quality`` is a score from 0 (unusable) to 1.
    ``phantom_position_std_m`` is the predicted standard deviation of the phantom origin's
    position in the camera frame (root of the summed variances of the three axes) that
    follows from the corner noise of this frame; it is empty when it was not computed.
    """

    sequence: Count
    source_frame_index: Count | None = None
    acquisition_utc: UtcTimestamp
    acquisition_monotonic_ns: MonotonicNs
    processing_utc: UtcTimestamp
    processing_monotonic_ns: MonotonicNs
    camera_calibration_id: Identifier
    board_calibration_id: Identifier
    T_camera_from_marker_board_raw: Matrix4x4 | None = None
    T_camera_from_marker_board_filtered: Matrix4x4 | None = None
    valid: bool
    validity_reason: TrackingValidity
    validity_detail: str = ""
    quality: UnitInterval
    reprojection_error_px: NonNegativeFloat | None = None
    phantom_position_std_m: NonNegativeFloat | None = None
    visible_marker_count: Count

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.processing_monotonic_ns < self.acquisition_monotonic_ns:
            raise ValueError("a frame cannot be processed before it was acquired")
        if self.valid != (self.validity_reason is TrackingValidity.VALID):
            raise ValueError(
                f"valid={self.valid} contradicts validity_reason={self.validity_reason.value!r}"
            )
        for field in ("T_camera_from_marker_board_raw", "T_camera_from_marker_board_filtered"):
            matrix = getattr(self, field)
            if matrix is not None:
                _checked(require_rigid, matrix, field)
        if self.T_camera_from_marker_board_filtered is not None and (
            self.T_camera_from_marker_board_raw is None
        ):
            raise ValueError("a filtered pose needs the raw pose it was derived from")
        if self.valid:
            if self.T_camera_from_marker_board_raw is None or self.reprojection_error_px is None:
                raise ValueError("a valid sample needs a raw pose and a reprojection error")
            if self.visible_marker_count < 1:
                raise ValueError("a valid sample needs at least one visible marker")
            depth = self.T_camera_from_marker_board_raw[2][3]
            if depth <= 0.0:
                raise ValueError(
                    f"a valid pose has the board in front of the camera; its depth is {depth:g} m"
                )
        return self

    def age_s(self, now_monotonic_ns: int) -> float:
        """Seconds between this sample's acquisition and ``now_monotonic_ns``."""
        return (now_monotonic_ns - self.acquisition_monotonic_ns) / 1e9

    def is_fresh(
        self, now_monotonic_ns: int, max_age_s: float = DEFAULT_TRACKING_MAX_AGE_S
    ) -> bool:
        """True when the sample is valid and no older than ``max_age_s``."""
        return self.valid and self.age_s(now_monotonic_ns) <= max_age_s

    def pose(self, *, filtered: bool = True) -> Transform:
        """Return the pose as the transient transform ``T_camera_from_marker_board``.

        With ``filtered=True`` the smoothed pose is used when there is one, otherwise the
        raw pose. The transform carries this sample's acquisition times and validity.
        Raises ``CortexNavError(TRACKING_UNAVAILABLE)`` when the sample has no pose.
        """
        matrix = self.T_camera_from_marker_board_raw
        if filtered and self.T_camera_from_marker_board_filtered is not None:
            matrix = self.T_camera_from_marker_board_filtered
        if matrix is None:
            raise CortexNavError(
                ErrorCode.TRACKING_UNAVAILABLE,
                f"Tracking sample {self.sequence} has no pose ({self.validity_reason.value}).",
                f"tracking_sample:{self.sequence}",
                details={"validity_reason": self.validity_reason.value},
            )
        reason = None
        if not self.valid:
            reason = self.validity_detail.strip() or self.validity_reason.value
        return Transform(
            id=f"tracking-{self.sequence}",
            parent_frame=FRAME_CAMERA,
            child_frame=FRAME_MARKER_BOARD,
            matrix=matrix,
            source="tracking",
            lifetime=TransformLifetime.TRANSIENT,
            timestamp_utc=self.acquisition_utc,
            acquisition_monotonic_ns=self.acquisition_monotonic_ns,
            valid=self.valid,
            invalid_reason=reason,
        )


# --------------------------------------------------------------------------------------
# Navigation and robot plans
# --------------------------------------------------------------------------------------


class Ray(CoreModel):
    """A ray: ``origin_m`` in metres and a unit ``direction``, both expressed in ``frame``."""

    frame: PhysicalFrameId
    origin_m: Vector3
    direction: UnitVector3


class ApproachPose(CoreModel):
    """Where the pointer goes to point at a target from outside the phantom.

    Everything is expressed in ``frame`` (``phantom`` when computed, ``base_link`` when
    sent to the robot), in metres:

    * ``target_position_m``: the internal target. It is not the commanded tool position.
    * ``approach_direction``: unit vector from the target outward through the surface.
    * ``surface_point_m``: where the ray from the target along ``approach_direction``
      leaves the phantom surface.
    * ``tcp_pose``: ``T_<frame>_from_pointer_tip``. The tip sits ``standoff_m`` beyond the
      surface point along ``approach_direction`` and its +z axis points back at the target.
    * ``pointing_ray``: starts at the tip and points along the tip's +z axis.

    The model checks that these agree with each other within
    :data:`APPROACH_CONSISTENCY_ATOL`.
    """

    frame: PhysicalFrameId
    target_id: Identifier
    target_revision: Revision
    target_position_m: Vector3
    approach_direction: UnitVector3
    surface_point_m: Vector3
    standoff_m: PositiveFloat
    tcp_pose: Transform
    pointing_ray: Ray

    @model_validator(mode="after")
    def _check(self) -> Self:
        tol = APPROACH_CONSISTENCY_ATOL
        if (
            self.tcp_pose.parent_frame != self.frame
            or self.tcp_pose.child_frame != FRAME_POINTER_TIP
        ):
            raise ValueError(
                f"tcp_pose must be T_{self.frame}_from_pointer_tip; got {self.tcp_pose.name}"
            )
        if self.pointing_ray.frame != self.frame:
            raise ValueError(
                f"pointing_ray is expressed in {self.pointing_ray.frame!r}, not {self.frame!r}"
            )
        target = np.array(self.target_position_m)
        direction = np.array(self.approach_direction)
        surface = np.array(self.surface_point_m)
        pose = self.tcp_pose.as_array()
        tip, tip_z = pose[:3, 3], pose[:3, 2]
        depth = float((surface - target) @ direction)
        off_ray = float(np.linalg.norm((surface - target) - depth * direction))
        if depth < -tol or off_ray > tol:
            raise ValueError(
                "surface_point_m must lie on the ray from the target along approach_direction "
                f"(distance along the ray {depth:.9g} m, distance from the ray {off_ray:.3g} m)"
            )
        tip_error = float(np.linalg.norm(tip - (surface + self.standoff_m * direction)))
        if tip_error > tol:
            raise ValueError(
                "the pointer tip must sit standoff_m beyond the surface point along "
                f"approach_direction; it is {tip_error:.3g} m away from that position"
            )
        axis_error = float(np.linalg.norm(tip_z + direction))
        if axis_error > tol:
            raise ValueError(
                "the pointer tip's +z axis must point back at the target (opposite to "
                f"approach_direction); it differs by {axis_error:.3g}"
            )
        ray_origin_error = float(np.linalg.norm(np.array(self.pointing_ray.origin_m) - tip))
        ray_axis_error = float(np.linalg.norm(np.array(self.pointing_ray.direction) - tip_z))
        if ray_origin_error > tol or ray_axis_error > tol:
            raise ValueError(
                "pointing_ray must start at the pointer tip and run along its +z axis "
                f"(origin differs by {ray_origin_error:.3g} m, direction by {ray_axis_error:.3g})"
            )
        return self


class RobotJointState(CoreModel):
    """Joint positions in radians, in the order of ``joint_names``."""

    joint_names: tuple[Label, ...]
    positions_rad: tuple[FiniteFloat, ...]

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not self.joint_names:
            raise ValueError("a joint state needs at least one joint")
        if len(self.joint_names) != len(self.positions_rad):
            raise ValueError(
                f"{len(self.joint_names)} joint names but {len(self.positions_rad)} positions"
            )
        _require_unique(self.joint_names, "joint_names")
        return self


class PlanValidityPolicy(CoreModel):
    """When a plan stops being executable.

    These limits are research-demonstration configuration. They are not device safety
    specifications.
    """

    max_phantom_translation_m: PositiveFloat = DEFAULT_PLAN_MAX_TRANSLATION_M
    max_phantom_rotation_rad: PositiveFloat = DEFAULT_PLAN_MAX_ROTATION_RAD
    max_tracking_age_s: PositiveFloat = DEFAULT_TRACKING_MAX_AGE_S
    max_start_joint_delta_rad: PositiveFloat = DEFAULT_PLAN_MAX_START_JOINT_DELTA_RAD


class PlanSnapshot(CoreModel):
    """Everything a plan depended on, captured when it was made.

    A changed revision of any listed input invalidates the plan. Tracking is compared by
    value: ``T_base_link_from_phantom`` here against the current one, using the limits of
    :class:`PlanValidityPolicy`; a newer ``tracking_sequence`` alone changes nothing.

    A target placed in a moving image (``target_frame`` is ``image_moving:<volume_id>``)
    must record the image registration that carried it into the fixed image; a fixed-image
    target must not.

    ``chain_transform_versions`` maps the id of every versioned transform in the frame chain
    to its version, so a replaced link is noticed even when its calibration record kept its
    own version. ``standoff_m`` and ``approach_direction_phantom`` (a unit vector in
    ``phantom``) are the approach the plan was made for. These three are optional; what is
    absent is not compared.
    """

    target_id: Identifier
    target_revision: Revision
    target_frame: PhysicalFrameId
    volume_id: Identifier
    volume_revision: Revision
    point_registration_id: Identifier
    point_registration_version: Revision
    image_registration_id: Identifier | None = None
    image_registration_version: Revision | None = None
    camera_calibration_id: Identifier
    camera_calibration_version: Revision
    board_calibration_id: Identifier
    board_calibration_version: Revision
    tool_calibration_id: Identifier
    tool_calibration_version: Revision
    scene_revision: Count
    robot_start_state: RobotJointState
    T_base_link_from_phantom: Matrix4x4
    tracking_sequence: Count
    tracking_acquisition_utc: UtcTimestamp
    captured_utc: UtcTimestamp
    chain_transform_versions: dict[str, Revision] = Field(default_factory=dict)
    standoff_m: PositiveFloat | None = None
    approach_direction_phantom: UnitVector3 | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not is_image_frame(self.target_frame):
            raise ValueError(
                "target_frame must be image_reference or image_moving:<volume_id>; got "
                f"{self.target_frame!r}"
            )
        has_registration = self.image_registration_id is not None
        if has_registration != (self.image_registration_version is not None):
            raise ValueError("image_registration_id and image_registration_version go together")
        moving_id = frame_volume_id(self.target_frame)
        if moving_id is not None:
            if moving_id != self.volume_id:
                raise ValueError(
                    f"target_frame {self.target_frame!r} belongs to volume {moving_id!r}, but "
                    f"volume_id is {self.volume_id!r}"
                )
            if not has_registration:
                raise ValueError(
                    "a target in a moving image needs the image registration "
                    "(T_image_reference_from_image_moving) recorded in the snapshot"
                )
        elif has_registration:
            raise ValueError(
                "a fixed-image target does not pass through an image registration; leave "
                "image_registration_id empty"
            )
        _checked(require_rigid, self.T_base_link_from_phantom, "T_base_link_from_phantom")
        return self


_TRAJECTORY_STATES = (
    RobotActionState.READY,
    RobotActionState.EXECUTING,
    RobotActionState.SUCCEEDED,
)


class RobotPlan(CoreModel):
    """A motion plan to an external standoff pose, with what it depended on.

    ``approach_pose`` is expressed in ``base_link``. ``trajectory_artifact_id`` names the
    stored trajectory and is required once the plan is ``READY``, ``EXECUTING`` or
    ``SUCCEEDED``. ``planning_outcome`` is the planner's own result text.
    ``invalidated_reason`` is set when a later change made the plan unusable; such a plan
    must not be executed.
    """

    id: Identifier
    state: RobotActionState
    approach_pose: ApproachPose
    snapshot: PlanSnapshot
    validity_policy: PlanValidityPolicy
    trajectory_artifact_id: Identifier | None = None
    bridge_plan_id: str | None = None
    planning_outcome: str | None = None
    planning_time_s: NonNegativeFloat | None = None
    invalidated_reason: str | None = None
    job_id: Identifier | None = None
    created_utc: UtcTimestamp
    updated_utc: UtcTimestamp

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.approach_pose.frame != FRAME_BASE_LINK:
            raise ValueError(
                "a robot plan's approach pose is expressed in 'base_link'; got "
                f"{self.approach_pose.frame!r}"
            )
        if (
            self.approach_pose.target_id != self.snapshot.target_id
            or self.approach_pose.target_revision != self.snapshot.target_revision
        ):
            raise ValueError("approach_pose and snapshot refer to different target revisions")
        if self.state in _TRAJECTORY_STATES and self.trajectory_artifact_id is None:
            raise ValueError(
                f"a plan in state {self.state.value} must name its trajectory artifact"
            )
        return self

    @property
    def is_invalidated(self) -> bool:
        """True when a later change made this plan unusable."""
        return self.invalidated_reason is not None


# --------------------------------------------------------------------------------------
# Jobs and events
# --------------------------------------------------------------------------------------


class Job(CoreModel):
    """A persistent job.

    ``progress`` runs from 0 to 1. ``input_revisions`` maps each input to the revision
    used and ``parameters`` holds the stored configuration, so the job can be rerun
    exactly. ``output_ids`` maps a role to the id of a produced object and
    ``artifact_ids`` lists produced artifacts; both are filled only by a clean finish.
    ``cancel_requested_utc`` records a cancellation request; the job is ``CANCELLED`` only
    once the work has really stopped.
    """

    id: Identifier
    project_id: Identifier
    kind: JobKind
    state: JobState
    progress: UnitInterval = 0.0
    progress_message: str = ""
    input_revisions: dict[str, Count] = Field(default_factory=dict)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    output_ids: dict[str, Identifier] = Field(default_factory=dict)
    artifact_ids: tuple[Identifier, ...] = ()
    error: ErrorInfo | None = None
    created_utc: UtcTimestamp
    started_utc: UtcTimestamp | None = None
    updated_utc: UtcTimestamp
    finished_utc: UtcTimestamp | None = None
    cancel_requested_utc: UtcTimestamp | None = None
    rerun_of_job_id: Identifier | None = None
    trace_id: str | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        state = self.state
        if state.is_terminal != (self.finished_utc is not None):
            raise ValueError(
                f"finished_utc must be set exactly when the job is finished (state {state.value})"
            )
        if state is JobState.FAILED and self.error is None:
            raise ValueError("a failed job must carry its error")
        if state is JobState.SUCCEEDED and self.error is not None:
            raise ValueError("a succeeded job cannot carry an error")
        if state is JobState.RUNNING and self.started_utc is None:
            raise ValueError("a running job must have started_utc")
        if state in (JobState.CANCEL_REQUESTED, JobState.CANCELLED) and (
            self.cancel_requested_utc is None
        ):
            raise ValueError(f"a job in state {state.value} must record cancel_requested_utc")
        if state is not JobState.SUCCEEDED and (self.output_ids or self.artifact_ids):
            raise ValueError(
                f"only a succeeded job has outputs; state {state.value} must not list any"
            )
        return self


def _require_small_payload(payload: dict[str, Any]) -> dict[str, Any]:
    size = len(to_json(payload))
    if size > EVENT_PAYLOAD_MAX_BYTES:
        raise ValueError(
            f"the payload is {size} bytes of JSON; the limit is {EVENT_PAYLOAD_MAX_BYTES}. "
            "Store bulk data as an artifact and send its reference"
        )
    return payload


class Event(CoreModel):
    """One entry of the append-only event stream.

    ``sequence`` is the stream's monotonic sequence number (the SSE event id).
    ``timestamp_utc`` is for display. ``type`` is a dotted lower-case name such as
    ``job.state_changed``. ``payload`` carries references to artifacts, never bulk data.
    """

    sequence: _PositiveInt
    timestamp_utc: UtcTimestamp
    project_id: Identifier
    job_id: Identifier | None = None
    type: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$")]
    payload: Annotated[dict[str, JsonValue], AfterValidator(_require_small_payload)] = Field(
        default_factory=dict
    )
    trace_id: str | None = None
