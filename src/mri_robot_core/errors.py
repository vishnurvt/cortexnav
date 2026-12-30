"""Structured errors shared by every CortexNav subsystem.

Every failure that crosses a subsystem boundary is a :class:`CortexNavError`. It carries

* ``code``: a member of :class:`ErrorCode`,
* ``message``: a plain explanation of what happened,
* ``affected``: the object or field the failure concerns (for example
  ``"transform:T_phantom_from_image_reference"`` or ``"volume:vol_3f2a"``),
* ``recoverable``: whether the user can clear the condition from inside the application by
  following ``action`` and repeating the operation,
* ``action``: what the user can do next,
* ``details``: optional machine-readable values (JSON-safe),
* ``trace_id``: assigned by the API layer when the error leaves the process.

Each code has a default HTTP status, a default ``recoverable`` flag and a default suggested
action in :data:`ERROR_SPECS`, so a caller can raise with only a code, a message and the
affected object::

    raise CortexNavError(
        ErrorCode.TRACKING_STALE,
        "The newest accepted camera frame is 412 ms old; the limit is 250 ms.",
        "transform:T_camera_from_marker_board",
    )
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Final

__all__ = [
    "ERROR_SPECS",
    "CortexNavError",
    "ErrorCode",
    "ErrorSpec",
    "error_spec",
]


class ErrorCode(str, Enum):
    """Machine-readable failure codes.

    Keep one member per line. A new member also needs a row in :data:`ERROR_SPECS`; a unit
    test fails when one is missing.
    """

    AMBIGUOUS_AFFINE = "AMBIGUOUS_AFFINE"
    UNKNOWN_SPATIAL_UNITS = "UNKNOWN_SPATIAL_UNITS"
    UNSUPPORTED_IMAGE = "UNSUPPORTED_IMAGE"
    UNSUPPORTED_DICOM = "UNSUPPORTED_DICOM"
    UNSUPPORTED_TRANSFER_SYNTAX = "UNSUPPORTED_TRANSFER_SYNTAX"
    AMBIGUOUS_SERIES = "AMBIGUOUS_SERIES"
    SAMPLE_UNAVAILABLE = "SAMPLE_UNAVAILABLE"
    INVALID_TRANSFORM = "INVALID_TRANSFORM"
    NON_FINITE_VALUE = "NON_FINITE_VALUE"
    UNIT_MISMATCH = "UNIT_MISMATCH"
    FRAME_MISMATCH = "FRAME_MISMATCH"
    FRAME_CHAIN_INCOMPLETE = "FRAME_CHAIN_INCOMPLETE"
    AMBIGUOUS_FRAME_PATH = "AMBIGUOUS_FRAME_PATH"
    FRAME_CYCLE_INCONSISTENT = "FRAME_CYCLE_INCONSISTENT"
    INSUFFICIENT_FIDUCIALS = "INSUFFICIENT_FIDUCIALS"
    DEGENERATE_FIDUCIALS = "DEGENERATE_FIDUCIALS"
    FIDUCIAL_NOT_FOUND = "FIDUCIAL_NOT_FOUND"
    REGISTRATION_QUALITY_FAILED = "REGISTRATION_QUALITY_FAILED"
    FIELD_OF_VIEW_TRUNCATED = "FIELD_OF_VIEW_TRUNCATED"
    REGISTRATION_FAILED = "REGISTRATION_FAILED"
    CALIBRATION_MISSING = "CALIBRATION_MISSING"
    CALIBRATION_INVALID = "CALIBRATION_INVALID"
    TRACKING_STALE = "TRACKING_STALE"
    TRACKING_AMBIGUOUS = "TRACKING_AMBIGUOUS"
    TRACKING_UNAVAILABLE = "TRACKING_UNAVAILABLE"
    TARGET_OUTSIDE_PHANTOM = "TARGET_OUTSIDE_PHANTOM"
    TARGET_UNREACHABLE = "TARGET_UNREACHABLE"
    PLAN_INVALIDATED = "PLAN_INVALIDATED"
    SCENE_NOT_LOADED = "SCENE_NOT_LOADED"
    ROBOT_NOT_READY = "ROBOT_NOT_READY"
    BRIDGE_UNAVAILABLE = "BRIDGE_UNAVAILABLE"
    REVISION_CONFLICT = "REVISION_CONFLICT"
    NOT_FOUND = "NOT_FOUND"
    PATH_NOT_ALLOWED = "PATH_NOT_ALLOWED"
    ARTIFACT_MISSING = "ARTIFACT_MISSING"
    ARTIFACT_CORRUPTED = "ARTIFACT_CORRUPTED"
    JOB_CANCELLED = "JOB_CANCELLED"
    INVALID_STATE = "INVALID_STATE"
    INVALID_INPUT = "INVALID_INPUT"
    INTERNAL = "INTERNAL"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class ErrorSpec:
    """Defaults attached to one :class:`ErrorCode`.

    ``recoverable`` is true when the user can clear the condition from inside the application
    by following ``action`` and repeating the same operation. It is false when the input
    itself can never be accepted or the fault lies in the installation.
    """

    http_status: int
    recoverable: bool
    action: str


_SPECS: dict[ErrorCode, ErrorSpec] = {
    ErrorCode.AMBIGUOUS_AFFINE: ErrorSpec(
        422,
        True,
        "Choose the qform or the sform explicitly and import the volume again.",
    ),
    ErrorCode.UNKNOWN_SPATIAL_UNITS: ErrorSpec(
        422,
        True,
        "Supply a spatial unit override (for example millimetres) and import the volume again.",
    ),
    ErrorCode.UNSUPPORTED_IMAGE: ErrorSpec(
        415,
        False,
        "Use a 3D scalar real-valued volume with orthogonal axes; convert or extract one first.",
    ),
    ErrorCode.UNSUPPORTED_DICOM: ErrorSpec(
        415,
        False,
        "Use a classic single-frame MR series with constant orientation and regular spacing.",
    ),
    ErrorCode.UNSUPPORTED_TRANSFER_SYNTAX: ErrorSpec(
        415,
        False,
        "Convert the series to an uncompressed transfer syntax and import it again.",
    ),
    ErrorCode.AMBIGUOUS_SERIES: ErrorSpec(
        422,
        True,
        "Choose one of the listed series and import it again.",
    ),
    ErrorCode.SAMPLE_UNAVAILABLE: ErrorSpec(
        503,
        True,
        "Check the network connection and try again; the phantom fixtures work offline.",
    ),
    ErrorCode.INVALID_TRANSFORM: ErrorSpec(
        422,
        True,
        "Check the transform's source, units and direction, then supply a valid 4x4 matrix.",
    ),
    ErrorCode.NON_FINITE_VALUE: ErrorSpec(
        422,
        True,
        "Remove NaN and infinite values from the input and try again.",
    ),
    ErrorCode.UNIT_MISMATCH: ErrorSpec(
        422,
        True,
        "Convert the values to metres at the adapter boundary before passing them on.",
    ),
    ErrorCode.FRAME_MISMATCH: ErrorSpec(
        422,
        True,
        "Express the data in the expected frame, or supply the transform between the frames.",
    ),
    ErrorCode.FRAME_CHAIN_INCOMPLETE: ErrorSpec(
        409,
        True,
        "Provide the missing registration, calibration or tracking transform named here.",
    ),
    ErrorCode.AMBIGUOUS_FRAME_PATH: ErrorSpec(
        409,
        True,
        "Remove the duplicate transform, or register it as a redundant calibration path.",
    ),
    ErrorCode.FRAME_CYCLE_INCONSISTENT: ErrorSpec(
        409,
        True,
        "Repeat the calibration so that the redundant transform paths agree.",
    ),
    ErrorCode.INSUFFICIENT_FIDUCIALS: ErrorSpec(
        422,
        True,
        "Include at least four well-spread, non-coplanar fiducial pairs.",
    ),
    ErrorCode.DEGENERATE_FIDUCIALS: ErrorSpec(
        422,
        True,
        "Add or move fiducials so that they are distinct, well spread and not coplanar.",
    ),
    ErrorCode.FIDUCIAL_NOT_FOUND: ErrorSpec(
        422,
        True,
        "Click on the marker itself, or enlarge the search radius, then localise it again.",
    ),
    ErrorCode.REGISTRATION_QUALITY_FAILED: ErrorSpec(
        422,
        True,
        "Inspect the residuals, correct or exclude the worst fiducials, and register again.",
    ),
    ErrorCode.FIELD_OF_VIEW_TRUNCATED: ErrorSpec(
        422,
        True,
        "Use images whose field of view holds the whole object with a margin, then register again.",
    ),
    ErrorCode.REGISTRATION_FAILED: ErrorSpec(
        422,
        True,
        "Check the inputs and parameters, then run the registration again.",
    ),
    ErrorCode.CALIBRATION_MISSING: ErrorSpec(
        409,
        True,
        "Load the required calibration before starting this step.",
    ),
    ErrorCode.CALIBRATION_INVALID: ErrorSpec(
        422,
        True,
        "Repeat or reload the calibration; the stored one failed validation.",
    ),
    ErrorCode.TRACKING_STALE: ErrorSpec(
        409,
        True,
        "Make sure the marker board is visible and wait for a fresh tracking sample.",
    ),
    ErrorCode.TRACKING_AMBIGUOUS: ErrorSpec(
        409,
        True,
        "Move the camera or the board so that more markers are seen from a less oblique angle.",
    ),
    ErrorCode.TRACKING_UNAVAILABLE: ErrorSpec(
        503,
        True,
        "Start tracking with a camera source and calibration.",
    ),
    ErrorCode.TARGET_OUTSIDE_PHANTOM: ErrorSpec(
        422,
        True,
        "Place the target inside the phantom body.",
    ),
    ErrorCode.TARGET_UNREACHABLE: ErrorSpec(
        422,
        True,
        "Choose another target or approach direction, or move the phantom into reach.",
    ),
    ErrorCode.PLAN_INVALIDATED: ErrorSpec(
        409,
        True,
        "Request a new plan; the inputs changed after this plan was made.",
    ),
    ErrorCode.SCENE_NOT_LOADED: ErrorSpec(
        409,
        True,
        "Send the current collision scene to the robot bridge, then plan again.",
    ),
    ErrorCode.ROBOT_NOT_READY: ErrorSpec(
        503,
        True,
        "Start the robot simulation and wait until it reports ready.",
    ),
    ErrorCode.BRIDGE_UNAVAILABLE: ErrorSpec(
        503,
        True,
        "Start the robot bridge, then try again.",
    ),
    ErrorCode.REVISION_CONFLICT: ErrorSpec(
        409,
        True,
        "Reload the current state and apply the edit to the latest revision.",
    ),
    ErrorCode.NOT_FOUND: ErrorSpec(
        404,
        False,
        "Check the identifier; the object does not exist in this project.",
    ),
    ErrorCode.PATH_NOT_ALLOWED: ErrorSpec(
        403,
        True,
        "Choose a file inside one of the configured data roots.",
    ),
    ErrorCode.ARTIFACT_MISSING: ErrorSpec(
        404,
        True,
        "Restore the missing file, or rerun the job that produced it.",
    ),
    ErrorCode.ARTIFACT_CORRUPTED: ErrorSpec(
        500,
        True,
        "Rerun the job that produced the file; the stored copy no longer matches its hash.",
    ),
    ErrorCode.JOB_CANCELLED: ErrorSpec(
        409,
        True,
        "Run the job again when ready; no partial output was kept.",
    ),
    ErrorCode.INVALID_STATE: ErrorSpec(
        409,
        True,
        "Wait until the object reaches a state that allows this operation, or start a new one.",
    ),
    ErrorCode.INVALID_INPUT: ErrorSpec(
        422,
        True,
        "Correct the highlighted value and try again.",
    ),
    ErrorCode.INTERNAL: ErrorSpec(
        500,
        False,
        "Report this problem together with the trace identifier and the log.",
    ),
}

ERROR_SPECS: Final[Mapping[ErrorCode, ErrorSpec]] = MappingProxyType(_SPECS)
"""Default HTTP status, ``recoverable`` flag and suggested action for every code."""


def error_spec(code: ErrorCode | str) -> ErrorSpec:
    """Return the defaults registered for ``code``.

    Raises ``ValueError`` when ``code`` is not a member of :class:`ErrorCode`.
    """
    return ERROR_SPECS[ErrorCode(code)]


def _json_safe(value: Any) -> Any:
    """Convert ``value`` into something strict JSON can carry.

    Non-finite floats become the strings ``"nan"``, ``"inf"`` or ``"-inf"`` so that an error
    about a non-finite value can still report it. Arrays and array scalars are converted
    through their ``tolist`` method; anything else unknown becomes its ``str``.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, Enum):
        return _json_safe(value.value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else repr(float(value))
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_json_safe(item) for item in sorted(value, key=str)]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _json_safe(tolist())
    return str(value)


class CortexNavError(Exception):
    """A failure with a code, an explanation, the affected object and a way forward.

    Parameters
    ----------
    code:
        A member of :class:`ErrorCode`, or its string value.
    message:
        Plain explanation of what happened, including the numbers that matter.
    affected:
        The object or field concerned, for example ``"fiducial_pair:F3"``.
    recoverable:
        Overrides the code's default from :data:`ERROR_SPECS`.
    action:
        Overrides the code's default suggested action.
    details:
        Optional machine-readable values. They are converted to JSON-safe types on entry.
    trace_id:
        Set by the API layer once the error is tied to a request.
    """

    def __init__(
        self,
        code: ErrorCode | str,
        message: str,
        affected: str,
        *,
        recoverable: bool | None = None,
        action: str | None = None,
        details: Mapping[str, Any] | None = None,
        trace_id: str | None = None,
    ) -> None:
        self.code: ErrorCode = ErrorCode(code)
        if not message or not message.strip():
            raise ValueError("CortexNavError needs a non-empty message.")
        if not affected or not affected.strip():
            raise ValueError("CortexNavError needs the affected object or field.")
        spec = ERROR_SPECS[self.code]
        self.message: str = message
        self.affected: str = affected
        self.recoverable: bool = spec.recoverable if recoverable is None else bool(recoverable)
        self.action: str = spec.action if action is None else action
        self.details: dict[str, Any] = {} if details is None else _json_safe(details)
        self.trace_id: str | None = trace_id
        super().__init__(self.code.value, message, affected)

    @property
    def http_status(self) -> int:
        """HTTP status the API returns for this error's code."""
        return ERROR_SPECS[self.code].http_status

    def to_dict(self) -> dict[str, Any]:
        """Return the wire form used by the API and the robot bridge.

        Keys: ``code``, ``message``, ``affected``, ``recoverable``, ``action``, ``details``
        and ``trace_id`` (``None`` until the API layer assigns one).
        """
        return {
            "code": self.code.value,
            "message": self.message,
            "affected": self.affected,
            "recoverable": self.recoverable,
            "action": self.action,
            "details": dict(self.details),
            "trace_id": self.trace_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CortexNavError:
        """Rebuild an error from :meth:`to_dict` output.

        ``code``, ``message`` and ``affected`` are required; the other keys fall back to the
        code's defaults. A payload that is not an error record raises
        ``CortexNavError(INVALID_INPUT)`` describing what is wrong with it.
        """
        if not isinstance(data, Mapping):
            raise cls(
                ErrorCode.INVALID_INPUT,
                f"An error record must be a mapping; got {type(data).__name__}.",
                "error_record",
            )
        missing = [key for key in ("code", "message", "affected") if key not in data]
        if missing:
            raise cls(
                ErrorCode.INVALID_INPUT,
                f"The error record lacks the required key(s) {', '.join(missing)}.",
                "error_record",
                details={"missing": missing},
            )
        try:
            code = ErrorCode(data["code"])
        except ValueError:
            raise cls(
                ErrorCode.INVALID_INPUT,
                f"The error record carries the unknown code {data['code']!r}.",
                "error_record.code",
                details={"code": str(data["code"])},
            ) from None
        details = data.get("details")
        if details is not None and not isinstance(details, Mapping):
            raise cls(
                ErrorCode.INVALID_INPUT,
                f"The error record's details must be a mapping; got {type(details).__name__}.",
                "error_record.details",
            )
        recoverable = data.get("recoverable")
        return cls(
            code,
            str(data["message"]),
            str(data["affected"]),
            recoverable=None if recoverable is None else bool(recoverable),
            action=None if data.get("action") is None else str(data["action"]),
            details=details,
            trace_id=None if data.get("trace_id") is None else str(data["trace_id"]),
        )

    def __reduce__(self) -> tuple[Any, tuple[dict[str, Any]]]:
        """Pickle through the wire form so the error survives a process boundary."""
        return (type(self).from_dict, (self.to_dict(),))

    def __str__(self) -> str:
        return f"[{self.code.value}] {self.message} (affected: {self.affected})"

    def __repr__(self) -> str:
        return (
            f"CortexNavError(code={self.code.value!r}, message={self.message!r}, "
            f"affected={self.affected!r}, recoverable={self.recoverable!r})"
        )
