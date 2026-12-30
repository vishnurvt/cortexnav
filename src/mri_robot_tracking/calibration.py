"""Camera and marker-board calibration: loading, validation and the frame chain.

A :class:`TrackingCalibration` is long-lived, versioned data: camera intrinsics and
distortion, the ArUco board's geometry, ``T_base_link_from_camera`` and
``T_marker_board_from_phantom``. It never holds a tracking sample, and a sample refers to it
only by id.

Frames
------
* ``camera``: OpenCV's optical frame. Origin at the optical centre, +x right, +y down, +z
  forward. The anatomical LPS/RAS flip is never applied to it.
* ``marker_board``: origin at the outer top-left corner of the first marker as the printed
  face is read; +x along the first row, +y down the columns, +z into the board, away from the
  viewer. Metres. Each marker's object points are its corners in the order top-left,
  top-right, bottom-right, bottom-left, the order in which ArUco reports image corners.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Final

import cv2
import numpy as np
from pydantic import ValidationError, model_validator
from typing_extensions import Self

from mri_robot_core.coordinates import Matrix
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.frames import FrameGraph, ResolvedTransform
from mri_robot_core.models import (
    FRAME_BASE_LINK,
    FRAME_CAMERA,
    FRAME_MARKER_BOARD,
    FRAME_PHANTOM,
    BoardCalibration,
    CameraCalibration,
    CoreModel,
    TrackingSample,
    Transform,
    TransformKind,
    TransformLifetime,
)

__all__ = [
    "TrackingCalibration",
    "aruco_dictionary",
    "base_link_from_phantom",
    "board_object_points",
    "board_size_m",
    "calibration_fingerprint",
    "calibration_from_dict",
    "camera_arrays",
    "project_points",
    "read_json",
    "undistort_pixels",
]

_FIELD_OF_VIEW_RANGE_DEG: Final = (10.0, 130.0)
_FOCAL_RATIO_RANGE: Final = (0.8, 1.25)
_PRINCIPAL_POINT_MAX_OFFSET: Final = 0.25
_DISTORTION_ROUND_TRIP_MAX_PX: Final = 0.02
_MARKER_LENGTH_RANGE_M: Final = (0.005, 0.5)
_SEPARATION_RATIO_RANGE: Final = (0.1, 2.0)
_MAX_CAMERA_DISTANCE_M: Final = 5.0
_MAX_BOARD_OFFSET_M: Final = 1.0


def aruco_dictionary(name: str) -> Any:
    """Return OpenCV's predefined ArUco dictionary called ``name``.

    Raises ``CortexNavError(CALIBRATION_INVALID)`` when OpenCV has no such dictionary.
    """
    identifier = getattr(cv2.aruco, name, None)
    if not isinstance(identifier, int):
        raise CortexNavError(
            ErrorCode.CALIBRATION_INVALID,
            f"OpenCV has no predefined ArUco dictionary called {name!r}.",
            "board_calibration.dictionary",
        )
    return cv2.aruco.getPredefinedDictionary(identifier)


def camera_arrays(camera: CameraCalibration) -> tuple[Matrix, Matrix]:
    """Return the 3x3 camera matrix (pixels) and the distortion vector as ``float64``."""
    return (
        np.array(camera.camera_matrix, dtype=np.float64),
        np.array(camera.distortion_coefficients, dtype=np.float64),
    )


def project_points(camera: CameraCalibration, points_camera_m: Matrix) -> Matrix:
    """Project ``(N, 3)`` points in the camera frame (metres) to ``(N, 2)`` pixels.

    Pixel centres are at integer coordinates. Lens distortion is applied.
    """
    K, distortion = camera_arrays(camera)
    points = np.ascontiguousarray(points_camera_m, dtype=np.float64).reshape(-1, 1, 3)
    pixels, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), K, distortion)
    return np.asarray(pixels, dtype=np.float64).reshape(-1, 2)


def undistort_pixels(camera: CameraCalibration, pixels: Matrix) -> Matrix:
    """Return normalised ray coordinates ``(x/z, y/z)`` for ``(N, 2)`` distorted pixels."""
    K, distortion = camera_arrays(camera)
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-12)
    source = np.ascontiguousarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
    rays = cv2.undistortPoints(source, K, distortion, criteria=criteria)
    return np.asarray(rays, dtype=np.float64).reshape(-1, 2)


def board_object_points(board: BoardCalibration) -> Matrix:
    """Return ``(N, 4, 3)`` marker corners in ``marker_board`` (metres), in board order.

    Marker ``n`` sits in column ``n % markers_x`` and row ``n // markers_x``. Its corners run
    top-left, top-right, bottom-right, bottom-left.
    """
    pitch = board.marker_length_m + board.marker_separation_m
    n = np.arange(board.markers_x * board.markers_y)
    origins = np.stack([(n % board.markers_x) * pitch, (n // board.markers_x) * pitch], axis=1)
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]) * board.marker_length_m
    corners = np.zeros((n.size, 4, 3))
    corners[:, :, :2] = origins[:, None, :] + square[None, :, :]
    return corners


def board_size_m(board: BoardCalibration) -> tuple[float, float]:
    """Return the width and height of the marker grid, without its white margin, in metres."""
    pitch = board.marker_length_m + board.marker_separation_m
    return (
        board.markers_x * pitch - board.marker_separation_m,
        board.markers_y * pitch - board.marker_separation_m,
    )


def _within(value: float, limits: tuple[float, float]) -> bool:
    return limits[0] <= value <= limits[1]


def _check_camera(camera: CameraCalibration) -> None:
    K, _ = camera_arrays(camera)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    width, height = camera.image_width_px, camera.image_height_px
    for axis, focal, size in (("horizontal", fx, width), ("vertical", fy, height)):
        field = math.degrees(2.0 * math.atan(size / (2.0 * focal)))
        if not _within(field, _FIELD_OF_VIEW_RANGE_DEG):
            raise ValueError(
                f"the {axis} field of view is {field:.1f} degrees, outside "
                f"{_FIELD_OF_VIEW_RANGE_DEG[0]:g} to {_FIELD_OF_VIEW_RANGE_DEG[1]:g}; the focal "
                f"length {focal:g} px does not fit the image size"
            )
    if not _within(fx / fy, _FOCAL_RATIO_RANGE):
        raise ValueError(f"fx / fy is {fx / fy:.3f}; the two focal lengths should be close")
    for axis, centre, size in (("x", cx, width), ("y", cy, height)):
        if abs(centre - 0.5 * size) > _PRINCIPAL_POINT_MAX_OFFSET * size:
            raise ValueError(
                f"the principal point's {axis} = {centre:g} px is more than "
                f"{_PRINCIPAL_POINT_MAX_OFFSET:.0%} of the image away from its centre"
            )
    u, v = np.meshgrid(np.linspace(0, width - 1, 17), np.linspace(0, height - 1, 13))
    pixels = np.stack([u.ravel(), v.ravel()], axis=1)
    rays = undistort_pixels(camera, pixels)
    if not np.isfinite(rays).all():
        raise ValueError("the distortion model cannot be inverted inside the image")
    back = project_points(camera, np.column_stack([rays, np.ones(len(rays))]))
    worst = float(np.max(np.linalg.norm(back - pixels, axis=1)))
    if not worst <= _DISTORTION_ROUND_TRIP_MAX_PX:
        raise ValueError(
            "the distortion model cannot be inverted inside the image; undistorting and "
            f"distorting a pixel again moves it by up to {worst:.3g} px"
        )


def _check_board(board: BoardCalibration) -> None:
    if not _within(board.marker_length_m, _MARKER_LENGTH_RANGE_M):
        raise ValueError(
            f"marker_length_m is {board.marker_length_m:g} m, outside "
            f"{_MARKER_LENGTH_RANGE_M[0]:g} to {_MARKER_LENGTH_RANGE_M[1]:g} m; check that it "
            "is in metres"
        )
    ratio = board.marker_separation_m / board.marker_length_m
    if not _within(ratio, _SEPARATION_RATIO_RANGE):
        raise ValueError(f"the marker separation is {ratio:.3g} marker lengths; check its unit")
    try:
        available = len(aruco_dictionary(board.dictionary).bytesList)
    except CortexNavError as exc:
        raise ValueError(exc.message) from exc
    unknown = [marker for marker in board.marker_ids if marker >= available]
    if unknown:
        raise ValueError(f"{board.dictionary} has {available} markers; it has no id {unknown[0]}")


class TrackingCalibration(CoreModel):
    """Everything the detector and the frame chain need to know in advance.

    ``T_base_link_from_camera`` and ``T_marker_board_from_phantom`` are versioned rigid
    transforms whose ids are the ones the camera and board calibrations refer to.
    """

    camera: CameraCalibration
    board: BoardCalibration
    T_base_link_from_camera: Transform
    T_marker_board_from_phantom: Transform

    @model_validator(mode="after")
    def _check(self) -> Self:
        for role, transform, parent, child, expected_id, limit in (
            (
                "T_base_link_from_camera",
                self.T_base_link_from_camera,
                FRAME_BASE_LINK,
                FRAME_CAMERA,
                self.camera.T_base_link_from_camera_id,
                _MAX_CAMERA_DISTANCE_M,
            ),
            (
                "T_marker_board_from_phantom",
                self.T_marker_board_from_phantom,
                FRAME_MARKER_BOARD,
                FRAME_PHANTOM,
                self.board.T_marker_board_from_phantom_id,
                _MAX_BOARD_OFFSET_M,
            ),
        ):
            if (transform.parent_frame, transform.child_frame) != (parent, child):
                raise ValueError(f"{role} holds {transform.name}")
            if (
                transform.kind is not TransformKind.RIGID
                or transform.lifetime is not TransformLifetime.VERSIONED
            ):
                raise ValueError(f"{role} must be a versioned rigid calibration")
            if not transform.valid:
                raise ValueError(f"{role} is marked invalid: {transform.invalid_reason}")
            if transform.id != expected_id:
                raise ValueError(
                    f"{role} has id {transform.id!r}, but the calibration refers to {expected_id!r}"
                )
            distance = float(np.linalg.norm(transform.as_array()[:3, 3]))
            if distance > limit:
                raise ValueError(
                    f"{role} has a translation of {distance:g} m, more than the {limit:g} m a "
                    "bench setup allows; check that it is in metres"
                )
        _check_camera(self.camera)
        _check_board(self.board)
        return self


def calibration_fingerprint(calibration: TrackingCalibration) -> str:
    """Return the SHA-256 of the calibration's canonical JSON form.

    The manifest stores this value beside the calibration. It catches an edit that leaves
    every number plausible, such as a marker length changed from 30 mm to 33 mm, which no
    single image could reveal because board size and distance trade off exactly.
    """
    text = json.dumps(calibration.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def calibration_from_dict(
    data: dict[str, Any], *, expected_sha256: str | None = None
) -> TrackingCalibration:
    """Validate a calibration record.

    Raises ``CortexNavError(CALIBRATION_INVALID)`` when a value is missing, malformed or
    implausible, or when the content does not match ``expected_sha256``.
    """
    try:
        calibration = TrackingCalibration.model_validate(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"]) or "calibration"
        raise CortexNavError(
            ErrorCode.CALIBRATION_INVALID,
            f"The tracking calibration failed validation at {where}: {first['msg']}.",
            f"calibration:{where}",
            details={"problems": exc.error_count()},
        ) from exc
    actual = calibration_fingerprint(calibration)
    if expected_sha256 is not None and actual != expected_sha256:
        raise CortexNavError(
            ErrorCode.CALIBRATION_INVALID,
            "The tracking calibration does not match its recorded checksum, so it was changed "
            "or damaged after it was made.",
            f"calibration:{calibration.camera.id}",
            details={"expected_sha256": expected_sha256, "actual_sha256": actual},
        )
    return calibration


def read_json(path: Path, *, what: str, code: ErrorCode) -> dict[str, Any]:
    """Read a JSON object from ``path``; failures raise ``CortexNavError(code)``."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CortexNavError(
            code, f"The {what} {path.name} cannot be read: {exc}.", f"file:{path.name}"
        ) from exc
    if not isinstance(data, dict):
        raise CortexNavError(
            code, f"The {what} {path.name} does not hold a JSON object.", f"file:{path.name}"
        )
    return data


def base_link_from_phantom(
    sample: TrackingSample, calibration: TrackingCalibration, *, filtered: bool = False
) -> ResolvedTransform:
    """Resolve ``T_base_link_from_phantom`` for one valid sample, with every link named.

    ``T_base_link_from_camera @ T_camera_from_marker_board @ T_marker_board_from_phantom``.
    The result keeps the sample's acquisition time; check its age with ``age_s``.

    Raises ``CortexNavError(FRAME_MISMATCH)`` when the sample was made with another
    calibration and ``CortexNavError(INVALID_TRANSFORM)`` or ``TRACKING_UNAVAILABLE`` when the
    sample is not valid.
    """
    expected = (calibration.camera.id, calibration.board.id)
    if (sample.camera_calibration_id, sample.board_calibration_id) != expected:
        raise CortexNavError(
            ErrorCode.FRAME_MISMATCH,
            f"Tracking sample {sample.sequence} was made with calibrations "
            f"{sample.camera_calibration_id!r} and {sample.board_calibration_id!r}, not "
            f"{expected[0]!r} and {expected[1]!r}.",
            f"tracking_sample:{sample.sequence}",
        )
    graph = FrameGraph(
        [
            calibration.T_base_link_from_camera,
            sample.pose(filtered=filtered),
            calibration.T_marker_board_from_phantom,
        ]
    )
    return graph.resolve(FRAME_BASE_LINK, FRAME_PHANTOM).require_valid()
