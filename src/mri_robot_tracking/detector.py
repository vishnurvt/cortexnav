"""ArUco board detection and board pose from one image.

The detector sees an image and a calibration and nothing else. It keeps no history: motion
consistency is judged by :class:`mri_robot_tracking.tracker.BoardTracker`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from mri_robot_core.coordinates import Matrix, make_rigid, transform_delta
from mri_robot_core.models import CoreModel, PositiveFloat, TrackingValidity
from mri_robot_tracking.calibration import (
    TrackingCalibration,
    aruco_dictionary,
    board_object_points,
    camera_arrays,
)
from mri_robot_tracking.corners import refine_quads

__all__ = [
    "BoardDetector",
    "BoardObservation",
    "DetectionPolicy",
    "PoseCandidate",
    "judge_candidates",
    "solve_planar_pose",
]

Image = NDArray[np.uint8]


class DetectionPolicy(CoreModel):
    """Thresholds a single frame must meet. Reasons for the values are in docs/tracking.md.

    * ``min_markers``: board markers that must be decoded; each gives four corners.
    * ``max_reprojection_error_px``: largest RMS distance between detected corners and the
      corners projected with the accepted pose.
    * ``min_ambiguity_ratio``: the second planar solution's RMS error must be at least this
      many times the first one's.
    * ``reprojection_noise_floor_px``: the first solution's error is raised to at least this
      value before taking the ratio, so a near-perfect fit cannot make a tiny gap look large.
      It is also the least corner noise assumed when predicting uncertainty.
    * ``max_orientation_std_rad``: largest predicted standard deviation of the orientation,
      about its worst-determined axis. Far away and seen head-on, the two planar solutions
      merge into one shallow minimum; there is then no second solution to compare with, but
      the tilt is still undetermined, and this limit catches it.
    * ``max_phantom_position_std_m``: largest predicted standard deviation of the phantom
      origin's position, which is where the pose is used.
    * ``distinct_pose_angle_rad``: two solutions closer than this are the same answer for our
      purposes and are not ambiguous.
    """

    min_markers: int = Field(default=4, ge=1)
    max_reprojection_error_px: PositiveFloat = 1.0
    min_ambiguity_ratio: float = Field(default=2.0, gt=1.0)
    reprojection_noise_floor_px: PositiveFloat = 0.1
    max_orientation_std_rad: PositiveFloat = math.radians(0.5)
    max_phantom_position_std_m: PositiveFloat = 0.0005
    distinct_pose_angle_rad: PositiveFloat = math.radians(1.0)


@dataclass(frozen=True)
class PoseCandidate:
    """One solution of the planar pose problem.

    ``T_camera_from_marker_board`` is in metres and ``rms_px`` is the RMS reprojection error.
    ``min_depth_m`` is the smallest camera-frame depth over the points used and the origin.
    ``covariance`` is the predicted 6x6 covariance of a small error of the pose along the
    camera's axes: rotation vector first (rad), then the position of the board's origin (m).
    """

    T_camera_from_marker_board: Matrix
    rms_px: float
    min_depth_m: float
    covariance: Matrix

    @property
    def orientation_std_rad(self) -> float:
        """Predicted standard deviation of the orientation about its worst axis."""
        if not np.isfinite(self.covariance).all():
            return math.inf
        return math.sqrt(max(float(np.linalg.eigvalsh(self.covariance[:3, :3])[-1]), 0.0))

    def position_std_m(self, point_board_m: Matrix) -> float:
        """Predicted standard deviation, in metres, of where a point fixed to the board is.

        ``point_board_m`` is in ``marker_board``. The orientation's uncertainty acts over the
        point's distance from the board. The value is the root of the summed variances along
        the three camera axes, that is, the predicted RMS length of the position error.
        """
        if not np.isfinite(self.covariance).all():
            return math.inf
        arm = self.T_camera_from_marker_board[:3, :3] @ np.asarray(point_board_m)
        lever = np.hstack([-_cross_matrix(arm), np.eye(3)])
        return math.sqrt(max(float(np.trace(lever @ self.covariance @ lever.T)), 0.0))


@dataclass(frozen=True)
class BoardObservation:
    """What one image says about the board.

    ``reason`` is ``VALID`` only when ``T_camera_from_marker_board`` passed every per-frame
    check. A rejected frame may still carry the pose it was rejected with, for inspection.
    ``ambiguity_ratio`` is infinite when there is only one distinct, physically possible
    solution. ``orientation_std_rad`` and ``phantom_position_std_m`` are the predicted
    spreads described on :class:`DetectionPolicy`.
    """

    reason: TrackingValidity
    detail: str = ""
    T_camera_from_marker_board: Matrix | None = None
    reprojection_error_px: float | None = None
    ambiguity_ratio: float | None = None
    orientation_std_rad: float | None = None
    phantom_position_std_m: float | None = None
    corners_px: dict[int, Matrix] = field(default_factory=dict)

    @property
    def visible_marker_count(self) -> int:
        """Number of the board's markers decoded in the image."""
        return len(self.corners_px)


def _cross_matrix(vector: Matrix) -> Matrix:
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _pose_covariance(
    points_camera_m: Matrix, origin_camera_m: Matrix, K: Matrix, distortion: Matrix, noise_px: float
) -> Matrix:
    """Propagate corner noise to the pose, to first order.

    ``noise_px`` is the standard deviation of each corner coordinate. The result is the 6x6
    covariance described on :class:`PoseCandidate`, infinite when the points do not fix the
    pose.
    """
    centre = points_camera_m.mean(axis=0)
    # Turning about the points' own centre at zero rotation makes the derivatives plain
    # angles about the camera axes and keeps the normal matrix well conditioned.
    offsets = np.ascontiguousarray(points_camera_m - centre).reshape(-1, 1, 3)
    _, jacobian = cv2.projectPoints(offsets, np.zeros(3), centre, K, distortion)
    J = np.asarray(jacobian[:, :6], dtype=np.float64)
    try:
        about_centre = noise_px**2 * np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        return np.full((6, 6), math.inf)
    shift = np.eye(6)
    shift[3:, :3] = -_cross_matrix(origin_camera_m - centre)
    covariance = shift @ about_centre @ shift.T
    if not np.isfinite(covariance).all() or (np.diag(covariance) < 0.0).any():
        return np.full((6, 6), math.inf)
    return np.asarray(covariance, dtype=np.float64)


def solve_planar_pose(
    object_points_m: Matrix,
    image_points_px: Matrix,
    K: Matrix,
    distortion: Matrix,
    *,
    noise_floor_px: float,
) -> list[PoseCandidate]:
    """Return both solutions of the planar pose problem, best first.

    ``object_points_m`` is ``(N, 3)`` with ``z = 0``; ``image_points_px`` is ``(N, 2)`` in the
    original distorted image. The two closed-form IPPE solutions are each refined to their
    own local minimum of the reprojection error. Solutions that are not finite are left out,
    so the list can be empty.

    Each solution's covariance uses the corner noise its own residuals show, corrected for
    the six fitted parameters, but never less than ``noise_floor_px`` RMS.
    """
    objects = np.ascontiguousarray(object_points_m, dtype=np.float64).reshape(-1, 1, 3)
    pixels = np.ascontiguousarray(image_points_px, dtype=np.float64).reshape(-1, 1, 2)
    try:
        _, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            objects, pixels, K, distortion, flags=cv2.SOLVEPNP_IPPE
        )
    except cv2.error:
        return []
    candidates: list[PoseCandidate] = []
    for rvec, tvec in zip(rvecs, tvecs, strict=True):
        if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
            continue
        try:
            rvec, tvec = cv2.solvePnPRefineLM(objects, pixels, K, distortion, rvec, tvec)
        except cv2.error:
            continue
        projected, _ = cv2.projectPoints(objects, rvec, tvec, K, distortion)
        squared = float(np.sum((projected - pixels) ** 2))
        rms = math.sqrt(squared / len(objects))
        if not (np.isfinite(rvec).all() and np.isfinite(tvec).all() and math.isfinite(rms)):
            continue
        rotation = np.asarray(cv2.Rodrigues(rvec)[0], dtype=np.float64)
        origin_depth = float(tvec.ravel()[2])
        in_camera = objects.reshape(-1, 3) @ rotation.T + tvec.ravel()
        min_depth = min(origin_depth, float(in_camera[:, 2].min()))
        covariance: Matrix = np.full((6, 6), math.inf)
        if min_depth > 0.0:
            # An RMS distance counts both coordinates of a corner; each has half its square.
            freedom = max(2 * len(objects) - 6, 1)
            noise = max(math.sqrt(squared / freedom), noise_floor_px / math.sqrt(2.0))
            origin = np.asarray(tvec, dtype=np.float64).ravel()
            covariance = _pose_covariance(in_camera, origin, K, distortion, noise)
        candidates.append(
            PoseCandidate(make_rigid(rotation, tvec.ravel()), rms, min_depth, covariance)
        )
    return sorted(candidates, key=lambda candidate: candidate.rms_px)


def judge_candidates(
    candidates: Sequence[PoseCandidate], policy: DetectionPolicy, phantom_in_board_m: Matrix
) -> BoardObservation:
    """Accept the best candidate, or say why no candidate can be trusted.

    Candidates behind the camera are physically impossible and are removed first. The rest
    must be clearly separated in reprojection error unless they are the same pose, and the
    best one's orientation must be well determined by the corners seen. Last, the position
    it predicts for ``phantom_in_board_m`` (the phantom origin in ``marker_board``, metres)
    must be certain enough to navigate by.
    """
    if not candidates:
        return BoardObservation(
            TrackingValidity.NON_FINITE_POSE, "The pose solver returned no finite solution."
        )
    in_front = sorted((c for c in candidates if c.min_depth_m > 0.0), key=lambda c: c.rms_px)
    if not in_front:
        return BoardObservation(
            TrackingValidity.BEHIND_CAMERA, "Every pose solution puts the board behind the camera."
        )
    best = in_front[0]
    floor = max(best.rms_px, policy.reprojection_noise_floor_px)
    orientation_std = best.orientation_std_rad
    phantom_std = best.position_std_m(phantom_in_board_m)
    ratio = math.inf
    for other in in_front[1:]:
        _, angle = transform_delta(
            best.T_camera_from_marker_board, other.T_camera_from_marker_board
        )
        if angle > policy.distinct_pose_angle_rad:
            ratio = min(ratio, other.rms_px / floor)
    reason, detail = TrackingValidity.VALID, ""
    if best.rms_px > policy.max_reprojection_error_px:
        reason = TrackingValidity.HIGH_REPROJECTION_ERROR
        detail = (
            f"The reprojection error is {best.rms_px:.2f} px; the limit is "
            f"{policy.max_reprojection_error_px:.2f} px."
        )
    elif ratio < policy.min_ambiguity_ratio:
        reason = TrackingValidity.AMBIGUOUS_POSE
        detail = (
            f"Two board poses fit the image almost equally well (error ratio {ratio:.2f}; at "
            f"least {policy.min_ambiguity_ratio:.2f} is needed)."
        )
    elif orientation_std > policy.max_orientation_std_rad:
        reason = TrackingValidity.AMBIGUOUS_POSE
        detail = (
            "The board's tilt is not determined by this view: its predicted standard deviation "
            f"is {math.degrees(orientation_std):.2f} degrees; the limit is "
            f"{math.degrees(policy.max_orientation_std_rad):.2f} degrees."
        )
    elif phantom_std > policy.max_phantom_position_std_m:
        reason = TrackingValidity.UNCERTAIN_POSE
        detail = (
            "This view does not fix the phantom's position well enough: its predicted standard "
            f"deviation is {phantom_std * 1e3:.2f} mm; the limit is "
            f"{policy.max_phantom_position_std_m * 1e3:.2f} mm."
        )
    return BoardObservation(
        reason,
        detail,
        T_camera_from_marker_board=best.T_camera_from_marker_board,
        reprojection_error_px=best.rms_px,
        ambiguity_ratio=ratio,
        orientation_std_rad=orientation_std,
        phantom_position_std_m=phantom_std,
    )


class BoardDetector:
    """Finds the calibrated board in an image and estimates ``T_camera_from_marker_board``."""

    def __init__(
        self, calibration: TrackingCalibration, policy: DetectionPolicy | None = None
    ) -> None:
        self.calibration = calibration
        self.policy = policy or DetectionPolicy()
        self._K, self._distortion = camera_arrays(calibration.camera)
        self._phantom_in_board_m = calibration.T_marker_board_from_phantom.as_array()[:3, 3]
        self._object_points = dict(
            zip(calibration.board.marker_ids, board_object_points(calibration.board), strict=True)
        )
        dictionary = aruco_dictionary(calibration.board.dictionary)
        modules = int(dictionary.markerSize) + 2
        self._patterns = {
            marker: np.asarray(
                cv2.aruco.generateImageMarker(dictionary, marker, modules), dtype=np.uint8
            )
            for marker in calibration.board.marker_ids
        }
        self._detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())

    def find_markers(self, image: Image) -> dict[int, Matrix]:
        """Return the board's decoded markers: id to ``(4, 2)`` refined corners in pixels.

        Markers that do not belong to the board are ignored. An id found twice cannot be
        trusted in either place and is left out, as is a marker whose sides cannot be
        measured. Corners run top-left, top-right, bottom-right, bottom-left on the marker.
        """
        gray = image
        if image.ndim == 3:
            gray = np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
        corners, ids, _ = self._detector.detectMarkers(gray)
        if ids is None:
            return {}
        found = [int(marker) for marker in np.ravel(ids)]
        quads = {
            marker: np.asarray(quad, dtype=np.float64).reshape(4, 2)
            for marker, quad in zip(found, corners, strict=True)
            if marker in self._object_points and found.count(marker) == 1
        }
        if not quads:
            return {}
        patterns = np.stack([self._patterns[marker] for marker in quads])
        refined, good = refine_quads(gray, np.stack(list(quads.values())), patterns)
        return {marker: quad for marker, quad, ok in zip(quads, refined, good, strict=True) if ok}

    def observe(self, image: Image) -> BoardObservation:
        """Detect the board in one image and judge the resulting pose."""
        camera = self.calibration.camera
        expected = (camera.image_height_px, camera.image_width_px)
        if image.dtype != np.uint8 or image.ndim not in (2, 3) or image.shape[:2] != expected:
            return BoardObservation(
                TrackingValidity.SOURCE_ERROR,
                f"The frame is {image.shape} {image.dtype}; the calibration is for an 8-bit "
                f"image of {expected[1]} x {expected[0]} px.",
            )
        markers = self.find_markers(image)
        if not markers:
            return BoardObservation(
                TrackingValidity.NO_DETECTION, "No marker of the board was found in the image."
            )
        if len(markers) < self.policy.min_markers:
            return BoardObservation(
                TrackingValidity.INSUFFICIENT_MARKERS,
                f"{len(markers)} board marker(s) visible; {self.policy.min_markers} are needed.",
                corners_px=markers,
            )
        objects = np.concatenate([self._object_points[marker] for marker in markers])
        pixels = np.concatenate(list(markers.values()))
        judged = judge_candidates(
            solve_planar_pose(
                objects,
                pixels,
                self._K,
                self._distortion,
                noise_floor_px=self.policy.reprojection_noise_floor_px,
            ),
            self.policy,
            self._phantom_in_board_m,
        )
        return BoardObservation(
            judged.reason,
            judged.detail,
            judged.T_camera_from_marker_board,
            judged.reprojection_error_px,
            judged.ambiguity_ratio,
            judged.orientation_std_rad,
            judged.phantom_position_std_m,
            markers,
        )
