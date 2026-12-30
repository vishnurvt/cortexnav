"""Typed models: validation rules, frame grammar, timestamps and JSON round trips."""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError

from mri_robot_core import clock
from mri_robot_core import models as m
from mri_robot_core.errors import CortexNavError, ErrorCode

UTC = "2026-03-01T12:00:00.250000Z"
LATER = "2026-03-01T12:00:03.500000Z"
SHA = "3f" + "a1" * 31
ROTATION = np.array([[1.0, -8.0, 4.0], [4.0, 4.0, 7.0], [-8.0, 1.0, 4.0]]) / 9.0
"""A proper rotation with rational entries: a quarter turn about ``(-1, 2, 2) / 3``."""

AFFINE_RAS_M = np.array(
    [
        [-0.0001, 0.0016, -0.0012, 0.0865],
        [-0.0004, -0.0008, -0.0021, -0.11225],
        [-0.0008, 0.0002, 0.0012, -0.04],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
AFFINE_LPS_MM = np.array(
    [
        [0.1, -1.6, 1.2, -86.5],
        [0.4, 0.8, 2.1, 112.25],
        [-0.8, 0.2, 1.2, -40.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def rigid(translation: tuple[float, float, float] = (0.12, -0.045, 0.3)) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = ROTATION
    matrix[:3, 3] = translation
    return matrix


def rejects(fragment: str) -> Any:
    """Expect a validation error whose text contains ``fragment``."""
    return pytest.raises(ValidationError, match=fragment)


# --------------------------------------------------------------------------------------
# Sample builders: one valid instance of every model
# --------------------------------------------------------------------------------------


def artifact(**changes: Any) -> m.ArtifactRef:
    fields: dict[str, Any] = {
        "id": "art-volume-1",
        "sha256": SHA,
        "relative_path": f"artifacts/3f/{SHA}.npy",
        "size_bytes": 4096,
        "media_type": "application/x-npy",
        "created_utc": UTC,
        "produced_by_job_id": "job-1",
    }
    return m.ArtifactRef(**{**fields, **changes})


def transform(**changes: Any) -> m.Transform:
    fields: dict[str, Any] = {
        "id": "reg-1",
        "parent_frame": "phantom",
        "child_frame": "image_reference",
        "matrix": rigid(),
        "version": 2,
        "source": "fiducial_registration",
        "timestamp_utc": UTC,
    }
    return m.Transform(**{**fields, **changes})


def affine_transform(**changes: Any) -> m.Transform:
    fields: dict[str, Any] = {
        "id": "vol_fixed.affine",
        "parent_frame": "image_reference",
        "child_frame": "voxel:vol_fixed",
        "kind": "affine",
        "matrix": AFFINE_RAS_M,
        "source": "image_geometry",
    }
    return m.Transform(**{**fields, **changes})


def transient_transform(**changes: Any) -> m.Transform:
    fields: dict[str, Any] = {
        "id": "tracking-41",
        "parent_frame": "camera",
        "child_frame": "marker_board",
        "matrix": rigid((0.02, -0.01, 0.7)),
        "source": "tracking",
        "lifetime": "transient",
        "timestamp_utc": UTC,
        "acquisition_monotonic_ns": 5_000_000_000,
    }
    return m.Transform(**{**fields, **changes})


def volume(**changes: Any) -> m.Volume:
    fields: dict[str, Any] = {
        "id": "vol_fixed",
        "revision": 1,
        "label": "T1-weighted phantom",
        "frame": "image_reference",
        "data_origin": "synthetic_phantom",
        "source_format": "dicom",
        "shape_ijk": (24, 128, 130),
        "dtype": "int16",
        "affine_ras_m_from_voxel": AFFINE_RAS_M,
        "original_convention": "LPS",
        "original_units": "mm",
        "original_affine_from_voxel": AFFINE_LPS_MM,
        "import_policy": m.ImportPolicy(settings={"slice_spacing_tolerance_mm": 0.01}),
        "import_decisions": (
            m.ImportDecision(
                topic="slice order",
                choice="sorted by position along the slice normal",
                reason="file names and instance numbers are not reliable",
                automatic=True,
            ),
        ),
        "content_hash": SHA,
        "artifact": artifact(),
        "metadata": {"rescale_slope": 1.0, "series_description": "synthetic T1"},
        "created_utc": UTC,
    }
    return m.Volume(**{**fields, **changes})


def point(**changes: Any) -> m.Point:
    fields: dict[str, Any] = {
        "id": "P1",
        "label": "Left marker",
        "frame": "image_reference",
        "position_m": (-0.058, -0.36625, 0.1),
        "source_volume_id": "vol_fixed",
        "source_markup_id": "vtkMRMLMarkupsFiducialNode1",
        "revision": 3,
    }
    return m.Point(**{**fields, **changes})


def fiducial(**changes: Any) -> m.Fiducial:
    fields: dict[str, Any] = {
        "id": "F1-image",
        "label": "Fiducial 1",
        "frame": "image_reference",
        "position_m": (0.0815, -0.19525, -0.008),
        "source_volume_id": "vol_fixed",
        "covariance_m2": np.diag([2.5e-7, 2.5e-7, 9.0e-7]),
        "provenance": "slicer_markup",
    }
    return m.Fiducial(**{**fields, **changes})


def fiducial_pair(**changes: Any) -> m.FiducialPair:
    fields: dict[str, Any] = {
        "id": "F1",
        "label": "Fiducial 1",
        "image_point": fiducial(),
        "phantom_point": fiducial(
            id="F1-phantom",
            frame="phantom",
            position_m=(0.031, -0.047, 0.052),
            source_volume_id=None,
            covariance_m2=None,
            provenance="phantom_design",
        ),
        "weight": 2.0,
        "measurement": {"placed_by": "operator", "repeat_count": 2},
    }
    return m.FiducialPair(**{**fields, **changes})


def target(**changes: Any) -> m.Target:
    fields: dict[str, Any] = {
        "id": "T1",
        "label": "Deep target",
        "frame": "image_reference",
        "position_m": (0.0815, -0.19525, -0.008),
        "source_volume_id": "vol_fixed",
        "revision": 4,
    }
    return m.Target(**{**fields, **changes})


def point_parameters(**changes: Any) -> m.PointRegistrationParameters:
    fields: dict[str, Any] = {
        "method": "ransac_weighted_refinement",
        "min_pairs": 4,
        "max_fre_m": 0.002,
        "ransac_threshold_m": 0.0015,
        "ransac_iterations": 500,
        "ransac_seed": 1234,
        "bootstrap_samples": 200,
        "bootstrap_seed": 99,
        "additional": {"min_singular_value_ratio": 0.05},
    }
    return m.PointRegistrationParameters(**{**fields, **changes})


def residual(**changes: Any) -> m.FiducialResidual:
    fields: dict[str, Any] = {
        "pair_id": "F1",
        "residual_vector_m": (0.0003, -0.0004, 0.0012),
        "residual_m": 0.0013,
        "used_in_fit": True,
        "inlier": True,
    }
    return m.FiducialResidual(**{**fields, **changes})


def bootstrap_target(**changes: Any) -> m.BootstrapTargetSummary:
    fields: dict[str, Any] = {
        "target_id": "T1",
        "frame": "phantom",
        "mean_position_m": (0.01, 0.02, -0.03),
        "covariance_m2": [[4e-8, 1e-8, 0.0], [1e-8, 9e-8, 0.0], [0.0, 0.0, 1e-8]],
        "rms_radius_m": 0.00037,
        "p95_radius_m": 0.0007,
    }
    return m.BootstrapTargetSummary(**{**fields, **changes})


def bootstrap(**changes: Any) -> m.BootstrapSummary:
    fields: dict[str, Any] = {
        "method": "pair resampling with replacement",
        "seed": 99,
        "samples_requested": 200,
        "samples_used": 197,
        "targets": (bootstrap_target(),),
    }
    return m.BootstrapSummary(**{**fields, **changes})


def point_result(**changes: Any) -> m.PointRegistrationResult:
    fields: dict[str, Any] = {
        "id": "preg-1",
        "version": 2,
        "status": "valid",
        "image_frame": "image_reference",
        "input_revisions": {"fiducials": 7, "volume:vol_fixed": 1},
        "parameters": point_parameters(),
        "T_phantom_from_image_id": "reg-1",
        "residuals": (residual(), residual(pair_id="F2", inlier=False, used_in_fit=False)),
        "inlier_ids": ("F1",),
        "outlier_ids": ("F2",),
        "fre_rms_m": 0.0013,
        "diagnostics": {"singular_values_m": [0.08, 0.06, 0.04]},
        "bootstrap": bootstrap(),
        "job_id": "job-2",
        "created_utc": UTC,
    }
    return m.PointRegistrationResult(**{**fields, **changes})


def image_parameters(**changes: Any) -> m.ImageRegistrationParameters:
    fields: dict[str, Any] = {
        "metric": "mattes_mutual_information",
        "interpolator": "linear",
        "optimizer": "regular_step_gradient_descent",
        "shrink_factors": (4, 2, 1),
        "smoothing_sigmas_m": (0.002, 0.001, 0.0),
        "sampling_fraction": 0.2,
        "seed": 7,
        "max_iterations": 200,
        "additional": {"histogram_bins": 50},
    }
    return m.ImageRegistrationParameters(**{**fields, **changes})


def image_result(**changes: Any) -> m.ImageRegistrationResult:
    fields: dict[str, Any] = {
        "id": "ireg-1",
        "status": "valid",
        "fixed_volume_id": "vol_fixed",
        "moving_volume_id": "vol_moving",
        "input_revisions": {"volume:vol_fixed": 1, "volume:vol_moving": 1},
        "parameters": image_parameters(),
        "T_image_moving_from_image_reference_id": "ireg-1.moving-from-reference",
        "T_image_reference_from_image_moving_id": "ireg-1.reference-from-moving",
        "iterations": 2,
        "final_metric": -0.71,
        "stop_reason": "step size below minimum",
        "metric_trace": (
            m.MetricTracePoint(level=0, iteration=0, metric=-0.42),
            m.MetricTracePoint(level=0, iteration=1, metric=-0.71),
        ),
        "diagnostics": {"capture_range_note": "within the declared range"},
        "artifact_ids": {"resampled_volume": "art-volume-2"},
        "job_id": "job-3",
        "created_utc": UTC,
    }
    return m.ImageRegistrationResult(**{**fields, **changes})


def camera_calibration(**changes: Any) -> m.CameraCalibration:
    fields: dict[str, Any] = {
        "id": "camera-cal-1",
        "image_width_px": 1280,
        "image_height_px": 960,
        "camera_matrix": [[1100.0, 0.0, 641.5], [0.0, 1098.0, 478.25], [0.0, 0.0, 1.0]],
        "distortion_coefficients": (-0.12, 0.05, 0.0005, -0.0003, 0.0),
        "T_base_link_from_camera_id": "camera-extrinsic",
        "source": "fixture manifest",
        "created_utc": UTC,
    }
    return m.CameraCalibration(**{**fields, **changes})


def board_calibration(**changes: Any) -> m.BoardCalibration:
    fields: dict[str, Any] = {
        "id": "board-cal-1",
        "dictionary": "DICT_5X5_100",
        "markers_x": 3,
        "markers_y": 2,
        "marker_length_m": 0.03,
        "marker_separation_m": 0.006,
        "marker_ids": (10, 11, 12, 13, 14, 15),
        "T_marker_board_from_phantom_id": "board-on-phantom",
        "source": "fixture manifest",
        "created_utc": UTC,
    }
    return m.BoardCalibration(**{**fields, **changes})


def tracking_sample(**changes: Any) -> m.TrackingSample:
    fields: dict[str, Any] = {
        "sequence": 41,
        "source_frame_index": 41,
        "acquisition_utc": UTC,
        "acquisition_monotonic_ns": 5_000_000_000,
        "processing_utc": UTC,
        "processing_monotonic_ns": 5_012_000_000,
        "camera_calibration_id": "camera-cal-1",
        "board_calibration_id": "board-cal-1",
        "T_camera_from_marker_board_raw": rigid((0.02, -0.01, 0.7)),
        "T_camera_from_marker_board_filtered": rigid((0.0201, -0.0101, 0.7002)),
        "valid": True,
        "validity_reason": "valid",
        "quality": 0.93,
        "reprojection_error_px": 0.41,
        "visible_marker_count": 6,
    }
    return m.TrackingSample(**{**fields, **changes})


def approach_parts() -> dict[str, Any]:
    """A consistent approach pose in ``base_link``, built from first principles."""
    target_position = np.array([0.45, 0.02, 0.13])
    direction = np.array([2.0, -1.0, 2.0]) / 3.0
    surface = target_position + 0.06 * direction
    tip = surface + 0.05 * direction
    z_axis = -direction
    x_axis = np.cross([0.0, 0.0, 1.0], z_axis)
    x_axis /= np.linalg.norm(x_axis)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = (
        x_axis,
        np.cross(z_axis, x_axis),
        z_axis,
        tip,
    )
    return {
        "frame": "base_link",
        "target_id": "T1",
        "target_revision": 4,
        "target_position_m": target_position,
        "approach_direction": direction,
        "surface_point_m": surface,
        "standoff_m": 0.05,
        "tcp_pose": m.Transform(
            id="approach-T1",
            parent_frame="base_link",
            child_frame="pointer_tip",
            matrix=pose,
            source="navigation_geometry",
        ),
        "pointing_ray": m.Ray(frame="base_link", origin_m=tip, direction=z_axis),
    }


def approach_pose(**changes: Any) -> m.ApproachPose:
    return m.ApproachPose(**{**approach_parts(), **changes})


def joint_state(**changes: Any) -> m.RobotJointState:
    fields: dict[str, Any] = {
        "joint_names": (
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        ),
        "positions_rad": (0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0),
    }
    return m.RobotJointState(**{**fields, **changes})


def plan_snapshot(**changes: Any) -> m.PlanSnapshot:
    fields: dict[str, Any] = {
        "target_id": "T1",
        "target_revision": 4,
        "target_frame": "image_reference",
        "volume_id": "vol_fixed",
        "volume_revision": 1,
        "point_registration_id": "preg-1",
        "point_registration_version": 2,
        "camera_calibration_id": "camera-cal-1",
        "camera_calibration_version": 1,
        "board_calibration_id": "board-cal-1",
        "board_calibration_version": 1,
        "tool_calibration_id": "pointer-tool",
        "tool_calibration_version": 1,
        "scene_revision": 5,
        "robot_start_state": joint_state(),
        "T_base_link_from_phantom": rigid((0.45, 0.0, 0.105)),
        "tracking_sequence": 41,
        "tracking_acquisition_utc": UTC,
        "captured_utc": UTC,
    }
    return m.PlanSnapshot(**{**fields, **changes})


def robot_plan(**changes: Any) -> m.RobotPlan:
    fields: dict[str, Any] = {
        "id": "plan-1",
        "state": "READY",
        "approach_pose": approach_pose(),
        "snapshot": plan_snapshot(),
        "validity_policy": m.PlanValidityPolicy(),
        "trajectory_artifact_id": "art-trajectory-1",
        "bridge_plan_id": "bridge-plan-17",
        "planning_outcome": "SUCCESS",
        "planning_time_s": 0.184,
        "job_id": "job-4",
        "created_utc": UTC,
        "updated_utc": LATER,
    }
    return m.RobotPlan(**{**fields, **changes})


def error_info(**changes: Any) -> m.ErrorInfo:
    fields: dict[str, Any] = {
        "code": "REGISTRATION_QUALITY_FAILED",
        "message": "The fiducial registration error is 4.1 mm; the limit is 2 mm.",
        "affected": "registration:preg-1",
        "recoverable": True,
        "action": "Inspect the residuals and register again.",
        "details": {"fre_rms_m": 0.0041, "limit_m": 0.002},
        "trace_id": "trace-11",
    }
    return m.ErrorInfo(**{**fields, **changes})


def job(**changes: Any) -> m.Job:
    fields: dict[str, Any] = {
        "id": "job-2",
        "project_id": "project-1",
        "kind": "point_registration",
        "state": "SUCCEEDED",
        "progress": 1.0,
        "progress_message": "done",
        "input_revisions": {"fiducials": 7},
        "parameters": {"method": "ransac_weighted_refinement", "seed": 1234},
        "output_ids": {"registration": "preg-1"},
        "artifact_ids": ("art-report-1",),
        "created_utc": UTC,
        "started_utc": UTC,
        "updated_utc": LATER,
        "finished_utc": LATER,
        "trace_id": "trace-10",
    }
    return m.Job(**{**fields, **changes})


def event(**changes: Any) -> m.Event:
    fields: dict[str, Any] = {
        "sequence": 18,
        "timestamp_utc": UTC,
        "project_id": "project-1",
        "job_id": "job-2",
        "type": "job.state_changed",
        "payload": {"state": "SUCCEEDED", "artifact_ids": ["art-report-1"]},
        "trace_id": "trace-10",
    }
    return m.Event(**{**fields, **changes})


SAMPLES: dict[str, Callable[[], m.CoreModel]] = {
    "ArtifactRef": artifact,
    "ErrorInfo": error_info,
    "Transform": transform,
    "Transform (affine)": affine_transform,
    "Transform (transient)": transient_transform,
    "Transform (invalid)": lambda: transform(valid=False, invalid_reason="superseded by an edit"),
    "ImportPolicy": lambda: m.ImportPolicy(affine_selection="qform", unit_override="mm"),
    "ImportDecision": lambda: volume().import_decisions[0],
    "Volume": volume,
    "Volume (moving)": lambda: volume(id="vol_moving", frame="image_moving:vol_moving"),
    "Point": point,
    "Fiducial": fiducial,
    "FiducialPair": fiducial_pair,
    "Target": target,
    "PointRegistrationParameters": point_parameters,
    "FiducialResidual": residual,
    "BootstrapTargetSummary": bootstrap_target,
    "BootstrapSummary": bootstrap,
    "PointRegistrationResult": point_result,
    "ImageRegistrationParameters": image_parameters,
    "MetricTracePoint": lambda: m.MetricTracePoint(level=1, iteration=12, metric=-0.5),
    "ImageRegistrationResult": image_result,
    "CameraCalibration": camera_calibration,
    "BoardCalibration": board_calibration,
    "TrackingSample": tracking_sample,
    "TrackingSample (invalid)": lambda: tracking_sample(
        valid=False,
        validity_reason="no_detection",
        T_camera_from_marker_board_raw=None,
        T_camera_from_marker_board_filtered=None,
        reprojection_error_px=None,
        visible_marker_count=0,
        quality=0.0,
    ),
    "Ray": lambda: approach_parts()["pointing_ray"],
    "ApproachPose": approach_pose,
    "RobotJointState": joint_state,
    "PlanValidityPolicy": m.PlanValidityPolicy,
    "PlanSnapshot": plan_snapshot,
    "RobotPlan": robot_plan,
    "Job": job,
    "Event": event,
}


# --------------------------------------------------------------------------------------
# Every model: round trip, immutability, no unknown fields
# --------------------------------------------------------------------------------------


class TestEveryModel:
    def test_every_model_has_a_sample(self) -> None:
        defined = {
            name
            for name, item in vars(m).items()
            if inspect.isclass(item) and issubclass(item, m.CoreModel) and item is not m.CoreModel
        }
        sampled = {type(build()).__name__ for build in SAMPLES.values()}
        assert defined == sampled

    @pytest.mark.parametrize("name", list(SAMPLES))
    def test_json_round_trip_is_exact(self, name: str) -> None:
        original = SAMPLES[name]()
        text = original.model_dump_json()
        rebuilt = type(original).model_validate_json(text)
        assert rebuilt == original
        assert rebuilt.model_dump_json() == text

    @pytest.mark.parametrize("name", list(SAMPLES))
    def test_json_is_strict_and_reloadable_through_the_standard_library(self, name: str) -> None:
        original = SAMPLES[name]()

        def refuse(constant: str) -> None:
            raise AssertionError(f"non-finite JSON constant {constant}")

        data = json.loads(original.model_dump_json(), parse_constant=refuse)
        assert type(original).model_validate(data) == original
        assert json.loads(json.dumps(original.model_dump(mode="json"), allow_nan=False)) == data

    @pytest.mark.parametrize("name", list(SAMPLES))
    def test_python_dump_round_trip(self, name: str) -> None:
        original = SAMPLES[name]()
        assert type(original).model_validate(original.model_dump()) == original
        assert original.updated() == original

    @pytest.mark.parametrize("name", list(SAMPLES))
    def test_models_are_frozen(self, name: str) -> None:
        original = SAMPLES[name]()
        field = next(iter(type(original).model_fields))
        with rejects("frozen"):
            setattr(original, field, getattr(original, field))

    @pytest.mark.parametrize("name", list(SAMPLES))
    def test_unknown_fields_are_refused(self, name: str) -> None:
        original = SAMPLES[name]()
        data = original.model_dump()
        data["unexpected_field"] = 1
        with rejects("unexpected_field"):
            type(original).model_validate(data)

    def test_updated_revalidates_where_model_copy_does_not(self) -> None:
        original = transform()
        scaled = (1000.0 * rigid()).tolist()
        assert original.model_copy(update={"matrix": scaled}).matrix[3][3] == 1000.0
        with rejects("bottom row"):
            original.updated(matrix=scaled)
        assert original.updated(version=9).version == 9
        assert original.version == 2


# --------------------------------------------------------------------------------------
# Frame identifiers
# --------------------------------------------------------------------------------------


class TestFrames:
    def test_the_eight_physical_frames(self) -> None:
        assert (
            frozenset(
                {
                    "image_reference",
                    "phantom",
                    "camera",
                    "marker_board",
                    "base_link",
                    "tool0",
                    "pointer_tip",
                }
            )
            == m.FIXED_FRAMES
        )
        for frame in m.FIXED_FRAMES:
            assert m.is_physical_frame(frame)
            assert m.validate_frame_id(frame) == frame
        assert m.is_physical_frame("image_moving:vol_2")
        assert (m.FRAME_BASE_LINK, m.FRAME_TOOL0, m.FRAME_POINTER_TIP) == (
            "base_link",
            "tool0",
            "pointer_tip",
        )

    def test_moving_and_voxel_frame_builders(self) -> None:
        assert m.image_moving_frame("vol_2") == "image_moving:vol_2"
        assert m.voxel_frame("vol_2") == "voxel:vol_2"
        assert m.image_moving_frame("T2.flair-01") == "image_moving:T2.flair-01"
        assert m.is_voxel_frame("voxel:vol_2")
        assert not m.is_physical_frame("voxel:vol_2")
        assert m.validate_frame_id("voxel:vol_2") == "voxel:vol_2"

    @pytest.mark.parametrize(
        "bad", ["", " ", "a b", "a:b", "-leading", ".leading", "a/b", "vol\n", "é", "x" * 65]
    )
    def test_volume_id_grammar(self, bad: str) -> None:
        with pytest.raises(ValueError, match="not valid"):
            m.image_moving_frame(bad)
        with pytest.raises(ValueError, match="not valid"):
            m.voxel_frame(bad)
        assert not m.is_physical_frame(f"image_moving:{bad}")
        assert not m.is_voxel_frame(f"voxel:{bad}")

    def test_longest_volume_id(self) -> None:
        assert m.image_moving_frame("x" * 64).endswith("x" * 64)

    @pytest.mark.parametrize(
        "bad",
        [
            "Phantom",
            "world",
            "base_link ",
            " base_link",
            "image_moving",
            "image_moving:",
            "image_moving:a:b",
            "image_reference:1",
            "voxel",
            "voxel:",
            "tool_0",
            "",
        ],
    )
    def test_unknown_frames_are_refused(self, bad: str) -> None:
        with pytest.raises(ValueError, match="unknown frame"):
            m.validate_frame_id(bad)
        with rejects("not a physical frame"):
            point(frame=bad)

    def test_image_frames_and_volume_ids(self) -> None:
        assert m.is_image_frame("image_reference")
        assert m.is_image_frame("image_moving:v2")
        assert not m.is_image_frame("phantom")
        assert not m.is_image_frame("voxel:v2")
        assert m.frame_volume_id("image_moving:v2") == "v2"
        assert m.frame_volume_id("voxel:v2") == "v2"
        assert m.frame_volume_id("image_reference") is None
        assert m.frame_volume_id("phantom") is None

    def test_transform_name(self) -> None:
        assert m.transform_name("phantom", "image_reference") == "T_phantom_from_image_reference"

    def test_frame_field_types(self) -> None:
        any_frame = TypeAdapter(m.FrameId)
        physical = TypeAdapter(m.PhysicalFrameId)
        voxel = TypeAdapter(m.VoxelFrameId)
        assert any_frame.validate_python("voxel:vol_2") == "voxel:vol_2"
        assert any_frame.validate_python("tool0") == "tool0"
        assert physical.validate_python("image_moving:vol_2") == "image_moving:vol_2"
        assert voxel.validate_python("voxel:vol_2") == "voxel:vol_2"
        with rejects("not a voxel index space"):
            voxel.validate_python("image_reference")
        with rejects("not a physical frame"):
            physical.validate_python("voxel:vol_2")
        with rejects("unknown frame"):
            any_frame.validate_python("world")

    def test_frame_predicates_tolerate_non_strings(self) -> None:
        for predicate in (m.is_physical_frame, m.is_voxel_frame, m.is_image_frame):
            assert not predicate(None)  # type: ignore[arg-type]
            assert not predicate(7)  # type: ignore[arg-type]
        assert m.frame_volume_id(None) is None  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------
# Timestamps
# --------------------------------------------------------------------------------------


class TestTimestamps:
    def test_format_and_parse_are_inverse(self) -> None:
        moment = datetime(2026, 3, 1, 12, 0, 0, 250000, tzinfo=timezone.utc)
        assert m.format_utc(moment) == UTC
        assert m.parse_utc(UTC) == moment

    def test_other_zones_are_converted_to_utc(self) -> None:
        local = datetime(2026, 3, 1, 14, 0, 0, tzinfo=timezone(timedelta(hours=2)))
        assert m.format_utc(local) == "2026-03-01T12:00:00.000000Z"

    def test_naive_datetime_is_refused(self) -> None:
        with pytest.raises(ValueError, match="timezone-aware"):
            m.format_utc(datetime(2026, 3, 1, 12, 0, 0))

    @pytest.mark.parametrize(
        ("text", "normalised"),
        [
            ("2026-03-01T12:00:00Z", "2026-03-01T12:00:00.000000Z"),
            ("2026-03-01T12:00:00.5Z", "2026-03-01T12:00:00.500000Z"),
            ("2026-03-01T12:00:00.123456Z", "2026-03-01T12:00:00.123456Z"),
        ],
    )
    def test_field_normalises_to_microseconds(self, text: str, normalised: str) -> None:
        assert event(timestamp_utc=text).timestamp_utc == normalised

    @pytest.mark.parametrize(
        "bad",
        [
            "2026-03-01T12:00:00",
            "2026-03-01T12:00:00+00:00",
            "2026-03-01T14:00:00+02:00",
            "2026-03-01 12:00:00Z",
            "2026-02-30T12:00:00Z",
            "2026-03-01T25:00:00Z",
            "2026-03-01T12:00:00.1234567Z",
            "yesterday",
            "",
        ],
    )
    def test_field_refuses_other_forms(self, bad: str) -> None:
        with pytest.raises(ValidationError):
            event(timestamp_utc=bad)
        with pytest.raises(
            ValueError, match=r"UTC ISO-8601|does not match|out of range|unconverted"
        ):
            m.parse_utc(bad)

    def test_millisecond_form_is_accepted(self) -> None:
        # The form written by the shared clock helper: three fractional digits.
        assert event(timestamp_utc="2026-03-01T12:00:00.250Z").timestamp_utc == UTC
        assert m.parse_utc("2026-03-01T12:00:00.250Z") == m.parse_utc(UTC)

    def test_shared_clock_output_is_a_valid_timestamp_and_reading(self) -> None:
        stamped = transient_transform(
            timestamp_utc=clock.utc_now_iso(), acquisition_monotonic_ns=clock.monotonic_ns()
        )
        assert m.parse_utc(stamped.timestamp_utc).tzinfo == timezone.utc
        assert stamped.acquisition_monotonic_ns > 0


# --------------------------------------------------------------------------------------
# Transform
# --------------------------------------------------------------------------------------


class TestTransform:
    def test_matches_the_published_record_shape(self) -> None:
        record = {
            "parent_frame": "phantom",
            "child_frame": "image_reference",
            "convention": "column_vector_T_parent_from_child",
            "translation_unit": "m",
            "kind": "rigid",
            "matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            "version": 1,
            "source": "fiducial_registration",
        }
        built = m.Transform.model_validate({"id": "example", **record})
        dumped = built.model_dump(mode="json")
        for key, value in record.items():
            assert dumped[key] == value
        assert built.name == "T_phantom_from_image_reference"

    def test_convention_and_unit_are_fixed(self) -> None:
        assert (
            transform().convention == m.TRANSFORM_CONVENTION == "column_vector_T_parent_from_child"
        )
        assert transform().translation_unit == "m"
        with rejects("convention"):
            transform(convention="row_vector")
        with rejects("translation_unit"):
            transform(translation_unit="mm")

    def test_array_access(self) -> None:
        built = transform()
        array = built.as_array()
        assert array.dtype == np.float64
        assert array.shape == (4, 4)
        assert np.array_equal(array, rigid())
        array[0, 3] = 9.0
        assert built.matrix[0][3] == 0.12

    def test_from_array(self) -> None:
        built = m.Transform.from_array(
            rigid(),
            id="cal-1",
            parent_frame="base_link",
            child_frame="camera",
            source="camera_calibration",
            calibration_id="camera-cal-1",
            version=3,
        )
        assert built.name == "T_base_link_from_camera"
        assert built.kind is m.TransformKind.RIGID
        assert built.lifetime is m.TransformLifetime.VERSIONED
        assert (built.calibration_id, built.version) == ("camera-cal-1", 3)
        assert np.array_equal(built.as_array(), rigid())

    @pytest.mark.parametrize(
        ("matrix", "fragment"),
        [
            (1000.0 * rigid(), "bottom row"),
            (np.diag([1000.0, 1000.0, 1000.0, 1.0]), "scale"),
            (np.diag([0.0009, 0.0018, 0.0027, 1.0]), "scale"),
            (np.diag([-1.0, 1.0, 1.0, 1.0]), "reflection"),
            (np.array([[1, 0.2, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]]), "shear"),
        ],
    )
    def test_rigid_matrix_is_validated(self, matrix: np.ndarray, fragment: str) -> None:
        with rejects(fragment):
            transform(matrix=matrix)

    @pytest.mark.parametrize("shape", [(3, 3), (3, 4), (4, 3), (4, 5), (5, 4), (16,)])
    def test_matrix_shape_is_validated(self, shape: tuple[int, ...]) -> None:
        with pytest.raises(ValidationError) as caught:
            transform(matrix=np.zeros(shape))
        assert all(error["loc"][0] == "matrix" for error in caught.value.errors())

    @pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
    def test_non_finite_matrix_entry(self, bad: float) -> None:
        matrix = rigid()
        matrix[1, 3] = bad
        with rejects("finite"):
            transform(matrix=matrix)

    def test_numbers_are_not_coerced_from_strings(self) -> None:
        rows = rigid().tolist()
        rows[0][3] = "0.12"
        with rejects("valid number"):
            transform(matrix=rows)
        with pytest.raises(ValidationError):
            transform(version=True)
        with pytest.raises(ValidationError):
            transform(version=0)

    def test_frames_must_differ_and_exist(self) -> None:
        with rejects("two different frames"):
            transform(child_frame="phantom")
        with rejects("unknown frame"):
            transform(parent_frame="patient")

    def test_rigid_transform_cannot_touch_a_voxel_space(self) -> None:
        with rejects("rigid transform connects physical frames"):
            transform(parent_frame="image_reference", child_frame="voxel:vol_fixed")

    def test_affine_frames(self) -> None:
        built = affine_transform()
        assert built.name == "T_image_reference_from_voxel:vol_fixed"
        affine_transform(parent_frame="image_moving:vol_fixed")
        with rejects("child_frame must be voxel"):
            affine_transform(child_frame="phantom", parent_frame="image_reference")
        with rejects("must have parent_frame"):
            affine_transform(parent_frame="image_moving:another_volume")
        with rejects("must have parent_frame"):
            affine_transform(parent_frame="phantom")
        with rejects("not invertible"):
            affine_transform(matrix=np.diag([0.001, 0.001, 0.0, 1.0]))

    def test_inverse_swaps_frames_and_inverts(self) -> None:
        built = transform()
        inverse = built.inverse()
        assert (inverse.parent_frame, inverse.child_frame) == ("image_reference", "phantom")
        assert inverse.name == "T_image_reference_from_phantom"
        assert inverse.id == "reg-1.inv"
        assert np.allclose(inverse.as_array(), np.linalg.inv(rigid()), rtol=0, atol=1e-15)
        assert (inverse.version, inverse.source, inverse.timestamp_utc) == (2, built.source, UTC)
        assert built.inverse(id="reg-1-back").id == "reg-1-back"
        assert np.allclose(inverse.inverse().as_array(), rigid(), rtol=0, atol=1e-15)

    def test_inverse_maps_points_back(self) -> None:
        built = transform()
        point_image = np.array([0.0815, -0.19525, -0.008])
        point_phantom = ROTATION @ point_image + np.array([0.12, -0.045, 0.3])
        back = built.inverse().as_array() @ np.append(point_phantom, 1.0)
        assert np.allclose(back[:3], point_image, rtol=0, atol=1e-15)

    def test_inverse_keeps_validity_and_lifetime(self) -> None:
        sample = transient_transform(valid=False, invalid_reason="pose ambiguous").inverse()
        assert sample.lifetime is m.TransformLifetime.TRANSIENT
        assert sample.acquisition_monotonic_ns == 5_000_000_000
        assert (sample.valid, sample.invalid_reason) == (False, "pose ambiguous")

    def test_affine_has_no_stored_inverse(self) -> None:
        with pytest.raises(CortexNavError) as caught:
            affine_transform().inverse()
        assert caught.value.code is ErrorCode.INVALID_TRANSFORM
        assert "image-from-voxel" in caught.value.message

    def test_validity_needs_a_reason(self) -> None:
        with rejects("must state its invalid_reason"):
            transform(valid=False)
        with rejects("must state its invalid_reason"):
            transform(valid=False, invalid_reason="  ")
        with rejects("invalid_reason must be empty"):
            transform(valid=True, invalid_reason="stale")
        marked = transform().invalidated("fiducial F3 was edited")
        assert (marked.valid, marked.invalid_reason) == (False, "fiducial F3 was edited")
        assert transform().valid

    def test_lifetimes_are_kept_apart(self) -> None:
        with rejects("transient transform needs acquisition_monotonic_ns"):
            transient_transform(acquisition_monotonic_ns=None)
        with rejects("transient transform needs acquisition_monotonic_ns"):
            transient_transform(timestamp_utc=None)
        with rejects("not a calibration"):
            transient_transform(calibration_id="camera-cal-1")
        with rejects("must not carry a monotonic clock"):
            transform(acquisition_monotonic_ns=5)
        with rejects("transient transform must be rigid"):
            affine_transform(lifetime="transient", timestamp_utc=UTC, acquisition_monotonic_ns=5)

    def test_identifier_grammar(self) -> None:
        for bad in ("", "has space", "colon:inside", "-dash-first", "x" * 129):
            with pytest.raises(ValidationError):
                transform(id=bad)
        assert transform(id="x" * 128).id == "x" * 128


# --------------------------------------------------------------------------------------
# Volume
# --------------------------------------------------------------------------------------


class TestVolume:
    def test_derived_geometry(self) -> None:
        built = volume()
        assert built.voxel_frame == "voxel:vol_fixed"
        assert built.spacing_m == pytest.approx((0.0009, 0.0018, 0.0027), rel=1e-13)
        assert np.array_equal(built.affine_array(), AFFINE_RAS_M)

    def test_affine_as_a_transform(self) -> None:
        built = volume(revision=3).affine_transform()
        assert built.kind is m.TransformKind.AFFINE
        assert (built.parent_frame, built.child_frame) == ("image_reference", "voxel:vol_fixed")
        assert (built.id, built.version, built.source) == ("vol_fixed.affine", 3, "image_geometry")
        assert np.array_equal(built.as_array(), AFFINE_RAS_M)
        moving = volume(id="vol_moving", frame="image_moving:vol_moving").affine_transform()
        assert moving.name == "T_image_moving:vol_moving_from_voxel:vol_moving"

    def test_frame_must_belong_to_the_volume(self) -> None:
        with rejects("a volume's frame is"):
            volume(frame="image_moving:another")
        with rejects("a volume's frame is"):
            volume(frame="phantom")

    def test_id_must_fit_inside_a_frame_name(self) -> None:
        with rejects("not valid"):
            volume(id="x" * 65)

    def test_affines_must_be_invertible(self) -> None:
        with rejects("affine_ras_m_from_voxel is not invertible"):
            volume(affine_ras_m_from_voxel=np.diag([0.001, 0.0, 0.001, 1.0]))
        with rejects("original_affine_from_voxel has bottom row"):
            volume(original_affine_from_voxel=2.0 * AFFINE_LPS_MM)

    def test_unknown_units_need_a_recorded_override(self) -> None:
        with rejects("unit_override must record"):
            volume(original_units="unknown")
        overridden = volume(
            original_units="unknown", import_policy=m.ImportPolicy(unit_override="mm")
        )
        assert overridden.import_policy.unit_override is m.SpatialUnit.MILLIMETRE
        with rejects("must name a real unit"):
            m.ImportPolicy(unit_override="unknown")

    def test_shape_dtype_and_hash(self) -> None:
        with pytest.raises(ValidationError):
            volume(shape_ijk=(24, 0, 130))
        with pytest.raises(ValidationError):
            volume(shape_ijk=(24, 128))
        with pytest.raises(ValidationError):
            volume(dtype="complex64")
        with pytest.raises(ValidationError):
            volume(content_hash="ABC")

    def test_metadata_must_be_finite_json(self) -> None:
        with rejects("finite"):
            volume(metadata={"rescale_slope": math.nan})


class TestArtifactRef:
    @pytest.mark.parametrize(
        "bad",
        [
            "/etc/passwd",
            "../outside.npy",
            "artifacts/../../outside.npy",
            "artifacts//double.npy",
            "artifacts\\windows.npy",
            "C:/drive.npy",
            "./relative.npy",
            "artifacts/",
            "",
        ],
    )
    def test_path_must_be_clean_and_relative(self, bad: str) -> None:
        with rejects("clean relative path"):
            artifact(relative_path=bad)

    def test_size_and_hash(self) -> None:
        with pytest.raises(ValidationError):
            artifact(size_bytes=-1)
        with pytest.raises(ValidationError):
            artifact(sha256=SHA.upper())


# --------------------------------------------------------------------------------------
# Points, fiducials, targets
# --------------------------------------------------------------------------------------


class TestPoints:
    def test_point_carries_its_frame(self) -> None:
        built = point()
        assert built.frame == "image_reference"
        assert np.array_equal(built.as_array(), [-0.058, -0.36625, 0.1])
        assert built.as_array().dtype == np.float64
        with pytest.raises(ValidationError, match="frame"):
            m.Point(id="P1", label="no frame", position_m=(0.0, 0.0, 0.0))

    def test_point_accepts_an_array_and_refuses_bad_positions(self) -> None:
        assert point(position_m=np.array([0.1, 0.2, 0.3])).position_m == (0.1, 0.2, 0.3)
        with pytest.raises(ValidationError):
            point(position_m=(0.1, 0.2))
        with pytest.raises(ValidationError):
            point(position_m=(0.1, 0.2, 0.3, 1.0))
        with rejects("finite"):
            point(position_m=(0.1, math.nan, 0.3))
        with rejects("valid number"):
            point(position_m=("0.1", 0.2, 0.3))

    def test_a_point_cannot_live_in_voxel_space(self) -> None:
        with rejects("not a physical frame"):
            point(frame="voxel:vol_fixed")

    def test_label_is_required(self) -> None:
        with pytest.raises(ValidationError):
            point(label="   ")

    def test_fiducial_covariance(self) -> None:
        assert fiducial().covariance_m2[2][2] == 9.0e-7
        assert fiducial(covariance_m2=None).covariance_m2 is None
        with rejects("symmetric"):
            fiducial(covariance_m2=[[1e-6, 5e-7, 0], [0, 1e-6, 0], [0, 0, 1e-6]])
        with rejects("positive semi-definite"):
            fiducial(covariance_m2=np.diag([1e-6, -1e-6, 1e-6]))

    def test_pair_frames_are_explicit(self) -> None:
        with rejects("image_point must be expressed"):
            fiducial_pair(image_point=fiducial(frame="phantom"))
        with rejects("phantom_point must be expressed in 'phantom'"):
            fiducial_pair(phantom_point=fiducial(id="wrong"))
        moving = fiducial_pair(image_point=fiducial(frame="image_moving:vol_moving"))
        assert moving.image_point.frame == "image_moving:vol_moving"

    def test_pair_inclusion(self) -> None:
        assert fiducial_pair().is_used
        assert not fiducial_pair(included=False).is_used
        assert not fiducial_pair(image_point=fiducial(included=False)).is_used
        with pytest.raises(ValidationError):
            fiducial_pair(weight=0.0)

    def test_target_rules(self) -> None:
        assert target().role is m.TargetRole.NAVIGATION
        assert target(role="evaluation").role is m.TargetRole.EVALUATION
        with rejects("a target is annotated in"):
            target(frame="phantom")
        with rejects("must name the volume"):
            target(source_volume_id=None)
        with rejects("belongs to volume"):
            target(frame="image_moving:vol_moving", source_volume_id="vol_fixed")
        moving = target(frame="image_moving:vol_moving", source_volume_id="vol_moving")
        assert m.frame_volume_id(moving.frame) == "vol_moving"


# --------------------------------------------------------------------------------------
# Registration results
# --------------------------------------------------------------------------------------


class TestRegistration:
    def test_status_values(self) -> None:
        assert [status.value for status in m.RegistrationStatus] == [
            "valid",
            "insufficient_data",
            "degenerate_geometry",
            "excessive_residual",
            "failed_computation",
        ]

    def test_ransac_settings_are_required_for_ransac(self) -> None:
        with rejects("RANSAC method needs"):
            point_parameters(ransac_seed=None)
        plain = point_parameters(
            method="weighted_least_squares",
            ransac_threshold_m=None,
            ransac_iterations=None,
            ransac_seed=None,
        )
        assert plain.method is m.PointRegistrationMethod.WEIGHTED_LEAST_SQUARES
        with rejects("bootstrap_seed"):
            point_parameters(bootstrap_seed=None)
        with pytest.raises(ValidationError):
            point_parameters(min_pairs=2)

    def test_residual_length_must_match_its_vector(self) -> None:
        assert residual().residual_m == pytest.approx(0.0013)
        with rejects("residual_vector_m has length"):
            residual(residual_m=0.0020)

    def test_valid_result_needs_a_transform_and_fre(self) -> None:
        with rejects("must name T_phantom_from_image_id"):
            point_result(T_phantom_from_image_id=None)
        with rejects("must name T_phantom_from_image_id"):
            point_result(fre_rms_m=None)

    @pytest.mark.parametrize(
        "status", ["insufficient_data", "degenerate_geometry", "failed_computation"]
    )
    def test_failed_result_cannot_carry_a_transform(self, status: str) -> None:
        with rejects("has no usable transform"):
            point_result(status=status)
        failed = point_result(status=status, T_phantom_from_image_id=None, fre_rms_m=None)
        assert failed.output_transform_ids == ()

    def test_excessive_residual_may_keep_its_transform_for_inspection(self) -> None:
        flagged = point_result(status="excessive_residual")
        assert flagged.output_transform_ids == ("reg-1",)

    def test_inlier_bookkeeping(self) -> None:
        with rejects("both inlier and outlier: F1"):
            point_result(outlier_ids=("F1",))
        with rejects("inlier_ids contains duplicates: F1"):
            point_result(inlier_ids=("F1", "F1"))
        with rejects("residuals contains duplicates: F1"):
            point_result(residuals=(residual(), residual()))

    def test_image_frame_and_revisions(self) -> None:
        with rejects("image_frame must be"):
            point_result(image_frame="phantom")
        with pytest.raises(ValidationError):
            point_result(input_revisions={"fiducials": -1})

    def test_result_has_no_field_for_target_registration_error(self) -> None:
        assert not [
            name for name in m.PointRegistrationResult.model_fields if "tre" in name.lower()
        ]

    def test_bootstrap_summary(self) -> None:
        with rejects("samples_used cannot exceed"):
            bootstrap(samples_used=201)
        with rejects("positive semi-definite"):
            bootstrap_target(covariance_m2=np.diag([1e-8, 1e-8, -1e-8]))

    def test_image_result_names_both_directions(self) -> None:
        built = image_result()
        assert built.moving_frame == "image_moving:vol_moving"
        assert built.output_transform_ids == (
            "ireg-1.reference-from-moving",
            "ireg-1.moving-from-reference",
        )
        with rejects("both transform directions or neither"):
            image_result(T_image_reference_from_image_moving_id=None)
        with rejects("different ids"):
            image_result(T_image_reference_from_image_moving_id="ireg-1.moving-from-reference")
        with rejects("fixed_volume_id and moving_volume_id must differ"):
            image_result(moving_volume_id="vol_fixed")

    def test_image_result_status_rules(self) -> None:
        nothing = {
            "T_image_reference_from_image_moving_id": None,
            "T_image_moving_from_image_reference_id": None,
        }
        with rejects("must name both transform directions"):
            image_result(**nothing)
        with rejects("has no usable transform"):
            image_result(status="failed_computation")
        assert image_result(status="failed_computation", **nothing).output_transform_ids == ()

    def test_image_parameters_levels(self) -> None:
        with rejects("one entry per resolution level"):
            image_parameters(smoothing_sigmas_m=(0.002, 0.001))
        with rejects("one entry per resolution level"):
            image_parameters(shrink_factors=(), smoothing_sigmas_m=())
        with pytest.raises(ValidationError):
            image_parameters(sampling_fraction=0.0)


# --------------------------------------------------------------------------------------
# Calibration and tracking
# --------------------------------------------------------------------------------------


class TestCalibration:
    @pytest.mark.parametrize(
        ("matrix", "fragment"),
        [
            ([[0.0, 0.0, 640.0], [0.0, 1100.0, 480.0], [0.0, 0.0, 1.0]], "focal lengths"),
            ([[1100.0, 0.0, 640.0], [0.0, -1100.0, 480.0], [0.0, 0.0, 1.0]], "focal lengths"),
            ([[1100.0, 2.0, 640.0], [0.0, 1100.0, 480.0], [0.0, 0.0, 1.0]], "must have the form"),
            ([[1100.0, 0.0, 640.0], [0.0, 1100.0, 480.0], [0.0, 0.0, 2.0]], "must have the form"),
            ([[1100.0, 0.0, 1640.0], [0.0, 1100.0, 480.0], [0.0, 0.0, 1.0]], "principal point"),
        ],
    )
    def test_camera_matrix_form(self, matrix: list[list[float]], fragment: str) -> None:
        with rejects(fragment):
            camera_calibration(camera_matrix=matrix)

    def test_distortion_length(self) -> None:
        assert camera_calibration(distortion_coefficients=()).distortion_coefficients == ()
        with rejects("distortion_coefficients must have"):
            camera_calibration(distortion_coefficients=(0.1, 0.2, 0.3))

    def test_board_geometry(self) -> None:
        with rejects("has 6 markers, but marker_ids has 5"):
            board_calibration(marker_ids=(10, 11, 12, 13, 14))
        with rejects("marker_ids must be unique"):
            board_calibration(marker_ids=(10, 11, 12, 13, 14, 14))
        with pytest.raises(ValidationError):
            board_calibration(dictionary="5x5")
        with pytest.raises(ValidationError):
            board_calibration(marker_length_m=0.0)


class TestTrackingSample:
    def test_validity_flag_and_reason_agree(self) -> None:
        with rejects("contradicts validity_reason"):
            tracking_sample(valid=True, validity_reason="ambiguous_pose")
        with rejects("contradicts validity_reason"):
            tracking_sample(valid=False, validity_reason="valid")

    def test_a_valid_sample_is_complete(self) -> None:
        with rejects("needs a raw pose"):
            tracking_sample(
                T_camera_from_marker_board_raw=None, T_camera_from_marker_board_filtered=None
            )
        with rejects("needs a raw pose"):
            tracking_sample(reprojection_error_px=None)
        with rejects("at least one visible marker"):
            tracking_sample(visible_marker_count=0)
        with rejects("in front of the camera"):
            tracking_sample(
                T_camera_from_marker_board_raw=rigid((0.0, 0.0, -0.7)),
                T_camera_from_marker_board_filtered=None,
            )

    def test_poses_are_rigid(self) -> None:
        with rejects("T_camera_from_marker_board_raw is not a rigid transform"):
            tracking_sample(T_camera_from_marker_board_raw=np.diag([2.0, 2.0, 2.0, 1.0]))
        with rejects("filtered pose needs the raw pose"):
            tracking_sample(
                valid=False,
                validity_reason="ambiguous_pose",
                T_camera_from_marker_board_raw=None,
            )

    def test_processing_cannot_precede_acquisition(self) -> None:
        with rejects("processed before it was acquired"):
            tracking_sample(processing_monotonic_ns=4_999_999_999)

    def test_quality_range(self) -> None:
        with pytest.raises(ValidationError):
            tracking_sample(quality=1.2)

    def test_age_uses_the_acquisition_time_not_the_processing_time(self) -> None:
        sample = tracking_sample(processing_monotonic_ns=5_200_000_000)
        assert sample.age_s(5_250_000_000) == pytest.approx(0.25)
        assert sample.is_fresh(5_250_000_000)
        assert not sample.is_fresh(5_250_000_001)
        assert sample.is_fresh(5_400_000_000, max_age_s=0.5)
        assert m.DEFAULT_TRACKING_MAX_AGE_S == 0.25

    def test_an_invalid_sample_is_never_fresh(self) -> None:
        sample = SAMPLES["TrackingSample (invalid)"]()
        assert not sample.is_fresh(sample.acquisition_monotonic_ns)

    def test_pose_becomes_a_transient_transform(self) -> None:
        sample = tracking_sample()
        filtered = sample.pose()
        assert filtered.name == "T_camera_from_marker_board"
        assert filtered.id == "tracking-41"
        assert filtered.lifetime is m.TransformLifetime.TRANSIENT
        assert filtered.acquisition_monotonic_ns == sample.acquisition_monotonic_ns
        assert filtered.timestamp_utc == sample.acquisition_utc
        assert filtered.valid
        assert filtered.matrix[2][3] == 0.7002
        assert sample.pose(filtered=False).matrix[2][3] == 0.7
        unfiltered = tracking_sample(T_camera_from_marker_board_filtered=None)
        assert unfiltered.pose().matrix[2][3] == 0.7

    def test_rejected_pose_stays_marked_invalid(self) -> None:
        sample = tracking_sample(
            valid=False,
            validity_reason="ambiguous_pose",
            validity_detail="two planar solutions within 0.2 px",
            T_camera_from_marker_board_filtered=None,
        )
        pose = sample.pose()
        assert (pose.valid, pose.invalid_reason) == (False, "two planar solutions within 0.2 px")
        bare = sample.updated(validity_detail="").pose()
        assert bare.invalid_reason == "ambiguous_pose"

    def test_sample_without_a_pose(self) -> None:
        sample = SAMPLES["TrackingSample (invalid)"]()
        with pytest.raises(CortexNavError) as caught:
            sample.pose()
        assert caught.value.code is ErrorCode.TRACKING_UNAVAILABLE
        assert "no_detection" in caught.value.message


# --------------------------------------------------------------------------------------
# Navigation and robot plans
# --------------------------------------------------------------------------------------


class TestApproachPose:
    def test_target_is_not_the_commanded_tool_position(self) -> None:
        built = approach_pose()
        tip = built.tcp_pose.as_array()[:3, 3]
        distance = float(np.linalg.norm(tip - np.array(built.target_position_m)))
        assert distance == pytest.approx(0.06 + 0.05, abs=1e-12)
        assert built.tcp_pose.name == "T_base_link_from_pointer_tip"

    def test_pointing_ray_passes_through_the_target(self) -> None:
        built = approach_pose()
        origin = np.array(built.pointing_ray.origin_m)
        direction = np.array(built.pointing_ray.direction)
        to_target = np.array(built.target_position_m) - origin
        assert np.linalg.norm(np.cross(to_target, direction)) < 1e-12
        assert to_target @ direction > 0.0

    def test_tool_pose_must_be_the_pointer_tip_in_the_same_frame(self) -> None:
        parts = approach_parts()
        with rejects("tcp_pose must be T_base_link_from_pointer_tip"):
            approach_pose(tcp_pose=parts["tcp_pose"].updated(child_frame="tool0"))
        with rejects("tcp_pose must be T_phantom_from_pointer_tip"):
            approach_pose(frame="phantom")
        with rejects("pointing_ray is expressed in"):
            approach_pose(pointing_ray=parts["pointing_ray"].updated(frame="phantom"))

    def test_tip_must_sit_at_the_standoff(self) -> None:
        with rejects("must sit standoff_m beyond the surface point"):
            approach_pose(standoff_m=0.06)

    def test_tip_at_the_target_is_refused(self) -> None:
        parts = approach_parts()
        pose = parts["tcp_pose"].as_array()
        pose[:3, 3] = parts["target_position_m"]
        with rejects("must sit standoff_m beyond the surface point"):
            approach_pose(tcp_pose=parts["tcp_pose"].updated(matrix=pose))

    def test_surface_point_must_be_on_the_ray(self) -> None:
        parts = approach_parts()
        with rejects("surface_point_m must lie on the ray"):
            approach_pose(surface_point_m=parts["surface_point_m"] + [0.001, 0.0, 0.0])
        behind = parts["target_position_m"] - 0.01 * parts["approach_direction"]
        with rejects("surface_point_m must lie on the ray"):
            approach_pose(surface_point_m=behind)

    def test_pointer_axis_must_face_the_target(self) -> None:
        parts = approach_parts()
        pose = parts["tcp_pose"].as_array()
        pose[:3, 0] *= -1.0
        pose[:3, 2] *= -1.0  # still a proper rotation, but now pointing away
        with rejects(r"\+z axis must point back at the target"):
            approach_pose(tcp_pose=parts["tcp_pose"].updated(matrix=pose))

    def test_ray_must_match_the_tool_pose(self) -> None:
        parts = approach_parts()
        with rejects("pointing_ray must start at the pointer tip"):
            approach_pose(pointing_ray=parts["pointing_ray"].updated(origin_m=(0.0, 0.0, 0.0)))

    def test_directions_are_unit_vectors(self) -> None:
        with rejects("unit vector"):
            approach_pose(approach_direction=(2.0, -1.0, 2.0))
        with rejects("unit vector"):
            m.Ray(frame="phantom", origin_m=(0, 0, 0), direction=(0.0, 0.0, 0.0))
        with pytest.raises(ValidationError):
            approach_pose(standoff_m=0.0)


class TestPlan:
    def test_policy_defaults_are_the_documented_limits(self) -> None:
        policy = m.PlanValidityPolicy()
        assert policy.max_phantom_translation_m == 0.002
        assert policy.max_phantom_rotation_rad == pytest.approx(math.pi / 180.0)
        assert policy.max_tracking_age_s == 0.25
        assert policy.max_start_joint_delta_rad == 0.01
        assert m.DEFAULT_STANDOFF_M == 0.05
        with pytest.raises(ValidationError):
            m.PlanValidityPolicy(max_tracking_age_s=0.0)

    def test_joint_state(self) -> None:
        with rejects("6 joint names but 5 positions"):
            joint_state(positions_rad=(0.0, 0.0, 0.0, 0.0, 0.0))
        with rejects("joint_names contains duplicates"):
            joint_state(joint_names=("a", "a"), positions_rad=(0.0, 0.0))
        with rejects("at least one joint"):
            joint_state(joint_names=(), positions_rad=())

    def test_moving_image_target_needs_its_image_registration(self) -> None:
        moving = {"target_frame": "image_moving:vol_moving", "volume_id": "vol_moving"}
        with rejects("needs the image registration"):
            plan_snapshot(**moving)
        built = plan_snapshot(
            **moving, image_registration_id="ireg-1", image_registration_version=1
        )
        assert built.image_registration_id == "ireg-1"
        with rejects("belongs to volume"):
            plan_snapshot(
                target_frame="image_moving:vol_moving",
                volume_id="vol_fixed",
                image_registration_id="ireg-1",
                image_registration_version=1,
            )

    def test_fixed_image_target_has_no_image_registration(self) -> None:
        with rejects("does not pass through an image registration"):
            plan_snapshot(image_registration_id="ireg-1", image_registration_version=1)
        with rejects("go together"):
            plan_snapshot(image_registration_id="ireg-1")

    def test_snapshot_frames_and_pose(self) -> None:
        with rejects("target_frame must be"):
            plan_snapshot(target_frame="phantom")
        with rejects("T_base_link_from_phantom is not a rigid transform"):
            plan_snapshot(T_base_link_from_phantom=np.diag([1000.0, 1000.0, 1000.0, 1.0]))

    def test_plan_rules(self) -> None:
        phantom_pose = approach_pose().updated(
            frame="phantom",
            tcp_pose=approach_parts()["tcp_pose"].updated(parent_frame="phantom"),
            pointing_ray=approach_parts()["pointing_ray"].updated(frame="phantom"),
        )
        with rejects("expressed in 'base_link'"):
            robot_plan(approach_pose=phantom_pose)
        with rejects("different target revisions"):
            robot_plan(snapshot=plan_snapshot(target_revision=5))
        for state in ("READY", "EXECUTING", "SUCCEEDED"):
            with rejects("must name its trajectory artifact"):
                robot_plan(state=state, trajectory_artifact_id=None)
        for state in ("PLANNING", "ABORTED", "STOPPING", "STOPPED", "UNKNOWN"):
            assert robot_plan(state=state, trajectory_artifact_id=None).state.value == state

    def test_invalidation_flag(self) -> None:
        assert not robot_plan().is_invalidated
        assert robot_plan(invalidated_reason="target T1 changed to revision 5").is_invalidated


# --------------------------------------------------------------------------------------
# Jobs and events
# --------------------------------------------------------------------------------------


class TestJobsAndEvents:
    def test_job_states_are_exactly_the_documented_ones(self) -> None:
        assert [state.value for state in m.JobState] == [
            "QUEUED",
            "RUNNING",
            "CANCEL_REQUESTED",
            "CANCELLED",
            "SUCCEEDED",
            "FAILED",
            "INTERRUPTED",
        ]
        assert {state for state in m.JobState if state.is_terminal} == {
            m.JobState.CANCELLED,
            m.JobState.SUCCEEDED,
            m.JobState.FAILED,
            m.JobState.INTERRUPTED,
        }

    def test_robot_action_states_are_exactly_the_documented_ones(self) -> None:
        assert [state.value for state in m.RobotActionState] == [
            "PLANNING",
            "READY",
            "EXECUTING",
            "STOPPING",
            "STOPPED",
            "SUCCEEDED",
            "ABORTED",
            "UNKNOWN",
        ]
        assert {state for state in m.RobotActionState if state.is_terminal} == {
            m.RobotActionState.STOPPED,
            m.RobotActionState.SUCCEEDED,
            m.RobotActionState.ABORTED,
        }
        assert "IDLE" not in m.RobotActionState.__members__

    @pytest.mark.parametrize(
        ("changes", "fragment"),
        [
            ({"finished_utc": None}, "finished_utc must be set exactly"),
            ({"state": "RUNNING"}, "finished_utc must be set exactly"),
            ({"error": error_info()}, "succeeded job cannot carry an error"),
            ({"progress": 1.5}, "less than or equal to 1"),
            ({"state": "FAILED", "output_ids": {}, "artifact_ids": ()}, "failed job must carry"),
            (
                {"state": "FAILED", "error": error_info()},
                "only a succeeded job has outputs",
            ),
            (
                {"state": "INTERRUPTED", "artifact_ids": (), "output_ids": {"registration": "p"}},
                "only a succeeded job has outputs",
            ),
            (
                {"state": "CANCELLED", "output_ids": {}, "artifact_ids": ()},
                "must record cancel_requested_utc",
            ),
        ],
    )
    def test_job_consistency(self, changes: dict[str, Any], fragment: str) -> None:
        with rejects(fragment):
            job(**changes)

    def test_job_lifecycle_shapes(self) -> None:
        empty: dict[str, Any] = {"output_ids": {}, "artifact_ids": (), "finished_utc": None}
        queued = job(state="QUEUED", started_utc=None, progress=0.0, **empty)
        assert not queued.state.is_terminal
        with rejects("running job must have started_utc"):
            job(state="RUNNING", started_utc=None, **empty)
        assert job(state="RUNNING", progress=0.4, **empty).progress == 0.4
        with rejects("must record cancel_requested_utc"):
            job(state="CANCEL_REQUESTED", **empty)
        requested = job(state="CANCEL_REQUESTED", cancel_requested_utc=LATER, **empty)
        assert requested.cancel_requested_utc == LATER
        failed = job(state="FAILED", error=error_info(), output_ids={}, artifact_ids=())
        assert failed.error is not None
        assert failed.error.code is ErrorCode.REGISTRATION_QUALITY_FAILED
        interrupted = job(state="INTERRUPTED", output_ids={}, artifact_ids=(), rerun_of_job_id=None)
        assert interrupted.state.is_terminal

    def test_job_kinds(self) -> None:
        assert {kind.value for kind in m.JobKind} >= {
            "volume_import",
            "point_registration",
            "image_registration",
            "robot_plan",
            "robot_execution",
            "report",
        }

    def test_event_rules(self) -> None:
        with pytest.raises(ValidationError):
            event(sequence=0)
        for bad in ("Job.Changed", "job..changed", "job changed", ".job", "job.", ""):
            with pytest.raises(ValidationError):
                event(type=bad)
        assert event(type="tracking.sample").type == "tracking.sample"
        with rejects("finite"):
            event(payload={"value": math.inf})

    def test_event_payload_cannot_carry_bulk_data(self) -> None:
        within = {"values": [0.5] * 1000}
        assert event(payload=within).payload == within
        with rejects("Store bulk data as an artifact"):
            event(payload={"pixels": [0] * 40000})
        assert m.EVENT_PAYLOAD_MAX_BYTES == 65536


class TestErrorInfo:
    def test_round_trip_with_the_exception(self) -> None:
        error = CortexNavError(
            ErrorCode.TRACKING_STALE,
            "The newest accepted camera frame is 412 ms old; the limit is 250 ms.",
            "transform:T_camera_from_marker_board",
            details={"age_s": 0.412, "limit_s": 0.25},
            trace_id="trace-3",
        )
        info = m.ErrorInfo.from_error(error)
        assert info.code is ErrorCode.TRACKING_STALE
        assert info.model_dump(mode="json") == error.to_dict()
        rebuilt = info.to_error()
        assert isinstance(rebuilt, CortexNavError)
        assert rebuilt.to_dict() == error.to_dict()

    def test_long_messages_are_kept_whole(self) -> None:
        message = "The transform is not rigid. " * 40
        info = m.ErrorInfo.from_error(CortexNavError(ErrorCode.INVALID_TRANSFORM, message, "t"))
        assert info.message == message

    def test_unknown_code_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            error_info(code="NOT_A_CODE")
