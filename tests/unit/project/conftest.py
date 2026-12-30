"""Fixtures for the project persistence tests.

The objects built here are deliberately lopsided: an oblique anisotropic volume, targets on
distinct left and right sides, an approach direction with three different components. The
volume's artifact holds real array bytes, so hashing and integrity checks run on real files.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from mri_robot_core.models import (
    FRAME_BASE_LINK,
    FRAME_CAMERA,
    FRAME_IMAGE_REFERENCE,
    FRAME_MARKER_BOARD,
    FRAME_PHANTOM,
    FRAME_POINTER_TIP,
    ApproachPose,
    ArtifactRef,
    BoardCalibration,
    CameraCalibration,
    Fiducial,
    FiducialPair,
    ImageRegistrationParameters,
    ImageRegistrationResult,
    ImportPolicy,
    PlanSnapshot,
    PlanValidityPolicy,
    PointRegistrationMethod,
    PointRegistrationParameters,
    PointRegistrationResult,
    Ray,
    RegistrationStatus,
    RobotActionState,
    RobotJointState,
    RobotPlan,
    Target,
    Transform,
    Volume,
    image_moving_frame,
)
from mri_robot_core.project import ProjectStore, ReportRecord

Array = NDArray[np.float64]

UTC = "2026-03-01T12:00:00.250000Z"
LATER_UTC = "2026-03-01T12:07:31.500000Z"
FIXED_ID = "vol_fixed"
MOVING_ID = "vol_moving"


def _npy_bytes(array: NDArray[Any]) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


@dataclass
class Builders:
    """Factories for stored objects. Nothing here reads the module under test's output."""

    rng: np.random.Generator
    affine_ras_m: Array
    affine_lps_mm: Array
    random_rigid: Callable[..., Array]

    def volume_bytes(self, seed: int) -> bytes:
        """Bytes of a small anisotropic array; a different seed gives different content."""
        values = np.random.default_rng(seed).integers(0, 4095, size=(6, 5, 4), dtype=np.uint16)
        return _npy_bytes(values)

    def volume(self, store: ProjectStore, volume_id: str, *, seed: int = 11) -> Volume:
        """Commit a real array as an artifact and describe it as a volume (not yet stored)."""
        data = self.volume_bytes(seed)
        artifact = store.add_artifact(data, extension="npy", media_type="application/x-npy")
        moving = volume_id != FIXED_ID
        return Volume(
            id=volume_id,
            label=f"Sequence {volume_id}",
            frame=image_moving_frame(volume_id) if moving else FRAME_IMAGE_REFERENCE,
            data_origin="synthetic_phantom",
            source_format="nifti",
            shape_ijk=(6, 5, 4),
            dtype="uint16",
            affine_ras_m_from_voxel=self.affine_ras_m,
            original_convention="LPS",
            original_units="mm",
            original_affine_from_voxel=self.affine_lps_mm,
            import_policy=ImportPolicy(),
            content_hash=hashlib.sha256(data).hexdigest(),
            artifact=artifact,
            metadata={"RepetitionTime_ms": 2300.0},
            created_utc=UTC,
        )

    def target(
        self,
        target_id: str,
        *,
        volume_id: str = FIXED_ID,
        position_m: tuple[float, float, float] = (0.0815, -0.19525, -0.008),
        frame: str | None = None,
    ) -> Target:
        default_frame = (
            FRAME_IMAGE_REFERENCE if volume_id == FIXED_ID else image_moving_frame(volume_id)
        )
        return Target(
            id=target_id,
            label=f"Target {target_id}",
            frame=frame or default_frame,
            position_m=position_m,
            source_volume_id=volume_id,
            source_markup_id=f"markup-{target_id}",
        )

    def pair(
        self,
        pair_id: str,
        *,
        image_m: tuple[float, float, float],
        phantom_m: tuple[float, float, float],
        volume_id: str | None = FIXED_ID,
        included: bool = True,
        weight: float = 1.0,
    ) -> FiducialPair:
        return FiducialPair(
            id=pair_id,
            label=f"Fiducial {pair_id}",
            image_point=Fiducial(
                id=f"{pair_id}-image",
                label=f"{pair_id} in the image",
                frame=FRAME_IMAGE_REFERENCE,
                position_m=image_m,
                source_volume_id=volume_id,
                provenance="slicer_markup",
            ),
            phantom_point=Fiducial(
                id=f"{pair_id}-phantom",
                label=f"{pair_id} on the phantom",
                frame=FRAME_PHANTOM,
                position_m=phantom_m,
                provenance="phantom_design",
            ),
            included=included,
            weight=weight,
        )

    def pairs(self) -> list[FiducialPair]:
        """Five well-spread, non-coplanar correspondences with distinct left and right sides."""
        image = [
            (0.0865, -0.11225, -0.04),
            (0.0815, -0.19525, -0.008),
            (-0.058, -0.36625, 0.1),
            (0.222, -0.23625, 0.0),
            (0.08465, -0.14215, -0.02735),
        ]
        phantom = [
            (0.061, -0.012, 0.047),
            (-0.055, 0.071, 0.019),
            (0.012, -0.083, -0.036),
            (-0.027, 0.004, 0.078),
            (0.044, 0.052, -0.061),
        ]
        return [
            self.pair(f"F{index + 1}", image_m=image[index], phantom_m=phantom[index])
            for index in range(5)
        ]

    def transform(
        self, transform_id: str, parent: str, child: str, *, source: str = "test", **fields: Any
    ) -> Transform:
        return Transform(
            id=transform_id,
            parent_frame=parent,
            child_frame=child,
            matrix=self.random_rigid(0.4),
            source=source,
            **fields,
        )

    def point_registration(
        self, registration_id: str, *, transform_id: str, fiducials_revision: int
    ) -> PointRegistrationResult:
        return PointRegistrationResult(
            id=registration_id,
            status=RegistrationStatus.VALID,
            image_frame=FRAME_IMAGE_REFERENCE,
            input_revisions={"fiducials": fiducials_revision, f"volume:{FIXED_ID}": 1},
            parameters=PointRegistrationParameters(
                method=PointRegistrationMethod.WEIGHTED_LEAST_SQUARES,
                min_pairs=4,
                max_fre_m=0.002,
            ),
            T_phantom_from_image_id=transform_id,
            inlier_ids=("F1", "F2", "F3", "F4", "F5"),
            fre_rms_m=0.00031,
            job_id="job_pointreg",
            created_utc=UTC,
        )

    def image_registration(
        self, registration_id: str, *, artifact_id: str
    ) -> ImageRegistrationResult:
        return ImageRegistrationResult(
            id=registration_id,
            status=RegistrationStatus.VALID,
            fixed_volume_id=FIXED_ID,
            moving_volume_id=MOVING_ID,
            input_revisions={f"volume:{FIXED_ID}": 1, f"volume:{MOVING_ID}": 1},
            parameters=ImageRegistrationParameters(
                metric="mattes_mutual_information",
                interpolator="linear",
                optimizer="regular_step_gradient_descent",
                shrink_factors=(4, 2, 1),
                smoothing_sigmas_m=(0.004, 0.002, 0.0),
                sampling_fraction=0.2,
                seed=7,
                max_iterations=200,
            ),
            T_image_moving_from_image_reference_id="T-moving-from-fixed",
            T_image_reference_from_image_moving_id="T-fixed-from-moving",
            iterations=57,
            final_metric=-0.482,
            stop_reason="converged",
            artifact_ids={"resampled_volume": artifact_id},
            job_id="job_imagereg",
            created_utc=UTC,
        )

    def camera_calibration(self, calibration_id: str = "camera-cal") -> CameraCalibration:
        return CameraCalibration(
            id=calibration_id,
            image_width_px=1280,
            image_height_px=960,
            camera_matrix=((1105.0, 0.0, 652.5), (0.0, 1098.0, 471.25), (0.0, 0.0, 1.0)),
            distortion_coefficients=(0.012, -0.031, 0.0004, -0.0007, 0.0),
            T_base_link_from_camera_id="T-base-from-camera",
            source="fixture",
            created_utc=UTC,
        )

    def board_calibration(self, calibration_id: str = "board-cal") -> BoardCalibration:
        return BoardCalibration(
            id=calibration_id,
            dictionary="DICT_5X5_100",
            markers_x=4,
            markers_y=3,
            marker_length_m=0.03,
            marker_separation_m=0.006,
            marker_ids=tuple(range(12)),
            T_marker_board_from_phantom_id="T-board-from-phantom",
            source="fixture",
            created_utc=UTC,
        )

    def plan(self, plan_id: str, *, target: Target, trajectory_artifact_id: str) -> RobotPlan:
        """A plan whose tool pose is built by hand from an oblique approach direction."""
        target_m = np.array([0.42, -0.07, 0.18])
        direction = np.array([0.3, -0.5, 0.81])
        direction /= np.linalg.norm(direction)
        surface_m = target_m + 0.04 * direction
        standoff_m = 0.05
        tip_m = surface_m + standoff_m * direction
        z_axis = -direction
        x_axis = np.cross([0.0, 0.0, 1.0], z_axis)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        pose = np.eye(4)
        pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = x_axis, y_axis, z_axis, tip_m
        approach = ApproachPose(
            frame=FRAME_BASE_LINK,
            target_id=target.id,
            target_revision=target.revision,
            target_position_m=tuple(target_m),
            approach_direction=tuple(direction),
            surface_point_m=tuple(surface_m),
            standoff_m=standoff_m,
            tcp_pose=Transform(
                id=f"{plan_id}-tcp",
                parent_frame=FRAME_BASE_LINK,
                child_frame=FRAME_POINTER_TIP,
                matrix=pose,
                source="navigation",
            ),
            pointing_ray=Ray(frame=FRAME_BASE_LINK, origin_m=tuple(tip_m), direction=tuple(z_axis)),
        )
        snapshot = PlanSnapshot(
            target_id=target.id,
            target_revision=target.revision,
            target_frame=target.frame,
            volume_id=FIXED_ID,
            volume_revision=1,
            point_registration_id="reg-points",
            point_registration_version=1,
            camera_calibration_id="camera-cal",
            camera_calibration_version=1,
            board_calibration_id="board-cal",
            board_calibration_version=1,
            tool_calibration_id="pointer-tool",
            tool_calibration_version=1,
            scene_revision=3,
            robot_start_state=RobotJointState(
                joint_names=("j1", "j2", "j3", "j4", "j5", "j6"),
                positions_rad=(0.1, -1.4, 1.7, -1.9, -1.55, 0.3),
            ),
            T_base_link_from_phantom=self.random_rigid(0.5),
            tracking_sequence=41,
            tracking_acquisition_utc=UTC,
            captured_utc=UTC,
        )
        return RobotPlan(
            id=plan_id,
            state=RobotActionState.READY,
            approach_pose=approach,
            snapshot=snapshot,
            validity_policy=PlanValidityPolicy(),
            trajectory_artifact_id=trajectory_artifact_id,
            planning_outcome="SUCCESS",
            planning_time_s=0.412,
            job_id="job_plan",
            created_utc=UTC,
            updated_utc=UTC,
        )

    def report(self, report_id: str, *, artifact_id: str) -> ReportRecord:
        return ReportRecord(
            id=report_id,
            title="Benchmark report",
            kind="benchmark",
            artifact_ids={"html": artifact_id},
            input_revisions={"fiducials": 1, "targets": 2},
            parameters={"seeds": [1, 2, 3]},
            summary={"cases": 3},
            job_id="job_report",
            created_utc=UTC,
        )


@pytest.fixture
def builders(
    rng: np.random.Generator, oblique_image: Any, random_rigid: Callable[..., Array]
) -> Builders:
    return Builders(
        rng=rng,
        affine_ras_m=oblique_image.A_ras_m_from_voxel,
        affine_lps_mm=oblique_image.A_lps_mm_from_voxel,
        random_rigid=random_rigid,
    )


@pytest.fixture
def store(tmp_path: Path) -> ProjectStore:
    """A new, empty project."""
    return ProjectStore.create(
        tmp_path / "study", name="Phantom study", project_id="prj_unit", now_utc=UTC
    )


@dataclass
class Populated:
    """A project holding one object of every kind, with the artifacts they refer to."""

    store: ProjectStore
    volume_artifact: ArtifactRef
    moving_artifact: ArtifactRef
    resampled_artifact: ArtifactRef
    trajectory_artifact: ArtifactRef
    report_artifact: ArtifactRef


@pytest.fixture
def populated(store: ProjectStore, builders: Builders) -> Populated:
    """Fill the project through its public editing interface."""
    fixed = store.put(builders.volume(store, FIXED_ID, seed=11), expected_revision=0)
    moving = store.put(builders.volume(store, MOVING_ID, seed=12), expected_revision=0)
    resampled = store.add_artifact(
        builders.volume_bytes(13), extension="npy", media_type="application/x-npy"
    )
    trajectory = store.add_artifact(
        json.dumps({"points": [[0.1, -1.4, 1.7, -1.9, -1.55, 0.3]]}).encode(),
        extension="json",
        media_type="application/json",
    )
    report_file = store.add_artifact(
        b"<html><body>3 cases</body></html>", extension="html", media_type="text/html"
    )
    left = store.put(builders.target("T-left"), expected_revision=0)
    store.put(builders.target("T-right", position_m=(0.222, -0.23625, 0.0)), expected_revision=0)
    store.replace_fiducials(builders.pairs(), expected_revision=0)
    moving_frame = image_moving_frame(MOVING_ID)
    for transform in (
        builders.transform(
            "T-phantom-from-image", FRAME_PHANTOM, FRAME_IMAGE_REFERENCE, source="registration"
        ),
        builders.transform("T-fixed-from-moving", FRAME_IMAGE_REFERENCE, moving_frame),
        builders.transform("T-moving-from-fixed", moving_frame, FRAME_IMAGE_REFERENCE),
        builders.transform(
            "T-base-from-camera", FRAME_BASE_LINK, FRAME_CAMERA, calibration_id="camera-cal"
        ),
        builders.transform(
            "T-board-from-phantom", FRAME_MARKER_BOARD, FRAME_PHANTOM, calibration_id="board-cal"
        ),
    ):
        store.put(transform, expected_revision=0)
    store.put(builders.camera_calibration(), expected_revision=0)
    store.put(builders.board_calibration(), expected_revision=0)
    store.put(
        builders.point_registration(
            "reg-points", transform_id="T-phantom-from-image", fiducials_revision=1
        ),
        expected_revision=0,
    )
    store.put(
        builders.image_registration("reg-images", artifact_id=resampled.id), expected_revision=0
    )
    store.put(
        builders.plan("plan-1", target=left, trajectory_artifact_id=trajectory.id),
        expected_revision=0,
    )
    store.put(builders.report("report-1", artifact_id=report_file.id), expected_revision=0)
    return Populated(
        store=store,
        volume_artifact=fixed.artifact,
        moving_artifact=moving.artifact,
        resampled_artifact=resampled,
        trajectory_artifact=trajectory,
        report_artifact=report_file,
    )
