"""A complete, valid project state for the navigation tests.

Everything is oblique, translated and anisotropic. The expected target position in the
phantom is chosen first and carried *backwards* into the image with plain NumPy, so the code
under test has to reproduce it through its own chain.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from mri_robot_core import models as m
from mri_robot_core.geometry import PhantomSurfaces
from mri_robot_core.navigation import NavigationInputs, RobotStatus
from mri_robot_core.workcell import Workcell, build_collision_scene, load_workcell

Array = NDArray[np.float64]

UTC = "2026-03-01T12:00:00.250000Z"
SHA = "3f" * 32
NOW = 9_000_000_000_000
MS = 1_000_000
TARGET_PHANTOM = np.array([0.021, -0.034, 0.027])
JOINTS = ("pan", "lift", "elbow", "wrist_1", "wrist_2", "wrist_3")


def rigid(rotvec_deg: tuple[float, float, float], t: tuple[float, float, float]) -> Array:
    out = np.eye(4)
    out[:3, :3] = Rotation.from_rotvec(np.radians(rotvec_deg)).as_matrix()
    out[:3, 3] = t
    return out


T_BASE_FROM_PHANTOM = rigid((4.0, -7.0, 23.0), (0.46, 0.05, 0.13))
T_BASE_FROM_CAMERA = rigid((170.0, 25.0, -12.0), (0.52, 0.31, 0.88))
T_BOARD_FROM_PHANTOM = rigid((0.0, 0.0, 8.0), (-0.11, 0.07, 0.083))
T_PHANTOM_FROM_REFERENCE = rigid((11.0, 17.0, -29.0), (0.012, -0.041, 0.033))
T_REFERENCE_FROM_MOVING = rigid((-6.0, 3.0, 9.0), (0.014, 0.022, -0.017))


def transform(matrix: Array, parent: str, child: str, id: str, **fields: Any) -> m.Transform:
    return m.Transform.from_array(
        matrix, id=id, parent_frame=parent, child_frame=child, source="test", **fields
    )


def volume(id: str, frame: str, center: Array, revision: int = 1) -> m.Volume:
    """An oblique 90 x 70 x 50 volume with unequal spacing, centred on ``center``."""
    shape = (90, 70, 50)
    affine = rigid((13.0, -8.0, 21.0), (0.0, 0.0, 0.0))
    affine[:3, :3] = affine[:3, :3] @ np.diag([0.0021, 0.0029, 0.0041])
    affine[:3, 3] = center - affine[:3, :3] @ (np.array(shape) / 2.0)
    return m.Volume(
        id=id,
        revision=revision,
        label=id,
        frame=frame,
        data_origin=m.DataOrigin.SYNTHETIC_PHANTOM,
        source_format=m.VolumeFormat.NIFTI,
        shape_ijk=shape,
        dtype="float32",
        affine_ras_m_from_voxel=affine,
        original_convention=m.AnatomicalConvention.RAS,
        original_units=m.SpatialUnit.METRE,
        original_affine_from_voxel=affine,
        import_policy=m.ImportPolicy(),
        content_hash=SHA,
        artifact=m.ArtifactRef(
            id=f"art-{id}",
            sha256=SHA,
            relative_path=f"artifacts/3f/{SHA}.nii.gz",
            size_bytes=10,
            media_type="application/gzip",
            created_utc=UTC,
        ),
        created_utc=UTC,
    )


def make_sample(
    T_base_from_phantom: Array = T_BASE_FROM_PHANTOM,
    *,
    sequence: int = 40,
    acquired_ns: int = NOW - 60 * MS,
    processed_ns: int | None = None,
    **fields: Any,
) -> m.TrackingSample:
    """The sample a perfect camera would give for this phantom pose."""
    pose = (
        np.linalg.inv(T_BASE_FROM_CAMERA)
        @ T_base_from_phantom
        @ np.linalg.inv(T_BOARD_FROM_PHANTOM)
    )
    values: dict[str, Any] = {
        "sequence": sequence,
        "acquisition_utc": UTC,
        "acquisition_monotonic_ns": acquired_ns,
        "processing_utc": UTC,
        "processing_monotonic_ns": acquired_ns + 8 * MS if processed_ns is None else processed_ns,
        "camera_calibration_id": "cam-1",
        "board_calibration_id": "board-1",
        "T_camera_from_marker_board_raw": pose,
        "valid": True,
        "validity_reason": m.TrackingValidity.VALID,
        "quality": 0.9,
        "reprojection_error_px": 0.2,
        "visible_marker_count": 12,
    }
    return m.TrackingSample(**{**values, **fields})


def make_rejected(
    reason: m.TrackingValidity, *, sequence: int = 41, acquired_ns: int = NOW - 10 * MS
) -> m.TrackingSample:
    return make_sample(
        sequence=sequence,
        acquired_ns=acquired_ns,
        processed_ns=acquired_ns + 4 * MS,
        T_camera_from_marker_board_raw=None,
        valid=False,
        validity_reason=reason,
        quality=0.0,
        reprojection_error_px=None,
        visible_marker_count=0,
    )


def moved(translation_m: float = 0.0, rotation_deg: float = 0.0) -> Array:
    """The reference phantom pose displaced obliquely in ``base_link``, about its origin."""
    axis = np.array([2.0, -1.0, 2.0]) / 3.0
    out = T_BASE_FROM_PHANTOM.copy()
    out[:3, :3] = Rotation.from_rotvec(np.radians(rotation_deg) * axis).as_matrix() @ out[:3, :3]
    out[:3, 3] += translation_m * np.array([1.0, 2.0, -2.0]) / 3.0
    return out


def make_state(workcell: Workcell, phantom: PhantomSurfaces, *, moving: bool) -> NavigationInputs:
    in_reference = np.linalg.inv(T_PHANTOM_FROM_REFERENCE) @ [*TARGET_PHANTOM, 1.0]
    in_image = np.linalg.inv(T_REFERENCE_FROM_MOVING) @ in_reference if moving else in_reference
    volume_id = "mov" if moving else "fix"
    frame = "image_moving:mov" if moving else "image_reference"
    scene_pose = transform(T_BASE_FROM_PHANTOM, "base_link", "phantom", "scene-pose")
    scene = build_collision_scene(workcell, scene_pose, phantom)
    image_registration = m.ImageRegistrationResult(
        id="imgreg",
        version=2,
        status=m.RegistrationStatus.VALID,
        fixed_volume_id="fix",
        moving_volume_id="mov",
        input_revisions={"volume:fix": 1, "volume:mov": 1},
        parameters=m.ImageRegistrationParameters(
            metric="mi",
            interpolator="linear",
            optimizer="gd",
            shrink_factors=(2, 1),
            smoothing_sigmas_m=(0.002, 0.0),
            sampling_fraction=0.2,
            seed=1,
            max_iterations=50,
        ),
        T_image_moving_from_image_reference_id="T-mov-ref",
        T_image_reference_from_image_moving_id="T-ref-mov",
        created_utc=UTC,
    )
    return NavigationInputs(
        workcell=workcell,
        phantom=phantom,
        volume=volume(volume_id, frame, in_image[:3] + np.array([0.01, -0.02, 0.015])),
        target=m.Target(
            id="t1",
            label="Left nucleus",
            frame=frame,
            position_m=in_image[:3],
            source_volume_id=volume_id,
            revision=4,
        ),
        point_registration=m.PointRegistrationResult(
            id="ptreg",
            version=3,
            status=m.RegistrationStatus.VALID,
            image_frame="image_reference",
            input_revisions={"fiducials": 5, "volume:fix": 1},
            parameters=m.PointRegistrationParameters(
                method=m.PointRegistrationMethod.WEIGHTED_LEAST_SQUARES,
                min_pairs=4,
                max_fre_m=0.002,
            ),
            T_phantom_from_image_id="T-ph-ref",
            fre_rms_m=0.0002,
            created_utc=UTC,
        ),
        T_phantom_from_image_reference=transform(
            T_PHANTOM_FROM_REFERENCE, "phantom", "image_reference", "T-ph-ref", version=3
        ),
        image_registration=image_registration if moving else None,
        T_image_reference_from_image_moving=(
            transform(T_REFERENCE_FROM_MOVING, "image_reference", frame, "T-ref-mov", version=2)
            if moving
            else None
        ),
        current_revisions={"fiducials": 5, "volume:fix": 1, "volume:mov": 1},
        camera_calibration=m.CameraCalibration(
            id="cam-1",
            version=2,
            image_width_px=1280,
            image_height_px=960,
            camera_matrix=((1100.0, 0.0, 640.0), (0.0, 1105.0, 480.0), (0.0, 0.0, 1.0)),
            T_base_link_from_camera_id="T-base-cam",
            source="test",
            created_utc=UTC,
        ),
        T_base_link_from_camera=transform(
            T_BASE_FROM_CAMERA, "base_link", "camera", "T-base-cam", calibration_id="cam-1"
        ),
        board_calibration=m.BoardCalibration(
            id="board-1",
            dictionary="DICT_4X4_50",
            markers_x=2,
            markers_y=1,
            marker_length_m=0.03,
            marker_separation_m=0.01,
            marker_ids=(0, 1),
            T_marker_board_from_phantom_id="T-board-ph",
            source="test",
            created_utc=UTC,
        ),
        T_marker_board_from_phantom=transform(
            T_BOARD_FROM_PHANTOM, "marker_board", "phantom", "T-board-ph", calibration_id="board-1"
        ),
        tracking=make_sample(),
        robot=RobotStatus(
            connected=True,
            ready=True,
            observed_monotonic_ns=NOW - 30 * MS,
            joint_state=m.RobotJointState(
                joint_names=JOINTS, positions_rad=(0.1, -1.5, 1.6, -1.4, -1.6, 0.2)
            ),
            scene_label=scene.label,
            action_state=None,
        ),
        scene=scene,
    )


@dataclass(frozen=True)
class NavKit:
    """What tests need besides fixtures; test modules cannot import each other."""

    now: int = NOW
    ms: int = MS
    utc: str = UTC
    target_phantom: Any = None
    T_base_from_phantom: Any = None
    T_base_from_camera: Any = None
    T_board_from_phantom: Any = None
    rigid: Callable[..., Array] = rigid
    transform: Callable[..., m.Transform] = transform
    sample: Callable[..., m.TrackingSample] = make_sample
    rejected: Callable[..., m.TrackingSample] = make_rejected
    moved: Callable[..., Array] = moved


@pytest.fixture(scope="session")
def kit() -> NavKit:
    return NavKit(
        target_phantom=TARGET_PHANTOM,
        T_base_from_phantom=T_BASE_FROM_PHANTOM,
        T_base_from_camera=T_BASE_FROM_CAMERA,
        T_board_from_phantom=T_BOARD_FROM_PHANTOM,
    )


@pytest.fixture(scope="session")
def workcell() -> Workcell:
    return load_workcell()


@pytest.fixture(scope="session")
def phantom() -> PhantomSurfaces:
    """The nominal phantom of docs/architecture.md."""
    return PhantomSurfaces.ellipsoid_on_plate(
        semi_axes_m=(0.075, 0.095, 0.085), plate_size_m=(0.24, 0.30, 0.02), plate_top_z_m=-0.085
    )


@pytest.fixture(scope="session")
def fixed_state(workcell: Workcell, phantom: PhantomSurfaces) -> NavigationInputs:
    """A valid state with the target in the fixed image."""
    return make_state(workcell, phantom, moving=False)


@pytest.fixture(scope="session")
def moving_state(workcell: Workcell, phantom: PhantomSurfaces) -> NavigationInputs:
    """A valid state with the target in a moving image."""
    return make_state(workcell, phantom, moving=True)
