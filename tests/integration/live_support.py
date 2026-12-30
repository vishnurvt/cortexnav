"""Shared material of the live service tests: a project that is ready for navigation.

The project is built with the project library, as a registration job would leave it: a
reference image volume that contains the phantom, fiducial pairs, a point registration
result and its ``T_phantom_from_image_reference``. Targets are added through the API.

The image frame is deliberately oblique to the phantom frame, so a swapped axis or a
transform used the wrong way round shows up as a wrong position, not as a coincidence.

Lengths are metres and angles radians. ``T_A_from_B`` maps coordinates in B into A.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np

from mri_robot_core.models import (
    FRAME_IMAGE_REFERENCE,
    FRAME_PHANTOM,
    Fiducial,
    FiducialPair,
    ImportPolicy,
    Volume,
    image_moving_frame,
)
from mri_robot_core.phantom_spec import PhantomSpec, load_phantom_spec
from mri_robot_core.project import ProjectStore
from mri_robot_core.registration import register_points
from mri_robot_core.workcell import load_workcell
from mri_robot_tracking.calibration import calibration_fingerprint, calibration_from_dict
from mri_robot_tracking.manifest import (
    OcclusionEpisode,
    SequenceSpec,
    TrackingManifest,
    load_tracking_manifest,
)
from mri_robot_tracking.motion import StartPose, StaticMotion, StepMotion
from mri_robot_tracking.renderer import OccluderRegion
from mri_robot_tracking.synthetic import write_sequence

VOLUME_ID = "vol_t1"
MOVING_VOLUME_ID = "vol_t2"
REGISTRATION_ID = "preg_live"
CREATED_UTC = "2026-03-04T09:30:00.125000Z"
REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = REPO_ROOT / "fixtures" / "manifests"

_VOXEL_SPACING_M = (0.008, 0.0075, 0.01)
_VOLUME_SHAPE = (30, 40, 22)
_ANNOTATION_NOISE_M = 0.00015


def rotation_about(axis: tuple[float, float, float], angle_rad: float) -> np.ndarray:
    """Rotation matrix about ``axis`` by ``angle_rad`` (Rodrigues' formula)."""
    unit = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    skew = np.array([[0.0, -unit[2], unit[1]], [unit[2], 0.0, -unit[0]], [-unit[1], unit[0], 0.0]])
    return np.eye(3) + np.sin(angle_rad) * skew + (1.0 - np.cos(angle_rad)) * (skew @ skew)


def rigid(rotation: np.ndarray, translation_m: tuple[float, float, float]) -> np.ndarray:
    """A 4x4 rigid transform from a rotation matrix and a translation in metres."""
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation_m
    return matrix


#: How the reference image was acquired relative to the phantom: oblique and offset.
T_PHANTOM_FROM_IMAGE = rigid(rotation_about((0.2, -0.5, 0.84), 0.6), (0.031, -0.047, 0.022))
T_IMAGE_FROM_PHANTOM = np.linalg.inv(T_PHANTOM_FROM_IMAGE)


def phantom_spec() -> PhantomSpec:
    """The default phantom design."""
    return load_phantom_spec(MANIFESTS / "phantom_default.json")


def workcell_document() -> dict[str, Any]:
    """The default workcell manifest as written, with its declared scenarios."""
    document: dict[str, Any] = json.loads(
        (MANIFESTS / "workcell_default.json").read_text(encoding="utf-8")
    )
    return document


BENCH_MAX_TRACKING_AGE_S = 1.0
"""Tracking age limit of the test bench's workcell, in seconds (see :func:`bench_workcell`)."""


def bench_workcell(path: Path) -> Path:
    """Write the default workcell with the tracking age limit of the test bench.

    The default limit is 0.25 s. The synthetic camera holds it on a machine that has cores
    to spare, but not when other heavy work saturates the processor: frames then take
    several times longer and a plan or a motion is refused for stale tracking, which is
    what the rules are for. Tests that need a plan or a motion as a precondition declare
    this workcell instead; what they then show about stale tracking is held against this
    declared limit.
    """
    document = workcell_document()
    document["id"] = "workcell-test-bench"
    document["thresholds"]["policy"]["max_tracking_age_s"] = BENCH_MAX_TRACKING_AGE_S
    path.write_text(json.dumps(document, indent=1), encoding="utf-8")
    return path


def use_bench_workcell(service: Any, data_root: Path, project_id: str) -> dict[str, Any]:
    """Give a project the test bench's workcell and return its navigation setup."""
    path = bench_workcell(data_root / f"{project_id}_workcell.json")
    setup: dict[str, Any] = service.ok(
        "PUT", f"/projects/{project_id}/navigation/setup", json={"workcell_path": str(path)}
    )
    return setup


def tracking_manifest() -> TrackingManifest:
    """The default tracking manifest."""
    return load_tracking_manifest(MANIFESTS / "tracking_default.json")


def in_image(position_phantom_m: Any) -> tuple[float, float, float]:
    """A phantom-frame position expressed in the reference image frame, in metres."""
    point = T_IMAGE_FROM_PHANTOM @ np.array([*position_phantom_m, 1.0])
    return (float(point[0]), float(point[1]), float(point[2]))


def design_target_m(target_id: str) -> tuple[float, float, float]:
    """Design position of a target bead in the phantom frame, in metres."""
    found = next(item for item in phantom_spec().targets if item.id == target_id)
    return tuple(float(value) for value in found.position_m)  # type: ignore[return-value]


def nominal_pose() -> np.ndarray:
    """The workcell's nominal ``T_base_link_from_phantom``."""
    workcell = load_workcell(MANIFESTS / "workcell_default.json")
    return np.array(workcell.nominal_phantom_pose().matrix, dtype=float)


def moved_pose(
    translation_m: tuple[float, float, float] = (0.0, 0.0, 0.0), yaw_rad: float = 0.0
) -> np.ndarray:
    """The nominal phantom pose, shifted in ``base_link`` and turned about its own z axis."""
    pose = nominal_pose()
    turn = rigid(rotation_about((0.0, 0.0, 1.0), yaw_rad), (0.0, 0.0, 0.0))
    moved = pose @ turn
    moved[:3, 3] += np.asarray(translation_m, dtype=float)
    return moved


def pose_body(matrix: np.ndarray) -> dict[str, Any]:
    """The request body of a ``T_base_link_from_phantom``."""
    return {
        "parent_frame": "base_link",
        "child_frame": "phantom",
        "matrix": [[float(value) for value in row] for row in matrix],
    }


# --------------------------------------------------------------------------------------
# The project
# --------------------------------------------------------------------------------------


def _volume_affine() -> np.ndarray:
    """Voxel-to-image affine of a grid that is aligned with the phantom and contains it."""
    extent = np.array(_VOXEL_SPACING_M) * np.array(_VOLUME_SHAPE)
    phantom_from_voxel = np.eye(4)
    phantom_from_voxel[:3, :3] = np.diag(_VOXEL_SPACING_M)
    phantom_from_voxel[:3, 3] = -extent / 2.0 + np.array(_VOXEL_SPACING_M) / 2.0
    return T_IMAGE_FROM_PHANTOM @ phantom_from_voxel


def _add_volume(store: ProjectStore, volume_id: str = VOLUME_ID) -> Volume:
    """Store a real array and a volume that describes it; the reference image by default."""
    reference = volume_id == VOLUME_ID
    seed = 31 if reference else 32
    values = np.random.default_rng(seed).integers(0, 4095, size=_VOLUME_SHAPE, dtype=np.uint16)
    buffer = io.BytesIO()
    np.save(buffer, values)
    data = buffer.getvalue()
    artifact = store.add_artifact(data, extension="npy", media_type="application/x-npy")
    affine_ras_m = _volume_affine()
    affine_lps_mm = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine_ras_m
    affine_lps_mm[:3, :] *= 1000.0
    return store.put(
        Volume(
            id=volume_id,
            label="Reference sequence" if reference else "Second sequence",
            frame=FRAME_IMAGE_REFERENCE if reference else image_moving_frame(volume_id),
            data_origin="synthetic_phantom",
            source_format="nifti",
            shape_ijk=_VOLUME_SHAPE,
            dtype="uint16",
            affine_ras_m_from_voxel=affine_ras_m,
            original_convention="LPS",
            original_units="mm",
            original_affine_from_voxel=affine_lps_mm,
            import_policy=ImportPolicy(),
            content_hash=hashlib.sha256(data).hexdigest(),
            artifact=artifact,
            metadata={"EchoTime_ms": 3.4},
            created_utc=CREATED_UTC,
        ),
        expected_revision=0,
    )


def fiducial_pairs(
    spec: PhantomSpec, annotation_noise_m: float = _ANNOTATION_NOISE_M
) -> list[FiducialPair]:
    """One pair per design fiducial: its annotated image position and its design position.

    ``annotation_noise_m`` is the standard deviation of the annotation error per axis.
    """
    noise = np.random.default_rng(17).normal(0.0, annotation_noise_m, size=(len(spec.fiducials), 3))
    pairs = []
    for item, offset in zip(spec.fiducials, noise, strict=True):
        design = tuple(float(value) for value in item.position_m)
        annotated = tuple(float(v) for v in np.array(in_image(design)) + offset)
        pairs.append(
            FiducialPair(
                id=item.id,
                label=item.label,
                image_point=Fiducial(
                    id=f"{item.id}_image",
                    label=item.label,
                    frame=FRAME_IMAGE_REFERENCE,
                    position_m=annotated,
                    provenance="slicer_markup",
                    source_volume_id=VOLUME_ID,
                ),
                phantom_point=Fiducial(
                    id=f"{item.id}_phantom",
                    label=item.label,
                    frame=FRAME_PHANTOM,
                    position_m=design,
                    provenance="phantom_design",
                ),
            )
        )
    return pairs


def build_navigation_project(
    directory: Path,
    *,
    project_id: str,
    register: bool = True,
    annotation_noise_m: float = _ANNOTATION_NOISE_M,
    moving_volume: bool = False,
) -> ProjectStore:
    """Create a project that holds an image volume, fiducial pairs and a point registration.

    With the default annotation noise the registration is valid. ``register=False`` leaves
    the registration out; ``moving_volume`` adds a second, unregistered image volume.
    """
    store = ProjectStore.create(directory, name="Navigation study", project_id=project_id)
    volume = _add_volume(store)
    if moving_volume:
        _add_volume(store, MOVING_VOLUME_ID)
    pairs = list(
        store.replace_fiducials(
            fiducial_pairs(phantom_spec(), annotation_noise_m), expected_revision=0
        )
    )
    if not register:
        return store
    outcome = register_points(
        pairs,
        registration_id=REGISTRATION_ID,
        version=1,
        image_frame=FRAME_IMAGE_REFERENCE,
        input_revisions={
            "fiducials": store.manifest.collection_revisions["fiducials"],
            f"volume:{volume.id}": volume.revision,
        },
        created_utc=CREATED_UTC,
    )
    if outcome.T_phantom_from_image is not None:
        store.put(outcome.T_phantom_from_image, expected_revision=0)
    store.put(outcome.result, expected_revision=0)
    return store


def open_project(service: Any, directory: Path) -> str:
    """Open a project directory in a running service and return its id."""
    opened: dict[str, Any] = service.ok("POST", "/projects/open", json={"path": str(directory)})
    return str(opened["id"])


def navigation_project(service: Any, data_root: Path, project_id: str, **options: Any) -> str:
    """Build a navigation project under the data root and open it in the service."""
    build_navigation_project(data_root / project_id, project_id=project_id, **options)
    return open_project(service, data_root / project_id)


def add_target(
    service: Any,
    project_id: str,
    target_id: str = "T03",
    *,
    position_phantom_m: tuple[float, float, float] | None = None,
    volume_id: str = VOLUME_ID,
) -> dict[str, Any]:
    """Store a target at a phantom-frame position (by default a design bead) and return it."""
    position = design_target_m(target_id) if position_phantom_m is None else position_phantom_m
    reference = volume_id == VOLUME_ID
    stored: dict[str, Any] = service.ok(
        "POST",
        f"/projects/{project_id}/targets",
        status=201,
        json={
            "id": target_id,
            "label": f"Target {target_id}",
            "frame": FRAME_IMAGE_REFERENCE if reference else image_moving_frame(volume_id),
            "position_m": list(in_image(position)),
            "source_volume_id": volume_id,
        },
    )
    return dict(stored["target"])


# --------------------------------------------------------------------------------------
# Tracking
# --------------------------------------------------------------------------------------


def start_synthetic(service: Any, project_id: str, **body: Any) -> dict[str, Any]:
    """Start synthetic tracking and return the status document."""
    started: dict[str, Any] = service.ok(
        "POST", f"/projects/{project_id}/tracking/start", json={"source": "synthetic", **body}
    )
    return started


def tracking(service: Any, project_id: str) -> dict[str, Any]:
    """The tracking status document."""
    status: dict[str, Any] = service.ok("GET", f"/projects/{project_id}/tracking")
    return status


def navigation(
    service: Any, project_id: str, target_id: str | None = None, **parameters: Any
) -> dict[str, Any]:
    """The navigation state document."""
    if target_id is not None:
        parameters["target_id"] = target_id
    state: dict[str, Any] = service.ok(
        "GET", f"/projects/{project_id}/navigation", params=parameters
    )
    return state


def reason_codes(document: dict[str, Any]) -> set[str]:
    """The error codes of a navigation document's reasons."""
    return {reason["code"] for reason in document["reasons"]}


def record_sequence(
    root: Path,
    sequence_id: str,
    *,
    duration_s: float,
    step_at_s: float | None = None,
    step_m: tuple[float, float, float] = (0.03, 0.0, 0.0),
    cover_from_s: float | None = None,
    manifest: TrackingManifest | None = None,
) -> Path:
    """Record a short image sequence under ``root`` and return its observation directory.

    The phantom stands at the nominal pose. With ``step_at_s`` it jumps by ``step_m`` at
    that time; with ``cover_from_s`` the whole marker plate is covered from then on.
    """
    pose = nominal_pose()
    start = StartPose(position_m=tuple(float(value) for value in pose[:3, 3]))
    motion: Any = StaticMotion(start=start)
    if step_at_s is not None:
        motion = StepMotion(start=start, step_at_s=step_at_s, displacement_m=step_m)
    occlusions: tuple[OcclusionEpisode, ...] = ()
    if cover_from_s is not None:
        occlusions = (
            OcclusionEpisode(
                start_s=cover_from_s,
                end_s=duration_s + 1.0,
                region=OccluderRegion(u_min=0.0, v_min=0.0, u_max=1.0, v_max=1.0),
            ),
        )
    spec = SequenceSpec(
        id=sequence_id,
        description="A sequence recorded for a service test.",
        clean=step_at_s is None and cover_from_s is None,
        seed=5,
        duration_s=duration_s,
        motion=motion,
        occlusions=occlusions,
    )
    paths = write_sequence(manifest or tracking_manifest(), spec, root)
    return paths.observation_dir


def altered_tracking_manifest(path: Path, *, camera_shift_m: float, refresh_hash: bool) -> Path:
    """Write a tracking manifest whose camera stands ``camera_shift_m`` further along x.

    With ``refresh_hash`` the calibration fingerprint is recomputed, which gives a valid
    manifest with another calibration; without it the manifest is corrupted.
    """
    document = json.loads((MANIFESTS / "tracking_default.json").read_text(encoding="utf-8"))
    extrinsic = document["calibration"]["T_base_link_from_camera"]
    extrinsic["matrix"][0][3] += camera_shift_m
    extrinsic["version"] = int(extrinsic.get("version", 1)) + 1
    if refresh_hash:
        document["calibration_sha256"] = calibration_fingerprint(
            calibration_from_dict(document["calibration"])
        )
    path.write_text(json.dumps(document, indent=1), encoding="utf-8")
    return path


# --------------------------------------------------------------------------------------
# The stand-in bridge for a connection that is lost during an action
# --------------------------------------------------------------------------------------

_OUTAGE_REQUESTS = 100_000


def action_bridge(bridge_double_module: Any) -> Any:
    """A stand-in bridge that remembers which plan it ran and can lose its connection.

    It serves the documents recorded in the interface file, as its base does. It adds the
    id of the plan it executed last to its state document, as the real bridge does, and
    can drop every connection for a while.
    """

    class ActionBridge(bridge_double_module.BridgeDouble):  # type: ignore[misc]
        last_plan_id: str | None = None

        def __init__(self) -> None:
            super().__init__()
            # A test that fails before it closes the stand-in must still let pytest exit.
            self._thread.daemon = True

        def _executePlan(self, received: Any) -> tuple[int, Any]:
            status, document = super()._executePlan(received)
            if status == 202:
                self.last_plan_id = document["plan_id"]
            return status, document

        def _getState(self, received: Any) -> tuple[int, Any]:
            status, state = super()._getState(received)
            if self.last_plan_id is not None:
                state["execution"]["last_plan_id"] = self.last_plan_id
                state["execution"]["timing"]["plan_id"] = self.last_plan_id
            return status, state

        def lose_connection(self, *operations: str) -> None:
            """Drop every request of the given operations until :meth:`restore`."""
            for operation in operations or ("getState", "getHealth", "stopMotion"):
                for _ in range(_OUTAGE_REQUESTS):
                    self.fault(operation, "drop")

        def restore(self) -> None:
            """Answer again."""
            for queue in self._faults.values():
                queue.clear()

    return ActionBridge().start()
