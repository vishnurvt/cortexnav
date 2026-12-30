"""The benchmark manifest: every fixture, seed and case, frozen in one file.

``fixtures/manifests/benchmark_default.json`` is read here and nowhere else. It holds the
true transforms the fixtures are built from, so it is ground truth: the installed packages
never read it. Lengths are metres and angles radians.

Each part of the manifest carries a ``scale`` text that says over which sizes its checks
are made, which is what gives a threshold in metres its meaning.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import Field, ValidationError, model_validator
from typing_extensions import Self

from benchmarks.metrics import Array, axis_angle_matrix, rigid
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import CoreModel

__all__ = [
    "DEFAULT_MANIFEST_PATH",
    "MANIFEST_SCHEMA",
    "REPOSITORY_ROOT",
    "AcquisitionGrid",
    "BenchmarkManifest",
    "Box",
    "DegenerateCase",
    "FailureInjection",
    "FullStack",
    "ImageCase",
    "ImportGrid",
    "InvalidationCase",
    "LiveStack",
    "LoadedManifest",
    "Placement",
    "Pose",
    "Reach",
    "Refusal",
    "Robot",
    "Speed",
    "load_manifest",
]

MANIFEST_SCHEMA: Final = "cortexnav.benchmark_manifest"
REPOSITORY_ROOT: Final = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_PATH: Final = REPOSITORY_ROOT / "fixtures" / "manifests" / "benchmark_default.json"

Triple = tuple[float, float, float]
Mode = Literal["quick", "full"]


class Pose(CoreModel):
    """A rigid transform: a rotation by ``angle_rad`` about ``axis``, then a translation."""

    axis: Triple
    angle_rad: float
    translation_m: Triple

    def matrix(self) -> Array:
        """The 4x4 matrix, built with the benchmarks' own rotation formula."""
        return rigid(axis_angle_matrix(self.axis, self.angle_rad), self.translation_m)


class CoordinateAlgebra(CoreModel):
    """Random rigid transforms and points at the scale of the workcell."""

    seed: int
    transform_count: int = Field(ge=1)
    quick_transform_count: int = Field(ge=1)
    chain_count: int = Field(ge=1)
    quick_chain_count: int = Field(ge=1)
    points_per_transform: int = Field(ge=1)
    max_translation_m: float = Field(gt=0.0)
    max_point_m: float = Field(gt=0.0)
    scale: str


class ImportGrid(CoreModel):
    """An analytic voxel grid for the import check.

    ``axis_codes`` names the anatomical direction each index axis points to before the
    tilt, with the letters R, L, A, P, S, I. ``centre_m`` is the RAS position of the centre
    of the grid. ``dicom`` is false for a grid a classic DICOM series cannot hold.
    """

    id: str
    shape_ijk: tuple[int, int, int]
    spacing_m: Triple
    axis_codes: str = Field(pattern=r"^[RLAPSI]{3}$")
    tilt_axis: Triple
    tilt_angle_rad: float
    centre_m: Triple
    dicom: bool
    quick: bool


class ImageImport(CoreModel):
    """Landmark volumes on analytic grids, and the default phantom data set."""

    seed: int
    landmark_count: int = Field(ge=8)
    grids: tuple[ImportGrid, ...] = Field(min_length=1)
    scale: str


class OutlierCase(CoreModel):
    """Gross errors added to some fiducials: how many of how many, and how large."""

    fiducial_ids: tuple[str, ...]
    outlier_count: int = Field(ge=1)
    min_offset_m: float = Field(gt=0.0)
    max_offset_m: float = Field(gt=0.0)

    @property
    def fraction(self) -> float:
        """Share of the fiducials that carry a gross error."""
        return self.outlier_count / len(self.fiducial_ids)


class DegenerateCase(CoreModel):
    """A fiducial set that allows no trustworthy fit.

    ``shape`` is ``line``, ``plane``, ``three_points``, ``one_point`` or
    ``line_with_outliers``. ``noise_sigma_m`` is added to the image side per axis.
    """

    id: str
    shape: Literal["line", "plane", "three_points", "one_point", "line_with_outliers"]
    method: Literal["weighted_least_squares", "ransac_weighted_refinement"]
    point_count: int = Field(ge=1)
    noise_sigma_m: float = Field(ge=0.0)
    seed: int
    description: str


class PointRegistration(CoreModel):
    """Fiducial registration fixtures on the phantom's designed fiducials and targets."""

    T_phantom_from_image: Pose
    noise_sigma_m: float = Field(gt=0.0)
    seeds: tuple[int, ...] = Field(min_length=1)
    quick_seeds: tuple[int, ...] = Field(min_length=1)
    outliers: OutlierCase
    degenerate: tuple[DegenerateCase, ...] = Field(min_length=1)
    scale: str

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not set(self.quick_seeds) <= set(self.seeds):
            raise ValueError("quick_seeds must be taken from seeds")
        return self


class AcquisitionGrid(CoreModel):
    """The voxel grid of one rendered image; the fields of the phantom's acquisition."""

    shape_ijk: tuple[int, int, int]
    spacing_m: Triple
    axis_codes: str
    tilt_euler_xyz_rad: Triple
    fov_centre_m: Triple


class GridPair(CoreModel):
    """The fixed and the moving grid of one mode."""

    fixed: AcquisitionGrid
    moving: AcquisitionGrid


class CaptureRange(CoreModel):
    """The documented capture range the cases are held against, and where it is stated."""

    same_contrast_max_rotation_rad: float
    same_contrast_max_translation_m: float
    other_contrast_max_rotation_rad: float
    other_contrast_max_translation_m: float
    source: str


class ImageCase(CoreModel):
    """One image pair.

    The phantom is rendered in the fixed image at ``T_image_reference_from_phantom``. For
    the moving image it is turned by ``angle_rad`` about ``axis`` through its own centre
    and its centre is shifted by ``translation_m``, both in the reference frame. ``group``
    is ``capture_range`` or ``outside_capture_range``.
    """

    id: str
    group: Literal["capture_range", "outside_capture_range"]
    moving_modality: Literal["t1", "t2"]
    axis: Triple
    angle_rad: float
    translation_m: Triple
    fixed_noise_sigma: float = Field(ge=0.0)
    moving_noise_sigma: float = Field(ge=0.0)
    fixed_bias_amplitude: float = Field(ge=0.0)
    moving_bias_amplitude: float = Field(ge=0.0)
    seed: int
    quick: bool


class ImageRegistration(CoreModel):
    """Image pairs with a known rigid displacement."""

    T_image_reference_from_phantom: Pose
    grids: dict[Mode, GridPair]
    capture_range: CaptureRange
    cases: tuple[ImageCase, ...] = Field(min_length=1)
    scale: str

    @model_validator(mode="after")
    def _check(self) -> Self:
        limits = self.capture_range
        for case in self.cases:
            same = case.moving_modality == "t1"
            rotation = (
                limits.same_contrast_max_rotation_rad
                if same
                else limits.other_contrast_max_rotation_rad
            )
            shift = (
                limits.same_contrast_max_translation_m
                if same
                else limits.other_contrast_max_translation_m
            )
            length = sum(value**2 for value in case.translation_m) ** 0.5
            inside = abs(case.angle_rad) <= rotation and length <= shift
            if inside != (case.group == "capture_range"):
                raise ValueError(
                    f"image case {case.id} is declared {case.group} but its rotation of "
                    f"{case.angle_rad:g} rad and shift of {length:g} m say otherwise"
                )
        return self


class Tracking(CoreModel):
    """Which declared tracking sequences are run, offline and in real time."""

    sequences: tuple[str, ...] = Field(min_length=1)
    quick_sequences: tuple[str, ...] = Field(min_length=1)
    realtime_sequences: tuple[str, ...] = Field(min_length=1)
    quick_realtime_sequences: tuple[str, ...] = Field(min_length=1)
    poll_interval_s: float = Field(gt=0.0)
    scale: str


class Repetitions(CoreModel):
    """How often an operation is timed, after how many unmeasured warm-up runs."""

    repetitions: int = Field(ge=1)
    quick_repetitions: int = Field(ge=1)
    warmup: int = Field(ge=0)

    def count(self, mode: Mode) -> int:
        """Measured repetitions in the given mode."""
        return self.repetitions if mode == "full" else self.quick_repetitions


class Performance(CoreModel):
    """Repetition counts and warm-up policy of the timed operations."""

    image_import: Repetitions
    import_peak_memory: Repetitions
    point_registration: Repetitions
    image_registration: Repetitions
    image_registration_case: str
    tracking_realtime: Repetitions
    tracking_realtime_sequence: str
    project_save_reload: Repetitions
    warmup_policy: str


class LiveStack(CoreModel):
    """Where the suites that need real processes start them, and how long they wait.

    The ports and the ROS domain are the benchmarks' own, apart from those of the product
    and of the tests, so a run does not meet a service or a robot that is already there.
    """

    service_port: int = Field(ge=1024, le=65535)
    bridge_port: int = Field(ge=1024, le=65535)
    ros_domain: int = Field(ge=0, le=101)
    robot_start_timeout_s: int = Field(ge=1)
    tracking_seed: int
    attempts: int = Field(ge=1)
    policy: str


class Placement(CoreModel):
    """Where the simulated phantom stands: a shift of the workcell's nominal pose in
    ``base_link`` and a turn about the phantom's own z axis."""

    translation_m: Triple = (0.0, 0.0, 0.0)
    yaw_rad: float = 0.0


class Speed(CoreModel):
    """Shares of the joint velocity and acceleration limits a plan may use."""

    velocity_scaling: float = Field(gt=0.0, le=1.0)
    acceleration_scaling: float = Field(gt=0.0, le=1.0)


class Box(CoreModel):
    """A box obstacle in ``base_link``, added to the default workcell."""

    id: str
    size_m: Triple
    center_m: Triple


class Reach(CoreModel):
    """A target the pointer can be brought to.

    ``target_id`` names a target of the phantom design as it is annotated in the reference
    image. ``approach_direction`` is in the phantom frame, from the target outward; without
    it the product's default rule applies, and without ``standoff_m`` its default distance.
    """

    id: str
    description: str
    target_id: str
    phantom: Placement = Placement()
    approach_direction: Triple | None = None
    standoff_m: float | None = Field(default=None, gt=0.0)


class Refusal(CoreModel):
    """A request that must not lead to a plan, with the error code it must end with.

    The target is a target of the design or, for a place that is none, a position in the
    phantom frame. ``category`` is ``unreachable`` when the planner decides and ``invalid``
    when the request already fails the navigation rules.
    """

    id: str
    description: str
    category: Literal["unreachable", "invalid"]
    expected_code: str
    target_id: str | None = None
    target_position_phantom_m: Triple | None = None
    phantom: Placement = Placement()
    approach_direction: Triple | None = None
    standoff_m: float | None = Field(default=None, gt=0.0)
    obstacle: Box | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if (self.target_id is None) == (self.target_position_phantom_m is None):
            raise ValueError("give either target_id or target_position_phantom_m")
        return self


class StopCase(CoreModel):
    """Stopping a slow motion on its way from one declared target to another."""

    start: str
    towards: str
    repetitions: int = Field(ge=1)
    after_joint_travel_rad: float = Field(gt=0.0)


class InvalidationCase(CoreModel):
    """One thing that is changed between planning and execution."""

    change: Literal[
        "target",
        "registration",
        "calibration",
        "scene",
        "phantom_pose",
        "tracking_timeout",
    ]
    description: str
    expected_code: str


class Robot(CoreModel):
    """Scenarios run through the service, the bridge, MoveIt and the mock hardware."""

    repetitions: int = Field(ge=1)
    normal: Speed
    slow: Speed
    age_poll_interval_s: float = Field(gt=0.0)
    rest_observation_s: float = Field(gt=0.0)
    reachable: tuple[Reach, ...] = Field(min_length=5)
    refused: tuple[Refusal, ...] = Field(min_length=5)
    stop: StopCase
    invalidation: tuple[InvalidationCase, ...] = Field(min_length=1)
    invalidation_target: str
    scale: str

    @model_validator(mode="after")
    def _check(self) -> Self:
        names = [case.id for case in self.reachable] + [case.id for case in self.refused]
        if len(set(names)) != len(names):
            raise ValueError("robot scenario ids must be unique")
        reachable = {case.id for case in self.reachable}
        for name in (self.stop.start, self.stop.towards, self.invalidation_target):
            if name not in reachable:
                raise ValueError(f"{name!r} is not a reachable scenario")
        return self


class FullStack(CoreModel):
    """The normal and the interrupted run, and what is timed on the running service."""

    motion_target: str
    no_resume_observation_s: float = Field(gt=0.0)
    project_save: Repetitions
    project_reopen: Repetitions
    requests_idle: Repetitions
    requests_during_job: Repetitions
    request_interval_s: float = Field(gt=0.0)
    description: str


class FailureInjection(CoreModel):
    """How large the injected errors of the failure scenarios are."""

    swapped_fiducials: tuple[str, str]
    displaced_fiducial: str
    displacement_m: Triple
    collinear_spacing_m: float = Field(gt=0.0)
    nearly_collinear_offset_m: float = Field(gt=0.0)
    qform_shift_m: Triple
    slice_shift_m: float = Field(gt=0.0)
    image_case: str
    delivery_delay_s: float = Field(gt=0.0)
    marker_length_change_m: float = Field(gt=0.0)
    camera_shift_m: float = Field(gt=0.0)
    target_shift_m: Triple
    phantom_push_m: Triple
    motion_target: str
    description: str


class BenchmarkManifest(CoreModel):
    """The contents of ``benchmark_default.json``."""

    schema_name: Literal["cortexnav.benchmark_manifest"] = Field(alias="schema")
    schema_version: Literal[1]
    id: str
    description: str
    coordinate_algebra: CoordinateAlgebra
    image_import: ImageImport
    point_registration: PointRegistration
    image_registration: ImageRegistration
    tracking: Tracking
    performance: Performance
    live_stack: LiveStack
    robot: Robot
    full_stack: FullStack
    failure_scenarios: FailureInjection

    @model_validator(mode="after")
    def _check(self) -> Self:
        cases = {case.id for case in self.image_registration.cases}
        if self.failure_scenarios.image_case not in cases:
            raise ValueError("failure_scenarios.image_case names no image registration case")
        reachable = {case.id for case in self.robot.reachable}
        for name in (self.full_stack.motion_target, self.failure_scenarios.motion_target):
            if name not in reachable:
                raise ValueError(f"{name!r} is not a reachable robot scenario")
        return self

    def reach(self, scenario_id: str) -> Reach:
        """The reachable robot scenario with this id."""
        return next(case for case in self.robot.reachable if case.id == scenario_id)


class LoadedManifest(CoreModel):
    """A manifest with the raw document it was read from and that document's hash."""

    manifest: BenchmarkManifest
    document: dict[str, Any]
    sha256: str
    path: str


def load_manifest(path: str | Path | None = None) -> LoadedManifest:
    """Read and validate the benchmark manifest, by default the repository's own.

    Raises ``CortexNavError(NOT_FOUND)`` for a missing file and
    ``CortexNavError(INVALID_INPUT)`` naming the first field that does not validate.
    """
    source = Path(path) if path is not None else DEFAULT_MANIFEST_PATH
    try:
        raw = source.read_bytes()
    except OSError as exc:
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"The benchmark manifest {source.name} cannot be read: {exc}.",
            f"file:{source.name}",
        ) from exc
    try:
        document = json.loads(raw.decode("utf-8"))
        manifest = BenchmarkManifest.model_validate(document)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"]) or "manifest"
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The benchmark manifest {source.name} is not valid at {where}: {first['msg']}.",
            f"benchmark_manifest.{where}",
        ) from exc
    except ValueError as exc:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The benchmark manifest {source.name} is not JSON: {exc}.",
            f"file:{source.name}",
        ) from exc
    return LoadedManifest(
        manifest=manifest,
        document=document,
        sha256=hashlib.sha256(raw).hexdigest(),
        path=str(source),
    )
