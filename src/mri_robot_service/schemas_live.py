"""Request and response bodies of the tracking, navigation and robot routes.

Every length is in metres, every angle in radians and every duration in seconds. A field
ending in ``_monotonic_ns`` is a reading of the raw monotonic clock in nanoseconds; such
readings are comparable between the service, its tracking processes and the robot bridge on
one machine. A transform is named ``T_<parent_frame>_from_<child_frame>``: it maps
coordinates in the child frame into the parent frame.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, JsonValue

from mri_robot_core.geometry import WorkspaceReport
from mri_robot_core.models import (
    ApproachPose,
    ErrorInfo,
    Job,
    Point,
    Ray,
    RobotActionState,
    RobotPlan,
    Target,
    TrackingSample,
    Transform,
)
from mri_robot_core.navigation import ChainRow, PlanChange
from mri_robot_service.live.execution import ExecutionRecord
from mri_robot_service.schemas import ApiModel, Real, RobotBackendIdentity
from mri_robot_tracking.runner import RunnerStats

__all__ = [
    "CoverRegion",
    "DisplayFrame",
    "DisplayObject",
    "DisplayPose",
    "ExecutionStarted",
    "FrameMarker",
    "NavigationApproach",
    "NavigationDisplay",
    "NavigationSetup",
    "NavigationSetupRequest",
    "NavigationTarget",
    "NavigationTracking",
    "NavigationView",
    "PlanList",
    "PlanRequestBody",
    "PlanSubmitted",
    "PlanValidityView",
    "PlanView",
    "PoseInput",
    "RobotAction",
    "RobotJoints",
    "RobotView",
    "SampleSummary",
    "SetupEntry",
    "StopRequestBody",
    "StopView",
    "SyntheticConditions",
    "TrackingCalibrationIds",
    "TrackingFrameMarkers",
    "TrackingSamples",
    "TrackingSimulation",
    "TrackingStart",
    "TrackingStatus",
]

Vector3Real = tuple[Real, Real, Real]
Matrix4Real = tuple[
    tuple[Real, Real, Real, Real],
    tuple[Real, Real, Real, Real],
    tuple[Real, Real, Real, Real],
    tuple[Real, Real, Real, Real],
]

# --------------------------------------------------------------------------------------
# Navigation setup
# --------------------------------------------------------------------------------------


class NavigationSetupRequest(ApiModel):
    """Which manifests a project's navigation uses. A path left out takes the default."""

    workcell_path: str | None = Field(
        default=None,
        description="Absolute path of a workcell manifest under a configured data root. "
        "`null` takes the installation's default workcell.",
    )
    phantom_path: str | None = Field(
        default=None,
        description="Absolute path of a phantom design manifest under a configured data "
        "root. `null` takes the installation's default phantom design.",
    )
    tracking_manifest_path: str | None = Field(
        default=None,
        description="Absolute path of a tracking manifest (camera and board calibration, "
        "tracker thresholds) under a configured data root. `null` takes the default.",
    )


class SetupEntry(ApiModel):
    """One manifest of a navigation setup as the project stores it."""

    id: str = Field(description="The manifest's own identifier.")
    revision: int | None = Field(description="The manifest's own revision; `null` if it has none.")
    artifact_id: str = Field(description="The project artifact that holds the file.")
    sha256: str = Field(description="SHA-256 of the stored file.")
    origin: str = Field(description="`default` for the installation's manifest, `file` otherwise.")
    file_name: str
    calibration_sha256: str | None = Field(
        default=None,
        description="Fingerprint of the calibration; present for the tracking manifest.",
    )


class NavigationSetup(ApiModel):
    """The navigation setup of a project, or the reason it cannot be used."""

    project_id: str
    installed: bool = Field(description="True when the project records a setup.")
    usable: bool = Field(description="True when the stored setup loads and matches its hashes.")
    changed: bool | None = Field(
        default=None,
        description="Whether this request changed the project; `null` on a plain read.",
    )
    tracking_revision: int = Field(
        ge=0, description="Revision of the project's tracking configuration."
    )
    workcell: SetupEntry | None = None
    phantom: SetupEntry | None = None
    tracking_manifest: SetupEntry | None = None
    camera_calibration_id: str | None = None
    camera_calibration_version: int | None = None
    board_calibration_id: str | None = None
    board_calibration_version: int | None = None
    problem: ErrorInfo | None = Field(
        default=None, description="Why the setup is missing or cannot be used; `null` when usable."
    )


# --------------------------------------------------------------------------------------
# Tracking
# --------------------------------------------------------------------------------------


class PoseInput(ApiModel):
    """A rigid transform `T_<parent_frame>_from_<child_frame>`, translation in metres."""

    parent_frame: str = Field(examples=["base_link"])
    child_frame: str = Field(examples=["phantom"])
    matrix: Matrix4Real = Field(
        description="4x4 homogeneous matrix, row-major, for column vectors; the last row is "
        "`[0, 0, 0, 1]`.",
        examples=[[[1, 0, 0, 0.45], [0, 1, 0, 0.0], [0, 0, 1, 0.105], [0, 0, 0, 1]]],
    )


class CoverRegion(ApiModel):
    """A matt sheet over part of the marker plate, in plate coordinates from 0 to 1.

    `u` runs from the plate's left edge to its right edge and `v` from top to bottom.
    `0, 0, 1, 1` hides the whole plate.
    """

    u_min: Real = Field(ge=0, le=1)
    v_min: Real = Field(ge=0, le=1)
    u_max: Real = Field(ge=0, le=1)
    v_max: Real = Field(ge=0, le=1)


class SyntheticConditions(ApiModel):
    """Optical and sensor conditions of the synthetic camera."""

    defocus_sigma_px: Real = Field(default=0.6, ge=0, description="Gaussian blur in pixels.")
    exposure_s: Real = Field(default=0.0, ge=0, description="Shutter time in seconds.")
    noise_sigma: Real = Field(default=2.0, ge=0, description="Pixel noise in grey levels.")
    illumination_gradient: Real = Field(
        default=0.15, ge=-0.6, le=0.6, description="Relative brightness change across the image."
    )
    brightness: Real = Field(default=1.0, gt=0, le=2, description="Overall brightness factor.")


class TrackingStart(ApiModel):
    """Start camera tracking for a project.

    `synthetic` renders the calibrated marker board on a phantom that can be moved while
    the camera runs. `replay` plays a recorded image sequence at its recorded cadence.
    """

    source: Literal["synthetic", "replay"] = Field(description="Which camera source to run.")
    seed: int = Field(default=0, ge=0, description="Seed of the synthetic pixel noise.")
    conditions: SyntheticConditions | None = Field(
        default=None, description="Synthetic image conditions; `null` takes the defaults."
    )
    phantom_pose: PoseInput | None = Field(
        default=None,
        description="`T_base_link_from_phantom` at the start of a synthetic session, in "
        "metres. `null` places the phantom at the workcell's nominal pose.",
    )
    cover: CoverRegion | None = Field(
        default=None, description="Cover part of the synthetic marker plate from the start."
    )
    delivery_delay_s: Real = Field(
        default=0.0,
        ge=0,
        le=5,
        description="Hold every synthetic frame back by this many seconds after its "
        "acquisition. The frame keeps its acquisition time, so it arrives old.",
    )
    sequence_directory: str | None = Field(
        default=None,
        description="For `replay`: absolute path of a recorded sequence directory (the one "
        "that holds `sequence.json`) under a configured data root.",
    )
    loop: bool = Field(default=False, description="For `replay`: start over at the end.")
    sample_event_rate_hz: Real = Field(
        default=2.0,
        gt=0,
        le=10,
        description="Highest rate at which samples are published as `tracking.sample` events.",
    )


class TrackingSimulation(ApiModel):
    """Change the simulated world of a running synthetic tracking session."""

    phantom_pose: PoseInput | None = Field(
        default=None, description="Move the phantom to this `T_base_link_from_phantom`, metres."
    )
    duration_s: Real = Field(
        default=0.0, ge=0, le=60, description="Duration of the move in seconds; 0 is at once."
    )
    cover: CoverRegion | None = Field(
        default=None, description="Cover this part of the marker plate from now on."
    )
    clear_cover: bool = Field(default=False, description="Uncover the marker plate.")
    delivery_delay_s: Real | None = Field(
        default=None, ge=0, le=5, description="Hold frames back by this many seconds from now on."
    )


class SampleSummary(ApiModel):
    """One tracking sample without its matrices."""

    sequence: int
    source_frame_index: int | None
    valid: bool
    validity_reason: str
    validity_detail: str
    age_s: float = Field(description="Seconds since the frame was acquired, on the raw clock.")
    acquisition_utc: str
    acquisition_monotonic_ns: int
    processing_latency_s: float = Field(
        description="Seconds from the frame's acquisition to its finished sample."
    )
    quality: float | None = Field(description="Dimensionless quality from 0 to 1.")
    reprojection_error_px: float | None
    phantom_position_std_m: float | None = Field(
        description="Predicted standard deviation of the phantom origin, in metres."
    )
    visible_marker_count: int


class TrackingCalibrationIds(ApiModel):
    """The calibration a tracking session runs with."""

    camera_calibration_id: str
    board_calibration_id: str
    calibration_sha256: str
    setup_revision: int = Field(
        description="Revision of the project's tracking configuration when the session started."
    )


class TrackingStatus(ApiModel):
    """Whether tracking can be used now, and what the camera and tracker are doing."""

    project_id: str
    state: Literal["idle", "running", "ended", "stopped", "failed"] = Field(
        description="`idle`: never started in this service run. `ended`: the source "
        "delivered its last frame. `failed`: the source or the tracker failed."
    )
    session_id: str | None
    worker_pid: int | None = Field(
        description="Process id of the session's tracking process; `null` without a session."
    )
    source: dict[str, JsonValue] | None = Field(description="The request the session runs with.")
    started_utc: str | None
    stopped_utc: str | None
    stop_reason: str | None = Field(
        description="`requested`, `source_ended`, `source_error`, `setup_changed` or `shutdown`."
    )
    error: ErrorInfo | None = Field(description="The failure of a failed or forced stop.")
    usable: bool = Field(description="True when a pose that is recent enough is available.")
    age_s: float | None = Field(
        description="Age of the newest accepted sample in seconds; `null` without a sample."
    )
    max_age_s: float | None = Field(description="Age limit of the navigation rules, seconds.")
    reason: ErrorInfo | None = Field(description="Why tracking is not usable; `null` when it is.")
    evaluated_monotonic_ns: int
    latest: SampleSummary | None = Field(description="The newest processed sample, valid or not.")
    accepted: SampleSummary | None = Field(description="The newest accepted sample.")
    T_base_link_from_phantom: Transform | None = Field(
        description="Phantom pose of the newest accepted sample, in metres."
    )
    calibration: TrackingCalibrationIds | None
    statistics: RunnerStats | None = Field(description="Counts, update rates and latency.")
    simulation: dict[str, JsonValue] | None = Field(
        description="State of the simulation controls; `null` for a source without them."
    )


class TrackingSamples(ApiModel):
    """The newest tracking samples in full, with their matrices."""

    evaluated_monotonic_ns: int
    latest: TrackingSample | None
    accepted: TrackingSample | None
    rejected: TrackingSample | None = Field(
        description="The newest sample that speaks against the pose (seen but refused)."
    )


class FrameMarker(ApiModel):
    """One detected marker of the board."""

    id: int
    corners_px: list[tuple[float, float]] = Field(
        description="The four corners in pixels: top-left, top-right, bottom-right, "
        "bottom-left on the marker."
    )


class TrackingFrameMarkers(ApiModel):
    """The board markers detected in the newest camera image."""

    frame_index: int | None
    acquisition_utc: str
    acquisition_monotonic_ns: int
    age_s: float
    image_width_px: int
    image_height_px: int
    markers: list[FrameMarker]


# --------------------------------------------------------------------------------------
# Navigation
# --------------------------------------------------------------------------------------


class PlanValidityView(ApiModel):
    """A stored plan held against the present state."""

    plan_id: str
    state: RobotActionState
    valid: bool = Field(description="False once anything the plan depends on has changed.")
    executable: bool = Field(description="True when the plan may be executed now.")
    invalidations: list[ErrorInfo] = Field(
        description="Changes that end the plan, each with code `PLAN_INVALIDATED`."
    )
    blocks: list[ErrorInfo] = Field(
        description="Conditions that prevent execution now but can pass, such as stale tracking."
    )
    changes: list[PlanChange]
    phantom_translation_m: float | None = Field(
        description="How far the phantom is from its planned pose, in metres."
    )
    phantom_rotation_rad: float | None
    max_joint_delta_rad: float | None = Field(
        description="Largest difference between the robot's joints and the planned start."
    )


class NavigationTarget(ApiModel):
    """The target in the image, in the phantom and in the robot's base frame."""

    image: Target | None = Field(description="The stored target, in its image frame.")
    phantom: Point | None
    base_link: Point | None


class NavigationApproach(ApiModel):
    """Where the pointer goes: a standoff pose outside the phantom, aimed at the target."""

    standoff_m: float = Field(description="Distance of the tip from the surface, in metres.")
    approach_direction_phantom: Vector3Real = Field(
        description="Unit vector from the target outward, in `phantom`."
    )
    direction_source: str = Field(description="How the direction was chosen.")
    pose: ApproachPose | None = Field(
        description="The approach in `base_link`; `null` while the phantom pose is unknown."
    )
    pointer_ray: Ray | None = Field(description="Ray from the tip along its +z axis.")
    workspace: WorkspaceReport | None = Field(
        description="Geometric pre-check of the pose; a diagnostic only."
    )


class NavigationTracking(ApiModel):
    """The tracking assessment used for this navigation state."""

    usable: bool
    age_s: float | None
    reason: ErrorInfo | None


class NavigationView(ApiModel):
    """The navigation state of one target at one instant."""

    project_id: str
    target_id: str | None
    evaluated_monotonic_ns: int
    evaluated_utc: str
    valid: bool = Field(description="True when navigation to the target is valid now.")
    reasons: list[ErrorInfo] = Field(description="Every reason navigation is not valid.")
    chain: list[ChainRow] = Field(
        description="The frame chain from `base_link` to the image, one row per transform."
    )
    chain_complete: bool
    tracking: NavigationTracking
    T_base_link_from_phantom: Transform | None
    target: NavigationTarget
    approach: NavigationApproach | None
    plan: PlanValidityView | None = Field(
        description="Validity of the newest plan for this target; `null` when there is none."
    )


class DisplayPose(ApiModel):
    """Where a display object sits: `T_<parent_frame>_from_<child_frame>`, metres."""

    parent_frame: str
    child_frame: str = Field(description="The object's own frame, named after the object.")
    matrix: Matrix4Real


class DisplayObject(ApiModel):
    """One thing to draw. Its geometry is expressed in its own frame, in metres.

    A `box` has full side lengths `size_m` centred on its origin. A `mesh` has `vertices_m`
    and outward `triangles` and encloses the true surface within `max_deviation_m`. A
    `segment` runs from `start_m` to `end_m`.
    """

    id: str
    role: str = Field(
        description="`phantom_surface`, `phantom_base_plate`, `marker_plate`, `camera`, "
        "`camera_mount`, `table`, `obstacle` or `pointer_tool`."
    )
    kind: Literal["box", "mesh", "segment"]
    frame: str = Field(description="The frame the object moves with.")
    pose: DisplayPose
    size_m: Vector3Real | None = None
    vertices_m: list[Vector3Real] | None = None
    triangles: list[tuple[int, int, int]] | None = None
    start_m: Vector3Real | None = None
    end_m: Vector3Real | None = None
    max_deviation_m: float = Field(
        ge=0, description="How far the drawn surface may lie outside the true one, in metres."
    )


class DisplayFrame(ApiModel):
    """A transform that places a frame of the display, with its validity."""

    name: str
    parent_frame: str
    child_frame: str
    transform: Transform | None
    valid: bool
    source: str
    reason: str | None


class NavigationDisplay(ApiModel):
    """What to draw for navigation: objects in their frames and the transforms between them."""

    project_id: str
    evaluated_monotonic_ns: int
    mesh_max_deviation_m: float = Field(
        description="The mesh tolerance that was asked for, in metres."
    )
    objects: list[DisplayObject]
    frames: list[DisplayFrame]


# --------------------------------------------------------------------------------------
# Robot
# --------------------------------------------------------------------------------------


class RobotJoints(ApiModel):
    """Joint positions in radians and velocities in radians per second."""

    joint_names: list[str]
    positions_rad: list[float]
    velocities_rad_s: list[float]
    age_s: float | None = Field(description="Age of the joint state at the bridge, seconds.")


class RobotAction(ApiModel):
    """The bridge's execution state machine."""

    state: RobotActionState
    active_plan_id: str | None
    last_plan_id: str | None
    last_error_code: str | None
    last_message: str


class RobotView(ApiModel):
    """The robot as the bridge reports it. An unreachable bridge is a state, not an error."""

    project_id: str
    bridge_url: str
    available: bool = Field(description="True when the bridge answered.")
    problem: ErrorInfo | None = Field(description="Why the bridge could not be asked.")
    observed_age_s: float = Field(description="Seconds since the bridge was asked.")
    ready: bool | None = Field(description="The bridge's readiness; `null` when unavailable.")
    not_ready_reasons: list[str]
    backend: RobotBackendIdentity | None = Field(
        description="Identity of the hardware backend, with the bridge's statement that it "
        "is a simulation on mock hardware."
    )
    joints: RobotJoints | None
    tcp: Transform | None = Field(description="`T_base_link_from_pointer_tip`, in metres.")
    scene_loaded: bool | None
    scene_revision: str | None
    action: RobotAction | None
    execution: ExecutionRecord | None = Field(
        description="The motion this service supervises now; `null` when there is none."
    )


class PlanRequestBody(ApiModel):
    """Request a motion plan to the standoff pose of a target."""

    target_id: str = Field(description="The target to point at.")
    standoff_m: Annotated[float, Field(gt=0, le=0.5)] | None = Field(
        default=None,
        description="Distance of the pointer tip from the phantom surface in metres; "
        "`null` takes the workcell's default.",
    )
    approach_direction: Vector3Real | None = Field(
        default=None,
        description="Unit vector in `phantom` from the target outward; `null` lets the "
        "default rule choose.",
    )
    planner_id: str | None = Field(default=None, description="A planner the bridge offers.")
    planning_time_s: Annotated[float, Field(ge=0.05, le=60)] | None = Field(
        default=None, description="Planning budget in seconds."
    )
    planning_attempts: Annotated[int, Field(ge=1, le=32)] | None = None
    velocity_scaling: Annotated[float, Field(ge=0.001, le=1)] | None = Field(
        default=None, description="Fraction of the joint velocity limits to use."
    )
    acceleration_scaling: Annotated[float, Field(ge=0.001, le=1)] | None = None


class PlanSubmitted(ApiModel):
    """The planning job that was queued and the id its plan will have."""

    job: Job
    plan_id: str


class PlanView(ApiModel):
    """A stored plan with its invalidation mark and the record of its execution."""

    plan: RobotPlan
    invalidated_reason: str | None
    execution: ExecutionRecord | None
    validity: PlanValidityView | None = Field(
        default=None, description="Present when the plan was checked for this response."
    )


class PlanList(ApiModel):
    """The plans of a project, newest first."""

    plans: list[PlanView]


class ExecutionStarted(ApiModel):
    """The execute request was accepted and the motion is supervised."""

    plan_id: str
    state: RobotActionState
    execution: ExecutionRecord


class StopRequestBody(ApiModel):
    """A stop request."""

    reason: str | None = Field(
        default=None, max_length=200, description="A short note stored with the stop."
    )


class StopView(ApiModel):
    """What the bridge answered to a stop request.

    The stop is complete when the action state reads `STOPPED`, not when this answer
    arrives. The acknowledgement and at-rest times appear in the robot state and in the
    plan's execution record once the bridge reports them.
    """

    accepted: bool = Field(description="False when nothing was running at the bridge.")
    bridge_state: RobotActionState
    bridge_active_plan_id: str | None
    plan_id: str | None = Field(description="The project plan whose execution was stopped.")
    requested_monotonic_ns: int = Field(description="When the service sent the request.")
    bridge_requested_monotonic_ns: int | None
    acknowledged_monotonic_ns: int | None
    at_rest_monotonic_ns: int | None
    message: str
    execution: ExecutionRecord | None
