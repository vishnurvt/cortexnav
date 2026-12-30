"""Typed client for the robot bridge's HTTP interface, version 1.

The interface is defined in ``interfaces/robot_bridge_v1.yaml``. This module mirrors it:
one method per operation, one model per document. The bridge serves a simulated robot on
mock hardware; the client only ever talks to a loopback address.

Frames and units are those of the interface. A pose is a 4x4 homogeneous matrix in row-major
order for column vectors, named ``T_<parent_frame>_from_<child_frame>``, with translation in
metres. Angles are radians and durations are seconds. Fields ending in ``_mono_raw_ns`` are
readings of ``CLOCK_MONOTONIC_RAW`` in nanoseconds and are comparable with
:func:`mri_robot_core.clock.monotonic_ns` on the same machine.

Failures
--------
Every failure is a :class:`~mri_robot_core.errors.CortexNavError`.

* The bridge cannot be reached, does not answer in time, or answers with something that is
  not the version 1 interface: ``BRIDGE_UNAVAILABLE``. ``details["reason"]`` is
  ``"connection_failed"``, ``"no_answer"`` or ``"unexpected_response"``.
* The bridge refuses the request: the bridge's code is mapped to a CortexNav code (see
  :data:`BRIDGE_CODE_MAP`), and its message, affected field, recoverable flag and action are
  kept as the bridge wrote them. ``details`` holds ``bridge_code``, ``http_status`` and
  ``operation``, and under ``bridge`` whatever the bridge sent next to the error (the plan
  document of a failed plan, the scene revision in force, the execution state).

Repeating requests
------------------
A request that changes nothing in the bridge (health, state, robot model, events) is
repeated after any transport failure. Replacing the scene and stopping are repeated only
when no connection could be made, which means the bridge never saw the request. Planning
and executing are never repeated: when such a request fails after it was sent, the error
says that the bridge may have received it, and the caller reads the state before deciding.
"""

from __future__ import annotations

import re
import time
from collections.abc import Mapping
from enum import Enum
from types import TracebackType
from typing import Annotated, Any, Final, Literal, TypeVar
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from mri_robot_core.clock import monotonic_ns, ns_to_s
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_service.config import is_loopback_host
from mri_robot_service.logging_setup import get_logger

__all__ = [
    "BRIDGE_API_VERSION",
    "BRIDGE_CODE_MAP",
    "BoxObject",
    "BridgeBackend",
    "BridgeClient",
    "BridgeEvent",
    "BridgeEventPage",
    "BridgeExecution",
    "BridgeExecutionState",
    "BridgeExecutionTiming",
    "BridgeHealth",
    "BridgePlan",
    "BridgeRobotModel",
    "BridgeState",
    "BridgeTransform",
    "CylinderObject",
    "ExecuteAccepted",
    "MeshObject",
    "PlanRequest",
    "SceneRequest",
    "SceneResult",
    "SphereObject",
    "StopResult",
    "TransformInput",
]

BRIDGE_API_VERSION: Final = "v1"
_AFFECTED: Final = "robot_bridge"
_DEFAULT_PLANNING_TIME_S: Final = 2.0
_EVENTS_TIMEOUT_MAX_S: Final = 30.0
_IDENTIFIER_PATTERN: Final = r"^[A-Za-z0-9_.:-]{1,64}$"

BRIDGE_CODE_MAP: Final[Mapping[str, ErrorCode]] = {
    "INVALID_INPUT": ErrorCode.INVALID_INPUT,
    "NOT_FOUND": ErrorCode.NOT_FOUND,
    "METHOD_NOT_ALLOWED": ErrorCode.INTERNAL,
    "PAYLOAD_TOO_LARGE": ErrorCode.INVALID_INPUT,
    "ROBOT_NOT_READY": ErrorCode.ROBOT_NOT_READY,
    "ROBOT_BUSY": ErrorCode.INVALID_STATE,
    "BRIDGE_UNAVAILABLE": ErrorCode.BRIDGE_UNAVAILABLE,
    "SCENE_REVISION_MISMATCH": ErrorCode.REVISION_CONFLICT,
    "SCENE_REJECTED": ErrorCode.SCENE_NOT_LOADED,
    "TARGET_UNREACHABLE": ErrorCode.TARGET_UNREACHABLE,
    "PLAN_NOT_FOUND": ErrorCode.NOT_FOUND,
    "PLAN_INVALIDATED": ErrorCode.PLAN_INVALIDATED,
    "EXECUTION_FAILED": ErrorCode.INTERNAL,
    "INTERNAL_ERROR": ErrorCode.INTERNAL,
}
"""The CortexNav code each bridge code becomes. The bridge's own code stays in the details."""

_log = get_logger("cortexnav.bridge")

# --------------------------------------------------------------------------------------
# Value types
# --------------------------------------------------------------------------------------

Finite = Annotated[float, Field(allow_inf_nan=False)]
Row4 = tuple[Finite, Finite, Finite, Finite]
Matrix4 = tuple[Row4, Row4, Row4, Row4]
Vector3 = tuple[Finite, Finite, Finite]
BridgeIdentifier = Annotated[str, StringConstraints(pattern=_IDENTIFIER_PATTERN)]
SceneRevision = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.:-]{1,128}$")]
LengthM = Annotated[float, Field(gt=0.0, le=10.0, allow_inf_nan=False)]
Convention = Literal["column_vector_T_parent_from_child"]


class BridgeExecutionState(str, Enum):
    """State of the bridge's execution state machine."""

    PLANNING = "PLANNING"
    READY = "READY"
    EXECUTING = "EXECUTING"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    SUCCEEDED = "SUCCEEDED"
    ABORTED = "ABORTED"
    UNKNOWN = "UNKNOWN"


class _Document(BaseModel):
    """A document the bridge sends. Members this client does not know are ignored."""

    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)


class _Request(BaseModel):
    """A document this client sends. It can only hold what the interface defines."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    def to_body(self) -> dict[str, Any]:
        """Return the JSON body: interface names, members that were left out omitted."""
        return self.model_dump(mode="json", by_alias=True, exclude_none=True)


# --------------------------------------------------------------------------------------
# Documents of the bridge
# --------------------------------------------------------------------------------------


class BridgeTransform(_Document):
    """``T_<parent_frame>_from_<child_frame>``: row-major 4x4, translation in metres."""

    parent_frame: str
    child_frame: str
    convention: Convention
    translation_unit: Literal["m"]
    matrix: Matrix4

    @property
    def name(self) -> str:
        """The transform's name, ``T_<parent_frame>_from_<child_frame>``."""
        return f"T_{self.parent_frame}_from_{self.child_frame}"


class BridgeStamp(_Document):
    """When something happened: ROS time for reading logs, raw monotonic time for ages."""

    ros_time_s: float | None
    mono_raw_ns: int


class BridgeRos(_Document):
    """The ROS environment of the robot stack."""

    distro: str
    domain_id: int
    localhost_only: bool
    rmw_implementation: str


class BridgeHardwareBlock(_Document):
    """One ros2_control hardware block of the loaded robot description."""

    name: str
    type: str
    plugin: str


class BridgeHardwareComponent(BridgeHardwareBlock):
    """One hardware component the controller manager loaded."""

    state: str


class BridgeBackend(_Document):
    """Which hardware the stack runs on, and whether it is verified as the mock plugin."""

    expected_hardware_plugin: str
    hardware_plugin: str | None
    verified: bool
    violation: bool
    check_complete: bool
    detail: str
    description_hardware: tuple[BridgeHardwareBlock, ...]
    hardware_components: tuple[BridgeHardwareComponent, ...]


class BridgeNode(_Document):
    """Liveness of the MoveIt bridge node behind the adapter. ``status_age_s`` is seconds."""

    available: bool
    ready: bool
    instance_id: str | None
    status_age_s: float | None
    backend_verified: bool


class BridgeController(_Document):
    """A ros2_control controller and its state."""

    name: str
    type: str
    state: str


class BridgeHealth(_Document):
    """Readiness of the robot stack. ``ready`` is true only with verified mock hardware."""

    status: Literal["ok"]
    api_version: Literal["v1"]
    ready: bool
    not_ready_reasons: tuple[str, ...]
    ros: BridgeRos
    backend: BridgeBackend
    simulation: str
    bridge: BridgeNode
    move_group_ready: bool
    controllers_ready: bool
    controllers: tuple[BridgeController, ...]
    active_controllers: tuple[str, ...]
    robot_state_known: bool
    scene_loaded: bool
    planner_ids: tuple[str, ...]
    event_stream_id: str


class BridgeExecutionTiming(_Document):
    """Times of the last execution; a member is ``None`` until its moment has passed.

    ``stop_latency_s`` runs from the stop request to the acknowledgement by the execution
    action; ``stop_to_rest_s`` from the stop request to the robot at rest. They are times of
    a kinematic simulation.
    """

    plan_id: str | None
    trajectory_duration_s: float | None
    started_mono_raw_ns: int | None
    finished_mono_raw_ns: int | None
    duration_s: float | None
    stop_requested: bool
    stop_requested_mono_raw_ns: int | None
    stop_acknowledged_mono_raw_ns: int | None
    stop_latency_s: float | None
    motion_ceased_mono_raw_ns: int | None
    stop_to_rest_s: float | None
    controller_goal_status: int | None
    controller_goal_terminal_mono_raw_ns: int | None


class BridgeExecution(_Document):
    """The execution state machine and the last execution."""

    state: BridgeExecutionState
    active_plan_id: str | None
    last_plan_id: str | None
    last_error_code: str | None
    last_message: str
    timing: BridgeExecutionTiming


class BridgeState(_Document):
    """Joint state (radians, radians per second), link poses, execution and scene revision."""

    stamp: BridgeStamp
    robot_state_known: bool
    joint_state_age_s: float | None
    joint_state_mono_raw_ns: int | None
    joint_names: tuple[str, ...]
    joint_positions: tuple[Finite, ...]
    joint_velocities: tuple[Finite, ...]
    tip: BridgeTransform | None = Field(alias="T_base_link_from_pointer_tip")
    link_transforms: dict[str, BridgeTransform]
    execution: BridgeExecution
    scene_loaded: bool
    scene_revision: str | None
    scene_object_ids: tuple[str, ...]
    stored_plan_ids: tuple[str, ...]
    latest_event_seq: int


class BridgeLinkMesh(_Document):
    """A collision mesh of a link; ``transform`` is ``T_<link>_from_mesh``."""

    path: str
    exists: bool
    format: str
    source: Literal["collision"]
    unit: Literal["m"]
    scale: Vector3
    transform: BridgeTransform = Field(alias="T_link_from_mesh")


class BridgeLink(_Document):
    """A link of the robot model with its collision meshes."""

    name: str
    meshes: tuple[BridgeLinkMesh, ...]


class BridgeJointLimits(_Document):
    """URDF limits: radians (or metres) and radians per second (or metres per second)."""

    lower: float
    upper: float
    velocity: float


class BridgeJoint(_Document):
    """A joint of the robot model."""

    name: str
    type: str
    parent_link: str
    child_link: str
    limits: BridgeJointLimits | None = None


class BridgeToolCalibration(_Document):
    """The tool calibration file and whether the loaded robot description agrees with it."""

    calibration_id: str
    calibration_version: str
    kind: str
    source_file: str
    pointing_axis_in_pointer_tip: Vector3
    transform: BridgeTransform = Field(alias="T_tool0_from_pointer_tip")
    consistent_with_loaded_urdf: bool


class BridgeJointConfiguration(_Document):
    """Joint positions in radians, in the order of ``joint_names``."""

    joint_names: tuple[str, ...]
    joint_positions: tuple[Finite, ...]


class BridgeRobotModel(_Document):
    """Links, collision meshes, joints, tool calibration and home configuration."""

    robot_name: str
    base_frame: str
    tip_frame: str
    flange_frame: str
    urdf_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    link_names: tuple[str, ...]
    links: tuple[BridgeLink, ...]
    joints: tuple[BridgeJoint, ...]
    movable_joint_names: tuple[str, ...]
    hardware: tuple[BridgeHardwareBlock, ...]
    tool_calibration: BridgeToolCalibration
    home: BridgeJointConfiguration


class SceneResult(_Document):
    """The scene in force after a scene request."""

    scene_revision: str
    applied: Literal[True]
    changed: bool
    object_ids: tuple[str, ...]
    invalidated_plan_ids: tuple[str, ...]
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class BridgePlanParameters(_Document):
    """The planning parameters that were used, defaults filled in."""

    planner_id: str
    planning_time_s: float
    planning_attempts: int
    velocity_scaling: float
    acceleration_scaling: float
    position_tolerance_m: float
    orientation_tolerance_rad: float


class BridgePlanOutcome(_Document):
    """What MoveIt answered and what was tried."""

    success: bool
    moveit_error_code: str | None
    moveit_error_value: int | None
    failure_stage: Literal["validation", "readiness", "planning", "verification"] | None
    goal_strategy: Literal["seeded_ik_joint_goal", "pose_constraint_goal"] | None
    diagnostics: tuple[str, ...]


class BridgePlanTiming(_Document):
    """``planning_duration_s`` is the whole request in the bridge node, on the raw clock."""

    planning_duration_s: float
    moveit_planning_time_s: float


class BridgeTrajectoryPoint(_Document):
    """Radians, radians per second, radians per second squared; time in seconds."""

    positions: tuple[Finite, ...]
    velocities: tuple[Finite, ...]
    accelerations: tuple[Finite, ...]
    time_from_start: float


class BridgeTrajectory(_Document):
    """A joint trajectory; ``duration_s`` is the time of the last point."""

    joint_names: tuple[str, ...]
    points: tuple[BridgeTrajectoryPoint, ...]
    duration_s: float


class BridgePlannedTip(_Document):
    """Where the last trajectory point puts ``pointer_tip`` and how far that is from the target."""

    transform: BridgeTransform = Field(alias="T_base_link_from_pointer_tip")
    position_error_m: float
    orientation_error_rad: float


class BridgePlan(_Document):
    """A stored plan with its target, start state, scene revision and trajectory."""

    plan_id: str
    outcome: BridgePlanOutcome
    target: BridgeTransform
    parameters: BridgePlanParameters
    scene_revision: str
    start_state: BridgeJointConfiguration
    timing: BridgePlanTiming
    trajectory: BridgeTrajectory
    planned_tip: BridgePlannedTip
    created: BridgeStamp


class ExecuteAccepted(_Document):
    """The execution has started; follow it through the state or the events."""

    plan_id: str
    accepted: Literal[True]
    state: BridgeExecutionState
    trajectory_duration_s: float


class StopResult(_Document):
    """Answer to a stop request. ``accepted`` is false when nothing was running."""

    accepted: bool
    state: BridgeExecutionState
    active_plan_id: str | None
    stop_requested_mono_raw_ns: int | None
    message: str


class BridgeEvent(_Document):
    """One event of the bridge node or the adapter, numbered by the adapter."""

    seq: int = Field(ge=1)
    type: str
    source: Literal["bridge", "adapter"]
    state: BridgeExecutionState | None
    previous_state: BridgeExecutionState | None
    plan_id: str | None
    scene_revision: str | None
    error_code: str | None
    message: str
    data: dict[str, Any]
    bridge_seq: int | None
    bridge_instance_id: str | None
    stamp: BridgeStamp


class BridgeEventPage(_Document):
    """Events after a cursor, in order of ``seq``, with what the cursor may have missed."""

    stream_id: str
    events: tuple[BridgeEvent, ...]
    latest_seq: int
    oldest_retained_seq: int
    cursor_reset: bool
    missed_events: bool
    more: bool
    timed_out: bool


class _BridgeErrorBody(_Document):
    code: str
    message: str = Field(min_length=1)
    affected: str = Field(min_length=1)
    recoverable: bool
    action: str


# --------------------------------------------------------------------------------------
# Requests
# --------------------------------------------------------------------------------------


class TransformInput(_Request):
    """``T_<parent_frame>_from_<child_frame>`` in a request; the bridge requires it rigid."""

    parent_frame: str = Field(min_length=1)
    child_frame: str = Field(min_length=1)
    convention: Convention = "column_vector_T_parent_from_child"
    translation_unit: Literal["m"] = "m"
    matrix: Matrix4


class BoxObject(_Request):
    """A box with side lengths in metres along its x, y and z, centred on its origin."""

    id: BridgeIdentifier
    type: Literal["box"] = "box"
    pose: TransformInput
    size_m: tuple[LengthM, LengthM, LengthM]
    allowed_base_contact: bool = False


class CylinderObject(_Request):
    """A cylinder along its z axis, centred on its origin; metres."""

    id: BridgeIdentifier
    type: Literal["cylinder"] = "cylinder"
    pose: TransformInput
    radius_m: LengthM
    height_m: LengthM
    allowed_base_contact: bool = False


class SphereObject(_Request):
    """A sphere centred on its origin; radius in metres."""

    id: BridgeIdentifier
    type: Literal["sphere"] = "sphere"
    pose: TransformInput
    radius_m: LengthM
    allowed_base_contact: bool = False


class MeshObject(_Request):
    """A triangle mesh; vertices in the object frame, metres."""

    id: BridgeIdentifier
    type: Literal["mesh"] = "mesh"
    pose: TransformInput
    vertices_m: tuple[Vector3, ...] = Field(min_length=4, max_length=200_000)
    triangles: tuple[tuple[int, int, int], ...] = Field(min_length=4, max_length=400_000)
    allowed_base_contact: bool = False


SceneObject = Annotated[
    BoxObject | CylinderObject | SphereObject | MeshObject, Field(discriminator="type")
]


class SceneRequest(_Request):
    """The whole collision scene, in ``base_link``. Objects not listed are removed."""

    scene_revision: SceneRevision
    frame_id: Literal["base_link"] = "base_link"
    objects: tuple[SceneObject, ...] = Field(max_length=64)


class PlanRequest(_Request):
    """A request to plan ``pointer_tip`` to ``target`` (``T_base_link_from_pointer_tip``).

    Members left as ``None`` take the bridge's defaults. Times are seconds, the position
    tolerance is metres and the orientation tolerance radians.
    """

    target: TransformInput
    plan_id: BridgeIdentifier | None = None
    scene_revision: SceneRevision | None = None
    planner_id: BridgeIdentifier | None = None
    planning_time_s: float | None = Field(default=None, ge=0.05, le=60.0)
    planning_attempts: int | None = Field(default=None, ge=1, le=32)
    velocity_scaling: float | None = Field(default=None, ge=0.001, le=1.0)
    acceleration_scaling: float | None = Field(default=None, ge=0.001, le=1.0)
    position_tolerance_m: float | None = Field(default=None, ge=0.00001, le=0.01)
    orientation_tolerance_rad: float | None = Field(default=None, ge=0.0001, le=0.1)


# --------------------------------------------------------------------------------------
# The client
# --------------------------------------------------------------------------------------

D = TypeVar("D", bound=_Document)
_Repeat = Literal["always", "unsent", "never"]


class BridgeClient:
    """Calls the robot bridge at ``base_url``, which must be an http loopback address.

    ``connect_timeout_s`` bounds the connection attempt and ``timeout_s`` the wait for an
    answer; planning adds its planning budget, a scene request waits ``scene_timeout_s`` and
    an event long-poll adds its own ``timeout_s``. ``retries`` is how often a request that
    may be repeated is sent again, ``retry_backoff_s`` later each time. All in seconds.

    The client is safe to share between threads. Close it, or use it as a context manager.
    """

    def __init__(
        self,
        base_url: str,
        *,
        connect_timeout_s: float = 0.5,
        timeout_s: float = 5.0,
        scene_timeout_s: float = 30.0,
        retries: int = 2,
        retry_backoff_s: float = 0.05,
    ) -> None:
        parts = urlsplit(base_url)
        if parts.scheme != "http" or parts.hostname is None or not is_loopback_host(parts.hostname):
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"The robot bridge address must be an http URL on loopback; got {base_url!r}.",
                "settings.bridge_url",
                action="Set the bridge URL to a loopback address such as http://127.0.0.1:8766.",
            )
        if min(connect_timeout_s, timeout_s, scene_timeout_s) <= 0 or retries < 0:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                "Bridge timeouts must be positive and the retry count must not be negative.",
                "settings.bridge_timeout_s",
            )
        self._base_url = base_url.rstrip("/")
        self._connect_timeout_s = connect_timeout_s
        self._timeout_s = timeout_s
        self._scene_timeout_s = scene_timeout_s
        self._retries = retries
        self._retry_backoff_s = retry_backoff_s
        # ``trust_env=False`` keeps proxy settings of the environment away from loopback.
        self._http = httpx.Client(
            base_url=self._base_url,
            trust_env=False,
            follow_redirects=False,
            headers={"Accept": "application/json"},
        )

    @property
    def base_url(self) -> str:
        """The address of the bridge."""
        return self._base_url

    def close(self) -> None:
        """Close the connections."""
        self._http.close()

    def __enter__(self) -> BridgeClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    # ------------------------------------------------------------------ operations

    def health(self, *, probe_timeout_s: float | None = None) -> BridgeHealth:
        """Readiness of the robot stack and identity of the hardware backend.

        With ``probe_timeout_s`` the request is a quick probe: that many seconds for the
        connection and for the answer, and no repeat.
        """
        if probe_timeout_s is None:
            return self._call("getHealth", "GET", "/v1/health", BridgeHealth)
        return self._call(
            "getHealth",
            "GET",
            "/v1/health",
            BridgeHealth,
            connect_timeout_s=probe_timeout_s,
            read_timeout_s=probe_timeout_s,
            repeat="never",
        )

    def state(self) -> BridgeState:
        """Joint state, link poses, execution state and scene revision."""
        return self._call("getState", "GET", "/v1/state", BridgeState)

    def robot_model(self) -> BridgeRobotModel:
        """Links, collision meshes, joints, tool calibration and home configuration."""
        return self._call("getRobotModel", "GET", "/v1/robot_model", BridgeRobotModel)

    def put_scene(self, scene: SceneRequest) -> SceneResult:
        """Replace the collision scene. A new revision invalidates every stored plan."""
        return self._call(
            "putScene",
            "PUT",
            "/v1/scene",
            SceneResult,
            body=scene.to_body(),
            read_timeout_s=self._scene_timeout_s,
            repeat="unsent",
        )

    def create_plan(self, request: PlanRequest) -> BridgePlan:
        """Plan a collision-free motion to a pose and store the plan. Never repeated.

        A pose that cannot be reached, or only in collision, raises ``TARGET_UNREACHABLE``
        with the bridge's plan document under ``details["bridge"]``.
        """
        budget_s = (request.planning_time_s or _DEFAULT_PLANNING_TIME_S) * (
            request.planning_attempts or 1
        )
        return self._call(
            "createPlan",
            "POST",
            "/v1/plans",
            BridgePlan,
            body=request.to_body(),
            read_timeout_s=self._timeout_s + budget_s,
            repeat="never",
        )

    def execute_plan(self, plan_id: str) -> ExecuteAccepted:
        """Start executing a stored plan. Answers when the motion has started. Never repeated."""
        _require_identifier(plan_id)
        return self._call(
            "executePlan",
            "POST",
            f"/v1/plans/{plan_id}/execute",
            ExecuteAccepted,
            success=(202,),
            repeat="never",
        )

    def stop(self, reason: str | None = None) -> StopResult:
        """Ask the bridge to stop the running execution. Answers at once.

        ``accepted`` is false when nothing was running. The stop is complete when the state
        reads ``STOPPED``, not when this method returns.
        """
        return self._call(
            "stopMotion",
            "POST",
            "/v1/stop",
            StopResult,
            body=None if reason is None else {"reason": reason},
            success=(200, 202),
            repeat="unsent",
        )

    def events(self, after: int = 0, timeout_s: float = 0.0) -> BridgeEventPage:
        """Events with a sequence number above ``after``.

        With none available the bridge waits up to ``timeout_s`` seconds (at most 30) for the
        first one.
        """
        if after < 0 or not 0.0 <= timeout_s <= _EVENTS_TIMEOUT_MAX_S:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                "An event request needs a cursor of at least 0 and a wait between 0 and 30 s; "
                f"got after={after} and timeout_s={timeout_s}.",
                "after" if after < 0 else "timeout_s",
            )
        return self._call(
            "getEvents",
            "GET",
            "/v1/events",
            BridgeEventPage,
            query={"after": after, "timeout_s": timeout_s},
            read_timeout_s=self._timeout_s + timeout_s,
        )

    # ------------------------------------------------------------------ transport

    def _call(
        self,
        operation: str,
        method: str,
        path: str,
        document: type[D],
        *,
        body: dict[str, Any] | None = None,
        query: dict[str, Any] | None = None,
        success: tuple[int, ...] = (200,),
        connect_timeout_s: float | None = None,
        read_timeout_s: float | None = None,
        repeat: _Repeat = "always",
    ) -> D:
        """Send one request, repeat it where that is allowed, and return the typed answer."""
        read_s = self._timeout_s if read_timeout_s is None else read_timeout_s
        timeout = httpx.Timeout(
            read_s,
            connect=self._connect_timeout_s if connect_timeout_s is None else connect_timeout_s,
        )
        attempts = 1 if repeat == "never" else 1 + self._retries
        started = monotonic_ns()
        attempt = 0
        while True:
            attempt += 1
            try:
                response = self._http.request(
                    method, path, json=body, params=query, timeout=timeout
                )
            except httpx.TransportError as exc:
                unsent = isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout))
                may_repeat = repeat == "always" or (repeat == "unsent" and unsent)
                if may_repeat and attempt < attempts:
                    time.sleep(self._retry_backoff_s * attempt)
                    continue
                raise self._transport_failure(operation, exc, unsent, attempt, read_s) from exc
            elapsed_s = ns_to_s(monotonic_ns() - started)
            _log.debug(
                "bridge call",
                extra={
                    "operation": operation,
                    "http_status": response.status_code,
                    "attempts": attempt,
                    "elapsed_s": round(elapsed_s, 6),
                },
            )
            return self._read(operation, response, document, success)

    def _transport_failure(
        self, operation: str, exc: httpx.TransportError, unsent: bool, attempts: int, read_s: float
    ) -> CortexNavError:
        """Describe a request that got no answer."""
        details: dict[str, Any] = {
            "operation": operation,
            "bridge_url": self._base_url,
            "attempts": attempts,
            "transport_error": type(exc).__name__,
        }
        if unsent:
            return CortexNavError(
                ErrorCode.BRIDGE_UNAVAILABLE,
                f"The robot bridge at {self._base_url} does not accept connections.",
                _AFFECTED,
                details={**details, "reason": "connection_failed", "request_sent": False},
            )
        waited = (
            f"did not answer within {read_s:g} s"
            if isinstance(exc, httpx.TimeoutException)
            else "closed the connection without an answer"
        )
        return CortexNavError(
            ErrorCode.BRIDGE_UNAVAILABLE,
            f"The robot bridge at {self._base_url} {waited}. It may have received the request.",
            _AFFECTED,
            action="Read the robot state to see what the bridge did before repeating the request.",
            details={**details, "reason": "no_answer", "request_sent": True},
        )

    def _read(
        self, operation: str, response: httpx.Response, document: type[D], success: tuple[int, ...]
    ) -> D:
        """Turn an answer into its document, or raise the failure it describes."""
        try:
            content = response.json()
        except ValueError:
            raise self._unexpected(operation, response, "the body is not JSON") from None
        if not isinstance(content, dict):
            raise self._unexpected(operation, response, "the body is not a JSON object")
        if "error" in content:
            raise self._refusal(operation, response, content)
        if response.status_code not in success:
            raise self._unexpected(
                operation, response, f"status {response.status_code} without an error body"
            )
        try:
            return document.model_validate(content)
        except ValidationError as exc:
            first = exc.errors(include_url=False, include_input=False)[0]
            where = ".".join(str(part) for part in first["loc"]) or "body"
            raise self._unexpected(
                operation, response, f"{where}: {first['msg']} ({exc.error_count()} problem(s))"
            ) from exc

    def _refusal(
        self, operation: str, response: httpx.Response, content: dict[str, Any]
    ) -> CortexNavError:
        """Build the error for a refusal the bridge described in its error body."""
        try:
            error = _BridgeErrorBody.model_validate(content["error"])
        except ValidationError:
            return self._unexpected(
                operation, response, "the error body is not in the common shape"
            )
        details: dict[str, Any] = {
            "bridge_code": error.code,
            "http_status": response.status_code,
            "operation": operation,
        }
        extra = {key: value for key, value in content.items() if key != "error"}
        if extra:
            details["bridge"] = extra
        return CortexNavError(
            BRIDGE_CODE_MAP.get(error.code, ErrorCode.INTERNAL),
            error.message,
            error.affected,
            recoverable=error.recoverable,
            action=error.action or None,
            details=details,
        )

    def _unexpected(self, operation: str, response: httpx.Response, problem: str) -> CortexNavError:
        """Build the error for an answer that is not the version 1 interface."""
        return CortexNavError(
            ErrorCode.BRIDGE_UNAVAILABLE,
            f"The program at {self._base_url} did not answer as the robot bridge does: {problem}.",
            _AFFECTED,
            recoverable=False,
            action="Check that the robot bridge of this version is what listens at that address.",
            details={
                "operation": operation,
                "bridge_url": self._base_url,
                "http_status": response.status_code,
                "reason": "unexpected_response",
            },
        )


def _require_identifier(plan_id: str) -> None:
    """Refuse a plan id that could not be part of the request path."""
    if re.fullmatch(_IDENTIFIER_PATTERN, plan_id) is None:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            "A plan id is 1 to 64 characters from letters, digits, '_', '-', '.' and ':'.",
            "plan_id",
        )
