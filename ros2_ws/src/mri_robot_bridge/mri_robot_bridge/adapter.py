# Copyright 2026 CortexNav contributors
# SPDX-License-Identifier: Apache-2.0
"""ROS 2 side of the robot bridge HTTP adapter.

:class:`BridgeAdapter` is an ``rclpy`` node that talks to the MoveIt bridge node through
its services, its action and its status and event topics, and offers the operations the
HTTP layer needs. It decides nothing about motion: reachability, collisions and plan
validity are decided by MoveIt and the bridge node. Its own responsibilities are input
validation, the hardware backend check, the event log, and the translation between JSON
and ROS messages.

All poses are 4x4 matrices ``T_base_link_from_<frame>`` in metres.

Clocks: every age, timeout and timestamp used for timing is a reading of
``CLOCK_MONOTONIC_RAW`` in nanoseconds (fields named ``*_mono_raw_ns``). That clock is not
steered and is the same for every process on the machine, so a client on this machine can
compare its own readings with the ones reported here. ROS time appears for reference only;
this node does not subscribe to ``/clock`` and takes ROS time from the bridge's statuses.
"""

from __future__ import annotations

import collections
import json
import os
import threading
import time
import uuid
from typing import Any

import rclpy
import yaml
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from controller_manager_msgs.srv import ListControllers, ListHardwareComponents
from geometry_msgs.msg import Point, Pose
from mri_robot_msgs.action import ExecutePlan
from mri_robot_msgs.msg import BridgeEvent, BridgeStatus, SceneObject
from mri_robot_msgs.srv import PlanToPose, SetScene, StopMotion
from rcl_interfaces.srv import GetParameters
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from . import API_VERSION, errors
from .backend_identity import (
    MOCK_HARDWARE_PLUGIN,
    BackendVerdict,
    LoadedHardware,
    evaluate_backend,
    parse_described_hardware,
)
from .errors import ApiError
from .robot_model import build_robot_model, tool_calibration_json
from .transforms import Matrix4, matrix_from_pose, quaternion_from_matrix, transform_json
from .validation import BASE_FRAME, TIP_FRAME, PlanRequest, SceneRequest

#: A bridge status older than this means the bridge node is not answering.
STATUS_TIMEOUT_S = 1.5
#: Longest wait for the status that reflects an action this adapter has just completed.
STATUS_CATCH_UP_S = 0.5
EVENT_CAPACITY = 5000
MAX_EVENTS_PER_RESPONSE = 500

_OBJECT_TYPE = {
    "box": SceneObject.BOX,
    "cylinder": SceneObject.CYLINDER,
    "sphere": SceneObject.SPHERE,
    "mesh": SceneObject.MESH,
}

_AFFECTED = {
    errors.ROBOT_NOT_READY: "robot",
    errors.ROBOT_BUSY: "robot",
    errors.SCENE_REVISION_MISMATCH: "scene_revision",
    errors.SCENE_REJECTED: "scene",
    errors.TARGET_UNREACHABLE: "target",
    errors.PLAN_NOT_FOUND: "plan_id",
    errors.PLAN_INVALIDATED: "plan_id",
    errors.EXECUTION_FAILED: "plan_id",
    errors.INVALID_INPUT: "body",
}


def _pose_to_matrix(pose: Pose) -> Matrix4:
    return matrix_from_pose(
        (pose.position.x, pose.position.y, pose.position.z),
        (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w),
    )


def _matrix_to_pose(matrix: Matrix4) -> Pose:
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = matrix[0][3], matrix[1][3], matrix[2][3]
    x, y, z, w = quaternion_from_matrix(matrix)
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = x, y, z, w
    return pose


def mono_raw_ns() -> int:
    """Reading of ``CLOCK_MONOTONIC_RAW`` in nanoseconds."""
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)


def _seconds_since(earlier_ns: int) -> float:
    return (mono_raw_ns() - earlier_ns) * 1.0e-9


def _stamp_seconds(stamp: Any) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1.0e-9


def _timing_json(timing: Any) -> dict[str, Any]:
    def recorded(value: float) -> float | None:
        return float(value) if value != 0.0 else None

    def stamp(value: int) -> int | None:
        return int(value) if value != 0 else None

    return {
        "plan_id": timing.plan_id or None,
        "trajectory_duration_s": recorded(timing.trajectory_duration_s),
        "started_mono_raw_ns": stamp(timing.started_mono_raw_ns),
        "finished_mono_raw_ns": stamp(timing.finished_mono_raw_ns),
        "duration_s": recorded(timing.duration_s),
        "stop_requested": bool(timing.stop_requested),
        "stop_requested_mono_raw_ns": stamp(timing.stop_requested_mono_raw_ns),
        "stop_acknowledged_mono_raw_ns": stamp(timing.stop_acknowledged_mono_raw_ns),
        "stop_latency_s": float(timing.stop_latency_s)
        if timing.stop_acknowledged_mono_raw_ns != 0
        else None,
        "motion_ceased_mono_raw_ns": stamp(timing.motion_ceased_mono_raw_ns),
        "stop_to_rest_s": float(timing.stop_to_rest_s)
        if timing.motion_ceased_mono_raw_ns != 0
        else None,
        "controller_goal_status": int(timing.controller_goal_status) or None,
        "controller_goal_terminal_mono_raw_ns": stamp(timing.controller_goal_terminal_mono_raw_ns),
    }


class BridgeAdapter(Node):
    """The adapter's ROS node. Every public method may be called from an HTTP thread."""

    def __init__(self) -> None:
        super().__init__("cortexnav_http_adapter")
        self.port = int(self.declare_parameter("port", 8766).value)
        self._bridge = str(self.declare_parameter("bridge_node", "/cortexnav_bridge").value).rstrip(
            "/"
        )
        self._controller_manager = str(
            self.declare_parameter("controller_manager", "/controller_manager").value
        ).rstrip("/")
        # The node whose robot_description parameter is checked. It is the controller
        # manager, because that is the description the hardware was loaded from.
        self._description_node = str(
            self.declare_parameter("description_node", self._controller_manager).value
        ).rstrip("/")
        self._service_timeout_s = float(self.declare_parameter("service_timeout_s", 10.0).value)

        self.stream_id = uuid.uuid4().hex[:12]
        self._lock = threading.Lock()
        self._events_changed = threading.Condition(self._lock)
        self._status_changed = threading.Condition(self._lock)
        self._events: collections.deque[dict[str, Any]] = collections.deque(maxlen=EVENT_CAPACITY)
        self._event_seq = 0
        self._status: BridgeStatus | None = None
        self._status_received_ns = 0
        # Bridge event sequence number that a status must have reached before it is served.
        self._status_floor_seq = 0
        self._bridge_available = False
        self._backend = BackendVerdict()
        self._controllers: list[dict[str, str]] = []
        self._controllers_known = False
        self._urdf_xml: str | None = None
        self._robot_model: dict[str, Any] | None = None

        clients = ReentrantCallbackGroup()
        topics = MutuallyExclusiveCallbackGroup()
        checks = MutuallyExclusiveCallbackGroup()

        self._plan_client = self.create_client(
            PlanToPose, f"{self._bridge}/plan_to_pose", callback_group=clients
        )
        self._scene_client = self.create_client(
            SetScene, f"{self._bridge}/set_scene", callback_group=clients
        )
        self._stop_client = self.create_client(
            StopMotion, f"{self._bridge}/stop", callback_group=clients
        )
        self._execute_client = ActionClient(
            self, ExecutePlan, f"{self._bridge}/execute_plan", callback_group=clients
        )
        self._hardware_client = self.create_client(
            ListHardwareComponents,
            f"{self._controller_manager}/list_hardware_components",
            callback_group=clients,
        )
        self._controllers_client = self.create_client(
            ListControllers, f"{self._controller_manager}/list_controllers", callback_group=clients
        )
        self._description_client = self.create_client(
            GetParameters, f"{self._description_node}/get_parameters", callback_group=clients
        )

        self.create_subscription(
            BridgeStatus,
            f"{self._bridge}/status",
            self._on_status,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE),
            callback_group=topics,
        )
        self.create_subscription(
            BridgeEvent,
            f"{self._bridge}/events",
            self._on_event,
            QoSProfile(
                depth=500,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            ),
            callback_group=topics,
        )
        self.create_timer(1.0, self._check_environment, callback_group=checks)
        self._append_event(
            "ADAPTER_STARTED", message="the HTTP adapter started", data={"port": self.port}
        )

    # ------------------------------------------------------------ ROS plumbing

    def _call(self, client: Any, request: Any, timeout_s: float, what: str) -> Any:
        """Call a service from a thread that is not an executor thread and wait for it."""
        if not client.service_is_ready():
            raise ApiError(
                errors.BRIDGE_UNAVAILABLE,
                f"{what} is not available: the ROS service {client.srv_name} has no server",
                "bridge",
            )
        done = threading.Event()
        future = client.call_async(request)
        future.add_done_callback(lambda _future: done.set())
        if not done.wait(timeout_s):
            future.cancel()
            raise ApiError(
                errors.BRIDGE_UNAVAILABLE,
                f"{what} did not answer within {timeout_s:.0f} s",
                "bridge",
            )
        response = future.result()
        if response is None:
            raise ApiError(errors.BRIDGE_UNAVAILABLE, f"{what} returned no response", "bridge")
        return response

    def _on_status(self, msg: BridgeStatus) -> None:
        with self._status_changed:
            if self._status is not None and self._status.instance_id != msg.instance_id:
                # The bridge node restarted and counts its events from one again.
                self._status_floor_seq = 0
            self._status = msg
            self._status_received_ns = mono_raw_ns()
            self._status_changed.notify_all()

    def _note_bridge_seq(self, event_seq: int) -> None:
        """Remember the bridge event number that came back with an action's answer.

        ``GET /v1/state`` then waits for a status at least that new, so a state read right
        after an action never shows the state from before it.
        """
        with self._lock:
            self._status_floor_seq = max(self._status_floor_seq, int(event_seq))

    def _on_event(self, msg: BridgeEvent) -> None:
        data: dict[str, Any] = {}
        if msg.data_json:
            try:
                data = json.loads(msg.data_json)
            except ValueError:
                data = {"raw": msg.data_json}
        self._append_event(
            msg.type,
            state=msg.state,
            previous_state=msg.previous_state,
            plan_id=msg.plan_id or None,
            scene_revision=msg.scene_revision or None,
            error_code=msg.error_code or None,
            message=msg.message,
            data=data,
            source="bridge",
            bridge_seq=int(msg.seq),
            bridge_instance_id=msg.instance_id,
            ros_time_s=_stamp_seconds(msg.stamp),
            mono_raw_ns=int(msg.mono_raw_ns),
        )

    def _ros_time_s(self, at_mono_raw_ns: int) -> float | None:
        """ROS time of the robot stack at a raw-clock reading, or ``None`` before the first status.

        The stack's ROS time advances with ``CLOCK_MONOTONIC_RAW``, and every bridge status
        carries both, so the newest status gives the offset between them.
        """
        with self._lock:
            status = self._status
        if status is None:
            return None
        return _stamp_seconds(status.stamp) + (at_mono_raw_ns - int(status.mono_raw_ns)) * 1.0e-9

    def _append_event(self, event_type: str, **fields: Any) -> None:
        raw_ns = int(fields.pop("mono_raw_ns", 0)) or mono_raw_ns()
        ros_time_s = fields.pop("ros_time_s", None)
        if ros_time_s is None:
            ros_time_s = self._ros_time_s(raw_ns)
        with self._events_changed:
            self._event_seq += 1
            event = {
                "seq": self._event_seq,
                "type": event_type,
                "source": fields.pop("source", "adapter"),
                "state": fields.pop("state", None),
                "previous_state": fields.pop("previous_state", None),
                "plan_id": fields.pop("plan_id", None),
                "scene_revision": fields.pop("scene_revision", None),
                "error_code": fields.pop("error_code", None),
                "message": fields.pop("message", ""),
                "data": fields.pop("data", {}),
                "bridge_seq": fields.pop("bridge_seq", None),
                "bridge_instance_id": fields.pop("bridge_instance_id", None),
                "stamp": {"ros_time_s": ros_time_s, "mono_raw_ns": raw_ns},
            }
            self._events.append(event)
            self._events_changed.notify_all()

    # ------------------------------------------------------ environment checks

    def _check_environment(self) -> None:
        """Timer: hardware backend identity, controllers, and bridge liveness."""
        self._check_backend()
        self._check_controllers()
        with self._lock:
            available = (
                self._status is not None
                and _seconds_since(self._status_received_ns) <= STATUS_TIMEOUT_S
            )
            changed = available != self._bridge_available
            self._bridge_available = available
        if changed:
            self._append_event(
                "BRIDGE_CONNECTION_CHANGED",
                error_code=None if available else errors.BRIDGE_UNAVAILABLE,
                message="the MoveIt bridge node is answering"
                if available
                else "the MoveIt bridge node stopped answering",
                data={"available": available},
            )

    def _check_backend(self) -> None:
        with self._lock:
            if self._backend.violation:
                # Latched: another hardware plugin was seen. Only a restart clears it.
                return
            previous = self._backend
        verdict = self._read_backend()
        with self._lock:
            self._backend = verdict
        if (verdict.verified, verdict.violation) != (previous.verified, previous.violation):
            self._append_event(
                "BACKEND_CHECK_CHANGED",
                error_code=None if verdict.verified else errors.ROBOT_NOT_READY,
                message=verdict.detail,
                data={"verified": verdict.verified, "hardware_plugin": verdict.plugin or None},
            )
            if verdict.violation:
                self.get_logger().error(f"hardware backend refused: {verdict.detail}")

    def _read_backend(self) -> BackendVerdict:
        """Read both sources of backend identity and evaluate them."""
        try:
            request = GetParameters.Request()
            request.names = ["robot_description"]
            response = self._call(
                self._description_client, request, 3.0, f"{self._description_node} parameters"
            )
        except ApiError as error:
            return BackendVerdict(detail=error.message)
        if not response.values or not response.values[0].string_value:
            return BackendVerdict(
                detail=f"{self._description_node} has no robot_description parameter"
            )
        urdf_xml = response.values[0].string_value
        try:
            described = parse_described_hardware(urdf_xml)
        except ValueError as error:
            return BackendVerdict(detail=str(error))
        with self._lock:
            if urdf_xml != self._urdf_xml:
                self._urdf_xml = urdf_xml
                self._robot_model = None

        try:
            listed = self._call(
                self._hardware_client,
                ListHardwareComponents.Request(),
                3.0,
                "the controller manager",
            )
        except ApiError as error:
            verdict = evaluate_backend(described, [])
            if verdict.violation:
                return verdict
            return BackendVerdict(detail=error.message, described=tuple(described))
        loaded = [
            LoadedHardware(name=c.name, type=c.type, plugin=c.class_type, state=c.state.label)
            for c in listed.component
        ]
        return evaluate_backend(described, loaded)

    def _check_controllers(self) -> None:
        try:
            listed = self._call(
                self._controllers_client, ListControllers.Request(), 3.0, "the controller manager"
            )
        except ApiError:
            with self._lock:
                self._controllers = []
                self._controllers_known = False
            return
        controllers = [
            {"name": c.name, "type": c.type, "state": c.state} for c in listed.controller
        ]
        with self._lock:
            self._controllers = controllers
            self._controllers_known = True

    # --------------------------------------------------------------- snapshots

    def _fresh_status(self) -> BridgeStatus:
        deadline_ns = mono_raw_ns() + int(STATUS_CATCH_UP_S * 1.0e9)
        with self._status_changed:
            while (
                self._status is not None
                and self._status.event_seq < self._status_floor_seq
                and mono_raw_ns() < deadline_ns
            ):
                self._status_changed.wait(0.02)
            status = self._status
            age = _seconds_since(self._status_received_ns)
        if status is None or age > STATUS_TIMEOUT_S:
            raise ApiError(
                errors.BRIDGE_UNAVAILABLE,
                "the MoveIt bridge node is not publishing its status",
                "bridge",
            )
        return status

    def _require_mock_backend(self) -> None:
        """Refuse planning, execution and scene changes unless the backend is the mock one."""
        with self._lock:
            verdict = self._backend
        if not verdict.verified:
            raise ApiError(
                errors.ROBOT_NOT_READY,
                f"the hardware backend is not verified as {MOCK_HARDWARE_PLUGIN}: {verdict.detail}",
                "hardware_backend",
                recoverable=not verdict.violation,
                action=(
                    "Stop the stack and start it with scripts/robot_up.sh, which only launches "
                    "mock hardware."
                    if verdict.violation
                    else "Wait for GET /v1/health to report ready."
                ),
            )

    def health(self) -> dict[str, Any]:
        """Document for ``GET /v1/health``."""
        with self._lock:
            verdict = self._backend
            controllers = list(self._controllers)
            controllers_known = self._controllers_known
            status = self._status
            status_age = _seconds_since(self._status_received_ns) if status is not None else None
        bridge_available = (
            status is not None and status_age is not None and status_age <= STATUS_TIMEOUT_S
        )
        reasons: list[str] = []
        if not verdict.verified:
            reasons.append(
                f"hardware backend not verified as {MOCK_HARDWARE_PLUGIN}: {verdict.detail}"
            )
        if not bridge_available:
            reasons.append("the MoveIt bridge node is not publishing its status")
        else:
            reasons.extend(str(reason) for reason in status.not_ready_reasons)
        if not controllers_known:
            reasons.append("the controller manager did not list its controllers")
        active = sorted(c["name"] for c in controllers if c["state"] == "active")
        unique_reasons = list(dict.fromkeys(reasons))
        return {
            "status": "ok",
            "api_version": API_VERSION,
            "ready": not unique_reasons,
            "not_ready_reasons": unique_reasons,
            "ros": {
                "distro": os.environ.get("ROS_DISTRO", ""),
                "domain_id": int(os.environ.get("ROS_DOMAIN_ID", "0")),
                "localhost_only": os.environ.get("ROS_LOCALHOST_ONLY", "") == "1",
                "rmw_implementation": rclpy.get_rmw_implementation_identifier(),
            },
            "backend": verdict.to_json(),
            "simulation": "kinematic simulation on ros2_control mock hardware",
            "bridge": {
                "available": bridge_available,
                "ready": bool(status.ready) if bridge_available else False,
                "instance_id": status.instance_id if bridge_available else None,
                "status_age_s": status_age,
                "backend_verified": bool(status.backend_verified) if bridge_available else False,
            },
            "move_group_ready": bool(status.move_group_ready) if bridge_available else False,
            "controllers_ready": bool(status.controllers_ready) if bridge_available else False,
            "controllers": controllers,
            "active_controllers": active,
            "robot_state_known": bool(status.robot_state_known) if bridge_available else False,
            "scene_loaded": bool(status.scene_loaded) if bridge_available else False,
            "planner_ids": list(status.planner_ids) if bridge_available else [],
            "event_stream_id": self.stream_id,
        }

    def state(self) -> dict[str, Any]:
        """Document for ``GET /v1/state``."""
        status = self._fresh_status()
        known = (
            bool(status.robot_state_known)
            and len(status.link_names) == len(status.link_poses)
            and bool(status.joint_names)
        )
        link_transforms: dict[str, Any] = {}
        tip: dict[str, Any] | None = None
        if known:
            for name, pose in zip(status.link_names, status.link_poses, strict=True):
                link_transforms[f"T_{BASE_FRAME}_from_{name}"] = transform_json(
                    BASE_FRAME, name, _pose_to_matrix(pose)
                )
            tip = transform_json(BASE_FRAME, TIP_FRAME, _pose_to_matrix(status.tip_pose))
        with self._lock:
            latest_seq = self._event_seq
        return {
            "stamp": {
                "ros_time_s": _stamp_seconds(status.stamp),
                "mono_raw_ns": int(status.mono_raw_ns),
            },
            "robot_state_known": known,
            "joint_state_age_s": float(status.joint_state_age_s)
            if status.joint_state_age_s >= 0.0
            else None,
            "joint_state_mono_raw_ns": int(status.joint_state_mono_raw_ns) or None,
            "joint_names": list(status.joint_names),
            "joint_positions": [float(v) for v in status.joint_positions],
            "joint_velocities": [float(v) for v in status.joint_velocities],
            f"T_{BASE_FRAME}_from_{TIP_FRAME}": tip,
            "link_transforms": link_transforms,
            "execution": {
                "state": status.execution_state,
                "active_plan_id": status.active_plan_id or None,
                "last_plan_id": status.last_plan_id or None,
                "last_error_code": status.last_error_code or None,
                "last_message": status.last_message,
                "timing": _timing_json(status.timing),
            },
            "scene_loaded": bool(status.scene_loaded),
            "scene_revision": status.scene_revision or None,
            "scene_object_ids": list(status.scene_object_ids),
            "stored_plan_ids": list(status.stored_plan_ids),
            "latest_event_seq": latest_seq,
        }

    def robot_model(self) -> dict[str, Any]:
        """Document for ``GET /v1/robot_model``, built from the loaded robot description."""
        with self._lock:
            model = self._robot_model
            urdf_xml = self._urdf_xml
        if model is not None:
            return model
        if urdf_xml is None:
            raise ApiError(
                errors.ROBOT_NOT_READY,
                f"the robot description has not been read from {self._description_node} yet",
                "robot_model",
            )
        try:
            model = build_robot_model(
                urdf_xml, get_package_share_directory, base_frame=BASE_FRAME, tip_frame=TIP_FRAME
            )
            share = get_package_share_directory("mri_robot_description")
            tool_path = os.path.join(share, "config", "pointer_tool.yaml")
            with open(tool_path, encoding="utf-8") as handle:
                calibration = yaml.safe_load(handle)
            model["tool_calibration"] = tool_calibration_json(
                calibration, model.pop("T_tool0_from_pointer_tip"), tool_path
            )
            initial_path = os.path.join(share, "config", "initial_positions.yaml")
            with open(initial_path, encoding="utf-8") as handle:
                home = yaml.safe_load(handle)
            model["home"] = {
                "joint_names": list(model["movable_joint_names"]),
                "joint_positions": [float(home[name]) for name in model["movable_joint_names"]],
            }
        except (PackageNotFoundError, OSError, KeyError, ValueError) as error:
            raise ApiError(
                errors.INTERNAL_ERROR,
                f"the robot model could not be assembled: {error}",
                "robot_model",
            ) from error
        with self._lock:
            self._robot_model = model
        return model

    def events(self, after: int, timeout_s: float) -> dict[str, Any]:
        """Document for ``GET /v1/events``: events with a sequence number above ``after``.

        Waits up to ``timeout_s`` seconds for the first such event.
        """
        deadline_ns = mono_raw_ns() + int(timeout_s * 1.0e9)
        with self._events_changed:
            # A cursor beyond the newest event comes from another adapter instance; the
            # caller then receives everything that is retained.
            cursor_reset = after > self._event_seq
            if cursor_reset:
                after = 0
            while True:
                pending = [event for event in self._events if event["seq"] > after]
                remaining_s = (deadline_ns - mono_raw_ns()) * 1.0e-9
                if pending or remaining_s <= 0.0:
                    break
                # Short waits keep the deadline on the raw clock.
                self._events_changed.wait(min(remaining_s, 0.25))
            oldest = self._events[0]["seq"] if self._events else self._event_seq + 1
            latest = self._event_seq
        more = len(pending) > MAX_EVENTS_PER_RESPONSE
        return {
            "stream_id": self.stream_id,
            "events": pending[:MAX_EVENTS_PER_RESPONSE],
            "latest_seq": latest,
            "oldest_retained_seq": oldest,
            "cursor_reset": cursor_reset,
            "missed_events": after + 1 < oldest,
            "more": more,
            "timed_out": not pending,
        }

    # ----------------------------------------------------------------- actions

    def _bridge_error(
        self, code: str, message: str, extra: dict[str, Any] | None = None, affected: str = ""
    ) -> ApiError:
        """Turn a refusal reported by the bridge node into the HTTP error."""
        return ApiError(code, message, affected or _AFFECTED.get(code, "bridge"), extra=extra)

    def set_scene(self, request: SceneRequest) -> dict[str, Any]:
        """Apply ``PUT /v1/scene``."""
        self._require_mock_backend()
        msg = SetScene.Request()
        msg.scene_revision = request.scene_revision
        msg.content_sha256 = request.content_sha256()
        for item in request.objects:
            obj = SceneObject()
            obj.id = item.id
            obj.type = _OBJECT_TYPE[item.type]
            obj.pose = _matrix_to_pose(item.pose)
            obj.dimensions = [float(v) for v in item.dimensions]
            obj.vertices = [Point(x=v[0], y=v[1], z=v[2]) for v in item.vertices]
            obj.triangles = [int(index) for triangle in item.triangles for index in triangle]
            obj.allowed_base_contact = item.allowed_base_contact
            msg.objects.append(obj)
        response = self._call(self._scene_client, msg, 60.0, "the MoveIt bridge node")
        self._note_bridge_seq(response.event_seq)
        if not response.success:
            raise self._bridge_error(
                response.error_code or errors.SCENE_REJECTED,
                response.message,
                {
                    "scene_revision": response.scene_revision or None,
                    "invalidated_plan_ids": list(response.invalidated_plan_ids),
                },
                response.affected,
            )
        return {
            "scene_revision": response.scene_revision,
            "applied": True,
            "changed": bool(response.changed),
            "object_ids": list(response.object_ids),
            "invalidated_plan_ids": list(response.invalidated_plan_ids),
            "content_sha256": msg.content_sha256,
        }

    def plan(self, request: PlanRequest) -> dict[str, Any]:
        """Run ``POST /v1/plans``. Raises ``ApiError`` when no plan was stored."""
        self._require_mock_backend()
        msg = PlanToPose.Request()
        msg.plan_id = request.plan_id or ""
        msg.target = _matrix_to_pose(request.target)
        msg.expected_scene_revision = request.scene_revision or ""
        msg.planner_id = request.planner_id or ""
        msg.planning_time_s = float(request.planning_time_s or 0.0)
        msg.planning_attempts = int(request.planning_attempts or 0)
        msg.velocity_scaling = float(request.velocity_scaling or 0.0)
        msg.acceleration_scaling = float(request.acceleration_scaling or 0.0)
        msg.position_tolerance_m = float(request.position_tolerance_m or 0.0)
        msg.orientation_tolerance_rad = float(request.orientation_tolerance_rad or 0.0)
        # A request makes at most two planning attempts plus kinematics queries.
        budget_s = 2.0 * float(request.planning_time_s or 60.0) + 30.0
        response = self._call(self._plan_client, msg, budget_s, "the MoveIt bridge node")
        self._note_bridge_seq(response.event_seq)

        document: dict[str, Any] = {
            "plan_id": response.plan_id or None,
            "outcome": {
                "success": bool(response.success),
                "moveit_error_code": response.moveit_error_name or None,
                "moveit_error_value": int(response.moveit_error_code)
                if response.moveit_error_name
                else None,
                "failure_stage": response.failure_stage or None,
                "goal_strategy": response.goal_strategy or None,
                "diagnostics": list(response.diagnostics),
            },
            "target": transform_json(BASE_FRAME, TIP_FRAME, request.target),
            "parameters": {
                "planner_id": response.planner_id,
                "planning_time_s": float(response.planning_time_s),
                "planning_attempts": int(response.planning_attempts),
                "velocity_scaling": float(response.velocity_scaling),
                "acceleration_scaling": float(response.acceleration_scaling),
                "position_tolerance_m": float(response.position_tolerance_m),
                "orientation_tolerance_rad": float(response.orientation_tolerance_rad),
            },
            "scene_revision": response.scene_revision or None,
            "start_state": {
                "joint_names": list(response.start_state.name),
                "joint_positions": [float(v) for v in response.start_state.position],
            },
            "timing": {
                # Measured in the bridge node on CLOCK_MONOTONIC_RAW, whole request.
                "planning_duration_s": float(response.planning_duration_s),
                # As MoveIt reports it, measured by MoveIt on its own clock.
                "moveit_planning_time_s": float(response.moveit_planning_time_s),
            },
        }
        if not response.success:
            raise self._bridge_error(
                response.error_code or errors.TARGET_UNREACHABLE,
                response.message,
                document,
                response.affected,
            )

        points = []
        for point in response.trajectory.points:
            points.append(
                {
                    "positions": [float(v) for v in point.positions],
                    "velocities": [float(v) for v in point.velocities],
                    "accelerations": [float(v) for v in point.accelerations],
                    "time_from_start": _stamp_seconds(point.time_from_start),
                }
            )
        document["trajectory"] = {
            "joint_names": list(response.trajectory.joint_names),
            "points": points,
            "duration_s": float(response.trajectory_duration_s),
        }
        document["planned_tip"] = {
            f"T_{BASE_FRAME}_from_{TIP_FRAME}": transform_json(
                BASE_FRAME, TIP_FRAME, _pose_to_matrix(response.planned_tip_pose)
            ),
            "position_error_m": float(response.planned_position_error_m),
            "orientation_error_rad": float(response.planned_orientation_error_rad),
        }
        document["created"] = {
            "ros_time_s": _stamp_seconds(response.created_stamp),
            "mono_raw_ns": int(response.created_mono_raw_ns),
        }
        return document

    def execute(self, plan_id: str) -> dict[str, Any]:
        """Start ``POST /v1/plans/{plan_id}/execute``.

        Returns once the bridge accepted or refused the execution.
        """
        self._require_mock_backend()
        if not self._execute_client.server_is_ready():
            raise ApiError(
                errors.BRIDGE_UNAVAILABLE,
                "the MoveIt bridge node's execute_plan action has no server",
                "bridge",
            )
        answered = threading.Event()
        outcome: dict[str, Any] = {}

        def on_feedback(message: Any) -> None:
            outcome.setdefault("feedback", message.feedback)
            answered.set()

        goal = ExecutePlan.Goal()
        goal.plan_id = plan_id
        goal_sent = threading.Event()
        goal_future = self._execute_client.send_goal_async(goal, feedback_callback=on_feedback)
        goal_future.add_done_callback(lambda _future: goal_sent.set())
        if not goal_sent.wait(self._service_timeout_s):
            raise ApiError(
                errors.BRIDGE_UNAVAILABLE,
                "the MoveIt bridge node did not answer the execute request",
                "bridge",
            )
        goal_handle = goal_future.result()
        if goal_handle is None or not goal_handle.accepted:
            raise ApiError(errors.INVALID_INPUT, "the bridge rejected the plan id", "plan_id")

        def on_result(future: Any) -> None:
            outcome["result"] = future.result().result
            answered.set()

        goal_handle.get_result_async().add_done_callback(on_result)
        if not answered.wait(self._service_timeout_s):
            raise ApiError(
                errors.BRIDGE_UNAVAILABLE,
                "the MoveIt bridge node accepted the execute request but reported neither a start "
                "nor a refusal",
                "bridge",
            )
        result = outcome.get("result")
        self._note_bridge_seq(
            result.event_seq if result is not None else outcome["feedback"].event_seq
        )
        if result is not None and not result.started:
            raise self._bridge_error(
                result.error_code or errors.EXECUTION_FAILED,
                result.message,
                {"plan_id": plan_id, "state": result.final_state},
            )
        if result is not None:
            # The trajectory was so short that it ended before this call returned.
            return {
                "plan_id": plan_id,
                "accepted": True,
                "state": result.final_state,
                "trajectory_duration_s": float(result.timing.trajectory_duration_s),
            }
        feedback = outcome["feedback"]
        return {
            "plan_id": plan_id,
            "accepted": True,
            "state": feedback.state,
            "trajectory_duration_s": float(feedback.trajectory_duration_s),
        }

    def stop(self, reason: str) -> dict[str, Any]:
        """Run ``POST /v1/stop``. Does not wait for the stop to be acknowledged."""
        request = StopMotion.Request()
        request.reason = reason or "stop requested through the HTTP adapter"
        response = self._call(
            self._stop_client, request, self._service_timeout_s, "the MoveIt bridge node"
        )
        self._note_bridge_seq(response.event_seq)
        return {
            "accepted": bool(response.accepted),
            "state": response.state,
            "active_plan_id": response.active_plan_id or None,
            "stop_requested_mono_raw_ns": int(response.stop_requested_mono_raw_ns)
            if response.accepted
            else None,
            "message": response.message,
        }
