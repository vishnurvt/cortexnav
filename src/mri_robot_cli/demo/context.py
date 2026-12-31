"""What the steps of the demonstration share: options, processes, clients and the project.

Lengths are metres, angles radians. ``T_A_from_B`` maps coordinates in B into A.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal, TypeVar

import numpy as np
from numpy.typing import NDArray

from mri_robot_cli.demo.actions import DemoActions, ServiceActions, pose_body
from mri_robot_cli.demo.client import ServiceClient, wait_until
from mri_robot_cli.demo.interrupts import InterruptGuard
from mri_robot_cli.demo.kinematics import UrdfChain
from mri_robot_cli.demo.manifest import DemoManifest, MotionSpeed
from mri_robot_cli.demo.processes import RobotStack, ServiceProcess
from mri_robot_cli.demo.results import StepRecorder
from mri_robot_cli.demo.window import DemoWindow
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.geometry import pointing_error_m, tcp_endpoint_error, transform_delta
from mri_robot_core.models import (
    FRAME_BASE_LINK,
    FRAME_POINTER_TIP,
    Point,
    Transform,
)
from mri_robot_service.bridge_client import BridgeClient

__all__ = [
    "DemoBlockedError",
    "DemoContext",
    "DemoOptions",
    "StepSkippedError",
    "pose_body",
]

T = TypeVar("T")
Matrix = NDArray[np.float64]

MOTION_TIMEOUT_S: Final = 180.0
TRACKING_TIMEOUT_S: Final = 60.0
REST_OBSERVATION_S: Final = 0.5

_PASSING: Final = (ErrorCode.TRACKING_STALE, ErrorCode.TRACKING_UNAVAILABLE)
"""Reasons that can pass by themselves on a loaded machine; a motion is then tried again."""


class DemoBlockedError(Exception):
    """A prerequisite is missing. The text has one line for each."""

    def __init__(self, reasons: list[str]) -> None:
        super().__init__("\n".join(reasons))


class StepSkippedError(Exception):
    """A step does not apply on this machine; the text says why."""


@dataclass(frozen=True)
class DemoOptions:
    """How the demonstration was started. ``None`` lets it choose a free port or domain.

    ``record`` runs the windows of the interactive form on a private virtual screen and
    films it; without it they open on the display of the session.

    ``bridge_url`` names a robot bridge that already runs; the demonstration then neither
    starts nor stops a robot stack.
    """

    checkout: Path
    home: Path
    out: Path
    data_dir: Path
    manifests_dir: Path
    manifest_path: Path
    service_port: int | None = None
    bridge_port: int | None = None
    ros_domain: int | None = None
    bridge_url: str | None = None
    keep_running: bool = False
    form: Literal["headless", "interactive"] = "headless"
    record: bool = False


@dataclass
class DemoContext:
    """The state of one run. Steps fill it in order; a step reads what earlier ones left."""

    options: DemoOptions
    manifest: DemoManifest
    guard: InterruptGuard
    service: ServiceProcess
    stack: RobotStack
    note: Callable[[str], None] = lambda _message: None
    actions: DemoActions = field(default_factory=ServiceActions)
    slicer: DemoWindow | None = None

    client: ServiceClient | None = None
    bridge: BridgeClient | None = None
    chain: UrdfChain | None = None
    ros_domain: int | None = None
    capture_problem: str | None = None
    project_id: str = ""
    project_dir: Path | None = None
    image_manifest: dict[str, Any] = field(default_factory=dict)
    ids: dict[str, str] = field(default_factory=dict)
    """The id in the project of each volume, target, registration and report of the manifest,
    where the service chose another one than the manifest names."""
    refined_m: dict[str, dict[str, Matrix]] = field(default_factory=dict)
    """Refined fiducial positions by volume and fiducial of the manifest, in the volume's
    frame."""
    design_target_m: dict[str, Matrix] = field(default_factory=dict)
    phantom_pose: Matrix = field(default_factory=lambda: np.eye(4))
    """The declared ``T_base_link_from_phantom`` of the simulated phantom."""
    waiting_plan: dict[str, Any] | None = None
    motion_may_run: bool = False
    versions: dict[str, Any] = field(default_factory=dict)
    input_sha256: dict[str, str] = field(default_factory=dict)
    files: dict[str, str | None] = field(default_factory=dict)

    # ------------------------------------------------------------------ connections

    @property
    def api(self) -> ServiceClient:
        """The service's client; an error before the service step has run."""
        if self.client is None:
            raise CortexNavError(
                ErrorCode.INVALID_STATE, "The service has not been started yet.", "service"
            )
        return self.client

    @property
    def robot(self) -> BridgeClient:
        """The bridge's client; an error before the robot step has run."""
        if self.bridge is None:
            raise CortexNavError(
                ErrorCode.INVALID_STATE, "The robot stack has not been started yet.", "robot_stack"
            )
        return self.bridge

    @property
    def window(self) -> DemoWindow:
        """The Slicer window; an error in the form without windows."""
        if self.slicer is None:
            raise CortexNavError(
                ErrorCode.INVALID_STATE, "This form of the demonstration has no window.", "slicer"
            )
        return self.slicer

    def connect(self) -> None:
        """Open a client for the service's present address."""
        if self.client is not None:
            self.client.close()
        self.client = ServiceClient(self.service.url)

    def project_path(self, path: str = "") -> str:
        """An API path below the demonstration's project."""
        return f"/projects/{self.project_id}{path}"

    def id_of(self, name: str) -> str:
        """The id in the project of something the manifest names."""
        return self.ids.get(name, name)

    def named(self, value: Any) -> Any:
        """A text, or a list of texts, with ids of this run written as in the manifest."""
        if isinstance(value, list):
            return [self.named(item) for item in value]
        text = str(value)
        for name, chosen in self.ids.items():
            text = text.replace(chosen, name)
        return text

    def localize(self, volume_id: str, click: dict[str, Any]) -> dict[str, Any]:
        """Refine a simulated click in an image to the centre of its marker."""
        found: dict[str, Any] = self.api.post(
            self.project_path("/fiducials/localize"),
            {
                "volume_id": volume_id,
                "frame": self.click_frame(volume_id, click),
                "position_m": click["position_m"],
                "id": click["id"],
                "label": click["label"],
                "radius_m": self.manifest.fiducials.search_radius_m,
            },
        )["localization"]
        if not found["converged"]:
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"The search for the marker of {click['id']} did not settle.",
                f"volume:{volume_id}",
            )
        return found

    def click_frame(self, volume_id: str, marked: dict[str, Any]) -> str:
        """The frame of a simulated annotation, with the id its volume has in the project."""
        frame = str(marked["frame"])
        return f"image_moving:{volume_id}" if frame.startswith("image_moving:") else frame

    # ------------------------------------------------------------------ tracking

    def tracking(self) -> dict[str, Any]:
        """The tracking document of the project."""
        document: dict[str, Any] = self.api.get(self.project_path("/tracking"))
        return document

    def pose_error(self, tracking: dict[str, Any]) -> tuple[float, float]:
        """Distance (m) and angle (rad) between the tracked and the declared phantom pose."""
        tracked = np.array(tracking["T_base_link_from_phantom"]["matrix"], dtype=np.float64)
        return transform_delta(tracked, self.phantom_pose)

    def wait_for_tracking(self) -> dict[str, Any]:
        """Wait until tracking is usable and has settled at the declared phantom pose."""
        limits = self.manifest.limits

        def settled() -> dict[str, Any] | None:
            document = self.tracking()
            if not document["usable"] or document["T_base_link_from_phantom"] is None:
                return None
            distance, angle = self.pose_error(document)
            near = (
                distance <= limits.tracked_translation_error_m
                and angle <= limits.tracked_rotation_error_rad
            )
            return document if near else None

        return wait_until(
            settled,
            timeout_s=TRACKING_TIMEOUT_S,
            what="tracking to be usable at the pose the phantom was placed at",
            affected="tracking",
        )

    # ------------------------------------------------------------------ robot motion

    def joints(self) -> dict[str, float]:
        """The joint positions the robot reports now, in radians."""
        state = self.robot.state()
        return dict(zip(state.joint_names, state.joint_positions, strict=True))

    def execution_starts_after(self, sequence: int) -> int:
        """How many motions the bridge started after an event sequence number."""
        count = 0
        while True:
            page = self.robot.events(sequence)
            count += sum(1 for event in page.events if event.type == "EXECUTION_STARTED")
            if not page.more or not page.events:
                return count
            sequence = page.events[-1].seq

    def with_attempts(self, rec: StepRecorder, name: str, run: Callable[[], T]) -> T:
        """Run a motion again when it was refused or stopped for old tracking data.

        Every such attempt is recorded in the step, with its reason.
        """
        reasons: list[str] = []
        while True:
            try:
                result = run()
            except CortexNavError as error:
                reasons.append(f"[{error.code.value}] {error.message}")
                if error.code not in _PASSING or len(reasons) >= self.manifest.motion.attempts:
                    rec.reference(f"{name}_ended_attempts", list(reasons))
                    raise
                self.note(f"{name}: {error.message} Trying again.")
                self.wait_for_tracking()
            else:
                rec.number(f"{name}_attempts", len(reasons) + 1, "count")
                if reasons:
                    rec.reference(f"{name}_ended_attempts", list(reasons))
                return result

    def request_plan(self, target_id: str, speed: MotionSpeed) -> dict[str, Any]:
        """Plan a motion to a target's standoff pose and return the stored plan's view."""
        plan_id = self.actions.plan(self, target_id, speed)
        view = self.plan_view(plan_id)
        if view["plan"]["state"] != "READY":
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"The planning job succeeded, but the plan is {view['plan']['state']}.",
                f"robot_plan:{plan_id}",
            )
        return view

    def plan_view(self, plan_id: str) -> dict[str, Any]:
        """A stored plan with its execution record."""
        view: dict[str, Any] = self.api.get(self.project_path(f"/robot/plans/{plan_id}"))
        return view

    def start_motion(self, plan_id: str, actions: DemoActions | None = None) -> None:
        """Have a plan executed; a refusal raises its reason."""
        self.motion_may_run = True
        try:
            (actions or self.actions).execute(self, plan_id)
        except CortexNavError as error:
            if error.affected != "service":  # the service answered: nothing was started
                self.motion_may_run = False
            raise

    def wait_for_end(self, plan_id: str) -> dict[str, Any]:
        """Wait until a motion has ended, in whatever way, and return the plan's view."""

        def ended() -> dict[str, Any] | None:
            view = self.plan_view(plan_id)
            done = view["plan"]["state"] in ("SUCCEEDED", "STOPPED", "ABORTED", "UNKNOWN")
            return view if done else None

        view = wait_until(
            ended,
            timeout_s=MOTION_TIMEOUT_S,
            what=f"the motion of plan {plan_id} to end",
            affected=f"robot_plan:{plan_id}",
        )
        self.motion_may_run = view["plan"]["state"] == "UNKNOWN"
        return view

    def execute(self, plan_id: str) -> dict[str, Any]:
        """Execute a plan to completion; a motion that ended otherwise raises its cause."""
        self.start_motion(plan_id)
        view = self.wait_for_end(plan_id)
        if view["plan"]["state"] != "SUCCEEDED":
            raise motion_error(view)
        return view

    def stop_motion(self) -> None:
        """Stop a motion that may be running, for the end of a failed or interrupted run."""
        if not self.motion_may_run or self.client is None:
            return
        self.api.post(self.project_path("/robot/stop"), {"reason": "the demonstration ended"})
        wait_until(
            lambda: self.robot.state().execution.state.value not in ("EXECUTING", "STOPPING"),
            timeout_s=MOTION_TIMEOUT_S,
            what="the robot to come to rest",
            affected="robot_stack",
        )
        self.motion_may_run = False

    # ------------------------------------------------------------------ measurements

    def tip_pose(self) -> Transform:
        """Where the pointer tip is: forward kinematics of the joints the robot reports."""
        if self.chain is None:
            raise CortexNavError(
                ErrorCode.INVALID_STATE, "The robot description was not read yet.", "robot_stack"
            )
        pose = self.chain.tip_pose(self.joints())
        return Transform(
            id="achieved_tcp",
            parent_frame=FRAME_BASE_LINK,
            child_frame=FRAME_POINTER_TIP,
            matrix=pose.tolist(),
            source="forward kinematics of the URDF",
        )

    def declared_target_m(self, target_id: str) -> Matrix:
        """Where a target is in ``base_link`` by the phantom's design and declared pose."""
        position: Matrix = (self.phantom_pose @ np.append(self.design_target_m[target_id], 1.0))[:3]
        return position

    def check_endpoint(self, rec: StepRecorder, plan: dict[str, Any]) -> None:
        """Compare where the pointer is with where the plan was to bring it."""
        limits = self.manifest.limits
        approach = plan["approach_pose"]
        achieved = self.tip_pose()
        error = tcp_endpoint_error(achieved, Transform.model_validate(approach["tcp_pose"]))
        rec.at_most(
            "endpoint_translation_error",
            error.translation_m,
            limits.endpoint_translation_m,
            "m",
            "endpoint_m",
        )
        rec.at_most(
            "endpoint_rotation_error",
            error.rotation_rad,
            limits.endpoint_rotation_rad,
            "rad",
            "endpoint_rad",
        )
        for name, position, limit in (
            ("pointing_error", approach["target_position_m"], limits.pointing_error_m),
            (
                "pointing_error_to_design_target",
                self.declared_target_m(approach["target_id"]).tolist(),
                limits.target_error_m,
            ),
        ):
            target = Point(
                id=approach["target_id"],
                label=approach["target_id"],
                frame=FRAME_BASE_LINK,
                position_m=position,
            )
            rec.at_most(name, pointing_error_m(achieved, target), limit, "m", "tracked_m")

    def check_at_rest(self, rec: StepRecorder) -> None:
        """Check that no joint moves during a short observation."""
        before = self.joints()
        time.sleep(REST_OBSERVATION_S)
        rec.at_most(
            "joint_change_at_rest",
            joint_change(before, self.joints()),
            self.manifest.limits.at_rest_joint_change_rad,
            "rad",
            "computed_rad",
        )


def joint_change(before: dict[str, float], after: dict[str, float]) -> float:
    """The largest change of a joint between two readings, in radians."""
    return max(abs(after[name] - value) for name, value in before.items())


def motion_error(view: dict[str, Any]) -> CortexNavError:
    """The reason a motion did not reach its goal, from its execution record."""
    plan, execution = view["plan"], view["execution"] or {}
    stop = execution.get("stop")
    if stop is not None:
        return CortexNavError.from_dict(stop["cause"]["reason"])
    return CortexNavError(
        ErrorCode.INVALID_STATE,
        f"The motion ended as {plan['state']}. {execution.get('explanation', '')}".strip(),
        f"robot_plan:{plan['id']}",
    )
