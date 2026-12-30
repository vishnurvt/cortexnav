"""The robot planning job: its worker function and its committer.

A planning job runs in a worker process. It reads the newest tracking samples from the
service over loopback, asks the robot bridge for its state, checks every planning
condition, builds the collision scene for the phantom where tracking sees it, sends the
scene to the bridge and requests a motion plan to the standoff pose. The trajectory and
everything needed to check the plan again later are written as one artifact; the committer
stores the plan with its snapshot in the project.

Nothing moves the robot here. Lengths are metres, angles radians, durations seconds on the
raw monotonic clock; ``T_A_from_B`` maps B into A.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Final

import httpx
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from mri_robot_core.clock import monotonic_ns, ns_to_s, utc_now_iso
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.geometry import ApproachDirection
from mri_robot_core.models import (
    FRAME_BASE_LINK,
    FRAME_PHANTOM,
    FRAME_POINTER_TIP,
    ApproachPose,
    PlanSnapshot,
    PlanValidityPolicy,
    RobotActionState,
    RobotPlan,
    TrackingSample,
    Transform,
)
from mri_robot_core.navigation import (
    NavigationInputs,
    PlanningReadiness,
    build_plan_snapshot,
    check_planning,
)
from mri_robot_core.project import ProjectManifest
from mri_robot_core.workcell import CollisionScene, build_collision_scene
from mri_robot_service.bridge_client import (
    BridgeClient,
    BridgePlan,
    PlanRequest,
    SceneRequest,
    TransformInput,
)
from mri_robot_service.config import is_loopback_host
from mri_robot_service.jobs import CommitContext, JobContext, JobResult
from mri_robot_service.live.cell import Cell, load_cell
from mri_robot_service.live.inputs import TrackingTriple, build_inputs, robot_status

__all__ = [
    "COMMITTER_PATH",
    "HANDLER_PATH",
    "PLAN_OUTPUT_ROLE",
    "TRAJECTORY_ROLE",
    "TRAJECTORY_SCHEMA",
    "PlanJobParameters",
    "TrajectoryDocument",
    "commit_plan",
    "plan_id_of_job",
    "run_plan",
    "scene_from_document",
    "trimmed_error",
]

HANDLER_PATH: Final = "mri_robot_service.live.plan_job:run_plan"
COMMITTER_PATH: Final = "mri_robot_service.live.plan_job:commit_plan"
TRAJECTORY_ROLE: Final = "trajectory"
PLAN_OUTPUT_ROLE: Final = "robot_plan"
TRAJECTORY_SCHEMA: Final = "cortexnav.robot_trajectory"

_FEED_TIMEOUT_S: Final = 2.0
_DETAIL_LIMIT_BYTES: Final = 4096
"""Largest size of the bridge's own document kept in an error's details."""


class PlanJobParameters(BaseModel):
    """The stored configuration of a planning job.

    ``service_url`` and ``bridge_url`` are loopback addresses. ``standoff_m`` is the
    distance of the pointer tip from the phantom surface in metres and
    ``approach_direction`` a unit vector in ``phantom`` from the target outward; ``None``
    takes the workcell's defaults. The planner settings are passed to the bridge, which
    applies its own defaults for those left ``None``.
    """

    model_config = ConfigDict(extra="forbid")

    target_id: str
    service_url: str
    bridge_url: str
    bridge_connect_timeout_s: float = 0.5
    bridge_timeout_s: float = 30.0
    standoff_m: float | None = None
    approach_direction: tuple[float, float, float] | None = None
    planner_id: str | None = None
    planning_time_s: float | None = None
    planning_attempts: int | None = None
    velocity_scaling: float | None = None
    acceleration_scaling: float | None = None

    def direction(self) -> ApproachDirection | None:
        """The requested approach direction in ``phantom``, or ``None`` for the default."""
        if self.approach_direction is None:
            return None
        return ApproachDirection(frame=FRAME_PHANTOM, vector=self.approach_direction)


class SceneRecord(BaseModel):
    """The collision scene a plan was made in, enough to build it again.

    ``T_base_link_from_phantom`` is the phantom pose the scene was built for, in metres.
    """

    model_config = ConfigDict(extra="forbid")

    revision: int
    content_sha256: str
    mesh_max_deviation_m: float
    T_base_link_from_phantom: Transform


class TrajectoryDocument(BaseModel):
    """Content of a plan's trajectory artifact.

    ``bridge_plan`` is the bridge's plan document as it was received. ``timing`` holds
    durations in seconds measured on the raw monotonic clock.
    """

    model_config = ConfigDict(extra="forbid")

    schema_name: str = Field(default=TRAJECTORY_SCHEMA, alias="schema")
    schema_version: int = 1
    plan_id: str
    bridge_plan_id: str
    target_id: str
    standoff_m: float | None
    approach_direction: tuple[float, float, float] | None
    scene: SceneRecord
    timing: dict[str, float | None]
    bridge_plan: dict[str, JsonValue]


def plan_id_of_job(job_id: str) -> str:
    """The id of the plan a planning job produces; a rerun of the job gets its own."""
    return "plan_" + job_id.removeprefix("job_")


def trimmed_error(error: CortexNavError) -> CortexNavError:
    """Return the error with the bridge's own document left out when it is large.

    A job's error travels in events, which are small. The bridge's code, HTTP status and
    operation stay; a long document is replaced by its ``message``.
    """
    details = dict(error.details)
    document = details.get("bridge")
    if document is None or len(json.dumps(document, default=str)) <= _DETAIL_LIMIT_BYTES:
        return error
    kept: dict[str, Any] = {}
    if isinstance(document, Mapping):
        kept = {
            key: value
            for key, value in document.items()
            if isinstance(value, str | int | float | bool) and len(str(value)) <= 512
        }
    details["bridge"] = kept
    return CortexNavError(
        error.code,
        error.message,
        error.affected,
        recoverable=error.recoverable,
        action=error.action,
        details=details,
    )


def _robot_not_ready(error: CortexNavError) -> CortexNavError:
    """The planning refusal for a bridge that cannot be reached."""
    return CortexNavError(
        ErrorCode.ROBOT_NOT_READY,
        f"The robot cannot plan now: {error.message}",
        "robot",
        action="Start the robot stack, wait until it reports ready, then plan again.",
        details={"bridge": trimmed_error(error).to_dict()},
    )


# --------------------------------------------------------------------------------------
# What the worker reads
# --------------------------------------------------------------------------------------


def _sample(document: Any) -> TrackingSample | None:
    return None if document is None else TrackingSample.model_validate_json(json.dumps(document))


class _TrackingFeed:
    """Reads the newest tracking samples of a project from the service over loopback."""

    def __init__(self, service_url: str, project_id: str) -> None:
        host = httpx.URL(service_url).host
        if not is_loopback_host(host):
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"The planning job reads tracking from a loopback address only; {host!r} is "
                "not one.",
                "parameters.service_url",
                recoverable=False,
            )
        self._client = httpx.Client(base_url=service_url, timeout=_FEED_TIMEOUT_S)
        self._path = f"/projects/{project_id}/tracking/samples"

    def read(self) -> TrackingTriple:
        try:
            response = self._client.get(self._path)
            response.raise_for_status()
            body = response.json()
            return TrackingTriple(
                latest=_sample(body["latest"]),
                accepted=_sample(body["accepted"]),
                rejected=_sample(body["rejected"]),
            )
        except (httpx.HTTPError, KeyError, ValueError, ValidationError) as exc:
            raise CortexNavError(
                ErrorCode.TRACKING_UNAVAILABLE,
                f"The planning job could not read tracking from the service: {type(exc).__name__}.",
                "tracking",
                action="Check that the service is running, then plan again.",
            ) from exc

    def close(self) -> None:
        self._client.close()


class _Planner:
    """One planning run: the project as the job saw it, the feed and the bridge."""

    def __init__(
        self,
        context: JobContext,
        parameters: PlanJobParameters,
        cell: Cell,
        feed: _TrackingFeed,
        bridge: BridgeClient,
    ) -> None:
        self.context = context
        self.parameters = parameters
        self.cell = cell
        self.feed = feed
        self.bridge = bridge
        self.manifest: ProjectManifest = context.project.manifest

    def check(self, scene: CollisionScene | None) -> tuple[NavigationInputs, PlanningReadiness]:
        """Read tracking and the robot now and check the planning conditions."""
        tracking = self.feed.read()
        try:
            health = self.bridge.health()
            state = self.bridge.state()
        except CortexNavError as error:
            if error.code is ErrorCode.BRIDGE_UNAVAILABLE:
                raise _robot_not_ready(error) from error
            raise
        now = monotonic_ns()
        inputs = build_inputs(
            self.manifest,
            self.cell,
            target_id=self.parameters.target_id,
            tracking=tracking,
            robot=robot_status(health, state, now),
            scene=scene,
            standoff_m=self.parameters.standoff_m,
            approach_direction=self.parameters.direction(),
        )
        return inputs, check_planning(inputs, now)

    def navigation_ready(self) -> Transform:
        """Require a valid navigation state; return the tracked ``T_base_link_from_phantom``.

        The robot's readiness and the scene are judged later, once the scene is loaded.
        """
        navigation = self.check(None)[1].navigation
        if not navigation.valid or navigation.T_base_link_from_phantom is None:
            PlanningReadiness(
                allowed=False, reasons=navigation.reasons, navigation=navigation
            ).require_allowed()
            raise CortexNavError(
                ErrorCode.FRAME_CHAIN_INCOMPLETE,
                "The phantom pose in base_link is not known, so no scene can be built.",
                "transform:T_base_link_from_phantom",
            )
        return navigation.T_base_link_from_phantom

    def snapshot(self, scene: CollisionScene) -> tuple[PlanSnapshot, ApproachPose]:
        """Check every planning condition with the scene loaded and capture the snapshot."""
        inputs, readiness = self.check(scene)
        approach = readiness.require_allowed().navigation.approach_in_base_link
        assert approach is not None, "an allowed plan has an approach pose"
        return build_plan_snapshot(inputs, readiness, utc_now_iso()), approach

    def request(self, plan_id: str, approach: ApproachPose, scene: CollisionScene) -> PlanRequest:
        """The bridge request for the standoff pose ``T_base_link_from_pointer_tip``."""
        parameters = self.parameters
        return PlanRequest(
            target=TransformInput(
                parent_frame=FRAME_BASE_LINK,
                child_frame=FRAME_POINTER_TIP,
                matrix=approach.tcp_pose.matrix,
            ),
            plan_id=plan_id,
            scene_revision=scene.label,
            planner_id=parameters.planner_id,
            planning_time_s=parameters.planning_time_s,
            planning_attempts=parameters.planning_attempts,
            velocity_scaling=parameters.velocity_scaling,
            acceleration_scaling=parameters.acceleration_scaling,
        )


# --------------------------------------------------------------------------------------
# The worker function
# --------------------------------------------------------------------------------------


def _parameters(context: JobContext) -> PlanJobParameters:
    try:
        return PlanJobParameters.model_validate(dict(context.parameters))
    except ValidationError as exc:
        first = exc.errors()[0]
        field = ".".join(str(part) for part in first["loc"]) or "parameters"
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The planning job's parameters are not valid: {field}: {first['msg']}.",
            f"parameters.{field}",
        ) from exc


def _write_trajectory(
    context: JobContext,
    parameters: PlanJobParameters,
    plan_id: str,
    plan: BridgePlan,
    scene: CollisionScene,
    pose: Transform,
    timing: dict[str, float | None],
) -> None:
    document = TrajectoryDocument(
        plan_id=plan_id,
        bridge_plan_id=plan.plan_id,
        target_id=parameters.target_id,
        standoff_m=parameters.standoff_m,
        approach_direction=parameters.approach_direction,
        scene=SceneRecord(
            revision=scene.revision,
            content_sha256=scene.content_sha256,
            mesh_max_deviation_m=scene.mesh_max_deviation_m,
            T_base_link_from_phantom=pose,
        ),
        timing=timing,
        bridge_plan=plan.model_dump(mode="json", by_alias=True),
    )
    path = context.temp_dir / "trajectory.json"
    path.write_text(document.model_dump_json(by_alias=True, indent=1), encoding="utf-8")


def run_plan(context: JobContext) -> JobResult:
    """Plan a motion to the standoff pose of the job's target. Runs in a worker process.

    Raises ``CortexNavError``: ``ROBOT_NOT_READY`` when the bridge cannot be reached or the
    robot is not ready; the navigation rules' own code for a condition that fails (stale
    tracking, missing registration, and so on); ``TARGET_UNREACHABLE`` and the bridge's
    other refusals as the bridge reports them.
    """
    parameters = _parameters(context)
    plan_id = plan_id_of_job(context.job_id)
    cell = load_cell(context.project)
    feed = _TrackingFeed(parameters.service_url, context.project_id)
    bridge = BridgeClient(
        parameters.bridge_url,
        connect_timeout_s=parameters.bridge_connect_timeout_s,
        timeout_s=parameters.bridge_timeout_s,
    )
    try:
        planner = _Planner(context, parameters, cell, feed, bridge)
        context.report_progress(0.05, "Checking navigation and the robot")
        pose = planner.navigation_ready()
        context.raise_if_cancelled()

        context.report_progress(0.2, "Sending the collision scene")
        scene = build_collision_scene(cell.workcell, pose, cell.phantom)
        scene_started = monotonic_ns()
        bridge.put_scene(SceneRequest.model_validate(scene.to_bridge()))
        scene_put_s = ns_to_s(monotonic_ns() - scene_started)
        context.raise_if_cancelled()

        context.report_progress(0.4, "Checking the planning conditions")
        snapshot, approach = planner.snapshot(scene)
        context.report_progress(0.5, "Planning the motion")
        plan_started = monotonic_ns()
        plan = bridge.create_plan(planner.request(plan_id, approach, scene))
        request_s = ns_to_s(monotonic_ns() - plan_started)
    except CortexNavError as error:
        if error.code is ErrorCode.BRIDGE_UNAVAILABLE:
            raise _robot_not_ready(error) from error
        raise trimmed_error(error) from error
    finally:
        bridge.close()
        feed.close()

    timing: dict[str, float | None] = {
        "planning_duration_s": plan.timing.planning_duration_s,
        "moveit_planning_time_s": plan.timing.moveit_planning_time_s,
        "plan_request_duration_s": request_s,
        "scene_put_duration_s": scene_put_s,
        "trajectory_duration_s": plan.trajectory.duration_s,
    }
    _write_trajectory(context, parameters, plan_id, plan, scene, pose, timing)
    context.report_progress(0.95, "Storing the plan")
    policy = cell.workcell.thresholds.policy
    return JobResult(
        files=(
            context.output_file(
                TRAJECTORY_ROLE, "trajectory.json", media_type="application/json", extension="json"
            ),
        ),
        data={
            "plan_id": plan_id,
            "bridge_plan_id": plan.plan_id,
            "approach_pose": approach.model_dump(mode="json"),
            "snapshot": snapshot.model_dump(mode="json"),
            "validity_policy": policy.model_dump(mode="json"),
            "planning_outcome": plan.outcome.model_dump_json(),
            "planning_time_s": plan.timing.planning_duration_s,
        },
        summary={
            "plan_id": plan_id,
            "target_id": parameters.target_id,
            "scene_revision": scene.label,
            "planning_time_s": plan.timing.planning_duration_s,
            "trajectory_duration_s": plan.trajectory.duration_s,
            "planned_tip_position_error_m": plan.planned_tip.position_error_m,
            "planned_tip_orientation_error_rad": plan.planned_tip.orientation_error_rad,
        },
    )


# --------------------------------------------------------------------------------------
# The committer
# --------------------------------------------------------------------------------------


def commit_plan(context: CommitContext) -> Mapping[str, str]:
    """Store the plan of a finished planning job, in the save that stores its trajectory."""
    data = context.data
    now = context.editor.now_utc
    plan = RobotPlan(
        id=str(data["plan_id"]),
        state=RobotActionState.READY,
        approach_pose=ApproachPose.model_validate_json(json.dumps(data["approach_pose"])),
        snapshot=PlanSnapshot.model_validate_json(json.dumps(data["snapshot"])),
        validity_policy=PlanValidityPolicy.model_validate_json(json.dumps(data["validity_policy"])),
        trajectory_artifact_id=context.artifacts[TRAJECTORY_ROLE].id,
        bridge_plan_id=str(data["bridge_plan_id"]),
        planning_outcome=str(data["planning_outcome"]),
        planning_time_s=float(str(data["planning_time_s"])),
        job_id=context.job.id,
        created_utc=now,
        updated_utc=now,
    )
    context.editor.put(plan, expected_revision=0)
    return {PLAN_OUTPUT_ROLE: plan.id}


def scene_from_document(cell: Cell, document: TrajectoryDocument) -> CollisionScene:
    """Build again the collision scene a plan was made in, from the present setup.

    The revision of the result equals the recorded one exactly when the workcell and the
    phantom geometry are what they were at planning.
    """
    return build_collision_scene(
        cell.workcell,
        document.scene.T_base_link_from_phantom,
        cell.phantom,
        mesh_max_deviation_m=document.scene.mesh_max_deviation_m,
    )
