"""The robot: state, motion plans, execution and stop.

Planning runs as a persistent job. An execution is checked against the present state when
it is requested and supervised until the robot bridge reports its end. What happened to a
motion is always what the bridge reports. Lengths are metres, angles radians, durations
seconds on the raw monotonic clock.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Path, Request

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import RobotActionState
from mri_robot_core.project import ProjectStore
from mri_robot_service.config import is_loopback_host
from mri_robot_service.http_errors import error_responses
from mri_robot_service.live.bridge_watch import BridgePicture
from mri_robot_service.live.execution import ExecutionRecord, tip_transform
from mri_robot_service.live.inputs import action_state_of
from mri_robot_service.live.robot import PlanDetail, PlanOptions
from mri_robot_service.live.runtime import LiveDep, LiveServices
from mri_robot_service.logging_setup import current_trace_id
from mri_robot_service.routers.navigation import plan_validity_view
from mri_robot_service.routers.projects import ProjectId
from mri_robot_service.schemas import RobotBackendIdentity
from mri_robot_service.schemas_live import (
    ExecutionStarted,
    PlanList,
    PlanRequestBody,
    PlanSubmitted,
    PlanView,
    RobotAction,
    RobotJoints,
    RobotView,
    StopRequestBody,
    StopView,
)
from mri_robot_service.services import ServicesDep

__all__ = ["router"]

router = APIRouter(tags=["robot"])

PlanId = Annotated[
    str, Path(description="Identifier of the robot plan.", examples=["plan_3f9a1c2b7d4e"])
]

_SETUP_ERRORS = (
    ErrorCode.CALIBRATION_MISSING,
    ErrorCode.CALIBRATION_INVALID,
    ErrorCode.ARTIFACT_CORRUPTED,
)
_NAVIGATION_ERRORS = (
    ErrorCode.FRAME_CHAIN_INCOMPLETE,
    ErrorCode.TRACKING_STALE,
    ErrorCode.TRACKING_UNAVAILABLE,
    ErrorCode.TRACKING_AMBIGUOUS,
    ErrorCode.TARGET_OUTSIDE_PHANTOM,
    ErrorCode.REGISTRATION_QUALITY_FAILED,
)


def _robot_view(
    services_url: str, project_id: str, picture: BridgePicture, execution: ExecutionRecord | None
) -> RobotView:
    health, state = picture.health, picture.state
    backend = joints = action = None
    if health is not None:
        backend = RobotBackendIdentity(
            hardware_plugin=health.backend.hardware_plugin,
            expected_hardware_plugin=health.backend.expected_hardware_plugin,
            verified=health.backend.verified,
            violation=health.backend.violation,
            simulation=health.simulation,
            detail=health.backend.detail,
        )
    if state is not None:
        joints = RobotJoints(
            joint_names=list(state.joint_names),
            positions_rad=list(state.joint_positions),
            velocities_rad_s=list(state.joint_velocities),
            age_s=state.joint_state_age_s,
        )
        action = RobotAction(
            state=action_state_of(state.execution),
            active_plan_id=state.execution.active_plan_id,
            last_plan_id=state.execution.last_plan_id,
            last_error_code=state.execution.last_error_code,
            last_message=state.execution.last_message,
        )
    return RobotView(
        project_id=project_id,
        bridge_url=services_url,
        available=picture.available,
        problem=picture.problem,
        observed_age_s=picture.age_s(),
        ready=None if health is None else health.ready,
        not_ready_reasons=[] if health is None else list(health.not_ready_reasons),
        backend=backend,
        joints=joints,
        tcp=None if state is None else tip_transform(state),
        scene_loaded=None if state is None else state.scene_loaded,
        scene_revision=None if state is None else state.scene_revision,
        action=action,
        execution=execution,
    )


def _plan_view(
    live: LiveServices, store: ProjectStore, detail: PlanDetail, *, check: bool
) -> PlanView:
    validity = None
    if check and detail.plan.state is RobotActionState.READY:
        validity = plan_validity_view(live.robot.check_plan(store, detail.plan, ask_bridge=False))
    return PlanView(
        plan=detail.plan,
        invalidated_reason=detail.invalidated_reason,
        execution=detail.execution,
        validity=validity,
    )


def _service_url(request: Request) -> str:
    """The loopback URL this service answers at, for the planning worker."""
    server = request.scope.get("server")
    if not server or not is_loopback_host(str(server[0])):
        raise CortexNavError(
            ErrorCode.INVALID_STATE,
            "The service does not know a loopback address the planning worker can read "
            "tracking from.",
            "service",
            recoverable=False,
        )
    host, port = str(server[0]), int(server[1])
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


@router.get(
    "/projects/{project_id}/robot",
    response_model=RobotView,
    summary="Get the robot state",
    description=(
        "Returns what the robot bridge reports: readiness with its reasons, the identity of "
        "the hardware backend with the statement that it is a simulation on mock hardware, "
        "the joints in radians, the pointer tip pose `T_base_link_from_pointer_tip` in "
        "metres, the loaded collision scene and the state of the current action, together "
        "with the execution this service supervises. A bridge that does not answer is a "
        "state of this document (`available` false), not an error."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def get_robot(project_id: ProjectId, services: ServicesDep, live: LiveDep) -> RobotView:
    """Return the robot state."""
    services.projects.get(project_id)
    overview = live.robot.overview()
    return _robot_view(
        services.settings.bridge_url, project_id, overview.picture, overview.execution
    )


@router.post(
    "/projects/{project_id}/robot/plans",
    response_model=PlanSubmitted,
    status_code=202,
    summary="Request a motion plan to a target",
    description=(
        "Checks that planning can start and queues a planning job. The job builds the "
        "collision scene for the phantom pose tracked at that moment, loads it into the "
        "planner, requests a plan to the standoff pose and stores the plan with a snapshot "
        "of everything it depends on and its trajectory as an artifact. Follow the job or "
        "the `robot.plan_ready` and `robot.plan_failed` events. Refused with "
        "`ROBOT_NOT_READY` when the bridge does not answer or the robot is moving, with "
        "`INVALID_STATE` while another plan is being made, and with the navigation rules' "
        "own code (for example `TRACKING_STALE` or `FRAME_CHAIN_INCOMPLETE`) when "
        "navigation to the target is not valid now."
    ),
    responses=error_responses(
        ErrorCode.NOT_FOUND,
        ErrorCode.ROBOT_NOT_READY,
        ErrorCode.INVALID_STATE,
        *_SETUP_ERRORS,
        *_NAVIGATION_ERRORS,
    ),
)
def request_plan(
    project_id: ProjectId,
    body: PlanRequestBody,
    request: Request,
    services: ServicesDep,
    live: LiveDep,
) -> PlanSubmitted:
    """Queue a planning job."""
    store = services.projects.get(project_id)
    options = PlanOptions(
        standoff_m=body.standoff_m,
        approach_direction=body.approach_direction,
        planner_id=body.planner_id,
        planning_time_s=body.planning_time_s,
        planning_attempts=body.planning_attempts,
        velocity_scaling=body.velocity_scaling,
        acceleration_scaling=body.acceleration_scaling,
    )
    job, plan_id = live.robot.request_plan(
        store,
        body.target_id,
        options,
        service_url=_service_url(request),
        trace_id=current_trace_id(),
    )
    return PlanSubmitted(job=job, plan_id=plan_id)


@router.get(
    "/projects/{project_id}/robot/plans",
    response_model=PlanList,
    summary="List the robot plans of a project",
    description=(
        "Returns every stored plan, newest first, with its state, the reason it was "
        "invalidated if it was, and the record of its execution with the measured times."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def list_plans(project_id: ProjectId, services: ServicesDep, live: LiveDep) -> PlanList:
    """Return the stored plans."""
    store = services.projects.get(project_id)
    live.robot.settle(store)
    plans = sorted(
        store.manifest.robot_plans.values(),
        key=lambda plan: (plan.created_utc, plan.id),
        reverse=True,
    )
    return PlanList(
        plans=[
            _plan_view(live, store, live.robot.detail(store, plan), check=False) for plan in plans
        ]
    )


@router.get(
    "/projects/{project_id}/robot/plans/{plan_id}",
    response_model=PlanView,
    summary="Get a robot plan",
    description=(
        "Returns one plan with its snapshot, its state, the record of its execution and, "
        "while it is `READY`, its validity against the present state: what has changed "
        "since planning and what blocks execution now."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def get_plan(
    project_id: ProjectId, plan_id: PlanId, services: ServicesDep, live: LiveDep
) -> PlanView:
    """Return one plan."""
    store = services.projects.get(project_id)
    plan = live.robot.require_plan(store, plan_id)
    live.robot.settle(store)
    return _plan_view(live, store, live.robot.detail(store, plan), check=True)


@router.post(
    "/projects/{project_id}/robot/plans/{plan_id}/execute",
    response_model=ExecutionStarted,
    status_code=202,
    summary="Execute a robot plan",
    description=(
        "Checks the plan against the present state and starts the motion. The plan is "
        "refused with `PLAN_INVALIDATED` and the specific reasons when the phantom moved "
        "more than the policy allows, the robot's joints differ from the planned start, "
        "the collision scene changed, or the target, a registration or a calibration was "
        "revised; the plan is then marked invalid. A plan that is still valid but cannot "
        "run now is refused with the blocking condition's code, such as `TRACKING_STALE` "
        "or `ROBOT_NOT_READY`, and stays `READY`. Once started, the motion is supervised "
        "at the monitoring interval and stopped when tracking goes stale, the phantom "
        "moves or an input changes. The outcome is what the robot bridge reports; follow "
        "`robot.execution_finished`."
    ),
    responses=error_responses(
        ErrorCode.NOT_FOUND,
        ErrorCode.INVALID_STATE,
        ErrorCode.PLAN_INVALIDATED,
        ErrorCode.TRACKING_STALE,
        ErrorCode.TRACKING_UNAVAILABLE,
        ErrorCode.ROBOT_NOT_READY,
        ErrorCode.BRIDGE_UNAVAILABLE,
        ErrorCode.SCENE_NOT_LOADED,
    ),
)
def execute_plan(
    project_id: ProjectId, plan_id: PlanId, services: ServicesDep, live: LiveDep
) -> ExecutionStarted:
    """Start the supervised execution of a plan."""
    store = services.projects.get(project_id)
    record = live.robot.execute(store, plan_id, current_trace_id())
    return ExecutionStarted(plan_id=plan_id, state=record.state, execution=record)


@router.post(
    "/projects/{project_id}/robot/stop",
    response_model=StopView,
    summary="Stop the robot",
    description=(
        "Sends a stop request to the robot bridge at once and returns the bridge's answer. "
        "The stop is complete when the action state reads `STOPPED`: the times the request "
        "was sent, the bridge acknowledged it and the robot came to rest appear in the "
        "plan's execution record and in `robot.stop_acknowledged`. When the bridge does not "
        "answer, the request fails with `BRIDGE_UNAVAILABLE`, the outcome of a running "
        "motion stays unknown, and the stop is repeated until the bridge answers."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND, ErrorCode.BRIDGE_UNAVAILABLE),
)
def stop_robot(
    project_id: ProjectId,
    services: ServicesDep,
    live: LiveDep,
    body: StopRequestBody | None = None,
) -> StopView:
    """Forward a stop request to the bridge."""
    services.projects.get(project_id)
    reason = None if body is None else body.reason
    outcome = live.robot.stop(project_id, reason, current_trace_id())
    execution = outcome.execution
    times = None if execution is None else execution.stop
    return StopView(
        accepted=outcome.result.accepted,
        bridge_state=RobotActionState(outcome.result.state.value),
        bridge_active_plan_id=outcome.result.active_plan_id,
        plan_id=outcome.plan_id,
        requested_monotonic_ns=outcome.requested_monotonic_ns,
        bridge_requested_monotonic_ns=outcome.result.stop_requested_mono_raw_ns,
        acknowledged_monotonic_ns=None if times is None else times.acknowledged_monotonic_ns,
        at_rest_monotonic_ns=None if times is None else times.at_rest_monotonic_ns,
        message=outcome.result.message,
        execution=execution,
    )
