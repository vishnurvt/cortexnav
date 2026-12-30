"""Navigation: the setup a project uses, the state at this instant and what to draw.

The navigation state is evaluated on request from the stored project, the newest tracking
samples and the robot bridge's newest answer. A project in a bad state yields a document
with reasons, never an error. Lengths are metres; ages are seconds on the raw clock.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Query

from mri_robot_core.clock import monotonic_ns, utc_now_iso
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.geometry import ApproachDirection
from mri_robot_core.models import (
    FRAME_BASE_LINK,
    FRAME_PHANTOM,
    FRAME_POINTER_TIP,
    ErrorInfo,
    RobotPlan,
)
from mri_robot_core.navigation import NavigationState, evaluate_navigation
from mri_robot_core.project import ProjectStore
from mri_robot_service.http_errors import build_model, error_responses
from mri_robot_service.live.cell import (
    ROLES,
    ManifestFile,
    default_manifest_file,
    read_manifest_file,
    setup_of,
)
from mri_robot_service.live.display import display_objects
from mri_robot_service.live.execution import tip_transform
from mri_robot_service.live.inputs import build_inputs
from mri_robot_service.live.robot import PlanCheck
from mri_robot_service.live.runtime import LiveDep, LiveServices
from mri_robot_service.logging_setup import current_trace_id
from mri_robot_service.paths import resolve_allowed_path
from mri_robot_service.routers.projects import ProjectId
from mri_robot_service.schemas_live import (
    DisplayFrame,
    NavigationApproach,
    NavigationDisplay,
    NavigationSetup,
    NavigationSetupRequest,
    NavigationTarget,
    NavigationTracking,
    NavigationView,
    PlanValidityView,
    SetupEntry,
)
from mri_robot_service.services import ServicesDep

__all__ = ["plan_validity_view", "router"]

router = APIRouter(tags=["navigation"])

_UNIT_TOLERANCE = 1e-6

_SETUP_ERRORS = (
    ErrorCode.NOT_FOUND,
    ErrorCode.CALIBRATION_MISSING,
    ErrorCode.CALIBRATION_INVALID,
    ErrorCode.ARTIFACT_CORRUPTED,
)


# --------------------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------------------


def _setup_view(
    live: LiveServices, store: ProjectStore, changed: bool | None = None
) -> NavigationSetup:
    manifest = store.manifest
    record = setup_of(manifest)
    problem: ErrorInfo | None = None
    try:
        live.cell(store)
    except CortexNavError as error:
        problem = ErrorInfo.from_error(error)
    configuration = manifest.tracking
    camera = board = None
    if configuration is not None:
        camera = manifest.camera_calibrations.get(configuration.camera_calibration_id or "")
        board = manifest.board_calibrations.get(configuration.board_calibration_id or "")
    entries = {
        role: None if record is None else SetupEntry.model_validate(record[role]) for role in ROLES
    }
    return NavigationSetup(
        project_id=store.project_id,
        installed=record is not None,
        usable=problem is None,
        changed=changed,
        tracking_revision=manifest.revision_of("tracking"),
        workcell=entries["workcell"],
        phantom=entries["phantom"],
        tracking_manifest=entries["tracking_manifest"],
        camera_calibration_id=None if camera is None else camera.id,
        camera_calibration_version=None if camera is None else camera.version,
        board_calibration_id=None if board is None else board.id,
        board_calibration_version=None if board is None else board.version,
        problem=problem,
    )


def _chosen_file(role: str, path: str | None, roots: tuple[Path, ...]) -> ManifestFile:
    if path is None:
        return default_manifest_file(role)
    resolved = resolve_allowed_path(
        path,
        roots,
        purpose="navigation setup manifest",
        no_roots_action="Set CORTEXNAV_DATA_ROOTS to the directories that hold your manifests.",
    )
    return read_manifest_file(role, resolved, origin="file")


@router.get(
    "/projects/{project_id}/navigation/setup",
    response_model=NavigationSetup,
    summary="Get the navigation setup of a project",
    description=(
        "Returns which workcell, phantom design and tracking manifest the project uses, "
        "each with the artifact that holds it and its SHA-256, and whether the stored "
        "files still match those hashes. A missing or damaged setup is reported in "
        "`problem`, not as an error."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def get_navigation_setup(
    project_id: ProjectId, services: ServicesDep, live: LiveDep
) -> NavigationSetup:
    """Return the stored navigation setup."""
    return _setup_view(live, services.projects.get(project_id))


@router.put(
    "/projects/{project_id}/navigation/setup",
    response_model=NavigationSetup,
    summary="Set the navigation setup of a project",
    description=(
        "Stores the workcell, the phantom design and the tracking manifest the project "
        "navigates with, as artifacts with their hashes, and stores the tracking manifest's "
        "camera and board calibration as versioned project records. A path left out takes "
        "the installation's default; a path must lie under a configured data root. The "
        "manifests are checked first: a calibration that does not match its fingerprint is "
        "refused with `CALIBRATION_INVALID` and nothing is written. Storing the setup the "
        "project already has changes nothing. A change stops running tracking and makes "
        "plans that used the earlier calibration invalid."
    ),
    responses=error_responses(
        *_SETUP_ERRORS, ErrorCode.PATH_NOT_ALLOWED, ErrorCode.REVISION_CONFLICT
    ),
)
def put_navigation_setup(
    project_id: ProjectId, body: NavigationSetupRequest, services: ServicesDep, live: LiveDep
) -> NavigationSetup:
    """Store a navigation setup."""
    store = services.projects.get(project_id)
    roots = services.settings.data_roots
    files = {
        "workcell": _chosen_file("workcell", body.workcell_path, roots),
        "phantom": _chosen_file("phantom", body.phantom_path, roots),
        "tracking_manifest": _chosen_file("tracking_manifest", body.tracking_manifest_path, roots),
    }
    _, changed = live.install_setup(store, files, current_trace_id())
    return _setup_view(live, store, changed)


# --------------------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------------------


def plan_validity_view(check: PlanCheck) -> PlanValidityView:
    """A plan check as the API returns it."""
    report = check.report
    return PlanValidityView(
        plan_id=check.plan.id,
        state=check.plan.state,
        valid=check.valid,
        executable=check.executable,
        invalidations=list(check.invalidations),
        blocks=list(check.blocks),
        changes=list(check.changes),
        phantom_translation_m=None if report is None else report.phantom_translation_m,
        phantom_rotation_rad=None if report is None else report.phantom_rotation_rad,
        max_joint_delta_rad=None if report is None else report.max_joint_delta_rad,
    )


def _newest_plan(store: ProjectStore, target_id: str | None) -> RobotPlan | None:
    plans = [
        plan for plan in store.manifest.robot_plans.values() if plan.snapshot.target_id == target_id
    ]
    return max(plans, key=lambda plan: (plan.created_utc, plan.id), default=None)


def _unusable(store: ProjectStore, target_id: str | None, error: CortexNavError) -> NavigationView:
    """The navigation document of a project whose setup cannot be used."""
    target = None if target_id is None else store.manifest.targets.get(target_id)
    reason = ErrorInfo.from_error(error)
    return NavigationView(
        project_id=store.project_id,
        target_id=target_id,
        evaluated_monotonic_ns=monotonic_ns(),
        evaluated_utc=utc_now_iso(),
        valid=False,
        reasons=[reason],
        chain=[],
        chain_complete=False,
        tracking=NavigationTracking(usable=False, age_s=None, reason=reason),
        T_base_link_from_phantom=None,
        target=NavigationTarget(image=target, phantom=None, base_link=None),
        approach=None,
        plan=None,
    )


def _approach(state: NavigationState, standoff_m: float) -> NavigationApproach | None:
    computed = state.approach
    if computed is None:
        return None
    pose = state.approach_in_base_link
    return NavigationApproach(
        standoff_m=standoff_m,
        approach_direction_phantom=computed.approach_direction,
        direction_source=computed.direction_source,
        pose=pose,
        pointer_ray=None if pose is None else pose.pointing_ray,
        workspace=state.workspace,
    )


def _requested_direction(vector: list[float] | None) -> ApproachDirection | None:
    """The approach direction of a request; a vector that is no direction is refused."""
    if vector is None:
        return None
    length = math.sqrt(sum(value * value for value in vector))
    if not math.isfinite(length) or abs(length - 1.0) > _UNIT_TOLERANCE:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The approach direction must be a unit vector; its length is {length:.6g}.",
            "approach_direction",
            action="Divide the direction by its length and try again.",
            details={"length": length if math.isfinite(length) else None},
        )
    return build_model(
        ApproachDirection,
        "approach direction",
        "approach_direction",
        frame=FRAME_PHANTOM,
        vector=tuple(vector),
    )


Standoff = Annotated[
    float | None,
    Query(
        gt=0,
        le=0.5,
        description="Distance of the pointer tip from the phantom surface in metres; "
        "left out, the workcell's default is used.",
    ),
]
Direction = Annotated[
    list[float] | None,
    Query(
        min_length=3,
        max_length=3,
        description="Approach direction as three numbers: a unit vector in `phantom` from "
        "the target outward. Give the parameter three times. Left out, the default rule "
        "chooses the direction.",
    ),
]


@router.get(
    "/projects/{project_id}/navigation",
    response_model=NavigationView,
    summary="Get the navigation state of a target",
    description=(
        "Evaluates navigation at this instant. `chain` has one row per transform from "
        "`base_link` to the image, with its source, version, age and validity. `valid` is "
        "true only when every row is valid, tracking is recent and the target lies inside "
        "the phantom; otherwise `reasons` lists every cause as a structured error. The "
        "target is given in its image frame, in `phantom` and in `base_link`, with the "
        "approach pose at the standoff, the approach direction and the pointer ray. `plan` "
        "holds the newest plan for the target against the present state. All lengths are "
        "metres. A project in a bad state yields this document with reasons, not an error."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def get_navigation(
    project_id: ProjectId,
    services: ServicesDep,
    live: LiveDep,
    target_id: Annotated[
        str | None,
        Query(description="The target to navigate to. Left out, no target is evaluated."),
    ] = None,
    standoff_m: Standoff = None,
    approach_direction: Direction = None,
) -> NavigationView:
    """Return the navigation state."""
    store = services.projects.get(project_id)
    direction = _requested_direction(approach_direction)
    try:
        inputs = build_inputs(
            store.manifest,
            live.cell(store),
            target_id=target_id,
            tracking=live.tracking.triple(project_id),
            standoff_m=standoff_m,
            approach_direction=direction,
        )
    except CortexNavError as error:
        return _unusable(store, target_id, error)
    now_ns = monotonic_ns()
    state = evaluate_navigation(inputs, now_ns)
    plan = _newest_plan(store, target_id)
    tracking = state.tracking
    return NavigationView(
        project_id=project_id,
        target_id=target_id,
        evaluated_monotonic_ns=now_ns,
        evaluated_utc=utc_now_iso(),
        valid=state.valid,
        reasons=list(state.reasons),
        chain=list(state.chain),
        chain_complete=state.chain_complete,
        tracking=NavigationTracking(
            usable=tracking.usable, age_s=tracking.age_s, reason=tracking.reason
        ),
        T_base_link_from_phantom=state.T_base_link_from_phantom,
        target=NavigationTarget(
            image=inputs.target,
            phantom=state.target_in_phantom,
            base_link=state.target_in_base_link,
        ),
        approach=_approach(state, inputs.effective_standoff_m),
        plan=(
            None
            if plan is None
            else plan_validity_view(live.robot.check_plan(store, plan, ask_bridge=False))
        ),
    )


# --------------------------------------------------------------------------------------
# Display
# --------------------------------------------------------------------------------------


def _phantom_frame(live: LiveServices, project_id: str, now_ns: int) -> DisplayFrame:
    session = live.tracking.session(project_id)
    name = f"T_{FRAME_BASE_LINK}_from_{FRAME_PHANTOM}"
    if session is None:
        return DisplayFrame(
            name=name,
            parent_frame=FRAME_BASE_LINK,
            child_frame=FRAME_PHANTOM,
            transform=None,
            valid=False,
            source="tracking",
            reason="Tracking has not been started.",
        )
    assessment = session.assess(now_ns)
    accepted = session.triple().accepted
    return DisplayFrame(
        name=name,
        parent_frame=FRAME_BASE_LINK,
        child_frame=FRAME_PHANTOM,
        transform=None if accepted is None else session.phantom_pose(accepted),
        valid=assessment.usable,
        source="tracking",
        reason=None if assessment.reason is None else assessment.reason.message,
    )


def _pointer_frame(live: LiveServices) -> DisplayFrame:
    picture = live.robot.overview().picture
    state = picture.state
    tip = None if state is None else tip_transform(state)
    reason = None
    if tip is None:
        problem = picture.problem
        reason = "The robot state is not known." if problem is None else problem.message
    return DisplayFrame(
        name=f"T_{FRAME_BASE_LINK}_from_{FRAME_POINTER_TIP}",
        parent_frame=FRAME_BASE_LINK,
        child_frame=FRAME_POINTER_TIP,
        transform=tip,
        valid=tip is not None,
        source="robot bridge",
        reason=reason,
    )


@router.get(
    "/projects/{project_id}/navigation/display",
    response_model=NavigationDisplay,
    summary="Get the geometry to draw for navigation",
    description=(
        "Returns the phantom surface, its base plate, the marker plate, the camera, the "
        "table and the pointer tool as boxes, meshes and segments, each in its own frame "
        "with the pose that places it, and the transforms that place the frames now: the "
        "tracked `T_base_link_from_phantom`, the calibrated `T_base_link_from_camera` and "
        "the robot's `T_base_link_from_pointer_tip`. A mesh encloses the true surface "
        "within `mesh_max_deviation_m`. All lengths are metres. The project needs a "
        "navigation setup; without one the request is refused with `CALIBRATION_MISSING`."
    ),
    responses=error_responses(*_SETUP_ERRORS),
)
def get_navigation_display(
    project_id: ProjectId,
    services: ServicesDep,
    live: LiveDep,
    mesh_max_deviation_m: Annotated[
        float,
        Query(
            ge=0.0001,
            le=0.01,
            description="How far a mesh may lie outside the true surface, in metres.",
        ),
    ] = 0.0005,
) -> NavigationDisplay:
    """Return the display document."""
    store = services.projects.get(project_id)
    cell = live.cell(store)
    now_ns = monotonic_ns()
    camera = cell.tracking.calibration.T_base_link_from_camera
    frames = [
        _phantom_frame(live, project_id, now_ns),
        DisplayFrame(
            name=camera.name,
            parent_frame=camera.parent_frame,
            child_frame=camera.child_frame,
            transform=camera,
            valid=True,
            source="camera calibration",
            reason=None,
        ),
        _pointer_frame(live),
    ]
    return NavigationDisplay(
        project_id=project_id,
        evaluated_monotonic_ns=now_ns,
        mesh_max_deviation_m=mesh_max_deviation_m,
        objects=display_objects(cell, mesh_max_deviation_m),
        frames=frames,
    )
