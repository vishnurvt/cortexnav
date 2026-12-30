"""From a stored project and live state to the inputs of the navigation rules.

:func:`build_inputs` gathers what :mod:`mri_robot_core.navigation` decides from: the target
and its volume, the registrations and their transforms, the calibration records, the newest
tracking samples, the robot's last report and the collision scene. It only selects and
passes on; every judgement stays in the navigation rules. The service and the planning job
both use it, so both see a project the same way.

Lengths are metres; ``T_A_from_B`` maps B into A.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar

from mri_robot_core.geometry import ApproachDirection
from mri_robot_core.models import (
    FRAME_IMAGE_REFERENCE,
    ImageRegistrationResult,
    PointRegistrationResult,
    RegistrationStatus,
    RobotActionState,
    RobotJointState,
    Target,
    TrackingSample,
    Transform,
    Volume,
)
from mri_robot_core.navigation import NavigationInputs, RobotStatus
from mri_robot_core.project import ProjectManifest
from mri_robot_core.workcell import CollisionScene
from mri_robot_service.bridge_client import BridgeExecution, BridgeHealth, BridgeState
from mri_robot_service.live.cell import Cell

__all__ = [
    "TrackingTriple",
    "action_state_of",
    "build_inputs",
    "plan_action_state",
    "robot_status",
    "select_image_registration",
    "select_point_registration",
]


_Result = TypeVar("_Result", PointRegistrationResult, ImageRegistrationResult)


@dataclass(frozen=True)
class TrackingTriple:
    """The newest tracking samples of a project.

    ``latest`` is the newest processed sample, valid or not; ``accepted`` the newest valid
    one; ``rejected`` the newest that speaks against the pose. Each is ``None`` when there
    is none.
    """

    latest: TrackingSample | None = None
    accepted: TrackingSample | None = None
    rejected: TrackingSample | None = None


def _newest(results: list[_Result]) -> _Result | None:
    """The result to navigate with: a valid one when there is one, the newest of those."""
    if not results:
        return None
    return max(
        results,
        key=lambda item: (
            item.status is RegistrationStatus.VALID,
            item.created_utc,
            item.version,
            item.id,
        ),
    )


def select_point_registration(manifest: ProjectManifest) -> PointRegistrationResult | None:
    """The point registration of the reference image, or ``None`` when there is none."""
    return _newest(
        [
            item
            for item in manifest.point_registrations.values()
            if item.image_frame == FRAME_IMAGE_REFERENCE
        ]
    )


def select_image_registration(
    manifest: ProjectManifest, moving_volume_id: str
) -> ImageRegistrationResult | None:
    """The image registration of one moving volume, or ``None`` when there is none."""
    return _newest(
        [
            item
            for item in manifest.image_registrations.values()
            if item.moving_volume_id == moving_volume_id
        ]
    )


def _transform(manifest: ProjectManifest, transform_id: str | None) -> Transform | None:
    return None if transform_id is None else manifest.transforms.get(transform_id)


def _current_revisions(
    manifest: ProjectManifest,
    *results: PointRegistrationResult | ImageRegistrationResult | None,
) -> dict[str, int]:
    keys = {key for item in results if item is not None for key in item.input_revisions}
    return {key: manifest.revision_of(key) for key in sorted(keys)}


def build_inputs(
    manifest: ProjectManifest,
    cell: Cell,
    *,
    target_id: str | None,
    tracking: TrackingTriple,
    robot: RobotStatus | None = None,
    scene: CollisionScene | None = None,
    standoff_m: float | None = None,
    approach_direction: ApproachDirection | None = None,
) -> NavigationInputs:
    """Gather the navigation inputs for one target of a project.

    ``target_id`` may be ``None`` or unknown; the rules then report that no target is
    selected. ``standoff_m`` (metres) and ``approach_direction`` (in ``phantom``) override
    the workcell's defaults.
    """
    target: Target | None = None if target_id is None else manifest.targets.get(target_id)
    volume: Volume | None = None
    if target is not None and target.source_volume_id is not None:
        volume = manifest.volumes.get(target.source_volume_id)
    point = select_point_registration(manifest)
    image: ImageRegistrationResult | None = None
    if volume is not None and volume.frame != FRAME_IMAGE_REFERENCE:
        image = select_image_registration(manifest, volume.id)
    configuration = manifest.tracking
    camera = board = None
    if configuration is not None:
        if configuration.camera_calibration_id is not None:
            camera = manifest.camera_calibrations.get(configuration.camera_calibration_id)
        if configuration.board_calibration_id is not None:
            board = manifest.board_calibrations.get(configuration.board_calibration_id)
    return NavigationInputs(
        workcell=cell.workcell,
        phantom=cell.phantom,
        volume=volume,
        target=target,
        point_registration=point,
        T_phantom_from_image_reference=_transform(
            manifest, None if point is None else point.T_phantom_from_image_id
        ),
        image_registration=image,
        T_image_reference_from_image_moving=_transform(
            manifest, None if image is None else image.T_image_reference_from_image_moving_id
        ),
        current_revisions=_current_revisions(manifest, point, image),
        camera_calibration=camera,
        T_base_link_from_camera=_transform(
            manifest, None if camera is None else camera.T_base_link_from_camera_id
        ),
        board_calibration=board,
        T_marker_board_from_phantom=_transform(
            manifest, None if board is None else board.T_marker_board_from_phantom_id
        ),
        tracking=tracking.latest,
        last_accepted_tracking=tracking.accepted,
        last_rejected_tracking=tracking.rejected,
        approach_direction=approach_direction,
        standoff_m=standoff_m,
        robot=robot,
        scene=scene,
    )


# --------------------------------------------------------------------------------------
# The robot's report
# --------------------------------------------------------------------------------------


def action_state_of(execution: BridgeExecution) -> RobotActionState:
    """The bridge's execution state as the project's action state."""
    return RobotActionState(execution.state.value)


def plan_action_state(execution: BridgeExecution, bridge_plan_id: str) -> RobotActionState:
    """What the bridge reports about one plan's execution.

    The bridge's state belongs to the plan it is running, or to the plan it ran last once
    that has ended. For any other plan the bridge has no result: ``READY`` is returned, the
    state of a bridge that is not running the plan. ``UNKNOWN`` is passed on.
    """
    state = action_state_of(execution)
    if state is RobotActionState.UNKNOWN:
        return state
    if execution.active_plan_id == bridge_plan_id:
        return state
    ended_here = bridge_plan_id in (execution.last_plan_id, execution.timing.plan_id)
    if execution.active_plan_id is None and ended_here and state.is_terminal:
        return state
    return RobotActionState.READY


def robot_status(
    health: BridgeHealth | None,
    state: BridgeState | None,
    observed_monotonic_ns: int,
    *,
    detail: str = "",
) -> RobotStatus:
    """The bridge's health and state documents as the robot report of the navigation rules.

    ``observed_monotonic_ns`` is when the state document was received. Without both
    documents the robot counts as not connected and ``detail`` says why.
    """
    if health is None or state is None:
        return RobotStatus(
            connected=False,
            ready=False,
            observed_monotonic_ns=observed_monotonic_ns,
            detail=detail,
        )
    joints: RobotJointState | None = None
    if state.robot_state_known and state.joint_names:
        joints = RobotJointState(joint_names=state.joint_names, positions_rad=state.joint_positions)
    return RobotStatus(
        connected=True,
        ready=health.ready,
        observed_monotonic_ns=observed_monotonic_ns,
        joint_state=joints,
        scene_label=state.scene_revision if state.scene_loaded else None,
        action_state=action_state_of(state.execution),
        detail="; ".join(health.not_ready_reasons),
    )
