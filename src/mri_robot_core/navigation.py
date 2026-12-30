"""Navigation validity: what may be planned, what may be executed, and when to stop.

Everything here is pure logic on plain data. Nothing opens a file, reads a clock or talks to
a robot: the caller passes the project state and a ``now`` reading of
:func:`mri_robot_core.clock.monotonic_ns`. That makes every rule testable with injected
state. The rules are described in ``docs/navigation.md``.

* :func:`evaluate_navigation` builds the frame chain and the approach from the present state.
* :func:`check_planning` adds the robot and the collision scene and lists everything that
  blocks planning.
* :func:`build_plan_snapshot` records what a plan depends on, and
  :func:`evaluate_plan_validity` compares that record with the present.
* :func:`begin_execution` and :func:`advance_execution` watch a running motion and say when a
  stop must be requested.
* :func:`invalidated_by` says which stored results an edit makes invalid.
* :func:`reconcile_job` and :func:`reconcile_robot_action` decide what unfinished work
  becomes after a restart. Movement is never resumed.

The limits come from the workcell's thresholds. They are research-demonstration
configuration. They are not device safety specifications.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Final, Literal

import numpy as np
from pydantic import Field

from mri_robot_core.coordinates import apply_to_points, compose, invert_affine, transform_delta
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.frames import FrameGraph, build_standard_chain
from mri_robot_core.geometry import (
    ApproachComputation,
    ApproachDirection,
    PhantomSurfaces,
    WorkspaceReport,
    compute_approach,
    transform_approach,
)
from mri_robot_core.models import (
    FRAME_BASE_LINK,
    FRAME_CAMERA,
    FRAME_IMAGE_REFERENCE,
    FRAME_MARKER_BOARD,
    FRAME_PHANTOM,
    ApproachPose,
    BoardCalibration,
    CameraCalibration,
    CoreModel,
    Count,
    ErrorInfo,
    FiniteFloat,
    FrameId,
    ImageRegistrationResult,
    Job,
    JobKind,
    JobState,
    MonotonicNs,
    NonNegativeFloat,
    PlanSnapshot,
    PlanValidityPolicy,
    Point,
    PointRegistrationResult,
    PositiveFloat,
    RegistrationStatus,
    RobotActionState,
    RobotJointState,
    RobotPlan,
    Target,
    Text,
    TrackingSample,
    TrackingValidity,
    Transform,
    TransformLifetime,
    UtcTimestamp,
    Volume,
    transform_name,
)
from mri_robot_core.workcell import CollisionScene, Workcell, scene_is_current

__all__ = [
    "DEPENDENCY_RULES",
    "FUTURE_SAMPLE_TOLERANCE_S",
    "ActionReconciliation",
    "BridgeActionReport",
    "ChainRow",
    "ExecutionMonitorState",
    "ExecutionViolation",
    "InvalidatedResult",
    "JobReconciliation",
    "NavigationInputs",
    "NavigationState",
    "ObjectKind",
    "ObjectRef",
    "PlanChange",
    "PlanValidityReport",
    "PlanningReadiness",
    "RobotStatus",
    "StoredResult",
    "TrackingAssessment",
    "ViolationKind",
    "advance_execution",
    "assess_tracking",
    "begin_execution",
    "build_plan_snapshot",
    "check_planning",
    "evaluate_navigation",
    "evaluate_plan_validity",
    "invalidated_by",
    "reconcile_job",
    "reconcile_robot_action",
    "record_stop_requested",
    "request_user_stop",
    "speaks_against_pose",
    "stored_image_registration",
    "stored_plan",
    "stored_point_registration",
]

FUTURE_SAMPLE_TOLERANCE_S: Final = 0.05
"""How far ahead of ``now`` an acquisition time may lie before it is refused.

``now`` may be read slightly before a sample arrives from another process. A larger lead
means the two readings come from different clocks, and the age would be meaningless."""


# --------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------


class RobotStatus(CoreModel):
    """The robot bridge's last report.

    ``observed_monotonic_ns`` is when the report was received. ``scene_label`` is the scene
    revision the bridge says is in force, ``None`` when no scene is loaded.
    """

    connected: bool
    ready: bool
    observed_monotonic_ns: MonotonicNs
    joint_state: RobotJointState | None = None
    scene_label: str | None = None
    action_state: RobotActionState | None = None
    detail: str = ""


class NavigationInputs(CoreModel):
    """The project state that navigation is decided from. Absent parts are ``None``.

    * ``volume`` is the volume the target was placed in.
    * ``current_revisions`` holds the present revision of every registration input, with the
      same keys as the registrations' ``input_revisions``. A registration whose inputs moved
      on is refused.
    * ``tracking`` is the newest processed sample, valid or not. ``last_accepted_tracking``
      is the newest valid one, so that a single dropped frame does not hide a pose that is
      still recent enough. Leaving it out is allowed and only makes the rules stricter.
      ``last_rejected_tracking`` is the newest sample that speaks against the pose (see
      :func:`speaks_against_pose`); it keeps a rejection in force until a later acquisition
      is accepted.
    * ``scene`` is the collision scene that was last sent to the bridge.
    * ``standoff_m`` and ``approach_direction`` override the workcell's defaults.
    """

    workcell: Workcell
    phantom: PhantomSurfaces
    volume: Volume | None = None
    target: Target | None = None
    point_registration: PointRegistrationResult | None = None
    T_phantom_from_image_reference: Transform | None = None
    image_registration: ImageRegistrationResult | None = None
    T_image_reference_from_image_moving: Transform | None = None
    current_revisions: dict[str, Count] = Field(default_factory=dict)
    camera_calibration: CameraCalibration | None = None
    T_base_link_from_camera: Transform | None = None
    board_calibration: BoardCalibration | None = None
    T_marker_board_from_phantom: Transform | None = None
    tracking: TrackingSample | None = None
    last_accepted_tracking: TrackingSample | None = None
    last_rejected_tracking: TrackingSample | None = None
    approach_direction: ApproachDirection | None = None
    standoff_m: FiniteFloat | None = None
    robot: RobotStatus | None = None
    scene: CollisionScene | None = None

    @property
    def effective_standoff_m(self) -> float:
        """The user's standoff, or the workcell's default."""
        return self.workcell.default_standoff_m if self.standoff_m is None else self.standoff_m


def _reason(
    code: ErrorCode,
    message: str,
    affected: str,
    *,
    action: str | None = None,
    recoverable: bool | None = None,
    details: Mapping[str, Any] | None = None,
) -> ErrorInfo:
    return ErrorInfo.from_error(
        CortexNavError(
            code, message, affected, action=action, recoverable=recoverable, details=details
        )
    )


# --------------------------------------------------------------------------------------
# Tracking
# --------------------------------------------------------------------------------------

_NOT_OBSERVED = frozenset(
    {
        TrackingValidity.NO_DETECTION,
        TrackingValidity.INSUFFICIENT_MARKERS,
        TrackingValidity.DROPPED_FRAME,
        TrackingValidity.SOURCE_ERROR,
    }
)
"""Reasons that mean the board was not seen. The last accepted pose stays usable until it is
too old. Every other reason is evidence against the pose and blocks at once."""


class TrackingAssessment(CoreModel):
    """Whether tracking can be used now.

    ``sample`` is the newest accepted sample, or the rejected one when nothing was accepted.
    ``age_s`` is its age. When tracking is not usable, ``reason`` says why and
    ``onset_monotonic_ns`` is the moment it became unusable: for a stale sample, the instant
    it passed the age limit; for a rejected one, when its processing finished.
    """

    usable: bool
    sample: TrackingSample | None
    age_s: FiniteFloat | None
    reason: ErrorInfo | None = None
    onset_monotonic_ns: MonotonicNs | None = None


def _rejection(sample: TrackingSample) -> ErrorInfo:
    code = {
        TrackingValidity.AMBIGUOUS_POSE: ErrorCode.TRACKING_AMBIGUOUS,
        TrackingValidity.CALIBRATION_MISSING: ErrorCode.CALIBRATION_MISSING,
    }.get(sample.validity_reason, ErrorCode.TRACKING_UNAVAILABLE)
    detail = f": {sample.validity_detail.strip()}" if sample.validity_detail.strip() else ""
    return _reason(
        code,
        f"Tracking sample {sample.sequence} was rejected "
        f"({sample.validity_reason.value.replace('_', ' ')}){detail}.",
        f"tracking_sample:{sample.sequence}",
        action=(
            "Make sure the marker board is fully visible and still, then wait for an accepted "
            "sample."
            if code is ErrorCode.TRACKING_UNAVAILABLE
            else None
        ),
        details={"validity_reason": sample.validity_reason.value},
    )


def speaks_against_pose(sample: TrackingSample | None) -> bool:
    """Return whether ``sample`` is a rejection that is evidence against the tracked pose.

    True for a frame in which the board was seen but the pose was refused (ambiguous, too
    uncertain, inconsistent with recent motion, and so on). False for an accepted sample and
    for a frame in which the board was simply not observed.
    """
    return sample is not None and not sample.valid and sample.validity_reason not in _NOT_OBSERVED


def assess_tracking(
    latest: TrackingSample | None,
    last_accepted: TrackingSample | None,
    now_monotonic_ns: int,
    max_age_s: float,
    last_rejected: TrackingSample | None = None,
) -> TrackingAssessment:
    """Decide whether tracking is usable at ``now_monotonic_ns``.

    A pose is usable while the newest accepted acquisition is at most ``max_age_s`` old and
    no sample acquired since speaks against it. Age is measured from the acquisition time, so
    reprocessing an old frame never makes it fresh.

    ``last_rejected`` is the newest sample for which :func:`speaks_against_pose` is true. A
    rejection stays in force until a later acquisition is accepted: an unobserved frame that
    follows a rejected one does not bring the earlier pose back. Callers that see every
    sample should pass it; leaving it out judges only ``latest``.
    """
    valid = [s for s in (latest, last_accepted) if s is not None and s.valid]
    accepted = max(valid, key=lambda s: s.acquisition_monotonic_ns, default=None)
    against = [s for s in (latest, last_rejected) if s is not None and speaks_against_pose(s)]
    rejected = max(against, key=lambda s: s.acquisition_monotonic_ns, default=None)
    if latest is None and accepted is None and rejected is None:
        reason = _reason(
            ErrorCode.TRACKING_UNAVAILABLE, "No tracking sample has been received.", "tracking"
        )
        return TrackingAssessment(usable=False, sample=None, age_s=None, reason=reason)
    blocking: TrackingSample | None = None
    if accepted is None:
        # Nothing was ever accepted: the newest evidence against, else the newest sample.
        blocking = rejected or latest
    elif (
        rejected is not None
        and rejected.acquisition_monotonic_ns >= accepted.acquisition_monotonic_ns
    ):
        blocking = rejected
    if blocking is not None:
        shown = accepted or blocking
        return TrackingAssessment(
            usable=False,
            sample=shown,
            age_s=shown.age_s(now_monotonic_ns),
            reason=_rejection(blocking),
            onset_monotonic_ns=blocking.processing_monotonic_ns,
        )
    assert accepted is not None, "without an accepted sample one of the branches above returned"
    age_s = accepted.age_s(now_monotonic_ns)
    affected = "transform:T_camera_from_marker_board"
    if age_s < -FUTURE_SAMPLE_TOLERANCE_S:
        reason = _reason(
            ErrorCode.TRACKING_UNAVAILABLE,
            f"Tracking sample {accepted.sequence} claims to be acquired {-age_s * 1000:.0f} ms "
            "in the future, so its age cannot be trusted.",
            affected,
            action="Restart tracking; the camera source and the service use different clocks.",
        )
        return TrackingAssessment(
            usable=False,
            sample=accepted,
            age_s=age_s,
            reason=reason,
            onset_monotonic_ns=now_monotonic_ns,
        )
    limit_ns = round(max_age_s * 1e9)
    if now_monotonic_ns - accepted.acquisition_monotonic_ns > limit_ns:
        reason = _reason(
            ErrorCode.TRACKING_STALE,
            f"The newest accepted camera frame is {age_s * 1000:.0f} ms old; the limit is "
            f"{max_age_s * 1000:.0f} ms.",
            affected,
            details={"age_s": age_s, "max_age_s": max_age_s, "sequence": accepted.sequence},
        )
        return TrackingAssessment(
            usable=False,
            sample=accepted,
            age_s=age_s,
            reason=reason,
            onset_monotonic_ns=accepted.acquisition_monotonic_ns + limit_ns,
        )
    return TrackingAssessment(usable=True, sample=accepted, age_s=age_s)


# --------------------------------------------------------------------------------------
# Navigation state
# --------------------------------------------------------------------------------------


class ChainRow(CoreModel):
    """One link of the frame chain, as shown to the user.

    ``transform`` is ``None`` when the link does not exist yet. ``age_s`` applies only to
    transient links (tracking). ``valid`` is false for a missing link and for one that must
    not be used; ``reason`` then says why.
    """

    name: Text
    parent_frame: FrameId
    child_frame: FrameId
    transform: Transform | None
    source: str | None
    version: int | None
    age_s: FiniteFloat | None
    valid: bool
    reason: str | None = None


class NavigationState(CoreModel):
    """The result of evaluating navigation at one moment.

    ``chain`` lists every expected link from ``base_link`` down to the voxel grid. The poses
    are computed as far as the available links allow, also from links that are no longer
    valid, so that they can be displayed; ``valid`` is the only permission to use them.
    ``reasons`` lists every blocking reason. ``workspace`` is a diagnostic and never blocks.
    """

    evaluated_monotonic_ns: MonotonicNs
    valid: bool
    reasons: tuple[ErrorInfo, ...]
    chain: tuple[ChainRow, ...]
    chain_complete: bool
    tracking: TrackingAssessment
    T_base_link_from_phantom: Transform | None = None
    target_in_phantom: Point | None = None
    target_in_base_link: Point | None = None
    approach: ApproachComputation | None = None
    approach_in_base_link: ApproachPose | None = None
    workspace: WorkspaceReport | None = None


@dataclass
class _Link:
    """A chain link while it is being checked."""

    parent: str
    child: str
    transform: Transform | None
    reasons: list[ErrorInfo]

    @property
    def name(self) -> str:
        return transform_name(self.parent, self.child)

    def reject(self, reason: ErrorInfo) -> None:
        self.reasons.append(reason)
        if self.transform is not None and self.transform.valid:
            self.transform = self.transform.invalidated(reason.message)


def _start_link(parent: str, child: str, transform: Transform | None) -> _Link:
    """Accept a transform for a link only when its frames are exactly the link's."""
    link = _Link(parent, child, transform, [])
    if transform is None:
        return link
    if (transform.parent_frame, transform.child_frame) != (parent, child):
        link.transform = None
        link.reasons.append(
            _reason(
                ErrorCode.FRAME_MISMATCH,
                f"{link.name} is needed, but the stored transform is {transform.name}.",
                f"transform:{transform.id}",
            )
        )
    elif not transform.valid:
        link.reasons.append(
            _reason(
                ErrorCode.INVALID_TRANSFORM,
                f"{link.name} is marked invalid: {transform.invalid_reason}.",
                f"transform:{transform.id}",
                action="Repeat the step that produced this transform.",
            )
        )
    return link


def _registration_problem(
    result: PointRegistrationResult | ImageRegistrationResult,
    transform_id: str | None,
    transform: Transform | None,
    current_revisions: Mapping[str, int],
) -> ErrorInfo | None:
    kind = "point" if isinstance(result, PointRegistrationResult) else "image"
    affected = f"{kind}_registration:{result.id}"
    if result.status is not RegistrationStatus.VALID:
        detail = f" ({result.status_detail})" if result.status_detail else ""
        return _reason(
            ErrorCode.REGISTRATION_QUALITY_FAILED,
            f"The {kind} registration has status {result.status.value.replace('_', ' ')}{detail}.",
            affected,
            action=None if kind == "point" else "Check the two images and register them again.",
        )
    if transform is None:
        return None  # reported as a missing link of the chain
    if transform_id != transform.id:
        return _reason(
            ErrorCode.INVALID_TRANSFORM,
            f"The {kind} registration produced transform {transform_id!r}, but the chain was "
            f"given {transform.id!r}.",
            affected,
            action=f"Run the {kind} registration again.",
        )
    changed = [
        f"{key} revision {used} to {current_revisions[key]}"
        for key, used in sorted(result.input_revisions.items())
        if key in current_revisions and current_revisions[key] != used
    ]
    if changed:
        return _reason(
            ErrorCode.REGISTRATION_QUALITY_FAILED,
            f"The {kind} registration is out of date; its inputs changed: {', '.join(changed)}.",
            affected,
            action=f"Run the {kind} registration again.",
        )
    return None


def _check_registration(
    link: _Link,
    result: PointRegistrationResult | ImageRegistrationResult | None,
    transform_id: str | None,
    current_revisions: Mapping[str, int],
) -> None:
    """Drop a transform that has no registration behind it, and reject an unusable one."""
    if result is None:
        link.transform = None
        return
    problem = _registration_problem(result, transform_id, link.transform, current_revisions)
    if problem is not None:
        link.reject(problem)


def _calibration_link(
    parent: str,
    child: str,
    transform: Transform | None,
    record: CameraCalibration | BoardCalibration | None,
    recorded_transform_id: str | None,
    label: str,
) -> _Link:
    link = _start_link(parent, child, transform)
    if link.transform is None and link.reasons:
        return link
    if link.transform is None or record is None:
        what = link.name if link.transform is None else f"the {label} calibration record"
        link.reject(
            _reason(
                ErrorCode.CALIBRATION_MISSING,
                f"The {label} calibration is missing: there is no {what.removeprefix('the ')}.",
                f"transform:{link.name}",
                action=f"Load the {label} calibration.",
            )
        )
    elif recorded_transform_id != link.transform.id:
        link.reject(
            _reason(
                ErrorCode.CALIBRATION_INVALID,
                f"The {label} calibration {record.id!r} names transform "
                f"{recorded_transform_id!r}, but {link.transform.id!r} was supplied.",
                f"calibration:{record.id}",
            )
        )
    return link


def _tracking_link(inputs: NavigationInputs, tracking: TrackingAssessment) -> _Link:
    sample = tracking.sample
    has_pose = sample is not None and sample.T_camera_from_marker_board_raw is not None
    link = _Link(
        FRAME_CAMERA,
        FRAME_MARKER_BOARD,
        sample.pose() if sample is not None and has_pose else None,
        [],
    )
    if tracking.reason is not None:
        link.reject(tracking.reason)
    if sample is None:
        return link
    for label, used, record in (
        ("camera", sample.camera_calibration_id, inputs.camera_calibration),
        ("marker board", sample.board_calibration_id, inputs.board_calibration),
    ):
        if record is not None and used != record.id:
            link.reject(
                _reason(
                    ErrorCode.CALIBRATION_INVALID,
                    f"Tracking uses the {label} calibration {used!r}, but the project's is "
                    f"{record.id!r}.",
                    f"calibration:{record.id}",
                    action="Restart tracking with the project's current calibration.",
                )
            )
    return link


def _registration_links(inputs: NavigationInputs, image_frame: str) -> list[_Link]:
    """The point registration link and, for a moving image, the image registration link."""
    point = inputs.point_registration
    point_link = _start_link(
        FRAME_PHANTOM, FRAME_IMAGE_REFERENCE, inputs.T_phantom_from_image_reference
    )
    _check_registration(
        point_link,
        point,
        None if point is None else point.T_phantom_from_image_id,
        inputs.current_revisions,
    )
    if image_frame == FRAME_IMAGE_REFERENCE:
        return [point_link]
    image = inputs.image_registration
    if image is not None and image.moving_frame != image_frame:
        image = None  # it registers another volume, so this one is not registered
    image_link = _start_link(
        FRAME_IMAGE_REFERENCE, image_frame, inputs.T_image_reference_from_image_moving
    )
    _check_registration(
        image_link,
        image,
        None if image is None else image.T_image_reference_from_image_moving_id,
        inputs.current_revisions,
    )
    return [point_link, image_link]


def _target_reasons(target: Target | None, volume: Volume | None) -> list[ErrorInfo]:
    reasons = []
    if target is None:
        reasons.append(
            _reason(
                ErrorCode.NOT_FOUND,
                "No navigation target is selected.",
                "target",
                action="Place a target in the image and select it.",
                recoverable=True,
            )
        )
    if volume is None:
        reasons.append(
            _reason(
                ErrorCode.NOT_FOUND,
                "The image volume that holds the target is not loaded.",
                "volume",
                action="Import the volume the target was placed in.",
                recoverable=True,
            )
        )
    if target is None or volume is None:
        return reasons
    if target.source_volume_id != volume.id or target.frame != volume.frame:
        reasons.append(
            _reason(
                ErrorCode.FRAME_MISMATCH,
                f"Target {target.label!r} was placed in volume {target.source_volume_id!r} "
                f"({target.frame}), but the volume supplied is {volume.id!r} ({volume.frame}).",
                f"target:{target.id}",
            )
        )
        return reasons
    index = apply_to_points(invert_affine(volume.affine_array()), target.as_array())
    shape = np.array(volume.shape_ijk)
    if np.any(index < -0.5 - 1e-6) or np.any(index > shape - 0.5 + 1e-6):
        where = ", ".join(f"{v:.1f}" for v in index)
        reasons.append(
            _reason(
                ErrorCode.INVALID_INPUT,
                f"Target {target.label!r} lies outside the image: its voxel index is ({where}) "
                f"and the volume has {' x '.join(map(str, volume.shape_ijk))} voxels.",
                f"target:{target.id}",
                action="Place the target inside the image.",
                details={"index_ijk": index, "shape_ijk": volume.shape_ijk},
            )
        )
    return reasons


def _row(link: _Link, now_monotonic_ns: int) -> ChainRow:
    transform = link.transform
    acquired = None if transform is None else transform.acquisition_monotonic_ns
    if link.reasons:
        reason: str | None = " ".join(item.message for item in link.reasons)
    else:
        reason = f"{link.name} is missing." if transform is None else None
    return ChainRow(
        name=link.name,
        parent_frame=link.parent,
        child_frame=link.child,
        transform=transform,
        source=None if transform is None else transform.source,
        version=(
            transform.version
            if transform is not None and transform.lifetime is TransformLifetime.VERSIONED
            else None
        ),
        age_s=None if acquired is None else (now_monotonic_ns - acquired) / 1e9,
        valid=reason is None,
        reason=reason,
    )


def _chain_error(links: Mapping[str, _Link], affine: Transform | None) -> ErrorInfo | None:
    """Build the standard chain; return why it cannot be built, or ``None``."""
    moving = [link for link in links.values() if link.parent == FRAME_IMAGE_REFERENCE]
    if affine is not None:
        try:
            build_standard_chain(
                A_image_from_voxel=affine,
                T_phantom_from_image_reference=links[FRAME_PHANTOM].transform,
                T_marker_board_from_phantom=links[FRAME_MARKER_BOARD].transform,
                T_camera_from_marker_board=links[FRAME_CAMERA].transform,
                T_base_link_from_camera=links[FRAME_BASE_LINK].transform,
                T_image_reference_from_image_moving=moving[0].transform if moving else None,
            )
        except CortexNavError as exc:
            return ErrorInfo.from_error(exc)
        return None
    missing = [link.name for link in links.values() if link.transform is None]
    missing.append("A_image_from_voxel")
    return _reason(
        ErrorCode.FRAME_CHAIN_INCOMPLETE,
        f"The chain from the image to 'base_link' is missing {len(missing)} transform(s): "
        f"{', '.join(missing)}.",
        "frame_chain",
        details={"missing": missing},
    )


def evaluate_navigation(
    inputs: NavigationInputs,
    now_monotonic_ns: int,
    *,
    policy: PlanValidityPolicy | None = None,
) -> NavigationState:
    """Evaluate the frame chain, the target and the approach at ``now_monotonic_ns``.

    ``policy`` supplies the tracking age limit; it defaults to the workcell's policy. The
    function never raises for a bad project state: whatever is wrong becomes a reason.
    """
    limits = policy or inputs.workcell.thresholds.policy
    target, volume = inputs.target, inputs.volume
    tracking = assess_tracking(
        inputs.tracking,
        inputs.last_accepted_tracking,
        now_monotonic_ns,
        limits.max_tracking_age_s,
        inputs.last_rejected_tracking,
    )
    if volume is not None:
        image_frame = volume.frame
    else:
        image_frame = FRAME_IMAGE_REFERENCE if target is None else target.frame

    camera, board = inputs.camera_calibration, inputs.board_calibration
    ordered = [
        _calibration_link(
            FRAME_BASE_LINK,
            FRAME_CAMERA,
            inputs.T_base_link_from_camera,
            camera,
            None if camera is None else camera.T_base_link_from_camera_id,
            "camera",
        ),
        _tracking_link(inputs, tracking),
        _calibration_link(
            FRAME_MARKER_BOARD,
            FRAME_PHANTOM,
            inputs.T_marker_board_from_phantom,
            board,
            None if board is None else board.T_marker_board_from_phantom_id,
            "marker board",
        ),
        *_registration_links(inputs, image_frame),
    ]
    links = {link.parent: link for link in ordered}

    affine = None if volume is None else volume.affine_transform()
    reasons = _target_reasons(target, volume)
    target_fits = not any(item.code is ErrorCode.FRAME_MISMATCH for item in reasons)
    for link in ordered:
        reasons.extend(link.reasons)
    incomplete = _chain_error(links, affine)
    if incomplete is not None:
        reasons.append(incomplete)

    rows = [_row(link, now_monotonic_ns) for link in ordered]
    if affine is not None:
        rows.append(
            _row(_Link(affine.parent_frame, affine.child_frame, affine, []), now_monotonic_ns)
        )

    # Display values come from whatever links exist; the frame graph refuses to skip one.
    graph = FrameGraph()
    for link in ordered:
        if link.transform is not None and link.transform.id not in graph:
            graph.add(link.transform)
    T_base: Transform | None = None
    if graph.is_connected(FRAME_BASE_LINK, FRAME_PHANTOM):
        T_base = graph.resolve(FRAME_BASE_LINK, FRAME_PHANTOM).to_transform(
            id="T_base_link_from_phantom"
        )
    in_phantom: Point | None = None
    if target is not None and target_fits and graph.is_connected(FRAME_PHANTOM, target.frame):
        in_phantom = graph.transform_point(target, FRAME_PHANTOM, allow_invalid=True)
    computed: ApproachComputation | None = None
    if in_phantom is not None:
        try:
            computed = compute_approach(
                in_phantom,
                inputs.phantom,
                standoff_m=inputs.effective_standoff_m,
                direction=inputs.approach_direction,
            )
        except CortexNavError as exc:
            reasons.append(ErrorInfo.from_error(exc))
    in_base: Point | None = None
    approach_in_base: ApproachPose | None = None
    workspace: WorkspaceReport | None = None
    if T_base is not None and in_phantom is not None:
        in_base = graph.transform_point(in_phantom, FRAME_BASE_LINK, allow_invalid=True)
    if T_base is not None and computed is not None:
        approach_in_base = transform_approach(computed.approach, T_base, allow_invalid=True)
        workspace = inputs.workcell.check_workspace(approach_in_base.tcp_pose)
    return NavigationState(
        evaluated_monotonic_ns=now_monotonic_ns,
        valid=not reasons,
        reasons=tuple(reasons),
        chain=tuple(rows),
        chain_complete=incomplete is None,
        tracking=tracking,
        T_base_link_from_phantom=T_base,
        target_in_phantom=in_phantom,
        target_in_base_link=in_base,
        approach=computed,
        approach_in_base_link=approach_in_base,
        workspace=workspace,
    )


# --------------------------------------------------------------------------------------
# Planning preconditions
# --------------------------------------------------------------------------------------


class PlanningReadiness(CoreModel):
    """Whether planning is allowed now, with every failing condition and the state behind it."""

    allowed: bool
    reasons: tuple[ErrorInfo, ...]
    navigation: NavigationState

    def require_allowed(self) -> PlanningReadiness:
        """Return ``self`` when planning is allowed.

        Otherwise raises ``CortexNavError`` with the first reason's code and message; its
        ``details["reasons"]`` lists all of them.
        """
        if self.allowed:
            return self
        raise _combined(self.reasons)


def _combined(reasons: tuple[ErrorInfo, ...]) -> CortexNavError:
    first = reasons[0]
    more = f" ({len(reasons) - 1} further reason(s))" if len(reasons) > 1 else ""
    return CortexNavError(
        first.code,
        first.message + more,
        first.affected,
        recoverable=all(item.recoverable for item in reasons),
        action=first.action,
        details={"reasons": [item.model_dump(mode="json") for item in reasons]},
    )


_BUSY = (
    RobotActionState.PLANNING,
    RobotActionState.EXECUTING,
    RobotActionState.STOPPING,
    RobotActionState.UNKNOWN,
)


def _robot_reasons(
    robot: RobotStatus | None, now_monotonic_ns: int, max_age_s: float
) -> list[ErrorInfo]:
    if robot is None or not robot.connected:
        detail = f" {robot.detail}" if robot is not None and robot.detail else ""
        return [
            _reason(
                ErrorCode.BRIDGE_UNAVAILABLE, f"The robot bridge is not connected.{detail}", "robot"
            )
        ]
    age_s = (now_monotonic_ns - robot.observed_monotonic_ns) / 1e9
    if age_s > max_age_s:
        return [
            _reason(
                ErrorCode.ROBOT_NOT_READY,
                f"The robot state is unknown: its last report is {age_s:.2f} s old (limit "
                f"{max_age_s:.2f} s).",
                "robot",
                action="Check the robot bridge and wait for a current state report.",
            )
        ]
    reasons = []
    if not robot.ready:
        detail = f": {robot.detail}" if robot.detail else ""
        reasons.append(
            _reason(ErrorCode.ROBOT_NOT_READY, f"The robot reports not ready{detail}.", "robot")
        )
    if robot.joint_state is None:
        reasons.append(
            _reason(
                ErrorCode.ROBOT_NOT_READY,
                "The robot's joint positions are unknown.",
                "robot.joint_state",
            )
        )
    if robot.action_state in _BUSY:
        reasons.append(
            _reason(
                ErrorCode.ROBOT_NOT_READY,
                f"The robot's current action is {robot.action_state.value}.",
                "robot.action_state",
                action="Wait for the current action to end, or stop it, then try again.",
            )
        )
    return reasons


def _scene_reasons(
    inputs: NavigationInputs, navigation: NavigationState, policy: PlanValidityPolicy
) -> list[ErrorInfo]:
    scene = inputs.scene
    if scene is None:
        return [
            _reason(
                ErrorCode.SCENE_NOT_LOADED,
                "No collision scene has been built for this workcell.",
                "scene",
            )
        ]
    affected = f"scene:{scene.label}"
    reasons = []
    if inputs.robot is not None and inputs.robot.connected:
        loaded = inputs.robot.scene_label
        if loaded != scene.label:
            now_has = "has no scene" if loaded is None else f"has scene {loaded}"
            reasons.append(
                _reason(
                    ErrorCode.SCENE_NOT_LOADED,
                    f"The robot bridge {now_has}; scene {scene.label} is expected.",
                    affected,
                )
            )
    if not scene_is_current(scene, inputs.workcell, inputs.phantom):
        reasons.append(
            _reason(
                ErrorCode.SCENE_NOT_LOADED,
                "The workcell or phantom geometry changed after the collision scene was built.",
                affected,
            )
        )
    T_base = navigation.T_base_link_from_phantom
    if T_base is not None and T_base.valid:
        moved_m, turned_rad = transform_delta(scene.T_base_link_from_phantom, T_base.matrix)
        if (
            moved_m > policy.max_phantom_translation_m
            or turned_rad > policy.max_phantom_rotation_rad
        ):
            reasons.append(
                _reason(
                    ErrorCode.SCENE_NOT_LOADED,
                    f"The phantom is {moved_m * 1000:.2f} mm and {math.degrees(turned_rad):.2f} "
                    "degrees away from its pose in the collision scene.",
                    affected,
                    details={"translation_m": moved_m, "rotation_rad": turned_rad},
                )
            )
    return reasons


def check_planning(
    inputs: NavigationInputs,
    now_monotonic_ns: int,
    *,
    policy: PlanValidityPolicy | None = None,
) -> PlanningReadiness:
    """Check everything that must hold before planning and list all failing conditions.

    Valid target; valid image registration when the target is on a moving image; valid point
    registration; complete calibration and frame chain; fresh tracking; known, idle and
    ready robot; and a collision scene that is loaded, matches the present geometry and has
    the phantom where it is now.
    """
    limits = policy or inputs.workcell.thresholds.policy
    navigation = evaluate_navigation(inputs, now_monotonic_ns, policy=limits)
    reasons = (
        *navigation.reasons,
        *_robot_reasons(
            inputs.robot, now_monotonic_ns, inputs.workcell.thresholds.max_robot_state_age_s
        ),
        *_scene_reasons(inputs, navigation, limits),
    )
    return PlanningReadiness(allowed=not reasons, reasons=reasons, navigation=navigation)


# --------------------------------------------------------------------------------------
# Plan snapshot and validity
# --------------------------------------------------------------------------------------


def _chain_versions(navigation: NavigationState) -> dict[str, int]:
    return {
        row.transform.id: row.version
        for row in navigation.chain
        if row.transform is not None and row.version is not None
    }


def build_plan_snapshot(
    inputs: NavigationInputs, readiness: PlanningReadiness, captured_utc: str
) -> PlanSnapshot:
    """Record everything the plan about to be made depends on.

    ``readiness`` must come from :func:`check_planning` on the same ``inputs``; the phantom
    pose in the snapshot is the one its approach was computed with. ``captured_utc`` is a
    display timestamp. Raises the combined error of
    :meth:`PlanningReadiness.require_allowed` when planning is not allowed.
    """
    navigation = readiness.require_allowed().navigation
    target, volume, point = inputs.target, inputs.volume, inputs.point_registration
    camera, board = inputs.camera_calibration, inputs.board_calibration
    sample, pose, approach = (
        navigation.tracking.sample,
        navigation.T_base_link_from_phantom,
        navigation.approach,
    )
    joints = None if inputs.robot is None else inputs.robot.joint_state
    if (
        target is None
        or volume is None
        or point is None
        or camera is None
        or board is None
        or sample is None
        or pose is None
        or approach is None
        or joints is None
        or inputs.scene is None
    ):
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            "The readiness report was not made from this project state.",
            "plan_snapshot",
            action="Check the planning conditions again and use that result.",
        )
    image = inputs.image_registration if volume.frame != FRAME_IMAGE_REFERENCE else None
    tool = inputs.workcell.pointer_tool
    return PlanSnapshot(
        target_id=target.id,
        target_revision=target.revision,
        target_frame=target.frame,
        volume_id=volume.id,
        volume_revision=volume.revision,
        point_registration_id=point.id,
        point_registration_version=point.version,
        image_registration_id=None if image is None else image.id,
        image_registration_version=None if image is None else image.version,
        camera_calibration_id=camera.id,
        camera_calibration_version=camera.version,
        board_calibration_id=board.id,
        board_calibration_version=board.version,
        tool_calibration_id=tool.id,
        tool_calibration_version=tool.version,
        scene_revision=inputs.scene.revision,
        robot_start_state=joints,
        T_base_link_from_phantom=pose.matrix,
        tracking_sequence=sample.sequence,
        tracking_acquisition_utc=sample.acquisition_utc,
        captured_utc=captured_utc,
        chain_transform_versions=_chain_versions(navigation),
        standoff_m=inputs.effective_standoff_m,
        approach_direction_phantom=approach.approach_direction,
    )


class PlanChange(CoreModel):
    """One difference between a plan's snapshot and the present, in words."""

    what: Text
    affected: Text
    planned: Text
    current: Text


class PlanValidityReport(CoreModel):
    """Whether a stored plan may still be executed.

    ``invalidations`` are changes that end the plan: a new plan is needed. Each carries the
    code ``PLAN_INVALIDATED``, and ``changes`` holds the same facts as data. ``blocks`` are
    conditions that prevent execution now but can pass, such as stale tracking. The measured
    differences are ``None`` when there was nothing usable to compare with.
    """

    valid: bool
    executable: bool
    invalidations: tuple[ErrorInfo, ...]
    changes: tuple[PlanChange, ...]
    blocks: tuple[ErrorInfo, ...]
    phantom_translation_m: NonNegativeFloat | None = None
    phantom_rotation_rad: NonNegativeFloat | None = None
    max_joint_delta_rad: NonNegativeFloat | None = None

    def require_executable(self) -> PlanValidityReport:
        """Return ``self`` when the plan may be executed now.

        Otherwise raises ``CortexNavError`` listing every reason, invalidations first.
        """
        if self.executable:
            return self
        raise _combined((*self.invalidations, *self.blocks))


def _versioned(item: Any) -> str:
    """Text form ``<id> version <n>`` of a stored object, or ``none``."""
    if item is None:
        return "none"
    if isinstance(item, (Target, Volume)):
        return f"{item.id} revision {item.revision}"
    return f"{item.id} version {item.version}"


def _dependency_changes(
    snapshot: PlanSnapshot, current: NavigationInputs, navigation: NavigationState
) -> list[PlanChange]:
    """Compare every identified dependency of the plan, one row per dependency."""
    moving = current.volume is not None and current.volume.frame != FRAME_IMAGE_REFERENCE
    planned_image = (
        "none"
        if snapshot.image_registration_id is None
        else f"{snapshot.image_registration_id} version {snapshot.image_registration_version}"
    )
    table = [
        (
            "target",
            f"target:{snapshot.target_id}",
            f"{snapshot.target_id} revision {snapshot.target_revision}",
            _versioned(current.target),
        ),
        (
            "volume",
            f"volume:{snapshot.volume_id}",
            f"{snapshot.volume_id} revision {snapshot.volume_revision}",
            _versioned(current.volume),
        ),
        (
            "image registration",
            f"image_registration:{snapshot.image_registration_id or 'none'}",
            planned_image,
            _versioned(current.image_registration) if moving else "none",
        ),
        (
            "point registration",
            f"point_registration:{snapshot.point_registration_id}",
            f"{snapshot.point_registration_id} version {snapshot.point_registration_version}",
            _versioned(current.point_registration),
        ),
        (
            "camera calibration",
            f"calibration:{snapshot.camera_calibration_id}",
            f"{snapshot.camera_calibration_id} version {snapshot.camera_calibration_version}",
            _versioned(current.camera_calibration),
        ),
        (
            "marker board calibration",
            f"calibration:{snapshot.board_calibration_id}",
            f"{snapshot.board_calibration_id} version {snapshot.board_calibration_version}",
            _versioned(current.board_calibration),
        ),
        (
            "tool calibration",
            f"calibration:{snapshot.tool_calibration_id}",
            f"{snapshot.tool_calibration_id} version {snapshot.tool_calibration_version}",
            _versioned(current.workcell.pointer_tool),
        ),
        (
            "collision scene",
            f"scene:{snapshot.scene_revision}",
            f"revision {snapshot.scene_revision}",
            "none" if current.scene is None else f"revision {current.scene.revision}",
        ),
    ]
    changes = [
        PlanChange(what=what, affected=affected, planned=planned, current=now)
        for what, affected, planned, now in table
        if planned != now
    ]
    versions = _chain_versions(navigation)
    for transform_id, version in snapshot.chain_transform_versions.items():
        present = versions.get(transform_id)
        if present != version:
            changes.append(
                PlanChange(
                    what="frame chain transform",
                    affected=f"transform:{transform_id}",
                    planned=f"{transform_id} version {version}",
                    current="none" if present is None else f"{transform_id} version {present}",
                )
            )
    for row in navigation.chain:
        if row.version is not None and not row.valid:
            changes.append(
                PlanChange(
                    what=row.name,
                    affected=f"transform:{row.name}",
                    planned="valid",
                    current=f"no longer valid ({(row.reason or '').rstrip('.')})",
                )
            )
    if (
        current.scene is not None
        and current.scene.revision == snapshot.scene_revision
        and not scene_is_current(current.scene, current.workcell, current.phantom)
    ):
        changes.append(
            PlanChange(
                what="workcell geometry",
                affected=f"scene:{snapshot.scene_revision}",
                planned=f"as in scene revision {snapshot.scene_revision}",
                current="edited since",
            )
        )
    return changes


def _approach_changes(
    snapshot: PlanSnapshot, current: NavigationInputs, navigation: NavigationState
) -> list[PlanChange]:
    changes = []
    standoff = current.effective_standoff_m
    if snapshot.standoff_m is not None and abs(standoff - snapshot.standoff_m) > 1e-9:
        changes.append(
            PlanChange(
                what="standoff",
                affected="standoff_m",
                planned=f"{snapshot.standoff_m * 1000:.3f} mm",
                current=f"{standoff * 1000:.3f} mm",
            )
        )
    if snapshot.approach_direction_phantom is not None and navigation.approach is not None:
        planned = np.array(snapshot.approach_direction_phantom)
        now = np.array(navigation.approach.approach_direction)
        if float(np.linalg.norm(planned - now)) > 1e-9:
            changes.append(
                PlanChange(
                    what="approach direction",
                    affected="approach_direction",
                    planned=f"({', '.join(f'{v:.4f}' for v in planned)}) in phantom",
                    current=f"({', '.join(f'{v:.4f}' for v in now)}) in phantom",
                )
            )
    return changes


def _joint_change(
    planned: RobotJointState, current: RobotJointState, limit_rad: float
) -> tuple[float | None, PlanChange | None]:
    """Largest joint difference, and the change it amounts to when above the limit.

    Joint angles are compared as they are. A difference of a full turn is a different
    configuration for a real arm, so angles are not wrapped.
    """
    now = dict(zip(current.joint_names, current.positions_rad, strict=True))
    if set(now) != set(planned.joint_names):
        return None, PlanChange(
            what="robot joints",
            affected="robot.joint_state",
            planned=", ".join(planned.joint_names),
            current=", ".join(current.joint_names),
        )
    deltas = {
        name: abs(now[name] - value)
        for name, value in zip(planned.joint_names, planned.positions_rad, strict=True)
    }
    worst = max(deltas, key=lambda name: deltas[name])
    if deltas[worst] <= limit_rad:
        return deltas[worst], None
    start = dict(zip(planned.joint_names, planned.positions_rad, strict=True))[worst]
    return deltas[worst], PlanChange(
        what="robot start state",
        affected=f"robot.joint_state.{worst}",
        planned=f"{worst} at {start:.4f} rad",
        current=f"{worst} at {now[worst]:.4f} rad (limit {limit_rad:.4f} rad)",
    )


def _exceeds(moved_m: float, turned_rad: float, policy: PlanValidityPolicy) -> bool:
    return (
        moved_m > policy.max_phantom_translation_m or turned_rad > policy.max_phantom_rotation_rad
    )


def evaluate_plan_validity(
    snapshot: PlanSnapshot,
    current: NavigationInputs,
    policy: PlanValidityPolicy,
    now_monotonic_ns: int,
) -> PlanValidityReport:
    """Compare a plan's snapshot with the present and decide whether it may be executed.

    Any changed dependency invalidates the plan, as do a robot that is no longer at the
    planned start and a phantom that moved beyond the policy's limits. Tracking is compared
    by value: a newer sample with the same pose changes nothing. While tracking is not
    usable the pose cannot be compared, and execution is blocked instead.
    """
    readiness = check_planning(current, now_monotonic_ns, policy=policy)
    navigation = readiness.navigation
    changes = _dependency_changes(snapshot, current, navigation)
    changes += _approach_changes(snapshot, current, navigation)

    moved_m: float | None = None
    turned_rad: float | None = None
    pose = navigation.T_base_link_from_phantom
    if pose is not None and navigation.tracking.usable:
        moved_m, turned_rad = transform_delta(snapshot.T_base_link_from_phantom, pose.matrix)
        if _exceeds(moved_m, turned_rad, policy):
            changes.append(
                PlanChange(
                    what="phantom pose",
                    affected="transform:T_base_link_from_phantom",
                    planned=f"as tracked in sample {snapshot.tracking_sequence}",
                    current=(
                        f"moved {moved_m * 1000:.2f} mm and {math.degrees(turned_rad):.2f} "
                        f"degrees (limits {policy.max_phantom_translation_m * 1000:.2f} mm, "
                        f"{math.degrees(policy.max_phantom_rotation_rad):.2f} degrees)"
                    ),
                )
            )
    joint_delta: float | None = None
    if current.robot is not None and current.robot.joint_state is not None:
        joint_delta, change = _joint_change(
            snapshot.robot_start_state,
            current.robot.joint_state,
            policy.max_start_joint_delta_rad,
        )
        if change is not None:
            changes.append(change)
    invalidations = tuple(
        _reason(
            ErrorCode.PLAN_INVALIDATED,
            f"The {item.what} changed after planning: from {item.planned} to {item.current}.",
            item.affected,
            details={"what": item.what, "planned": item.planned, "current": item.current},
        )
        for item in changes
    )
    return PlanValidityReport(
        valid=not invalidations,
        executable=not invalidations and readiness.allowed,
        invalidations=invalidations,
        changes=tuple(changes),
        blocks=readiness.reasons,
        phantom_translation_m=moved_m,
        phantom_rotation_rad=turned_rad,
        max_joint_delta_rad=joint_delta,
    )


# --------------------------------------------------------------------------------------
# Execution monitor
# --------------------------------------------------------------------------------------


class ViolationKind(str, Enum):
    """Why a running motion must be stopped."""

    TRACKING_LOST = "tracking_lost"
    PHANTOM_MOVED = "phantom_moved"
    USER_REQUEST = "user_request"


class ExecutionViolation(CoreModel):
    """The first condition that required a stop.

    ``onset_monotonic_ns`` is when the condition began to hold: the instant the accepted
    sample passed the age limit, or the instant the sample that showed the problem had been
    processed. ``detected_monotonic_ns`` is the monitor tick that noticed it.
    """

    kind: ViolationKind
    reason: ErrorInfo
    onset_monotonic_ns: MonotonicNs
    detected_monotonic_ns: MonotonicNs


class ExecutionMonitorState(CoreModel):
    """State of the monitor of one execution. Immutable; each step returns a new one.

    ``state`` is what may be shown to the user. It becomes ``STOPPING`` as soon as a stop is
    decided and leaves it only when the bridge reports how the action ended, whatever was
    clicked. ``UNKNOWN`` means the bridge is not answering and no stop is pending.

    ``stop_requested_monotonic_ns`` is when the caller really sent the request, recorded
    with :func:`record_stop_requested`. Until then :attr:`stop_pending` stays true, so a
    failed request is repeated on the next tick.
    """

    policy: PlanValidityPolicy
    monitoring_interval_s: PositiveFloat
    T_base_link_from_camera: Transform
    T_marker_board_from_phantom: Transform
    planned: PlanSnapshot
    started_monotonic_ns: MonotonicNs
    last_tick_monotonic_ns: MonotonicNs
    max_tick_gap_s: NonNegativeFloat = 0.0
    state: RobotActionState = RobotActionState.EXECUTING
    bridge_seen_active: bool = False
    last_accepted: TrackingSample | None = None
    violation: ExecutionViolation | None = None
    stop_requested_monotonic_ns: MonotonicNs | None = None
    finished_monotonic_ns: MonotonicNs | None = None

    @property
    def stop_pending(self) -> bool:
        """True when a stop must be requested now and has not been sent yet."""
        return (
            self.violation is not None
            and self.stop_requested_monotonic_ns is None
            and not self.state.is_terminal
        )

    @property
    def stop_reaction_s(self) -> float | None:
        """Seconds from the onset of the violation to the stop request.

        This measures the simulation's supervision loop. It is not a physical stopping time.
        """
        if self.violation is None or self.stop_requested_monotonic_ns is None:
            return None
        return (self.stop_requested_monotonic_ns - self.violation.onset_monotonic_ns) / 1e9

    @property
    def stop_within_interval(self) -> bool | None:
        """Whether the stop request met the monitoring interval; ``None`` without one."""
        reaction = self.stop_reaction_s
        return None if reaction is None else reaction <= self.monitoring_interval_s


def begin_execution(
    snapshot: PlanSnapshot,
    current: NavigationInputs,
    now_monotonic_ns: int,
    *,
    policy: PlanValidityPolicy | None = None,
) -> ExecutionMonitorState:
    """Check the plan one last time and start monitoring its execution.

    Raises the error of :meth:`PlanValidityReport.require_executable` when the plan may not
    be executed, so a stale plan cannot reach the robot through this function. Call it
    immediately before the execute request.
    """
    limits = policy or current.workcell.thresholds.policy
    evaluate_plan_validity(snapshot, current, limits, now_monotonic_ns).require_executable()
    accepted = evaluate_navigation(current, now_monotonic_ns, policy=limits).tracking.sample
    camera, board = current.T_base_link_from_camera, current.T_marker_board_from_phantom
    assert camera is not None, "an executable plan has a camera calibration"
    assert board is not None, "an executable plan has a marker board calibration"
    return ExecutionMonitorState(
        policy=limits,
        monitoring_interval_s=current.workcell.thresholds.monitoring_interval_s,
        T_base_link_from_camera=camera,
        T_marker_board_from_phantom=board,
        planned=snapshot,
        started_monotonic_ns=now_monotonic_ns,
        last_tick_monotonic_ns=now_monotonic_ns,
        last_accepted=accepted,
    )


def _find_violation(
    monitor: ExecutionMonitorState, tracking: TrackingAssessment, now_monotonic_ns: int
) -> ExecutionViolation | None:
    if tracking.reason is not None:
        onset = tracking.onset_monotonic_ns
        return ExecutionViolation(
            kind=ViolationKind.TRACKING_LOST,
            reason=tracking.reason,
            onset_monotonic_ns=max(
                now_monotonic_ns if onset is None else onset, monitor.started_monotonic_ns
            ),
            detected_monotonic_ns=now_monotonic_ns,
        )
    sample = tracking.sample
    assert sample is not None, "usable tracking has a sample"
    pose = compose(
        monitor.T_base_link_from_camera.as_array(),
        sample.pose().as_array(),
        monitor.T_marker_board_from_phantom.as_array(),
    )
    moved_m, turned_rad = transform_delta(monitor.planned.T_base_link_from_phantom, pose)
    if not _exceeds(moved_m, turned_rad, monitor.policy):
        return None
    return ExecutionViolation(
        kind=ViolationKind.PHANTOM_MOVED,
        reason=_reason(
            ErrorCode.PLAN_INVALIDATED,
            f"The phantom moved {moved_m * 1000:.2f} mm and {math.degrees(turned_rad):.2f} "
            "degrees from its planned pose during execution.",
            "transform:T_base_link_from_phantom",
            details={
                "translation_m": moved_m,
                "rotation_rad": turned_rad,
                "sequence": sample.sequence,
            },
        ),
        onset_monotonic_ns=max(sample.processing_monotonic_ns, monitor.started_monotonic_ns),
        detected_monotonic_ns=now_monotonic_ns,
    )


def _require_forward(monitor: ExecutionMonitorState, now_monotonic_ns: int) -> None:
    if now_monotonic_ns < monitor.last_tick_monotonic_ns:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            "The execution monitor was given a time before its previous tick.",
            "now_monotonic_ns",
            action="Read the time with mri_robot_core.clock.monotonic_ns.",
        )


def _next_state(
    monitor: ExecutionMonitorState, stopping: bool, action: RobotActionState | None
) -> RobotActionState:
    if action is not None and action.is_terminal:
        return action
    if stopping:
        return RobotActionState.STOPPING
    if action is None or action is RobotActionState.UNKNOWN:
        return RobotActionState.UNKNOWN
    if action is RobotActionState.STOPPING:
        return RobotActionState.STOPPING
    if action is not RobotActionState.EXECUTING and monitor.bridge_seen_active:
        # The bridge ran this action and no longer knows it: it ended without a result.
        return RobotActionState.ABORTED
    return RobotActionState.EXECUTING


def advance_execution(
    monitor: ExecutionMonitorState,
    now_monotonic_ns: int,
    tracking: TrackingSample | None,
    action_state: RobotActionState | None,
) -> ExecutionMonitorState:
    """Process one monitoring tick and return the new state.

    ``tracking`` is the newest processed sample, valid or not, or ``None`` when nothing new
    arrived. ``action_state`` is what the bridge reports for *this* execution, or ``None``
    when it does not answer. Call it at least once per ``monitoring_interval_s``, and when
    the result's ``stop_pending`` is true, send the stop request and call
    :func:`record_stop_requested`.

    The first violation is kept. The outcome is always the one the bridge reports: an action
    that finished before the stop took effect is recorded as finished, together with the
    violation.
    """
    if monitor.state.is_terminal:
        return monitor
    _require_forward(monitor, now_monotonic_ns)
    assessment = assess_tracking(
        tracking, monitor.last_accepted, now_monotonic_ns, monitor.policy.max_tracking_age_s
    )
    violation = monitor.violation or _find_violation(monitor, assessment, now_monotonic_ns)
    stopping = violation is not None or monitor.state is RobotActionState.STOPPING
    state = _next_state(monitor, stopping, action_state)
    gap_s = (now_monotonic_ns - monitor.last_tick_monotonic_ns) / 1e9
    sample = assessment.sample
    return monitor.model_copy(
        update={
            "last_tick_monotonic_ns": now_monotonic_ns,
            "max_tick_gap_s": max(monitor.max_tick_gap_s, gap_s),
            "state": state,
            "bridge_seen_active": monitor.bridge_seen_active
            or action_state in (RobotActionState.EXECUTING, RobotActionState.STOPPING),
            "last_accepted": sample
            if sample is not None and sample.valid
            else monitor.last_accepted,
            "violation": violation,
            "finished_monotonic_ns": now_monotonic_ns if state.is_terminal else None,
        }
    )


def request_user_stop(
    monitor: ExecutionMonitorState, now_monotonic_ns: int
) -> ExecutionMonitorState:
    """Register the user's stop. The state is ``STOPPING`` until the bridge acknowledges."""
    if monitor.state.is_terminal or monitor.violation is not None:
        return monitor
    _require_forward(monitor, now_monotonic_ns)
    violation = ExecutionViolation(
        kind=ViolationKind.USER_REQUEST,
        reason=_reason(
            ErrorCode.JOB_CANCELLED,
            "The user requested a stop.",
            "robot",
            action="Request a new plan when ready to continue.",
        ),
        onset_monotonic_ns=now_monotonic_ns,
        detected_monotonic_ns=now_monotonic_ns,
    )
    return monitor.model_copy(update={"violation": violation, "state": RobotActionState.STOPPING})


def record_stop_requested(
    monitor: ExecutionMonitorState, sent_monotonic_ns: int
) -> ExecutionMonitorState:
    """Record when the stop request was sent to the bridge. Only the first one counts."""
    if monitor.violation is None:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            "A stop request was recorded, but the monitor has not asked for one.",
            "execution_monitor",
            action="Register a user's stop with request_user_stop first.",
        )
    if monitor.stop_requested_monotonic_ns is not None:
        return monitor
    return monitor.model_copy(update={"stop_requested_monotonic_ns": sent_monotonic_ns})


# --------------------------------------------------------------------------------------
# Dependency invalidation
# --------------------------------------------------------------------------------------


class ObjectKind(str, Enum):
    """Things that can be edited, and stored results that depend on them."""

    FIDUCIALS = "fiducials"
    TARGET = "target"
    VOLUME = "volume"
    CAMERA_CALIBRATION = "camera_calibration"
    BOARD_CALIBRATION = "board_calibration"
    TOOL_CALIBRATION = "tool_calibration"
    SCENE = "scene"
    APPROACH_SETTINGS = "approach_settings"
    POINT_REGISTRATION = "point_registration"
    IMAGE_REGISTRATION = "image_registration"
    ROBOT_PLAN = "robot_plan"


DEPENDENCY_RULES: Final[Mapping[ObjectKind, tuple[ObjectKind, ...]]] = MappingProxyType(
    {
        ObjectKind.POINT_REGISTRATION: (ObjectKind.FIDUCIALS, ObjectKind.VOLUME),
        ObjectKind.IMAGE_REGISTRATION: (ObjectKind.VOLUME,),
        ObjectKind.ROBOT_PLAN: (
            ObjectKind.TARGET,
            ObjectKind.VOLUME,
            ObjectKind.POINT_REGISTRATION,
            ObjectKind.IMAGE_REGISTRATION,
            ObjectKind.CAMERA_CALIBRATION,
            ObjectKind.BOARD_CALIBRATION,
            ObjectKind.TOOL_CALIBRATION,
            ObjectKind.SCENE,
            ObjectKind.APPROACH_SETTINGS,
        ),
    }
)
"""For each kind of stored result, the kinds it directly depends on. Editing anything makes
the results that depend on it invalid, and then the results that depend on those."""


class ObjectRef(CoreModel):
    """A reference to an object. ``id=None`` means every object of that kind."""

    kind: ObjectKind
    id: str | None = None

    def matches(self, other: ObjectRef) -> bool:
        """True when the two can mean the same object."""
        return self.kind is other.kind and (
            self.id is None or other.id is None or self.id == other.id
        )

    def __str__(self) -> str:
        return self.kind.value if self.id is None else f"{self.kind.value}:{self.id}"


@dataclass(frozen=True)
class StoredResult:
    """A stored result and the objects it was computed from."""

    ref: ObjectRef
    inputs: tuple[ObjectRef, ...]

    def __post_init__(self) -> None:
        allowed = DEPENDENCY_RULES.get(self.ref.kind, ())
        unknown = [str(item) for item in self.inputs if item.kind not in allowed]
        if unknown:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"A {self.ref.kind.value} does not depend on {', '.join(unknown)}.",
                str(self.ref),
            )


class InvalidatedResult(CoreModel):
    """A stored result made invalid by an edit.

    ``because`` is the chain of causes, from the edited object to this result's direct input.
    """

    ref: ObjectRef
    because: tuple[ObjectRef, ...]

    @property
    def explanation(self) -> str:
        """The cause in words."""
        return f"{self.ref} is out of date because {' -> '.join(map(str, self.because))} changed."


def _registration_inputs(input_revisions: Mapping[str, int]) -> list[ObjectRef]:
    refs = []
    for key in input_revisions:
        kind, _, identifier = key.partition(":")
        if kind in (ObjectKind.FIDUCIALS.value, ObjectKind.VOLUME.value):
            refs.append(ObjectRef(kind=ObjectKind(kind), id=identifier or None))
    return refs


def stored_point_registration(result: PointRegistrationResult) -> StoredResult:
    """Describe a point registration. It always depends on the fiducials."""
    inputs = _registration_inputs(result.input_revisions)
    if not any(item.kind is ObjectKind.FIDUCIALS for item in inputs):
        inputs.append(ObjectRef(kind=ObjectKind.FIDUCIALS))
    return StoredResult(ObjectRef(kind=ObjectKind.POINT_REGISTRATION, id=result.id), tuple(inputs))


def stored_image_registration(result: ImageRegistrationResult) -> StoredResult:
    """Describe an image registration. It depends on the fixed and the moving volume."""
    return StoredResult(
        ObjectRef(kind=ObjectKind.IMAGE_REGISTRATION, id=result.id),
        (
            ObjectRef(kind=ObjectKind.VOLUME, id=result.fixed_volume_id),
            ObjectRef(kind=ObjectKind.VOLUME, id=result.moving_volume_id),
        ),
    )


def stored_plan(plan: RobotPlan) -> StoredResult:
    """Describe a robot plan by the dependencies in its snapshot."""
    snapshot = plan.snapshot
    inputs = [
        ObjectRef(kind=ObjectKind.TARGET, id=snapshot.target_id),
        ObjectRef(kind=ObjectKind.VOLUME, id=snapshot.volume_id),
        ObjectRef(kind=ObjectKind.POINT_REGISTRATION, id=snapshot.point_registration_id),
        ObjectRef(kind=ObjectKind.CAMERA_CALIBRATION, id=snapshot.camera_calibration_id),
        ObjectRef(kind=ObjectKind.BOARD_CALIBRATION, id=snapshot.board_calibration_id),
        ObjectRef(kind=ObjectKind.TOOL_CALIBRATION, id=snapshot.tool_calibration_id),
        ObjectRef(kind=ObjectKind.SCENE),
        ObjectRef(kind=ObjectKind.APPROACH_SETTINGS),
    ]
    if snapshot.image_registration_id is not None:
        inputs.append(
            ObjectRef(kind=ObjectKind.IMAGE_REGISTRATION, id=snapshot.image_registration_id)
        )
    return StoredResult(ObjectRef(kind=ObjectKind.ROBOT_PLAN, id=plan.id), tuple(inputs))


def invalidated_by(
    edited: ObjectRef, results: Iterable[StoredResult]
) -> tuple[InvalidatedResult, ...]:
    """Return every stored result that an edit makes invalid, directly or indirectly.

    Each result appears once, with the shortest chain of causes, nearest effects first.
    """
    remaining = list(results)
    found: list[InvalidatedResult] = []
    frontier: list[tuple[ObjectRef, tuple[ObjectRef, ...]]] = [(edited, (edited,))]
    while frontier:
        following: list[tuple[ObjectRef, tuple[ObjectRef, ...]]] = []
        for cause, path in frontier:
            hit = [r for r in remaining if any(item.matches(cause) for item in r.inputs)]
            remaining = [r for r in remaining if r not in hit]
            for result in hit:
                found.append(InvalidatedResult(ref=result.ref, because=path))
                following.append((result.ref, (*path, result.ref)))
        frontier = following
    return tuple(found)


# --------------------------------------------------------------------------------------
# Restart reconciliation
# --------------------------------------------------------------------------------------


class JobReconciliation(CoreModel):
    """What a stored job becomes at startup.

    ``rerun_offered`` is true when the job can be repeated from its stored inputs. It is
    never true for a robot execution.
    """

    job: Job
    changed: bool
    rerun_offered: bool
    explanation: str


def reconcile_job(job: Job, now_utc: UtcTimestamp) -> JobReconciliation:
    """Decide the state of a job found in storage when the service starts.

    A finished job is left exactly as it is. An unfinished one, including one whose
    cancellation had been requested, becomes ``INTERRUPTED``: its worker is gone and nothing
    it left behind counts as a result.
    """
    repeatable = job.kind is not JobKind.ROBOT_EXECUTION
    if job.state.is_terminal:
        offered = repeatable and job.state in (JobState.INTERRUPTED, JobState.FAILED)
        return JobReconciliation(
            job=job, changed=False, rerun_offered=offered, explanation="The job had finished."
        )
    explanation = f"The service stopped while this job was {job.state.value}."
    updated = job.updated(
        state=JobState.INTERRUPTED,
        progress_message=explanation,
        updated_utc=now_utc,
        finished_utc=now_utc,
    )
    return JobReconciliation(
        job=updated, changed=True, rerun_offered=repeatable, explanation=explanation
    )


class BridgeActionReport(CoreModel):
    """What the bridge says about its current or most recent action."""

    plan_id: str | None
    state: RobotActionState


class ActionReconciliation(CoreModel):
    """What a stored robot action becomes at startup.

    ``request_stop`` is true when the robot is still moving: nobody has supervised that
    motion since the restart, so it must be stopped. ``resume_movement`` is always false.
    ``confirmed`` is false while the outcome is still unknown.
    """

    state: RobotActionState
    confirmed: bool
    request_stop: bool = False
    resume_movement: Literal[False] = False
    explanation: str


def reconcile_robot_action(
    state: RobotActionState, plan_id: str, bridge: BridgeActionReport | None
) -> ActionReconciliation:
    """Decide the state of a robot action found in storage when the service starts.

    ``plan_id`` is the plan's id at the bridge. ``bridge`` is the bridge's report, or
    ``None`` while it cannot be reached; call again once it can.
    """
    if state.is_terminal:
        return ActionReconciliation(
            state=state, confirmed=True, explanation="The action had finished."
        )
    if state is RobotActionState.READY:
        return ActionReconciliation(
            state=state,
            confirmed=True,
            explanation="The plan was not started. It is checked again before execution.",
        )
    if state is RobotActionState.PLANNING:
        return ActionReconciliation(
            state=RobotActionState.ABORTED,
            confirmed=True,
            explanation="Planning was interrupted by the restart; nothing moved.",
        )
    if bridge is None or bridge.state is RobotActionState.UNKNOWN:
        return ActionReconciliation(
            state=RobotActionState.UNKNOWN,
            confirmed=False,
            explanation="The end of the execution was not observed and the robot bridge has "
            "not confirmed it.",
        )
    if bridge.plan_id != plan_id or bridge.state in (
        RobotActionState.READY,
        RobotActionState.PLANNING,
    ):
        return ActionReconciliation(
            state=RobotActionState.ABORTED,
            confirmed=True,
            explanation="The robot bridge is not running this action and has no result for it.",
        )
    if bridge.state.is_terminal:
        return ActionReconciliation(
            state=bridge.state,
            confirmed=True,
            explanation=f"The robot bridge reports that the action ended: {bridge.state.value}.",
        )
    return ActionReconciliation(
        state=bridge.state,
        confirmed=True,
        request_stop=bridge.state is RobotActionState.EXECUTING,
        explanation="The robot is still moving without supervision since the restart; it must "
        "be stopped.",
    )
