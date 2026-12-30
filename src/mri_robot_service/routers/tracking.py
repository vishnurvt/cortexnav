"""Camera tracking: start, stop, status, the newest image and the simulation controls.

A tracking session runs in a process of its own; these routes only start and stop it and read
what it holds. Ages are seconds on the raw monotonic clock; lengths are metres.
"""

from __future__ import annotations

from pathlib import Path

import cv2
from fastapi import APIRouter, Response

from mri_robot_core.clock import monotonic_ns, ns_to_s
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import DEFAULT_TRACKING_MAX_AGE_S, TrackingSample, Transform
from mri_robot_core.navigation import TrackingAssessment, assess_tracking
from mri_robot_service.http_errors import build_model, error_responses
from mri_robot_service.live.runtime import LiveDep, LiveServices
from mri_robot_service.live.tracking import (
    SOURCE_REPLAY,
    SourceRequest,
    TrackingSession,
)
from mri_robot_service.logging_setup import current_trace_id
from mri_robot_service.paths import resolve_allowed_path
from mri_robot_service.routers.projects import ProjectId
from mri_robot_service.schemas_live import (
    CoverRegion,
    FrameMarker,
    PoseInput,
    SampleSummary,
    SyntheticConditions,
    TrackingCalibrationIds,
    TrackingFrameMarkers,
    TrackingSamples,
    TrackingSimulation,
    TrackingStart,
    TrackingStatus,
)
from mri_robot_service.services import ServicesDep
from mri_robot_tracking.renderer import ImageConditions, OccluderRegion

__all__ = ["router"]

router = APIRouter(tags=["tracking"])

_SETUP_ERRORS = (
    ErrorCode.NOT_FOUND,
    ErrorCode.CALIBRATION_MISSING,
    ErrorCode.CALIBRATION_INVALID,
    ErrorCode.ARTIFACT_CORRUPTED,
    ErrorCode.ARTIFACT_MISSING,
)


def _pose(pose: PoseInput, root: str) -> Transform:
    """A request's pose as a transform; the frames are checked by the session."""
    return build_model(
        Transform,
        "pose",
        root,
        id=f"T_{pose.parent_frame}_from_{pose.child_frame}",
        parent_frame=pose.parent_frame,
        child_frame=pose.child_frame,
        matrix=pose.matrix,
        source="simulation control",
    )


def _cover(cover: CoverRegion | None, root: str) -> OccluderRegion | None:
    if cover is None:
        return None
    return build_model(OccluderRegion, "cover", root, **cover.model_dump())


def _conditions(conditions: SyntheticConditions | None) -> ImageConditions | None:
    if conditions is None:
        return None
    return build_model(ImageConditions, "conditions", "conditions", **conditions.model_dump())


def _sequence_directory(body: TrackingStart, roots: tuple[Path, ...]) -> Path:
    if body.sequence_directory is None:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            "A replay needs `sequence_directory`: the directory of a recorded sequence.",
            "sequence_directory",
            action="Name the directory that holds the sequence's `sequence.json`.",
        )
    directory = resolve_allowed_path(
        body.sequence_directory,
        roots,
        purpose="tracking sequence",
        no_roots_action="Set CORTEXNAV_DATA_ROOTS to the directories that hold your recordings.",
    )
    if not directory.is_dir():
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"{directory} is not a directory, so it cannot be replayed as a sequence.",
            "sequence_directory",
            action="Name the directory that holds the sequence's `sequence.json`.",
        )
    return directory


def _source_request(body: TrackingStart, roots: tuple[Path, ...]) -> SourceRequest:
    if body.source == SOURCE_REPLAY:
        return SourceRequest(
            source=body.source,
            sequence_directory=_sequence_directory(body, roots),
            loop=body.loop,
            sample_event_rate_hz=body.sample_event_rate_hz,
        )
    return SourceRequest(
        source=body.source,
        seed=body.seed,
        conditions=_conditions(body.conditions),
        phantom_pose=None
        if body.phantom_pose is None
        else _pose(body.phantom_pose, "phantom_pose"),
        cover=_cover(body.cover, "cover"),
        delivery_delay_s=body.delivery_delay_s,
        sample_event_rate_hz=body.sample_event_rate_hz,
    )


def _summary(sample: TrackingSample | None, now_ns: int) -> SampleSummary | None:
    if sample is None:
        return None
    return SampleSummary(
        sequence=sample.sequence,
        source_frame_index=sample.source_frame_index,
        valid=sample.valid,
        validity_reason=sample.validity_reason.value,
        validity_detail=sample.validity_detail,
        age_s=sample.age_s(now_ns),
        acquisition_utc=sample.acquisition_utc,
        acquisition_monotonic_ns=sample.acquisition_monotonic_ns,
        processing_latency_s=ns_to_s(
            sample.processing_monotonic_ns - sample.acquisition_monotonic_ns
        ),
        quality=sample.quality,
        reprojection_error_px=sample.reprojection_error_px,
        phantom_position_std_m=sample.phantom_position_std_m,
        visible_marker_count=sample.visible_marker_count,
    )


def _idle(project_id: str, now_ns: int) -> TrackingStatus:
    assessment = assess_tracking(None, None, now_ns, DEFAULT_TRACKING_MAX_AGE_S)
    return TrackingStatus(
        project_id=project_id,
        state="idle",
        session_id=None,
        worker_pid=None,
        source=None,
        started_utc=None,
        stopped_utc=None,
        stop_reason=None,
        error=None,
        usable=False,
        age_s=None,
        max_age_s=None,
        reason=assessment.reason,
        evaluated_monotonic_ns=now_ns,
        latest=None,
        accepted=None,
        T_base_link_from_phantom=None,
        calibration=None,
        statistics=None,
        simulation=None,
    )


def _running(session: TrackingSession, now_ns: int) -> TrackingStatus:
    assessment: TrackingAssessment = session.assess(now_ns)
    triple = session.triple()
    accepted = triple.accepted
    tracking = session.cell.tracking
    return TrackingStatus(
        project_id=session.project_id,
        state=session.run_state,
        session_id=session.session_id,
        worker_pid=session.worker_pid,
        source=session.request.describe(),
        started_utc=session.started_utc,
        stopped_utc=session.stopped_utc,
        stop_reason=session.stop_reason,
        error=session.error,
        usable=assessment.usable,
        age_s=assessment.age_s,
        max_age_s=session.cell.workcell.thresholds.policy.max_tracking_age_s,
        reason=assessment.reason,
        evaluated_monotonic_ns=now_ns,
        latest=_summary(triple.latest, now_ns),
        accepted=_summary(accepted, now_ns),
        T_base_link_from_phantom=None if accepted is None else session.phantom_pose(accepted),
        calibration=TrackingCalibrationIds(
            camera_calibration_id=tracking.calibration.camera.id,
            board_calibration_id=tracking.calibration.board.id,
            calibration_sha256=tracking.calibration_sha256,
            setup_revision=session.setup_revision,
        ),
        statistics=session.stats(),
        simulation=session.simulation,
    )


def _status(live: LiveServices, project_id: str) -> TrackingStatus:
    session = live.tracking.session(project_id)
    now_ns = monotonic_ns()
    return _idle(project_id, now_ns) if session is None else _running(session, now_ns)


def _require_session(live: LiveServices, project_id: str) -> TrackingSession:
    session = live.tracking.session(project_id)
    if session is None:
        raise CortexNavError(
            ErrorCode.INVALID_STATE,
            "Tracking has not been started for this project in this run of the service.",
            "tracking",
            action="Start tracking first.",
        )
    return session


@router.post(
    "/projects/{project_id}/tracking/start",
    response_model=TrackingStatus,
    summary="Start camera tracking",
    description=(
        "Starts a camera source and the board tracker for the project in a process of their "
        "own and returns the tracking status; the first sample follows about a second "
        "later, when that process has loaded. A project that records no navigation setup gets "
        "the installation's default manifests first. Starting again with the same request "
        "while tracking runs changes nothing; another request is refused with "
        "`INVALID_STATE` until tracking is stopped. A stored calibration that no longer "
        "matches its recorded hash, or a recorded sequence made with another calibration, "
        "is refused with `CALIBRATION_INVALID`; an unreadable sequence with "
        "`ARTIFACT_CORRUPTED`. A replay directory must lie under a configured data root."
    ),
    responses=error_responses(
        *_SETUP_ERRORS,
        ErrorCode.INVALID_STATE,
        ErrorCode.PATH_NOT_ALLOWED,
        ErrorCode.FRAME_MISMATCH,
    ),
)
def start_tracking(
    project_id: ProjectId, body: TrackingStart, services: ServicesDep, live: LiveDep
) -> TrackingStatus:
    """Start tracking and return its status."""
    store = services.projects.get(project_id)
    request = _source_request(body, services.settings.data_roots)
    live.ensure_setup(store, current_trace_id())
    cell = live.cell(store)
    live.tracking.start(
        project_id, cell, request, setup_revision=store.manifest.revision_of("tracking")
    )
    return _status(live, project_id)


@router.post(
    "/projects/{project_id}/tracking/stop",
    response_model=TrackingStatus,
    summary="Stop camera tracking",
    description=(
        "Stops the project's tracking session, waits for its process to end and returns the "
        "tracking status. Stopping when nothing runs changes nothing. The last accepted "
        "pose then ages past the limit, so navigation becomes invalid with `TRACKING_STALE`."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def stop_tracking(project_id: ProjectId, services: ServicesDep, live: LiveDep) -> TrackingStatus:
    """Stop tracking and return its status."""
    services.projects.get(project_id)
    live.tracking.stop(project_id)
    return _status(live, project_id)


@router.get(
    "/projects/{project_id}/tracking",
    response_model=TrackingStatus,
    summary="Get the tracking status",
    description=(
        "Returns whether a pose that is recent enough is available, the age of the newest "
        "accepted sample on the raw monotonic clock, its quality, reprojection error and "
        "predicted uncertainty, the number of visible markers, the calibration in use, the "
        "reason tracking is not usable, and the update rate and latency statistics of the "
        "run. A source that failed or ended is a state of this document, not an error."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def get_tracking(project_id: ProjectId, services: ServicesDep, live: LiveDep) -> TrackingStatus:
    """Return the tracking status."""
    services.projects.get(project_id)
    return _status(live, project_id)


@router.get(
    "/projects/{project_id}/tracking/samples",
    response_model=TrackingSamples,
    summary="Get the newest tracking samples",
    description=(
        "Returns the newest processed sample, the newest accepted sample and the newest "
        "sample that speaks against the pose, each in full with its `T_camera_from_marker_board` "
        "matrices in metres. All three are `null` before tracking was started."
    ),
    responses=error_responses(ErrorCode.NOT_FOUND),
)
def get_tracking_samples(
    project_id: ProjectId, services: ServicesDep, live: LiveDep
) -> TrackingSamples:
    """Return the newest samples in full."""
    services.projects.get(project_id)
    triple = live.tracking.triple(project_id)
    return TrackingSamples(
        evaluated_monotonic_ns=monotonic_ns(),
        latest=triple.latest,
        accepted=triple.accepted,
        rejected=triple.rejected,
    )


@router.get(
    "/projects/{project_id}/tracking/frame",
    summary="Get the newest camera image",
    description=(
        "Returns the newest camera image of the tracking session as a PNG. The headers "
        "`X-Frame-Index`, `X-Acquisition-Monotonic-Ns` and `X-Acquisition-Utc` say which "
        "frame it is. Refused with `INVALID_STATE` when tracking was not started and with "
        "`TRACKING_UNAVAILABLE` before the first image arrived."
    ),
    response_class=Response,
    responses={
        200: {
            "description": "The image as an 8-bit PNG.",
            "content": {"image/png": {"schema": {"type": "string", "format": "binary"}}},
        },
        **error_responses(
            ErrorCode.NOT_FOUND, ErrorCode.INVALID_STATE, ErrorCode.TRACKING_UNAVAILABLE
        ),
    },
)
def get_tracking_frame(project_id: ProjectId, services: ServicesDep, live: LiveDep) -> Response:
    """Return the newest camera image as a PNG."""
    services.projects.get(project_id)
    frame = _require_session(live, project_id).latest_frame()
    if frame is None:
        raise _no_image()
    encoded, data = cv2.imencode(".png", frame.image)
    if not encoded:
        raise CortexNavError(
            ErrorCode.INTERNAL, "The camera image could not be encoded as a PNG.", "tracking.frame"
        )
    return Response(
        content=data.tobytes(),
        media_type="image/png",
        headers={
            "X-Frame-Index": "" if frame.index is None else str(frame.index),
            "X-Acquisition-Monotonic-Ns": str(frame.acquisition_monotonic_ns),
            "X-Acquisition-Utc": frame.acquisition_utc,
            "Cache-Control": "no-store",
        },
    )


def _no_image() -> CortexNavError:
    return CortexNavError(
        ErrorCode.TRACKING_UNAVAILABLE,
        "The camera has not delivered an image yet.",
        "tracking.frame",
        action="Ask again in a moment.",
    )


@router.get(
    "/projects/{project_id}/tracking/frame/markers",
    response_model=TrackingFrameMarkers,
    summary="Get the markers detected in the newest camera image",
    description=(
        "Returns the board markers found in the newest camera image: each marker's id and "
        "its four corners in pixels, for drawing over the image. Refused with "
        "`INVALID_STATE` when tracking was not started and with `TRACKING_UNAVAILABLE` "
        "before the first image arrived."
    ),
    responses=error_responses(
        ErrorCode.NOT_FOUND, ErrorCode.INVALID_STATE, ErrorCode.TRACKING_UNAVAILABLE
    ),
)
def get_tracking_frame_markers(
    project_id: ProjectId, services: ServicesDep, live: LiveDep
) -> TrackingFrameMarkers:
    """Return the detected marker corners of the newest image."""
    services.projects.get(project_id)
    markers = _require_session(live, project_id).frame_markers()
    if markers is None:
        raise _no_image()
    frame = markers.frame
    return TrackingFrameMarkers(
        frame_index=frame.index,
        acquisition_utc=frame.acquisition_utc,
        acquisition_monotonic_ns=frame.acquisition_monotonic_ns,
        age_s=ns_to_s(monotonic_ns() - frame.acquisition_monotonic_ns),
        image_width_px=int(frame.image.shape[1]),
        image_height_px=int(frame.image.shape[0]),
        markers=[
            FrameMarker(id=marker, corners_px=list(corners))
            for marker, corners in markers.corners_px.items()
        ],
    )


@router.post(
    "/projects/{project_id}/tracking/simulation",
    response_model=TrackingStatus,
    summary="Change the simulated world of a synthetic tracking session",
    description=(
        "Simulation control. Moves the simulated phantom to a new `T_base_link_from_phantom` "
        "(metres), covers or uncovers the marker plate, or holds camera frames back, while "
        "the synthetic camera runs. It exists so that a moved phantom, a hidden board and "
        "late frames can be produced on demand. It is refused with `INVALID_STATE` for any "
        "other source and when tracking is not running, and with `FRAME_MISMATCH` for a "
        "pose in other frames."
    ),
    responses=error_responses(
        ErrorCode.NOT_FOUND, ErrorCode.INVALID_STATE, ErrorCode.FRAME_MISMATCH
    ),
)
def simulate_tracking(
    project_id: ProjectId, body: TrackingSimulation, services: ServicesDep, live: LiveDep
) -> TrackingStatus:
    """Apply simulation controls and return the tracking status."""
    services.projects.get(project_id)
    session = _require_session(live, project_id)
    session.simulate(
        phantom_pose=None
        if body.phantom_pose is None
        else _pose(body.phantom_pose, "phantom_pose"),
        duration_s=body.duration_s,
        cover=_cover(body.cover, "cover"),
        clear_cover=body.clear_cover,
        delivery_delay_s=body.delivery_delay_s,
    )
    return _status(live, project_id)
