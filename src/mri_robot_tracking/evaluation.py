"""Compares tracker output with true poses that the caller supplies.

These functions take truth as arguments. They open no oracle file: benchmarks and tests read
the file and pass its records in, so the package itself never loads one.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np

from mri_robot_core.clock import monotonic_ns
from mri_robot_core.coordinates import Matrix, apply_to_points, transform_delta
from mri_robot_core.models import (
    CoreModel,
    Matrix4x4,
    TrackingSample,
    TrackingValidity,
)
from mri_robot_tracking.sources import RecordedSequence
from mri_robot_tracking.state import TrackingState
from mri_robot_tracking.tracker import BoardTracker

__all__ = [
    "ErrorSummary",
    "FrameResult",
    "PoseTruth",
    "SequenceSummary",
    "evaluate_sequence",
    "summarize",
]


class PoseTruth(CoreModel):
    """The truth about one synthetic frame; one record of an oracle trajectory.

    Poses are in metres. ``visible_marker_count``, ``shortest_marker_side_px``,
    ``view_angle_rad`` and ``declared_visible`` follow from the true geometry and the
    manifest's visibility regime, not from any detection.
    """

    frame_index: int
    t_s: float
    T_base_link_from_phantom: Matrix4x4
    T_camera_from_marker_board: Matrix4x4
    dropped: bool
    visible_marker_count: int
    shortest_marker_side_px: float | None
    view_angle_rad: float
    declared_visible: bool


class FrameResult(CoreModel):
    """One row of results.

    * ``translation_error_m``: distance between the estimated and the true origin of the
      board in the camera frame.
    * ``phantom_error_m``: the same for the phantom's origin, which is what navigation uses.
      It is larger, because the board's orientation error acts over the distance to the
      phantom.
    * ``rotation_error_rad``: angle between the estimated and the true orientation.
    * ``processing_ms``: measured time from handing the frame to the tracker to its sample.
    * ``tracking_valid`` and ``accepted_age_ms``: the tracking state at the moment the sample
      was finished, on the sequence's own timeline.

    * ``phantom_position_std_m``: the uncertainty the tracker predicted, to be compared with
      ``phantom_error_m``.

    Errors are given for accepted frames; ``rejected_*`` hold them for rejected frames that
    still had a pose.
    """

    sequence_id: str
    frame_index: int
    t_s: float
    declared_visible: bool
    true_visible_markers: int
    detected_markers: int
    accepted: bool
    validity_reason: TrackingValidity
    translation_error_m: float | None
    rotation_error_rad: float | None
    phantom_error_m: float | None
    rejected_translation_error_m: float | None
    rejected_rotation_error_rad: float | None
    rejected_phantom_error_m: float | None
    phantom_position_std_m: float | None
    reprojection_error_px: float | None
    quality: float
    processing_ms: float
    tracking_valid: bool
    accepted_age_ms: float | None


class ErrorSummary(CoreModel):
    """Median, 95th percentile and maximum of an error over ``count`` frames."""

    count: int
    median: float
    p95: float
    maximum: float


class SequenceSummary(CoreModel):
    """Aggregate of one or more sequences.

    ``missed_visible`` counts frames declared visible that were not accepted: the detection
    failures. ``accepted_not_visible`` counts frames accepted although the geometry did not
    declare them visible.
    """

    frames: int
    declared_visible: int
    accepted: int
    missed_visible: int
    accepted_not_visible: int
    rejected_by_reason: dict[str, int]
    translation_error_m: ErrorSummary | None
    rotation_error_rad: ErrorSummary | None
    phantom_error_m: ErrorSummary | None
    processing_ms: ErrorSummary | None


def _pose_errors(
    sample: TrackingSample, truth: PoseTruth, phantom_in_board_m: Matrix, filtered: bool
) -> tuple[float, float, float] | None:
    """Return the board origin, orientation and phantom origin errors (metres, radians)."""
    estimate = sample.T_camera_from_marker_board_raw
    if filtered and sample.T_camera_from_marker_board_filtered is not None:
        estimate = sample.T_camera_from_marker_board_filtered
    if estimate is None:
        return None
    actual = truth.T_camera_from_marker_board
    translation, rotation = transform_delta(estimate, actual)
    offset = apply_to_points(estimate, phantom_in_board_m) - apply_to_points(
        actual, phantom_in_board_m
    )
    return translation, rotation, float(np.linalg.norm(offset))


def evaluate_sequence(
    sequence: RecordedSequence,
    tracker: BoardTracker,
    truth: Sequence[PoseTruth],
    *,
    filtered: bool = False,
    clock: Callable[[], int] = monotonic_ns,
) -> list[FrameResult]:
    """Run a recorded sequence through ``tracker`` as fast as possible and score each frame.

    ``truth`` must hold one record per frame of the sequence, in order. The tracker sees only
    the images; truth is looked at after each sample is complete. Every frame gives a row,
    dropped and rejected ones included.

    Use a fresh tracker for each sequence. Processing is timed for real, while ages are
    computed as if each frame had been processed the moment it was acquired.
    """
    indices = [frame.index for frame in sequence.manifest.frames]
    if indices != [record.frame_index for record in truth]:
        raise ValueError("The truth records do not match the sequence's frames one to one.")
    phantom_in_board_m = tracker.calibration.T_marker_board_from_phantom.as_array()[:3, 3]
    state = TrackingState(tracker.calibration)
    start_ns = max(clock() - sequence.span_ns - 1_000_000_000, 0)
    rows: list[FrameResult] = []
    for frame, actual in zip(sequence.frames(start_ns), truth, strict=True):
        began = clock()
        sample = tracker.process(frame)
        took_ns = clock() - began
        state.update(sample)
        assessment = state.status(frame.acquisition_monotonic_ns + took_ns)
        shown = assessment.sample
        errors = _pose_errors(sample, actual, phantom_in_board_m, filtered)
        accepted = errors if sample.valid else None
        rejected = None if sample.valid else errors
        rows.append(
            FrameResult(
                sequence_id=sequence.manifest.sequence_id,
                frame_index=actual.frame_index,
                t_s=actual.t_s,
                declared_visible=actual.declared_visible,
                true_visible_markers=actual.visible_marker_count,
                detected_markers=sample.visible_marker_count,
                accepted=sample.valid,
                validity_reason=sample.validity_reason,
                translation_error_m=None if accepted is None else accepted[0],
                rotation_error_rad=None if accepted is None else accepted[1],
                phantom_error_m=None if accepted is None else accepted[2],
                rejected_translation_error_m=None if rejected is None else rejected[0],
                rejected_rotation_error_rad=None if rejected is None else rejected[1],
                rejected_phantom_error_m=None if rejected is None else rejected[2],
                phantom_position_std_m=sample.phantom_position_std_m,
                reprojection_error_px=sample.reprojection_error_px,
                quality=sample.quality,
                processing_ms=took_ns / 1e6,
                tracking_valid=assessment.usable,
                accepted_age_ms=(
                    assessment.age_s * 1e3
                    if shown is not None and shown.valid and assessment.age_s is not None
                    else None
                ),
            )
        )
    return rows


def _summary(values: Sequence[float]) -> ErrorSummary | None:
    if not values:
        return None
    array = np.array(values, dtype=np.float64)
    return ErrorSummary(
        count=array.size,
        median=float(np.median(array)),
        p95=float(np.percentile(array, 95)),
        maximum=float(array.max()),
    )


def summarize(rows: Sequence[FrameResult]) -> SequenceSummary:
    """Aggregate result rows. No frame is left out of the counts."""
    reasons = Counter(row.validity_reason.value for row in rows if not row.accepted)
    return SequenceSummary(
        frames=len(rows),
        declared_visible=sum(row.declared_visible for row in rows),
        accepted=sum(row.accepted for row in rows),
        missed_visible=sum(row.declared_visible and not row.accepted for row in rows),
        accepted_not_visible=sum(row.accepted and not row.declared_visible for row in rows),
        rejected_by_reason=dict(sorted(reasons.items())),
        translation_error_m=_summary(
            [row.translation_error_m for row in rows if row.translation_error_m is not None]
        ),
        rotation_error_rad=_summary(
            [row.rotation_error_rad for row in rows if row.rotation_error_rad is not None]
        ),
        phantom_error_m=_summary(
            [row.phantom_error_m for row in rows if row.phantom_error_m is not None]
        ),
        processing_ms=_summary(
            [
                row.processing_ms
                for row in rows
                if row.validity_reason is not TrackingValidity.DROPPED_FRAME
            ]
        ),
    )
