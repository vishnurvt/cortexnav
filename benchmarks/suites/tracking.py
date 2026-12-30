"""Tracking: pose error against the true trajectory, and how validity ends.

Each declared sequence is rendered once into an observation directory (images, frame
times) and an oracle file (the true pose of every frame). The tracker is given the
observation directory and the calibration. Only this suite opens the oracle.

Offline pass
    Every frame goes through the tracker in order. Its pose is compared with the true
    pose here: the distance between the estimated and the true board origin, the angle
    between the two orientations, and the distance between the estimated and the true
    phantom origin in the robot base frame, which is what navigation uses. Every frame
    stays in the table, including dropped, hidden and rejected ones. After each frame the
    tracking state is asked whether tracking is usable at the last instant before the next
    frame arrives, and the suite notes the age of the newest frame the tracker accepted.

Real-time pass
    Stressed sequences are replayed at their cadence while the state is polled; see
    :mod:`benchmarks.realtime`. Every change from usable to not usable becomes a row.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from benchmarks import metrics
from benchmarks.context import SuiteContext, SuiteOutput
from benchmarks.realtime import replay
from benchmarks.shared import tracking_manifest, tracking_sequence
from mri_robot_core.clock import monotonic_ns, ns_to_s, s_to_ns
from mri_robot_core.reporting import TRACKING_FILE, VALIDITY_FILE, TrackingRow, ValidityLapseRow
from mri_robot_tracking.manifest import TrackingManifest, load_sequence_specs
from mri_robot_tracking.sources import RecordedSequence
from mri_robot_tracking.state import TrackingState
from mri_robot_tracking.tracker import BoardTracker

__all__ = ["run", "sequence_rows"]


def _pose_errors(
    estimate: np.ndarray, truth: dict[str, Any], manifest: TrackingManifest
) -> dict[str, float]:
    """Errors of one estimated ``T_camera_from_marker_board`` against the oracle record."""
    calibration = manifest.calibration
    true_pose = np.array(truth["T_camera_from_marker_board"], dtype=np.float64)
    phantom_in_board = np.array(calibration.T_marker_board_from_phantom.matrix)[:3, 3]
    T_base_from_camera = np.array(calibration.T_base_link_from_camera.matrix)
    estimated_phantom = metrics.apply(
        T_base_from_camera, metrics.apply(estimate, phantom_in_board.reshape(1, 3))
    )
    true_phantom = np.array(truth["T_base_link_from_phantom"], dtype=np.float64)[:3, 3]
    return {
        "translation_error_m": float(
            metrics.distances(estimate[:3, 3].reshape(1, 3), true_pose[:3, 3].reshape(1, 3))[0]
        ),
        "rotation_error_rad": metrics.rotation_difference(estimate, true_pose),
        "phantom_error_m": float(
            metrics.distances(estimated_phantom, true_phantom.reshape(1, 3))[0]
        ),
    }


def sequence_rows(
    manifest: TrackingManifest, sequence: RecordedSequence, oracle: dict[str, Any], clean: bool
) -> list[TrackingRow]:
    """Run one recorded sequence through the tracker and measure every frame."""
    truths = {int(record["frame_index"]): record for record in oracle["frames"]}
    tracker = BoardTracker(manifest.calibration, manifest.policy)
    state = TrackingState(manifest.calibration, max_age_s=manifest.max_sample_age_s)
    # The sequence is placed in the recent past so that no frame is stamped in the future.
    start_ns = monotonic_ns() - sequence.span_ns - s_to_ns(1.0)
    frames = list(sequence.frames(start_ns))
    accepted_ns: int | None = None
    rows: list[TrackingRow] = []
    for position, frame in enumerate(frames):
        assert frame.index is not None, "a recorded frame carries its index"
        truth = truths[frame.index]
        began = monotonic_ns()
        sample = tracker.process(frame)
        processing_s = ns_to_s(monotonic_ns() - began)
        state.update(sample)
        if sample.valid:
            accepted_ns = frame.acquisition_monotonic_ns
        following = (
            frames[position + 1].acquisition_monotonic_ns
            if position + 1 < len(frames)
            else frame.acquisition_monotonic_ns + sequence.period_ns
        )
        now_ns = following - 1
        errors: dict[str, float] = {}
        if sample.T_camera_from_marker_board_raw is not None:
            errors = _pose_errors(
                np.array(sample.T_camera_from_marker_board_raw, dtype=np.float64), truth, manifest
            )
        rows.append(
            TrackingRow(
                sequence_id=sequence.manifest.sequence_id,
                clean=clean,
                frame_index=frame.index,
                t_s=float(truth["t_s"]),
                dropped=bool(truth["dropped"]),
                declared_visible=bool(truth["declared_visible"]),
                true_visible_marker_count=int(truth["visible_marker_count"]),
                detected_marker_count=sample.visible_marker_count,
                accepted=sample.valid,
                validity_reason=sample.validity_reason.value,
                predicted_phantom_std_m=sample.phantom_position_std_m,
                quality=sample.quality,
                reprojection_error_px=sample.reprojection_error_px,
                tracking_usable=state.status(now_ns).usable,
                accepted_age_s=None if accepted_ns is None else ns_to_s(now_ns - accepted_ns),
                processing_latency_s=processing_s,
                **errors,
            )
        )
    return rows


def run(context: SuiteContext) -> SuiteOutput:
    """Run the declared sequences offline and the stressed ones in real time."""
    settings = context.manifest.tracking
    manifest = tracking_manifest()
    specs = load_sequence_specs()
    offline = settings.quick_sequences if context.quick else settings.sequences
    realtime = settings.quick_realtime_sequences if context.quick else settings.realtime_sequences
    rows: list[TrackingRow] = []
    for sequence_id in offline:
        paths = tracking_sequence(context, manifest, sequence_id)
        oracle = json.loads(paths.oracle_file.read_text(encoding="utf-8"))
        sequence = RecordedSequence(paths.observation_dir, manifest.calibration)
        made = sequence_rows(manifest, sequence, oracle, specs[sequence_id].clean)
        rows.extend(made)
        context.log(
            f"tracking: {sequence_id} {sum(row.accepted for row in made)} of {len(made)} "
            "frames accepted"
        )
    lapses: list[ValidityLapseRow] = []
    for sequence_id in realtime:
        paths = tracking_sequence(context, manifest, sequence_id)
        sequence = RecordedSequence(paths.observation_dir, manifest.calibration)
        observed = replay(manifest, sequence, settings.poll_interval_s)
        for index, lapse in enumerate(observed.lapses):
            lapses.append(
                ValidityLapseRow(
                    sequence_id=sequence_id,
                    lapse_index=index,
                    reason_code=lapse.reason_code,
                    max_age_s=manifest.max_sample_age_s,
                    last_usable_age_s=lapse.last_usable_age_s,
                    first_unusable_age_s=lapse.first_unusable_age_s,
                    require_valid_code=lapse.require_valid_code,
                    poll_interval_s=settings.poll_interval_s,
                )
            )
        context.log(
            f"tracking: {sequence_id} in real time, {len(observed.lapses)} losses of validity "
            f"over {observed.polls} polls"
        )
    return SuiteOutput(
        {TRACKING_FILE: rows, VALIDITY_FILE: lapses},
        {
            "sequences": len(offline),
            "frames": len(rows),
            "real-time replays": len(realtime),
        },
        (
            f"Tracking: {manifest.frame_rate_hz:g} frames per second; tracking may stay usable "
            f"for {1000 * manifest.max_sample_age_s:g} ms after the newest accepted frame; the "
            f"state is polled every {1000 * settings.poll_interval_s:g} ms in real time.",
        ),
    )
