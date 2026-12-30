"""``cortexnav tracking replay``: replay a recorded camera sequence through the tracker.

The sequence is an observation folder (``sequence.json`` and its frames). It is replayed at
its recorded cadence through :class:`~mri_robot_tracking.sources.ReplaySource` and the same
:class:`~mri_robot_tracking.runner.TrackingRunner` the service uses. The tracker receives
images and calibration only; no true pose is read.

Times are measured on the raw monotonic clock. Latency is from a frame's acquisition stamp
to its finished sample.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer

from mri_robot_cli.console import JsonOption, emit, handled, note
from mri_robot_core.clock import MONOTONIC_SOURCE, monotonic_ns, ns_to_s
from mri_robot_core.models import TrackingSample
from mri_robot_tracking.manifest import load_tracking_manifest
from mri_robot_tracking.runner import TrackingRunner
from mri_robot_tracking.sources import RecordedSequence, ReplaySource
from mri_robot_tracking.tracker import BoardTracker

__all__ = ["frame_rows", "interval_statistics", "tracking_app"]

tracking_app = typer.Typer(
    help="Camera tracking tools.",
    no_args_is_help=True,
    add_completion=False,
)


def frame_rows(samples: list[TrackingSample]) -> list[dict[str, Any]]:
    """Return one JSON-ready row per processed frame.

    ``latency_ms`` is from acquisition to the finished sample. ``offset_ms`` is the frame's
    acquisition time counted from the first processed frame.
    """
    if not samples:
        return []
    start_ns = samples[0].acquisition_monotonic_ns
    return [
        {
            "frame": sample.source_frame_index,
            "offset_ms": ns_to_s(sample.acquisition_monotonic_ns - start_ns) * 1e3,
            "valid": sample.valid,
            "reason": sample.validity_reason.value,
            "markers": sample.visible_marker_count,
            "reprojection_error_px": sample.reprojection_error_px,
            "phantom_position_std_m": sample.phantom_position_std_m,
            "quality": sample.quality,
            "latency_ms": (sample.processing_monotonic_ns - sample.acquisition_monotonic_ns) / 1e6,
        }
        for sample in samples
    ]


def interval_statistics(samples: list[TrackingSample]) -> dict[str, float] | None:
    """Return the spread of the time between successive processed frames, milliseconds.

    ``None`` with fewer than two frames.
    """
    stamps = np.array([sample.acquisition_monotonic_ns for sample in samples], dtype=np.float64)
    if stamps.size < 2:
        return None
    intervals_ms = np.diff(stamps) / 1e6
    return {
        "min_ms": float(intervals_ms.min()),
        "median_ms": float(np.median(intervals_ms)),
        "max_ms": float(intervals_ms.max()),
    }


def _optional(value: float | None, pattern: str) -> str:
    return "-" if value is None else format(value, pattern)


def _frame_lines(rows: list[dict[str, Any]]) -> list[str]:
    lines = ["frame  offset_ms  valid  reason                   markers  reproj_px  latency_ms"]
    for row in rows:
        frame = "-" if row["frame"] is None else str(row["frame"])
        lines.append(
            f"{frame:>5}  {row['offset_ms']:9.1f}  {'yes' if row['valid'] else 'no':<5}  "
            f"{row['reason']:<23}  {row['markers']:>7}  "
            f"{_optional(row['reprojection_error_px'], '9.3f'):>9}  {row['latency_ms']:10.2f}"
        )
    return lines


@tracking_app.command("replay")
def replay_command(
    sequence: Annotated[
        Path,
        typer.Argument(
            help="Observation folder of a recorded sequence (it holds sequence.json), for "
            "example fixtures/generated/tracking/observations/clean-static."
        ),
    ],
    manifest: Annotated[
        Path | None,
        typer.Option(
            "--manifest",
            help="Tracking manifest with the calibration and thresholds. Default: "
            "fixtures/manifests/tracking_default.json of the checkout.",
        ),
    ] = None,
    frames: Annotated[
        bool, typer.Option("--frames/--no-frames", help="Print one line per frame.")
    ] = True,
    json_mode: JsonOption = False,
) -> None:
    """Replay a recorded sequence at its recorded cadence and report what the tracker did.

    Prints the validity and latency of every frame, then the counts by rejection reason,
    the latency percentiles and the update rate. A sequence recorded with another
    calibration than the manifest's is refused.
    """
    with handled(json_mode):
        tracking = load_tracking_manifest(manifest)
        recorded = RecordedSequence(sequence, tracking.calibration)
        declared_hz = recorded.manifest.frame_rate_hz
        count = len(recorded.manifest.frames)
        note(
            json_mode,
            f"replaying {recorded.manifest.sequence_id}: {count} frames at {declared_hz:g} Hz "
            f"(about {ns_to_s(recorded.span_ns):.1f} s)",
        )
        samples: list[TrackingSample] = []
        runner = TrackingRunner(
            ReplaySource(recorded),
            BoardTracker(tracking.calibration, tracking.policy),
            samples.append,
        )
        started_ns = monotonic_ns()
        stats = runner.run()
        elapsed_s = ns_to_s(monotonic_ns() - started_ns)
        rows = frame_rows(samples)
        intervals = interval_statistics(samples)
        document = {
            "sequence_id": recorded.manifest.sequence_id,
            "camera_calibration_id": recorded.manifest.camera_calibration_id,
            "board_calibration_id": recorded.manifest.board_calibration_id,
            "frames_recorded": count,
            "declared_rate_hz": declared_hz,
            "clock": MONOTONIC_SOURCE,
            "elapsed_s": elapsed_s,
            "statistics": stats,
            "frame_interval": intervals,
            "frames": rows,
        }
        lines = _frame_lines(rows) if frames else []
        reasons = ", ".join(f"{name} {n}" for name, n in stats.rejected_by_reason.items())
        lines += [
            f"sequence:        {recorded.manifest.sequence_id}",
            f"frames:          {count} recorded, {stats.received} delivered, "
            f"{stats.processed} processed, {stats.accepted} accepted",
            f"rejected:        {reasons or 'none'}",
            f"lost:            {stats.overload_dropped} superseded before processing, "
            f"{stats.source_skipped} skipped by the source",
            f"latency:         median {_optional(stats.latency_p50_ms, '.2f')} ms, 95th "
            f"percentile {_optional(stats.latency_p95_ms, '.2f')} ms, largest "
            f"{_optional(stats.latency_max_ms, '.2f')} ms over {stats.latency_samples} frame(s) "
            "with an image",
            f"update rate:     {_optional(stats.processed_rate_hz, '.2f')} Hz processed, "
            f"{_optional(stats.accepted_rate_hz, '.2f')} Hz accepted; declared "
            f"{declared_hz:g} Hz",
        ]
        if intervals is not None:
            lines.append(
                f"frame interval:  {intervals['min_ms']:.1f} to {intervals['max_ms']:.1f} ms, "
                f"median {intervals['median_ms']:.1f} ms"
            )
        lines.append(f"elapsed:         {elapsed_s:.2f} s on {MONOTONIC_SOURCE}")
        emit(json_mode, document, lines)
