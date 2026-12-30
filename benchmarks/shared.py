"""Fixtures that several suites use, rendered once into the work directory."""

from __future__ import annotations

from pathlib import Path
from typing import Final

from benchmarks.context import SuiteContext
from mri_robot_core.phantom import generate_phantom_dataset
from mri_robot_tracking.manifest import (
    TrackingManifest,
    load_sequence_specs,
    load_tracking_manifest,
)
from mri_robot_tracking.synthetic import SequencePaths, make_renderer, write_sequence

__all__ = ["phantom_dataset", "tracking_manifest", "tracking_sequence"]

_PHANTOM_DIR: Final = "phantom_dataset"
_TRACKING_DIR: Final = "tracking_sequences"


def phantom_dataset(context: SuiteContext) -> Path:
    """Root of the default phantom data set, generated on first use.

    The directory holds ``observation/`` (what an importer may read) and ``oracle/`` (the
    truth). Only the benchmarks open the second.
    """
    root = context.work_dir / _PHANTOM_DIR
    if not (root / "oracle" / "truth.json").is_file():
        generate_phantom_dataset(root, overwrite=root.exists())
    return root


def tracking_sequence(
    context: SuiteContext, manifest: TrackingManifest, sequence_id: str
) -> SequencePaths:
    """Observation directory and oracle file of a declared sequence, rendered on first use."""
    root = context.work_dir / _TRACKING_DIR
    paths = SequencePaths(
        observation_dir=root / "observations" / sequence_id,
        oracle_file=root / "oracle" / sequence_id / "trajectory.json",
    )
    if paths.oracle_file.is_file() and (paths.observation_dir / "sequence.json").is_file():
        return paths
    return write_sequence(
        manifest, load_sequence_specs()[sequence_id], root, renderer=make_renderer(manifest)
    )


def tracking_manifest() -> TrackingManifest:
    """The declared tracking manifest: calibration, policy, cadence and age limit."""
    return load_tracking_manifest()
