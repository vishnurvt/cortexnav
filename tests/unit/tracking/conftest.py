"""Shared fixtures for the tracking tests.

Sequences are rendered once per session, on first use. The oracle reader lives here and not
in the package: only tests and benchmarks may read true poses.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from mri_robot_core.models import TrackingSample, TrackingValidity
from mri_robot_tracking.evaluation import FrameResult, PoseTruth, evaluate_sequence
from mri_robot_tracking.manifest import (
    SequenceSpec,
    TrackingManifest,
    load_sequence_specs,
    load_tracking_manifest,
)
from mri_robot_tracking.renderer import BoardRenderer
from mri_robot_tracking.sources import RecordedSequence
from mri_robot_tracking.synthetic import SequencePaths, make_renderer, write_sequence
from mri_robot_tracking.tracker import BoardTracker


def read_oracle(path: Path) -> list[PoseTruth]:
    """Read an oracle trajectory. For evaluation only."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [PoseTruth.model_validate(record) for record in data["frames"]]


@dataclass(frozen=True)
class GeneratedSequence:
    spec: SequenceSpec
    paths: SequencePaths
    recorded: RecordedSequence
    truth: list[PoseTruth]


@pytest.fixture(scope="session")
def manifest() -> TrackingManifest:
    return load_tracking_manifest()


@pytest.fixture(scope="session")
def specs() -> dict[str, SequenceSpec]:
    return load_sequence_specs()


@pytest.fixture(scope="session")
def renderer(manifest: TrackingManifest) -> BoardRenderer:
    return make_renderer(manifest)


@pytest.fixture(scope="session")
def sequence(
    manifest: TrackingManifest,
    specs: dict[str, SequenceSpec],
    renderer: BoardRenderer,
    tmp_path_factory: pytest.TempPathFactory,
) -> Callable[[str], GeneratedSequence]:
    """Return a cached generator of the library's sequences, by id."""
    root = tmp_path_factory.mktemp("sequences")
    cache: dict[str, GeneratedSequence] = {}

    def get(sequence_id: str) -> GeneratedSequence:
        if sequence_id not in cache:
            spec = specs[sequence_id]
            paths = write_sequence(manifest, spec, root, renderer=renderer)
            cache[sequence_id] = GeneratedSequence(
                spec,
                paths,
                RecordedSequence(paths.observation_dir, manifest.calibration),
                read_oracle(paths.oracle_file),
            )
        return cache[sequence_id]

    return get


@pytest.fixture(scope="session")
def results(
    manifest: TrackingManifest, sequence: Callable[[str], GeneratedSequence]
) -> Callable[[str], list[FrameResult]]:
    """Return cached per-frame results of a sequence with the frozen thresholds."""
    cache: dict[str, list[FrameResult]] = {}

    def get(sequence_id: str) -> list[FrameResult]:
        if sequence_id not in cache:
            made = sequence(sequence_id)
            tracker = BoardTracker(manifest.calibration, manifest.policy)
            cache[sequence_id] = evaluate_sequence(made.recorded, tracker, made.truth)
        return cache[sequence_id]

    return get


@pytest.fixture
def make_sample(manifest: TrackingManifest) -> Callable[..., TrackingSample]:
    """Return a factory for samples with a chosen acquisition time and outcome."""
    counter = iter(range(10_000))

    def factory(
        acquired_ns: int,
        reason: TrackingValidity = TrackingValidity.VALID,
        *,
        processed_ns: int | None = None,
        pose: np.ndarray | None = None,
        detail: str = "",
    ) -> TrackingSample:
        valid = reason is TrackingValidity.VALID
        if pose is None and valid:
            pose = np.eye(4)
            pose[:3, 3] = (0.03, -0.02, 0.7)
        stamp = "2026-03-01T12:00:00.250000Z"
        return TrackingSample(
            sequence=next(counter),
            acquisition_utc=stamp,
            acquisition_monotonic_ns=acquired_ns,
            processing_utc=stamp,
            processing_monotonic_ns=acquired_ns if processed_ns is None else processed_ns,
            camera_calibration_id=manifest.calibration.camera.id,
            board_calibration_id=manifest.calibration.board.id,
            T_camera_from_marker_board_raw=None if pose is None else pose.tolist(),
            valid=valid,
            validity_reason=reason,
            validity_detail=detail,
            quality=0.8 if valid else 0.0,
            reprojection_error_px=0.1 if valid else None,
            visible_marker_count=20 if valid else 0,
        )

    return factory
