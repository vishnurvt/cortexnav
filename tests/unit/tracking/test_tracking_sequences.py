"""End-to-end accuracy on the frozen synthetic sequences, and separation from the truth."""

from __future__ import annotations

import ast
import json
import math
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

import mri_robot_tracking
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import TrackingValidity
from mri_robot_tracking.evaluation import FrameResult, evaluate_sequence, summarize
from mri_robot_tracking.manifest import SequenceSpec, TrackingManifest
from mri_robot_tracking.sources import RecordedSequence
from mri_robot_tracking.synthetic import write_sequence
from mri_robot_tracking.tracker import BoardTracker

PACKAGE = Path(mri_robot_tracking.__file__).parent
Results = Callable[[str], list[FrameResult]]


@pytest.mark.gate
def test_clean_tracking_accuracy(specs: dict[str, SequenceSpec], results: Results) -> None:
    """Median error below 2 mm and 1 degree; every missed visible frame is counted."""
    clean = [spec.id for spec in specs.values() if spec.clean]
    assert len(clean) >= 4
    rows = [row for sequence_id in clean for row in results(sequence_id) if row.declared_visible]
    summary = summarize(rows)
    print(summary.model_dump_json(indent=1))
    assert summary.declared_visible == len(rows) >= 200
    assert summary.translation_error_m is not None
    assert summary.rotation_error_rad is not None
    assert summary.translation_error_m.count == summary.accepted
    assert summary.translation_error_m.median < 0.002
    assert summary.rotation_error_rad.median < math.radians(1.0)
    # Well inside the gate, and with no visible frame lost: a regression should be noticed.
    assert summary.missed_visible == 0
    assert summary.translation_error_m.p95 < 0.0002
    assert summary.phantom_error_m.p95 < 0.0002


def test_stressed_sequences_are_measured_and_written_out(
    specs: dict[str, SequenceSpec], results: Results, tmp_path: Path
) -> None:
    summaries = {spec.id: summarize(results(spec.id)) for spec in specs.values()}
    report = tmp_path / "tracking_stress.json"
    report.write_text(json.dumps({k: s.model_dump(mode="json") for k, s in summaries.items()}))
    written = json.loads(report.read_text())
    assert len(written) >= 10
    for sequence_id, summary in summaries.items():
        print(sequence_id, summary.model_dump_json())
        assert summary.frames == summary.accepted + sum(summary.rejected_by_reason.values())
    static, noisy = summaries["clean-static"], summaries["defocus-noise"]
    blurred, stressed = summaries["motion-blur"], summaries["combined-stress"]
    for harder in (noisy, blurred, stressed):
        assert harder.translation_error_m.median > static.translation_error_m.median
    assert summaries["dropped-frames"].rejected_by_reason["dropped_frame"] >= 8
    # The uncertainty gate removes the views that cannot place the phantom, and only those.
    assert set(stressed.rejected_by_reason) == {"dropped_frame", "uncertain_pose"}
    assert stressed.missed_visible == stressed.rejected_by_reason["uncertain_pose"] < 20
    for summary in summaries.values():
        if summary.phantom_error_m is not None:
            assert summary.phantom_error_m.maximum < 0.001
    assert summaries["step-move"].rejected_by_reason == {"inconsistent_motion": 2}


@pytest.mark.failure_scenario
def test_covered_board_is_reported_and_tracking_times_out(results: Results, sequence) -> None:
    truth = sequence("occlusion").truth
    rows = results("occlusion")
    covered = [r for r, t in zip(rows, truth, strict=True) if t.visible_marker_count == 0]
    assert len(covered) >= 16
    assert not any(row.accepted for row in covered)
    assert {row.validity_reason for row in covered} == {TrackingValidity.NO_DETECTION}
    ages = [row for row in covered if row.accepted_age_ms is not None and row.accepted_age_ms > 250]
    assert ages
    assert not any(row.tracking_valid for row in ages)
    last_covered = max(row.frame_index for row in covered)
    assert rows[last_covered + 1].tracking_valid  # comes back by itself
    never = results("hidden-throughout")
    assert not any(row.accepted or row.tracking_valid for row in never)


@pytest.mark.gate
def test_board_out_of_view_times_out(results: Results) -> None:
    rows = results("sweep-out-of-view")
    out = [row for row in rows if row.true_visible_markers == 0]
    assert len(out) >= 20
    assert not any(row.accepted for row in out)
    assert not any(row.tracking_valid for row in out[6:])
    assert rows[-1].tracking_valid
    for row in rows:
        assert row.tracking_valid == (
            row.accepted_age_ms is not None and row.accepted_age_ms <= 250
        )


def test_predicted_uncertainty_is_honest(specs: dict[str, SequenceSpec], results: Results) -> None:
    """Predicted phantom position spread against the actual error, over every sequence.

    Rejected frames count too. In each bin the RMS error must not exceed the prediction by
    more than 30%, and must not be so far below it that the prediction says nothing.
    """
    pairs = []
    for sequence_id in specs:
        for row in results(sequence_id):
            error = row.phantom_error_m if row.accepted else row.rejected_phantom_error_m
            if row.phantom_position_std_m is not None and error is not None:
                pairs.append((row.phantom_position_std_m * 1e3, error * 1e3))
    data = np.array(pairs)
    predicted, actual = data.T
    assert len(data) >= 600
    for low, high in ((0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, math.inf)):
        chosen = (predicted >= low) & (predicted < high)
        sigma = np.sqrt(np.mean(predicted[chosen] ** 2))
        error = np.sqrt(np.mean(actual[chosen] ** 2))
        print(f"{low}-{high} mm: n={chosen.sum()} predicted {sigma:.3f} actual {error:.3f} mm")
        assert chosen.sum() >= 5
        assert 0.25 < error / sigma < 1.3
    assert np.mean(actual < 2 * predicted) > 0.95
    assert np.corrcoef(predicted, actual)[0, 1] > 0.7


def test_every_sequence_ends_with_consistent_validity(
    specs: dict[str, SequenceSpec], results: Results
) -> None:
    for sequence_id in specs:
        for row in results(sequence_id):
            if row.tracking_valid:
                assert row.accepted_age_ms <= 250.0


def test_evaluation_refuses_mismatched_truth(manifest: TrackingManifest, sequence) -> None:
    made = sequence("clean-static")
    tracker = BoardTracker(manifest.calibration)
    with pytest.raises(ValueError, match="one to one"):
        evaluate_sequence(made.recorded, tracker, made.truth[:-1])
    empty = summarize([])
    assert (empty.frames, empty.translation_error_m) == (0, None)


def test_filtered_poses_can_be_evaluated(manifest: TrackingManifest, sequence) -> None:
    """On a moving board the filtered pose trails, so its error against the truth is larger."""
    made = sequence("motion-blur")
    smooth = BoardTracker(manifest.calibration, manifest.policy, filter_time_constant_s=0.1)
    rows = summarize(evaluate_sequence(made.recorded, smooth, made.truth, filtered=True))
    raw_tracker = BoardTracker(manifest.calibration, manifest.policy)
    raw = summarize(evaluate_sequence(made.recorded, raw_tracker, made.truth))
    assert rows.translation_error_m.median > 5 * raw.translation_error_m.median


# --------------------------------------------------------------------------------------
# The truth stays out of the tracker's reach
# --------------------------------------------------------------------------------------


def _code_strings(tree: ast.AST) -> Iterator[str]:
    """String constants that are not docstrings."""
    docs = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            yield node.value


def test_only_the_generator_names_the_oracle_and_only_writes_it() -> None:
    trees = {p.stem: ast.parse(p.read_text(encoding="utf-8")) for p in PACKAGE.glob("*.py")}
    naming = {n for n, tree in trees.items() if any("oracle" in s for s in _code_strings(tree))}
    assert naming == {"synthetic"}
    uses = {
        ast.unparse(node)
        for node in ast.walk(trees["synthetic"])
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "oracle_file"
    }
    assert uses == {
        "paths.oracle_file.exists",
        "paths.oracle_file.parent",
        "paths.oracle_file.write_text",
    }


def test_the_tracking_path_does_not_import_the_generator() -> None:
    def imports(name: str) -> set[str]:
        tree = ast.parse((PACKAGE / f"{name}.py").read_text(encoding="utf-8"))
        prefix = "mri_robot_tracking."
        return {
            node.module.removeprefix(prefix)
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(prefix)
        }

    reached: set[str] = set()
    pending = {"detector", "tracker", "state", "runner", "sources"}
    while pending:
        name = pending.pop()
        reached.add(name)
        pending |= imports(name) - reached
    assert reached.isdisjoint({"synthetic", "evaluation", "renderer", "motion", "manifest"})


def test_tracking_opens_no_oracle_file_and_needs_none(
    manifest: TrackingManifest, specs: dict[str, SequenceSpec], renderer, tmp_path: Path
) -> None:
    spec = specs["clean-static"].updated(duration_s=0.2)
    paths = write_sequence(manifest, spec, tmp_path, renderer=renderer)
    text = (paths.observation_dir / "sequence.json").read_text()
    for word in ("T_", "visible", "seed", "motion", "matrix", "pose", "oracle"):
        assert word not in text
    opened: list[str] = []
    watching = [True]

    def hook(event: str, args: tuple) -> None:
        if watching[0] and event == "open":
            opened.append(str(args[0]))

    sys.addaudithook(hook)
    recorded = RecordedSequence(paths.observation_dir, manifest.calibration)
    tracker = BoardTracker(manifest.calibration, manifest.policy)
    from_truth_present = [
        tracker.process(f).T_camera_from_marker_board_raw for f in recorded.frames(0)
    ]
    watching[0] = False
    assert any("frame_000000.png" in name for name in opened)
    assert not any("/oracle/" in name for name in opened)
    paths.oracle_file.unlink()
    again = BoardTracker(manifest.calibration, manifest.policy)
    assert [
        again.process(f).T_camera_from_marker_board_raw for f in recorded.frames(0)
    ] == from_truth_present


def test_written_sequences_are_byte_identical_and_never_overwritten(
    manifest: TrackingManifest, specs: dict[str, SequenceSpec], renderer, tmp_path: Path
) -> None:
    spec = specs["dropped-frames"].updated(duration_s=0.5)
    trees = []
    for name in ("a", "b"):
        root = tmp_path / name
        write_sequence(manifest, spec, root, renderer=renderer)
        trees.append({p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()})
    assert trees[0] == trees[1]
    assert Path("oracle/dropped-frames/trajectory.json") in trees[0]
    assert Path("observations/dropped-frames/sequence.json") in trees[0]
    with pytest.raises(CortexNavError) as caught:
        write_sequence(manifest, spec, tmp_path / "a", renderer=renderer)
    assert caught.value.code is ErrorCode.INVALID_INPUT
