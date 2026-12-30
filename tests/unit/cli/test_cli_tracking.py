"""``cortexnav tracking replay`` on real recorded sequences."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mri_robot_cli.fixtures_cmd import TRACKING_DIRNAME


def _sequence(generated: Path, name: str) -> Path:
    return generated / TRACKING_DIRNAME / "observations" / name


def test_a_clean_sequence_is_replayed_at_its_recorded_cadence(
    generated: Path, manifests_dir: Path, cli: Callable[..., Any]
) -> None:
    outcome = cli(
        "tracking", "replay", str(_sequence(generated, "clean-static")),
        "--manifest", str(manifests_dir / "tracking_default.json"), "--json",
    )  # fmt: skip
    assert outcome.code == 0, outcome.stderr
    document = outcome.json()
    statistics = document["statistics"]
    assert document["sequence_id"] == "clean-static"
    assert document["frames_recorded"] == 10
    assert document["declared_rate_hz"] == 20.0
    assert statistics["received"] + statistics["source_skipped"] == 10
    assert statistics["processed"] == len(document["frames"])
    assert statistics["accepted"] == statistics["processed"] >= 8
    assert statistics["rejected_by_reason"] == {}
    # Ten frames at 20 Hz span 450 ms; the replay keeps that cadence on the raw clock.
    assert 0.44 <= document["elapsed_s"] < 1.5
    assert document["frame_interval"]["median_ms"] == pytest.approx(50.0, abs=1.0)
    assert statistics["processed_rate_hz"] == pytest.approx(20.0, rel=0.05)
    for row in document["frames"]:
        assert row["valid"] is True
        assert row["reason"] == "valid"
        assert row["markers"] >= 4
        assert 0.0 < row["latency_ms"] < 1000.0
        assert row["reprojection_error_px"] < 2.0
    assert statistics["latency_p50_ms"] <= statistics["latency_p95_ms"]
    assert statistics["latency_p95_ms"] <= statistics["latency_max_ms"]


def test_a_sequence_without_the_board_reports_every_frame_as_not_valid(
    generated: Path, manifests_dir: Path, cli: Callable[..., Any]
) -> None:
    outcome = cli(
        "tracking", "replay", str(_sequence(generated, "hidden-throughout")),
        "--manifest", str(manifests_dir / "tracking_default.json"),
    )  # fmt: skip
    assert outcome.code == 0, outcome.stderr
    rows = [line.split() for line in outcome.stdout.splitlines()[1:] if line[:6].strip().isdigit()]
    assert len(rows) >= 4
    assert {row[2] for row in rows} == {"no"}
    assert "0 accepted" in outcome.stdout
    assert "rejected:        " in outcome.stdout
    assert "rejected:        none" not in outcome.stdout
    assert "replaying hidden-throughout: 5 frames at 20 Hz" in outcome.stderr


def test_no_frames_prints_the_statistics_only(
    generated: Path, manifests_dir: Path, cli: Callable[..., Any]
) -> None:
    outcome = cli(
        "tracking", "replay", str(_sequence(generated, "hidden-throughout")),
        "--manifest", str(manifests_dir / "tracking_default.json"), "--no-frames",
    )  # fmt: skip
    assert outcome.code == 0, outcome.stderr
    assert outcome.stdout.startswith("sequence:        hidden-throughout")
    assert "update rate:" in outcome.stdout
    assert "latency:" in outcome.stdout


def test_a_folder_that_is_not_a_sequence_fails(
    manifests_dir: Path, tmp_path: Path, cli: Callable[..., Any]
) -> None:
    outcome = cli(
        "tracking", "replay", str(tmp_path),
        "--manifest", str(manifests_dir / "tracking_default.json"),
    )  # fmt: skip
    assert outcome.code == 1
    assert outcome.stdout == ""
    first, second = outcome.stderr.splitlines()
    assert first.startswith("error: [")
    assert "INTERNAL" not in first
    assert second.startswith("action: ")


def test_a_sequence_recorded_with_another_calibration_is_refused(
    generated: Path, manifests_dir: Path, tmp_path: Path, cli: Callable[..., Any]
) -> None:
    copy = tmp_path / "clean-static"
    shutil.copytree(_sequence(generated, "clean-static"), copy)
    described = json.loads((copy / "sequence.json").read_text(encoding="utf-8"))
    described["calibration_sha256"] = "0" * 64
    (copy / "sequence.json").write_text(json.dumps(described), encoding="utf-8")
    outcome = cli(
        "tracking", "replay", str(copy),
        "--manifest", str(manifests_dir / "tracking_default.json"), "--json",
    )  # fmt: skip
    assert outcome.code == 1
    error = outcome.json()["error"]
    assert error["code"] == "CALIBRATION_INVALID"
    assert error["affected"] == "sequence:clean-static"
    assert error["action"]


def test_a_missing_frame_image_stops_the_replay_with_an_error(
    generated: Path, manifests_dir: Path, tmp_path: Path, cli: Callable[..., Any]
) -> None:
    copy = tmp_path / "clean-static"
    shutil.copytree(_sequence(generated, "clean-static"), copy)
    (copy / "frames" / "frame_000004.png").unlink()
    outcome = cli(
        "tracking", "replay", str(copy),
        "--manifest", str(manifests_dir / "tracking_default.json"),
    )  # fmt: skip
    assert outcome.code == 1
    assert "error: [ARTIFACT_MISSING] Frame image frames/frame_000004.png is missing." in (
        outcome.stderr
    )
