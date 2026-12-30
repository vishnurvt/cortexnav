"""Every command once as a real process of the installed ``cortexnav`` entry point.

``serve``, ``benchmark``, ``report`` and ``doctor`` have their process tests beside their
other tests; the remaining commands are here.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest


def test_the_entry_point_prints_help_and_version(installed: Callable[..., Any]) -> None:
    usage = installed("--help")
    assert usage.code == 0
    assert "Usage: cortexnav [OPTIONS] COMMAND [ARGS]..." in usage.stdout
    version = installed("--version")
    assert version.code == 0
    assert version.stdout.startswith("cortexnav ")


def test_a_wrong_command_line_exits_with_two(installed: Callable[..., Any]) -> None:
    outcome = installed("import")
    assert outcome.code == 2
    assert "Missing argument" in outcome.stderr


def test_fixtures_as_a_process_generates_then_verifies(
    manifests_dir: Path, tmp_path: Path, installed: Callable[..., Any]
) -> None:
    data = tmp_path / "data"
    arguments = (
        "fixtures", "--data-dir", str(data), "--manifests", str(manifests_dir),
        "--no-images", "--sequence", "hidden-throughout", "--json",
    )  # fmt: skip
    first = installed(*arguments, cwd=tmp_path)
    assert first.code == 0, first.stderr
    assert first.stderr == "", "JSON mode prints no progress"
    second = installed(*arguments, cwd=tmp_path)
    assert second.code == 0, second.stderr
    assert [part["action"] for part in first.json()["parts"]] == ["generated"]
    assert [part["action"] for part in second.json()["parts"]] == ["verified"]
    assert first.json()["manifest_sha256"] == second.json()["manifest_sha256"]


def test_fixtures_default_to_the_checkout_manifests_and_the_generated_folder(
    installed: Callable[..., Any],
) -> None:
    outcome = installed("fixtures", "--help")
    assert outcome.code == 0
    assert "fixtures/generated" in " ".join(outcome.stdout.split())


def test_import_as_a_process(
    observation: Path, tmp_path: Path, installed: Callable[..., Any]
) -> None:
    done = installed("import", str(observation / "images" / "phantom_t1.nii.gz"), "--json")
    assert done.code == 0, done.stderr
    assert done.json()["shape_ijk"] == [44, 52, 46]
    failed = installed("import", str(tmp_path / "absent.nii.gz"))
    assert failed.code == 1
    assert failed.stderr.startswith("error: [NOT_FOUND]")


def test_fetch_sample_as_a_process_fails_offline(
    tmp_path: Path, installed: Callable[..., Any]
) -> None:
    outcome = installed("fetch-sample", "--offline", "--cache-dir", str(tmp_path))
    assert outcome.code == 1
    assert outcome.stderr.startswith("error: [SAMPLE_UNAVAILABLE]")


def test_register_points_as_a_process(
    observation: Path, manifests_dir: Path, tmp_path: Path, installed: Callable[..., Any]
) -> None:
    out = tmp_path / "points"
    outcome = installed(
        "register", "points", str(observation / "annotations" / "phantom_t2.json"),
        str(manifests_dir / "phantom_default.json"), "--out", str(out), "--json",
    )  # fmt: skip
    assert outcome.code == 0, outcome.stderr
    document = outcome.json()
    assert document["valid"] is True
    transform = json.loads((out / "T_phantom_from_image.json").read_text(encoding="utf-8"))
    assert transform["parent_frame"] == "phantom"
    assert transform["child_frame"] == "image_moving:phantom_t2"


@pytest.mark.slow
def test_register_images_as_a_process(
    observation: Path, tmp_path: Path, installed: Callable[..., Any]
) -> None:
    out = tmp_path / "images"
    outcome = installed(
        "register", "images", str(observation / "images" / "phantom_t1.nii.gz"),
        str(observation / "images" / "phantom_t2.nii.gz"), "--out", str(out), "--no-overlays",
    )  # fmt: skip
    assert outcome.code == 0, outcome.stderr
    assert "status:      valid" in outcome.stdout
    assert "optimising level 1 of 3" in outcome.stderr
    assert (out / "result.json").is_file()
    assert not (out / "overlay_checkerboard.png").exists()


def test_tracking_replay_as_a_process(
    generated: Path, manifests_dir: Path, installed: Callable[..., Any]
) -> None:
    outcome = installed(
        "tracking", "replay", str(generated / "tracking" / "observations" / "clean-static"),
        "--manifest", str(manifests_dir / "tracking_default.json"), "--no-frames",
    )  # fmt: skip
    assert outcome.code == 0, outcome.stderr
    assert "frames:          10 recorded" in outcome.stdout
    assert "declared 20 Hz" in outcome.stdout


def test_serve_check_as_a_process(tmp_path: Path, installed: Callable[..., Any]) -> None:
    outcome = installed("serve", "--check", "--home", str(tmp_path / "home"), "--json")
    assert outcome.code == 0, outcome.stderr
    assert outcome.json()["host"] == "127.0.0.1"
