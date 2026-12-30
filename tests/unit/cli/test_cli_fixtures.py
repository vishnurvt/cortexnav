"""``cortexnav fixtures``: generation, verification, determinism and the failure paths."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mri_robot_cli.fixtures_cmd import (
    FIXTURES_MANIFEST_NAME,
    FIXTURES_MANIFEST_SCHEMA,
    IMAGES_DIRNAME,
    TRACKING_DIRNAME,
    run_fixtures,
)
from mri_robot_core.errors import CortexNavError, ErrorCode

_opened: list[str] | None = None


def _record_opens(event: str, arguments: tuple[Any, ...]) -> None:
    if _opened is not None and event == "open" and isinstance(arguments[0], (str, bytes)):
        name = arguments[0]
        _opened.append(name.decode() if isinstance(name, bytes) else name)


# An audit hook cannot be removed, so one is installed for the module and switched on only
# around the run that is observed.
sys.addaudithook(_record_opens)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree(directory: Path) -> dict[str, str]:
    """Relative path to SHA-256 of every file under ``directory``."""
    return {
        path.relative_to(directory).as_posix(): _sha256(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _manifest(data_dir: Path) -> dict[str, Any]:
    document: dict[str, Any] = json.loads(
        (data_dir / FIXTURES_MANIFEST_NAME).read_text(encoding="utf-8")
    )
    return document


def _copy(generated: Path, tmp_path: Path) -> Path:
    target = tmp_path / "data"
    shutil.copytree(generated, target)
    return target


def test_the_layout_keeps_observations_and_oracle_apart(generated: Path) -> None:
    images = generated / IMAGES_DIRNAME
    tracking = generated / TRACKING_DIRNAME
    assert sorted(path.name for path in images.iterdir()) == ["observation", "oracle"]
    assert sorted(path.name for path in tracking.iterdir()) == ["observations", "oracle"]
    assert (images / "observation" / "images" / "phantom_t1.nii.gz").is_file()
    assert (images / "observation" / "annotations" / "phantom_t1.json").is_file()
    assert (tracking / "observations" / "clean-static" / "sequence.json").is_file()
    assert len(list((tracking / "observations" / "clean-static" / "frames").iterdir())) == 10
    assert (tracking / "oracle" / "clean-static" / "trajectory.json").is_file()
    observed = [path.name for path in (images / "observation").rglob("*")]
    observed += [path.name for path in (tracking / "observations").rglob("*")]
    assert "truth.json" not in observed
    assert "trajectory.json" not in observed


def test_the_manifest_records_inputs_hashes_and_every_file_written(
    generated: Path, manifests_dir: Path
) -> None:
    manifest = _manifest(generated)
    assert manifest["schema"] == FIXTURES_MANIFEST_SCHEMA
    for name, entry in manifest["inputs"].items():
        assert entry["sha256"] == _sha256(manifests_dir / name)
    assert set(manifest["generator"]) == {"cortexnav", "numpy", "nibabel", "pydicom", "opencv"}
    records = [manifest["images"], *manifest["tracking"].values()]
    recorded = {FIXTURES_MANIFEST_NAME}
    for record in records:
        for name, entry in record["observation_files"].items():
            assert entry["sha256"] == _sha256(generated / name)
            assert entry["size_bytes"] == (generated / name).stat().st_size
            assert "/oracle/" not in f"/{name}"
        for name, entry in record["oracle_files"].items():
            assert set(entry) == {"size_bytes"}, "oracle files are recorded by size only"
            assert entry["size_bytes"] == (generated / name).stat().st_size
        recorded |= set(record["observation_files"]) | set(record["oracle_files"])
    assert recorded == set(_tree(generated))
    assert sorted(manifest["tracking"]) == ["clean-static", "hidden-throughout"]
    assert manifest["tracking"]["clean-static"]["frames"] == 10


def test_a_second_run_verifies_and_writes_nothing(
    generated: Path, manifests_dir: Path, cli: Callable[..., Any]
) -> None:
    before = {path: path.stat().st_mtime_ns for path in generated.rglob("*") if path.is_file()}
    outcome = cli("fixtures", "--data-dir", str(generated), "--manifests", str(manifests_dir))
    assert outcome.code == 0, outcome.stderr
    assert outcome.stdout.count("verified") == 3
    assert "generated " not in outcome.stdout
    after = {path: path.stat().st_mtime_ns for path in generated.rglob("*") if path.is_file()}
    assert after == before
    assert f"manifest sha256: {_sha256(generated / FIXTURES_MANIFEST_NAME)}" in outcome.stdout


def test_verification_never_opens_an_oracle_file(generated: Path, manifests_dir: Path) -> None:
    global _opened
    _opened = []
    try:
        report = run_fixtures(generated, manifests_dir)
        opened = list(_opened)
    finally:
        _opened = None
    assert {part.action for part in report.parts} == {"verified"}
    inside = [name for name in opened if name.startswith(str(generated))]
    assert any("observation" in name for name in inside), "the observed run opened no file"
    assert [name for name in inside if "/oracle/" in name.replace("\\", "/")] == []


def test_two_generations_give_identical_bytes_and_manifests(
    generated: Path, manifests_dir: Path, tmp_path: Path, cli: Callable[..., Any]
) -> None:
    again = tmp_path / "again"
    outcome = cli("fixtures", "--data-dir", str(again), "--manifests", str(manifests_dir), "--json")
    assert outcome.code == 0, outcome.stderr
    document = outcome.json()
    assert {part["action"] for part in document["parts"]} == {"generated"}
    assert document["manifest_sha256"] == _sha256(generated / FIXTURES_MANIFEST_NAME)
    assert _tree(again) == _tree(generated)


def test_parts_are_added_to_an_existing_data_directory(
    manifests_dir: Path, tmp_path: Path, cli: Callable[..., Any]
) -> None:
    data = tmp_path / "data"
    arguments = ("fixtures", "--data-dir", str(data), "--manifests", str(manifests_dir), "--json")
    first = cli(*arguments, "--no-images", "--sequence", "hidden-throughout")
    assert first.code == 0, first.stderr
    assert [(part["id"], part["action"]) for part in first.json()["parts"]] == [
        ("hidden-throughout", "generated")
    ]
    assert not (data / IMAGES_DIRNAME).exists()
    second = cli(*arguments, "--no-tracking")
    assert [(part["kind"], part["action"]) for part in second.json()["parts"]] == [
        ("images", "generated")
    ]
    third = cli(*arguments, "--sequence", "hidden-throughout")
    assert [(part["id"], part["action"]) for part in third.json()["parts"]] == [
        ("phantom-images-default", "verified"),
        ("hidden-throughout", "verified"),
    ]
    assert sorted(_manifest(data)["tracking"]) == ["hidden-throughout"]


def test_a_changed_observation_file_is_reported_and_force_repairs_it(
    generated: Path, manifests_dir: Path, tmp_path: Path, cli: Callable[..., Any]
) -> None:
    data = _copy(generated, tmp_path)
    frame = (
        data / TRACKING_DIRNAME / "observations" / "clean-static" / "frames" / "frame_000003.png"
    )
    frame.write_bytes(frame.read_bytes() + b"\0")
    arguments = ("fixtures", "--data-dir", str(data), "--manifests", str(manifests_dir))
    outcome = cli(*arguments)
    assert outcome.code == 1
    first, second = outcome.stderr.splitlines()[-2:]
    assert first.startswith("error: [ARTIFACT_CORRUPTED]")
    assert "frame_000003.png does not match its recorded SHA-256" in first
    assert "--force" in second
    repaired = cli(*arguments, "--force")
    assert repaired.code == 0, repaired.stderr
    assert _tree(data) == _tree(generated)


def test_a_missing_oracle_file_and_an_unrecorded_file_are_both_reported(
    generated: Path, manifests_dir: Path, tmp_path: Path
) -> None:
    data = _copy(generated, tmp_path)
    (data / IMAGES_DIRNAME / "oracle" / "truth.json").unlink()
    (data / IMAGES_DIRNAME / "observation" / "extra.txt").write_text("x", encoding="utf-8")
    with pytest.raises(CortexNavError) as caught:
        run_fixtures(data, manifests_dir, tracking=False)
    assert caught.value.code is ErrorCode.ARTIFACT_CORRUPTED
    problems = caught.value.details["problems"]
    assert f"{IMAGES_DIRNAME}/oracle/truth.json is missing" in problems
    assert f"{IMAGES_DIRNAME}/observation/extra.txt is not recorded in the manifest" in problems


def test_changed_input_manifests_are_refused_until_forced(
    generated: Path, manifests_dir: Path, tmp_path: Path, cli: Callable[..., Any]
) -> None:
    data = _copy(generated, tmp_path)
    changed = tmp_path / "manifests"
    shutil.copytree(manifests_dir, changed)
    images = json.loads((changed / "image_phantom_default.json").read_text(encoding="utf-8"))
    images["seed"] += 1
    (changed / "image_phantom_default.json").write_text(json.dumps(images), encoding="utf-8")
    arguments = ("fixtures", "--data-dir", str(data), "--manifests", str(changed), "--json")
    refused = cli(*arguments)
    assert refused.code == 1
    error = refused.json()["error"]
    assert error["code"] == "INVALID_STATE"
    assert error["details"]["changed"] == ["image_phantom_default.json"]
    assert "--force" in error["action"]
    forced = cli(*arguments, "--force", "--no-tracking")
    assert forced.code == 0
    regenerated = _tree(data)
    volume = f"{IMAGES_DIRNAME}/observation/images/phantom_t1.nii.gz"
    assert regenerated[volume] != _tree(generated)[volume]
    assert not (data / TRACKING_DIRNAME).exists(), "force removes every recorded part"


def test_a_folder_with_other_content_is_refused_and_left_alone(
    manifests_dir: Path, tmp_path: Path, cli: Callable[..., Any]
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "notes.txt").write_text("keep me", encoding="utf-8")
    outcome = cli("fixtures", "--data-dir", str(data), "--manifests", str(manifests_dir))
    assert outcome.code == 1
    assert outcome.stderr.startswith("error: [INVALID_INPUT]")
    assert [path.name for path in data.iterdir()] == ["notes.txt"]
    forced = cli("fixtures", "--data-dir", str(data), "--manifests", str(manifests_dir), "--force")
    assert forced.code == 1
    assert (data / "notes.txt").read_text(encoding="utf-8") == "keep me"


def test_force_refuses_foreign_content_before_it_removes_anything(
    generated: Path, manifests_dir: Path, tmp_path: Path, cli: Callable[..., Any]
) -> None:
    data = _copy(generated, tmp_path)
    (data / "notes.txt").write_text("keep me", encoding="utf-8")
    before = _tree(data)
    outcome = cli("fixtures", "--data-dir", str(data), "--manifests", str(manifests_dir), "--force")
    assert outcome.code == 1
    assert "error: [INVALID_INPUT]" in outcome.stderr
    assert "notes.txt" in outcome.stderr
    assert _tree(data) == before, "a refused run removes nothing"


def test_force_clears_the_staging_folder_of_an_interrupted_run(
    generated: Path, manifests_dir: Path, tmp_path: Path, cli: Callable[..., Any]
) -> None:
    data = _copy(generated, tmp_path)
    leftover = data / TRACKING_DIRNAME / ".partial-12345" / "observations" / "clean-static"
    leftover.mkdir(parents=True)
    (leftover / "sequence.json").write_text("{}", encoding="utf-8")
    arguments = ("fixtures", "--data-dir", str(data), "--manifests", str(manifests_dir))
    # A plain run verifies the recorded fixtures and leaves the leftover alone.
    assert cli(*arguments).code == 0
    assert leftover.is_dir()
    forced = cli(*arguments, "--force")
    assert forced.code == 0, forced.stderr
    assert not (data / TRACKING_DIRNAME / ".partial-12345").exists()
    assert _tree(data) == _tree(generated)


def test_an_unknown_sequence_names_the_known_ones(
    manifests_dir: Path, tmp_path: Path, cli: Callable[..., Any]
) -> None:
    outcome = cli(
        "fixtures",
        "--data-dir",
        str(tmp_path / "data"),
        "--manifests",
        str(manifests_dir),
        "--sequence",
        "no-such-sequence",
    )
    assert outcome.code == 1
    assert "error: [NOT_FOUND]" in outcome.stderr
    assert "clean-static, hidden-throughout" in outcome.stderr
    assert not (tmp_path / "data").exists()


def test_a_missing_input_manifest_is_named(tmp_path: Path, cli: Callable[..., Any]) -> None:
    empty = tmp_path / "manifests"
    empty.mkdir()
    outcome = cli("fixtures", "--data-dir", str(tmp_path / "data"), "--manifests", str(empty))
    assert outcome.code == 1
    assert "error: [NOT_FOUND]" in outcome.stderr
    assert "phantom_default.json" in outcome.stderr
    assert "--manifests" in outcome.stderr


def test_an_unreadable_fixtures_manifest_is_reported(
    manifests_dir: Path, tmp_path: Path, cli: Callable[..., Any]
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / FIXTURES_MANIFEST_NAME).write_text("{ not json", encoding="utf-8")
    outcome = cli("fixtures", "--data-dir", str(data), "--manifests", str(manifests_dir))
    assert outcome.code == 1
    assert "error: [ARTIFACT_CORRUPTED]" in outcome.stderr
