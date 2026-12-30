"""The environment manifest: what it records, what it leaves out and how unknowns are kept."""

from __future__ import annotations

import getpass
import json
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.reporting import (
    collect_environment_manifest,
    read_environment_manifest,
    write_environment_manifest,
)


def leaves(value: object, path: str = "") -> list[tuple[str, object]]:
    if isinstance(value, dict):
        return [item for key, child in value.items() for item in leaves(child, f"{path}.{key}")]
    if isinstance(value, list):
        return [
            item for index, child in enumerate(value) for item in leaves(child, f"{path}.{index}")
        ]
    return [(path.lstrip("."), value)]


def test_the_manifest_has_every_required_part(tmp_path: Path) -> None:
    manifest = collect_environment_manifest(
        tmp_path, test_configuration={"mode": "quick", "seeds": [101, 102]}
    )

    assert manifest["schema"] == "cortexnav.environment_manifest"
    for part in (
        "os",
        "cpu",
        "memory",
        "gpu",
        "python",
        "ros",
        "slicer",
        "source",
        "clock",
        "test_configuration",
        "unknown",
        "collected_utc",
    ):
        assert part in manifest, part
    assert manifest["python"]["version"] == platform.python_version()
    assert manifest["os"]["system"] == platform.system()
    assert manifest["cpu"]["logical_threads"] == os.cpu_count()
    assert manifest["memory"]["total_bytes"] > 0
    assert manifest["test_configuration"] == {"mode": "quick", "seeds": [101, 102]}
    assert manifest["collected_utc"].endswith("Z")
    assert manifest["clock"]["monotonic_source"]
    json.dumps(manifest, allow_nan=False)


def test_library_versions_come_from_the_installed_packages(tmp_path: Path) -> None:
    import numpy
    import SimpleITK

    manifest = collect_environment_manifest(
        tmp_path, packages=("numpy", "SimpleITK", "no-such-dist")
    )

    packages = manifest["python"]["packages"]
    assert packages["numpy"] == numpy.__version__
    assert packages["SimpleITK"] is not None
    assert SimpleITK.Version_VersionString().startswith(packages["SimpleITK"][:3])
    assert packages["no-such-dist"] is None
    assert "python.packages.no-such-dist" in manifest["unknown"]


def test_every_unknown_value_has_a_reason_and_no_value_is_silently_empty(tmp_path: Path) -> None:
    manifest = collect_environment_manifest(tmp_path)

    unknown = manifest["unknown"]
    # A directory that is not a Git work tree and names no Slicer binary.
    assert manifest["source"]["commit"] is None
    assert "source.commit" in unknown
    assert all(isinstance(reason, str) and reason for reason in unknown.values())
    for path, value in leaves({key: manifest[key] for key in manifest if key != "unknown"}):
        if value is None and not path.endswith(
            ("changed_paths", "version_source", "binary_configured_by")
        ):
            assert path in unknown, path


def test_without_a_repository_the_source_is_unknown_with_that_reason() -> None:
    manifest = collect_environment_manifest()

    assert manifest["source"] == {"commit": None, "dirty": None, "changed_paths": None}
    assert manifest["unknown"]["source.commit"] == "no repository path was given"


def test_commit_and_dirty_state_are_read_from_the_work_tree(tmp_path: Path) -> None:
    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *arguments],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "--quiet")
    (tmp_path / "tracked.txt").write_text("one\n", encoding="utf-8")
    git("add", "tracked.txt")
    git("commit", "--quiet", "-m", "first")
    commit = git("rev-parse", "HEAD")

    clean = collect_environment_manifest(tmp_path)
    (tmp_path / "tracked.txt").write_text("two\n", encoding="utf-8")
    dirty = collect_environment_manifest(tmp_path)

    assert clean["source"] == {"commit": commit, "dirty": False, "changed_paths": 0}
    assert dirty["source"] == {"commit": commit, "dirty": True, "changed_paths": 1}


def test_a_slicer_binary_that_does_not_exist_is_recorded_as_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SLICER_BIN", raising=False)
    env_file = tmp_path / "settings.env"
    env_file.write_text(
        f'# comment\nSLICER_BIN="{tmp_path / "Slicer-9.9.9" / "Slicer"}"\n', encoding="utf-8"
    )

    manifest = collect_environment_manifest(tmp_path, env_file=env_file)

    assert manifest["slicer"]["version"] is None
    assert manifest["slicer"]["binary_configured_by"] == ".env.local"
    assert "does not exist" in manifest["unknown"]["slicer.version"]


def test_the_slicer_version_is_read_from_the_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = tmp_path / "Slicer"
    binary.write_text(f"#!{sys.executable}\nprint('Slicer 5.8.1')\n", encoding="utf-8")
    binary.chmod(0o755)
    monkeypatch.setenv("SLICER_BIN", str(binary))

    manifest = collect_environment_manifest(tmp_path)

    assert manifest["slicer"] == {
        "version": "5.8.1",
        "version_source": "Slicer --version",
        "binary_configured_by": "SLICER_BIN",
    }
    assert "slicer.version" not in manifest["unknown"]


def test_the_manifest_names_no_host_user_or_home_directory(tmp_path: Path) -> None:
    text = json.dumps(collect_environment_manifest(tmp_path))

    for private in (socket.gethostname(), getpass.getuser(), str(Path.home()), str(tmp_path)):
        assert private not in text, private


def test_the_manifest_round_trips_through_its_file(tmp_path: Path) -> None:
    manifest = collect_environment_manifest(tmp_path, test_configuration={"mode": "full"})

    path = write_environment_manifest(tmp_path / "out" / "environment_manifest.json", manifest)

    assert read_environment_manifest(path) == manifest
    assert [item.name for item in path.parent.iterdir()] == ["environment_manifest.json"]


def test_a_missing_or_damaged_manifest_is_a_structured_error(tmp_path: Path) -> None:
    with pytest.raises(CortexNavError) as missing:
        read_environment_manifest(tmp_path / "environment_manifest.json")
    assert missing.value.code is ErrorCode.ARTIFACT_MISSING

    for text in ("not json", "[1, 2]", '{"schema": "something-else"}'):
        path = tmp_path / "environment_manifest.json"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(CortexNavError) as damaged:
            read_environment_manifest(path)
        assert damaged.value.code is ErrorCode.ARTIFACT_CORRUPTED
