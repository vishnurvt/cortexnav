"""Shared fixtures for the command line tests.

The commands run on real inputs. A reduced copy of the repository's fixture manifests (the
same phantom, poses and seeds on coarser grids, and two short camera sequences) is rendered
once per test session through the ``fixtures`` command's own code, and the tests that only
read it share that copy.

Two ways of running a command are provided: ``cli`` runs it in this process through the
command line library's test runner, and ``installed`` runs the installed ``cortexnav``
entry point as a separate process.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from mri_robot_cli.fixtures_cmd import INPUT_MANIFESTS, run_fixtures
from mri_robot_cli.main import app

REPOSITORY = Path(__file__).resolve().parents[3]
ENTRY_POINT = Path(sys.executable).parent / "cortexnav"

SHORT_SEQUENCES = {"clean-static": 0.5, "hidden-throughout": 0.25}
"""Sequence id to its shortened duration in seconds (20 Hz: 10 and 5 frames)."""


@dataclass(frozen=True)
class Outcome:
    """What one command run produced."""

    code: int
    stdout: str
    stderr: str

    def json(self) -> Any:
        """Standard output parsed as the single JSON document a ``--json`` run prints."""
        return json.loads(self.stdout)


def write_reduced_manifests(directory: Path) -> Path:
    """Write the reduced fixture manifests into ``directory`` and return it.

    The phantom design and the tracking manifest are the repository's own files. The image
    set keeps its poses, seed and field of view on grids of about 4 mm, and the sequence
    library keeps two sequences, shortened.
    """
    source = REPOSITORY / "fixtures" / "manifests"
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("phantom_default.json", "tracking_default.json"):
        shutil.copyfile(source / name, directory / name)
    images = json.loads((source / "image_phantom_default.json").read_text(encoding="utf-8"))
    images["supersampling"] = 2
    images["fixed"].update(shape_ijk=[44, 52, 46], spacing_m=[0.0040, 0.0040, 0.0042])
    images["moving"].update(shape_ijk=[50, 48, 40], spacing_m=[0.0041, 0.0040, 0.0045])
    (directory / "image_phantom_default.json").write_text(
        json.dumps(images, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    library = json.loads((source / "tracking_sequences.json").read_text(encoding="utf-8"))
    library["sequences"] = [
        {**entry, "duration_s": SHORT_SEQUENCES[entry["id"]]}
        for entry in library["sequences"]
        if entry["id"] in SHORT_SEQUENCES
    ]
    (directory / "tracking_sequences.json").write_text(
        json.dumps(library, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    assert sorted(path.name for path in directory.iterdir()) == sorted(INPUT_MANIFESTS)
    return directory


@pytest.fixture(scope="session")
def manifests_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The reduced fixture manifests. Read-only: tests that change them make a copy."""
    return write_reduced_manifests(tmp_path_factory.mktemp("cli-manifests"))


@pytest.fixture(scope="session")
def generated(tmp_path_factory: pytest.TempPathFactory, manifests_dir: Path) -> Path:
    """A data directory with the reduced fixtures rendered. Read-only."""
    data_dir = tmp_path_factory.mktemp("cli-fixtures") / "generated"
    run_fixtures(data_dir, manifests_dir)
    return data_dir


@pytest.fixture(scope="session")
def observation(generated: Path) -> Path:
    """The observation folder of the rendered image set: what a user would be handed."""
    return generated / "phantom_default" / "observation"


@pytest.fixture
def cli() -> Callable[..., Outcome]:
    """Run a command in this process: ``cli("import", str(path), "--json")``."""
    runner = CliRunner()

    def run(*arguments: str) -> Outcome:
        result = runner.invoke(app, list(arguments))
        return Outcome(result.exit_code, result.stdout, result.stderr)

    return run


@pytest.fixture
def installed() -> Callable[..., Outcome]:
    """Run the installed ``cortexnav`` entry point as its own process.

    Keyword arguments: ``cwd`` (default: the repository root), ``env`` (variables written
    over the current environment) and ``timeout_s``.
    """
    assert ENTRY_POINT.is_file(), f"the entry point {ENTRY_POINT} is not installed"

    def run(
        *arguments: str,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float = 240.0,
    ) -> Outcome:
        done = subprocess.run(
            [str(ENTRY_POINT), *arguments],
            cwd=REPOSITORY if cwd is None else cwd,
            env={**os.environ, **(env or {})},
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return Outcome(done.returncode, done.stdout, done.stderr)

    return run
