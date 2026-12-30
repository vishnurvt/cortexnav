"""Fixtures that start the real 3D Slicer through ``scripts/slicer_run_script.sh``."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts" / "slicer_run_script.sh"
HARNESS = Path(__file__).resolve().parent / "harness"
sys.path.insert(0, str(HARNESS))  # for loopback_server


@dataclass(frozen=True)
class SlicerRun:
    """The outcome of one run: the runner's exit status, its own output, and Slicer's log."""

    status: int
    output: str
    log: str


@pytest.fixture(scope="session")
def slicer_binary() -> Path:
    """The Slicer executable. Its absence fails the tests; it never skips them."""
    command = f'. "{ROOT}/scripts/slicer_env.sh" && slicer_resolve && printf %s "$SLICER_BIN"'
    found = subprocess.run(["bash", "-c", command], capture_output=True, text=True, check=False)
    if found.returncode != 0:
        pytest.fail(found.stderr.strip() or "blocked: Slicer not found", pytrace=False)
    return Path(found.stdout)


@pytest.fixture(scope="session")
def run_slicer(
    slicer_binary: Path, tmp_path_factory: pytest.TempPathFactory
) -> Callable[..., SlicerRun]:
    """Run a harness script inside Slicer under Xvfb and return what happened."""

    def run(
        script: str | Path,
        *args: str | Path,
        timeout_s: int = 120,
        module_paths: Sequence[Path] = (),
        environment: dict[str, str] | None = None,
    ) -> SlicerRun:
        path = Path(script) if Path(script).is_absolute() else HARNESS / "scripts" / script
        log = tmp_path_factory.mktemp("slicer-log") / "slicer.log"
        command: list[str] = ["bash", str(RUNNER), str(path), "--log", str(log)]
        command += ["--timeout", str(timeout_s)]
        for module_path in module_paths:
            command += ["--module-path", str(module_path)]
        command += ["--", *map(str, args)]
        done = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "SLICER_BIN": str(slicer_binary), **(environment or {})},
        )
        text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        return SlicerRun(done.returncode, done.stdout + done.stderr, text)

    return run
