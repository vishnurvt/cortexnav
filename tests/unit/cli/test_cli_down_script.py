"""``scripts/down.sh`` against a private state directory.

Every run here sets ``CORTEXNAV_HOME`` to a folder in ``tmp_path``, so the script sees only
what these tests recorded there: no robot stack, no Slicer, and a service that the test
started itself. Nothing outside that folder is looked at or signalled.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from mri_robot_core.clock import monotonic_ns

REPOSITORY = Path(__file__).resolve().parents[3]
DOWN = REPOSITORY / "scripts" / "down.sh"
ENTRY_POINT = Path(sys.executable).parent / "cortexnav"


def _down(home: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(DOWN)],
        cwd=home,
        env={**os.environ, "CORTEXNAV_HOME": str(home)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def _wait_for_file(path: Path, process: subprocess.Popen[str], timeout_s: float) -> None:
    deadline = monotonic_ns() + int(timeout_s * 1e9)
    while not path.is_file():
        assert process.poll() is None, "the process exited before it wrote its record"
        assert monotonic_ns() < deadline, f"timed out waiting for {path.name}"
        time.sleep(0.05)


@pytest.fixture
def home(tmp_path: Path) -> Path:
    state = tmp_path / "state"
    state.mkdir()
    return state


@pytest.fixture
def sleeper() -> Iterator[subprocess.Popen[str]]:
    """A process that is not the service."""
    process = subprocess.Popen(["sleep", "120"], text=True)
    try:
        yield process
    finally:
        process.kill()
        process.wait(timeout=30)


def test_with_nothing_recorded_nothing_is_stopped(home: Path) -> None:
    done = _down(home)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "no robot stack is recorded as running" in done.stdout
    assert "Slicer was not running" in done.stdout
    assert "no service is recorded as running" in done.stdout
    assert "nothing this project started is left running" in done.stdout


def test_the_recorded_service_is_stopped_cleanly(home: Path, tmp_path: Path) -> None:
    environment = {key: value for key, value in os.environ.items() if key != "CORTEXNAV_PORT"}
    service = subprocess.Popen(
        [str(ENTRY_POINT), "serve", "--home", str(home), "--port", "0"],
        cwd=tmp_path,
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        _wait_for_file(home / "service.json", service, 60.0)
        recorded = json.loads((home / "service.json").read_text(encoding="utf-8"))
        assert recorded["pid"] == service.pid
        done = _down(home)
        assert done.returncode == 0, done.stdout + done.stderr
        assert f"stopping the service (process {service.pid})" in done.stdout
        assert "the service has stopped" in done.stdout
        assert service.wait(timeout=30) == 0, "SIGTERM is a clean stop for the service"
        assert not (home / "service.json").exists()
    finally:
        if service.poll() is None:
            service.kill()
            service.wait(timeout=30)


def test_a_record_that_names_another_program_is_left_alone(
    home: Path, sleeper: subprocess.Popen[str]
) -> None:
    (home / "service.json").write_text(
        json.dumps({"pid": sleeper.pid, "host": "127.0.0.1", "port": 8765}), encoding="utf-8"
    )
    done = _down(home)
    assert done.returncode == 0, done.stdout + done.stderr
    assert f"process {sleeper.pid} is not the CortexNav service; leaving it alone" in done.stderr
    assert sleeper.poll() is None, "a process that is not the service must not be signalled"


def test_a_record_of_a_process_that_is_gone_is_reported(home: Path) -> None:
    finished = subprocess.Popen(["true"], text=True)
    finished.wait(timeout=30)
    (home / "service.json").write_text(json.dumps({"pid": finished.pid}), encoding="utf-8")
    done = _down(home)
    assert done.returncode == 0, done.stdout + done.stderr
    assert f"the recorded service (process {finished.pid}) is not running" in done.stdout
