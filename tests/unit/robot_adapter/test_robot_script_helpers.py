"""Helpers of the robot scripts, on real processes and folders."""

from __future__ import annotations

import os
import signal
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

COMMON = Path(__file__).resolve().parents[3] / "scripts" / "robot" / "common.sh"


def holds(check: str, pid: int) -> bool:
    """Whether a check of ``common.sh`` is true for this process or group."""
    script = f'. "{COMMON}"; {check} "$1"'
    done = subprocess.run(["bash", "-c", script, "check", str(pid)], timeout=30, check=False)
    return done.returncode == 0


@pytest.fixture
def sleeper() -> Iterator[subprocess.Popen[bytes]]:
    """A process that leads a group of its own."""
    process = subprocess.Popen(["sleep", "60"], start_new_session=True)
    yield process
    if process.poll() is None:
        process.kill()
    process.wait(timeout=10)


@pytest.mark.parametrize("check", ["cx_pid_alive", "cx_group_alive"])
def test_a_running_process_counts_as_alive(check: str, sleeper: subprocess.Popen[bytes]) -> None:
    assert holds(check, sleeper.pid)


@pytest.mark.parametrize("check", ["cx_pid_alive", "cx_group_alive"])
def test_an_exited_process_nobody_collected_is_not_alive(
    check: str, sleeper: subprocess.Popen[bytes]
) -> None:
    os.kill(sleeper.pid, signal.SIGKILL)
    # Wait for the exit but leave the entry in the process table, as a container without an
    # init process does.
    os.waitid(os.P_PID, sleeper.pid, os.WEXITED | os.WNOWAIT)
    assert Path(f"/proc/{sleeper.pid}").exists()
    assert not holds(check, sleeper.pid)


def test_only_builds_configured_from_another_checkout_are_removed(tmp_path: Path) -> None:
    sources = {
        "ours": COMMON.parents[2] / "ros2_ws" / "src" / "mri_robot_bridge",
        "foreign": tmp_path / "elsewhere" / "ros2_ws" / "src" / "mri_robot_bridge",
    }
    for name, source in sources.items():
        (tmp_path / "build" / name).mkdir(parents=True)
        cache = f"CMAKE_HOME_DIRECTORY:INTERNAL={source}\n"
        (tmp_path / "build" / name / "CMakeCache.txt").write_text(cache, encoding="utf-8")

    script = f'. "{COMMON}"; cx_drop_foreign_builds "$1"'
    command = ["bash", "-c", script, "drop", str(tmp_path / "build")]
    subprocess.run(command, timeout=30, check=True)

    assert [path.name for path in (tmp_path / "build").iterdir()] == ["ours"]
