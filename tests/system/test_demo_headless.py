"""``cortexnav demo`` from end to end: the installed command, the service and the robot.

Each run is the installed command in a process of its own, with a temporary state
directory, its own ports and its own ROS domain, so it does not touch the stack of the
other system tests. A process belongs to a run when its environment names the run's state
directory; that is how the tests look for anything left behind.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from mri_robot_cli.demo.processes import port_in_use
from mri_robot_cli.demo.results import DemoSummary, StepStatus, compare_summaries

REPOSITORY = Path(__file__).resolve().parents[2]
COMMAND = Path(sys.executable).parent / "cortexnav"
SERVICE_PORT, BRIDGE_PORT, ROS_DOMAIN = 8785, 8786, 79
RUN_TIMEOUT_S = 480.0


def _processes_of(home: Path) -> list[str]:
    """The command lines of every process whose environment names this state directory."""
    wanted = f"CORTEXNAV_HOME={home}".encode()
    found = []
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit() and int(entry.name) != os.getpid():
            try:
                if wanted in (entry / "environ").read_bytes().split(b"\0"):
                    command = (entry / "cmdline").read_bytes().replace(b"\0", b" ")
                    found.append(f"{entry.name} {command.decode(errors='replace')}")
            except OSError:
                continue
    return found


def _start(home: Path, out: Path, *arguments: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [
            str(COMMAND),
            "demo",
            "--headless",
            *("--home", str(home), "--out", str(out)),
            *arguments,
        ],
        cwd=REPOSITORY,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


OWN_PLACE = (
    *("--service-port", str(SERVICE_PORT)),
    *("--bridge-port", str(BRIDGE_PORT)),
    *("--domain", str(ROS_DOMAIN)),
)


@dataclass
class Run:
    """One finished run of the command."""

    code: int
    output: str
    out: Path

    @property
    def summary(self) -> DemoSummary:
        return DemoSummary.model_validate_json((self.out / "demo_summary.json").read_bytes())


def _run(home: Path, out: Path, *arguments: str) -> Run:
    process = _start(home, out, *arguments)
    output, _nothing = process.communicate(timeout=RUN_TIMEOUT_S)
    return Run(process.returncode, output, out)


def _stop_kept(home: Path) -> None:
    """Stop what ``--keep-running`` left on this state directory, and nothing else."""
    subprocess.run(
        ["bash", "scripts/robot_down.sh"],
        cwd=REPOSITORY,
        env={**os.environ, "CORTEXNAV_HOME": str(home)},
        check=True,
        capture_output=True,
        timeout=120,
    )
    record = home / "service.json"
    if record.is_file():
        os.kill(json.loads(record.read_text(encoding="utf-8"))["pid"], signal.SIGINT)
    deadline = time.monotonic() + 60.0
    while _processes_of(home) and time.monotonic() < deadline:
        time.sleep(0.2)
    assert _processes_of(home) == []


# These come first: they use the ports that the runs below keep busy.
@pytest.mark.timeout(1000)
@pytest.mark.parametrize(
    ("after_line", "wait_s", "step"),
    [
        pytest.param("Start the service", 1.0, "robot_stack", id="while-the-robot-starts"),
        pytest.param("Read the frame chain", 3.0, "first_motion", id="while-the-robot-moves"),
    ],
)
def test_an_interrupted_run_leaves_no_process_behind(
    tmp_path: Path, after_line: str, wait_s: float, step: str
) -> None:
    home, out = tmp_path / "home", tmp_path / "out"
    process = _start(home, out, *OWN_PLACE)
    assert process.stdout is not None
    lines = []
    for line in process.stdout:
        lines.append(line)
        if after_line in line:
            break
    time.sleep(wait_s)
    process.send_signal(signal.SIGINT)
    rest, _nothing = process.communicate(timeout=RUN_TIMEOUT_S)
    output = "".join(lines) + rest

    assert process.returncode == 1, output
    assert _processes_of(home) == [], output
    summary = Run(1, output, out).summary
    assert (summary.status, summary.failed_step) == (StepStatus.INTERRUPTED, step), output
    assert summary.cleanup_problems == []
    assert summary.processes
    assert all(item.stopped for item in summary.processes)
    assert not (home / "run" / "robot_stack.env").exists()


@pytest.fixture(scope="module")
def home(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("demo") / "home"


@pytest.fixture(scope="module")
def two_runs(home: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Run, Run]]:
    """Two runs, one after the other, on one state directory; the second is kept running."""
    first = _run(home, tmp_path_factory.mktemp("first"), *OWN_PLACE)
    left = _processes_of(home)
    assert left == [], f"the first run left processes behind:\n{first.output}"
    second = _run(home, tmp_path_factory.mktemp("second"), *OWN_PLACE, "--keep-running")
    try:
        yield first, second
    finally:
        _stop_kept(home)


@pytest.mark.timeout(1000)
def test_two_runs_succeed_and_agree_within_the_declared_tolerances(
    two_runs: tuple[Run, Run],
) -> None:
    for run in two_runs:
        assert run.code == 0, run.output
        assert run.summary.status is StepStatus.SUCCEEDED
        skipped = [s.id for s in run.summary.steps if s.status is not StepStatus.SUCCEEDED]
        assert skipped == [], run.output
    first, second = (run.summary for run in two_runs)
    assert compare_summaries(first, second) == []
    assert first.project is not None
    assert second.project is not None
    assert first.project.id != second.project.id


@pytest.mark.timeout(1000)
def test_the_evidence_is_real_and_names_no_folder_of_this_machine(
    two_runs: tuple[Run, Run], home: Path
) -> None:
    run = two_runs[0]
    summary = run.summary
    assert summary.project is not None
    stored = home / summary.project.location.removeprefix("$CORTEXNAV_HOME/") / "manifest.json"
    assert hashlib.sha256(stored.read_bytes()).hexdigest() == summary.project.manifest_sha256

    exported_text = (run.out / "demo_project" / "manifest.json").read_text(encoding="utf-8")
    exported, original = json.loads(exported_text), json.loads(stored.read_text(encoding="utf-8"))
    assert exported["project_id"] == summary.project.id
    for name in ("point_registrations", "image_registrations", "robot_plans", "object_revisions"):
        assert exported[name] == original[name]
    assert [path.name for path in (run.out / "demo_project").iterdir()] == ["manifest.json"]
    for text in (exported_text, (run.out / "demo_summary.json").read_text(encoding="utf-8")):
        for private in (str(home), str(REPOSITORY), str(Path.home())):
            assert private not in text

    picture = (run.out / "demo_rviz.png").read_bytes()
    assert picture.startswith(b"\x89PNG")
    assert hashlib.sha256(picture).hexdigest() == summary.step("rviz_capture").references["sha256"]
    # The plans the project stores are the ones the steps report.
    plans = original["robot_plans"]
    ends = {
        step: plans[str(summary.step(step).references[key])]["state"]
        for step, key in (
            ("first_motion", "plan_id"),
            ("stop_motion", "plan_id"),
            ("final_motion", "plan_id"),
        )
    }
    assert ends == {
        "first_motion": "SUCCEEDED",
        "stop_motion": "STOPPED",
        "final_motion": "SUCCEEDED",
    }
    stale = plans[str(summary.step("stale_plan").references["stale_plan_id"])]
    assert stale["invalidated_reason"] is not None


@pytest.mark.timeout(1000)
def test_a_run_uses_what_is_already_running_and_does_not_stop_it(
    two_runs: tuple[Run, Run], home: Path, tmp_path: Path
) -> None:
    kept = {process.name: process for process in two_runs[1].summary.processes}
    assert not any(process.stopped for process in kept.values())
    assert port_in_use(SERVICE_PORT)
    assert port_in_use(BRIDGE_PORT)

    run = _run(home, tmp_path / "out")

    assert run.code == 0, run.output
    summary = run.summary
    used = {process.name: process for process in summary.processes}
    for name in ("service", "robot_stack"):
        assert (used[name].pid, used[name].port) == (kept[name].pid, kept[name].port)
        assert (used[name].started_by_demo, used[name].stopped) == (False, False)
    # The restart is shown with a second service on a copy; the running one goes on.
    assert "second service" in str(summary.step("persistence").references["restarted"])
    assert json.loads((home / "service.json").read_text(encoding="utf-8"))["pid"] == (
        kept["service"].pid
    )
    assert port_in_use(BRIDGE_PORT)
