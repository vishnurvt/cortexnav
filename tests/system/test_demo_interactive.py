"""The Slicer module against the real robot stack, and the interactive demonstration.

Nothing is skipped: without Slicer, Xvfb or the robot workspace these tests fail.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mri_robot_cli.demo.results import DemoSummary, StepStatus

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tests" / "slicer" / "module" / "scripts" / "module_robot.py"
SERVICE_PORT, BRIDGE_PORT, ROS_DOMAIN = 8805, 8806, 82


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


def _run_in_slicer(bench: Any, out: Path, steps: dict[str, Any]) -> tuple[int, str]:
    """Run the script in Slicer and carry out the steps it asks for; status and log."""
    log = out.parent / "slicer.log"
    command = ["bash", str(ROOT / "scripts" / "slicer_run_script.sh"), str(SCRIPT)]
    command += ["--module-path", str(ROOT / "slicer" / "MRIRobotWorkbench")]
    command += ["--timeout", "360", "--log", str(log), "--", str(out), bench.project_id]
    process = subprocess.Popen(
        command,
        env={**os.environ, "CORTEXNAV_SERVICE_URL": bench.service.url, "LP_NUM_THREADS": "3"},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    while process.poll() is None:
        for request in out.glob("*.request"):
            request.unlink()
            steps[request.stem]()
            (out / f"{request.stem}.partial").write_text('{"ok": true}', encoding="utf-8")
            (out / f"{request.stem}.partial").replace(out / f"{request.stem}.done")
        try:
            process.wait(timeout=0.02)
        except subprocess.TimeoutExpired:
            continue
    return process.returncode, log.read_text(encoding="utf-8", errors="replace")


@pytest.mark.timeout(600)
def test_the_panel_plans_executes_stops_and_reports_the_loss_of_the_real_robot(
    bench: Any, tmp_path: Path, expect_error: Callable[..., dict[str, Any]]
) -> None:
    bench.project("slicer-robot")
    out = tmp_path / "window"
    out.mkdir()
    refusals = []

    def ask_for_the_stale_plan() -> None:
        plan_id = json.loads((out / "stale.json").read_text(encoding="utf-8"))["plan_id"]
        refusals.append(bench.execute(plan_id))

    steps = {"kill_robot": bench.stack.kill, "ask_for_the_stale_plan": ask_for_the_stale_plan}
    try:
        status, log = _run_in_slicer(bench, out, steps)
        assert status == 0, log[-4000:]
        result = json.loads((out / "result.json").read_text(encoding="utf-8"))
        views = {
            name: bench.plan_view(result[f"{name}_plan"])
            for name in ("completed", "stale", "stopped", "lost")
        }
    finally:
        bench.stack.ensure_up()

    # What the panel showed is what the robot bridge acknowledged and the service stored.
    completed, execution = result["completed"], views["completed"]["execution"]
    assert (completed["plan"], views["completed"]["plan"]["state"]) == ("completed", "SUCCEEDED")
    assert execution["confirmed"] is True
    assert f"{execution['execution_duration_s']:.2f} s" in completed["record"]
    assert completed["readouts"] != result["moving_readouts"]
    assert completed["robot"] == "ready"

    for key, (left, right, bottom, top) in result["framed"].items():
        assert -0.02 <= left < right <= 1.02, (key, left, right)
        assert -0.02 <= bottom < top <= 1.02, (key, bottom, top)

    invalidated = result["invalidated"]
    expect_error(refusals[0], 409, "PLAN_INVALIDATED")
    assert views["stale"]["invalidated_reason"]
    assert views["stale"]["execution"] is None
    assert invalidated["notice"].startswith("The plan is no longer valid")
    assert invalidated["execute_enabled"] is False
    assert invalidated["execute_reason"]

    stop = views["stopped"]["execution"]["stop"]
    assert views["stopped"]["plan"]["state"] == "STOPPED"
    assert stop["cause"]["kind"] == "user_request"
    assert f"At rest {stop['request_to_rest_s'] * 1000:.0f} ms" in result["stopped"]["record"]
    assert result["stop_shown_after_s"] < 3.0

    # The robot was lost on the way: the panel claims no end of the motion.
    assert result["lost"]["plan"] == "outcome unknown"
    assert "not confirmed by the robot" in result["lost"]["record"]
    assert result["lost"]["execute_enabled"] is False
    assert result["loss_shown_after_s"] < 10.0
    assert result["application_errors"] == []
    assert result["shutdown"] == {"stream_ended": True, "workers_ended": True}


@pytest.mark.timeout(700)
def test_the_whole_story_runs_unattended_through_the_window_and_is_recorded(
    tmp_path: Path,
) -> None:
    home, out = tmp_path / "home", tmp_path / "out"
    command = [str(Path(sys.executable).parent / "cortexnav"), "demo", "--record"]
    command += ["--home", str(home), "--out", str(out), "--service-port", str(SERVICE_PORT)]
    command += ["--bridge-port", str(BRIDGE_PORT), "--domain", str(ROS_DOMAIN)]
    done = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, check=False, timeout=660
    )
    assert done.returncode == 0, done.stdout + done.stderr
    summary = DemoSummary.model_validate_json((out / "demo_summary.json").read_bytes())
    assert (summary.form, summary.status) == ("interactive", StepStatus.SUCCEEDED)
    assert [step.id for step in summary.steps if step.status is not StepStatus.SUCCEEDED] == []
    assert summary.cleanup_problems == []
    assert all(name is not None and (out / name).stat().st_size for name in summary.files.values())
    length = summary.step("recording").numbers["recording_length"].value
    assert 60.0 <= length <= 200.0
    assert _processes_of(home) == []
