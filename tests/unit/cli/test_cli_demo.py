"""``cortexnav demo`` without the robot: options, prerequisites, summary, clean-up.

The service these tests start is the real one, in a process of its own with a temporary
state directory. The robot stack is not needed: a run is pointed at an address where no
robot bridge answers, or is given steps of its own. The full run is in ``tests/system``.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import signal
import socket
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mri_robot_cli.console import EXIT_ERROR, EXIT_USAGE
from mri_robot_cli.demo.context import DemoContext, DemoOptions, StepSkippedError
from mri_robot_cli.demo.interrupts import DemoInterruptedError, InterruptGuard
from mri_robot_cli.demo.kinematics import UrdfChain
from mri_robot_cli.demo.manifest import load_demo_manifest, shifted_pose
from mri_robot_cli.demo.processes import (
    choose_domain,
    choose_port,
    domain_in_use,
    port_in_use,
    recorded_stack,
)
from mri_robot_cli.demo.results import (
    DemoSummary,
    PathScrubber,
    StepRecorder,
    StepStatus,
    compare_summaries,
)
from mri_robot_cli.demo.runner import STEPS, WINDOW_STEPS, DemoSession, DemoStep
from mri_robot_cli.demo.steps_data import start_service
from mri_robot_cli.demo.window import DemoWindow, window_problem
from mri_robot_cli.demo_cmd import EXIT_BLOCKED
from mri_robot_core.errors import CortexNavError, ErrorCode

REPOSITORY = Path(__file__).resolve().parents[3]
MANIFESTS = REPOSITORY / "fixtures" / "manifests"
DEMO_MANIFEST = MANIFESTS / "demo_default.json"

STEP_IDS = [
    "prerequisites",
    "service",
    "robot_stack",
    "fixtures",
    "import",
    "fiducials",
    "point_registration",
    "image_registration",
    "targets",
    "tracking",
    "navigation",
    "first_motion",
    "stale_plan",
    "stop_motion",
    "final_motion",
    "rviz_capture",
    "persistence",
    "report",
]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _processes_of(home: Path) -> list[int]:
    """Every process whose environment names this state directory."""
    wanted = f"CORTEXNAV_HOME={home}".encode()
    found = []
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit() and int(entry.name) != os.getpid():
            try:
                if wanted in (entry / "environ").read_bytes().split(b"\0"):
                    found.append(int(entry.name))
            except OSError:
                continue
    return found


def _options(tmp_path: Path, **changes: Any) -> DemoOptions:
    return DemoOptions(
        **{
            "checkout": REPOSITORY,
            "home": tmp_path / "home",
            "out": tmp_path / "out",
            "data_dir": tmp_path / "data",
            "manifests_dir": MANIFESTS,
            "manifest_path": DEMO_MANIFEST,
            "service_port": _free_port(),
            "bridge_url": f"http://127.0.0.1:{_free_port()}",
            **changes,
        }
    )


def _read_summary(out: Path) -> DemoSummary:
    return DemoSummary.model_validate_json((out / "demo_summary.json").read_bytes())


def _make_data_root(ctx: DemoContext, rec: StepRecorder) -> str:
    ctx.options.data_dir.mkdir()
    return start_service(ctx, rec)


SERVICE = DemoStep("service", "Start the service", _make_data_root)


# --------------------------------------------------------------------------------------
# The command
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arguments",
    [("--domain", "102"), ("--service-port", "0"), ("--bridge-port", "x"), ("--no-such-option",)],
)
def test_a_wrong_command_line_is_a_usage_error(
    cli: Callable[..., Any], arguments: tuple[str, ...]
) -> None:
    assert cli("demo", *arguments).code == EXIT_USAGE


def test_a_missing_robot_workspace_blocks_the_demo_before_anything_starts(
    cli: Callable[..., Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CORTEXNAV_ROS_PREFIX", str(tmp_path / "not-built"))
    home, out = tmp_path / "home", tmp_path / "out"

    outcome = cli("demo", "--headless", "--home", str(home), "--out", str(out))

    assert outcome.code == EXIT_BLOCKED == 69
    blocked = [line for line in outcome.stderr.splitlines() if line.startswith("blocked: ")]
    # A host without ROS 2 lists more than this one; the workspace is missing on every host.
    workspace = [line for line in blocked if "not built" in line]
    assert len(workspace) == 1
    assert "robot_build.sh" in workspace[0]
    summary = _read_summary(out)
    assert (summary.status, summary.failed_step) == (StepStatus.BLOCKED, "prerequisites")
    assert {step.status for step in summary.steps[1:]} == {StepStatus.NOT_RUN}
    assert summary.processes == []
    assert not home.exists()


def test_without_a_robot_the_demo_fails_at_the_robot_step_and_stops_its_service(
    cli: Callable[..., Any], tmp_path: Path
) -> None:
    options = _options(tmp_path)
    options.data_dir.mkdir()
    outcome = cli(
        "demo",
        *("--home", str(options.home), "--out", str(options.out)),
        *("--data-dir", str(options.data_dir)),
        *("--service-port", str(options.service_port), "--bridge-url", str(options.bridge_url)),
        "--json",
    )

    assert outcome.code == EXIT_ERROR
    document = outcome.json()
    assert document == json.loads((options.out / "demo_summary.json").read_text(encoding="utf-8"))
    summary = DemoSummary.model_validate(document)
    assert [step.id for step in summary.steps] == STEP_IDS
    assert (summary.status, summary.failed_step) == (StepStatus.FAILED, "robot_stack")
    failed = summary.step("robot_stack")
    assert failed.error is not None
    assert failed.error["code"] == "BRIDGE_UNAVAILABLE"
    assert summary.step("service").status is StepStatus.SUCCEEDED
    assert {step.status for step in summary.steps[3:]} == {StepStatus.NOT_RUN}
    [service] = summary.processes
    assert (service.name, service.started_by_demo, service.stopped) == ("service", True, True)
    assert service.port == options.service_port
    assert _processes_of(options.home) == []
    assert not (options.home / "service.json").exists()
    # What is shared later names no folder of this machine.
    assert str(tmp_path) not in outcome.stdout
    assert str(Path.home()) not in outcome.stdout


def test_a_requested_port_in_use_is_refused_and_the_other_process_is_left_alone(
    cli: Callable[..., Any], tmp_path: Path
) -> None:
    with socket.create_server(("127.0.0.1", 0)) as other:
        port = other.getsockname()[1]
        outcome = cli(
            "demo",
            *("--home", str(tmp_path / "home"), "--out", str(tmp_path / "out")),
            *("--service-port", str(port), "--bridge-url", "http://127.0.0.1:9"),
        )
        assert port_in_use(port)
    assert outcome.code == EXIT_ERROR
    assert f"Port {port}, asked for the service, is in use" in outcome.stdout
    assert _read_summary(tmp_path / "out").failed_step == "service"


def test_a_state_directory_inside_the_checkout_is_refused(
    cli: Callable[..., Any], tmp_path: Path
) -> None:
    home = REPOSITORY / "demo-state-that-must-not-appear"
    outcome = cli("demo", "--home", str(home), "--out", str(tmp_path / "out"))
    assert outcome.code == EXIT_ERROR
    assert "inside the source checkout" in outcome.stdout
    assert not home.exists()


# --------------------------------------------------------------------------------------
# Running steps
# --------------------------------------------------------------------------------------


def test_the_named_steps_are_the_whole_workflow_in_order() -> None:
    assert [step.id for step in STEPS] == STEP_IDS


def test_the_window_adds_its_own_steps_and_leaves_the_others_as_they_are() -> None:
    added = ["window", "window_capture", "recording"]
    ids = [step.id for step in WINDOW_STEPS]
    assert [name for name in ids if name not in added] == STEP_IDS
    assert ids.index("window") == ids.index("fixtures") + 1
    assert ids.index("window_capture") == ids.index("rviz_capture") + 1
    assert ids[-1] == "recording"


def test_a_missing_display_is_named_and_a_private_screen_needs_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DISPLAY", raising=False)
    assert "DISPLAY is not set" in str(window_problem(record=False))
    monkeypatch.setenv("DISPLAY", ":4093")
    assert "does not answer" in str(window_problem(record=False))
    monkeypatch.setenv("PATH", "")
    assert "Xvfb" in str(window_problem(record=True))


def test_a_window_that_is_gone_ends_the_wait_for_its_answer(tmp_path: Path) -> None:
    window = DemoWindow(REPOSITORY, tmp_path, tmp_path, InterruptGuard())
    with pytest.raises(CortexNavError, match="window was closed"):
        window.ask("connect", timeout_s=5.0)


def test_a_front_end_can_run_one_step_at_a_time(tmp_path: Path) -> None:
    def ask(ctx: DemoContext, rec: StepRecorder) -> str:
        rec.number("jobs", ctx.api.get("/health")["jobs"]["max_workers"], "count")
        return "asked"

    def skip(_ctx: DemoContext, _rec: StepRecorder) -> str:
        raise StepSkippedError("no screen")

    steps = (SERVICE, DemoStep("ask", "Ask", ask), DemoStep("skip", "Skip", skip))
    with InterruptGuard() as guard:
        session = DemoSession(_options(tmp_path), guard, steps=steps)
        assert session.run_step().status is StepStatus.SUCCEEDED
        # Between two steps the service runs and can be used by the front end.
        assert port_in_use(session.context.service.port)
        assert session.run_step().numbers["jobs"].value >= 1
        assert session.next_step() is steps[2]
        assert session.run_step().status is StepStatus.SKIPPED
        assert session.next_step() is None
        summary = session.finish()
    assert summary.status is StepStatus.SUCCEEDED
    assert summary.message == "2 of 3 steps succeeded; skipped: Skip."
    assert summary.processes[0].stopped
    assert _processes_of(tmp_path / "home") == []


@pytest.mark.parametrize(
    ("problem", "code"),
    [
        (CortexNavError(ErrorCode.TARGET_UNREACHABLE, "No way.", "target:T"), "TARGET_UNREACHABLE"),
        (ValueError("a surprise"), "INTERNAL"),
    ],
)
def test_a_failing_step_ends_the_run_and_the_service_is_stopped(
    tmp_path: Path, problem: Exception, code: str
) -> None:
    def fail(_ctx: DemoContext, rec: StepRecorder) -> str:
        rec.number("measured_before", 0.25, "m")
        raise problem

    never = DemoStep("never", "Never reached", lambda _ctx, _rec: "reached")
    with InterruptGuard() as guard:
        session = DemoSession(
            _options(tmp_path, keep_running=True),
            guard,
            steps=(SERVICE, DemoStep("fail", "Fail", fail), never),
        )
        session.run_all()
        summary = session.finish()
    assert (summary.status, summary.failed_step) == (StepStatus.FAILED, "fail")
    failed = summary.step("fail")
    assert failed.error is not None
    assert failed.error["code"] == code
    assert failed.numbers["measured_before"].value == 0.25
    assert summary.step("never").status is StepStatus.NOT_RUN
    # Asking to keep the processes applies to a run that succeeded.
    assert summary.processes[0].stopped
    assert _processes_of(tmp_path / "home") == []


def test_ctrl_c_ends_the_run_in_order(tmp_path: Path) -> None:
    def interrupted(_ctx: DemoContext, _rec: StepRecorder) -> str:
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(5.0)
        return "not interrupted"

    notes: list[str] = []
    with InterruptGuard(notes.append) as guard:
        session = DemoSession(
            _options(tmp_path), guard, steps=(SERVICE, DemoStep("wait", "Wait", interrupted))
        )
        session.run_all()
        stop_service = session.context.service.stop

        def stop_with_another_signal() -> int:
            os.kill(os.getpid(), signal.SIGINT)  # an impatient second Ctrl+C
            return stop_service()

        session.context.service.stop = stop_with_another_signal  # type: ignore[method-assign]
        summary = session.finish()
    assert (summary.status, summary.failed_step) == (StepStatus.INTERRUPTED, "wait")
    assert "SIGINT" in summary.message
    assert notes == ["SIGINT received; still stopping what the demonstration started"]
    assert summary.processes[0].stopped
    assert _processes_of(tmp_path / "home") == []
    assert _read_summary(tmp_path / "out").status is StepStatus.INTERRUPTED


def test_the_files_of_an_earlier_run_do_not_stay_beside_a_new_summary(tmp_path: Path) -> None:
    out = tmp_path / "out"
    (out / "demo_project").mkdir(parents=True)
    old = [out / "demo_rviz.png", out / "demo_project" / "manifest.json"]
    for path in old:
        path.write_text("from an earlier run", encoding="utf-8")
    other = out / "benchmark_report.md"
    other.write_text("another command's file", encoding="utf-8")
    with InterruptGuard() as guard:
        session = DemoSession(_options(tmp_path), guard, steps=())
        summary = session.finish()
    assert not any(path.exists() for path in old)
    assert summary.files == {"demo_rviz.png": None, "demo_project/manifest.json": None}
    assert other.read_text(encoding="utf-8") == "another command's file"


def test_a_signal_waits_until_a_deferred_block_has_ended() -> None:
    reached = []

    def interrupted(guard: InterruptGuard) -> None:
        with guard.deferred():
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.01)
            reached.append("end of the block")
        reached.append("after the block")

    with InterruptGuard() as guard, pytest.raises(DemoInterruptedError, match="SIGTERM"):
        interrupted(guard)
    assert reached == ["end of the block"]


# --------------------------------------------------------------------------------------
# Recording and comparing
# --------------------------------------------------------------------------------------


@pytest.fixture
def recorder() -> StepRecorder:
    manifest, _digest = load_demo_manifest(DEMO_MANIFEST)
    return StepRecorder("step", "A step", manifest.repeat_tolerances)


def test_a_check_that_does_not_hold_is_recorded_and_raises(recorder: StepRecorder) -> None:
    recorder.at_most("error", 0.001, 0.002, "m")
    with pytest.raises(CortexNavError, match=r"'error' does not hold: 0\.003 m, limit 0\.002 m"):
        recorder.at_most("error", 0.003, 0.002, "m")
    assert [check.passed for check in recorder.result.checks] == [True, False]
    with pytest.raises(CortexNavError) as raised:
        recorder.number("error", math.nan, "m")
    assert raised.value.code is ErrorCode.NON_FINITE_VALUE


@pytest.fixture
def summary(tmp_path: Path) -> DemoSummary:
    """The summary of a small run with one number of each kind."""

    def measure(_ctx: DemoContext, rec: StepRecorder) -> str:
        rec.number("tracked", 0.010, "m", "tracked_m")
        rec.number("time", 1.0, "s")
        rec.fact("state", "SUCCEEDED")
        rec.reference("plan_id", "plan_1")
        rec.require("holds", True, "yes")
        return "measured"

    with InterruptGuard() as guard:
        session = DemoSession(
            _options(tmp_path), guard, steps=(DemoStep("measure", "Measure", measure),)
        )
        session.run_all()
        return session.finish()


def test_runs_agree_within_the_declared_tolerances(summary: DemoSummary) -> None:
    other = summary.model_copy(deep=True)
    step = other.step("measure")
    step.numbers["tracked"].value += 0.0002  # the manifest allows 0.3 mm
    step.numbers["time"].value = 9.0
    step.references["plan_id"] = "plan_2"
    assert compare_summaries(summary, other) == []


def test_every_kind_of_difference_between_runs_is_named(summary: DemoSummary) -> None:
    other = summary.model_copy(deep=True)
    step = other.step("measure")
    step.numbers["tracked"].value += 0.0004
    step.facts["state"] = "STOPPED"
    step.checks[0].passed = False
    step.status = StepStatus.FAILED
    other.seeds["tracking.camera_noise"] += 1
    found = "\n".join(compare_summaries(summary, other))
    for expected in (
        "seeds differ",
        "measure: status succeeded and failed",
        "measure: the checks differ",
        "measure: facts differ: state",
        "measure: tracked: 0.01 and 0.0104 m, tolerance 0.0003",
    ):
        assert expected in found


def test_paths_are_shortened_by_the_folder_that_fits_best(tmp_path: Path) -> None:
    scrubber = PathScrubber([("~", tmp_path), ("$CORTEXNAV_HOME", tmp_path / "state")])
    document = {"a": [f"{tmp_path}/state/projects/p", 1], "b": {"c": f"in {tmp_path}/x"}, "d": "e"}
    replaced, changed = scrubber.document(document)
    assert replaced == {"a": ["$CORTEXNAV_HOME/projects/p", 1], "b": {"c": "in ~/x"}, "d": "e"}
    assert changed == ["/a/0", "/b/c"]


# --------------------------------------------------------------------------------------
# Manifest, ports, domains
# --------------------------------------------------------------------------------------


def test_the_manifest_names_the_bad_field(tmp_path: Path) -> None:
    document = json.loads(DEMO_MANIFEST.read_text(encoding="utf-8"))
    document["tracking"]["sede"] = 4
    path = tmp_path / "demo.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(CortexNavError, match=r"tracking\.sede"):
        load_demo_manifest(path)
    with pytest.raises(CortexNavError) as raised:
        load_demo_manifest(tmp_path / "absent.json")
    assert raised.value.code is ErrorCode.NOT_FOUND


def test_a_phantom_pose_is_turned_about_its_own_axis_and_shifted_in_the_base_frame() -> None:
    pose = np.eye(4)
    pose[:3, 3] = [0.45, 0.0, 0.105]
    moved = shifted_pose(pose, (0.01, -0.02, 0.0), math.pi / 2)
    assert np.allclose(moved[:3, 3], [0.46, -0.02, 0.105])
    assert np.allclose(moved[:3, :3] @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    assert np.allclose(pose[:3, 3], [0.45, 0.0, 0.105]), "the given pose is not changed"


def test_a_taken_preferred_port_is_replaced_by_a_free_one() -> None:
    with socket.create_server(("127.0.0.1", 0)) as other:
        taken = other.getsockname()[1]
        chosen = choose_port(taken, requested=None, what="service")
        assert chosen != taken
        assert not port_in_use(chosen)
    free = _free_port()
    assert choose_port(free, requested=None, what="service") == free
    assert choose_port(free, requested=None, what="robot bridge", taken=free) != free


def test_a_ros_domain_with_bound_ports_is_in_use(tmp_path: Path) -> None:
    # Domain 40 has the ports 17400 to 17649; one of them is bound here for real.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as participant:
        participant.bind(("127.0.0.1", 17410))
        assert domain_in_use(40)
        assert choose_domain(40, requested=None) != 40
        with pytest.raises(CortexNavError, match="ROS domain 40 is in use"):
            choose_domain(40, requested=40)
    assert not domain_in_use(40, tmp_path / "no-such-table")


def test_a_recorded_stack_counts_only_while_its_own_process_lives(tmp_path: Path) -> None:
    record = tmp_path / "run" / "robot_stack.env"
    record.parent.mkdir()
    ticks = Path("/proc/self/stat").read_text(encoding="utf-8").rpartition(")")[2].split()[19]
    lines = [
        f"ROBOT_STACK_PGID={os.getpid()}",
        f"ROBOT_STACK_START_TICKS={ticks}",
        "ROBOT_STACK_DOMAIN=79",
        "ROBOT_STACK_PORT=8786",
        "ROBOT_STACK_RVIZ=true",
        "ROBOT_STACK_DISPLAY=:97",
    ]
    assert recorded_stack(tmp_path) is None
    record.write_text("\n".join(lines) + "\n", encoding="utf-8")
    found = recorded_stack(tmp_path)
    assert found is not None
    assert (found.port, found.domain, found.rviz) == (8786, 79, True)
    # The same process id with another start time is another program.
    lines[1] = f"ROBOT_STACK_START_TICKS={int(ticks) + 1}"
    record.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert recorded_stack(tmp_path) is None


# --------------------------------------------------------------------------------------
# Forward kinematics
# --------------------------------------------------------------------------------------

URDF = """<robot name="arm">
  <link name="base"/><link name="a"/><link name="b"/><link name="c"/><link name="tip"/>
  <joint name="turn" type="revolute"><parent link="base"/><child link="a"/>
    <origin xyz="0.1 -0.2 0.3" rpy="0.3 -0.4 1.1"/><axis xyz="0 0 1"/></joint>
  <joint name="slide" type="prismatic"><parent link="a"/><child link="b"/>
    <origin xyz="0 0.5 0" rpy="1.5707963 0 0"/><axis xyz="1 0 0"/></joint>
  <joint name="wrist" type="continuous"><parent link="b"/><child link="c"/>
    <origin rpy="0 0.7 -2.0"/><axis xyz="1 2 -2"/></joint>
  <joint name="tool" type="fixed"><parent link="c"/><child link="tip"/>
    <origin xyz="0 0 0.12"/></joint>
</robot>"""


@pytest.fixture(scope="module")
def reference_kinematics() -> Iterator[Any]:
    """The robot tests' own forward kinematics, written separately from the product's."""
    path = REPOSITORY / "tests" / "robot" / "urdf_fk.py"
    spec = importlib.util.spec_from_file_location("cli_demo_urdf_fk", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


def test_forward_kinematics_agrees_with_an_independent_implementation(
    reference_kinematics: Any,
) -> None:
    chain = UrdfChain(URDF, "base", "tip")
    reference = reference_kinematics.UrdfKinematics(URDF)
    assert chain.movable_joint_names == ("turn", "slide", "wrist")
    random = np.random.default_rng(7)
    for _repeat in range(20):
        joints = dict(zip(chain.movable_joint_names, random.uniform(-2.0, 2.0, 3), strict=True))
        expected = reference.forward(joints, "base", "tip")
        assert np.allclose(chain.tip_pose(joints), expected, atol=1e-12)


def test_forward_kinematics_never_assumes_a_joint_position() -> None:
    chain = UrdfChain(URDF, "base", "tip")
    with pytest.raises(CortexNavError, match="slide, wrist"):
        chain.tip_pose({"turn": 0.0})
    with pytest.raises(CortexNavError, match="no chain from 'tip' to 'base'"):
        UrdfChain(URDF, "tip", "base")
    with pytest.raises(CortexNavError, match="not valid XML"):
        UrdfChain("<robot>", "base", "tip")
