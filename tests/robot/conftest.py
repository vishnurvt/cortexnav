"""Fixtures for the robot acceptance tests.

The tests run against the real robot stack (ros2_control mock hardware, MoveIt 2, the bridge
node and the HTTP adapter) on ROS domain 78, through HTTP only. A session fixture starts the
stack with ``scripts/robot_up.sh`` and stops it with ``scripts/robot_down.sh``; a stack that
is already running on domain 78 is used as it is and left running.

Each test appends rows to a results file. Its location comes from the environment variable
``CORTEXNAV_ROBOT_RESULTS``; a name ending in ``.csv`` gives CSV, anything else JSON Lines.
Without the variable the file is ``$CORTEXNAV_HOME/results/robot_test_results.jsonl``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import uuid
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core_support import equipped_cell
from robot_support import (
    BRIDGE_URL,
    PHANTOM_ORIGIN_M,
    TEST_DOMAIN,
    Matrix,
    RobotClient,
    run_script,
    translation,
    workcell_scene,
)
from urdf_fk import UrdfKinematics

from mri_robot_core.geometry import PhantomSurfaces
from mri_robot_core.workcell import CollisionScene, Workcell, build_collision_scene

_BODY_PASSED = pytest.StashKey[bool]()

RESULT_COLUMNS = (
    "recorded_utc",
    "test",
    "scenario",
    "plan_outcome",
    "error_code",
    "moveit_error_code",
    "goal_strategy",
    "final_state",
    "position_error_m",
    "orientation_error_rad",
    "pointing_error_m",
    "final_joint_error_rad",
    "bridge_vs_fk_position_m",
    "bridge_vs_fk_orientation_rad",
    "planning_duration_s",
    "moveit_planning_time_s",
    "trajectory_duration_s",
    "execution_duration_s",
    "stop_latency_s",
    "stop_to_rest_s",
    "stop_observed_s",
    "robot_moved",
    "duration_clock",
)


def _health(client: RobotClient) -> dict[str, Any] | None:
    try:
        return client.get("/v1/health")
    except (OSError, AssertionError, ValueError):
        return None


@pytest.fixture(scope="session")
def robot_stack() -> Iterator[str]:
    """Base URL of the running robot stack on the test domain."""
    client = RobotClient(BRIDGE_URL)
    health = _health(client)
    if health is not None:
        if health["ros"]["domain_id"] != TEST_DOMAIN:
            pytest.fail(
                f"a robot stack is already serving {BRIDGE_URL} on ROS domain "
                f"{health['ros']['domain_id']}. Stop it with scripts/robot_down.sh; the "
                f"tests need domain {TEST_DOMAIN}."
            )
        if not health["ready"]:
            pytest.fail(f"the running robot stack is not ready: {health['not_ready_reasons']}")
        yield BRIDGE_URL
        return

    started = run_script("scripts/robot_up.sh", "--domain", str(TEST_DOMAIN), "--timeout", "180")
    if started.returncode != 0:
        pytest.fail(
            f"scripts/robot_up.sh failed with exit code {started.returncode}:\n"
            f"{started.stdout}\n{started.stderr}"
        )
    try:
        yield BRIDGE_URL
    finally:
        stopped = run_script("scripts/robot_down.sh")
        assert stopped.returncode == 0, f"robot_down.sh failed:\n{stopped.stdout}\n{stopped.stderr}"


@pytest.fixture(scope="session")
def client(robot_stack: str) -> RobotClient:
    """HTTP client for the adapter of the running stack."""
    return RobotClient(robot_stack)


@pytest.fixture(scope="session")
def robot_model(client: RobotClient) -> dict[str, Any]:
    """The ``GET /v1/robot_model`` document."""
    return client.get("/v1/robot_model")


@pytest.fixture(scope="session")
def urdf_xml(robot_model: dict[str, Any]) -> str:
    """Processed URDF, produced independently of the running stack.

    The test fails unless it is the very description the stack loaded.
    """
    printed = run_script("scripts/robot/print_urdf.sh")
    assert printed.returncode == 0, printed.stderr
    digest = hashlib.sha256(printed.stdout.encode("utf-8")).hexdigest()
    assert digest == robot_model["urdf_sha256"], (
        "the stack is running a robot description that differs from the built sources"
    )
    return printed.stdout


@pytest.fixture(scope="session")
def kinematics(urdf_xml: str) -> UrdfKinematics:
    """Independent NumPy forward kinematics of the robot under test."""
    return UrdfKinematics(urdf_xml)


@pytest.fixture(scope="session")
def T_base_from_phantom() -> Matrix:
    """The phantom's reachable preset pose: axes aligned with base_link."""
    return translation(PHANTOM_ORIGIN_M)


@pytest.fixture
def new_revision() -> Callable[[str], str]:
    """Make a scene revision label that no earlier test or run has used."""

    def make(label: str) -> str:
        return f"test-{label}-{uuid.uuid4().hex[:10]}"

    return make


@pytest.fixture
def idle_robot(client: RobotClient) -> RobotClient:
    """The client, once nothing is planning, executing or stopping."""
    state = client.state()
    if state["execution"]["state"] in ("EXECUTING", "STOPPING"):
        client.stop("left running by an earlier test")
    client.wait_until_idle(60.0)
    return client


@pytest.fixture
def phantom_scene(
    idle_robot: RobotClient, new_revision: Callable[[str], str], T_base_from_phantom: Matrix
) -> str:
    """Apply the table and the phantom at its preset pose; return the scene revision."""
    revision = new_revision("phantom")
    reply = idle_robot.put_scene(workcell_scene(revision, T_base_from_phantom))
    assert reply.status == 200, reply.body
    assert reply.body["scene_revision"] == revision
    return revision


@pytest.fixture(scope="session")
def core_cell() -> tuple[Workcell, PhantomSurfaces]:
    """The navigation core's workcell and phantom with the tracking hardware installed."""
    return equipped_cell()


@pytest.fixture
def core_scene(
    idle_robot: RobotClient, core_cell: tuple[Workcell, PhantomSurfaces]
) -> CollisionScene:
    """Apply the core's collision scene for the nominal phantom pose, exactly as it writes it."""
    workcell, phantom = core_cell
    scene = build_collision_scene(workcell, workcell.nominal_phantom_pose(), phantom)
    reply = idle_robot.put_scene(scene.to_bridge())
    assert reply.status == 200, reply.body
    assert reply.body["scene_revision"] == scene.label
    return scene


def _results_path() -> Path:
    configured = os.environ.get("CORTEXNAV_ROBOT_RESULTS")
    if configured:
        return Path(configured).expanduser()
    home = os.environ.get("CORTEXNAV_HOME") or str(Path.home() / ".local" / "share" / "cortexnav")
    return Path(home).expanduser() / "results" / "robot_test_results.jsonl"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]) -> Iterator[None]:
    """Remember whether the test body passed, for the result-row check below."""
    outcome = yield
    report = outcome.get_result()
    if report.when == "call":
        item.stash[_BODY_PASSED] = report.passed


@pytest.fixture(autouse=True)
def record_result(request: pytest.FixtureRequest) -> Iterator[Callable[..., None]]:
    """Append one row about the running test to the results file.

    Every test that needs the robot stack must record at least one row.
    """
    path = _results_path()
    rows_written = 0

    def record(scenario: str, **values: Any) -> None:
        nonlocal rows_written
        unknown = set(values) - set(RESULT_COLUMNS)
        assert not unknown, f"unknown result columns: {sorted(unknown)}"
        row: dict[str, Any] = dict.fromkeys(RESULT_COLUMNS)
        row.update(values)
        row["recorded_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        row["test"] = request.node.name
        row["scenario"] = scenario
        row["duration_clock"] = "CLOCK_MONOTONIC_RAW"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".csv":
            new_file = not path.exists() or path.stat().st_size == 0
            with path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS)
                if new_file:
                    writer.writeheader()
                writer.writerow(row)
        else:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        rows_written += 1

    yield record
    needs_row = request.node.get_closest_marker("robot") is not None
    if needs_row and request.node.stash.get(_BODY_PASSED, False):
        assert rows_written > 0, "the test passed without recording a result row"
