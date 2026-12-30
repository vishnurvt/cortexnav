"""The stack must refuse to work with any hardware backend other than the mock one.

Three places check this: the launch file (the processed description), the bridge node and
the HTTP adapter (each reads the description the controller manager loaded and the list of
loaded hardware components). Here a second adapter is pointed at an altered description
that names a real robot driver, and the launch file's check is called on the same text.
Nothing is connected to: the altered description is only held as text by a helper node.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from robot_support import (
    PARK_POSE,
    REPO_ROOT,
    TEST_DOMAIN,
    RobotClient,
    max_joint_difference,
    mono_raw_ns,
    run_script,
    seconds_since,
    workcell_scene,
)

pytestmark = pytest.mark.robot

MOCK_PLUGIN = "mock_components/GenericSystem"
REAL_DRIVER_PLUGIN = "ur_robot_driver/URPositionHardwareInterface"
SECOND_ADAPTER_PORT = 8767
WITH_ROS = str(REPO_ROOT / "scripts" / "robot" / "with_ros_env.sh")
HELPERS = REPO_ROOT / "tests" / "robot" / "helpers"


@pytest.fixture
def altered_urdf(urdf_xml: str, tmp_path: Path) -> Path:
    """The robot description with the hardware plugin replaced by a real robot driver."""
    assert urdf_xml.count(MOCK_PLUGIN) == 1
    path = tmp_path / "altered.urdf"
    path.write_text(urdf_xml.replace(MOCK_PLUGIN, REAL_DRIVER_PLUGIN), encoding="utf-8")
    return path


def _start(arguments: list[str], log: Path) -> subprocess.Popen[bytes]:
    """Start a process with the ROS environment in its own process group."""
    with log.open("wb") as handle:
        return subprocess.Popen(
            ["bash", WITH_ROS, "--domain", str(TEST_DOMAIN), *arguments],
            cwd=REPO_ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def _stop(process: subprocess.Popen[bytes]) -> None:
    """Stop a process group this test started."""
    for signal_number in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        if process.poll() is not None:
            break
        try:
            os.killpg(process.pid, signal_number)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            continue


@pytest.fixture
def second_adapter(altered_urdf: Path, tmp_path: Path, robot_stack: str) -> Iterator[RobotClient]:
    """A second HTTP adapter whose backend check reads the altered description."""
    holder = _start(
        [
            "python3",
            str(HELPERS / "description_holder.py"),
            str(altered_urdf),
            "altered_description",
        ],
        tmp_path / "holder.log",
    )
    adapter = _start(
        [
            "ros2",
            "run",
            "mri_robot_bridge",
            "http_adapter",
            "--ros-args",
            "-r",
            "__node:=cortexnav_http_adapter_altered",
            "-p",
            f"port:={SECOND_ADAPTER_PORT}",
            "-p",
            "description_node:=/altered_description",
        ],
        tmp_path / "adapter.log",
    )
    try:
        yield RobotClient(f"http://127.0.0.1:{SECOND_ADAPTER_PORT}")
    finally:
        _stop(adapter)
        _stop(holder)


def _wait_for_backend_check(client: RobotClient, timeout_s: float) -> dict[str, Any]:
    """Health of the second adapter once it has read a description."""
    start_ns = mono_raw_ns()
    last: dict[str, Any] | None = None
    while seconds_since(start_ns) < timeout_s:
        try:
            last = client.get("/v1/health")
        except OSError:
            time.sleep(0.2)
            continue
        if last["backend"]["description_hardware"]:
            return last
        time.sleep(0.2)
    raise AssertionError(f"the second adapter never read a description; last health: {last}")


def test_adapter_refuses_to_become_ready_for_a_non_mock_description(
    idle_robot: RobotClient,
    second_adapter: RobotClient,
    new_revision: Callable[[str], str],
    record_result: Callable[..., None],
) -> None:
    before = idle_robot.state()

    health = _wait_for_backend_check(second_adapter, 60.0)

    assert health["ready"] is False
    backend = health["backend"]
    assert backend["verified"] is False
    assert backend["violation"] is True
    assert [item["plugin"] for item in backend["description_hardware"]] == [REAL_DRIVER_PLUGIN]
    assert REAL_DRIVER_PLUGIN in backend["detail"]
    assert any(REAL_DRIVER_PLUGIN in reason for reason in health["not_ready_reasons"])

    # It refuses to plan, to execute and to change the scene.
    planning = second_adapter.plan(PARK_POSE)
    assert planning.status == 503, planning.body
    assert planning.error_code == "ROBOT_NOT_READY"
    assert planning.body["error"]["affected"] == "hardware_backend"
    assert planning.body["error"]["recoverable"] is False
    assert REAL_DRIVER_PLUGIN in planning.body["error"]["message"]
    executing = second_adapter.execute("any-plan")
    assert executing.status == 503
    assert executing.error_code == "ROBOT_NOT_READY"
    scene = second_adapter.put_scene(workcell_scene(new_revision("refused"), None))
    assert scene.status == 503
    assert scene.error_code == "ROBOT_NOT_READY"

    # The refusal is latched: it does not clear by itself.
    time.sleep(2.5)
    assert second_adapter.get("/v1/health")["ready"] is False

    # The real stack is untouched.
    after = idle_robot.state()
    assert max_joint_difference(before, after) == 0.0
    assert after["scene_revision"] == before["scene_revision"]
    assert after["stored_plan_ids"] == before["stored_plan_ids"]
    assert idle_robot.get("/v1/health")["ready"] is True
    record_result("adapter pointed at an altered description", error_code=planning.error_code)


def test_launch_file_refuses_a_non_mock_description(
    robot_stack: str,
    urdf_xml: str,
    altered_urdf: Path,
    tmp_path: Path,
    record_result: Callable[..., None],
) -> None:
    genuine = tmp_path / "genuine.urdf"
    genuine.write_text(urdf_xml, encoding="utf-8")
    guard = str(HELPERS / "check_launch_guard.py")

    accepted = run_script(WITH_ROS, "python3", guard, str(genuine))
    refused = run_script(WITH_ROS, "python3", guard, str(altered_urdf))

    assert accepted.returncode == 0, accepted.stderr
    assert accepted.stdout.strip() == "accepted"
    assert refused.returncode == 0, refused.stderr
    assert refused.stdout.startswith("refused: ")
    assert REAL_DRIVER_PLUGIN in refused.stdout
    record_result("launch check on an altered description", error_code="refused")
