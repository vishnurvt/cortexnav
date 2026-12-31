"""``cortexnav doctor``: what is reported for present and for missing prerequisites."""

from __future__ import annotations

import json
import os
import socket
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mri_robot_cli.doctor import (
    BRIDGE_PORT,
    SERVICE_PORT,
    Check,
    DoctorContext,
    check_port,
    resolve_slicer,
    run_checks,
    service_owner,
)

REPOSITORY = Path(__file__).resolve().parents[3]


def _bare_environment(tmp_path: Path, **variables: str) -> dict[str, str]:
    """An environment whose PATH and CortexNav locations all point into ``tmp_path``."""
    return {
        "PATH": str(tmp_path / "bin"),
        "CORTEXNAV_ROS_PREFIX": str(tmp_path / "ros-prefix"),
        "CORTEXNAV_HOME": str(tmp_path / "state"),
        **variables,
    }


def _bare_context(tmp_path: Path, **changes: Any) -> DoctorContext:
    """A machine with nothing on it: empty PATH, empty home, no ROS, no checkout."""
    values: dict[str, Any] = {
        "environ": _bare_environment(tmp_path),
        "checkout": None,
        "user_home": tmp_path / "home",
        "ros_dir": tmp_path / "ros",
        "port_in_use": lambda _port: False,
    }
    values.update(changes)
    return DoctorContext(**values)


def _by_id(checks: list[Check]) -> dict[str, Check]:
    return {check.id: check for check in checks}


def _executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_a_bare_machine_gets_every_prerequisite_reported_with_its_fix(tmp_path: Path) -> None:
    checks = _by_id(run_checks(_bare_context(tmp_path)))
    system = "sudo scripts/install_system_deps.sh"
    for name in ("ros2_humble", "moveit", "ur_description", "ros2_control", "colcon", "xvfb"):
        assert checks[name].status == "missing", name
        assert checks[name].fix == system, name
        assert checks[name].required, name
    assert checks["capture_tools"].status == "missing"
    assert "xdotool" in checks["capture_tools"].detail
    assert checks["robot_workspace"].status == "missing"
    assert checks["robot_workspace"].fix == "scripts/robot_build.sh"
    assert "mri_robot_bridge" in checks["robot_workspace"].detail
    assert checks["slicer"].status == "missing"
    assert checks["slicer"].fix is not None
    assert checks["slicer"].fix.startswith("scripts/dev/fetch_slicer.sh")
    assert "SLICER_BIN" in checks["slicer"].fix
    assert checks["display"].status == "warning"
    assert not checks["display"].required
    assert checks["checkout"].status == "warning"
    assert checks[f"port_{SERVICE_PORT}"].status == "present"
    assert checks[f"port_{BRIDGE_PORT}"].status == "present"
    assert all(check.detail for check in checks.values())


def test_installed_ros_packages_are_reported_with_their_versions(tmp_path: Path) -> None:
    ros = tmp_path / "ros"
    (ros / "setup.bash").parent.mkdir(parents=True)
    (ros / "setup.bash").write_text("", encoding="utf-8")
    for name, version in (
        ("rclcpp", "16.0.11"),
        ("moveit_core", "2.5.9"),
        ("ur_description", "2.1.5"),
    ):
        manifest = ros / "share" / name / "package.xml"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(
            f"<package><name>{name}</name><version>{version}</version></package>",
            encoding="utf-8",
        )
    checks = _by_id(run_checks(_bare_context(tmp_path)))
    assert checks["ros2_humble"].status == "present"
    assert "rclcpp 16.0.11" in checks["ros2_humble"].detail
    assert checks["ur_description"].status == "present"
    assert checks["ur_description"].detail == "ur_description 2.1.5"
    assert checks["moveit"].status == "missing"
    assert checks["moveit"].detail == "not installed: moveit_ros_move_group"


def test_the_workspace_is_present_only_with_all_four_packages(tmp_path: Path) -> None:
    prefix = tmp_path / "prefix"
    install = prefix / "install"
    for name in ("mri_robot_msgs", "mri_robot_description", "mri_robot_bridge"):
        (install / name).mkdir(parents=True)
    (install / "setup.bash").write_text("", encoding="utf-8")
    context = _bare_context(
        tmp_path, environ=_bare_environment(tmp_path, CORTEXNAV_ROS_PREFIX=str(prefix))
    )
    assert _by_id(run_checks(context))["robot_workspace"].detail.endswith(
        "not built: mri_robot_bringup"
    )
    (install / "mri_robot_bringup").mkdir()
    assert _by_id(run_checks(context))["robot_workspace"].status == "present"


def test_slicer_is_resolved_in_the_documented_order(tmp_path: Path) -> None:
    home = tmp_path / "home"
    older = _executable(home / "opt" / "Slicer-5.8.1-linux-amd64" / "Slicer")
    newer = _executable(home / "opt" / "Slicer-5.12.4-linux-amd64" / "Slicer")
    on_path = _executable(tmp_path / "bin" / "Slicer")
    named = _executable(tmp_path / "named" / "Slicer")
    checkout = tmp_path / "checkout"
    checkout.mkdir()

    only_home = _bare_context(tmp_path, environ=_bare_environment(tmp_path, PATH=""))
    assert resolve_slicer(only_home)[0] == newer != older
    with_path = _bare_context(tmp_path)
    assert resolve_slicer(with_path)[0] == on_path
    (checkout / ".env.local").write_text(f"SLICER_BIN={named}\n", encoding="utf-8")
    with_file = _bare_context(tmp_path, checkout=checkout)
    assert resolve_slicer(with_file) == (named, "SLICER_BIN from .env.local")
    with_environment = _bare_context(
        tmp_path,
        checkout=checkout,
        environ=_bare_environment(tmp_path, PATH="", SLICER_BIN=str(newer)),
    )
    assert resolve_slicer(with_environment) == (newer, "SLICER_BIN from environment")
    check = _by_id(run_checks(with_environment))["slicer"]
    assert check.status == "present"
    assert "version 5.12.4" in check.detail


def test_a_configured_slicer_that_does_not_exist_is_missing_not_replaced(tmp_path: Path) -> None:
    _executable(tmp_path / "home" / "opt" / "Slicer-5.12.4-linux-amd64" / "Slicer")
    context = _bare_context(
        tmp_path, environ=_bare_environment(tmp_path, PATH="", SLICER_BIN="/nowhere/Slicer")
    )
    binary, how = resolve_slicer(context)
    assert binary is None
    assert "/nowhere/Slicer" in how
    assert "not an executable file" in how
    assert _by_id(run_checks(context))["slicer"].status == "missing"


def test_python_outside_the_supported_range_and_a_system_interpreter_are_missing(
    tmp_path: Path,
) -> None:
    context = _bare_context(
        tmp_path,
        python_version=(3, 9, 18),
        python_prefix=Path("/usr"),
        python_base_prefix=Path("/usr"),
    )
    checks = _by_id(run_checks(context))
    assert checks["python"].status == "missing"
    assert "3.9.18" in checks["python"].detail
    assert checks["python"].fix == "make bootstrap"
    assert checks["python_environment"].status == "missing"
    assert "system Python" in checks["python_environment"].detail


def test_an_environment_inside_the_repository_tree_is_a_warning(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    context = _bare_context(
        tmp_path,
        checkout=checkout,
        python_prefix=checkout / ".venv",
        python_base_prefix=Path("/usr"),
    )
    check = _by_id(run_checks(context))["python_environment"]
    assert check.status == "warning"
    assert "inside the repository tree" in check.detail


def test_locked_packages_are_compared_with_what_is_installed(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    lock = checkout / "requirements.lock"
    lock.write_text(
        "numpy==0.0.1 \\\n    --hash=sha256:00\n"
        "no-such-package-xyz==1.0 \\\n    --hash=sha256:00\n",
        encoding="utf-8",
    )
    check = _by_id(run_checks(_bare_context(tmp_path, checkout=checkout)))["python_packages"]
    assert check.status == "missing"
    assert "2 of 2 locked packages differ" in check.detail
    assert "not installed: no-such-package-xyz" in check.detail
    assert "(locked 0.0.1)" in check.detail
    assert check.fix == "make bootstrap"
    real = _by_id(run_checks(_bare_context(tmp_path, checkout=REPOSITORY)))["python_packages"]
    assert real.status == "present", real.detail


def test_an_environment_that_runs_another_checkout_is_not_accepted(tmp_path: Path) -> None:
    context = _bare_context(tmp_path, checkout=REPOSITORY, source_dir=tmp_path / "other" / "src")

    check = _by_id(run_checks(context))["python_packages"]

    assert check.status == "missing"
    assert str(tmp_path / "other" / "src") in check.detail
    assert "make bootstrap" in check.fix


def test_a_port_held_by_another_program_is_left_alone(tmp_path: Path) -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        context = _bare_context(tmp_path, port_in_use=None)
        check = check_port(context, port, "service", service_owner, "CORTEXNAV_PORT")
    assert check.status == "warning"
    assert "did not record" in check.detail
    assert check.fix is not None
    assert "CORTEXNAV_PORT" in check.fix
    assert not check.required


def test_a_port_held_by_the_recorded_service_points_to_make_down(tmp_path: Path) -> None:
    home = tmp_path / "state"
    home.mkdir()
    (home / "service.json").write_text(
        json.dumps({"pid": os.getpid(), "port": SERVICE_PORT}), encoding="utf-8"
    )
    context = _bare_context(
        tmp_path,
        environ=_bare_environment(tmp_path, CORTEXNAV_HOME=str(home)),
        port_in_use=lambda port: port == SERVICE_PORT,
    )
    checks = _by_id(run_checks(context))
    service = checks[f"port_{SERVICE_PORT}"]
    assert service.status == "warning"
    assert f"the CortexNav service (process {os.getpid()})" in service.detail
    assert service.fix == "make down"
    assert checks[f"port_{BRIDGE_PORT}"].status == "present"


def test_the_command_reports_a_missing_slicer_and_exits_three(
    tmp_path: Path, installed: Callable[..., Any]
) -> None:
    missing = tmp_path / "no-such-slicer" / "Slicer"
    outcome = installed("doctor", env={"SLICER_BIN": str(missing)})
    assert outcome.code == 3, outcome.stdout + outcome.stderr
    lines = outcome.stdout.splitlines()
    index = next(
        i for i, line in enumerate(lines) if line.lstrip().startswith("[missing] 3D Slicer")
    )
    assert str(missing) in lines[index]
    assert lines[index + 1].strip().startswith("fix: scripts/dev/fetch_slicer.sh")
    assert "required and missing:" in outcome.stdout
    assert "slicer" in outcome.stdout.split("required and missing:")[1].splitlines()[0]


def test_the_json_document_lists_checks_locations_and_what_is_missing(
    tmp_path: Path, installed: Callable[..., Any]
) -> None:
    outcome = installed(
        "doctor",
        "--json",
        env={"SLICER_BIN": str(tmp_path / "absent"), "CORTEXNAV_HOME": str(tmp_path)},
    )
    assert outcome.code == 3
    document = outcome.json()
    by_id = {check["id"]: check for check in document["checks"]}
    assert by_id["slicer"]["status"] == "missing"
    assert by_id["python"]["status"] == "present"
    assert by_id["python"]["detail"].startswith(
        f"Python {sys.version_info[0]}.{sys.version_info[1]}"
    )
    assert "slicer" in document["required_missing"]
    assert document["locations"]["CORTEXNAV_HOME"] == {
        "name": "CORTEXNAV_HOME",
        "value": str(tmp_path),
        "source": "environment",
    }
    assert sum(document["counts"].values()) == len(document["checks"])
    assert by_id["clock"]["status"] in {"present", "warning"}


@pytest.mark.parametrize("status", ["present", "missing", "warning"])
def test_every_status_is_one_of_three_words(tmp_path: Path, status: str) -> None:
    statuses = {check.status for check in run_checks(_bare_context(tmp_path))}
    assert statuses <= {"present", "missing", "warning"}
    assert status in statuses
