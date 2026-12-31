"""``cortexnav doctor``: what the development environment has, lacks and how to fix it.

Each check reports ``present``, ``missing`` or ``warning`` with a plain detail and, where
something can be done, the exact command to run from the repository root. Checks marked
required are the prerequisites of the test levels; the command ends with exit code 3 when
one of them is missing. Nothing is installed, started or changed.

The Slicer binary is resolved in the same order as ``scripts/slicer_env.sh``: ``SLICER_BIN``
from the environment, then from ``.env.local``, then ``Slicer`` on ``PATH``, then the newest
``~/opt/Slicer-*/Slicer``. Slicer is not started; its version is read from the folder name.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import shutil
import socket
import sys
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

import typer

from mri_robot_cli.checkout import (
    LOCATION_DEFAULTS,
    Location,
    find_checkout,
    installed_checkout,
    read_env_local,
    resolve_location,
)
from mri_robot_cli.console import EXIT_NOT_OK, JsonOption, emit, handled
from mri_robot_core.clock import clock_discipline

__all__ = [
    "BRIDGE_PORT",
    "SERVICE_PORT",
    "Check",
    "DoctorContext",
    "check_port",
    "doctor_command",
    "resolve_slicer",
    "robot_owner",
    "run_checks",
    "service_owner",
]

SERVICE_PORT: Final = 8765
BRIDGE_PORT: Final = 8766

PRESENT: Final = "present"
MISSING: Final = "missing"
WARNING: Final = "warning"

_SYSTEM_FIX: Final = "sudo scripts/install_system_deps.sh"
_BOOTSTRAP_FIX: Final = "make bootstrap"
_SLICER_FIX: Final = (
    "scripts/dev/fetch_slicer.sh    # then put SLICER_BIN=<the path it prints> in .env.local"
)
_PIN: Final = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s\\;]+)")
_VERSION_TAG: Final = re.compile(r"<version>\s*([^<\s]+)\s*</version>")
_SLICER_VERSION: Final = re.compile(r"Slicer-(\d+(?:\.\d+)+)")


@dataclass(frozen=True)
class Check:
    """One finding. ``fix`` is the command that resolves it, or ``None`` when there is
    nothing to run. ``required`` marks a prerequisite of a test level."""

    id: str
    title: str
    status: str
    detail: str
    fix: str | None = None
    required: bool = True


@dataclass(frozen=True)
class DoctorContext:
    """Where the checks look. Every field has the real location as its default, so a test
    can point one of them somewhere else."""

    environ: Mapping[str, str] = field(default_factory=lambda: dict(os.environ))
    checkout: Path | None = field(default_factory=lambda: find_checkout() or installed_checkout())
    user_home: Path = field(default_factory=Path.home)
    ros_dir: Path = Path("/opt/ros/humble")
    python_version: tuple[int, int, int] = field(default_factory=lambda: sys.version_info[:3])
    python_prefix: Path = field(default_factory=lambda: Path(sys.prefix))
    python_base_prefix: Path = field(default_factory=lambda: Path(sys.base_prefix))
    source_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])
    port_in_use: Callable[[int], bool] | None = None

    def location(self, name: str) -> Location:
        """Resolve an environment location against this context and nothing else."""
        return resolve_location(name, self.environ, read_env_local(self.checkout))

    def which(self, program: str) -> str | None:
        """Find ``program`` on this context's ``PATH``."""
        return shutil.which(program, path=self.environ.get("PATH", os.defpath))


# --------------------------------------------------------------------------------------
# Python
# --------------------------------------------------------------------------------------


def _check_python(context: DoctorContext) -> Check:
    major, minor, patch = context.python_version
    text = f"Python {major}.{minor}.{patch} ({sys.executable})"
    if (3, 10) <= (major, minor) < (3, 13):
        return Check("python", "Python", PRESENT, text)
    return Check(
        "python",
        "Python",
        MISSING,
        f"{text}; the project needs 3.10 to 3.12 and is tested on 3.10",
        _BOOTSTRAP_FIX,
    )


def _check_environment(context: DoctorContext) -> Check:
    title = "Isolated Python environment"
    prefix = context.python_prefix
    if prefix == context.python_base_prefix:
        return Check(
            "python_environment",
            title,
            MISSING,
            "this interpreter is not a virtual environment; the project never installs "
            "into the system Python",
            _BOOTSTRAP_FIX,
        )
    if context.checkout is not None and context.checkout.resolve() in prefix.resolve().parents:
        return Check(
            "python_environment",
            title,
            WARNING,
            f"{prefix} is inside the repository tree; build it outside by setting "
            "CORTEXNAV_VENV in .env.local",
            _BOOTSTRAP_FIX,
            required=False,
        )
    return Check("python_environment", title, PRESENT, str(prefix))


def _locked_versions(lock: Path) -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in lock.read_text(encoding="utf-8").splitlines():
        found = _PIN.match(line)
        if found:
            pins[found.group(1)] = found.group(2)
    return pins


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _check_packages(context: DoctorContext) -> Check:
    title = "Python packages"
    lock = None if context.checkout is None else context.checkout / "requirements.lock"
    if lock is None or not lock.is_file():
        version = importlib.metadata.version("cortexnav")
        return Check(
            "python_packages",
            title,
            WARNING,
            f"cortexnav {version} is installed; no requirements.lock to compare with outside "
            "a checkout",
            required=False,
        )
    absent: list[str] = []
    different: list[str] = []
    pins = _locked_versions(lock)
    for name, pinned in sorted(pins.items()):
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            absent.append(name)
            continue
        if _canonical(installed) != _canonical(pinned):
            different.append(f"{name} {installed} (locked {pinned})")
    if absent or different:
        problems = [f"not installed: {', '.join(absent[:6])}"] if absent else []
        problems += [f"other version: {', '.join(different[:6])}"] if different else []
        return Check(
            "python_packages",
            title,
            MISSING,
            f"{len(absent) + len(different)} of {len(pins)} locked packages differ; "
            + "; ".join(problems),
            _BOOTSTRAP_FIX,
        )
    # An editable install keeps running the folder it was installed from, also after the
    # checkout was moved or reached through another path; its commands then use other code
    # or stop working once that folder is gone.
    source = context.source_dir.resolve()
    if context.checkout is not None and source != (context.checkout / "src").resolve():
        return Check(
            "python_packages",
            title,
            MISSING,
            f"the environment runs the project from {source}, not from this checkout",
            _BOOTSTRAP_FIX,
        )
    return Check(
        "python_packages", title, PRESENT, f"all {len(pins)} packages match requirements.lock"
    )


# --------------------------------------------------------------------------------------
# ROS 2, MoveIt, UR, the workspace
# --------------------------------------------------------------------------------------


def _ros_package_version(context: DoctorContext, package: str) -> str | None:
    """Version of an installed ROS package, from its ``package.xml``; ``None`` if absent."""
    manifest = context.ros_dir / "share" / package / "package.xml"
    try:
        found = _VERSION_TAG.search(manifest.read_text(encoding="utf-8"))
    except OSError:
        return None
    return found.group(1) if found else "unknown version"


def _check_ros(context: DoctorContext) -> Check:
    setup = context.ros_dir / "setup.bash"
    if setup.is_file():
        version = _ros_package_version(context, "rclcpp")
        detail = f"{context.ros_dir}" + (f", rclcpp {version}" if version else "")
        return Check("ros2_humble", "ROS 2 Humble", PRESENT, detail)
    return Check("ros2_humble", "ROS 2 Humble", MISSING, f"{setup} does not exist", _SYSTEM_FIX)


def _check_ros_packages(
    context: DoctorContext, check_id: str, title: str, packages: tuple[str, ...]
) -> Check:
    versions = {name: _ros_package_version(context, name) for name in packages}
    absent = [name for name, version in versions.items() if version is None]
    if absent:
        return Check(check_id, title, MISSING, f"not installed: {', '.join(absent)}", _SYSTEM_FIX)
    listed = ", ".join(f"{name} {version}" for name, version in versions.items())
    return Check(check_id, title, PRESENT, listed)


def _check_colcon(context: DoctorContext) -> Check:
    found = context.which("colcon")
    if found:
        return Check("colcon", "colcon", PRESENT, found)
    return Check("colcon", "colcon", MISSING, "colcon is not on PATH", _SYSTEM_FIX)


def _check_workspace(context: DoctorContext) -> Check:
    title = "Built robot workspace"
    prefix = context.location("CORTEXNAV_ROS_PREFIX")
    install = (prefix.path or Path(LOCATION_DEFAULTS["CORTEXNAV_ROS_PREFIX"])) / "install"
    wanted = ("mri_robot_msgs", "mri_robot_description", "mri_robot_bridge", "mri_robot_bringup")
    absent = [name for name in wanted if not (install / name).is_dir()]
    if (install / "setup.bash").is_file() and not absent:
        return Check("robot_workspace", title, PRESENT, f"{install} (four packages installed)")
    what = f"not built: {', '.join(absent)}" if absent else "setup.bash is missing"
    return Check("robot_workspace", title, MISSING, f"{install}: {what}", "scripts/robot_build.sh")


# --------------------------------------------------------------------------------------
# Slicer and the display
# --------------------------------------------------------------------------------------


def resolve_slicer(context: DoctorContext) -> tuple[Path | None, str]:
    """Find the Slicer executable. Returns the path, or ``None``, and how it was decided."""
    configured = context.location("SLICER_BIN")
    if configured.value:
        candidate = Path(configured.value).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate, f"SLICER_BIN from {configured.source}"
        return None, (
            f"SLICER_BIN from {configured.source} is '{configured.value}', which is not an "
            "executable file"
        )
    on_path = context.which("Slicer")
    if on_path:
        return Path(on_path), "found on PATH"
    candidates = sorted(
        (
            path
            for path in (context.user_home / "opt").glob("Slicer-*/Slicer")
            if path.is_file() and os.access(path, os.X_OK)
        ),
        key=lambda path: [int(part) for part in re.findall(r"\d+", path.parent.name)],
    )
    if candidates:
        return candidates[-1], f"newest build under {context.user_home / 'opt'}"
    return None, "SLICER_BIN is not set, Slicer is not on PATH and ~/opt holds no Slicer-* build"


def _check_slicer(context: DoctorContext) -> Check:
    binary, how = resolve_slicer(context)
    if binary is None:
        return Check("slicer", "3D Slicer", MISSING, how, _SLICER_FIX)
    version = _SLICER_VERSION.search(str(binary))
    named = f"version {version.group(1)} by its folder name" if version else "version not in path"
    return Check("slicer", "3D Slicer", PRESENT, f"{binary} ({how}; {named})")


def _check_xvfb(context: DoctorContext) -> Check:
    found = context.which("Xvfb")
    if found:
        return Check("xvfb", "Virtual display (Xvfb)", PRESENT, found)
    return Check(
        "xvfb",
        "Virtual display (Xvfb)",
        MISSING,
        "Xvfb is not on PATH; the Slicer tests and headless RViz need it",
        _SYSTEM_FIX,
    )


def _check_display(context: DoctorContext) -> Check:
    title = "Desktop display"
    display = context.environ.get("DISPLAY")
    if display:
        return Check("display", title, PRESENT, f"DISPLAY={display}", required=False)
    return Check(
        "display",
        title,
        WARNING,
        "DISPLAY is not set: interactive Slicer and RViz windows cannot open; tests and "
        "captures use Xvfb and are not affected",
        required=False,
    )


def _check_capture_tools(context: DoctorContext) -> Check:
    title = "Screenshot and recording tools"
    tools = ("xdotool", "import", "ffmpeg", "ffprobe")
    absent = [name for name in tools if context.which(name) is None]
    if absent:
        return Check(
            "capture_tools", title, MISSING, f"not on PATH: {', '.join(absent)}", _SYSTEM_FIX
        )
    return Check("capture_tools", title, PRESENT, ", ".join(tools))


# --------------------------------------------------------------------------------------
# Ports and the clock
# --------------------------------------------------------------------------------------


def _port_in_use(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def service_owner(home: Path, port: int) -> str | None:
    """Describe the recorded CortexNav service when it is the one on ``port``."""
    try:
        record = json.loads((home / "service.json").read_text(encoding="utf-8"))
        pid, recorded_port = int(record["pid"]), int(record["port"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if recorded_port == port and _process_alive(pid):
        return f"the CortexNav service (process {pid})"
    return None


def robot_owner(home: Path, port: int) -> str | None:
    """Describe the recorded robot stack when it is the one on ``port``."""
    try:
        text = (home / "run" / "robot_stack.env").read_text(encoding="utf-8")
    except OSError:
        return None
    record = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
    try:
        group, recorded_port = int(record["ROBOT_STACK_PGID"]), int(record["ROBOT_STACK_PORT"])
    except (KeyError, ValueError):
        return None
    if recorded_port == port and _process_alive(group):
        domain = record.get("ROBOT_STACK_DOMAIN", "?")
        return f"the CortexNav robot stack (process group {group}, ROS domain {domain})"
    return None


def check_port(
    context: DoctorContext,
    port: int,
    role: str,
    owner: Callable[[Path, int], str | None],
    variable: str,
) -> Check:
    """Report whether ``port`` on loopback is free, held by this project or by another program.

    ``owner`` looks in the state directory for a record of a process of this project on
    that port; ``variable`` names the setting that chooses another port.
    """
    check_id, title = f"port_{port}", f"Port {port} ({role})"
    probe = context.port_in_use or _port_in_use
    if not probe(port):
        return Check(check_id, title, PRESENT, "free on 127.0.0.1", required=False)
    home = context.location("CORTEXNAV_HOME").path
    owned = None if home is None else owner(home, port)
    if owned is not None:
        return Check(check_id, title, WARNING, f"in use by {owned}", "make down", required=False)
    return Check(
        check_id,
        title,
        WARNING,
        "in use by a process this project did not record; it is left alone",
        f"stop that process, or choose another port with {variable}",
        required=False,
    )


def _check_clock(_context: DoctorContext) -> Check:
    title = "Clock discipline"
    report = clock_discipline()
    error_ppm = report["disciplined_rate_error_ppm"]
    if report["nominal"] is None or error_ppm is None:
        return Check(
            "clock",
            title,
            WARNING,
            f"the kernel's clock adjustment could not be read; durations use {report['source']}",
            required=False,
        )
    if report["nominal"]:
        return Check(
            "clock",
            title,
            PRESENT,
            f"the disciplined clocks run within {abs(error_ppm):.0f} ppm of the hardware "
            f"rate; durations use {report['source']}",
            required=False,
        )
    return Check(
        "clock",
        title,
        WARNING,
        f"the kernel steers CLOCK_MONOTONIC and the wall clock by {error_ppm / 1e4:+.2f} % "
        f"(usual on some virtual machines). CortexNav measures with {report['source']}, which "
        "is not affected; other programs' timeouts and sleeps run at the steered rate",
        required=False,
    )


def _check_checkout(context: DoctorContext) -> Check:
    title = "Source checkout"
    if context.checkout is not None:
        return Check("checkout", title, PRESENT, str(context.checkout), required=False)
    return Check(
        "checkout",
        title,
        WARNING,
        "not inside a checkout: the benchmark, report and fixtures commands need one",
        "cd <the CortexNav repository>",
        required=False,
    )


# --------------------------------------------------------------------------------------
# The run
# --------------------------------------------------------------------------------------


def run_checks(context: DoctorContext | None = None) -> list[Check]:
    """Run every check and return the findings in a fixed order."""
    context = DoctorContext() if context is None else context
    return [
        _check_checkout(context),
        _check_python(context),
        _check_environment(context),
        _check_packages(context),
        _check_ros(context),
        _check_ros_packages(
            context, "moveit", "MoveIt 2", ("moveit_core", "moveit_ros_move_group")
        ),
        _check_ros_packages(context, "ur_description", "UR packages", ("ur_description",)),
        _check_ros_packages(
            context,
            "ros2_control",
            "ros2_control and controllers",
            (
                "controller_manager",
                "joint_trajectory_controller",
                "joint_state_broadcaster",
                "rmw_cyclonedds_cpp",
            ),
        ),
        _check_colcon(context),
        _check_workspace(context),
        _check_slicer(context),
        _check_xvfb(context),
        _check_display(context),
        _check_capture_tools(context),
        check_port(context, SERVICE_PORT, "service", service_owner, "CORTEXNAV_PORT"),
        check_port(context, BRIDGE_PORT, "robot bridge", robot_owner, "robot_up.sh --port"),
        _check_clock(context),
    ]


def _document(context: DoctorContext, checks: list[Check]) -> dict[str, Any]:
    names = ("CORTEXNAV_VENV", "CORTEXNAV_ROS_PREFIX", "CORTEXNAV_HOME", "SLICER_BIN")
    counts = {status: 0 for status in (PRESENT, MISSING, WARNING)}
    for check in checks:
        counts[check.status] += 1
    return {
        "checks": [asdict(check) for check in checks],
        "locations": {name: asdict(context.location(name)) for name in names},
        "counts": counts,
        "required_missing": [c.id for c in checks if c.required and c.status == MISSING],
    }


def _lines(document: Mapping[str, Any]) -> list[str]:
    lines = ["CortexNav doctor (nothing is installed, started or changed)"]
    for check in document["checks"]:
        lines.append(f"  [{check['status']:<7}] {check['title']}: {check['detail']}")
        if check["fix"] and check["status"] != PRESENT:
            lines.append(f"            fix: {check['fix']}")
    lines.append("locations (environment, then .env.local, then the default):")
    for name, entry in document["locations"].items():
        lines.append(f"  {name} = {entry['value'] or '(not set)'}  [{entry['source']}]")
    counts = document["counts"]
    lines.append(
        f"summary: {counts[PRESENT]} present, {counts[MISSING]} missing, "
        f"{counts[WARNING]} warning(s)"
    )
    missing = document["required_missing"]
    if missing:
        lines.append(f"required and missing: {', '.join(missing)}")
        lines.append("Run the fix commands from the repository root, then run doctor again.")
    return lines


def doctor_command(json_mode: JsonOption = False) -> None:
    """Report what the development environment has and what it lacks.

    Checks the Python environment against requirements.lock, ROS 2 Humble, MoveIt 2, the
    UR and ros2_control packages, colcon, the built robot workspace, the Slicer binary, the
    displays, the screenshot tools, the service and bridge ports and the clock discipline.
    Each missing item comes with the exact command that fixes it. Exit code 3 when a
    required item is missing.
    """
    with handled(json_mode):
        context = DoctorContext()
        document = _document(context, run_checks(context))
        emit(json_mode, document, _lines(document))
        if document["required_missing"]:
            raise typer.Exit(EXIT_NOT_OK)
