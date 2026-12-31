"""The two processes the demonstration needs: the service and the robot stack.

Each is used as it is when it already runs on the chosen state directory, and started
otherwise. Both leave their usual records there (``service.json`` and
``run/robot_stack.env``), so ``make down`` can stop them too. Only what was started here is
stopped here.

The robot stack is started, stopped and photographed by the project's own scripts.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from mri_robot_cli.checkout import location
from mri_robot_cli.demo.client import ServiceClient, wait_until
from mri_robot_cli.demo.interrupts import InterruptGuard
from mri_robot_cli.serve_cmd import service_environment
from mri_robot_core.clock import monotonic_ns, s_to_ns
from mri_robot_core.errors import CortexNavError, ErrorCode

__all__ = [
    "RobotStack",
    "ServiceProcess",
    "StackRecord",
    "choose_domain",
    "choose_port",
    "domain_in_use",
    "group_alive",
    "port_in_use",
    "recorded_stack",
]

HOST: Final = "127.0.0.1"
_SERVICE_START_TIMEOUT_S: Final = 60.0
_SERVICE_STOP_TIMEOUT_S: Final = 60.0
_SCRIPT_TIMEOUT_S: Final = 120.0
_RECORD_GRACE_S: Final = 15.0
_HIGHEST_DOMAIN: Final = 101
_TEST_DOMAIN: Final = 78
"""Left to the test suites, which start their own stack there."""
_DDS_PORT_BASE: Final = 7400
_DDS_DOMAIN_GAIN: Final = 250


# --------------------------------------------------------------------------------------
# Ports, ROS domains and process records
# --------------------------------------------------------------------------------------


def port_in_use(port: int) -> bool:
    """True when something listens on this loopback port."""
    try:
        with socket.create_connection((HOST, port), timeout=0.5):
            return True
    except OSError:
        return False


def choose_port(preferred: int, *, requested: int | None, what: str, taken: int = 0) -> int:
    """The port to use: the requested one, else the preferred one, else any free one.

    A requested port that is in use is an error, because the user named it; ``taken`` is a
    port already promised to another process.
    """
    if requested is not None:
        if port_in_use(requested):
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"Port {requested}, asked for the {what}, is in use by another process.",
                f"port:{requested}",
                recoverable=True,
                action="Choose another port, or leave the option out to have a free one chosen.",
            )
        return requested
    if preferred != taken and not port_in_use(preferred):
        return preferred
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind((HOST, 0))
            free = int(probe.getsockname()[1])
        if free != taken:
            return free


def domain_in_use(domain: int, udp_table: Path = Path("/proc/net/udp")) -> bool:
    """True when a process on this machine takes part in a ROS domain.

    DDS gives every domain its own range of 250 UDP ports, starting at 7400 + 250 times the
    domain; a bound port in the range means that the domain is in use.
    """
    first = _DDS_PORT_BASE + _DDS_DOMAIN_GAIN * domain
    try:
        lines = udp_table.read_text(encoding="ascii").splitlines()[1:]
    except OSError:
        return False
    ports = (int(line.split()[1].rsplit(":", 1)[1], 16) for line in lines if line.strip())
    return any(first <= port < first + _DDS_DOMAIN_GAIN for port in ports)


def choose_domain(preferred: int, *, requested: int | None) -> int:
    """The ROS domain to use, chosen by the same rule as :func:`choose_port`."""
    if requested is not None:
        if domain_in_use(requested):
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"ROS domain {requested} is in use by another process on this machine; a "
                "second robot stack there would mix with it.",
                "ros_domain",
                recoverable=True,
                action="Choose another domain, or leave the option out to have a free one chosen.",
            )
        return requested
    for domain in range(preferred, _HIGHEST_DOMAIN + 1):
        if domain != _TEST_DOMAIN and not domain_in_use(domain):
            return domain
    raise CortexNavError(
        ErrorCode.INVALID_STATE,
        f"No free ROS domain was found from {preferred} to {_HIGHEST_DOMAIN}.",
        "ros_domain",
        recoverable=True,
        action="Stop a ROS 2 system that is no longer needed.",
    )


def _stat_fields(pid: int) -> list[str] | None:
    """The fields of ``/proc/<pid>/stat`` after the command name, or ``None``."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return text.rpartition(")")[2].split()


def group_alive(pgid: int) -> bool:
    """True while a process that has not exited belongs to this process group."""
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            fields = _stat_fields(int(entry.name))
            if fields is not None and fields[0] != "Z" and int(fields[2]) == pgid:
                return True
    return False


@dataclass(frozen=True)
class StackRecord:
    """What ``robot_up.sh`` recorded about the stack it started."""

    pgid: int
    port: int
    domain: int
    rviz: bool
    display: str


def recorded_stack(home: Path) -> StackRecord | None:
    """The robot stack recorded on a state directory, or ``None`` when none is running.

    The group leader's start time must be the recorded one, so a process id that was
    given to another program is not mistaken for the stack.
    """
    try:
        text = (home / "run" / "robot_stack.env").read_text(encoding="utf-8")
    except OSError:
        return None
    values = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
    try:
        pgid = int(values["ROBOT_STACK_PGID"])
        record = StackRecord(
            pgid=pgid,
            port=int(values["ROBOT_STACK_PORT"]),
            domain=int(values["ROBOT_STACK_DOMAIN"]),
            rviz=values.get("ROBOT_STACK_RVIZ") == "true",
            display=values.get("ROBOT_STACK_DISPLAY", ""),
        )
        started_ticks = values["ROBOT_STACK_START_TICKS"]
    except (KeyError, ValueError):
        return None
    fields = _stat_fields(pgid)
    if fields is None or fields[0] == "Z" or fields[19] != started_ticks:
        return None
    return record


# --------------------------------------------------------------------------------------
# The service
# --------------------------------------------------------------------------------------


class ServiceProcess:
    """The service on one state directory: found running, or started here."""

    def __init__(self, home: Path, guard: InterruptGuard) -> None:
        self.home = home
        self.url = ""
        self.port = 0
        self.pid: int | None = None
        self._guard = guard
        self._process: subprocess.Popen[bytes] | None = None

    @property
    def log_path(self) -> Path:
        """Where the output of a service started here goes."""
        return self.home / "logs" / "demo_service_output.log"

    @property
    def started_here(self) -> bool:
        """True while a service that this object started has not been stopped by it."""
        return self._process is not None

    def _runtime(self) -> tuple[int, int, str] | None:
        """Process id, port and URL from ``service.json``, or ``None``."""
        try:
            record = json.loads((self.home / "service.json").read_text(encoding="utf-8"))
            return int(record["pid"]), int(record["port"]), str(record["url"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _adopt(self, runtime: tuple[int, int, str]) -> None:
        self.pid, self.port, self.url = runtime

    def find_running(self) -> bool:
        """Use the service that already runs on this state directory, if there is one."""
        runtime = self._runtime()
        if runtime is None or not port_in_use(runtime[1]):
            return False
        client = ServiceClient(runtime[2])
        try:
            if client.get("/health")["pid"] != runtime[0]:
                return False
        except CortexNavError:
            return False
        finally:
            client.close()
        self._adopt(runtime)
        return True

    def start(self, *, port: int, data_roots: Sequence[Path], bridge_url: str) -> None:
        """Start ``python -m mri_robot_service`` and wait until it answers."""
        environment = service_environment(
            home=self.home, port=port, data_roots=list(data_roots), bridge_url=bridge_url
        )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._guard.deferred(), self.log_path.open("ab") as output:
            # A session of its own: a Ctrl+C in the terminal reaches this command only,
            # which then stops the service in order.
            self._process = subprocess.Popen(
                [sys.executable, "-m", "mri_robot_service"],
                env=environment,
                cwd=self.home,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        process = self._process

        def published() -> tuple[int, int, str] | None:
            if process.poll() is not None:
                raise CortexNavError(
                    ErrorCode.INVALID_STATE,
                    f"The service ended with exit code {process.returncode} while starting: "
                    f"{self._last_output()}",
                    "service",
                    action="Read CORTEXNAV_HOME/logs/demo_service_output.log.",
                )
            runtime = self._runtime()
            return runtime if runtime is not None and runtime[0] == process.pid else None

        self._adopt(
            wait_until(
                published,
                timeout_s=_SERVICE_START_TIMEOUT_S,
                what="the service to start",
                affected="service",
            )
        )

    def _last_output(self) -> str:
        with contextlib.suppress(OSError):
            lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if lines:
                return lines[-1][:400]
        return "it wrote nothing"

    def stop(self) -> int:
        """Ask a service started here to stop, wait for it and return its exit code.

        Raises ``CortexNavError`` when it had to be killed.
        """
        process = self._process
        if process is None:
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                "The demonstration did not start this service and does not stop it.",
                "service",
            )
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        try:
            code = process.wait(timeout=_SERVICE_STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            self._process = None
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"The service did not stop within {_SERVICE_STOP_TIMEOUT_S:g} s and was killed.",
                "service",
            ) from None
        self._process = None
        return code


# --------------------------------------------------------------------------------------
# The robot stack
# --------------------------------------------------------------------------------------


class RobotStack:
    """The robot stack of one state directory, handled by the project's scripts."""

    def __init__(self, checkout: Path, home: Path, guard: InterruptGuard) -> None:
        self.record: StackRecord | None = None
        self.started_here = False
        self.display_environment: dict[str, str] = {}
        """Variables for a screen of the caller's; RViz then draws there."""
        self._checkout = checkout
        self._home = home
        self._guard = guard

    def _environment(self) -> dict[str, str]:
        environment = {**os.environ, **self.display_environment}
        environment["CORTEXNAV_HOME"] = str(self._home)
        prefix = location("CORTEXNAV_ROS_PREFIX", root=self._checkout).path
        if prefix is not None:
            environment["CORTEXNAV_ROS_PREFIX"] = str(prefix)
        return environment

    def _run(
        self, script: str, *arguments: str, timeout_s: float = _SCRIPT_TIMEOUT_S
    ) -> tuple[int, str, str]:
        """Run a script of the checkout; returns its exit code, output and error output."""
        with self._guard.deferred():
            process = subprocess.Popen(
                ["bash", str(self._checkout / script), *arguments],
                cwd=self._checkout,
                env=self._environment(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                start_new_session=True,
            )
        try:
            output, errors = process.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"{script} did not finish within {timeout_s:g} s.",
                f"script:{script}",
            ) from exc
        finally:
            if process.poll() is None:
                self._end_script(process)
        return process.returncode, output, errors

    def _end_script(self, process: subprocess.Popen[str]) -> None:
        """End a script that is still running after an interrupt or a time limit.

        The start script launches the stack a moment before it records it. It is given
        that moment, so that the stop script afterwards finds what to stop.
        """
        with self._guard.deferred():
            record = self._home / "run" / "robot_stack.env"
            deadline = monotonic_ns() + s_to_ns(_RECORD_GRACE_S)
            while self.started_here and not record.is_file() and monotonic_ns() < deadline:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=0.1)
                    break
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            process.wait()

    def find_running(self) -> bool:
        """Use the stack that already runs on this state directory, if there is one."""
        self.record = recorded_stack(self._home)
        return self.record is not None

    def start(self, *, domain: int, port: int, timeout_s: int, display: str | None) -> None:
        """Start the stack with ``scripts/robot_up.sh`` and wait until it is ready.

        ``display`` is the option for RViz: ``--headless-display``, ``--rviz`` or ``None``.
        """
        arguments = ["--domain", str(domain), "--port", str(port), "--timeout", str(timeout_s)]
        if display is not None:
            arguments.append(display)
        self.started_here = True
        code, output, errors = self._run(
            "scripts/robot_up.sh", *arguments, timeout_s=timeout_s + _SCRIPT_TIMEOUT_S
        )
        self.record = recorded_stack(self._home)
        if code != 0 or self.record is None:
            reason = next(
                (line for line in errors.splitlines() if line.startswith("robot_up:")),
                (errors or output).strip().splitlines()[-1:] or ["it printed nothing"],
            )
            raise CortexNavError(
                ErrorCode.ROBOT_NOT_READY,
                f"scripts/robot_up.sh ended with exit code {code}: {reason}",
                "robot_stack",
                action="Read the newest CORTEXNAV_HOME/logs/robot_stack_*.log.",
            )

    def stop(self) -> None:
        """Stop a stack that was started here and make sure that nothing of it is left."""
        record = recorded_stack(self._home) or self.record
        code, output, errors = self._run("scripts/robot_down.sh")
        if code != 0 or (record is not None and group_alive(record.pgid)):
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"scripts/robot_down.sh ended with exit code {code} and left processes: "
                f"{(errors or output).strip()[-400:]}",
                "robot_stack",
                action="Run 'make down' with the same CORTEXNAV_HOME.",
            )
        self.started_here = False

    def urdf(self) -> str:
        """The processed robot description, printed the way the launch file makes it."""
        code, output, errors = self._run("scripts/robot/print_urdf.sh")
        if code != 0:
            raise CortexNavError(
                ErrorCode.ROBOT_NOT_READY,
                f"The robot description could not be printed: {errors.strip()[-400:]}",
                "robot_description",
                action="Build the robot workspace with scripts/robot_build.sh.",
            )
        return output

    def capture(self, output: Path) -> None:
        """Save a screenshot of the stack's RViz window as a PNG file."""
        code, _printed, errors = self._run("scripts/robot_capture_rviz.sh", str(output))
        if code != 0 or not output.is_file():
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"The RViz window could not be captured: {errors.strip()[-400:]}",
                "rviz",
                action="Read the newest CORTEXNAV_HOME/logs/robot_stack_*.log.",
            )
