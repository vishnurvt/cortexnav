"""The service process and the robot stack of one suite.

Both are the real programs: ``python -m mri_robot_service`` and the stack that
``scripts/robot_up.sh`` starts (ros2_control mock hardware, MoveIt 2 and the bridge). They
run on the ports and the ROS domain the benchmark manifest sets aside, with a state
directory inside the suite's work directory. Whatever was started here is stopped when the
bench closes, also after an error. A crash is a crash: :meth:`LiveBench.kill_service` and
:meth:`LiveBench.kill_stack` end processes with SIGKILL.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import signal
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Final, TypeVar

import numpy as np

from benchmarks.context import SuiteBlockedError, SuiteContext
from benchmarks.live.kinematics import PointerChain
from benchmarks.manifest import REPOSITORY_ROOT
from benchmarks.metrics import Array
from mri_robot_cli.demo.client import ServiceClient, wait_until
from mri_robot_cli.demo.interrupts import DemoInterruptedError, InterruptGuard
from mri_robot_cli.demo.processes import (
    HOST,
    RobotStack,
    ServiceProcess,
    domain_in_use,
    group_alive,
    port_in_use,
)
from mri_robot_cli.doctor import DoctorContext, run_checks
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_service.bridge_client import BridgeClient, BridgeEvent

__all__ = [
    "MANIFESTS",
    "LiveBench",
    "as_matrix",
    "largest_change",
    "load_average",
    "process_exists",
    "refusal",
    "require_robot_stack",
]

T = TypeVar("T")

MANIFESTS: Final = REPOSITORY_ROOT / "fixtures" / "manifests"
_NEEDS: Final = ("ros2_humble", "moveit", "ur_description", "ros2_control", "robot_workspace")
_READY_TIMEOUT_S: Final = 90.0


def require_robot_stack() -> None:
    """Raise :class:`SuiteBlockedError` naming everything the robot stack needs and lacks."""
    checks = {check.id: check for check in run_checks(DoctorContext(checkout=REPOSITORY_ROOT))}
    missing = [checks[name] for name in _NEEDS if checks[name].status == "missing"]
    if missing:
        raise SuiteBlockedError(
            "the robot stack cannot run here. "
            + " ".join(f"{check.title}: {check.detail}." for check in missing)
        )


def process_exists(pid: int) -> bool:
    """True while a process with this id runs; one that ended and awaits its parent does not."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return text.rpartition(")")[2].split()[0] != "Z"


def load_average() -> float | None:
    """The one-minute load average of the machine, or ``None`` where it has none."""
    return os.getloadavg()[0] if hasattr(os, "getloadavg") else None


def largest_change(before: Mapping[str, float], after: Mapping[str, float]) -> float:
    """The largest change of a joint between two readings, in radians."""
    return max(abs(after[name] - value) for name, value in before.items())


def refusal(call: Callable[[], object]) -> CortexNavError | None:
    """The structured error a request was refused with, or ``None`` when it was accepted."""
    try:
        call()
    except CortexNavError as error:
        return error
    return None


class LiveBench:
    """Real processes for one suite. Use it as a context manager."""

    def __init__(self, context: SuiteContext, name: str) -> None:
        self.settings = context.manifest.live_stack
        self.root = context.work_dir / name
        self.home = self.root / "home"
        self.data = self.root / "data"
        """A folder the service may read: altered inputs are written here."""
        self.guard = InterruptGuard()
        self.service = ServiceProcess(self.home, self.guard)
        self.stack = RobotStack(REPOSITORY_ROOT, self.home, self.guard)
        self._work_dir = context.work_dir
        self._client: ServiceClient | None = None
        self._bridge: BridgeClient | None = None
        self._chain: PointerChain | None = None
        self._finished: set[str] = set()

    # ------------------------------------------------------------------ life

    def __enter__(self) -> LiveBench:
        require_robot_stack()
        self._require_free()
        shutil.rmtree(self.root, ignore_errors=True)
        self.home.mkdir(parents=True)
        self.data.mkdir()
        self.guard.__enter__()
        try:
            self.start_stack()
            self.start_service()
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Stop what was started here. A signal becomes ``KeyboardInterrupt`` at the end."""
        self.guard.ignore()
        problems = []
        for what, stop in (
            ("the service", self._end_service),
            ("the robot stack", self._end_stack),
        ):
            try:
                stop()
            except CortexNavError as error:
                problems.append(f"{what}: {error.message}")
        self.guard.__exit__(None, None, None)
        if isinstance(exc, DemoInterruptedError):
            raise KeyboardInterrupt(str(exc)) from exc
        if problems and exc is None:
            raise CortexNavError(
                ErrorCode.INVALID_STATE, "Cleaning up failed: " + "; ".join(problems), "benchmark"
            )

    def _require_free(self) -> None:
        for port in (self.settings.service_port, self.settings.bridge_port):
            if port_in_use(port):
                raise CortexNavError(
                    ErrorCode.INVALID_STATE,
                    f"Port {port}, which the benchmarks use, is taken by another process.",
                    f"port:{port}",
                    recoverable=True,
                )
        if domain_in_use(self.settings.ros_domain):
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"ROS domain {self.settings.ros_domain}, which the benchmarks use, is taken.",
                "ros_domain",
                recoverable=True,
            )

    def _end_service(self) -> None:
        self._drop_client()
        if self.service.started_here:
            self.service.stop()

    def _end_stack(self) -> None:
        if self._bridge is not None:
            self._bridge.close()
            self._bridge = None
        if self.stack.started_here:
            self.stack.stop()

    def _drop_client(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    # ------------------------------------------------------------------ the service

    @property
    def bridge_url(self) -> str:
        """Address of the robot bridge of this bench."""
        return f"http://{HOST}:{self.settings.bridge_port}"

    @property
    def api(self) -> ServiceClient:
        """The client of the running service."""
        if self._client is None:
            raise CortexNavError(
                ErrorCode.INVALID_STATE, "The service of the benchmark is not running.", "service"
            )
        return self._client

    def start_service(self) -> None:
        """Start the service on this bench's state directory and connect to it."""
        self.service.start(
            port=self.settings.service_port,
            data_roots=[self._work_dir],
            bridge_url=self.bridge_url,
        )
        self._client = ServiceClient(self.service.url)

    def stop_service(self) -> None:
        """Ask the service to stop, as an operator would, and wait for it."""
        self._drop_client()
        code = self.service.stop()
        if code != 0:
            raise CortexNavError(
                ErrorCode.INVALID_STATE, f"The service stopped with exit code {code}.", "service"
            )

    def kill_service(self) -> int:
        """End the service process with SIGKILL, as a crash would; returns its process id."""
        pid = self.service.pid
        if pid is None or not self.service.started_here:
            raise CortexNavError(
                ErrorCode.INVALID_STATE, "The benchmark started no service to kill.", "service"
            )
        os.kill(pid, signal.SIGKILL)
        self._drop_client()
        self.service.stop()  # The process is gone; this collects its exit status.
        return pid

    # ------------------------------------------------------------------ the robot

    @property
    def robot(self) -> BridgeClient:
        """The bridge's own client, for what the robot itself reports."""
        if self._bridge is None:
            self._bridge = BridgeClient(self.bridge_url)
        return self._bridge

    @property
    def chain(self) -> PointerChain:
        """Kinematics of the description the running robot loaded, checked by its hash."""
        if self._chain is None:
            model = self.robot.robot_model()
            urdf = self.stack.urdf()
            if hashlib.sha256(urdf.encode("utf-8")).hexdigest() != model.urdf_sha256:
                raise CortexNavError(
                    ErrorCode.ROBOT_NOT_READY,
                    "The running robot loaded another description than the one in the sources.",
                    "robot_description",
                )
            self._chain = PointerChain(urdf, model.base_frame, model.tip_frame)
        return self._chain

    def start_stack(self) -> None:
        """Start the robot stack and wait until it reports ready."""
        self.stack.start(
            domain=self.settings.ros_domain,
            port=self.settings.bridge_port,
            timeout_s=self.settings.robot_start_timeout_s,
            display=None,
        )

    def stop_stack(self) -> None:
        """Stop the robot stack in order."""
        self.finished_plans()
        self._end_stack()

    def kill_stack(self) -> int:
        """End every process of the stack with SIGKILL; returns the process group's id."""
        record = self.stack.record
        if record is None or not self.stack.started_here:
            raise CortexNavError(
                ErrorCode.INVALID_STATE, "The benchmark started no robot to kill.", "robot_stack"
            )
        self.finished_plans()
        os.killpg(record.pgid, signal.SIGKILL)
        wait_until(
            lambda: not group_alive(record.pgid),
            timeout_s=20.0,
            what="the killed robot stack to be gone",
            affected="robot_stack",
        )
        if self._bridge is not None:
            self._bridge.close()
            self._bridge = None
        return record.pgid

    def restart_stack(self) -> None:
        """Bring the stack back after it was stopped or killed, and wait until it is usable."""
        if self.stack.started_here:
            self.stack.stop()  # Removes the record a killed stack left behind.
        self.start_stack()

    def fresh_robot(self, project_id: str) -> None:
        """Start the robot stack again, which puts the robot back at its initial pose.

        An obstacle that is added above the phantom would otherwise touch a pointer that
        still stands there, and the start of the motion would be refused instead of its goal.
        """
        self.finished_plans()
        self.restart_stack()
        self.wait_ready(project_id)

    def heal(self) -> None:
        """Make sure both processes run, whatever the scenario before did or how it ended."""
        if not port_in_use(self.settings.bridge_port):
            self.restart_stack()
        if not port_in_use(self.settings.service_port):
            if self.service.started_here:
                self._drop_client()
                with contextlib.suppress(CortexNavError):
                    self.service.stop()
            self.start_service()

    def joints(self) -> dict[str, float]:
        """The joint angles the robot reports now, in radians."""
        state = self.robot.state()
        return dict(zip(state.joint_names, state.joint_positions, strict=True))

    def tip(self) -> Array:
        """``T_base_link_from_pointer_tip`` from the reported joints and the description."""
        return self.chain.tip(self.joints())

    def moving(self) -> bool:
        """True while the bridge says that a motion runs or is being stopped."""
        return self.robot.state().execution.state.value in ("EXECUTING", "STOPPING")

    def rest_change(self, seconds: float) -> float:
        """The largest joint change over ``seconds``, in radians; zero for a robot at rest."""
        before = self.joints()
        time.sleep(seconds)
        return largest_change(before, self.joints())

    def robot_events(self, after: int = 0) -> list[BridgeEvent]:
        """The bridge's own events after a sequence number."""
        found: list[BridgeEvent] = []
        while True:
            page = self.robot.events(after)
            found.extend(page.events)
            if not page.more or not page.events:
                return found
            after = page.events[-1].seq

    def motions_started(self, after: int = 0, plan_id: str | None = None) -> int:
        """How many motions the bridge has started, of one bridge plan or of any."""
        return sum(
            event.type == "EXECUTION_STARTED" and plan_id in (None, event.plan_id)
            for event in self.robot_events(after)
        )

    def finished_plans(self) -> set[str]:
        """Bridge plan ids whose motion the bridge itself reported as succeeded.

        The bridge keeps its events only while it runs. What this bench saw before a stack
        was ended is remembered.
        """
        self._finished |= {
            str(event.plan_id)
            for event in self.robot_events()
            if event.type == "EXECUTION_FINISHED"
            and event.state is not None
            and event.state.value == "SUCCEEDED"
        }
        return set(self._finished)

    def wait_ready(self, project_id: str) -> None:
        """Wait until the service sees the robot again."""
        wait_until(
            lambda: self.api.get(f"/projects/{project_id}/robot")["ready"],
            timeout_s=_READY_TIMEOUT_S,
            what="the service to see the robot ready",
            affected="robot",
        )


def as_matrix(rows: Sequence[Sequence[float]]) -> Array:
    """A 4x4 matrix from the rows of a document."""
    return np.array(rows, dtype=np.float64)
