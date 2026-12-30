"""Fixtures for the system tests: a real service process and the real robot stack.

The robot stack (ros2_control mock hardware, MoveIt 2, the bridge node and its HTTP adapter)
runs on ROS domain 78 and is started with ``scripts/robot_up.sh``. The service is started
as ``python -m mri_robot_service`` with a temporary home and talks to the stack's bridge.
The camera is the synthetic source of the tracking package. Nothing is mocked.

Some tests stop or kill the robot stack. They need a stack these tests started themselves:
a stack that was already running when the session began belongs to someone else and is
never stopped here, so those tests fail with a message instead.

What the session started is stopped when it ends: service processes by the service factory,
the robot stack by ``scripts/robot_down.sh``.

The projects use the test bench's workcell, which is the default one with a tracking age
limit of 1 s instead of 0.25 s, so that a processor saturated by other work does not end
plans and motions the tests need (see ``bench_workcell`` in
``tests/integration/live_support.py``). Distances, angles and every other threshold are the
default ones.

Every test in this folder gets the ``robot`` marker. Durations are read on the raw
monotonic clock, the clock the service and the bridge use.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tests" / "robot"))

from robot_measurement import ExecutionMeasurement, measure_execution  # noqa: E402
from robot_support import (  # noqa: E402
    BRIDGE_URL,
    PARK_POSE,
    TEST_DOMAIN,
    RobotClient,
    matrix_of,
    run_script,
    workcell_scene,
)
from urdf_fk import UrdfKinematics  # noqa: E402

FINISHED_JOB_STATES = ("SUCCEEDED", "FAILED", "CANCELLED", "INTERRUPTED")
ENDED_PLAN_STATES = ("SUCCEEDED", "STOPPED", "ABORTED")
MEASUREMENTS = pytest.StashKey[dict[str, Any]]()


def _load(name: str, path: Path) -> Any:
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_service_fixtures = _load(
    "cortexnav_service_fixtures", REPO_ROOT / "tests" / "integration" / "conftest.py"
)
_live = _load("cortexnav_live_support", REPO_ROOT / "tests" / "integration" / "live_support.py")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark every test of this folder as needing the robot stack."""
    here = Path(__file__).parent
    for item in items:
        if here in item.path.parents:
            item.add_marker(pytest.mark.robot)


def pytest_terminal_summary(terminalreporter: Any, config: pytest.Config) -> None:
    """Print the durations the tests measured."""
    measured = config.stash.get(MEASUREMENTS, {})
    if not measured:
        return
    terminalreporter.section("system measurements")
    for name in sorted(measured):
        terminalreporter.write_line(f"{name}: {json.dumps(measured[name], sort_keys=True)}")


@pytest.fixture(scope="session")
def measurements(request: pytest.FixtureRequest) -> dict[str, Any]:
    """Where tests record what they measured; printed at the end of the run."""
    return request.config.stash.setdefault(MEASUREMENTS, {})


# --------------------------------------------------------------------------------------
# The robot stack
# --------------------------------------------------------------------------------------


class RobotStack:
    """The robot stack on the test domain, and whether this session may stop it."""

    def __init__(self) -> None:
        self.url = BRIDGE_URL
        self.client = RobotClient(BRIDGE_URL)
        self.started_here = False

    def health(self) -> dict[str, Any] | None:
        """The bridge's health document, or ``None`` when nothing answers."""
        try:
            return self.client.get("/v1/health")
        except (OSError, AssertionError, ValueError):
            return None

    def up(self) -> None:
        """Start the stack and wait until it reports ready."""
        started = run_script(
            "scripts/robot_up.sh", "--domain", str(TEST_DOMAIN), "--timeout", "180"
        )
        if started.returncode != 0:
            pytest.fail(
                f"scripts/robot_up.sh failed with exit code {started.returncode}:\n"
                f"{started.stdout}\n{started.stderr}"
            )
        self.started_here = True

    def ensure_up(self) -> None:
        """Start the stack unless it answers already."""
        if self.health() is None:
            if self.started_here:
                self.down()  # clears the record of a stack that was killed
            self.up()

    def require_own(self) -> None:
        """Fail unless this session started the stack and may therefore stop it."""
        if not self.started_here:
            pytest.fail(
                "the robot stack was already running when the tests began; this test stops "
                "it, so the tests have to start it themselves. Stop it with "
                "scripts/robot_down.sh and run the tests again."
            )

    def down(self) -> None:
        """Stop the stack cleanly."""
        self.require_own()
        stopped = run_script("scripts/robot_down.sh")
        assert stopped.returncode == 0, f"robot_down.sh failed:\n{stopped.stdout}\n{stopped.stderr}"

    def kill(self) -> None:
        """End every process of the stack at once, as a crash would."""
        self.require_own()
        killed = run_script("tests/system/kill_robot_stack.sh")
        assert killed.returncode == 0, (
            f"the stack was not killed:\n{killed.stdout}\n{killed.stderr}"
        )


@pytest.fixture(scope="session")
def robot_stack() -> Iterator[RobotStack]:
    """The running robot stack on the test domain."""
    stack = RobotStack()
    health = stack.health()
    if health is None:
        stack.up()
    elif health["ros"]["domain_id"] != TEST_DOMAIN:
        pytest.fail(
            f"a robot stack is already serving {BRIDGE_URL} on ROS domain "
            f"{health['ros']['domain_id']}. Stop it with scripts/robot_down.sh; the tests "
            f"need domain {TEST_DOMAIN}."
        )
    try:
        yield stack
    finally:
        if stack.started_here:
            stopped = run_script("scripts/robot_down.sh")
            assert stopped.returncode == 0, (
                f"robot_down.sh failed:\n{stopped.stdout}\n{stopped.stderr}"
            )


@pytest.fixture
def robot(robot_stack: RobotStack) -> RobotClient:
    """The bridge's own HTTP client, with the stack up and nothing moving."""
    robot_stack.ensure_up()
    client = robot_stack.client
    if client.state()["execution"]["state"] in ("EXECUTING", "STOPPING"):
        client.stop("left running by an earlier test")
    client.wait_until_idle(60.0)
    return client


@pytest.fixture(scope="session")
def kinematics(robot_stack: RobotStack) -> UrdfKinematics:
    """Independent forward kinematics of the robot description the stack loaded."""
    robot_stack.ensure_up()
    printed = run_script("scripts/robot/print_urdf.sh")
    assert printed.returncode == 0, printed.stderr
    digest = hashlib.sha256(printed.stdout.encode("utf-8")).hexdigest()
    assert digest == robot_stack.client.get("/v1/robot_model")["urdf_sha256"], (
        "the stack is running a robot description that differs from the built sources"
    )
    return UrdfKinematics(printed.stdout)


# --------------------------------------------------------------------------------------
# The service
# --------------------------------------------------------------------------------------


@pytest.fixture
def services(tmp_path: Path) -> Iterator[Any]:
    """Starts service processes for one test and stops them afterwards."""
    factory = _service_fixtures.ServiceFactory(tmp_path)
    yield factory
    factory.close()


@pytest.fixture(scope="session")
def live() -> Any:
    """Builders for navigation projects and requests, shared with the integration tests."""
    return _live


@pytest.fixture(scope="session")
def expect_error() -> Callable[..., dict[str, Any]]:
    """The checker for structured error responses."""
    checker: Callable[..., dict[str, Any]] = _service_fixtures.assert_error
    return checker


@dataclass
class Bench:
    """One test's service, robot and helpers.

    Lengths are metres. ``T_base_link_from_phantom`` is the pose the simulated phantom was
    placed at: the reference the service's results are held against.
    """

    services: Any
    robot: RobotClient
    stack: RobotStack
    home: Path
    service: Any = None
    project_id: str = ""
    target_id: str = "T03"
    T_base_link_from_phantom: np.ndarray = field(default_factory=lambda: np.eye(4))
    _scene_count: int = 0

    def start_service(self) -> Any:
        """Start (or start again) the service on this test's home."""
        self.service = self.services.start(
            home=self.home, plain=True, CORTEXNAV_BRIDGE_URL=self.stack.url
        )
        return self.service

    def wait_until(self, condition: Callable[[], Any], *, timeout_s: float, what: str) -> Any:
        return _service_fixtures.wait_until(condition, timeout_s=timeout_s, what=what)

    # ---------------------------------------------------------------- the robot

    def park(self) -> None:
        """Move the robot to the park pose beside the workcell, in a scene without phantom.

        Every test starts from here, so its motion to the phantom is a real, long motion.
        """
        tip = matrix_of(self.robot.state()["T_base_link_from_pointer_tip"])
        if float(np.linalg.norm(tip[:3, 3] - PARK_POSE[:3, 3])) < 0.002:
            return
        self._scene_count += 1
        revision = f"system-park-{time.time_ns()}-{self._scene_count}"
        reply = self.robot.put_scene(workcell_scene(revision, None))
        assert reply.status == 200, reply.body
        self.robot.move_to(PARK_POSE)

    # ---------------------------------------------------------------- the project

    def project(
        self,
        name: str,
        *,
        phantom_pose: np.ndarray | None = None,
        target_id: str = "T03",
        position_phantom_m: tuple[float, float, float] | None = None,
    ) -> str:
        """Build a navigation project, add a target, start tracking and wait until usable.

        The project uses the test bench's workcell (``live_support.bench_workcell``).
        """
        project_id = "prj_" + hashlib.sha256(name.encode()).hexdigest()[:10]
        _live.navigation_project(self.service, self.services.data_root, project_id)
        _live.use_bench_workcell(self.service, self.services.data_root, project_id)
        _live.add_target(self.service, project_id, target_id, position_phantom_m=position_phantom_m)
        self.project_id, self.target_id = project_id, target_id
        self.T_base_link_from_phantom = (
            _live.nominal_pose() if phantom_pose is None else phantom_pose
        )
        self.start_tracking()
        return project_id

    def start_tracking(self) -> None:
        """Start the synthetic camera at the phantom's pose and wait for usable tracking."""
        _live.start_synthetic(
            self.service,
            self.project_id,
            phantom_pose=_live.pose_body(self.T_base_link_from_phantom),
        )
        self.wait_until(
            lambda: _live.tracking(self.service, self.project_id)["usable"],
            timeout_s=30.0,
            what="tracking to become usable",
        )

    def navigation(self, **parameters: Any) -> dict[str, Any]:
        state: dict[str, Any] = _live.navigation(
            self.service, self.project_id, self.target_id, **parameters
        )
        return state

    # ---------------------------------------------------------------- plans

    def plan_job(self, **body: Any) -> tuple[dict[str, Any], str]:
        """Request a plan and wait for the planning job; returns the job and the plan id."""
        submitted = self.service.ok(
            "POST",
            f"/projects/{self.project_id}/robot/plans",
            status=202,
            json={"target_id": self.target_id, **body},
        )
        job = self.service.wait_for_job(
            submitted["job"]["id"], FINISHED_JOB_STATES, timeout_s=120.0
        )
        return job, str(submitted["plan_id"])

    def plan(self, **body: Any) -> dict[str, Any]:
        """Plan a motion to the target; returns the stored plan's view."""
        job, plan_id = self.plan_job(**body)
        assert job["state"] == "SUCCEEDED", job["error"]
        view = self.plan_view(plan_id)
        assert view["plan"]["state"] == "READY", view
        return view

    def plan_view(self, plan_id: str) -> dict[str, Any]:
        view: dict[str, Any] = self.service.ok(
            "GET", f"/projects/{self.project_id}/robot/plans/{plan_id}"
        )
        return view

    def execute(self, plan_id: str) -> Any:
        """Send the execute request and return the HTTP response."""
        return self.service.post(f"/projects/{self.project_id}/robot/plans/{plan_id}/execute")

    def wait_plan(self, plan_id: str, *states: str, timeout_s: float = 120.0) -> dict[str, Any]:
        """Wait until the stored plan is in one of ``states``; returns its view."""

        def reached() -> dict[str, Any] | None:
            view = self.plan_view(plan_id)
            return view if view["plan"]["state"] in states else None

        found: dict[str, Any] = self.wait_until(
            reached, timeout_s=timeout_s, what=f"plan {plan_id} to become {' or '.join(states)}"
        )
        return found

    def trajectory(self, view: dict[str, Any]) -> dict[str, Any]:
        """The stored trajectory document of a plan, read from its artifact file."""
        artifact_id = view["plan"]["trajectory_artifact_id"]
        path = self.service.ok("GET", f"/projects/{self.project_id}/artifacts/{artifact_id}")[
            "path"
        ]
        document: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        return document

    def robot_view(self) -> dict[str, Any]:
        document: dict[str, Any] = self.service.ok("GET", f"/projects/{self.project_id}/robot")
        return document

    # ---------------------------------------------------------------- reference values

    def target_in_base_link(self) -> np.ndarray:
        """Where the design target is in ``base_link`` for the pose the phantom was placed at."""
        design = np.array(_live.design_target_m(self.target_id))
        pose = self.T_base_link_from_phantom
        return np.asarray(pose[:3, :3] @ design + pose[:3, 3])

    def measure(self, view: dict[str, Any], kinematics: UrdfKinematics) -> ExecutionMeasurement:
        """Where the executed plan left the pointer, from the joints and the URDF alone."""
        return measure_execution(
            self.trajectory(view)["bridge_plan"],
            self.robot.state(),
            kinematics,
            self.target_in_base_link(),
        )

    def joints(self) -> np.ndarray:
        """The robot's joint positions in radians, read from the bridge itself."""
        return np.array(self.robot.state()["joint_positions"], dtype=float)

    def wait_moving(self, start: np.ndarray, *, threshold_rad: float = 0.02) -> None:
        """Wait until a joint has left ``start`` by more than ``threshold_rad``."""
        self.wait_until(
            lambda: float(np.abs(self.joints() - start).max()) > threshold_rad,
            timeout_s=60.0,
            what="the robot to be in motion",
        )

    def assert_at_rest(self) -> np.ndarray:
        """Require that the joints do not change over a third of a second; returns them."""
        first = self.joints()
        time.sleep(0.35)
        second = self.joints()
        assert float(np.abs(second - first).max()) < 1e-6, "the robot is still moving"
        return second

    def stream(self) -> Any:
        """The project's event stream, closed with the test."""
        return self.services.track(self.service.stream(self.project_id))


@pytest.fixture
def bench(services: Any, robot: RobotClient, robot_stack: RobotStack) -> Iterator[Bench]:
    """A started service joined to the robot stack, with the robot parked."""
    made = Bench(services=services, robot=robot, stack=robot_stack, home=services.new_home())
    made.park()
    made.start_service()
    yield made
    # Leave nothing moving for the next test, whatever this one did.
    if robot_stack.health() is not None:
        state = robot_stack.client.state()["execution"]["state"]
        if state in ("EXECUTING", "STOPPING"):
            robot_stack.client.stop("left running by a test")
