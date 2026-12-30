"""One normal and one interrupted run through the service and the robot stack.

The normal run is the demonstration, step by step, on processes it starts itself. The
interrupted run takes the same steps on a service and a robot of the bench, and in between

* ends the service with SIGKILL while an image registration computes,
* ends the service with SIGKILL while the robot moves,
* cancels a registration that computes, and
* stops a motion,

and checks after each what the project, the processes and the robot show. Then the running
service is timed: saving, starting and reopening, stored file sizes, the delay of events,
and how fast it answers while a registration computes.

Durations are differences of two readings of the raw monotonic clock. Those of requests
include the HTTP round trip, because that is what a client waits for. They are timings of
desktop Python on a general-purpose operating system, not hard real-time figures.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final

from benchmarks.context import SuiteBlockedError, SuiteContext, SuiteOutput
from benchmarks.live.bench import MANIFESTS, LiveBench, process_exists, refusal, require_robot_stack
from benchmarks.live.checks import (
    damaged_files,
    exists,
    lost_objects,
    start_worker,
    stored_objects,
    transitions,
    unacknowledged,
    worker_gone,
)
from benchmarks.live.events import EventReader
from benchmarks.live.project import LiveProject, attempt, placed
from benchmarks.manifest import REPOSITORY_ROOT, Repetitions
from benchmarks.shared import phantom_dataset
from benchmarks.suites.robot import AT_REST_RAD
from mri_robot_cli.demo.context import DemoOptions
from mri_robot_cli.demo.interrupts import DemoInterruptedError, InterruptGuard
from mri_robot_cli.demo.results import StepResult, StepStatus
from mri_robot_cli.demo.runner import DemoSession
from mri_robot_core.clock import monotonic_ns, ns_to_s
from mri_robot_core.errors import CortexNavError
from mri_robot_core.reporting import (
    FULL_STACK_FILE,
    PERFORMANCE_FILE,
    PerformanceRow,
    StackCheckRow,
)

__all__ = ["METRICS", "run", "step_rows"]

METRICS: Final = frozenset(
    {
        "service start",
        "project save over HTTP",
        "project reopen over HTTP",
        "stored artifact size",
        "event delivery latency",
        "service response time",
    }
)
"""The metrics of the performance table that this suite measures."""

_STEP_GATES: Final = {"persistence": "persistence", "stop_motion": "cancellation"}
"""Demonstration steps whose checks belong to an acceptance gate."""
_BEFORE_INTERRUPTION: Final = "image_registration"
_LAST_STEP: Final = "first_motion"
_OPTIMISING: Final = "optimising level"
_IMAGE_JOBS: Final = "/registrations/images"
_MOVING_VOLUME: Final = "phantom_t2"


# --------------------------------------------------------------------------------------
# Rows
# --------------------------------------------------------------------------------------


def step_rows(run_id: str, run_kind: str, step: StepResult) -> list[StackCheckRow]:
    """The rows of one demonstration step: the step itself, and its checks if a gate needs them.

    A step that was skipped because it does not apply on this machine is met; the row says
    that it was skipped and why.
    """
    done = step.status in (StepStatus.SUCCEEDED, StepStatus.SKIPPED)
    rows = [
        StackCheckRow(
            run_id=run_id,
            run_kind=run_kind,
            gate="steps",
            check_id=step.id,
            expected=StepStatus.SUCCEEDED.value,
            observed=step.status.value,
            passed=done,
            detail=step.message,
        )
    ]
    gate = _STEP_GATES.get(step.id)
    if gate is None:
        return rows
    checks = [
        StackCheckRow(
            run_id=run_id,
            run_kind=run_kind,
            gate=gate,
            check_id=f"{step.id}: {check.name}",
            expected="holds",
            observed="holds" if check.passed else "does not hold",
            passed=check.passed,
            detail=check.detail,
        )
        for check in step.checks
    ]
    if not done:
        checks.append(
            StackCheckRow(
                run_id=run_id,
                run_kind=run_kind,
                gate=gate,
                check_id=f"{step.id}: the step finished",
                expected=StepStatus.SUCCEEDED.value,
                observed=step.status.value,
                passed=False,
                detail=step.message,
            )
        )
    return rows + checks


class _Checks:
    """The checks of the interrupted run, in order."""

    def __init__(self, run_id: str, log: Callable[[str], None]) -> None:
        self.run_id = run_id
        self.rows: list[StackCheckRow] = []
        self._log = log

    def check(
        self, gate: str, name: str, expected: str, observed: str, passed: bool, detail: str = ""
    ) -> None:
        """Record one check with what was seen."""
        self.rows.append(
            StackCheckRow(
                run_id=self.run_id,
                run_kind="interrupted",
                gate=gate,
                check_id=name,
                expected=expected,
                observed=observed,
                passed=passed,
                detail=detail,
            )
        )
        self._log(f"full stack: {name}: {observed}" + ("" if passed else " (not as expected)"))

    def nothing(self, gate: str, name: str, found: list[str], detail: str = "") -> None:
        """Record a check that a list of problems is empty."""
        self.check(gate, name, "none", ", ".join(found) or "none", not found, detail)

    @contextmanager
    def part(self, gate: str, name: str) -> Iterator[None]:
        """Run one part; an error that ends it early is a check that was not met."""
        try:
            yield
        except CortexNavError as error:
            self.check(gate, f"{name}: ran to its end", "yes", "no", False, str(error))


# --------------------------------------------------------------------------------------
# The normal run
# --------------------------------------------------------------------------------------


def _options(context: SuiteContext, home: Path, out: Path) -> DemoOptions:
    live = context.manifest.live_stack
    return DemoOptions(
        checkout=REPOSITORY_ROOT,
        home=home,
        out=out,
        data_dir=context.work_dir / "demo_data",
        manifests_dir=MANIFESTS,
        manifest_path=MANIFESTS / "demo_default.json",
        service_port=live.service_port,
        bridge_port=live.bridge_port,
        ros_domain=live.ros_domain,
    )


def _normal_run(context: SuiteContext) -> list[StackCheckRow]:
    """The demonstration from its first to its last step, with nothing in between."""
    root = context.work_dir / "full_stack_normal"
    with InterruptGuard() as guard:
        session = DemoSession(_options(context, root / "home", root / "out"), guard)
        try:
            session.run_all(lambda step: context.log(f"full stack: {step.id}: {step.message}"))
        finally:
            summary = session.finish()
    ending = session.ending
    if ending is not None and ending.status is StepStatus.INTERRUPTED:
        raise KeyboardInterrupt(ending.message)
    if ending is not None and ending.status is StepStatus.BLOCKED:
        raise SuiteBlockedError(ending.message)
    rows = [row for step in summary.steps for row in step_rows("normal", "normal", step)]
    left = "; ".join(summary.cleanup_problems)
    rows.append(
        StackCheckRow(
            run_id="normal",
            run_kind="normal",
            gate="steps",
            check_id="processes stopped",
            expected="stopped",
            observed="not stopped" if left else "stopped",
            passed=not left,
            detail=left,
        )
    )
    return rows


# --------------------------------------------------------------------------------------
# The interrupted run
# --------------------------------------------------------------------------------------


def _run_steps(session: DemoSession, checks: _Checks, last: str) -> None:
    """Take the demonstration's steps up to and including ``last``."""
    while (step := session.next_step()) is not None:
        result = session.run_step()
        if result.status is StepStatus.INTERRUPTED:
            raise DemoInterruptedError(result.message)
        checks.rows.extend(step_rows(checks.run_id, "interrupted", result))
        if step.id == last:
            return


def _image_body(registration_id: str) -> dict[str, Any]:
    return {"registration_id": registration_id, "moving_volume_id": _MOVING_VOLUME}


def _interrupted_job(project: LiveProject, checks: _Checks) -> None:
    """End the service while a registration computes; start it again and run it once more."""
    bench, gate = project.bench, "persistence"
    before = stored_objects(project)
    job, worker = start_worker(
        project, _IMAGE_JOBS, _image_body("interrupted"), message=_OPTIMISING
    )
    service = bench.kill_service()
    bench.start_service()
    opened = project.reopen()
    checks.check(
        gate,
        "interrupted job: the project opens after the service was killed",
        project.id,
        opened["id"],
        opened["id"] == project.id,
        f"service process {service} ended with SIGKILL, project of {len(before)} objects",
    )
    worker_gone(worker)
    now = bench.api.get(f"/jobs/{job['id']}")
    checks.check(
        gate,
        "interrupted job: state after the restart",
        "INTERRUPTED",
        now["state"],
        now["state"] == "INTERRUPTED",
        " to ".join(transitions(bench, job["id"])) + f"; worker process {worker} has ended",
    )
    stored = exists(project, f"{_IMAGE_JOBS}/interrupted") or bool(now["output_ids"])
    checks.check(
        gate, "interrupted job: result stored", "no", "yes" if stored else "no", not stored
    )
    checks.nothing(
        gate, "interrupted job: earlier results lost or changed", lost_objects(project, before)
    )
    checks.nothing(gate, "interrupted job: damaged files", damaged_files(project))
    rerun = project.finished(bench.api.post(f"/jobs/{job['id']}/rerun"))
    usable = (
        exists(project, f"{_IMAGE_JOBS}/interrupted")
        and project.get(f"{_IMAGE_JOBS}/interrupted")["usable"]
    )
    linked = rerun["rerun_of_job_id"] == job["id"]
    checks.check(
        gate,
        "interrupted job: rerun with the stored inputs",
        "SUCCEEDED, usable result",
        f"{rerun['state']}, {'usable result' if usable else 'no usable result'}",
        rerun["state"] == "SUCCEEDED" and usable and linked,
        f"job {rerun['id']} repeats {rerun['rerun_of_job_id']}",
    )


def _under_way(context: SuiteContext, project: LiveProject) -> tuple[dict[str, Any], int]:
    """Set out slowly for the declared target; returns the plan's view and the event cursor."""
    reach = context.manifest.reach(context.manifest.full_stack.motion_target)
    robot = context.manifest.robot
    cursor = 0

    def set_out() -> dict[str, Any]:
        nonlocal cursor
        cursor = project.bench.robot.state().latest_event_seq
        view, _ = project.start_moving(reach, robot.slow, robot.stop.after_joint_travel_rad)
        return view

    tried = attempt(set_out, limit=project.bench.settings.attempts, between=project.wait_tracking)
    if tried.error is not None:
        raise tried.error
    return tried.result, cursor


def _interrupted_motion(context: SuiteContext, project: LiveProject, checks: _Checks) -> None:
    """End the service while the robot moves; the restarted one must not go on."""
    bench, gate = project.bench, "persistence"
    view, cursor = _under_way(context, project)
    plan = view["plan"]
    before = stored_objects(project)
    service = bench.kill_service()
    moving = bench.moving()
    bench.start_service()
    project.reopen()
    ended = project.wait_plan(plan["id"], "SUCCEEDED", "STOPPED", "ABORTED")
    execution = ended["execution"]
    checks.check(
        gate,
        "interrupted motion: state after the restart",
        "STOPPED, confirmed by the robot",
        f"{ended['plan']['state']}, "
        + ("confirmed by the robot" if execution["confirmed"] else "not confirmed"),
        moving and ended["plan"]["state"] == "STOPPED" and execution["confirmed"],
        f"service process {service} ended with SIGKILL; the robot was "
        f"{'still moving' if moving else 'at rest'} without it",
    )
    change = bench.rest_change(context.manifest.full_stack.no_resume_observation_s)
    started = bench.motions_started(cursor)
    checks.check(
        gate,
        "interrupted motion: movement after the restart",
        "at rest, 1 motion started in all",
        f"{'at rest' if change <= AT_REST_RAD else 'moving'}, {started} motion started in all",
        change <= AT_REST_RAD and started == 1,
        f"largest joint change {change:.1e} rad in "
        f"{context.manifest.full_stack.no_resume_observation_s:g} s",
    )
    state = project.tracking()["state"]
    checks.check(
        gate, "interrupted motion: tracking after the restart", "idle", state, state == "idle"
    )
    refused = refusal(lambda: project.execute(plan["id"]))
    code = "accepted" if refused is None else refused.code.value
    checks.check(
        gate,
        "interrupted motion: executing the old plan again",
        "refused",
        code,
        refused is not None,
        "" if refused is None else refused.message,
    )
    checks.nothing(
        gate,
        "interrupted motion: earlier results lost or changed",
        lost_objects(project, before, changing=(f"robot_plans/{plan['id']}",)),
    )
    checks.nothing(gate, "interrupted motion: damaged files", damaged_files(project))


def _cancelled_job(project: LiveProject, checks: _Checks) -> None:
    """Cancel a registration that computes and look for its process."""
    bench, gate = project.bench, "cancellation"
    before = stored_objects(project)
    job, worker = start_worker(project, _IMAGE_JOBS, _image_body("cancelled"), message=_OPTIMISING)
    alive = process_exists(worker)
    began = monotonic_ns()
    bench.api.post(f"/jobs/{job['id']}/cancel")
    worker_gone(worker)
    gone_s = ns_to_s(monotonic_ns() - began)
    ended = project.finished(job)
    checks.check(
        gate,
        "cancelled job: state",
        "CANCELLED",
        ended["state"],
        ended["state"] == "CANCELLED",
        " to ".join(transitions(bench, job["id"])),
    )
    checks.check(
        gate,
        "cancelled job: worker process",
        "running before, ended after",
        f"{'running' if alive else 'not running'} before, ended after",
        alive,
        f"process {worker} was gone {gone_s:.3f} s after the request",
    )
    stored = exists(project, f"{_IMAGE_JOBS}/cancelled") or bool(ended["output_ids"])
    checks.check(gate, "cancelled job: result stored", "no", "yes" if stored else "no", not stored)
    checks.nothing(
        gate, "cancelled job: earlier results lost or changed", lost_objects(project, before)
    )


def _cancelled_motion(context: SuiteContext, project: LiveProject, checks: _Checks) -> None:
    """Stop a motion and look at the robot's own state and joints."""
    bench, gate = project.bench, "cancellation"
    view, cursor = _under_way(context, project)
    project.post("/robot/stop", {"reason": "The benchmark stops the robot during a motion."})
    ended = project.wait_plan(view["plan"]["id"], "SUCCEEDED", "STOPPED", "ABORTED")
    execution = ended["execution"]
    stop = execution["stop"] or {}
    cause = (stop.get("cause") or {}).get("kind", "none")
    checks.check(
        gate,
        "stopped motion: state",
        "STOPPED by user_request, confirmed",
        f"{ended['plan']['state']} by {cause}, "
        + ("confirmed" if execution["confirmed"] else "not confirmed"),
        ended["plan"]["state"] == "STOPPED" and cause == "user_request" and execution["confirmed"],
    )
    acknowledged, rest = stop.get("request_to_acknowledge_s"), stop.get("request_to_rest_s")
    checks.check(
        gate,
        "stopped motion: robot action",
        "STOPPED",
        bench.robot.state().execution.state.value,
        bench.robot.state().execution.state.value == "STOPPED" and acknowledged is not None,
        f"acknowledged after {acknowledged} s, at rest after {rest} s",
    )
    change = bench.rest_change(context.manifest.full_stack.no_resume_observation_s)
    started = bench.motions_started(cursor)
    checks.check(
        gate,
        "stopped motion: joints",
        "at rest",
        "at rest" if change <= AT_REST_RAD else "moving",
        change <= AT_REST_RAD and started == 1,
        f"largest joint change {change:.1e} rad in "
        f"{context.manifest.full_stack.no_resume_observation_s:g} s; {started} motion started",
    )


def _interrupted_run(
    context: SuiteContext,
) -> tuple[list[StackCheckRow], list[PerformanceRow]]:
    """The demonstration's steps with both processes of the bench, interrupted four times."""
    checks = _Checks("interrupted", context.log)
    timings: list[PerformanceRow] = []
    with LiveBench(context, "full_stack") as bench:
        session = DemoSession(_options(context, bench.home, bench.root / "out"), bench.guard)
        try:
            _run_steps(session, checks, _BEFORE_INTERRUPTION)
            demo = session.context
            if session.ending is None and demo.project_dir is not None:
                project = LiveProject(
                    bench, phantom_dataset(context), demo.project_id, demo.project_dir
                )
                _interruptions(context, session, project, checks)
                timings = _timings(context, project)
                checks.nothing(
                    "persistence",
                    "completed without acknowledgement",
                    unacknowledged(project, bench.finished_plans()),
                )
        finally:
            for client in (session.context.client, session.context.bridge):
                if client is not None:
                    client.close()
    ending = session.ending
    if ending is not None:
        # The gates must not pass on the checks made before the run came to its early end.
        for gate in ("persistence", "cancellation"):
            checks.check(gate, "the run reached its end", "yes", "no", False, ending.message)
    return checks.rows, timings


def _interruptions(
    context: SuiteContext, session: DemoSession, project: LiveProject, checks: _Checks
) -> None:
    reach = context.manifest.reach(context.manifest.full_stack.motion_target)
    with checks.part("persistence", "interrupted job"):
        _interrupted_job(project, checks)
    _run_steps(session, checks, _LAST_STEP)
    if session.ending is not None:
        return
    project.pose = placed(reach.phantom)
    with checks.part("persistence", "interrupted motion"):
        _go_back(context, project)
        _interrupted_motion(context, project, checks)
    with checks.part("cancellation", "cancelled job"):
        _cancelled_job(project, checks)
    with checks.part("cancellation", "stopped motion"):
        project.start_tracking()
        _go_back(context, project)
        _cancelled_motion(context, project, checks)


def _go_back(context: SuiteContext, project: LiveProject) -> None:
    """Move to the demonstration's other target, so that the next motion has a way to go."""
    robot = context.manifest.robot
    away = context.manifest.reach(context.manifest.full_stack.motion_target).model_copy(
        update={"target_id": "T03"}
    )
    tried = attempt(
        lambda: project.move(away, robot.normal, robot.age_poll_interval_s),
        limit=project.bench.settings.attempts,
        between=project.wait_tracking,
    )
    if tried.error is not None:
        raise tried.error


# --------------------------------------------------------------------------------------
# Timing the running service
# --------------------------------------------------------------------------------------


def _timed(
    metric: str,
    case_id: str,
    plan: Repetitions,
    operation: Callable[[], object],
    detail: str,
    *,
    interval_s: float = 0.0,
    going: Callable[[], bool] = lambda: True,
) -> list[PerformanceRow]:
    """Time a request; ends early when ``going`` says that the case no longer applies."""
    rows = []
    for index in range(plan.warmup + plan.repetitions):
        began = monotonic_ns()
        operation()
        duration = ns_to_s(monotonic_ns() - began)
        if not going():
            break
        rows.append(
            PerformanceRow(
                metric=metric,
                case_id=case_id,
                repetition=index - plan.warmup if index >= plan.warmup else index,
                warmup=index < plan.warmup,
                duration_s=duration,
                detail=detail,
            )
        )
        time.sleep(interval_s)
    return rows


def _reopen_rows(project: LiveProject, plan: Repetitions, detail: str) -> list[PerformanceRow]:
    """Stop the service in order, start it and open the project, as often as declared."""
    rows = []
    for repetition in range(plan.repetitions):
        project.bench.stop_service()
        began = monotonic_ns()
        project.bench.start_service()
        started = monotonic_ns()
        project.reopen()
        opened = monotonic_ns()
        for metric, case_id, duration, what in (
            ("service start", "service process", started - began, "from the start of the process"),
            (
                "project reopen over HTTP",
                "project of the interrupted run",
                opened - started,
                detail,
            ),
        ):
            rows.append(
                PerformanceRow(
                    metric=metric,
                    case_id=case_id,
                    repetition=repetition,
                    warmup=False,
                    duration_s=ns_to_s(duration),
                    detail=what,
                )
            )
    return rows


def _artifact_rows(project: LiveProject) -> list[PerformanceRow]:
    """The size of every stored file, under the kind of object that needs it."""
    rows: list[PerformanceRow] = []
    counts: dict[str, int] = {}
    for view in project.get("/artifacts")["artifacts"]:
        kinds = sorted({str(name).partition(":")[0] for name in view["dependants"]})
        case = f"{', '.join(kinds) or 'no object'}: {view['artifact']['media_type']}"
        counts[case] = counts.get(case, -1) + 1
        rows.append(
            PerformanceRow(
                metric="stored artifact size",
                case_id=case,
                repetition=counts[case],
                warmup=False,
                size_bytes=Path(view["path"]).stat().st_size,
                detail=f"artifact {view['artifact']['id']}",
            )
        )
    return rows


def _busy_rows(context: SuiteContext, project: LiveProject) -> list[PerformanceRow]:
    """Response times and event delays while a registration computes in its worker."""
    settings, bench = context.manifest.full_stack, project.bench
    with EventReader(bench.service.url, project.id, after=0) as events:
        job, _ = start_worker(
            project, _IMAGE_JOBS, _image_body("responsiveness"), message=_OPTIMISING
        )

        def computing() -> bool:
            return bool(bench.api.get(f"/jobs/{job['id']}")["state"] == "RUNNING")

        rows = _response_rows(
            context,
            project,
            "during an image registration",
            settings.requests_during_job,
            computing,
        )
        project.require(project.finished(job))
        events.wait_for(
            lambda event: (
                event.job_id == job["id"] and event.payload.get("to_state") == "SUCCEEDED"
            ),
            what="the end of the job",
        )
        delays = [
            event.latency_s
            for event in events.events
            if event.job_id == job["id"] and event.latency_s is not None
        ]
    rows += [
        PerformanceRow(
            metric="event delivery latency",
            case_id="events of an image registration",
            repetition=index,
            warmup=False,
            duration_s=delay,
            detail="from the commit of the event in the service to its receipt by a client",
        )
        for index, delay in enumerate(delays)
    ]
    return rows


def _response_rows(
    context: SuiteContext,
    project: LiveProject,
    when: str,
    plan: Repetitions,
    going: Callable[[], bool] = lambda: True,
) -> list[PerformanceRow]:
    return _timed(
        "service response time",
        f"project document, {when}",
        plan,
        lambda: project.get("", include_manifest="true"),
        "GET of the project with its manifest",
        interval_s=context.manifest.full_stack.request_interval_s,
        going=going,
    )


def _timings(context: SuiteContext, project: LiveProject) -> list[PerformanceRow]:
    """Time the service on the project that the interrupted run left."""
    settings = context.manifest.full_stack
    project.close()
    size = f"{len(stored_objects(project))} stored objects"
    rows = _timed(
        "project save over HTTP",
        "project of the interrupted run",
        settings.project_save,
        lambda: project.post("/save"),
        size,
    )
    rows += _reopen_rows(project, settings.project_reopen, size)
    rows += _response_rows(context, project, "service idle", settings.requests_idle)
    rows += _busy_rows(context, project)
    rows += _artifact_rows(project)
    return rows


def run(context: SuiteContext) -> SuiteOutput:
    """Make both runs and return their checks and timings."""
    require_robot_stack()
    rows = _normal_run(context)
    interrupted, timings = _interrupted_run(context)
    rows += interrupted
    return SuiteOutput(
        tables={FULL_STACK_FILE: rows, PERFORMANCE_FILE: timings},
        cases={"normal runs": 1, "interrupted runs": 1, "checks": len(rows)},
        notes=(
            context.manifest.full_stack.description,
            "The interrupted run ends the demonstration's steps with the first motion and goes "
            "on with its own; the stale plan, the picture and the report belong to the normal "
            "run.",
        ),
        unmet=tuple(
            f"{row.run_kind} run, {row.check_id}: expected {row.expected}, observed {row.observed}"
            for row in rows
            if not row.passed
        ),
    )
