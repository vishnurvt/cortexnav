"""Robot planning, execution and stop for the running service.

:class:`RobotManager` joins the project, tracking and the robot bridge:

* a plan request is checked and queued as a planning job (see
  :mod:`mri_robot_service.live.plan_job`);
* an execute request checks the stored plan against the present state once more, refuses a
  stale plan with ``PLAN_INVALIDATED`` and the specific reasons, and otherwise starts the
  motion and supervises it (see :mod:`mri_robot_service.live.execution`);
* a stop request is forwarded to the bridge at once; what happened is what the bridge says;
* after a restart no motion is resumed: plans left in a running state are reconciled with
  the bridge, and a robot that is still moving is stopped.

The plan's state is written to the project before the execute request leaves, so a service
that dies during a motion finds the plan marked as running when it starts again.

Durations are seconds on the raw monotonic clock; lengths are metres.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from pydantic import JsonValue, ValidationError

from mri_robot_core.clock import monotonic_ns, s_to_ns, utc_now_iso
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.geometry import ApproachDirection
from mri_robot_core.models import (
    FRAME_PHANTOM,
    ErrorInfo,
    Event,
    Job,
    JobKind,
    JobState,
    RobotActionState,
    RobotPlan,
)
from mri_robot_core.navigation import (
    BridgeActionReport,
    ExecutionMonitorState,
    NavigationInputs,
    PlanChange,
    PlanValidityReport,
    begin_execution,
    evaluate_navigation,
    evaluate_plan_validity,
    reconcile_robot_action,
)
from mri_robot_core.project import ManifestEditor, ProjectStore, object_key
from mri_robot_service.bridge_client import BridgeState, StopResult
from mri_robot_service.live.bridge_watch import BridgePicture, BridgeWatch
from mri_robot_service.live.cell import CellCache, load_cell
from mri_robot_service.live.execution import (
    CAUSE_USER_REQUEST,
    ExecutionRecord,
    ExecutionRun,
    RunHooks,
    StopCause,
    tip_transform,
)
from mri_robot_service.live.inputs import action_state_of, build_inputs
from mri_robot_service.live.journal import JOURNAL_FILE_NAME, ExecutionJournal
from mri_robot_service.live.plan_job import (
    COMMITTER_PATH,
    HANDLER_PATH,
    PLAN_OUTPUT_ROLE,
    PlanJobParameters,
    TrajectoryDocument,
    plan_id_of_job,
    scene_from_document,
    trimmed_error,
)
from mri_robot_service.live.tracking import TrackingManager
from mri_robot_service.logging_setup import get_logger
from mri_robot_service.services import Services
from mri_robot_tracking.sources import wait_until

__all__ = [
    "PlanCheck",
    "PlanDetail",
    "PlanOptions",
    "RobotManager",
    "RobotOverview",
    "StopOutcome",
    "combined_error",
]

_UNFINISHED_PLAN_STATES: Final = (
    RobotActionState.EXECUTING,
    RobotActionState.STOPPING,
    RobotActionState.UNKNOWN,
)
_RECONCILE_INTERVAL_S: Final = 1.0
_JOIN_TIMEOUT_S: Final = 4.0
_EXECUTION_KEY: Final = "execution"
_EXECUTION_ARTIFACT_KEY: Final = "execution_artifact_id"
_REASON_LIMIT: Final = 8

_log = get_logger("robot")


def combined_error(reasons: tuple[ErrorInfo, ...], affected: str) -> CortexNavError:
    """One error for several reasons: the first reason's code, every reason in the details."""
    first = reasons[0]
    if len(reasons) == 1:
        return first.to_error()
    return CortexNavError(
        first.code,
        f"{first.message} ({len(reasons) - 1} more reason(s) are listed in the details.)",
        first.affected or affected,
        recoverable=first.recoverable,
        action=first.action,
        details={
            "reasons": [item.model_dump(mode="json") for item in reasons[:_REASON_LIMIT]],
            "reason_count": len(reasons),
        },
    )


@dataclass(frozen=True)
class PlanOptions:
    """What a plan request may choose. ``None`` takes the default.

    ``standoff_m`` is in metres; ``approach_direction`` is a unit vector in ``phantom``
    from the target outward. The planner settings go to the bridge unchanged.
    """

    standoff_m: float | None = None
    approach_direction: tuple[float, float, float] | None = None
    planner_id: str | None = None
    planning_time_s: float | None = None
    planning_attempts: int | None = None
    velocity_scaling: float | None = None
    acceleration_scaling: float | None = None

    def direction(self) -> ApproachDirection | None:
        """The requested approach direction, or ``None`` for the default rule."""
        if self.approach_direction is None:
            return None
        return ApproachDirection(frame=FRAME_PHANTOM, vector=self.approach_direction)


@dataclass(frozen=True)
class PlanCheck:
    """A stored plan held against the present state.

    ``invalidations`` end the plan (code ``PLAN_INVALIDATED``); ``blocks`` prevent the
    execution now but can pass. ``report`` and ``inputs`` are ``None`` when the plan could
    not even be compared, which is itself an invalidation.
    """

    plan: RobotPlan
    invalidations: tuple[ErrorInfo, ...]
    blocks: tuple[ErrorInfo, ...]
    changes: tuple[PlanChange, ...] = ()
    report: PlanValidityReport | None = None
    inputs: NavigationInputs | None = None
    evaluated_monotonic_ns: int = 0

    @property
    def valid(self) -> bool:
        """True while nothing the plan depends on has changed."""
        return not self.invalidations

    @property
    def executable(self) -> bool:
        """True when the plan may be executed now."""
        return not self.invalidations and not self.blocks


@dataclass(frozen=True)
class PlanDetail:
    """A stored plan with its invalidation mark and the record of its execution."""

    plan: RobotPlan
    invalidated_reason: str | None
    execution: ExecutionRecord | None


@dataclass(frozen=True)
class RobotOverview:
    """The bridge's newest answer and the execution the service supervises, if any."""

    picture: BridgePicture
    execution: ExecutionRecord | None


@dataclass(frozen=True)
class StopOutcome:
    """What the bridge answered to a stop request, and which plan it concerned."""

    result: StopResult
    requested_monotonic_ns: int
    plan_id: str | None
    execution: ExecutionRecord | None


def _invalidation(message: str, affected: str, **details: Any) -> ErrorInfo:
    return ErrorInfo.from_error(
        CortexNavError(
            ErrorCode.PLAN_INVALIDATED,
            message,
            affected,
            action="Request a new plan.",
            details=details or None,
        )
    )


def _plan_invalidated(plan_id: str, check: PlanCheck) -> CortexNavError:
    reasons = check.invalidations
    more = f" ({len(reasons) - 1} more reason(s) are listed in the details.)" if reasons[1:] else ""
    return CortexNavError(
        ErrorCode.PLAN_INVALIDATED,
        f"Plan {plan_id} can no longer be executed: {reasons[0].message}{more}",
        f"robot_plan:{plan_id}",
        action="Request a new plan.",
        details={
            "reasons": [item.model_dump(mode="json") for item in reasons[:_REASON_LIMIT]],
            "changes": [item.model_dump(mode="json") for item in check.changes[:_REASON_LIMIT]],
            "reason_count": len(reasons),
        },
    )


def _action_report(state: BridgeState | None, bridge_plan_id: str) -> BridgeActionReport | None:
    """The bridge's present or most recent action, for the restart rule."""
    if state is None:
        return None
    execution = state.execution
    if execution.active_plan_id is not None:
        running: str | None = execution.active_plan_id
    elif bridge_plan_id in (execution.last_plan_id, execution.timing.plan_id):
        running = bridge_plan_id
    else:
        running = execution.last_plan_id
    return BridgeActionReport(plan_id=running, state=action_state_of(execution))


class RobotManager:
    """Plans, executions and stops of the one robot behind the bridge."""

    def __init__(self, services: Services, tracking: TrackingManager, cells: CellCache) -> None:
        self._services = services
        self._tracking = tracking
        self._cells = cells
        self._watch = BridgeWatch(services.settings)
        self._lock = threading.Lock()
        self._start_lock = threading.Lock()
        self._active: ExecutionRun | None = None
        self._records: dict[tuple[str, str], ExecutionRecord] = {}
        self._journal = ExecutionJournal(services.settings.home / JOURNAL_FILE_NAME)
        self._unsettled: set[tuple[str, str]] = set()
        self._closing = threading.Event()
        self._job_events: queue.Queue[Event | None] = queue.Queue()
        self._event_thread = threading.Thread(
            target=self._forward_job_events, name="robot-events", daemon=True
        )
        self._reconcile_thread = threading.Thread(
            target=self._reconcile, name="robot-reconcile", daemon=True
        )

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        """Register the planning job, listen for its events and reconcile old plans."""
        registry = self._services.registry
        if not registry.has(JobKind.ROBOT_PLAN):
            registry.register(JobKind.ROBOT_PLAN, HANDLER_PATH, committer=COMMITTER_PATH)
        self._services.database.add_listener(self._on_event)
        self._event_thread.start()
        self._reconcile_thread.start()

    def shutdown(self) -> None:
        """Stop a supervised motion, then every thread. Nothing is resumed later."""
        self._closing.set()
        with self._lock:
            active = self._active
        if active is not None:
            active.join(_JOIN_TIMEOUT_S)
        self._job_events.put(None)
        for thread in (self._event_thread, self._reconcile_thread):
            if thread.is_alive():
                thread.join(_JOIN_TIMEOUT_S)
        self._watch.close()

    # ------------------------------------------------------------------ events

    def _publish(
        self,
        project_id: str,
        event_type: str,
        payload: Mapping[str, JsonValue],
        trace_id: str | None = None,
    ) -> None:
        try:
            self._services.database.append_event(project_id, event_type, payload, trace_id=trace_id)
        except Exception:  # an event that cannot be stored must not end a monitoring thread
            _log.exception("robot event not stored", extra={"event_type": event_type})

    def _on_event(self, event: Event) -> None:
        if event.type == "job.state_changed" and event.payload.get("kind") == (
            JobKind.ROBOT_PLAN.value
        ):
            self._job_events.put(event)

    def _forward_job_events(self) -> None:
        """Turn the end of a planning job into a plan event, outside the database's call."""
        while True:
            event = self._job_events.get()
            if event is None:
                return
            state = event.payload.get("to_state")
            if event.job_id is None or state not in (
                JobState.SUCCEEDED.value,
                JobState.FAILED.value,
                JobState.CANCELLED.value,
                JobState.INTERRUPTED.value,
            ):
                continue
            outputs = event.payload.get("output_ids")
            plan_id = plan_id_of_job(event.job_id)
            if state == JobState.SUCCEEDED.value and isinstance(outputs, dict):
                plan_id = str(outputs.get(PLAN_OUTPUT_ROLE, plan_id))
                event_type = "robot.plan_ready"
            else:
                event_type = "robot.plan_failed"
            self._publish(
                event.project_id,
                event_type,
                {
                    "plan_id": plan_id,
                    "job_id": event.job_id,
                    "job_state": state,
                    "error": event.payload.get("error"),
                },
                event.trace_id,
            )

    # ------------------------------------------------------------------ reading

    def overview(self) -> RobotOverview:
        """The bridge's newest answer and the supervised execution, if one is running."""
        with self._lock:
            active = self._active
        return RobotOverview(
            picture=self._watch.picture(),
            execution=None if active is None else active.record(),
        )

    def require_plan(self, store: ProjectStore, plan_id: str) -> RobotPlan:
        """Return a stored plan; raises ``CortexNavError(NOT_FOUND)`` when there is none."""
        plan = store.manifest.robot_plans.get(plan_id)
        if plan is None:
            raise CortexNavError(
                ErrorCode.NOT_FOUND,
                f"Project {store.project_id} has no robot plan {plan_id!r}.",
                f"robot_plan:{plan_id}",
                action="List the project's plans, or request a new one.",
            )
        return plan

    def detail(self, store: ProjectStore, plan: RobotPlan) -> PlanDetail:
        """A plan with its invalidation mark and the record of its execution."""
        mark = store.manifest.invalidations.get(object_key("robot_plan", plan.id))
        reason = plan.invalidated_reason or (None if mark is None else mark.reason)
        return PlanDetail(plan, reason, self.execution_record(store, plan.id))

    def execution_record(self, store: ProjectStore, plan_id: str) -> ExecutionRecord | None:
        """The record of a plan's execution: live, remembered, or read from its artifact."""
        with self._lock:
            active = self._active
            remembered = self._records.get((store.project_id, plan_id))
        if active is not None and (active.project_id, active.plan_id) == (
            store.project_id,
            plan_id,
        ):
            return active.record()
        if remembered is not None:
            return remembered
        lineage = store.manifest.lineage.get(object_key("robot_plan", plan_id))
        artifact_id = None if lineage is None else lineage.parameters.get(_EXECUTION_ARTIFACT_KEY)
        if not isinstance(artifact_id, str):
            return None
        try:
            return ExecutionRecord.model_validate_json(store.read_artifact(artifact_id))
        except (CortexNavError, ValidationError):
            return None

    def _trajectory(self, store: ProjectStore, plan: RobotPlan) -> TrajectoryDocument:
        if plan.trajectory_artifact_id is None:
            raise CortexNavError(
                ErrorCode.ARTIFACT_MISSING,
                f"Plan {plan.id} names no trajectory.",
                f"robot_plan:{plan.id}",
            )
        try:
            return TrajectoryDocument.model_validate_json(
                store.read_artifact(plan.trajectory_artifact_id)
            )
        except ValidationError as exc:
            raise CortexNavError(
                ErrorCode.ARTIFACT_CORRUPTED,
                f"The trajectory of plan {plan.id} cannot be read: {exc.errors()[0]['msg']}.",
                f"artifact:{plan.trajectory_artifact_id}",
            ) from exc

    def check_plan(self, store: ProjectStore, plan: RobotPlan, *, ask_bridge: bool) -> PlanCheck:
        """Hold a stored plan against the project, tracking and the robot as they are now.

        With ``ask_bridge`` the bridge is asked at this moment; otherwise its newest answer
        is used. Never raises for a bad project state: what cannot be compared invalidates.
        """
        manifest = store.manifest
        mark = manifest.invalidations.get(object_key("robot_plan", plan.id))
        stored = plan.invalidated_reason or (None if mark is None else mark.reason)
        affected = f"robot_plan:{plan.id}"
        try:
            cell = load_cell(store, self._cells)
            document = self._trajectory(store, plan)
            scene = scene_from_document(cell, document)
        except CortexNavError as error:
            reason = _invalidation(
                f"The plan can no longer be compared with the present state: {error.message}",
                affected,
                cause=trimmed_error(error).to_dict(),
            )
            return PlanCheck(plan, (reason,), ())
        picture = self._watch.refresh() if ask_bridge else self._watch.picture()
        robot = picture.status()
        direction = None
        if document.approach_direction is not None:
            direction = ApproachDirection(frame=FRAME_PHANTOM, vector=document.approach_direction)
        inputs = build_inputs(
            manifest,
            cell,
            target_id=plan.snapshot.target_id,
            tracking=self._tracking.triple(store.project_id),
            robot=robot,
            scene=scene,
            standoff_m=document.standoff_m,
            approach_direction=direction,
        )
        now = monotonic_ns()
        report = evaluate_plan_validity(plan.snapshot, inputs, plan.validity_policy, now)
        invalidations = list(report.invalidations)
        same_scene = scene.revision == plan.snapshot.scene_revision
        if robot.connected and same_scene and robot.scene_label != scene.label:
            loaded = "no scene" if robot.scene_label is None else f"scene {robot.scene_label}"
            invalidations.append(
                _invalidation(
                    f"The robot bridge now holds {loaded}; the plan was made in scene "
                    f"{scene.label}.",
                    f"scene:{scene.label}",
                    what="collision scene at the robot bridge",
                    planned=scene.label,
                    current=robot.scene_label,
                )
            )
        if stored is not None and not invalidations:
            invalidations.append(_invalidation(stored, affected))
        return PlanCheck(
            plan,
            tuple(invalidations),
            report.blocks,
            report.changes,
            report,
            inputs,
            now,
        )

    # ------------------------------------------------------------------ planning

    def _require_idle(self, what: str) -> None:
        with self._lock:
            active = self._active
        if active is not None:
            raise CortexNavError(
                ErrorCode.ROBOT_NOT_READY,
                f"The robot is executing plan {active.plan_id}; {what} has to wait.",
                "robot",
                action="Wait for the motion to end, or stop it, then try again.",
                details={"plan_id": active.plan_id, "state": active.state.value},
            )

    def _require_no_planning(self) -> None:
        for record in self._services.database.unfinished_jobs():
            if record.job.kind is JobKind.ROBOT_PLAN:
                raise CortexNavError(
                    ErrorCode.INVALID_STATE,
                    f"Planning job {record.job.id} is still running; the robot has one "
                    "collision scene and plans one motion at a time.",
                    "robot",
                    action="Wait for the planning job to end, or cancel it, then try again.",
                    details={"job_id": record.job.id, "project_id": record.job.project_id},
                )

    def request_plan(
        self,
        store: ProjectStore,
        target_id: str,
        options: PlanOptions,
        *,
        service_url: str,
        trace_id: str | None,
    ) -> tuple[Job, str]:
        """Check that planning can start and queue the planning job; returns it and the plan id.

        Raises ``CortexNavError``: ``NOT_FOUND`` for an unknown target; ``ROBOT_NOT_READY``
        when the bridge does not answer or the robot is moving; ``INVALID_STATE`` while
        another plan is being made; and the navigation rules' own code when the frame
        chain, the registration or tracking is not valid now.
        """
        manifest = store.manifest
        target = manifest.targets.get(target_id)
        if target is None:
            raise CortexNavError(
                ErrorCode.NOT_FOUND,
                f"Project {store.project_id} has no target {target_id!r}.",
                f"target:{target_id}",
                action="List the project's targets and choose one of them.",
            )
        self._require_idle("planning")
        self._require_no_planning()
        cell = load_cell(store, self._cells)
        inputs = build_inputs(
            manifest,
            cell,
            target_id=target_id,
            tracking=self._tracking.triple(store.project_id),
            standoff_m=options.standoff_m,
            approach_direction=options.direction(),
        )
        navigation = evaluate_navigation(inputs, monotonic_ns())
        if not navigation.valid:
            raise combined_error(navigation.reasons, f"target:{target_id}")
        picture = self._watch.refresh()
        if not picture.available:
            problem = picture.problem
            raise CortexNavError(
                ErrorCode.ROBOT_NOT_READY,
                "The robot cannot plan now: the robot bridge does not answer."
                + ("" if problem is None else f" {problem.message}"),
                "robot",
                action="Start the robot stack, wait until it reports ready, then plan again.",
                details={"bridge": None if problem is None else problem.model_dump(mode="json")},
            )
        settings = self._services.settings
        parameters = PlanJobParameters(
            target_id=target_id,
            service_url=service_url,
            bridge_url=settings.bridge_url,
            bridge_connect_timeout_s=settings.bridge_connect_timeout_s,
            bridge_timeout_s=settings.bridge_timeout_s,
            standoff_m=options.standoff_m,
            approach_direction=options.approach_direction,
            planner_id=options.planner_id,
            planning_time_s=options.planning_time_s,
            planning_attempts=options.planning_attempts,
            velocity_scaling=options.velocity_scaling,
            acceleration_scaling=options.acceleration_scaling,
        )
        job = self._services.engine.submit(
            project_id=store.project_id,
            kind=JobKind.ROBOT_PLAN,
            parameters=parameters.model_dump(mode="json"),
            input_revisions={object_key("target", target_id): target.revision},
            trace_id=trace_id,
        )
        plan_id = plan_id_of_job(job.id)
        self._publish(
            store.project_id,
            "robot.plan_requested",
            {"plan_id": plan_id, "job_id": job.id, "target_id": target_id},
            trace_id,
        )
        return job, plan_id

    # ------------------------------------------------------------------ storing plans

    def _store_plan(
        self,
        store: ProjectStore,
        plan_id: str,
        state: RobotActionState,
        trace_id: str | None,
        record: ExecutionRecord | None = None,
    ) -> RobotPlan:
        """Write a plan's new state, and the record of its execution when there is one."""
        key = object_key("robot_plan", plan_id)
        staged = None
        if record is not None:
            with store.artifact_writer(extension="json", media_type="application/json") as writer:
                writer.write(record.model_dump_json(by_alias=True, indent=1).encode("utf-8"))
            staged = writer.finish()

        def change(editor: ManifestEditor) -> RobotPlan:
            before = store.manifest
            current = editor.get(key)
            if not isinstance(current, RobotPlan):
                raise CortexNavError(
                    ErrorCode.NOT_FOUND, f"The project has no robot plan {plan_id!r}.", key
                )
            lineage, mark = before.lineage.get(key), before.invalidations.get(key)
            stored = editor.put(
                current.updated(state=state, updated_utc=editor.now_utc),
                expected_revision=editor.revision_of(key),
            )
            parameters: dict[str, JsonValue] = {} if lineage is None else dict(lineage.parameters)
            artifact_ids = [] if lineage is None else list(lineage.artifact_ids)
            if staged is not None and record is not None:
                ref = editor.commit_artifact(staged)
                parameters[_EXECUTION_ARTIFACT_KEY] = ref.id
                parameters[_EXECUTION_KEY] = record.summary()
                if ref.id not in artifact_ids:
                    artifact_ids.append(ref.id)
            if lineage is not None:
                editor.record_lineage(
                    key,
                    input_revisions=lineage.input_revisions,
                    parameters=parameters,
                    job_id=lineage.job_id,
                    artifact_ids=artifact_ids,
                )
            reason = stored.invalidated_reason or (None if mark is None else mark.reason)
            if reason is not None:
                editor.mark_invalid(key, reason, caused_by=None if mark is None else mark.caused_by)
            return stored

        return self._services.projects.edit(
            store, change, cause=f"robot_plan:{plan_id}", trace_id=trace_id
        )

    def _mark_invalid(
        self, store: ProjectStore, plan_id: str, check: PlanCheck, trace_id: str | None
    ) -> None:
        key = object_key("robot_plan", plan_id)
        reason = check.invalidations[0].message
        self._services.projects.edit(
            store,
            lambda editor: editor.mark_invalid(key, reason),
            cause=f"robot_plan:{plan_id}",
            trace_id=trace_id,
        )
        self._publish(
            store.project_id,
            "robot.plan_invalidated",
            {
                "plan_id": plan_id,
                "reasons": [
                    item.model_dump(mode="json") for item in check.invalidations[:_REASON_LIMIT]
                ],
            },
            trace_id,
        )

    # ------------------------------------------------------------------ execution

    def execute(self, store: ProjectStore, plan_id: str, trace_id: str | None) -> ExecutionRecord:
        """Check a stored plan once more and start its supervised execution.

        Raises ``CortexNavError``: ``NOT_FOUND`` for an unknown plan; ``INVALID_STATE``
        for a plan that is not ``READY``; ``PLAN_INVALIDATED`` with every reason when
        anything the plan depends on has changed (the plan is then marked invalid);
        the blocking condition's own code (``TRACKING_STALE``, ``ROBOT_NOT_READY``,
        ``BRIDGE_UNAVAILABLE`` and so on) when the plan is still valid but cannot run now.
        """
        with self._start_lock:
            if self._closing.is_set():
                raise CortexNavError(
                    ErrorCode.INVALID_STATE,
                    "The service is shutting down and starts no motion.",
                    "robot",
                    recoverable=False,
                )
            plan = self.require_plan(store, plan_id)
            self._require_idle("another execution")
            if plan.state is not RobotActionState.READY:
                raise CortexNavError(
                    ErrorCode.INVALID_STATE,
                    f"Plan {plan_id} is {plan.state.value}; only a plan that is READY can be "
                    "executed, and a plan is executed once.",
                    f"robot_plan:{plan_id}",
                    action="Request a new plan.",
                    details={"state": plan.state.value},
                )
            check = self.check_plan(store, plan, ask_bridge=True)
            if check.invalidations:
                self._mark_invalid(store, plan_id, check, trace_id)
                raise _plan_invalidated(plan_id, check)
            if check.inputs is None or check.blocks:
                raise combined_error(check.blocks or check.invalidations, f"robot_plan:{plan_id}")
            try:
                monitor = begin_execution(
                    plan.snapshot, check.inputs, monotonic_ns(), policy=plan.validity_policy
                )
            except CortexNavError as error:
                again = self.check_plan(store, plan, ask_bridge=False)
                if error.code is ErrorCode.PLAN_INVALIDATED and again.invalidations:
                    self._mark_invalid(store, plan_id, again, trace_id)
                    raise _plan_invalidated(plan_id, again) from error
                raise
            return self._start_motion(store, plan, monitor, trace_id)

    def _start_motion(
        self,
        store: ProjectStore,
        plan: RobotPlan,
        monitor: ExecutionMonitorState,
        trace_id: str | None,
    ) -> ExecutionRecord:
        assert plan.bridge_plan_id is not None, "a READY plan names its plan at the bridge"
        project_id = store.project_id
        # Written first: a service that dies during the motion finds the plan as running.
        self._journal.add(project_id, plan.id)
        self._store_plan(store, plan.id, RobotActionState.EXECUTING, trace_id)
        requested = monotonic_ns()
        accepted_ns: int | None = None
        first_state: RobotActionState | None = None
        duration: float | None = None
        try:
            accepted = self._services.bridge.execute_plan(plan.bridge_plan_id)
        except CortexNavError as error:
            sent = error.code is ErrorCode.BRIDGE_UNAVAILABLE and bool(
                error.details.get("request_sent")
            )
            if not sent:
                self._store_plan(store, plan.id, RobotActionState.READY, trace_id)
                self._journal.remove(project_id, plan.id)
                raise self._refused_start(store, plan, error, trace_id) from error
        else:
            accepted_ns = monotonic_ns()
            first_state = RobotActionState(accepted.state.value)
            duration = accepted.trajectory_duration_s
        hooks = RunHooks(
            latest_sample=lambda: self._tracking.triple(project_id).latest,
            manifest=lambda: store.manifest,
            state_changed=lambda run, old, new: self._state_changed(store, run, old, new),
            stop_event=lambda run, kind, payload: self._publish(
                project_id, kind, payload, run.trace_id
            ),
            finished=lambda run, record: self._finished(store, run, record),
            closing=self._closing,
        )
        run = ExecutionRun(
            project_id=project_id,
            plan=plan,
            monitor=monitor,
            bridge=self._watch.client,
            hooks=hooks,
            requested_monotonic_ns=requested,
            accepted_monotonic_ns=accepted_ns,
            first_state=first_state,
            trajectory_duration_s=duration,
            trace_id=trace_id,
        )
        with self._lock:
            self._active = run
        self._publish(
            project_id,
            "robot.execution_started",
            {
                "plan_id": plan.id,
                "bridge_plan_id": plan.bridge_plan_id,
                "accepted": accepted_ns is not None,
                "trajectory_duration_s": duration,
                "monitoring_interval_s": monitor.monitoring_interval_s,
            },
            trace_id,
        )
        record = run.record()
        run.start()
        return record

    def _refused_start(
        self, store: ProjectStore, plan: RobotPlan, error: CortexNavError, trace_id: str | None
    ) -> CortexNavError:
        """The error for an execute request the bridge did not take."""
        if error.code not in (ErrorCode.NOT_FOUND, ErrorCode.PLAN_INVALIDATED):
            return trimmed_error(error)
        reason = _invalidation(
            f"The robot bridge no longer accepts the plan: {error.message}",
            f"robot_plan:{plan.id}",
            bridge=trimmed_error(error).to_dict(),
        )
        check = PlanCheck(plan, (reason,), ())
        self._mark_invalid(store, plan.id, check, trace_id)
        return _plan_invalidated(plan.id, check)

    def _state_changed(
        self, store: ProjectStore, run: ExecutionRun, old: RobotActionState, new: RobotActionState
    ) -> None:
        self._publish(
            store.project_id,
            "robot.execution_state_changed",
            {"plan_id": run.plan_id, "from_state": old.value, "to_state": new.value},
            run.trace_id,
        )
        if new.is_terminal:
            return  # stored once, with the record, when the run ends
        try:
            self._store_plan(store, run.plan_id, new, run.trace_id)
        except Exception:  # the motion is still supervised; the state is stored at its end
            _log.exception("plan state not stored", extra={"plan_id": run.plan_id})

    def _finished(self, store: ProjectStore, run: ExecutionRun, record: ExecutionRecord) -> None:
        key = (store.project_id, run.plan_id)
        stored = True
        try:
            self._store_plan(store, run.plan_id, record.state, run.trace_id, record)
        except Exception:
            stored = False
            _log.exception("execution record not stored", extra={"plan_id": run.plan_id})
        with self._lock:
            self._records[key] = record
            if self._active is run:
                self._active = None
            if stored and record.state.is_terminal:
                self._journal.remove(*key)
            else:
                self._unsettled.add(key)  # settled with the bridge by the reconciliation
        self._publish(
            store.project_id,
            "robot.execution_finished",
            {"plan_id": run.plan_id, **record.summary()},
            run.trace_id,
        )

    # ------------------------------------------------------------------ stop

    def stop(self, project_id: str, reason: str | None, trace_id: str | None) -> StopOutcome:
        """Forward a stop request to the bridge now and report what the bridge answered.

        When the bridge does not answer and a motion is supervised, the request is repeated
        on every monitoring tick until it does. Raises the bridge client's
        ``CortexNavError(BRIDGE_UNAVAILABLE)`` in that case.
        """
        with self._lock:
            active = self._active
        requested = monotonic_ns()
        cause = StopCause(
            kind=CAUSE_USER_REQUEST,
            reason=ErrorInfo.from_error(
                CortexNavError(
                    ErrorCode.JOB_CANCELLED,
                    "The user requested a stop." + (f" ({reason})" if reason else ""),
                    "robot",
                    action="Request a new plan when ready to continue.",
                )
            ),
            onset_monotonic_ns=requested,
            detected_monotonic_ns=requested,
        )

        def send() -> StopResult:
            return self._watch.client.stop(reason or CAUSE_USER_REQUEST)

        try:
            if active is None:
                sent, result = requested, send()
            else:
                sent, result = active.request_stop(cause, send)
        except CortexNavError as error:
            raise CortexNavError(
                error.code,
                error.message
                + (
                    " The stop request is repeated until the bridge answers."
                    if active is not None
                    else ""
                ),
                error.affected,
                recoverable=error.recoverable,
                action=error.action,
                details={**trimmed_error(error).details, "stop_pending": active is not None},
            ) from error
        plan_id: str | None = None
        if active is not None:
            plan_id = active.plan_id
            project_id = active.project_id
        else:
            self._publish(
                project_id,
                "robot.stop_requested",
                {
                    "plan_id": None,
                    "cause": CAUSE_USER_REQUEST,
                    "reason": cause.reason.model_dump(mode="json"),
                    "requested_monotonic_ns": sent,
                    "bridge_accepted": result.accepted,
                    "bridge_state": result.state.value,
                },
                trace_id,
            )
        return StopOutcome(
            result=result,
            requested_monotonic_ns=sent,
            plan_id=plan_id,
            execution=None if active is None else active.record(),
        )

    # ------------------------------------------------------------------ restart

    def settle(self, store: ProjectStore) -> None:
        """Hand plans of a project that are stored as running, but that nobody supervises,
        to the reconciliation. Called when a project's plans are read."""
        with self._lock:
            active = self._active
            supervised = None if active is None else (active.project_id, active.plan_id)
            for plan in store.manifest.robot_plans.values():
                key = (store.project_id, plan.id)
                if plan.state in _UNFINISHED_PLAN_STATES and key != supervised:
                    self._unsettled.add(key)

    def _reconcile(self) -> None:
        """Settle plans that are stored as running and that nobody supervises.

        At start these are the executions a previous run of the service left in its
        journal. Nothing is resumed: a robot that still moves is stopped, and a plan keeps
        an unknown outcome until the bridge confirms how its motion ended.
        """
        with self._lock:
            self._unsettled.update(self._journal.entries())
        while not self._closing.is_set():
            with self._lock:
                pending = sorted(self._unsettled)
            if pending:
                picture = self._watch.refresh()
                for key in pending:
                    if self._reconcile_one(*key, picture):
                        with self._lock:
                            self._unsettled.discard(key)
                        self._journal.remove(*key)
            wait_until(monotonic_ns() + s_to_ns(_RECONCILE_INTERVAL_S), self._closing)

    def _reconcile_one(self, project_id: str, plan_id: str, picture: BridgePicture) -> bool:
        """Apply the restart rule to one plan; returns whether its outcome is now settled."""
        try:
            store = self._services.projects.get(project_id)
        except CortexNavError:
            return True  # the project is gone; there is no plan left to settle
        with self._lock:
            active = self._active
        if active is not None and (active.project_id, active.plan_id) == (project_id, plan_id):
            return True  # supervised again
        current = store.manifest.robot_plans.get(plan_id)
        if current is None or current.state not in _UNFINISHED_PLAN_STATES:
            return True
        bridge_plan_id = current.bridge_plan_id or current.id
        decision = reconcile_robot_action(
            current.state, bridge_plan_id, _action_report(picture.state, bridge_plan_id)
        )
        new_state = decision.state
        stop_sent = False
        if decision.request_stop:
            try:
                self._watch.client.stop("service restarted during execution")
            except CortexNavError:
                return False  # asked again on the next round
            stop_sent, new_state = True, RobotActionState.STOPPING
        settled = decision.confirmed and new_state.is_terminal
        try:
            if settled:
                record = self._reconciled_record(
                    store, current, new_state, picture.state, decision.explanation
                )
                self._store_plan(store, plan_id, new_state, None, record)
                with self._lock:
                    self._records[(project_id, plan_id)] = record
            elif new_state is not current.state:
                self._store_plan(store, plan_id, new_state, None)
        except Exception:
            _log.exception("reconciled plan not stored", extra={"plan_id": plan_id})
            return False
        if settled or new_state is not current.state:
            self._publish(
                project_id,
                "robot.execution_reconciled",
                {
                    "plan_id": plan_id,
                    "from_state": current.state.value,
                    "to_state": new_state.value,
                    "confirmed": decision.confirmed,
                    "stop_requested": stop_sent,
                    "resume_movement": decision.resume_movement,
                    "explanation": decision.explanation,
                },
            )
        return settled

    def _reconciled_record(
        self,
        store: ProjectStore,
        plan: RobotPlan,
        state: RobotActionState,
        bridge: BridgeState | None,
        explanation: str,
    ) -> ExecutionRecord:
        bridge_plan_id = plan.bridge_plan_id or plan.id
        timing = None
        if bridge is not None and bridge.execution.timing.plan_id == bridge_plan_id:
            timing = bridge.execution.timing
        previous = self.execution_record(store, plan.id)
        return ExecutionRecord(
            project_id=store.project_id,
            plan_id=plan.id,
            bridge_plan_id=bridge_plan_id,
            state=state,
            confirmed=True,
            explanation=explanation,
            reconciled=True,
            started_utc=plan.updated_utc if previous is None else previous.started_utc,
            finished_utc=utc_now_iso(),
            planning_time_s=plan.planning_time_s,
            trajectory_duration_s=None if timing is None else timing.trajectory_duration_s,
            execution_duration_s=None if timing is None else timing.duration_s,
            T_base_link_from_pointer_tip=None if bridge is None else tip_transform(bridge),
        )
