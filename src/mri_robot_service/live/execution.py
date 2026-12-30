"""One supervised execution of a robot plan, and the record it leaves.

:class:`ExecutionRun` owns the monitor of a running motion. Its thread ticks at the
workcell's monitoring interval: it reads the newest tracking sample and the bridge's state,
advances the monitor of :mod:`mri_robot_core.navigation`, and sends the stop request when
the monitor asks for one. The state it reports is always the one the bridge reports; while
the bridge does not answer, the outcome is unknown.

Besides the monitor's own reasons to stop (tracking lost, phantom moved, the user's
request) a run stops when an input of the plan changes in the project and when the service
shuts down. Those two are registered with the monitor as external stop requests, and the
run keeps the true cause for its record.

Every time is a reading of :func:`mri_robot_core.clock.monotonic_ns`, comparable with the
bridge's ``*_mono_raw_ns`` fields; durations are seconds.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from mri_robot_core.clock import monotonic_ns, ns_to_s, s_to_ns, sleep_until_ns, utc_now_iso
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import (
    FRAME_BASE_LINK,
    FRAME_POINTER_TIP,
    ErrorInfo,
    RobotActionState,
    RobotJointState,
    RobotPlan,
    TrackingSample,
    Transform,
)
from mri_robot_core.navigation import (
    ExecutionMonitorState,
    advance_execution,
    record_stop_requested,
    request_user_stop,
)
from mri_robot_core.project import ProjectManifest
from mri_robot_service.bridge_client import (
    BridgeClient,
    BridgeExecutionTiming,
    BridgeState,
    StopResult,
)
from mri_robot_service.live.inputs import plan_action_state
from mri_robot_service.logging_setup import get_logger

__all__ = [
    "CAUSE_INPUT_CHANGED",
    "CAUSE_SERVICE_SHUTDOWN",
    "CAUSE_USER_REQUEST",
    "EXECUTION_SCHEMA",
    "ExecutionRecord",
    "ExecutionRun",
    "RunHooks",
    "StopCause",
    "StopTimes",
    "input_fingerprint",
    "tip_transform",
]

EXECUTION_SCHEMA: Final = "cortexnav.robot_execution"

CAUSE_USER_REQUEST: Final = "user_request"
CAUSE_INPUT_CHANGED: Final = "input_changed"
CAUSE_SERVICE_SHUTDOWN: Final = "service_shutdown"

_SHUTDOWN_WAIT_S: Final = 2.5
"""How long a run keeps monitoring after the service began to shut down."""

_log = get_logger("robot")


class StopCause(BaseModel):
    """Why a stop was requested and when the reason arose (raw monotonic nanoseconds).

    ``kind`` is ``tracking_lost``, ``phantom_moved``, ``user_request``, ``input_changed`` or
    ``service_shutdown``.
    """

    model_config = ConfigDict(extra="forbid")

    kind: str
    reason: ErrorInfo
    onset_monotonic_ns: int
    detected_monotonic_ns: int


class StopTimes(BaseModel):
    """The moments of a stop on the raw monotonic clock, and the intervals between them.

    ``requested_monotonic_ns`` is when the service sent the stop request the bridge
    answered; ``bridge_requested_monotonic_ns`` is when the bridge registered it;
    ``acknowledged_monotonic_ns`` is when the execution action acknowledged the stop and
    ``at_rest_monotonic_ns`` when the robot had come to rest, both as the bridge reports
    them. A member is ``None`` until its moment has passed. ``reaction_s`` runs from the
    onset of the cause to the request. These are times of a kinematic simulation.
    """

    model_config = ConfigDict(extra="forbid")

    cause: StopCause
    requested_monotonic_ns: int | None = None
    bridge_accepted: bool | None = None
    bridge_requested_monotonic_ns: int | None = None
    acknowledged_monotonic_ns: int | None = None
    at_rest_monotonic_ns: int | None = None
    request_to_acknowledge_s: float | None = None
    request_to_rest_s: float | None = None
    bridge_stop_latency_s: float | None = None
    bridge_stop_to_rest_s: float | None = None
    reaction_s: float | None = None
    within_monitoring_interval: bool | None = None


class ExecutionRecord(BaseModel):
    """What one execution of a plan did, as stored with the plan.

    ``state`` is the bridge's verdict; ``confirmed`` is false while the bridge has not
    confirmed how the motion ended. ``execution_duration_s`` is the bridge's own duration
    of the motion and ``observed_duration_s`` the time from the accepted execute request to
    the tick that saw the end. ``reconciled`` marks a record written after a restart for a
    motion whose end this service did not watch.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_name: str = Field(default=EXECUTION_SCHEMA, alias="schema")
    schema_version: int = 1
    project_id: str
    plan_id: str
    bridge_plan_id: str
    state: RobotActionState
    confirmed: bool
    explanation: str = ""
    reconciled: bool = False
    started_utc: str
    finished_utc: str | None = None
    execute_requested_monotonic_ns: int | None = None
    execute_accepted_monotonic_ns: int | None = None
    finished_monotonic_ns: int | None = None
    planning_time_s: float | None = None
    trajectory_duration_s: float | None = None
    execution_duration_s: float | None = None
    observed_duration_s: float | None = None
    stop: StopTimes | None = None
    monitoring_interval_s: float | None = None
    max_tick_gap_s: float | None = None
    ticks: int = 0
    final_joint_state: RobotJointState | None = None
    T_base_link_from_pointer_tip: Transform | None = None

    def summary(self) -> dict[str, JsonValue]:
        """The few numbers kept in the plan's lineage and sent with the final event."""
        stop = self.stop
        return {
            "state": self.state.value,
            "confirmed": self.confirmed,
            "reconciled": self.reconciled,
            "planning_time_s": self.planning_time_s,
            "execution_duration_s": self.execution_duration_s,
            "observed_duration_s": self.observed_duration_s,
            "stop_cause": None if stop is None else stop.cause.kind,
            "stop_request_to_acknowledge_s": None
            if stop is None
            else stop.request_to_acknowledge_s,
            "stop_request_to_rest_s": None if stop is None else stop.request_to_rest_s,
            "stop_reaction_s": None if stop is None else stop.reaction_s,
            "max_tick_gap_s": self.max_tick_gap_s,
        }


def tip_transform(state: BridgeState) -> Transform | None:
    """``T_base_link_from_pointer_tip`` of a bridge state document, in metres."""
    tip = state.tip
    if tip is None:
        return None
    return Transform(
        id="T_base_link_from_pointer_tip",
        parent_frame=FRAME_BASE_LINK,
        child_frame=FRAME_POINTER_TIP,
        matrix=tip.matrix,
        source="robot_bridge",
    )


def input_fingerprint(manifest: ProjectManifest, plan: RobotPlan) -> dict[str, int]:
    """Revision of everything in the project a plan depends on, by key.

    The target, its volume, the registrations and what they were computed from, the
    calibrations, the transforms of the frame chain and the tracking configuration. The
    entry ``invalidated`` is 1 when the project marks the plan invalid.
    """
    snapshot = plan.snapshot
    keys = {
        f"target:{snapshot.target_id}",
        f"volume:{snapshot.volume_id}",
        f"point_registration:{snapshot.point_registration_id}",
        f"camera_calibration:{snapshot.camera_calibration_id}",
        f"board_calibration:{snapshot.board_calibration_id}",
        "tracking",
        *(f"transform:{transform_id}" for transform_id in snapshot.chain_transform_versions),
    }
    point = manifest.point_registrations.get(snapshot.point_registration_id)
    if point is not None:
        keys.update(point.input_revisions)
    if snapshot.image_registration_id is not None:
        keys.add(f"image_registration:{snapshot.image_registration_id}")
        image = manifest.image_registrations.get(snapshot.image_registration_id)
        if image is not None:
            keys.update(image.input_revisions)
    fingerprint = {key: manifest.revision_of(key) for key in sorted(keys)}
    fingerprint["invalidated"] = int(f"robot_plan:{plan.id}" in manifest.invalidations)
    return fingerprint


def _input_change(before: Mapping[str, int], now: Mapping[str, int]) -> ErrorInfo | None:
    changed = [key for key in sorted(now) if now[key] != before.get(key)]
    if not changed:
        return None
    key = changed[0]
    if key == "invalidated":
        message = "The project marked the plan invalid during its execution."
    else:
        message = (
            f"An input of the plan changed during its execution: {key} went from revision "
            f"{before.get(key)} to {now[key]}."
        )
    return ErrorInfo.from_error(
        CortexNavError(
            ErrorCode.PLAN_INVALIDATED,
            message,
            key if key != "invalidated" else "robot_plan",
            action="Request a new plan.",
            details={"changed": changed},
        )
    )


@dataclass(frozen=True)
class RunHooks:
    """What a run needs from the service around it.

    ``latest_sample`` returns the newest tracking sample of the project. ``manifest``
    returns the project's present manifest. ``state_changed`` is called on the run's thread
    when the shown state changes, ``stop_event`` when a stop was requested or acknowledged
    (event type and payload), and ``finished`` once, with the final record. ``closing`` is
    set when the service shuts down.
    """

    latest_sample: Callable[[], TrackingSample | None]
    manifest: Callable[[], ProjectManifest]
    state_changed: Callable[[ExecutionRun, RobotActionState, RobotActionState], None]
    stop_event: Callable[[ExecutionRun, str, Mapping[str, JsonValue]], None]
    finished: Callable[[ExecutionRun, ExecutionRecord], None]
    closing: threading.Event


@dataclass
class _ExternalStop:
    cause: StopCause
    sent_monotonic_ns: int | None
    result: StopResult | None


class ExecutionRun:
    """The supervised execution of one plan. Start it once, after the execute request.

    ``monitor`` is the state returned by ``begin_execution``. ``accepted_monotonic_ns`` is
    when the bridge accepted the execute request, or ``None`` when the request was sent but
    not answered, in which case the run starts with an unknown outcome.
    """

    def __init__(
        self,
        *,
        project_id: str,
        plan: RobotPlan,
        monitor: ExecutionMonitorState,
        bridge: BridgeClient,
        hooks: RunHooks,
        requested_monotonic_ns: int,
        accepted_monotonic_ns: int | None,
        first_state: RobotActionState | None,
        trajectory_duration_s: float | None,
        trace_id: str | None,
    ) -> None:
        assert plan.bridge_plan_id is not None, "a stored plan names its plan at the bridge"
        self.project_id = project_id
        self.plan_id = plan.id
        self.bridge_plan_id = plan.bridge_plan_id
        self.trace_id = trace_id
        self._plan = plan
        self._bridge = bridge
        self._hooks = hooks
        self._lock = threading.Lock()
        self._gate = threading.Lock()  # held by a tick, and by a stop request being sent
        self._monitor = monitor
        self._first_state = first_state
        self._started_utc = utc_now_iso()
        self._requested_ns = requested_monotonic_ns
        self._accepted_ns = accepted_monotonic_ns
        self._trajectory_duration_s = trajectory_duration_s
        self._external: _ExternalStop | None = None
        self._cause: StopCause | None = None
        self._stop_sent_ns: int | None = None
        self._stop_result: StopResult | None = None
        self._acknowledged_announced = False
        self._timing: BridgeExecutionTiming | None = None
        self._last_state: BridgeState | None = None
        self._ticks = 0
        self._fingerprint = input_fingerprint(hooks.manifest(), plan)
        self._generation = hooks.manifest().generation
        self._shown = RobotActionState.EXECUTING
        self._thread = threading.Thread(target=self._run, name=f"execution-{plan.id}", daemon=True)

    # ------------------------------------------------------------------ control

    def start(self) -> None:
        """Start monitoring."""
        self._thread.start()

    def join(self, timeout_s: float) -> None:
        """Wait for the monitoring thread to end."""
        if self._thread.is_alive():
            self._thread.join(timeout_s)

    @property
    def state(self) -> RobotActionState:
        """The state to show: what the bridge reports, ``UNKNOWN`` while it is silent."""
        with self._lock:
            return self._monitor.state

    def register_stop(
        self, cause: StopCause, sent_monotonic_ns: int | None, result: StopResult | None
    ) -> None:
        """Register a stop decided outside the monitor.

        ``sent_monotonic_ns`` and ``result`` describe a stop request the caller already
        sent to the bridge; with ``None`` the run sends it on its next tick and repeats it
        until the bridge answers. The first registered stop stands.
        """
        with self._lock:
            if self._external is None:
                self._external = _ExternalStop(cause, sent_monotonic_ns, result)

    def request_stop(
        self, cause: StopCause, send: Callable[[], StopResult]
    ) -> tuple[int, StopResult]:
        """Send a stop request for this run on the calling thread and register it.

        ``send`` asks the bridge to stop. No monitoring tick runs between the request and
        its registration, so the run cannot see the robot stopped before it knows that a
        stop was asked for, by whom and when. Returns the raw monotonic time just before
        the request left and the bridge's answer.

        Raises what ``send`` raises; the stop is then registered as pending and the run
        repeats it until the bridge answers.
        """
        with self._gate:
            sent = monotonic_ns()
            try:
                result = send()
            except CortexNavError:
                self.register_stop(cause, None, None)
                raise
            self.register_stop(cause, sent, result)
            return sent, result

    # ------------------------------------------------------------------ the loop

    def _run(self) -> None:
        interval_ns = s_to_ns(self._monitor.monitoring_interval_s)
        closing_since: int | None = None
        try:
            self._first_tick()
            deadline = monotonic_ns()
            while not self._monitor.state.is_terminal:
                deadline += interval_ns
                sleep_until_ns(deadline, max_slice_s=0.01)
                now = monotonic_ns()
                if now - deadline > interval_ns:
                    deadline = now  # a late tick is not made up for by a burst of ticks
                with self._gate:
                    self._tick()
                if self._hooks.closing.is_set():
                    closing_since = closing_since or monotonic_ns()
                    self._stop_for_shutdown(closing_since)
                    if ns_to_s(monotonic_ns() - closing_since) > _SHUTDOWN_WAIT_S:
                        break
            if self._last_state is None:
                self._read_bridge()  # the motion ended before the first tick
        except Exception:  # the record must be written whatever went wrong
            _log.exception("execution monitor failed", extra={"plan_id": self.plan_id})
        self._hooks.finished(self, self.record())

    def _first_tick(self) -> None:
        """Tell the monitor what the execute request's answer said."""
        monitor = self._monitor
        if self._accepted_ns is None:
            # The request left and no answer came back: the bridge may be running the plan.
            monitor = monitor.model_copy(update={"bridge_seen_active": True})
        elif self._first_state is not None:
            monitor = advance_execution(monitor, monotonic_ns(), None, self._first_state)
        self._adopt(monitor)

    def _stop_for_shutdown(self, since_ns: int) -> None:
        cause = StopCause(
            kind=CAUSE_SERVICE_SHUTDOWN,
            reason=ErrorInfo.from_error(
                CortexNavError(
                    ErrorCode.JOB_CANCELLED,
                    "The service is shutting down, so the motion it supervises is stopped.",
                    "robot",
                    action="Start the service again; the plan's outcome is reconciled with "
                    "the robot bridge at start-up.",
                )
            ),
            onset_monotonic_ns=since_ns,
            detected_monotonic_ns=since_ns,
        )
        self.register_stop(cause, None, None)

    def _tick(self) -> None:
        self._ticks += 1
        monitor = self._apply_external(self._monitor)
        monitor = self._check_inputs(monitor)
        sample = self._hooks.latest_sample()
        state = self._read_bridge()
        action = None if state is None else plan_action_state(state.execution, self.bridge_plan_id)
        if action is RobotActionState.READY and monitor.bridge_seen_active:
            # The bridge answers, is not running the action and has no result for it: the
            # action ended without one, whether or not a stop was under way.
            action = RobotActionState.ABORTED
        monitor = advance_execution(monitor, monotonic_ns(), sample, action)
        if monitor.violation is not None and self._cause is None:
            violation = monitor.violation
            self._cause = StopCause(
                kind=violation.kind.value,
                reason=violation.reason,
                onset_monotonic_ns=violation.onset_monotonic_ns,
                detected_monotonic_ns=violation.detected_monotonic_ns,
            )
        if monitor.stop_pending:
            monitor = self._send_stop(monitor)
        self._adopt(monitor)
        self._announce_acknowledgement()

    def _apply_external(self, monitor: ExecutionMonitorState) -> ExecutionMonitorState:
        with self._lock:
            external = self._external
        if external is None or monitor.violation is not None or monitor.state.is_terminal:
            return monitor
        onset = max(external.cause.onset_monotonic_ns, monitor.last_tick_monotonic_ns)
        monitor = request_user_stop(monitor, onset)
        self._cause = external.cause
        if external.sent_monotonic_ns is not None:
            self._stop_sent_ns = external.sent_monotonic_ns
            self._stop_result = external.result
            monitor = record_stop_requested(monitor, max(external.sent_monotonic_ns, onset))
            self._announce_stop_requested()
        return monitor

    def _check_inputs(self, monitor: ExecutionMonitorState) -> ExecutionMonitorState:
        manifest = self._hooks.manifest()
        if manifest.generation == self._generation:
            return monitor
        self._generation = manifest.generation
        reason = _input_change(self._fingerprint, input_fingerprint(manifest, self._plan))
        if reason is None or monitor.violation is not None or monitor.state.is_terminal:
            return monitor
        now = max(monotonic_ns(), monitor.last_tick_monotonic_ns)
        self._cause = StopCause(
            kind=CAUSE_INPUT_CHANGED,
            reason=reason,
            onset_monotonic_ns=now,
            detected_monotonic_ns=now,
        )
        return request_user_stop(monitor, now)

    def _read_bridge(self) -> BridgeState | None:
        try:
            state = self._bridge.state()
        except CortexNavError:
            return None
        self._last_state = state
        if state.execution.timing.plan_id == self.bridge_plan_id:
            self._timing = state.execution.timing
        return state

    def _send_stop(self, monitor: ExecutionMonitorState) -> ExecutionMonitorState:
        cause = self._cause
        sent = monotonic_ns()
        try:
            result = self._bridge.stop(None if cause is None else cause.kind)
        except CortexNavError:
            return monitor  # still pending: repeated on the next tick
        self._stop_sent_ns, self._stop_result = sent, result
        monitor = record_stop_requested(monitor, sent)
        self._announce_stop_requested()
        return monitor

    def _adopt(self, monitor: ExecutionMonitorState) -> None:
        with self._lock:
            previous, self._monitor = self._shown, monitor
            self._shown = monitor.state
        if monitor.state is not previous:
            self._hooks.state_changed(self, previous, monitor.state)

    # ------------------------------------------------------------------ events

    def _announce_stop_requested(self) -> None:
        cause, result = self._cause, self._stop_result
        self._hooks.stop_event(
            self,
            "robot.stop_requested",
            {
                "plan_id": self.plan_id,
                "cause": None if cause is None else cause.kind,
                "reason": None if cause is None else cause.reason.model_dump(mode="json"),
                "requested_monotonic_ns": self._stop_sent_ns,
                "bridge_accepted": None if result is None else result.accepted,
                "bridge_state": None if result is None else result.state.value,
            },
        )

    def _announce_acknowledgement(self) -> None:
        timing = self._timing
        if (
            self._acknowledged_announced
            or self._stop_sent_ns is None  # only a stop this service asked for
            or timing is None
            or timing.stop_acknowledged_mono_raw_ns is None
        ):
            return
        self._acknowledged_announced = True
        times = self._stop_times()
        self._hooks.stop_event(
            self,
            "robot.stop_acknowledged",
            {
                "plan_id": self.plan_id,
                "requested_monotonic_ns": None if times is None else times.requested_monotonic_ns,
                "acknowledged_monotonic_ns": timing.stop_acknowledged_mono_raw_ns,
                "at_rest_monotonic_ns": timing.motion_ceased_mono_raw_ns,
                "request_to_acknowledge_s": (
                    None if times is None else times.request_to_acknowledge_s
                ),
            },
        )

    # ------------------------------------------------------------------ the record

    def _stop_times(self) -> StopTimes | None:
        cause = self._cause
        if cause is None:
            return None
        timing, result, sent = self._timing, self._stop_result, self._stop_sent_ns
        monitor = self._monitor
        acknowledged = None if timing is None else timing.stop_acknowledged_mono_raw_ns
        at_rest = None if timing is None else timing.motion_ceased_mono_raw_ns
        bridge_requested = None if timing is None else timing.stop_requested_mono_raw_ns
        if bridge_requested is None and result is not None:
            bridge_requested = result.stop_requested_mono_raw_ns

        def since_request(moment: int | None) -> float | None:
            return None if moment is None or sent is None else ns_to_s(moment - sent)

        return StopTimes(
            cause=cause,
            requested_monotonic_ns=sent,
            bridge_accepted=None if result is None else result.accepted,
            bridge_requested_monotonic_ns=bridge_requested,
            acknowledged_monotonic_ns=acknowledged,
            at_rest_monotonic_ns=at_rest,
            request_to_acknowledge_s=since_request(acknowledged),
            request_to_rest_s=since_request(at_rest),
            bridge_stop_latency_s=None if timing is None else timing.stop_latency_s,
            bridge_stop_to_rest_s=None if timing is None else timing.stop_to_rest_s,
            reaction_s=None if sent is None else ns_to_s(sent - cause.onset_monotonic_ns),
            within_monitoring_interval=monitor.stop_within_interval,
        )

    def record(self) -> ExecutionRecord:
        """The execution so far; final once the state is terminal."""
        with self._lock:
            monitor = self._monitor
        timing, last = self._timing, self._last_state
        terminal = monitor.state.is_terminal
        finished_ns = monitor.finished_monotonic_ns
        observed = None
        if finished_ns is not None and self._accepted_ns is not None:
            observed = ns_to_s(finished_ns - self._accepted_ns)
        joints: RobotJointState | None = None
        if terminal and last is not None and last.robot_state_known and last.joint_names:
            joints = RobotJointState(
                joint_names=last.joint_names, positions_rad=last.joint_positions
            )
        explanation = "The robot bridge reported the end of the motion."
        if not terminal:
            explanation = (
                "The end of the motion was not observed; the plan is reconciled with the "
                "robot bridge when it answers again."
            )
        return ExecutionRecord(
            project_id=self.project_id,
            plan_id=self.plan_id,
            bridge_plan_id=self.bridge_plan_id,
            state=monitor.state,
            confirmed=terminal,
            explanation=explanation,
            started_utc=self._started_utc,
            finished_utc=utc_now_iso() if terminal else None,
            execute_requested_monotonic_ns=self._requested_ns,
            execute_accepted_monotonic_ns=self._accepted_ns,
            finished_monotonic_ns=finished_ns,
            planning_time_s=self._plan.planning_time_s,
            trajectory_duration_s=self._trajectory_duration_s,
            execution_duration_s=None if timing is None else timing.duration_s,
            observed_duration_s=observed,
            stop=self._stop_times(),
            monitoring_interval_s=monitor.monitoring_interval_s,
            max_tick_gap_s=monitor.max_tick_gap_s,
            ticks=self._ticks,
            final_joint_state=joints,
            T_base_link_from_pointer_tip=(
                tip_transform(last) if terminal and last is not None else None
            ),
        )
