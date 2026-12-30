"""Snapshots, plan invalidation and the execution monitor."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from mri_robot_core import models as m
from mri_robot_core import navigation as n
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.geometry import ApproachDirection
from mri_robot_core.workcell import build_collision_scene

State = m.RobotActionState


def snapshot_of(state: n.NavigationInputs, kit: Any) -> m.PlanSnapshot:
    return n.build_plan_snapshot(state, n.check_planning(state, kit.now), kit.utc)


def judge(snapshot: m.PlanSnapshot, state: n.NavigationInputs, now: int) -> n.PlanValidityReport:
    return n.evaluate_plan_validity(snapshot, state, state.workcell.thresholds.policy, now)


class TestSnapshot:
    def test_contents(self, moving_state: n.NavigationInputs, kit: Any) -> None:
        snap = snapshot_of(moving_state, kit)
        assert (snap.target_id, snap.target_revision) == ("t1", 4)
        assert (snap.image_registration_id, snap.image_registration_version) == ("imgreg", 2)
        assert (snap.point_registration_id, snap.point_registration_version) == ("ptreg", 3)
        assert snap.camera_calibration_version == 2
        assert snap.scene_revision == moving_state.scene.revision
        assert snap.tracking_sequence == 40
        assert snap.standoff_m == 0.05
        assert snap.chain_transform_versions["T-ref-mov"] == 2
        assert "tracking-40" not in snap.chain_transform_versions
        np.testing.assert_allclose(snap.T_base_link_from_phantom, kit.T_base_from_phantom)

    def test_refused_when_planning_is_not_allowed(
        self, fixed_state: n.NavigationInputs, kit: Any
    ) -> None:
        with pytest.raises(CortexNavError) as info:
            snapshot_of(fixed_state.updated(target=None), kit)
        assert info.value.code is ErrorCode.NOT_FOUND

    def test_readiness_of_another_state(self, fixed_state: n.NavigationInputs, kit: Any) -> None:
        ready = n.check_planning(fixed_state, kit.now)
        with pytest.raises(CortexNavError, match="not made from this project state"):
            n.build_plan_snapshot(fixed_state.updated(target=None), ready, kit.utc)


def edited(state: n.NavigationInputs, what: str) -> n.NavigationInputs:
    """The state after one edit, with everything else brought up to date around it."""
    cell = state.workcell
    changes: dict[str, Any]
    if what == "target":
        moved = state.target.as_array() + np.array([0.001, 0, 0])
        changes = {"target": state.target.updated(position_m=moved, revision=5)}
    elif what == "other target":
        changes = {"target": state.target.updated(id="t2")}
    elif what == "volume":
        changes = {"volume": state.volume.updated(revision=2)}
    elif what == "point registration":
        changes = {
            "point_registration": state.point_registration.updated(version=4),
            "T_phantom_from_image_reference": state.T_phantom_from_image_reference.updated(
                version=4
            ),
        }
    elif what == "image registration":
        changes = {"image_registration": state.image_registration.updated(version=3)}
    elif what == "camera calibration":
        changes = {"camera_calibration": state.camera_calibration.updated(version=3)}
    elif what == "camera transform only":
        changes = {"T_base_link_from_camera": state.T_base_link_from_camera.updated(version=2)}
    elif what == "board calibration":
        changes = {"board_calibration": state.board_calibration.updated(version=2)}
    elif what == "tool calibration":
        tool = cell.pointer_tool.updated(version=2)
        changes = {"workcell": cell.updated(pointer_tool=tool)}
    elif what == "scene":
        table = cell.table.updated(size_m=(1.5, 1.2, 0.05))
        new_cell = cell.updated(table=table)
        pose = m.Transform.from_array(
            state.scene.T_base_link_from_phantom,
            id="p",
            parent_frame="base_link",
            child_frame="phantom",
            source="t",
        )
        scene = build_collision_scene(new_cell, pose, state.phantom)
        robot = state.robot.updated(scene_label=scene.label)
        changes = {"workcell": new_cell, "scene": scene, "robot": robot}
    elif what == "workcell without reloading the scene":
        table = cell.table.updated(size_m=(1.5, 1.2, 0.05))
        changes = {"workcell": cell.updated(table=table)}
    elif what == "fiducials":
        changes = {"current_revisions": {**state.current_revisions, "fiducials": 6}}
    elif what == "standoff":
        changes = {"standoff_m": 0.06}
    elif what == "direction":
        changes = {"approach_direction": ApproachDirection(vector=(0, 0, 1))}
    else:
        raise AssertionError(what)
    return state.updated(**changes)


class TestInvalidation:
    @pytest.mark.gate
    @pytest.mark.failure_scenario
    @pytest.mark.parametrize(
        ("what", "named", "planned", "current"),
        [
            ("target", "target", "t1 revision 4", "t1 revision 5"),
            ("other target", "target", "t1 revision 4", "t2 revision 4"),
            ("volume", "volume", "mov revision 1", "mov revision 2"),
            ("point registration", "point registration", "ptreg version 3", "ptreg version 4"),
            ("image registration", "image registration", "imgreg version 2", "imgreg version 3"),
            ("camera calibration", "camera calibration", "cam-1 version 2", "cam-1 version 3"),
            (
                "camera transform only",
                "frame chain transform",
                "T-base-cam version 1",
                "T-base-cam version 2",
            ),
            (
                "board calibration",
                "marker board calibration",
                "board-1 version 1",
                "board-1 version 2",
            ),
            (
                "tool calibration",
                "tool calibration",
                "pointer-tool-nominal version 1",
                "pointer-tool-nominal version 2",
            ),
            ("scene", "collision scene", "revision", "revision"),
            ("workcell without reloading the scene", "workcell geometry", "as in", "edited"),
            ("fiducials", "T_phantom_from_image_reference", "valid", "no longer valid"),
            ("standoff", "standoff", "50.000 mm", "60.000 mm"),
            ("direction", "approach direction", "in phantom", "(0.0000, 0.0000, 1.0000)"),
        ],
    )
    def test_an_edit_prevents_execution(
        self,
        moving_state: n.NavigationInputs,
        kit: Any,
        what: str,
        named: str,
        planned: str,
        current: str,
    ) -> None:
        snap = snapshot_of(moving_state, kit)
        assert judge(snap, moving_state, kit.now).executable
        after = edited(moving_state, what)
        report = judge(snap, after, kit.now)
        assert not report.valid
        assert not report.executable
        assert {item.code for item in report.invalidations} == {ErrorCode.PLAN_INVALIDATED}
        change = next(item for item in report.changes if item.what == named)
        assert planned in change.planned
        assert current in change.current
        assert change.planned != change.current
        with pytest.raises(CortexNavError) as info:
            n.begin_execution(snap, after, kit.now)
        assert info.value.code is ErrorCode.PLAN_INVALIDATED
        assert planned in info.value.message

    def test_newer_samples_alone_change_nothing(
        self, fixed_state: n.NavigationInputs, kit: Any
    ) -> None:
        snap = snapshot_of(fixed_state, kit)
        for step in range(1, 30):
            now = kit.now + step * 40 * kit.ms
            sample = kit.sample(sequence=40 + step, acquired_ns=now - 20 * kit.ms)
            robot = fixed_state.robot.updated(observed_monotonic_ns=now)
            report = judge(snap, fixed_state.updated(tracking=sample, robot=robot), now)
            assert report.executable, report
            assert report.phantom_translation_m == pytest.approx(0.0, abs=1e-12)

    @pytest.mark.parametrize(
        ("translation_m", "rotation_deg", "valid"),
        [
            (0.0019, 0.0, True),
            (0.0021, 0.0, False),
            (0.0, 0.9, True),
            (0.0, 1.1, False),
            (0.0019, 0.9, True),
        ],
    )
    def test_phantom_motion_thresholds(
        self,
        fixed_state: n.NavigationInputs,
        kit: Any,
        translation_m: float,
        rotation_deg: float,
        valid: bool,
    ) -> None:
        snap = snapshot_of(fixed_state, kit)
        sample = kit.sample(kit.moved(translation_m, rotation_deg), sequence=41)
        report = judge(snap, fixed_state.updated(tracking=sample), kit.now)
        assert report.valid is valid
        assert report.executable is valid
        assert report.phantom_translation_m == pytest.approx(translation_m, abs=1e-12)
        assert np.degrees(report.phantom_rotation_rad) == pytest.approx(rotation_deg, abs=1e-9)
        if not valid:
            assert [item.what for item in report.changes] == ["phantom pose"]

    def test_robot_start_state(self, fixed_state: n.NavigationInputs, kit: Any) -> None:
        snap = snapshot_of(fixed_state, kit)
        for delta, valid in ((0.004, True), (0.006, False), (2 * np.pi, False)):
            joints = list(fixed_state.robot.joint_state.positions_rad)
            joints[2] += delta
            robot = fixed_state.robot.updated(
                joint_state=fixed_state.robot.joint_state.updated(positions_rad=tuple(joints))
            )
            report = judge(snap, fixed_state.updated(robot=robot), kit.now)
            assert report.valid is valid
            assert report.max_joint_delta_rad == pytest.approx(delta)
        robot = fixed_state.robot.updated(
            joint_state=m.RobotJointState(joint_names=("a",), positions_rad=(0.0,))
        )
        assert not judge(snap, fixed_state.updated(robot=robot), kit.now).valid

    def test_stale_tracking_blocks_but_does_not_end_the_plan(
        self, fixed_state: n.NavigationInputs, kit: Any
    ) -> None:
        snap = snapshot_of(fixed_state, kit)
        now = kit.now + 400 * kit.ms
        report = judge(snap, fixed_state, now)
        assert report.valid
        assert not report.executable
        assert {item.code for item in report.blocks} == {ErrorCode.TRACKING_STALE}
        assert report.phantom_translation_m is None
        back = fixed_state.updated(tracking=kit.sample(sequence=50, acquired_ns=now - kit.ms))
        assert judge(snap, back, now + 10 * kit.ms).executable

    def test_removed_registration(self, fixed_state: n.NavigationInputs, kit: Any) -> None:
        snap = snapshot_of(fixed_state, kit)
        gone = fixed_state.updated(point_registration=None)
        change = next(
            c for c in judge(snap, gone, kit.now).changes if c.what == "point registration"
        )
        assert change.current == "none"


@pytest.fixture
def running(fixed_state: n.NavigationInputs, kit: Any) -> n.ExecutionMonitorState:
    return n.begin_execution(snapshot_of(fixed_state, kit), fixed_state, kit.now)


class TestExecutionMonitor:
    def test_quiet_execution_succeeds_only_on_acknowledgement(
        self, running: n.ExecutionMonitorState, kit: Any
    ) -> None:
        monitor = running
        for step in range(1, 40):
            now = kit.now + step * 50 * kit.ms
            sample = kit.sample(sequence=40 + step, acquired_ns=now - 15 * kit.ms)
            monitor = n.advance_execution(monitor, now, sample, State.EXECUTING)
            assert monitor.state is State.EXECUTING
            assert not monitor.stop_pending
        assert monitor.max_tick_gap_s == pytest.approx(0.05)
        done = n.advance_execution(monitor, now + kit.ms, None, State.SUCCEEDED)
        assert done.state is State.SUCCEEDED
        assert done.finished_monotonic_ns == now + kit.ms
        assert n.advance_execution(done, now + 9 * kit.ms, None, None) is done

    @pytest.mark.gate
    @pytest.mark.failure_scenario
    def test_phantom_motion_requests_a_stop_within_one_interval(
        self, running: n.ExecutionMonitorState, kit: Any
    ) -> None:
        interval = round(running.monitoring_interval_s * 1e9)
        first = kit.now + interval
        monitor = n.advance_execution(
            running,
            first,
            kit.sample(sequence=41, acquired_ns=first - 5 * kit.ms, processed_ns=first),
            State.EXECUTING,
        )
        assert monitor.violation is None
        processed = first + 7 * kit.ms
        shoved = kit.sample(
            kit.moved(0.004),
            sequence=42,
            acquired_ns=first + kit.ms,
            processed_ns=processed,
        )
        tick = first + interval
        monitor = n.advance_execution(monitor, tick, shoved, State.EXECUTING)
        assert monitor.state is State.STOPPING
        assert monitor.stop_pending
        assert monitor.violation.kind is n.ViolationKind.PHANTOM_MOVED
        assert monitor.violation.onset_monotonic_ns == processed
        assert monitor.violation.detected_monotonic_ns == tick
        assert "4.00 mm" in monitor.violation.reason.message
        monitor = n.record_stop_requested(monitor, tick + kit.ms)
        assert not monitor.stop_pending
        assert monitor.stop_reaction_s == pytest.approx(0.044)
        assert monitor.stop_within_interval

        # Nothing but the bridge's acknowledgement ends STOPPING, not even a recovery.
        for step, report in enumerate((State.EXECUTING, State.STOPPING, None, State.READY), 1):
            now = tick + step * interval
            calm = kit.sample(sequence=50 + step, acquired_ns=now - kit.ms, processed_ns=now)
            monitor = n.advance_execution(monitor, now, calm, report)
            assert monitor.state is State.STOPPING
            assert monitor.finished_monotonic_ns is None
        ended = n.advance_execution(monitor, now + interval, None, State.STOPPED)
        assert ended.state is State.STOPPED

    @pytest.mark.failure_scenario
    def test_stale_tracking_requests_a_stop(
        self, running: n.ExecutionMonitorState, kit: Any
    ) -> None:
        interval = round(running.monitoring_interval_s * 1e9)
        onset = kit.now - 60 * kit.ms + 250 * kit.ms
        monitor, now = running, kit.now
        while monitor.violation is None:
            assert now <= onset
            now += interval
            monitor = n.advance_execution(monitor, now, None, State.EXECUTING)
        assert monitor.violation.reason.code is ErrorCode.TRACKING_STALE
        assert monitor.violation.onset_monotonic_ns == onset
        assert n.record_stop_requested(monitor, now).stop_within_interval

    @pytest.mark.failure_scenario
    def test_rejected_pose_requests_a_stop_at_once(
        self, running: n.ExecutionMonitorState, kit: Any
    ) -> None:
        bad = kit.rejected(m.TrackingValidity.AMBIGUOUS_POSE, acquired_ns=kit.now + 10 * kit.ms)
        monitor = n.advance_execution(running, kit.now + 50 * kit.ms, bad, State.EXECUTING)
        assert monitor.violation.kind is n.ViolationKind.TRACKING_LOST
        assert monitor.violation.reason.code is ErrorCode.TRACKING_AMBIGUOUS
        assert monitor.violation.onset_monotonic_ns == kit.now + 14 * kit.ms

    def test_a_late_supervisor_is_visible(self, running: n.ExecutionMonitorState, kit: Any) -> None:
        now = kit.now + 1000 * kit.ms
        monitor = n.advance_execution(running, now, None, State.EXECUTING)
        monitor = n.record_stop_requested(monitor, now)
        assert monitor.max_tick_gap_s == pytest.approx(1.0)
        assert monitor.stop_within_interval is False

    def test_unsent_stop_stays_pending(self, running: n.ExecutionMonitorState, kit: Any) -> None:
        monitor = n.request_user_stop(running, kit.now + kit.ms)
        assert monitor.state is State.STOPPING
        for step in range(2, 5):
            monitor = n.advance_execution(monitor, kit.now + step * kit.ms, None, None)
            assert monitor.stop_pending
        assert monitor.violation.kind is n.ViolationKind.USER_REQUEST
        assert n.request_user_stop(monitor, kit.now + 9 * kit.ms) is monitor

    @pytest.mark.failure_scenario
    def test_lost_bridge_is_unknown_not_success(
        self, running: n.ExecutionMonitorState, kit: Any
    ) -> None:
        def tick(monitor: Any, step: int, report: State | None) -> n.ExecutionMonitorState:
            now = kit.now + step * 50 * kit.ms
            sample = kit.sample(sequence=40 + step, acquired_ns=now - kit.ms, processed_ns=now)
            return n.advance_execution(monitor, now, sample, report)

        monitor = tick(tick(running, 1, State.EXECUTING), 2, None)
        assert monitor.state is State.UNKNOWN
        assert tick(monitor, 3, State.EXECUTING).state is State.EXECUTING
        assert tick(monitor, 3, State.SUCCEEDED).state is State.SUCCEEDED
        assert tick(monitor, 3, State.READY).state is State.ABORTED
        # Before the bridge has started the action, READY only means "not yet".
        assert tick(running, 1, State.READY).state is State.EXECUTING

    def test_finish_before_the_stop_is_recorded_as_it_was(
        self, running: n.ExecutionMonitorState, kit: Any
    ) -> None:
        now = kit.now + 50 * kit.ms
        shoved = kit.sample(
            kit.moved(0.004), sequence=41, acquired_ns=now - kit.ms, processed_ns=now
        )
        monitor = n.advance_execution(running, now, shoved, State.SUCCEEDED)
        assert monitor.state is State.SUCCEEDED
        assert monitor.violation is not None
        assert not monitor.stop_pending

    def test_misuse(self, running: n.ExecutionMonitorState, kit: Any) -> None:
        with pytest.raises(CortexNavError):
            n.record_stop_requested(running, kit.now)
        with pytest.raises(CortexNavError, match="before its previous tick"):
            n.advance_execution(running, kit.now - 1, None, State.EXECUTING)
