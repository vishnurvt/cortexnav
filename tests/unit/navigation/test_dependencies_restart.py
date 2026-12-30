"""Which results an edit invalidates, and what unfinished work becomes after a restart."""

from __future__ import annotations

from typing import Any

import pytest

from mri_robot_core import models as m
from mri_robot_core import navigation as n
from mri_robot_core.errors import CortexNavError

Kind = n.ObjectKind
State = m.RobotActionState


def ref(kind: Kind, id: str | None = None) -> n.ObjectRef:
    return n.ObjectRef(kind=kind, id=id)


@pytest.fixture
def stored(
    fixed_state: n.NavigationInputs, moving_state: n.NavigationInputs, kit: Any
) -> list[n.StoredResult]:
    """Two registrations and one plan each for a fixed-image and a moving-image target."""
    results = [
        n.stored_point_registration(moving_state.point_registration),
        n.stored_image_registration(moving_state.image_registration),
    ]
    moving_state = moving_state.updated(target=moving_state.target.updated(id="t2"))
    for name, state in (("plan-fix", fixed_state), ("plan-mov", moving_state)):
        ready = n.check_planning(state, kit.now)
        plan = m.RobotPlan(
            id=name,
            state=State.READY,
            approach_pose=ready.navigation.approach_in_base_link,
            snapshot=n.build_plan_snapshot(state, ready, kit.utc),
            validity_policy=state.workcell.thresholds.policy,
            trajectory_artifact_id="traj",
            created_utc=kit.utc,
            updated_utc=kit.utc,
        )
        results.append(n.stored_plan(plan))
    return results


class TestDependencies:
    @pytest.mark.parametrize(
        ("edit", "expected"),
        [
            (ref(Kind.FIDUCIALS), {"ptreg", "plan-fix", "plan-mov"}),
            (ref(Kind.VOLUME, "fix"), {"ptreg", "imgreg", "plan-fix", "plan-mov"}),
            (ref(Kind.VOLUME, "mov"), {"imgreg", "plan-mov"}),
            (ref(Kind.TARGET, "t1"), {"plan-fix"}),
            (ref(Kind.TARGET, "t9"), set()),
            (ref(Kind.IMAGE_REGISTRATION, "imgreg"), {"plan-mov"}),
            (ref(Kind.POINT_REGISTRATION, "ptreg"), {"plan-fix", "plan-mov"}),
            (ref(Kind.CAMERA_CALIBRATION, "cam-1"), {"plan-fix", "plan-mov"}),
            (ref(Kind.CAMERA_CALIBRATION, "cam-7"), set()),
            (ref(Kind.BOARD_CALIBRATION), {"plan-fix", "plan-mov"}),
            (ref(Kind.TOOL_CALIBRATION), {"plan-fix", "plan-mov"}),
            (ref(Kind.SCENE), {"plan-fix", "plan-mov"}),
            (ref(Kind.APPROACH_SETTINGS), {"plan-fix", "plan-mov"}),
            (ref(Kind.ROBOT_PLAN, "plan-fix"), set()),
        ],
    )
    def test_table(
        self, stored: list[n.StoredResult], edit: n.ObjectRef, expected: set[str]
    ) -> None:
        found = n.invalidated_by(edit, stored)
        assert {item.ref.id for item in found} == expected
        assert len(found) == len(expected)

    def test_the_cause_is_traced(self, stored: list[n.StoredResult]) -> None:
        found = {item.ref.id: item for item in n.invalidated_by(ref(Kind.FIDUCIALS), stored)}
        assert [str(item) for item in found["plan-fix"].because] == [
            "fiducials",
            "point_registration:ptreg",
        ]
        assert "fiducials -> point_registration:ptreg" in found["plan-fix"].explanation

    def test_rules_are_acyclic_and_enforced(self) -> None:
        def depth(kind: Kind, seen: tuple[Kind, ...] = ()) -> int:
            assert kind not in seen
            return 1 + max(
                (depth(k, (*seen, kind)) for k in n.DEPENDENCY_RULES.get(kind, ())), default=0
            )

        assert depth(Kind.ROBOT_PLAN) == 3
        with pytest.raises(CortexNavError, match="does not depend on"):
            n.StoredResult(ref(Kind.IMAGE_REGISTRATION, "x"), (ref(Kind.FIDUCIALS),))


def job(state: m.JobState, kit: Any, kind: m.JobKind = m.JobKind.IMAGE_REGISTRATION) -> m.Job:
    fields: dict[str, Any] = {}
    if state is m.JobState.CANCEL_REQUESTED:
        fields = {"cancel_requested_utc": kit.utc, "started_utc": kit.utc}
    elif state is m.JobState.RUNNING:
        fields = {"started_utc": kit.utc, "progress": 0.4}
    elif state is m.JobState.SUCCEEDED:
        fields = {"finished_utc": kit.utc, "output_ids": {"result": "r1"}}
    return m.Job(
        id="j1",
        project_id="p1",
        kind=kind,
        state=state,
        input_revisions={"volume:fix": 1},
        parameters={"seed": 7},
        created_utc=kit.utc,
        updated_utc=kit.utc,
        **fields,
    )


@pytest.mark.failure_scenario
class TestRestart:
    @pytest.mark.parametrize(
        "state", [m.JobState.QUEUED, m.JobState.RUNNING, m.JobState.CANCEL_REQUESTED]
    )
    def test_unfinished_jobs_are_interrupted(self, state: m.JobState, kit: Any) -> None:
        later = "2026-03-01T13:00:00.000000Z"
        result = n.reconcile_job(job(state, kit), later)
        assert result.changed
        assert result.rerun_offered
        assert result.job.state is m.JobState.INTERRUPTED
        assert result.job.finished_utc == later
        assert result.job.parameters == {"seed": 7}
        assert result.job.input_revisions == {"volume:fix": 1}
        assert state.value in result.explanation

    def test_finished_jobs_are_untouched(self, kit: Any) -> None:
        done = job(m.JobState.SUCCEEDED, kit)
        result = n.reconcile_job(done, kit.utc)
        assert result.job is done
        assert not result.changed
        assert not result.rerun_offered

    def test_execution_jobs_are_never_rerun(self, kit: Any) -> None:
        moving = job(m.JobState.RUNNING, kit, m.JobKind.ROBOT_EXECUTION)
        result = n.reconcile_job(moving, kit.utc)
        assert result.job.state is m.JobState.INTERRUPTED
        assert not result.rerun_offered

    @pytest.mark.parametrize(
        ("stored_state", "report", "expected", "confirmed", "stop"),
        [
            (State.EXECUTING, None, State.UNKNOWN, False, False),
            (State.STOPPING, None, State.UNKNOWN, False, False),
            (State.UNKNOWN, None, State.UNKNOWN, False, False),
            (State.EXECUTING, ("b1", State.UNKNOWN), State.UNKNOWN, False, False),
            (State.EXECUTING, ("b1", State.SUCCEEDED), State.SUCCEEDED, True, False),
            (State.UNKNOWN, ("b1", State.STOPPED), State.STOPPED, True, False),
            (State.EXECUTING, ("b1", State.EXECUTING), State.EXECUTING, True, True),
            (State.EXECUTING, ("b1", State.STOPPING), State.STOPPING, True, False),
            (State.EXECUTING, ("b1", State.READY), State.ABORTED, True, False),
            (State.EXECUTING, ("b2", State.SUCCEEDED), State.ABORTED, True, False),
            (State.EXECUTING, (None, State.READY), State.ABORTED, True, False),
            (State.PLANNING, None, State.ABORTED, True, False),
            (State.READY, None, State.READY, True, False),
            (State.SUCCEEDED, ("b1", State.EXECUTING), State.SUCCEEDED, True, False),
        ],
    )
    def test_robot_actions(
        self,
        stored_state: State,
        report: tuple[str | None, State] | None,
        expected: State,
        confirmed: bool,
        stop: bool,
    ) -> None:
        bridge = (
            None if report is None else n.BridgeActionReport(plan_id=report[0], state=report[1])
        )
        result = n.reconcile_robot_action(stored_state, "b1", bridge)
        assert result.state is expected
        assert result.confirmed is confirmed
        assert result.request_stop is stop
        assert result.resume_movement is False
