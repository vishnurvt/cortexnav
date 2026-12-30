"""The workcell's cases that the motion planner must refuse, through the real planner.

The workcell manifest describes cases that have an approach pose but must not be planned:
a target beyond reach, a phantom outside the workspace, an approach blocked by an obstacle,
and a standoff pose inside the table. Each is built by the navigation core, sent as it is,
and must come back as the documented structured failure with nothing moved.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from core_support import target_matrix
from refusal_support import assert_nothing_happened, assert_planning_failure, record_refusal
from robot_support import PARK_POSE, RobotClient

from mri_robot_core.geometry import PhantomSurfaces
from mri_robot_core.workcell import CollisionScene, Workcell, build_scenario

#: Scenario id to what the bridge must say: a word of the message, and a text that one of
#: the diagnostic lines must contain.
PLANNER_SCENARIOS = {
    "target-beyond-reach": (
        "reach",
        "inverse kinematics without collision checking: NO_IK_SOLUTION",
    ),
    "phantom-outside-workspace": (
        "reach",
        "inverse kinematics without collision checking: NO_IK_SOLUTION",
    ),
    "approach-blocked": ("collision", "pointer_tool and blocking_slab"),
    "standoff-inside-table": ("collision", "pointer_tool and table"),
}


def test_these_are_the_planner_decided_scenarios(
    core_cell: tuple[Workcell, PhantomSurfaces],
) -> None:
    workcell, _ = core_cell
    decided = {item.id for item in workcell.scenarios if item.decided_by == "planner"}
    assert decided == set(PLANNER_SCENARIOS)


@pytest.mark.robot
@pytest.mark.failure_scenario
@pytest.mark.parametrize("scenario_id", list(PLANNER_SCENARIOS))
def test_planner_refuses_the_scenario(
    idle_robot: RobotClient,
    core_cell: tuple[Workcell, PhantomSurfaces],
    core_scene: CollisionScene,
    record_result: Callable[..., None],
    scenario_id: str,
) -> None:
    client = idle_robot
    workcell, phantom = core_cell
    scenario = workcell.scenario(scenario_id)
    case = build_scenario(workcell, scenario, phantom)
    assert case.error is None
    assert case.approach_in_base_link is not None
    goal = target_matrix(case.approach_in_base_link)
    # Start beside the workcell, where the robot is clear of every scenario's objects.
    client.move_to(PARK_POSE, scene_revision=core_scene.label)
    if scenario_id == "approach-blocked":
        # The same pose is reachable while the obstacle is not there.
        free = client.plan(goal, scene_revision=core_scene.label)
        assert free.status == 200, free.body

    applied = client.put_scene(case.scene.to_bridge())
    assert applied.status == 200, applied.body
    assert applied.body["scene_revision"] == case.scene.label
    before = client.state()
    cursor = client.latest_event_seq()

    reply = client.plan(goal, scene_revision=case.scene.label)

    outcome = assert_planning_failure(reply)
    assert reply.error_code == scenario.expected_code.value == "TARGET_UNREACHABLE"
    word, diagnostic = PLANNER_SCENARIOS[scenario_id]
    assert word in reply.body["error"]["message"]
    assert any(diagnostic in line for line in outcome["diagnostics"]), outcome["diagnostics"]
    # The goal was not moved to somewhere reachable: the echoed target is the requested one.
    assert np.allclose(np.asarray(reply.body["target"]["matrix"]), goal, atol=1e-12)
    assert reply.body["scene_revision"] == case.scene.label
    assert_nothing_happened(client, before, cursor, reply)
    record_refusal(record_result, f"workcell scenario {scenario_id}", reply)
