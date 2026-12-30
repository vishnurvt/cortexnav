"""The collision scene of the navigation core, sent to the running stack unchanged.

``CollisionScene.to_bridge()`` and ``PUT /v1/scene`` were written separately from the same
interface document. These tests send the one to the other without touching it.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from core_support import approach_in_base_link, bare_cell, target_matrix
from refusal_support import assert_nothing_happened, assert_planning_failure, record_refusal
from robot_support import PARK_POSE, RobotClient, pointing_pose

from mri_robot_core.geometry import PhantomSurfaces
from mri_robot_core.models import Point
from mri_robot_core.workcell import CollisionScene, Workcell, build_collision_scene

pytestmark = pytest.mark.robot

#: A target inside the phantom body, in the phantom frame (metres). Off every axis.
TARGET_IN_PHANTOM_M = (0.012, -0.018, 0.021)

CORE_OBJECT_IDS = [
    "camera_body",
    "camera_mount",
    "phantom_base_plate",
    "phantom_body",
    "phantom_marker_board",
    "table",
]


def test_core_scene_is_applied_exactly_as_the_core_writes_it(
    idle_robot: RobotClient,
    core_cell: tuple[Workcell, PhantomSurfaces],
    record_result: Callable[..., None],
) -> None:
    client = idle_robot
    workcell, phantom = core_cell
    pose = workcell.nominal_phantom_pose()
    # Another scene first, so that applying the core scene is a real change.
    plain_cell, plain_phantom = bare_cell()
    plain = build_collision_scene(plain_cell, pose, plain_phantom)
    first = client.put_scene(plain.to_bridge())
    assert first.status == 200, first.body
    assert first.body["scene_revision"] == plain.label
    assert first.body["object_ids"] == ["phantom_base_plate", "phantom_body", "table"]

    scene = build_collision_scene(workcell, pose, phantom)
    assert [item.id for item in scene.objects] == CORE_OBJECT_IDS
    reply = client.put_scene(scene.to_bridge())

    assert reply.status == 200, reply.body
    assert reply.body["applied"] is True
    assert reply.body["changed"] is True
    assert reply.body["scene_revision"] == scene.label == str(scene.revision)
    assert reply.body["object_ids"] == CORE_OBJECT_IDS
    state = client.state()
    assert state["scene_loaded"] is True
    assert state["scene_revision"] == scene.label
    assert sorted(state["scene_object_ids"]) == CORE_OBJECT_IDS

    # The same scene again is the same revision with the same content: nothing changes.
    again = client.put_scene(scene.to_bridge())
    assert again.status == 200, again.body
    assert again.body["changed"] is False
    assert again.body["content_sha256"] == reply.body["content_sha256"]
    assert again.body["content_sha256"] != first.body["content_sha256"]

    # A plan names the scene it was computed for by the core's label.
    target = Point(id="probe", label="probe", frame="phantom", position_m=TARGET_IN_PHANTOM_M)
    approach = approach_in_base_link(workcell, phantom, pose, target, (0.0, 0.0, 1.0))
    stale = client.plan(target_matrix(approach), scene_revision=plain.label)
    assert stale.status == 409, stale.body
    assert stale.error_code == "SCENE_REVISION_MISMATCH"
    current = client.plan(target_matrix(approach), scene_revision=scene.label)
    assert current.status == 200, current.body
    assert current.body["scene_revision"] == scene.label
    record_result(
        "core scene at the nominal phantom pose",
        plan_outcome="SUCCESS",
        moveit_error_code=current.body["outcome"]["moveit_error_code"],
        goal_strategy=current.body["outcome"]["goal_strategy"],
        planning_duration_s=current.body["timing"]["planning_duration_s"],
        robot_moved=False,
    )


def _goal_inside(scene: CollisionScene, object_id: str) -> np.ndarray:
    """A tip pose inside one object of the scene, reachable were the object not there."""
    pose = np.asarray(
        next(item for item in scene.objects if item.id == object_id).T_base_link_from_object
    )
    centre = pose[:3, 3]
    if object_id == "camera_mount":
        # Half-way up the post, the pointer coming at it horizontally from the robot.
        outward = np.array([centre[0], centre[1], 0.0])
        return pointing_pose((centre[0], centre[1], 0.25), outward)
    if object_id == "phantom_body":
        return pointing_pose(centre + TARGET_IN_PHANTOM_M, (0.0, 0.0, -1.0))
    return pointing_pose(centre, (0.0, 0.0, -1.0))


@pytest.mark.parametrize("object_id", ["phantom_marker_board", "camera_mount", "phantom_body"])
def test_object_of_the_core_scene_blocks_a_goal_inside_it(
    idle_robot: RobotClient,
    core_scene: CollisionScene,
    record_result: Callable[..., None],
    object_id: str,
) -> None:
    """The objects are in the planning scene, where the core put them."""
    client = idle_robot
    client.move_to(PARK_POSE, scene_revision=core_scene.label)
    before = client.state()
    cursor = client.latest_event_seq()

    reply = client.plan(_goal_inside(core_scene, object_id), scene_revision=core_scene.label)

    outcome = assert_planning_failure(reply)
    assert "collision" in reply.body["error"]["message"]
    assert any("without collision checking: SUCCESS" in line for line in outcome["diagnostics"])
    assert any(object_id in line for line in outcome["diagnostics"])
    assert_nothing_happened(client, before, cursor, reply)
    record_refusal(record_result, f"goal inside {object_id}", reply)
