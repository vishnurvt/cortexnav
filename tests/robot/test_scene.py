"""Replacing the collision scene: objects, revision, idempotence."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from robot_support import (
    BASE_FRAME,
    Matrix,
    RobotClient,
    transform_json,
    translation,
    workcell_scene,
)

pytestmark = pytest.mark.robot


def side_box(object_id: str = "instrument_tray") -> dict[str, Any]:
    """A box beside the phantom, turned about the vertical axis."""
    yaw = 0.37
    pose = translation((0.18, -0.42, 0.04))
    pose[:3, :3] = [
        [np.cos(yaw), -np.sin(yaw), 0.0],
        [np.sin(yaw), np.cos(yaw), 0.0],
        [0.0, 0.0, 1.0],
    ]
    return {
        "id": object_id,
        "type": "box",
        "size_m": [0.22, 0.14, 0.08],
        "pose": transform_json(BASE_FRAME, object_id, pose),
    }


def test_scene_with_table_box_and_mesh_is_applied_and_reported(
    idle_robot: RobotClient,
    new_revision: Callable[[str], str],
    T_base_from_phantom: Matrix,
    record_result: Callable[..., None],
) -> None:
    revision = new_revision("scene")
    cursor = idle_robot.latest_event_seq()
    scene = workcell_scene(revision, T_base_from_phantom, extra=[side_box()])

    reply = idle_robot.put_scene(scene)

    assert reply.status == 200, reply.body
    assert reply.body["applied"] is True
    assert reply.body["changed"] is True
    assert reply.body["scene_revision"] == revision
    expected_ids = ["table", "phantom_base_plate", "phantom_body", "instrument_tray"]
    assert reply.body["object_ids"] == expected_ids

    state = idle_robot.state()
    assert state["scene_loaded"] is True
    assert state["scene_revision"] == revision
    assert state["scene_object_ids"] == expected_ids

    applied = [e for e in idle_robot.events(cursor)["events"] if e["type"] == "SCENE_APPLIED"]
    assert [e["scene_revision"] for e in applied] == [revision]
    record_result("table, base plate box, body mesh, tray box", final_state="applied")


def test_same_revision_and_content_is_idempotent_but_new_content_needs_a_new_revision(
    idle_robot: RobotClient,
    new_revision: Callable[[str], str],
    T_base_from_phantom: Matrix,
    record_result: Callable[..., None],
) -> None:
    revision = new_revision("idempotent")
    scene = workcell_scene(revision, T_base_from_phantom)
    assert idle_robot.put_scene(scene).status == 200

    again = idle_robot.put_scene(scene)
    assert again.status == 200
    assert again.body["changed"] is False
    assert again.body["invalidated_plan_ids"] == []

    different = workcell_scene(revision, T_base_from_phantom, extra=[side_box()])
    refused = idle_robot.put_scene(different)
    assert refused.status == 400
    assert refused.error_code == "INVALID_INPUT"
    assert refused.body["error"]["affected"] == "scene_revision"
    # The scene in force is still the first one.
    state = idle_robot.state()
    assert state["scene_revision"] == revision
    assert "instrument_tray" not in state["scene_object_ids"]
    record_result("revision reuse", error_code=refused.error_code)


def _negative_size(tray: dict[str, Any]) -> None:
    tray["size_m"] = [0.2, -0.1, 0.1]


def _unknown_type(tray: dict[str, Any]) -> None:
    tray["type"] = "capsule"


def _unknown_field(tray: dict[str, Any]) -> None:
    tray["colour"] = "red"


def _pose_in_millimetres(tray: dict[str, Any]) -> None:
    tray["pose"]["matrix"][0][3] = 450.0


def _wrong_parent_frame(tray: dict[str, Any]) -> None:
    tray["pose"]["parent_frame"] = "world"


def _pose_of_another_object(tray: dict[str, Any]) -> None:
    tray["pose"]["child_frame"] = "table"


def _duplicate_id(tray: dict[str, Any]) -> None:
    tray["id"] = "table"
    tray["pose"]["child_frame"] = "table"


def _sheared_pose(tray: dict[str, Any]) -> None:
    tray["pose"]["matrix"][0][1] += 0.2


@pytest.mark.parametrize(
    ("edit", "affected"),
    [
        (_negative_size, "objects[1].size_m[1]"),
        (_unknown_type, "objects[1].type"),
        (_unknown_field, "objects[1].colour"),
        (_pose_in_millimetres, "objects[1].pose.matrix"),
        (_wrong_parent_frame, "objects[1].pose.parent_frame"),
        (_pose_of_another_object, "objects[1].pose.child_frame"),
        (_duplicate_id, "objects[1].id"),
        (_sheared_pose, "objects[1].pose.matrix"),
    ],
)
def test_malformed_scene_objects_are_rejected_and_the_scene_is_kept(
    idle_robot: RobotClient,
    new_revision: Callable[[str], str],
    record_result: Callable[..., None],
    edit: Callable[[dict[str, Any]], None],
    affected: str,
) -> None:
    before = idle_robot.state()
    scene = workcell_scene(new_revision("bad"), None, extra=[side_box()])
    edit(scene["objects"][1])

    reply = idle_robot.put_scene(scene)

    assert reply.status == 400, reply.body
    assert reply.error_code == "INVALID_INPUT"
    assert reply.body["error"]["affected"] == affected
    assert reply.body["error"]["message"]
    after = idle_robot.state()
    assert after["scene_revision"] == before["scene_revision"]
    assert after["scene_object_ids"] == before["scene_object_ids"]
    record_result(edit.__name__.strip("_"), error_code=reply.error_code)


def test_mesh_with_an_out_of_range_triangle_index_is_rejected(
    idle_robot: RobotClient,
    new_revision: Callable[[str], str],
    T_base_from_phantom: Matrix,
    record_result: Callable[..., None],
) -> None:
    before = idle_robot.state()
    scene = workcell_scene(new_revision("badmesh"), T_base_from_phantom)
    body = scene["objects"][2]
    body["triangles"][5] = [0, 1, len(body["vertices_m"])]

    reply = idle_robot.put_scene(scene)

    assert reply.status == 400
    assert reply.error_code == "INVALID_INPUT"
    assert reply.body["error"]["affected"] == "objects[2].triangles[5][2]"
    assert idle_robot.state()["scene_revision"] == before["scene_revision"]
    record_result("mesh index out of range", error_code=reply.error_code)
