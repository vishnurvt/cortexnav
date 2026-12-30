# Copyright 2026 CortexNav contributors
# SPDX-License-Identifier: Apache-2.0
"""The scene the bridge applies when it starts, taken from the workcell manifest.

The workcell manifest (``fixtures/manifests/workcell_default.json`` in the source tree,
installed with ``mri_robot_description``) is the only description of the table and of the
fixed obstacles. This module turns it into the ``default_scene`` parameters of the bridge
node. The phantom and the tracking hardware are not part of it; they arrive at run time
through ``PUT /v1/scene``.

Lengths are metres. Poses are ``T_base_link_from_object``.
"""

from __future__ import annotations

from typing import Any

from .transforms import NotRigidError, check_rigid, quaternion_from_matrix
from .validation import BASE_FRAME, IDENTIFIER, MAX_COORDINATE_M, MAX_SIZE_M

WORKCELL_SCHEMA = "cortexnav.workcell"
WORKCELL_SCHEMA_VERSION = 1
#: Geometry id of the surface the robot stands on, which its fixed base touches.
TABLE_ID = "table"

_IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def default_scene_revision(workcell: dict[str, Any]) -> str:
    """The revision label of the start-up scene, for example ``builtin-workcell-default-r2``."""
    return f"builtin-{workcell['id']}-r{workcell['revision']}"


def _numbers(value: Any, length: int, what: str) -> list[float]:
    if (
        not isinstance(value, list)
        or len(value) != length
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value)
    ):
        raise ValueError(f"{what} must be a list of {length} numbers")
    return [float(v) for v in value]


def _box_parameters(box: dict[str, Any]) -> dict[str, Any]:
    """The bridge parameters of one box of the manifest."""
    name = box.get("id")
    if not isinstance(name, str) or not IDENTIFIER.match(name) or "." in name:
        raise ValueError(f"workcell geometry id {name!r} cannot name a start-up scene object")
    if box.get("kind") != "box" or box.get("frame") != BASE_FRAME:
        raise ValueError(f"workcell object '{name}' must be a box expressed in {BASE_FRAME}")
    size = _numbers(box.get("size_m"), 3, f"size_m of '{name}'")
    if any(v <= 0.0 or v > MAX_SIZE_M for v in size):
        raise ValueError(f"size_m of '{name}' must be lengths in metres, at most {MAX_SIZE_M:g}")
    center = _numbers(box.get("center_m", [0.0, 0.0, 0.0]), 3, f"center_m of '{name}'")
    if any(abs(v) > MAX_COORDINATE_M for v in center):
        raise ValueError(f"center_m of '{name}' is more than {MAX_COORDINATE_M:g} m away")
    rows = box.get("rotation", _IDENTITY)
    if not isinstance(rows, list) or len(rows) != 3:
        raise ValueError(f"rotation of '{name}' must be three rows of three numbers")
    rotation = [_numbers(row, 3, f"rotation of '{name}'") for row in rows]
    pose = [[*rotation[i], center[i]] for i in range(3)] + [[0.0, 0.0, 0.0, 1.0]]
    try:
        check_rigid(pose)
    except NotRigidError as error:
        raise ValueError(f"rotation of '{name}' is not a rotation: {error}") from error
    return {
        "type": "box",
        "dimensions": size,
        "position": center,
        "orientation_xyzw": list(quaternion_from_matrix(pose)),
        "allowed_base_contact": name == TABLE_ID,
    }


def default_scene_parameters(workcell: dict[str, Any]) -> dict[str, Any]:
    """Turn the parsed workcell manifest into the bridge node's ``default_scene`` parameters.

    The scene holds the table and the manifest's fixed obstacles. Raises ``ValueError``
    naming the problem when the manifest is not a version 1 workcell or one of its boxes
    cannot be used.
    """
    if (
        workcell.get("schema") != WORKCELL_SCHEMA
        or workcell.get("schema_version") != WORKCELL_SCHEMA_VERSION
    ):
        raise ValueError(
            f"the workcell manifest must have schema '{WORKCELL_SCHEMA}' "
            f"version {WORKCELL_SCHEMA_VERSION}"
        )
    table = workcell.get("table")
    obstacles = workcell.get("obstacles", [])
    if not isinstance(table, dict) or table.get("id") != TABLE_ID:
        raise ValueError(f"the workcell manifest needs a table with the id '{TABLE_ID}'")
    if not isinstance(obstacles, list) or not all(isinstance(box, dict) for box in obstacles):
        raise ValueError("the workcell manifest's obstacles must be a list of boxes")
    scene: dict[str, Any] = {"revision": default_scene_revision(workcell), "object_ids": []}
    for box in (table, *obstacles):
        parameters = _box_parameters(box)
        if box["id"] in scene["object_ids"]:
            raise ValueError(f"the workcell manifest uses the id '{box['id']}' more than once")
        scene["object_ids"].append(box["id"])
        scene[box["id"]] = parameters
    return {"default_scene": scene}
