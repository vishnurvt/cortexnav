# Copyright 2026 CortexNav contributors
# SPDX-License-Identifier: Apache-2.0
"""Validation of HTTP request bodies for the robot bridge adapter.

Every body is checked by hand: types, shapes, ranges, finite numbers and rigid poses. A
problem raises :class:`~mri_robot_bridge.errors.ApiError` with code ``INVALID_INPUT`` and
the path of the offending field. Lengths are metres and angles are radians.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from . import errors
from .errors import ApiError
from .transforms import CONVENTION, TRANSLATION_UNIT, Matrix4, NotRigidError, check_rigid

BASE_FRAME = "base_link"
TIP_FRAME = "pointer_tip"

IDENTIFIER = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
REVISION = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")

MAX_BODY_BYTES = 64 * 1024 * 1024
MAX_OBJECTS = 64
MAX_MESH_VERTICES = 200_000
MAX_MESH_TRIANGLES = 400_000
#: Largest accepted magnitude of a translation component or a mesh vertex coordinate.
MAX_COORDINATE_M = 10.0
MAX_SIZE_M = 10.0

OBJECT_TYPES = ("box", "cylinder", "sphere", "mesh")


def invalid(message: str, affected: str) -> ApiError:
    """Build the INVALID_INPUT error for one field."""
    return ApiError(errors.INVALID_INPUT, message, affected)


def _reject_constant(token: str) -> float:
    raise ValueError(f"non-finite number {token}")


def parse_json_object(raw: bytes) -> dict[str, Any]:
    """Decode a request body that must be a JSON object.

    ``NaN``, ``Infinity`` and ``-Infinity`` are not JSON and are rejected here; numbers
    that overflow to infinity are rejected by the field checks.
    """
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise invalid("the request body is not valid UTF-8", "body") from error
    try:
        value = json.loads(text, parse_constant=_reject_constant)
    except ValueError as error:
        raise invalid(f"the request body is not valid JSON: {error}", "body") from error
    if not isinstance(value, dict):
        raise invalid("the request body must be a JSON object", "body")
    return value


def _check_keys(
    value: dict[str, Any], where: str, required: Sequence[str], optional: Sequence[str]
) -> None:
    for key in required:
        if key not in value:
            raise invalid(f"required field '{key}' is missing", f"{where}.{key}" if where else key)
    allowed = set(required) | set(optional)
    for key in value:
        if key not in allowed:
            raise invalid(f"unknown field '{key}'", f"{where}.{key}" if where else str(key))


def finite_number(value: Any, where: str) -> float:
    """A JSON number that is finite. Booleans are not numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise invalid("expected a number", where)
    number = float(value)
    if not math.isfinite(number):
        raise invalid("the number must be finite", where)
    return number


def bounded_number(value: Any, where: str, low: float, high: float) -> float:
    """A finite number within ``[low, high]``."""
    number = finite_number(value, where)
    if number < low or number > high:
        raise invalid(f"must be between {low:g} and {high:g}, got {number:g}", where)
    return number


def bounded_integer(value: Any, where: str, low: int, high: int) -> int:
    """An integer within ``[low, high]``. Floats and booleans are rejected."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise invalid("expected an integer", where)
    if value < low or value > high:
        raise invalid(f"must be between {low} and {high}, got {value}", where)
    return int(value)


def string_matching(value: Any, where: str, pattern: re.Pattern[str], description: str) -> str:
    """A string that matches ``pattern``."""
    if not isinstance(value, str) or not pattern.match(value):
        raise invalid(description, where)
    return value


def number_list(value: Any, where: str, length: int) -> list[float]:
    """A list of exactly ``length`` finite numbers."""
    if not isinstance(value, list) or len(value) != length:
        raise invalid(f"expected a list of {length} numbers", where)
    return [finite_number(item, f"{where}[{index}]") for index, item in enumerate(value)]


def rigid_transform(value: Any, where: str, parent_frame: str, child_frame: str | None) -> Matrix4:
    """Validate a serialised ``T_<parent>_from_<child>`` and return its 4x4 matrix.

    The frames must be the expected ones, the matrix must be 4x4, finite and rigid, and the
    translation must be within ``MAX_COORDINATE_M`` metres of the parent origin.
    """
    if not isinstance(value, dict):
        raise invalid(
            "expected a transform object with parent_frame, child_frame and matrix", where
        )
    _check_keys(
        value, where, ("parent_frame", "child_frame", "matrix"), ("convention", "translation_unit")
    )
    if value["parent_frame"] != parent_frame:
        raise invalid(f"parent_frame must be '{parent_frame}'", f"{where}.parent_frame")
    if child_frame is not None and value["child_frame"] != child_frame:
        raise invalid(f"child_frame must be '{child_frame}'", f"{where}.child_frame")
    if "convention" in value and value["convention"] != CONVENTION:
        raise invalid(f"convention must be '{CONVENTION}'", f"{where}.convention")
    if "translation_unit" in value and value["translation_unit"] != TRANSLATION_UNIT:
        raise invalid(
            f"translation_unit must be '{TRANSLATION_UNIT}'; poses are in metres",
            f"{where}.translation_unit",
        )
    rows = value["matrix"]
    if not isinstance(rows, list) or len(rows) != 4:
        raise invalid("matrix must be four rows of four numbers", f"{where}.matrix")
    matrix: Matrix4 = [
        number_list(row, f"{where}.matrix[{index}]", 4) for index, row in enumerate(rows)
    ]
    try:
        check_rigid(matrix)
    except NotRigidError as error:
        raise invalid(f"the pose is not a rigid transform: {error}", f"{where}.matrix") from error
    for row in range(3):
        if abs(matrix[row][3]) > MAX_COORDINATE_M:
            raise invalid(
                f"the translation exceeds {MAX_COORDINATE_M:g} m; poses are in metres",
                f"{where}.matrix",
            )
    return matrix


@dataclass(frozen=True)
class PlanRequest:
    """A validated ``POST /v1/plans`` body. ``None`` selects the bridge default."""

    target: Matrix4
    plan_id: str | None = None
    scene_revision: str | None = None
    planner_id: str | None = None
    planning_time_s: float | None = None
    planning_attempts: int | None = None
    velocity_scaling: float | None = None
    acceleration_scaling: float | None = None
    position_tolerance_m: float | None = None
    orientation_tolerance_rad: float | None = None


def plan_request(body: dict[str, Any]) -> PlanRequest:
    """Validate the body of ``POST /v1/plans``."""
    _check_keys(
        body,
        "",
        ("target",),
        (
            "plan_id",
            "scene_revision",
            "planner_id",
            "planning_time_s",
            "planning_attempts",
            "velocity_scaling",
            "acceleration_scaling",
            "position_tolerance_m",
            "orientation_tolerance_rad",
        ),
    )
    identifier_text = "expected 1 to 64 characters from letters, digits, '_', '-', '.' and ':'"

    def optional(key: str, check: Any) -> Any:
        return check(body[key], key) if body.get(key) is not None else None

    return PlanRequest(
        target=rigid_transform(body["target"], "target", BASE_FRAME, TIP_FRAME),
        plan_id=optional(
            "plan_id", lambda v, w: string_matching(v, w, IDENTIFIER, identifier_text)
        ),
        scene_revision=optional(
            "scene_revision",
            lambda v, w: string_matching(
                v,
                w,
                REVISION,
                "expected 1 to 128 characters from letters, digits, '_', '-', '.' and ':'",
            ),
        ),
        planner_id=optional(
            "planner_id", lambda v, w: string_matching(v, w, IDENTIFIER, identifier_text)
        ),
        planning_time_s=optional("planning_time_s", lambda v, w: bounded_number(v, w, 0.05, 60.0)),
        planning_attempts=optional("planning_attempts", lambda v, w: bounded_integer(v, w, 1, 32)),
        velocity_scaling=optional(
            "velocity_scaling", lambda v, w: bounded_number(v, w, 0.001, 1.0)
        ),
        acceleration_scaling=optional(
            "acceleration_scaling", lambda v, w: bounded_number(v, w, 0.001, 1.0)
        ),
        position_tolerance_m=optional(
            "position_tolerance_m", lambda v, w: bounded_number(v, w, 1.0e-5, 1.0e-2)
        ),
        orientation_tolerance_rad=optional(
            "orientation_tolerance_rad", lambda v, w: bounded_number(v, w, 1.0e-4, 1.0e-1)
        ),
    )


@dataclass(frozen=True)
class SceneObjectSpec:
    """One validated collision object. The pose is ``T_base_link_from_<id>``."""

    id: str
    type: str
    pose: Matrix4
    dimensions: list[float] = field(default_factory=list)
    vertices: list[list[float]] = field(default_factory=list)
    triangles: list[list[int]] = field(default_factory=list)
    allowed_base_contact: bool = False

    def canonical(self) -> dict[str, Any]:
        """Content used for the scene hash."""
        return {
            "id": self.id,
            "type": self.type,
            "pose": self.pose,
            "dimensions": self.dimensions,
            "vertices": self.vertices,
            "triangles": self.triangles,
            "allowed_base_contact": self.allowed_base_contact,
        }


@dataclass(frozen=True)
class SceneRequest:
    """A validated ``PUT /v1/scene`` body."""

    scene_revision: str
    objects: list[SceneObjectSpec]

    def content_sha256(self) -> str:
        """SHA-256 of the canonical scene content, independent of key order in the request."""
        canonical = json.dumps(
            [item.canonical() for item in sorted(self.objects, key=lambda item: item.id)],
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _positive_length(value: Any, where: str) -> float:
    number = finite_number(value, where)
    if number <= 0.0 or number > MAX_SIZE_M:
        raise invalid(
            f"must be a length in metres, greater than 0 and at most {MAX_SIZE_M:g}", where
        )
    return number


def _mesh(value: dict[str, Any], where: str) -> tuple[list[list[float]], list[list[int]]]:
    vertices_in = value["vertices_m"]
    triangles_in = value["triangles"]
    if not isinstance(vertices_in, list) or not 4 <= len(vertices_in) <= MAX_MESH_VERTICES:
        raise invalid(
            f"a mesh needs between 4 and {MAX_MESH_VERTICES} vertices", f"{where}.vertices_m"
        )
    if not isinstance(triangles_in, list) or not 4 <= len(triangles_in) <= MAX_MESH_TRIANGLES:
        raise invalid(
            f"a mesh needs between 4 and {MAX_MESH_TRIANGLES} triangles", f"{where}.triangles"
        )
    vertices: list[list[float]] = []
    for index, vertex in enumerate(vertices_in):
        point = number_list(vertex, f"{where}.vertices_m[{index}]", 3)
        if any(abs(c) > MAX_COORDINATE_M for c in point):
            raise invalid(
                f"vertex coordinates exceed {MAX_COORDINATE_M:g} m; meshes are in metres",
                f"{where}.vertices_m[{index}]",
            )
        vertices.append(point)
    count = len(vertices)
    triangles: list[list[int]] = []
    for index, triangle in enumerate(triangles_in):
        item_where = f"{where}.triangles[{index}]"
        if not isinstance(triangle, list) or len(triangle) != 3:
            raise invalid("expected three vertex indices", item_where)
        indices = [
            bounded_integer(v, f"{item_where}[{k}]", 0, count - 1) for k, v in enumerate(triangle)
        ]
        if len(set(indices)) != 3:
            raise invalid("a triangle needs three different vertices", item_where)
        triangles.append(indices)
    return vertices, triangles


def scene_object(value: Any, where: str) -> SceneObjectSpec:
    """Validate one object of ``PUT /v1/scene``."""
    if not isinstance(value, dict):
        raise invalid("expected an object", where)
    kind = value.get("type")
    if kind not in OBJECT_TYPES:
        raise invalid(f"type must be one of {', '.join(OBJECT_TYPES)}", f"{where}.type")
    shape_fields = {
        "box": ("size_m",),
        "cylinder": ("radius_m", "height_m"),
        "sphere": ("radius_m",),
        "mesh": ("vertices_m", "triangles"),
    }[kind]
    _check_keys(value, where, ("id", "type", "pose", *shape_fields), ("allowed_base_contact",))
    object_id = string_matching(
        value["id"],
        f"{where}.id",
        IDENTIFIER,
        "expected 1 to 64 characters from letters, digits, '_', '-', '.' and ':'",
    )
    pose = rigid_transform(value["pose"], f"{where}.pose", BASE_FRAME, object_id)
    contact = value.get("allowed_base_contact", False)
    if not isinstance(contact, bool):
        raise invalid("expected true or false", f"{where}.allowed_base_contact")

    dimensions: list[float] = []
    vertices: list[list[float]] = []
    triangles: list[list[int]] = []
    if kind == "box":
        size = value["size_m"]
        if not isinstance(size, list) or len(size) != 3:
            raise invalid("expected three side lengths [x, y, z] in metres", f"{where}.size_m")
        dimensions = [_positive_length(v, f"{where}.size_m[{i}]") for i, v in enumerate(size)]
    elif kind == "cylinder":
        dimensions = [
            _positive_length(value["radius_m"], f"{where}.radius_m"),
            _positive_length(value["height_m"], f"{where}.height_m"),
        ]
    elif kind == "sphere":
        dimensions = [_positive_length(value["radius_m"], f"{where}.radius_m")]
    else:
        vertices, triangles = _mesh(value, where)
    return SceneObjectSpec(
        id=object_id,
        type=kind,
        pose=pose,
        dimensions=dimensions,
        vertices=vertices,
        triangles=triangles,
        allowed_base_contact=contact,
    )


def scene_request(body: dict[str, Any]) -> SceneRequest:
    """Validate the body of ``PUT /v1/scene``."""
    _check_keys(body, "", ("scene_revision", "objects"), ("frame_id",))
    revision = string_matching(
        body["scene_revision"],
        "scene_revision",
        REVISION,
        "expected 1 to 128 characters from letters, digits, '_', '-', '.' and ':'",
    )
    if "frame_id" in body and body["frame_id"] != BASE_FRAME:
        raise invalid(f"frame_id must be '{BASE_FRAME}'", "frame_id")
    objects_in = body["objects"]
    if not isinstance(objects_in, list) or len(objects_in) > MAX_OBJECTS:
        raise invalid(f"objects must be a list of at most {MAX_OBJECTS} objects", "objects")
    objects = [scene_object(item, f"objects[{index}]") for index, item in enumerate(objects_in)]
    seen: dict[str, int] = {}
    for index, item in enumerate(objects):
        if item.id in seen:
            raise invalid(f"object id '{item.id}' is used more than once", f"objects[{index}].id")
        seen[item.id] = index
    return SceneRequest(scene_revision=revision, objects=objects)


def stop_request(body: dict[str, Any]) -> str:
    """Validate the optional body of ``POST /v1/stop`` and return the reason text."""
    _check_keys(body, "", (), ("reason",))
    reason = body.get("reason", "")
    if not isinstance(reason, str) or len(reason) > 200:
        raise invalid("reason must be a string of at most 200 characters", "reason")
    return reason


def events_query(query: dict[str, list[str]]) -> tuple[int, float]:
    """Validate the query of ``GET /v1/events`` and return ``(after, timeout_s)``."""
    for key in query:
        if key not in ("after", "timeout_s"):
            raise invalid(f"unknown query parameter '{key}'", key)
    after = 0
    timeout_s = 0.0
    if "after" in query:
        text = query["after"][-1]
        if not re.fullmatch(r"\d{1,18}", text):
            raise invalid("after must be a non-negative integer sequence number", "after")
        after = int(text)
    if "timeout_s" in query:
        try:
            timeout_s = float(query["timeout_s"][-1])
        except ValueError as error:
            raise invalid("timeout_s must be a number of seconds", "timeout_s") from error
        if not math.isfinite(timeout_s) or timeout_s < 0.0 or timeout_s > 30.0:
            raise invalid("timeout_s must be between 0 and 30 seconds", "timeout_s")
    return after, timeout_s
