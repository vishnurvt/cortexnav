"""The geometry to draw for navigation, taken from the project's navigation setup.

Each object is given in its own frame with the pose that places it in the frame it moves
with: the phantom surface, its base plate and the marker plate in ``phantom``; the camera,
its mount, the table and other obstacles in ``base_link``; the pointer in ``pointer_tip``.
A curved surface becomes a mesh that encloses it within the requested tolerance; a box
stays a box. Everything is in metres.
"""

from __future__ import annotations

from typing import Final

import numpy as np

from mri_robot_core.geometry import (
    GEOMETRY_ID_BASE_PLATE,
    GEOMETRY_ID_MARKER_BOARD,
    GEOMETRY_ID_PHANTOM_BODY,
    GEOMETRY_ID_TABLE,
    BoxSurface,
    EllipsoidSurface,
)
from mri_robot_core.models import FRAME_POINTER_TIP
from mri_robot_service.live.cell import Cell
from mri_robot_service.schemas_live import DisplayObject, DisplayPose

__all__ = ["POINTER_TOOL_ID", "display_objects"]

POINTER_TOOL_ID: Final = "pointer_tool"

_ROLES: Final = {
    GEOMETRY_ID_PHANTOM_BODY: "phantom_surface",
    GEOMETRY_ID_BASE_PLATE: "phantom_base_plate",
    GEOMETRY_ID_MARKER_BOARD: "marker_plate",
    GEOMETRY_ID_TABLE: "table",
}


def _rows(matrix: np.ndarray) -> list[list[float]]:
    return [[float(value) for value in row] for row in matrix]


def _pose(parent: str, child: str, matrix: np.ndarray) -> DisplayPose:
    return DisplayPose.model_validate(
        {"parent_frame": parent, "child_frame": child, "matrix": _rows(matrix)}
    )


def _box(box: BoxSurface, role: str) -> DisplayObject:
    placement = np.eye(4)
    placement[:3, :3] = np.array(box.rotation)
    placement[:3, 3] = np.array(box.center_m)
    return DisplayObject(
        id=box.id,
        role=role,
        kind="box",
        frame=box.frame,
        pose=_pose(box.frame, box.id, placement),
        size_m=box.size_m,
        max_deviation_m=0.0,
    )


def _mesh(surface: EllipsoidSurface, role: str, max_deviation_m: float) -> DisplayObject:
    mesh = surface.mesh(max_deviation_m)
    return DisplayObject(
        id=surface.id,
        role=role,
        kind="mesh",
        frame=surface.frame,
        pose=_pose(surface.frame, surface.id, np.eye(4)),
        vertices_m=list(mesh.vertices_m),
        triangles=list(mesh.triangles),
        max_deviation_m=mesh.max_deviation_m,
    )


def _camera_role(box_id: str) -> str:
    if box_id == "camera_body":
        return "camera"
    return "camera_mount" if box_id == "camera_mount" else "obstacle"


def _pointer(cell: Cell) -> DisplayObject:
    """The pointer as the segment from the flange origin to the tip, in ``pointer_tip``."""
    T_tool0_from_tip = np.array(cell.workcell.pointer_tool.T_tool0_from_pointer_tip)
    flange_in_tip = -T_tool0_from_tip[:3, :3].T @ T_tool0_from_tip[:3, 3]
    return DisplayObject(
        id=POINTER_TOOL_ID,
        role="pointer_tool",
        kind="segment",
        frame=FRAME_POINTER_TIP,
        pose=_pose(FRAME_POINTER_TIP, POINTER_TOOL_ID, np.eye(4)),
        start_m=(float(flange_in_tip[0]), float(flange_in_tip[1]), float(flange_in_tip[2])),
        end_m=(0.0, 0.0, 0.0),
        max_deviation_m=0.0,
    )


def display_objects(cell: Cell, max_deviation_m: float) -> list[DisplayObject]:
    """Every object of the setup as a display object.

    ``max_deviation_m`` bounds how far a mesh may lie outside the true surface, in metres.
    Raises ``CortexNavError(INVALID_INPUT)`` for a tolerance the mesher refuses.
    """
    objects: list[DisplayObject] = []
    for part in cell.phantom.parts:
        role = _ROLES.get(part.id, "phantom_attachment")
        if isinstance(part, EllipsoidSurface):
            objects.append(_mesh(part, role, max_deviation_m))
        else:
            objects.append(_box(part, role))
    objects.append(_box(cell.workcell.table, _ROLES[GEOMETRY_ID_TABLE]))
    objects.extend(_box(box, _camera_role(box.id)) for box in cell.workcell.obstacles)
    objects.append(_pointer(cell))
    return objects
