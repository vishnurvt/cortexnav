"""MRML adapters: the only code of the module that touches the Slicer scene.

The scene is in RAS millimetres; the service speaks RAS metres. Every method here takes
metres and converts at this boundary, once. The scene's world frame is ``image_reference``.
A point or volume of another image frame is shown through ``world_from_frame``, the
transform that maps that frame into ``image_reference``; without one it is shown at its own
coordinates.

Targets and fiducials live in four point lists, so that their meaning shows without
reading a label:

* navigation targets: neutral, the selected one in the accent colour;
* evaluation targets: purple diamonds;
* fiducials used in the fit: yellow, excluded ones grey;
* fiducials kept for evaluation only: purple crosses.

Each control point carries the key of its service object (``target:<id>`` or
``fiducial:<id>``) in its description. What the user does to a point list is noticed by
observers that only take notes; :meth:`SceneAdapter.flush`, called from the module's timer,
reads the lists back and reports placed, moved, renamed and removed points to the
:class:`PointActions` it was given. This must run on the main thread.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import vtk

import slicer

from . import styles
from .clock import monotonic_ns, seconds_between
from .units import affine_m_to_ijk_to_ras_mm, transform_m_to_mm, transform_point_m
from .view_model import USE_EVALUATION, USE_FIT, fiducial_use

__all__ = [
    "LIST_EVALUATION_FIDUCIALS",
    "LIST_EVALUATION_TARGETS",
    "LIST_FIDUCIALS",
    "LIST_TARGETS",
    "PointActions",
    "SceneAdapter",
]

LIST_TARGETS = "targets"
LIST_EVALUATION_TARGETS = "evaluation_targets"
LIST_FIDUCIALS = "fiducials"
LIST_EVALUATION_FIDUCIALS = "evaluation_fiducials"

SETTLE_S = 0.25
"""An edit of a point list is read back once nothing has changed for this long, in seconds."""
MOVE_TOLERANCE_MM = 1e-4
"""Smallest displacement of a control point, in millimetres, that counts as a move."""
FRAME_REFERENCE = "image_reference"

BASE_FRAME = "base_link"

_ATTRIBUTE = "CortexNav.role"
_IDENTITY = np.eye(4)
_ROLE_STYLES = {
    "phantom_surface": (styles.COLOR_PHANTOM, styles.OPACITY_PHANTOM),
    "phantom_base_plate": (styles.COLOR_PHANTOM, styles.OPACITY_PHANTOM),
    "marker_plate": (styles.COLOR_PHANTOM, 1.0),
    "pointer_tool": (styles.COLOR_ROBOT, 1.0),
}
_BOX_CORNERS = np.array(
    [[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)], dtype=float
)
_BOX_TRIANGLES = [
    (0, 1, 3),
    (0, 3, 2),
    (4, 6, 7),
    (4, 7, 5),
    (0, 4, 5),
    (0, 5, 1),
    (2, 3, 7),
    (2, 7, 6),
    (0, 2, 6),
    (0, 6, 4),
    (1, 5, 7),
    (1, 7, 3),
]


def _box_mesh(size_m: Sequence[float]) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Vertices (metres) and outward triangles of a box centred on its origin."""
    return _BOX_CORNERS * np.asarray(size_m, dtype=float), _BOX_TRIANGLES


class PointActions(Protocol):
    """What the adapter reports about the point lists. Positions are metres in ``frame``."""

    def point_placed(self, list_name: str, position_m: tuple[float, float, float]) -> None:
        """The user placed a new point; the position is in the active image's frame."""

    def point_moved(self, key: str, position_m: tuple[float, float, float]) -> None:
        """The user moved a stored point; the position is in the point's own frame."""

    def point_renamed(self, key: str, label: str) -> None:
        """The user changed the label of a stored point."""

    def point_removed(self, key: str) -> None:
        """The user removed a stored point from its list."""

    def point_picked(self, key: str) -> None:
        """The user started to interact with a stored point."""


@dataclass(frozen=True)
class _ListStyle:
    title: str
    selected_color: str
    unselected_color: str
    glyph: str


_LISTS = {
    LIST_TARGETS: _ListStyle(
        "Navigation targets", styles.ACCENT_ON_DARK, styles.COLOR_TARGET_UNSELECTED, "Sphere3D"
    ),
    LIST_EVALUATION_TARGETS: _ListStyle(
        "Evaluation targets", styles.COLOR_EVALUATION, styles.COLOR_EVALUATION, "Diamond2D"
    ),
    LIST_FIDUCIALS: _ListStyle(
        "Fiducials", styles.COLOR_FIDUCIAL_INCLUDED, styles.COLOR_FIDUCIAL_EXCLUDED, "Sphere3D"
    ),
    LIST_EVALUATION_FIDUCIALS: _ListStyle(
        "Evaluation fiducials", styles.COLOR_EVALUATION, styles.COLOR_EVALUATION, "Cross2D"
    ),
}


@dataclass(frozen=True)
class _Shown:
    """A control point as the adapter last set it: label, frame and world position (mm)."""

    list_name: str
    label: str
    frame: str
    world_mm: tuple[float, float, float]
    flagged: bool


def _tuple3(values: Sequence[float]) -> tuple[float, float, float]:
    return (float(values[0]), float(values[1]), float(values[2]))


class SceneAdapter:
    """Shows service documents as MRML nodes and reports edits of the point lists."""

    def __init__(self, actions: PointActions) -> None:
        self._actions = actions
        self._lists: dict[str, Any] = {}
        self._observers: list[tuple[Any, int]] = []
        self._shown: dict[str, _Shown] = {}
        self._touched: dict[str, int] = {}
        self._settle_now = False
        self._updating = False
        self._picked: str | None = None
        self._volumes: dict[str, Any] = {}
        self._volume_frames: dict[str, str] = {}
        self._frame_transforms: dict[str, Any] = {}
        self._world_from_frame: dict[str, np.ndarray] = {}
        self._items: dict[str, Any] = {}
        self._aligned = False
        self._active_frame = FRAME_REFERENCE
        self._blend = 0.5

    # ------------------------------------------------------------------ frames

    def set_active_frame(self, frame: str) -> None:
        """Name the frame of the image new points are marked in."""
        self._active_frame = frame

    def set_world_from_frame(self, frame: str, T_world_from_frame_m: Any | None) -> None:
        """Set or remove the transform that maps ``frame`` into ``image_reference``.

        The matrix is 4x4 for column vectors with its translation in metres. Volumes of the
        frame move with it. Points are placed anew at the next :meth:`sync_points`.
        """
        if T_world_from_frame_m is None:
            self._world_from_frame.pop(frame, None)
            node = self._frame_transforms.pop(frame, None)
            if node is not None:
                slicer.mrmlScene.RemoveNode(node)
            return
        matrix_m = np.asarray(T_world_from_frame_m, dtype=float)
        self._world_from_frame[frame] = matrix_m
        node = self._frame_transforms.get(frame)
        if node is None:
            node = slicer.mrmlScene.AddNewNodeByClass(
                "vtkMRMLLinearTransformNode", f"image_reference from {frame}"
            )
            self._frame_transforms[frame] = node
        slicer.util.updateTransformMatrixFromArray(node, transform_m_to_mm(matrix_m))
        for volume_id, volume_frame in self._volume_frames.items():
            if volume_frame == frame:
                self._volumes[volume_id].SetAndObserveTransformNodeID(node.GetID())

    def _to_world_mm(self, frame: str, position_m: Sequence[float]) -> tuple[float, float, float]:
        matrix = self._world_from_frame.get(frame, _IDENTITY)
        x, y, z = transform_point_m(matrix, position_m)
        return (x * 1000.0, y * 1000.0, z * 1000.0)

    def _from_world_mm(self, frame: str, world_mm: Sequence[float]) -> tuple[float, float, float]:
        matrix = np.linalg.inv(self._world_from_frame.get(frame, _IDENTITY))
        return transform_point_m(matrix, [value / 1000.0 for value in world_mm])

    # ------------------------------------------------------------------ point lists

    def _list(self, name: str) -> Any:
        node = self._lists.get(name)
        if node is not None:
            return node
        style = _LISTS[name]
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", style.title)
        node.SetAttribute(_ATTRIBUTE, name)
        node.CreateDefaultDisplayNodes()
        display = node.GetDisplayNode()
        display.SetSelectedColor(*styles.rgb_unit(style.selected_color))
        display.SetColor(*styles.rgb_unit(style.unselected_color))
        # The colour of a point under the mouse stays within the list's own colours.
        display.SetActiveColor(*styles.rgb_unit(style.selected_color))
        display.SetGlyphTypeFromString(style.glyph)
        display.SetGlyphScale(2.5)
        display.SetTextScale(3.0)
        for event in (
            slicer.vtkMRMLMarkupsNode.PointModifiedEvent,
            slicer.vtkMRMLMarkupsNode.PointRemovedEvent,
            slicer.vtkMRMLMarkupsNode.PointPositionDefinedEvent,
        ):
            self._observe(node, event, lambda caller, _event, name=name: self._note(name, False))
        self._observe(
            node,
            slicer.vtkMRMLMarkupsNode.PointEndInteractionEvent,
            lambda caller, _event, name=name: self._note(name, True),
        )
        self._observe(
            node,
            slicer.vtkMRMLMarkupsNode.PointStartInteractionEvent,
            lambda caller, _event, name=name: self._pick(name),
        )
        self._lists[name] = node
        return node

    def _observe(self, node: Any, event: int, handler: Any) -> None:
        self._observers.append((node, node.AddObserver(event, handler)))

    def _note(self, name: str, settle_now: bool) -> None:
        if self._updating:
            return
        self._touched[name] = monotonic_ns()
        self._settle_now = self._settle_now or settle_now

    def _pick(self, name: str) -> None:
        node = self._lists.get(name)
        if self._updating or node is None:
            return
        index = node.GetDisplayNode().GetActiveControlPoint()
        if 0 <= index < node.GetNumberOfControlPoints():
            key = node.GetNthControlPointDescription(index)
            if key:
                self._picked = key

    @staticmethod
    def _list_of_target(target: dict[str, Any]) -> str:
        return LIST_EVALUATION_TARGETS if target.get("role") == "evaluation" else LIST_TARGETS

    @staticmethod
    def _list_of_pair(pair: dict[str, Any]) -> str:
        use = fiducial_use(pair)
        return LIST_EVALUATION_FIDUCIALS if use == USE_EVALUATION else LIST_FIDUCIALS

    def sync_points(
        self,
        targets: list[dict[str, Any]],
        fiducials: list[dict[str, Any]],
        selected_target_id: str | None,
        held: frozenset[str],
    ) -> None:
        """Make the point lists show these targets and fiducial pairs.

        Positions are metres in each point's frame. A point whose key is in ``held`` has an
        edit of the user on its way to the service and keeps the position and label the
        user gave it.
        """
        wanted: dict[str, _Shown] = {}
        for target in targets:
            name = self._list_of_target(target)
            flagged = name != LIST_TARGETS or target["id"] == selected_target_id
            wanted[f"target:{target['id']}"] = _Shown(
                name,
                str(target.get("label", "")),
                str(target["frame"]),
                self._to_world_mm(target["frame"], target["position_m"]),
                flagged,
            )
        for pair in fiducials:
            name = self._list_of_pair(pair)
            image = pair["image_point"]
            flagged = name != LIST_FIDUCIALS or fiducial_use(pair) == USE_FIT
            wanted[f"fiducial:{pair['id']}"] = _Shown(
                name,
                str(pair.get("label", "")),
                str(image["frame"]),
                self._to_world_mm(image["frame"], image["position_m"]),
                flagged,
            )
        self._updating = True
        try:
            for name in _LISTS:
                if name in self._lists or any(item.list_name == name for item in wanted.values()):
                    self._reconcile(name, wanted, held)
        finally:
            self._updating = False
        for key in [key for key in self._shown if key not in wanted]:
            del self._shown[key]

    def _reconcile(self, name: str, wanted: dict[str, _Shown], held: frozenset[str]) -> None:
        node = self._list(name)
        present: dict[str, int] = {}
        for index in reversed(range(node.GetNumberOfControlPoints())):
            key = node.GetNthControlPointDescription(index)
            if not key:
                continue  # placed by the user and not yet read back, or a placement preview
            if key not in wanted or wanted[key].list_name != name:
                node.RemoveNthControlPoint(index)
        for index in range(node.GetNumberOfControlPoints()):
            key = node.GetNthControlPointDescription(index)
            if key:
                present[key] = index
        for key, item in wanted.items():
            if item.list_name != name:
                continue
            index = present.get(key)
            if index is None:
                index = node.AddControlPoint(vtk.vtkVector3d(*item.world_mm), item.label)
                node.SetNthControlPointDescription(index, key)
                self._shown[key] = item
            elif key not in held:
                current = [0.0, 0.0, 0.0]
                node.GetNthControlPointPosition(index, current)
                if (
                    max(abs(a - b) for a, b in zip(current, item.world_mm, strict=True))
                    > MOVE_TOLERANCE_MM
                ):
                    node.SetNthControlPointPosition(index, *item.world_mm)
                if node.GetNthControlPointLabel(index) != item.label:
                    node.SetNthControlPointLabel(index, item.label)
                self._shown[key] = item
            if node.GetNthControlPointSelected(index) != item.flagged:
                node.SetNthControlPointSelected(index, item.flagged)

    def flush(self) -> None:
        """Read back what the user did to the point lists and report it.

        Called from the module's timer. An edit is read once the list has been quiet for
        :data:`SETTLE_S`, or at once when a drag or a placement has ended.
        """
        if self._picked is not None:
            picked, self._picked = self._picked, None
            self._actions.point_picked(picked)
        if not self._touched:
            return
        now = monotonic_ns()
        settle_now, self._settle_now = self._settle_now, False
        for name in list(self._touched):
            if settle_now or seconds_between(self._touched[name], now) >= SETTLE_S:
                del self._touched[name]
                self._read_back(name)

    def _read_back(self, name: str) -> None:
        node = self._lists.get(name)
        if node is None:
            return
        seen: set[str] = set()
        placed: list[tuple[float, float, float]] = []
        defined = slicer.vtkMRMLMarkupsNode.PositionDefined
        self._updating = True
        try:
            for index in reversed(range(node.GetNumberOfControlPoints())):
                key = node.GetNthControlPointDescription(index)
                position = [0.0, 0.0, 0.0]
                node.GetNthControlPointPosition(index, position)
                if key:
                    seen.add(key)
                    self._report_edit(key, node.GetNthControlPointLabel(index), position)
                elif node.GetNthControlPointPositionStatus(index) == defined:
                    placed.append(self._from_world_mm(self._active_frame, position))
                    node.RemoveNthControlPoint(index)
        finally:
            self._updating = False
        for key, item in list(self._shown.items()):
            if item.list_name == name and key not in seen:
                del self._shown[key]
                self._actions.point_removed(key)
        for position_m in reversed(placed):
            self._actions.point_placed(name, position_m)

    def _report_edit(self, key: str, label: str, position_mm: Sequence[float]) -> None:
        item = self._shown.get(key)
        if item is None:
            return
        world = _tuple3(position_mm)
        moved = (
            max(abs(a - b) for a, b in zip(world, item.world_mm, strict=True)) > MOVE_TOLERANCE_MM
        )
        renamed = label != item.label
        if moved or renamed:
            self._shown[key] = _Shown(item.list_name, label, item.frame, world, item.flagged)
        if moved:
            self._actions.point_moved(key, self._from_world_mm(item.frame, world))
        if renamed:
            self._actions.point_renamed(key, label)

    def start_placing(self, name: str) -> None:
        """Put the views into place mode for one new point of the list ``name``."""
        node = self._list(name)
        slicer.modules.markups.logic().SetActiveList(node)
        interaction = slicer.app.applicationLogic().GetInteractionNode()
        interaction.SetPlaceModePersistence(0)
        interaction.SetCurrentInteractionMode(interaction.Place)

    def stop_placing(self) -> None:
        """Leave place mode without placing a point."""
        interaction = slicer.app.applicationLogic().GetInteractionNode()
        interaction.SetCurrentInteractionMode(interaction.ViewTransform)

    def placing(self) -> bool:
        """True while the views wait for a click that places a point."""
        interaction = slicer.app.applicationLogic().GetInteractionNode()
        return bool(interaction.GetCurrentInteractionMode() == interaction.Place)

    def jump_to(self, frame: str, position_m: Sequence[float]) -> None:
        """Centre the slice views on a position given in metres in ``frame``."""
        x, y, z = self._to_world_mm(frame, position_m)
        slicer.modules.markups.logic().JumpSlicesToLocation(x, y, z, True)

    def point_position_world_mm(self, key: str) -> tuple[float, float, float] | None:
        """World position, in millimetres, of the control point that shows ``key``."""
        for node in self._lists.values():
            for index in range(node.GetNumberOfControlPoints()):
                if node.GetNthControlPointDescription(index) == key:
                    world = [0.0, 0.0, 0.0]
                    node.GetNthControlPointPositionWorld(index, world)
                    return _tuple3(world)
        return None

    def point_list(self, name: str) -> Any:
        """The markups node of a point list (created when missing)."""
        return self._list(name)

    # ------------------------------------------------------------------ volumes

    def show_volume(self, volume: dict[str, Any], array_kji: Any) -> None:
        """Show a volume in the slice views.

        ``volume`` is the service's record; its affine maps voxel indices to RAS metres.
        ``array_kji`` holds the voxels indexed ``[k, j, i]``, as Slicer stores them. The
        reference image becomes the background layer and a moving image the foreground.
        """
        volume_id = str(volume["id"])
        previous = self._volumes.pop(volume_id, None)
        if previous is not None:
            slicer.mrmlScene.RemoveNode(previous)
        node = slicer.util.addVolumeFromArray(
            array_kji,
            ijkToRAS=affine_m_to_ijk_to_ras_mm(volume["affine_ras_m_from_voxel"]),
            name=str(volume.get("label", volume_id)),
        )
        node.SetAttribute("CortexNav.volume_id", volume_id)
        node.SetAttribute("CortexNav.revision", str(volume.get("revision", "")))
        frame = str(volume["frame"])
        self._volumes[volume_id] = node
        self._volume_frames[volume_id] = frame
        transform = self._frame_transforms.get(frame)
        if transform is not None:
            node.SetAndObserveTransformNodeID(transform.GetID())
        self._apply_layers(fit=True)

    def remove_volume(self, volume_id: str) -> None:
        """Take a volume out of the views."""
        node = self._volumes.pop(volume_id, None)
        self._volume_frames.pop(volume_id, None)
        if node is not None:
            slicer.mrmlScene.RemoveNode(node)
            self._apply_layers(fit=False)

    def set_blend(self, fraction: float) -> None:
        """Set how much of the moving image shows over the reference image, 0 to 1."""
        self._blend = min(1.0, max(0.0, float(fraction)))
        self._apply_layers(fit=False)

    def _apply_layers(self, *, fit: bool) -> None:
        reference = [
            node
            for volume_id, node in self._volumes.items()
            if self._volume_frames[volume_id] == FRAME_REFERENCE
        ]
        moving = [
            node
            for volume_id, node in self._volumes.items()
            if self._volume_frames[volume_id] != FRAME_REFERENCE
        ]
        background = reference[-1] if reference else (moving[-1] if moving else None)
        foreground = moving[-1] if reference and moving else None
        slicer.util.setSliceViewerLayers(
            background=background,
            foreground=foreground,
            foregroundOpacity=self._blend if foreground is not None else 0.0,
            fit=fit and background is not None,
        )

    def volume_node(self, volume_id: str) -> Any | None:
        """The scalar volume node that shows ``volume_id``, when it is shown."""
        return self._volumes.get(volume_id)

    # ------------------------------------------------------------------ transforms and models

    def set_transform(self, key: str, T_parent_from_child_m: Any, parent: str | None = None) -> Any:
        """Create or update a named transform node from a 4x4 matrix in metres.

        ``parent`` names another transform set through this method; the node is placed
        under it, so a chain of frames is a chain of nodes.
        """
        node = self._items.get(f"transform:{key}")
        if node is None:
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode", key)
            self._items[f"transform:{key}"] = node
        slicer.util.updateTransformMatrixFromArray(node, transform_m_to_mm(T_parent_from_child_m))
        parent_node = None if parent is None else self._items.get(f"transform:{parent}")
        node.SetAndObserveTransformNodeID(None if parent_node is None else parent_node.GetID())
        return node

    def _model(
        self, key: str, polydata: Any, color: str, opacity: float, parent: str | None
    ) -> Any:
        node = self._items.get(f"model:{key}")
        if node is None:
            node = slicer.modules.models.logic().AddModel(polydata)
            node.SetName(key)
            self._items[f"model:{key}"] = node
        else:
            node.SetAndObservePolyData(polydata)
        display = node.GetDisplayNode()
        display.SetColor(*styles.rgb_unit(color))
        display.SetOpacity(opacity)
        # What hangs under a frame of the workcell is cut by the slices only while the
        # workcell is aligned with the image.
        display.SetVisibility2D(parent is None or self._aligned)
        parent_node = None if parent is None else self._items.get(f"transform:{parent}")
        node.SetAndObserveTransformNodeID(None if parent_node is None else parent_node.GetID())
        return node

    def show_mesh(
        self,
        key: str,
        vertices_m: Any,
        triangles: Any,
        *,
        color: str,
        opacity: float = 1.0,
        parent: str | None = None,
    ) -> Any:
        """Show a triangle mesh built in code.

        ``vertices_m`` is an N x 3 array in metres in the frame of ``parent`` (a transform
        set with :meth:`set_transform`; the world frame without one) and ``triangles`` an
        M x 3 array of vertex indices. Building the mesh here avoids file readers that
        assume a coordinate convention.
        """
        points = vtk.vtkPoints()
        for x, y, z in np.asarray(vertices_m, dtype=float) * 1000.0:
            points.InsertNextPoint(x, y, z)
        cells = vtk.vtkCellArray()
        for a, b, c in np.asarray(triangles, dtype=int):
            cells.InsertNextCell(3, (int(a), int(b), int(c)))
        polydata = vtk.vtkPolyData()
        polydata.SetPoints(points)
        polydata.SetPolys(cells)
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(polydata)
        normals.Update()
        return self._model(key, normals.GetOutput(), color, opacity, parent)

    def show_sphere(
        self,
        key: str,
        center_m: Sequence[float],
        radius_m: float,
        *,
        color: str,
        opacity: float = 1.0,
        parent: str | None = None,
    ) -> Any:
        """Show a sphere at ``center_m`` with ``radius_m``, both in metres."""
        source = vtk.vtkSphereSource()
        source.SetCenter(*[value * 1000.0 for value in center_m])
        source.SetRadius(radius_m * 1000.0)
        source.SetThetaResolution(32)
        source.SetPhiResolution(32)
        source.Update()
        return self._model(key, source.GetOutput(), color, opacity, parent)

    def show_segments(
        self,
        key: str,
        segments_m: Sequence[tuple[Sequence[float], Sequence[float]]],
        *,
        color: str,
        width_mm: float = 0.5,
        parent: str | None = None,
    ) -> Any:
        """Show straight segments, each from a start to an end given in metres, as tubes."""
        points = vtk.vtkPoints()
        lines = vtk.vtkCellArray()
        for start, end in segments_m:
            first = points.InsertNextPoint(*[value * 1000.0 for value in start])
            second = points.InsertNextPoint(*[value * 1000.0 for value in end])
            lines.InsertNextCell(2, (first, second))
        polydata = vtk.vtkPolyData()
        polydata.SetPoints(points)
        polydata.SetLines(lines)
        tube = vtk.vtkTubeFilter()
        tube.SetInputData(polydata)
        tube.SetRadius(width_mm / 2.0)
        tube.SetNumberOfSides(12)
        tube.CappingOn()
        tube.Update()
        return self._model(key, tube.GetOutput(), color, 1.0, parent)

    def show_residuals(self, segments_m: list[tuple[Any, Any, bool]]) -> None:
        """Show the residual of each fitted fiducial as a segment in the image frame.

        Each entry is a start, an end (metres, ``image_reference``) and whether the pair is
        an inlier. Outliers are drawn in the failure colour. An empty list removes them.
        """
        for key, wanted, color in (
            ("Fiducial residuals", True, styles.COLOR_SURFACE_POINT),
            ("Fiducial residuals (outliers)", False, styles.COLOR_FAILED),
        ):
            chosen = [(start, end) for start, end, inlier in segments_m if inlier == wanted]
            if chosen:
                self.show_segments(key, chosen, color=color, width_mm=0.3)
            else:
                self.remove_item(f"model:{key}")

    # ------------------------------------------------------------------ workcell

    def show_display(self, document: dict[str, Any]) -> None:
        """Draw the workcell from a display document.

        Every object is built in code from the document's boxes, meshes and segments (all
        metres), placed by its own pose inside its frame, and hung under the transform node
        of that frame. :meth:`place_frames` then moves the frames.
        """
        for key in [key for key in self._items if key.startswith("model:cell:")]:
            self.remove_item(key)
        self.set_transform(BASE_FRAME, _IDENTITY)
        for frame in document.get("frames", []):
            self._frame_node(str(frame["child_frame"]))
        for item in document.get("objects", []):
            frame = self._frame_node(str(item["frame"]))
            color, opacity = _ROLE_STYLES.get(str(item.get("role")), (styles.COLOR_ROBOT, 0.5))
            key = f"cell:{item['id']}"
            pose = np.asarray(item["pose"]["matrix"], dtype=float)
            if item["kind"] == "segment":
                ends = [(pose @ [*item[name], 1.0])[:3] for name in ("start_m", "end_m")]
                self.show_segments(
                    key, [(ends[0], ends[1])], color=color, width_mm=1.0, parent=frame
                )
                continue
            if item["kind"] == "box":
                vertices, triangles = _box_mesh(item["size_m"])
            else:
                vertices, triangles = np.asarray(item["vertices_m"], dtype=float), item["triangles"]
            placed = vertices @ pose[:3, :3].T + pose[:3, 3]
            self.show_mesh(key, placed, triangles, color=color, opacity=opacity, parent=frame)
        slicer.util.resetThreeDViews()

    def _frame_node(self, frame: str) -> str:
        """Make sure a transform node exists for ``frame``; frames hang under ``base_link``."""
        if frame != BASE_FRAME and f"transform:{frame}" not in self._items:
            self.set_transform(frame, _IDENTITY, parent=BASE_FRAME)
        return frame

    def place_frames(
        self, T_image_from_base_m: Any | None, transforms: list[dict[str, Any]]
    ) -> None:
        """Place ``base_link`` in the image and every frame of the workcell under it.

        ``T_image_from_base_m`` maps ``base_link`` into ``image_reference`` (metres); with
        ``None`` the chain to the image is not valid and ``base_link`` stays at the scene
        origin, not aligned with the image, and its objects are left out of the slice
        views. Each transform is ``T_parent_from_child`` with its frame names, in metres.
        """
        aligned = T_image_from_base_m is not None
        if aligned != self._aligned:
            self._aligned = aligned
            for key, node in self._items.items():
                if key.startswith("model:") and node.GetParentTransformNode() is not None:
                    node.GetDisplayNode().SetVisibility2D(aligned)
        base = _IDENTITY if T_image_from_base_m is None else T_image_from_base_m
        self.set_transform(BASE_FRAME, base)
        for transform in transforms:
            child, parent = str(transform["child_frame"]), str(transform["parent_frame"])
            if child != BASE_FRAME:
                self._frame_node(parent)
                self.set_transform(child, transform["matrix"], parent=parent)

    def show_approach(self, geometry: Any | None) -> None:
        """Draw the standoff pose, the surface point and the pointer ray, in ``base_link``."""
        keys = ("Standoff pose", "Surface point", "Pointer ray")
        if geometry is None:
            for key in keys:
                self.remove_item(f"model:{key}")
            return
        if f"transform:{BASE_FRAME}" not in self._items:
            self.set_transform(BASE_FRAME, _IDENTITY)
        self.show_sphere(
            keys[0], geometry.standoff_m, 0.002, color=styles.COLOR_STANDOFF, parent=BASE_FRAME
        )
        self.show_sphere(
            keys[1], geometry.surface_m, 0.0015, color=styles.COLOR_SURFACE_POINT, parent=BASE_FRAME
        )
        self.show_segments(
            keys[2],
            [(geometry.ray_start_m, geometry.ray_end_m)],
            color=styles.ACCENT_ON_DARK,
            width_mm=0.8,
            parent=BASE_FRAME,
        )

    def remove_item(self, key: str) -> None:
        """Remove a model or transform created through this adapter (``model:<key>`` or
        ``transform:<key>``)."""
        node = self._items.pop(key, None)
        if node is not None:
            slicer.mrmlScene.RemoveNode(node)

    def item(self, key: str) -> Any | None:
        """The node behind ``model:<key>`` or ``transform:<key>``, when it exists."""
        return self._items.get(key)

    # ------------------------------------------------------------------ lifetime

    def clear(self) -> None:
        """Remove everything the adapter put into the scene."""
        for node, tag in self._observers:
            node.RemoveObserver(tag)
        self._observers.clear()
        nodes = [
            *self._lists.values(),
            *self._volumes.values(),
            *self._items.values(),
            *self._frame_transforms.values(),
        ]
        self.forget()
        for node in nodes:
            if slicer.mrmlScene.IsNodePresent(node):
                slicer.mrmlScene.RemoveNode(node)

    def forget(self) -> None:
        """Drop every reference to scene nodes, for example after the scene was closed."""
        self._lists.clear()
        self._observers.clear()
        self._shown.clear()
        self._touched.clear()
        self._volumes.clear()
        self._volume_frames.clear()
        self._frame_transforms.clear()
        self._world_from_frame.clear()
        self._items.clear()
        self._aligned = False
        self._picked = None
