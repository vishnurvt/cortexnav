"""Helpers shared by the scripts that drive the CortexNav module inside Slicer."""

from __future__ import annotations

import itertools
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import qt
import slicer_harness as harness
import vtk
from MRIRobotWorkbenchLib.widgets import wrapped_height

import slicer

MODULE = "MRIRobotWorkbench"
LEAF_CLASSES = (
    "QPushButton",
    "QLabel",
    "QLineEdit",
    "QComboBox",
    "QCheckBox",
    "QTableWidget",
    "QDoubleSpinBox",
    "QProgressBar",
    "QSlider",
    "QPlainTextEdit",
)


def open_module(panel_width: int | None = None) -> Any:
    """Open the module and return its Python widget."""
    harness.check(hasattr(slicer.modules, MODULE.lower()), "the module was not discovered")
    widget = harness.select_module(MODULE)
    if panel_width is not None:
        harness.set_panel_width(panel_width)
    harness.process_events(0.2)
    return widget


def state(widget: Any) -> Any:
    """The module's state."""
    return widget.logic.controller.state


def wait_connected(widget: Any, timeout_s: float = 30.0) -> None:
    """Wait until the module has reached the service."""
    harness.wait_until(lambda: state(widget).connected, timeout_s, "the module to connect")
    harness.wait_until(
        lambda: state(widget).capabilities is not None and state(widget).routes is not None,
        timeout_s,
        "the service's capabilities",
    )


def open_project(widget: Any, project_id: str) -> None:
    """Open a project the service knows, through the Project section's own controls."""
    section = widget.sections["Project"]
    harness.wait_until(
        lambda: any(item.get("id") == project_id for item in state(widget).projects),
        20,
        f"project {project_id} in the project list",
    )
    harness.process_events(0.6)
    for index in range(section.known.count):
        if section.known.itemData(index) == project_id:
            section.known.setCurrentIndex(index)
    section.open.click()
    harness.wait_until(lambda: state(widget).project_id == project_id, 20, "the project to open")
    harness.wait_until(lambda: state(widget).stream_phase == "open", 20, "the event stream")


def show_volume(widget: Any, volume_id: str) -> None:
    """Show a volume through the Import section's own controls."""
    section = widget.sections["Import"]
    section.button.collapsed = False
    harness.process_events(0.6)
    for row in range(section.volumes.rowCount):
        if section.volumes.item(row, 0).data(qt.Qt.UserRole) == volume_id:
            section.volumes.selectRow(row)
    harness.process_events(0.6)
    harness.check(
        section.show_button.enabled, f"Show in views: {section.show_button.property('reason')}"
    )
    section.show_button.click()
    harness.wait_until(
        lambda: volume_id in state(widget).shown_volume_ids, 60, f"volume {volume_id} to show"
    )
    harness.wait_for_render()


def request_step(out: Path, name: str, timeout_s: float = 90.0) -> Any:
    """Ask the test outside Slicer to carry out a named step and wait for its answer."""
    done = out / f"{name}.done"
    if done.exists():
        done.unlink()
    (out / f"{name}.request").write_text(name, encoding="utf-8")
    harness.wait_until(done.exists, timeout_s, f"the test to carry out step {name}")
    answer = json.loads(done.read_text(encoding="utf-8"))
    harness.check(answer["ok"], f"step {name} failed: {answer.get('error')}")
    return answer.get("value")


def click_in_slice(name: str, x: int, y: int) -> dict[str, Any]:
    """Click with the real mouse in a slice view.

    Returns the RAS position under the mouse in millimetres and the size of a pixel.
    """
    harness.wait_for_render()
    slice_widget = slicer.app.layoutManager().sliceWidget(name)
    view = slice_widget.sliceView()
    corner = view.mapToGlobal(qt.QPoint(0, 0))
    environment = slicer.util.startupEnvironment()
    for offset, extra in ((-15, []), (0, ["click", "1"])):
        command = [
            "xdotool",
            "mousemove",
            str(corner.x() + x + offset),
            str(corner.y() + y + offset),
        ]
        subprocess.run([*command, *extra], check=True, env=environment)
        harness.process_events(0.3)
    xy_to_ras = slice_widget.mrmlSliceNode().GetXYToRAS()
    # Slice XY counts up from the bottom of the view; Qt counts down from the top.
    return {
        "ras_mm": list(xy_to_ras.MultiplyPoint((x, view.height - 1 - y, 0.0, 1.0))[:3]),
        "mm_per_pixel": abs(xy_to_ras.GetElement(0, 0)),
    }


def click_near(name: str, ras_mm: Any, miss_mm: tuple[float, float] = (0.0, 0.0)) -> dict:
    """Centre a slice view on ``ras_mm`` and click beside it with the real mouse.

    ``miss_mm`` is how far the click misses the point, to the right and upwards in the
    view. Returns what :func:`click_in_slice` returns for the click.
    """
    slice_widget = slicer.app.layoutManager().sliceWidget(name)
    node = slice_widget.mrmlSliceNode()
    node.JumpSliceByCentering(*[float(value) for value in ras_mm])
    harness.process_events(0.3)
    harness.wait_for_render()
    view = slice_widget.sliceView()
    mm_per_pixel = abs(node.GetXYToRAS().GetElement(0, 0))
    x = view.width // 2 + round(miss_mm[0] / mm_per_pixel)
    y = view.height // 2 - round(miss_mm[1] / mm_per_pixel)
    return click_in_slice(name, x, y)


def choose(combo: Any, key: str) -> None:
    """Choose the item of a combo box that carries ``key``, as a user would."""
    for index in range(combo.count):
        if combo.itemData(index) == key:
            combo.setCurrentIndex(index)
            combo.activated(index)
            return
    harness.fail(
        f"the choice {key!r} is not offered: {[combo.itemText(i) for i in range(combo.count)]}"
    )


def table_texts(table: Any) -> list[list[str]]:
    """The texts of a table, row by row."""
    return [
        [table.item(row, column).text() for column in range(table.columnCount)]
        for row in range(table.rowCount)
    ]


def world_matrix_mm(node: Any) -> list[list[float]]:
    """The transform of a node to the world, as a 4x4 matrix in millimetres."""
    matrix = vtk.vtkMatrix4x4()
    node.GetMatrixTransformToWorld(matrix)
    return [[matrix.GetElement(row, column) for column in range(4)] for row in range(4)]


def parent_matrix_mm(node: Any) -> list[list[float]]:
    """The transform of a transform node to its parent, as a 4x4 matrix in millimetres."""
    matrix = vtk.vtkMatrix4x4()
    node.GetMatrixTransformToParent(matrix)
    return [[matrix.GetElement(row, column) for column in range(4)] for row in range(4)]


def layout_record(widget: Any) -> dict[str, Any]:
    """The layout problems of the panel as it is now, with its width."""
    return {
        "panel_width": widget.parent.width,
        "problems": layout_problems(widget),
        "horizontal_scroll": widget.scroll.horizontalScrollBar().maximum,
    }


def view_record() -> dict[str, Any]:
    """The settings of the first 3D view that the module changes while it shows a scene."""
    node = slicer.app.layoutManager().threeDWidget(0).mrmlViewNode()
    return {
        "background": list(node.GetBackgroundColor()),
        "background_2": list(node.GetBackgroundColor2()),
        "box": bool(node.GetBoxVisible()),
        "axis_labels": bool(node.GetAxisLabelsVisible()),
    }


def view_camera() -> Any:
    """The camera node of the first 3D view."""
    node = slicer.app.layoutManager().threeDWidget(0).mrmlViewNode()
    return slicer.modules.cameras.logic().GetViewActiveCameraNode(node)


def camera_record() -> dict[str, list[float]]:
    """Where the camera of the first 3D view is and what it looks at, millimetres."""
    camera = view_camera()
    return {"position": list(camera.GetPosition()), "focal_point": list(camera.GetFocalPoint())}


def position_in_view(node: Any) -> list[float]:
    """The extent of a model in the first 3D view, as shares of its width and height.

    Returns left, right, bottom, top of the corners of its bounding box: 0 and 1 are the
    edges of the view.
    """
    view = slicer.app.layoutManager().threeDWidget(0).threeDView()
    renderer = view.renderWindow().GetRenderers().GetFirstRenderer()
    bounds = [0.0] * 6
    node.GetRASBounds(bounds)
    across, up = [], []
    for x, y, z in itertools.product(bounds[0:2], bounds[2:4], bounds[4:6]):
        renderer.SetWorldPoint(x, y, z, 1.0)
        renderer.WorldToView()
        seen = renderer.GetViewPoint()
        across.append((seen[0] + 1.0) / 2.0)
        up.append((seen[1] + 1.0) / 2.0)
    return [min(across), max(across), min(up), max(up)]


def set_theme(dark: bool) -> None:
    """Switch Slicer between its light and dark styles."""
    slicer.app.setStyle("Dark Slicer" if dark else "Light Slicer")
    slicer.app.setPalette(slicer.app.style().standardPalette())
    harness.process_events(1.0)


def expand(widget: Any, *titles: str) -> None:
    """Open the named sections and close the others."""
    for title, section in widget.sections.items():
        section.button.collapsed = title not in titles
    harness.process_events(0.7)


def _text_width(widget: Any, text: str) -> int:
    metrics = widget.fontMetrics()
    return max((metrics.horizontalAdvance(line) for line in text.split("\n")), default=0)


def layout_problems(widget: Any) -> list[str]:
    """Find controls of the panel that are clipped, cut off or overlapping.

    Checks every visible control of the status strip and of the open sections: it lies
    inside the panel horizontally, its text fits, and it does not overlap a sibling.
    """
    problems: list[str] = []
    panel = widget.parent
    roots = [widget.strip, *[section.button for section in widget.sections.values()]]
    for root in roots:
        leaves = []
        for class_name in LEAF_CLASSES:
            for child in root.findChildren(class_name):
                if not child.isVisibleTo(panel) or child.width == 0:
                    continue
                parent_class = child.parentWidget().className()
                if parent_class in (
                    "QDoubleSpinBox",
                    "QTableWidget",
                    "QComboBox",
                    "QWidget_viewport",
                ):
                    continue
                if child.objectName in ("qt_spinbox_lineedit", "qt_scrollarea_viewport"):
                    continue
                if any(
                    ancestor.inherits("QAbstractScrollArea") and ancestor is not child
                    for ancestor in _ancestors(child, root)
                ):
                    continue
                leaves.append(child)
        for child in leaves:
            name = f"{child.className()} '{_label(child)}'"
            left = child.mapTo(panel, qt.QPoint(0, 0)).x()
            if left < 0 or left + child.width > panel.width:
                problems.append(
                    f"{name} leaves the panel: {left}..{left + child.width} of {panel.width}"
                )
            if child.inherits("QPushButton") or child.inherits("QCheckBox"):
                extra = 28 if child.inherits("QCheckBox") else 12
                needed = _text_width(child, child.text) + extra
                if needed > child.width:
                    problems.append(f"{name} is cut off: needs {needed} px, has {child.width} px")
            elif child.inherits("QLabel") and not child.wordWrap and child.pixmap is None:
                needed = _text_width(child, child.text)
                if needed > child.width + 1:
                    problems.append(f"{name} is cut off: needs {needed} px, has {child.width} px")
            elif child.inherits("QLabel") and child.wordWrap:
                needed = wrapped_height(child)
                if needed > child.height + 1:
                    problems.append(
                        f"{name} is cut off: needs {needed} px high, has {child.height} px"
                    )
                elif child.height > needed + 1:
                    problems.append(
                        f"{name} leaves a gap: needs {needed} px high, has {child.height} px"
                    )
                metrics = child.fontMetrics()
                widest = max(
                    (metrics.horizontalAdvance(word) for word in child.text.split()), default=0
                )
                if widest > child.width + 1:
                    problems.append(f"{name} has a word of {widest} px in {child.width} px")
        for index, first in enumerate(leaves):
            for second in leaves[index + 1 :]:
                a = qt.QRect(first.mapTo(panel, qt.QPoint(0, 0)), first.size)
                b = qt.QRect(second.mapTo(panel, qt.QPoint(0, 0)), second.size)
                if a.intersects(b):
                    problems.append(f"'{_label(first)}' overlaps '{_label(second)}'")
    return problems


def _ancestors(child: Any, root: Any) -> list[Any]:
    found = []
    parent = child.parentWidget()
    while parent is not None and parent is not root:
        found.append(parent)
        parent = parent.parentWidget()
    return found


def _label(child: Any) -> str:
    for name in ("text", "placeholderText", "currentText"):
        value = getattr(child, name, None)
        if isinstance(value, str) and value:
            return value.split("\n")[0][:40]
    return str(child.objectName)


def visible_texts(root: Any) -> list[str]:
    """The texts of every visible label, button and check box under ``root``."""
    texts = []
    for class_name in ("QLabel", "QPushButton", "QCheckBox"):
        for child in root.findChildren(class_name):
            if child.isVisibleTo(root) and isinstance(child.text, str) and child.text:
                texts.append(child.text)
    return texts


def application_errors() -> list[str]:
    """What Slicer's own error log holds at the level of a warning or worse.

    The application collects there what its libraries and its Python console report, so
    an empty list means that the session ran without anything being reported as wrong.
    """
    model = slicer.app.errorLogModel()
    level, origin, text = 2, 3, 4  # the columns of ctkErrorLogModel after time and thread
    found: list[str] = []

    def read(parent: Any) -> None:
        # Entries of one origin that follow each other are grouped under the first.
        for row in range(model.rowCount(parent)):
            cells = [str(model.data(model.index(row, column, parent))) for column in range(5)]
            if cells[level].lower() in ("warning", "error", "critical", "fatal"):
                found.append(f"{cells[level]} {cells[origin]}: {cells[text]}")
            read(model.index(row, 0, parent))

    read(qt.QModelIndex())
    return found


def error_message(widget: Any, section: str, key: str) -> str:
    """The message of a section's error box; empty when it shows none."""
    return str(widget.sections[section].errors[key].message)


def tick_gaps(widget: Any, seconds: float) -> dict[str, float]:
    """Run the event loop for ``seconds`` and measure how evenly the module's timer ran.

    Returns the number of ticks and the longest time between two passes of a 10 ms timer
    on the main thread, in seconds. A blocked interface shows as a long gap.
    """
    stamps: list[float] = []
    timer = qt.QTimer()
    timer.setInterval(10)
    timer.connect("timeout()", lambda: stamps.append(time.monotonic()))
    before = widget.logic.ticks
    timer.start()
    harness.process_events(seconds)
    timer.stop()
    gaps = [later - earlier for earlier, later in itertools.pairwise(stamps)]
    return {
        "ticks": widget.logic.ticks - before,
        "passes": len(stamps),
        "longest_gap_s": max(gaps, default=seconds),
    }
