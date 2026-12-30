"""Place, edit, exclude and delete targets and fiducials in the module, with the service
agreeing after every step, and provoke a stale edit.

Arguments: the output directory and the id of a project that holds the phantom volumes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import module_driver as driver
import slicer_harness as harness
import vtk

import slicer

out, project_id = Path(sys.argv[1]), sys.argv[2]
result: dict = {}
widget = driver.open_module()
driver.wait_connected(widget)
driver.open_project(widget, project_id)
state = driver.state(widget)
controller, adapter = widget.logic.controller, widget.logic.adapter
register = widget.sections["Register"]
driver.expand(widget, "Import")
result["place_disabled_before_showing"] = register.place_target.property("reason")
driver.show_volume(widget, "phantom_t1")
ijk_to_ras = vtk.vtkMatrix4x4()
adapter.volume_node("phantom_t1").GetIJKToRASMatrix(ijk_to_ras)
result["volume_node_ijk_to_ras"] = slicer.util.arrayFromVTKMatrix(ijk_to_ras).tolist()
result["volume_dimensions"] = list(adapter.volume_node("phantom_t1").GetImageData().GetDimensions())
driver.expand(widget, "Register")


def stored(path: str):
    return driver.request_step(out, path)


def target_ids() -> list[str]:
    return [target["id"] for target in state.targets]


def wait_idle() -> None:
    """Wait until every edit has been answered and applied."""
    harness.process_events(0.5)
    harness.wait_until(
        lambda: not controller._in_flight and not any(controller._pending.values()),
        20,
        "the pending edits to be answered",
    )
    harness.process_events(0.3)


# 1. Place a navigation target with a real mouse click.
harness.check(register.place_target.enabled, register.place_target.property("reason"))
register.place_target.click()
harness.process_events(0.3)
result["note_while_placing"] = register.note.text
clicked_mm = driver.click_in_slice("Red", 300, 220)
harness.wait_until(lambda: len(state.targets) == 1, 20, "the placed target to be stored")
wait_idle()
target_id = target_ids()[0]
result["clicked_mm"] = clicked_mm
result["target_after_place"] = stored("get_targets")
result["selected_after_place"] = state.selected_target_id
result["scene_after_place"] = adapter.point_position_world_mm(f"target:{target_id}")
result["detail_after_place"] = {
    "title": register.detail_title.text,
    "image_title": register.image_title.text,
    "image_mm": register.image_readout.values(),
    "voxel_title": register.voxel_title.text,
    "voxel": register.voxel_readout.values(),
    "phantom_visible": register.phantom_readout.isVisibleTo(widget.parent),
}
harness.screenshot_window(out / "markups_target_placed.png")

# 2. Move it in the scene, as a drag would.
targets_node = adapter.point_list("targets")
targets_node.SetNthControlPointPosition(0, 21.5, -47.25, 12.75)
harness.wait_until(lambda: state.target(target_id)["revision"] == 2, 20, "the move to be stored")
wait_idle()
result["target_after_move"] = stored("get_targets")

# 3. Rename it and make it an evaluation target through the panel.
register.label_edit.setText("Entry point")
register.label_edit.editingFinished()
harness.wait_until(lambda: state.target(target_id)["label"] == "Entry point", 20, "the rename")
for index in range(register.use.count):
    if register.use.itemData(index) == "evaluation":
        register.use.setCurrentIndex(index)
        register.use.activated(index)
harness.wait_until(lambda: state.target(target_id)["role"] == "evaluation", 20, "the role change")
wait_idle()
result["target_after_role"] = stored("get_targets")
result["evaluation_list_points"] = adapter.point_list(
    "evaluation_targets"
).GetNumberOfControlPoints()
result["navigation_list_points"] = targets_node.GetNumberOfControlPoints()

# 4. A second navigation target, placed with the mouse; then a stale edit of it.
register.place_target.click()
harness.process_events(0.3)
driver.click_in_slice("Red", 420, 300)
harness.wait_until(lambda: len(state.targets) == 2, 20, "the second target")
wait_idle()
second_id = next(item for item in target_ids() if item != target_id)
widget.logic._timer.stop()  # the module no longer hears what the service says
outside = stored("outside_edit")
controller.move_target(second_id, (0.011, 0.022, 0.033))
widget.logic._timer.start()
harness.wait_until(
    lambda: driver.error_message(widget, "Register", "points"), 20, "the conflict message"
)
wait_idle()
harness.wait_until(
    lambda: state.target(second_id)["revision"] == outside["revision"], 20, "the re-read state"
)
harness.process_events(0.7)
result["conflict_message"] = driver.error_message(widget, "Register", "points")
result["conflict_action"] = register.errors["points"].action
result["conflict_support"] = register.errors["points"].support
result["layout_with_error"] = driver.layout_problems(widget)
result["target_after_conflict"] = stored("get_targets")
result["scene_after_conflict"] = adapter.point_position_world_mm(f"target:{second_id}")
result["outside"] = outside
harness.screenshot_window(out / "markups_conflict.png")
register.errors["points"].dismiss()
harness.process_events(0.7)
result["conflict_dismissed"] = driver.error_message(widget, "Register", "points") == ""

# 5. Fiducials: explicit phantom coordinates, placed with the mouse.
for index in range(register.landmark.count):
    if register.landmark.itemData(index) == "Enter coordinates":
        register.landmark.setCurrentIndex(index)
harness.process_events(0.7)


def wait_for_fiducials(count: int) -> None:
    """Wait until the module knows ``count`` fiducial pairs."""
    harness.wait_until(lambda: len(state.fiducials) == count, 20, f"fiducial {count}")


phantom_points_mm = [(61.25, -12.5, 47.75), (-33.0, 40.25, 18.5), (5.5, -55.75, -20.25)]
clicks = [(250, 200), (380, 240), (330, 330)]

# With refinement on (the default), a click away from every marker stores nothing and the
# service's answer says why.
result["refine_default"] = bool(register.refine.checked)
register.place_fiducial.click()
harness.process_events(0.3)
driver.click_in_slice("Red", *clicks[0])
harness.wait_until(
    lambda: driver.error_message(widget, "Register", "points") != "", 20, "the refusal"
)
wait_idle()
result["refine_refusal"] = {
    "message": register.errors["points"].message,
    "action": register.errors["points"].action,
    "support": register.errors["points"].support,
}
result["pairs_after_refusal"] = len(state.fiducials)
register.errors["points"].dismiss()
register.refine.setChecked(False)
harness.process_events(0.5)

fiducial_clicks = []
for phantom_mm, (x, y) in zip(phantom_points_mm, clicks, strict=True):
    for spin, value in zip(register.phantom_xyz, phantom_mm, strict=True):
        spin.setValue(value)
    register.place_fiducial.click()
    harness.process_events(0.3)
    fiducial_clicks.append(driver.click_in_slice("Red", x, y))
    wait_for_fiducials(len(fiducial_clicks))
    wait_idle()
result["fiducial_clicks_mm"] = fiducial_clicks
result["fiducials_after_place"] = stored("get_fiducials")
harness.screenshot_window(out / "markups_fiducials.png")

# 6. Exclude one pair, keep one for evaluation only, through the panel.
pair_ids = [pair["id"] for pair in state.fiducials]


def choose_use(pair_id: str, use: str) -> None:
    controller.select_fiducial(pair_id)
    harness.process_events(0.7)
    for index in range(register.use.count):
        if register.use.itemData(index) == use:
            register.use.setCurrentIndex(index)
            register.use.activated(index)
    wait_idle()


choose_use(pair_ids[0], "excluded")
choose_use(pair_ids[1], "evaluation")
result["fiducials_after_use"] = stored("get_fiducials")
fiducials_node = adapter.point_list("fiducials")
result["fit_list"] = [
    {
        "key": fiducials_node.GetNthControlPointDescription(i),
        "flag": bool(fiducials_node.GetNthControlPointSelected(i)),
    }
    for i in range(fiducials_node.GetNumberOfControlPoints())
]
evaluation_node = adapter.point_list("evaluation_fiducials")
result["evaluation_list"] = [
    evaluation_node.GetNthControlPointDescription(i)
    for i in range(evaluation_node.GetNumberOfControlPoints())
]
result["list_colors"] = {
    name: {
        "flagged": list(adapter.point_list(name).GetDisplayNode().GetSelectedColor()),
        "unflagged": list(adapter.point_list(name).GetDisplayNode().GetColor()),
        "glyph": adapter.point_list(name).GetDisplayNode().GetGlyphTypeAsString(),
    }
    for name in ("targets", "evaluation_targets", "fiducials", "evaluation_fiducials")
}
result["detail_of_fiducial"] = {
    "title": register.detail_title.text,
    "phantom_mm": register.phantom_readout.values(),
    "phantom_title": register.phantom_title.text,
}
result["fiducial_table"] = [
    [register.fiducials.item(row, column).text() for column in range(3)]
    for row in range(register.fiducials.rowCount)
]
harness.screenshot_window(out / "markups_uses.png")
driver.set_theme(True)
harness.screenshot_window(out / "markups_uses_dark.png")
result["layout_with_points_dark"] = driver.layout_problems(widget)
harness.set_panel_width(300)
harness.process_events(0.5)
result["layout_with_points_narrow"] = driver.layout_problems(widget)
harness.screenshot_window(out / "markups_uses_dark_narrow.png")
driver.set_theme(False)
harness.process_events(0.5)
result["layout_with_points_light_narrow"] = driver.layout_problems(widget)
harness.screenshot_window(out / "markups_uses_light_narrow.png")

# 7. Delete: a fiducial in the scene (as the Markups module would), a target in the panel.
for index in range(fiducials_node.GetNumberOfControlPoints()):
    if fiducials_node.GetNthControlPointDescription(index) == f"fiducial:{pair_ids[2]}":
        fiducials_node.RemoveNthControlPoint(index)
        break
harness.wait_until(lambda: len(state.fiducials) == 2, 20, "the fiducial to be deleted")
controller.select_target(second_id)
harness.process_events(0.7)
register.delete.click()
harness.wait_until(lambda: len(state.targets) == 1, 20, "the target to be deleted")
wait_idle()
result["targets_after_delete"] = stored("get_targets")
result["fiducials_after_delete"] = stored("get_fiducials")
result["log_lines"] = [entry.text for entry in state.log]

result["application_errors"] = driver.application_errors()
result["shutdown"] = widget.logic.shutdown()
harness.write_result(out / "result.json", result)
harness.finish(0)
