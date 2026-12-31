"""One session through the panel against the service with its own job handlers.

Import the phantom image, mark fiducials with the mouse beside their markers and let the
service refine them, place a target, register, store the navigation setup, track with the
simulated camera, ask for a plan and a stop without a robot stack, stop tracking and
render a report.

Arguments: the output directory and a JSON file that names the image file and where to
click (positions in millimetres, RAS, in the image).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import module_driver as driver
import slicer_harness as harness

out = Path(sys.argv[1])
plan = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
result: dict = {"layout": {}}
widget = driver.open_module()
harness.set_panel_width(int(plan["panel_width"]))
driver.wait_connected(widget)
result["view_before"] = driver.view_record()
state = driver.state(widget)
controller, adapter = widget.logic.controller, widget.logic.adapter
sections = widget.sections
strip = widget.strip


def words() -> dict[str, str]:
    return {key: cell.word for key, cell in strip.cells.items()}


def wait_until_tracking_is_shown() -> None:
    """Wait for a moment in which the panel shows current tracking and a valid chain.

    Without graphics hardware one redraw can take longer than the age limit of tracking, and
    the panel then rightly shows "stale" until the next update. What is read directly after
    this call belongs to a moment in which tracking was shown as current.
    """
    harness.wait_until(
        lambda: (
            words()["tracking"] == "current"
            and all(row[3] == "valid" for row in driver.table_texts(track.chain))
        ),
        30,
        "current tracking to be shown",
    )


def wait_idle() -> None:
    """Wait until every request of an action has been answered and applied."""
    harness.process_events(0.4)
    harness.wait_until(
        lambda: (
            not state.busy and not controller._in_flight and not any(controller._pending.values())
        ),
        30,
        "the pending requests to be answered",
    )
    harness.process_events(0.3)


def press(button, what: str) -> None:
    harness.check(button.enabled, f"{what}: {button.property('reason')}")
    button.click()


# 1. A project, then the image through the Import section.
project = sections["Project"]
project.name.setText("Phantom session")
harness.process_events(0.5)
press(project.create, "Create project")
harness.wait_until(lambda: state.project is not None, 20, "the project to open")
harness.wait_until(lambda: state.stream_phase == "open", 20, "the event stream")
driver.expand(widget, "Import")
importing = sections["Import"]
result["import_state_before"] = importing.note.text
importing.path.setText(plan["image"])
harness.process_events(0.5)
press(importing.import_button, "Import image")
harness.wait_until(lambda: state.shown_volume_ids, 120, "the imported image to be shown")
wait_idle()
harness.wait_for_render()
result["volumes_table"] = driver.table_texts(importing.volumes)
result["volume_id"] = state.shown_volume_ids[0]
result["layout"]["import_light"] = driver.layout_record(widget)
harness.screenshot_window(out / "workflow_imported.png")

# 2. Fiducials: choose the landmark, click beside the marker, the service refines the click.
driver.expand(widget, "Register")
register = sections["Register"]
result["refine_checked"] = bool(register.refine.checked)
clicks = []
for index, fiducial in enumerate(plan["fiducials"]):
    driver.choose(register.landmark, fiducial["id"])
    harness.process_events(0.3)
    press(register.place_fiducial, "Place fiducial")
    harness.process_events(0.3)
    clicks.append(driver.click_near("Red", fiducial["ras_mm"], tuple(fiducial["miss_mm"])))
    harness.wait_until(
        lambda wanted=index + 1: len(state.fiducials) == wanted, 30, f"pair {fiducial['id']}"
    )
    wait_idle()
result["clicks"] = clicks
by_design = {pair["phantom_fiducial_id"]: pair["id"] for pair in state.fiducials}
for fiducial_id in plan["evaluation"]:
    controller.select_fiducial(by_design[fiducial_id])
    harness.process_events(0.7)
    driver.choose(register.use, "evaluation")
    wait_idle()

# 3. A navigation target, placed before registering.
press(register.place_target, "Place target")
harness.process_events(0.3)
driver.click_near("Red", plan["target_ras_mm"])
harness.wait_until(lambda: len(state.targets) == 1, 30, "the target")
wait_idle()
result["selected_target"] = state.selected_target_id
result["register_disabled_reason"] = (
    "" if register.register_points.enabled else register.register_points.property("reason")
)

# 4. Register and read the result where the user reads it.
press(register.register_points, "Register fiducials")
harness.wait_until(lambda: words()["registration"] == "valid", 120, "a valid registration")
wait_idle()
harness.wait_until(
    lambda: adapter.item("model:Fiducial residuals") is not None, 20, "the residual display"
)
result["words_registered"] = words()
result["registration_word"] = register.registration.word
result["registration_facts"] = register.registration_facts.text
result["registration_matrix"] = register.matrix.text
result["fiducial_table"] = driver.table_texts(register.fiducials)
result["residual_points"] = (
    adapter.item("model:Fiducial residuals").GetPolyData().GetNumberOfPoints()
)
result["layout"]["registered_light"] = driver.layout_record(widget)
harness.screenshot_window(out / "workflow_registered.png")

# 5. Track: the setup, the simulated camera, the frame chain, the camera image, the workcell.
driver.expand(widget, "Track")
track = sections["Track"]
harness.wait_until(lambda: state.setup is not None, 20, "the navigation setup to be read")
harness.process_events(0.6)
result["track_state_before"] = track.note.text
result["simulation_visible_before"] = bool(track.simulation_box.visible)
press(track.start, "Start tracking")
harness.wait_until(lambda: words()["tracking"] == "current", 60, "current tracking")
harness.wait_until(lambda: (state.navigation or {}).get("valid"), 30, "valid navigation")
harness.wait_until(lambda: adapter.item("model:cell:phantom_body") is not None, 60, "the workcell")
harness.wait_until(lambda: adapter.item("model:Pointer ray") is not None, 30, "the pointer ray")
harness.wait_until(lambda: track.camera.visible, 30, "the camera image")
harness.process_events(1.0)
harness.wait_for_render()
wait_until_tracking_is_shown()
result["words_tracking"] = words()
result["chain_table"] = driver.table_texts(track.chain)
result["tracking_readouts"] = track.readouts.texts()
result["camera_size"] = [track.camera.pixmap.width(), track.camera.pixmap.height()]
result["camera_width_available"] = track.camera.width
result["alignment_note_tracking"] = track.alignment.text
result["frames_mm"] = {
    name: driver.world_matrix_mm(adapter.item(f"transform:{name}"))
    for name in ("base_link", "phantom", "camera")
}
result["workcell_models"] = sorted(key for key in adapter._items if key.startswith("model:cell:"))
phantom_bounds = [0.0] * 6
adapter.item("model:cell:phantom_body").GetRASBounds(phantom_bounds)
result["phantom_bounds_mm"] = phantom_bounds
ray = adapter.item("model:Pointer ray")
result["ray_color"] = list(ray.GetDisplayNode().GetColor())
ray_bounds = [0.0] * 6
ray.GetRASBounds(ray_bounds)
result["ray_bounds_mm"] = ray_bounds
result["target_world_mm"] = adapter.point_position_world_mm(f"target:{state.selected_target_id}")
track.simulation_box.set_open(True)
harness.process_events(0.6)
result["layout"]["tracking_light"] = driver.layout_record(widget)
harness.screenshot_window(out / "workflow_tracking_light.png")
harness.screenshot_3d(out / "workflow_tracking_3d.png")
result["scene_in_view"] = {
    key: driver.position_in_view(adapter.item(key))
    for key in ("model:cell:phantom_body", "model:Pointer ray")
}

# The camera is the user's: once turned by hand it stays, until the button is pressed.
camera_node = driver.view_camera()
camera_node.GetCamera().Azimuth(25.0)
camera_node.GetCamera().Dolly(0.7)
turned = driver.camera_record()
harness.process_events(2.0)
result["camera_turned"] = turned
result["camera_turned_after"] = driver.camera_record()
press(track.frame, "Frame scene in 3D")
harness.process_events(0.3)
result["camera_framed_again"] = driver.camera_record()
result["framed_scene_in_view"] = {
    key: driver.position_in_view(adapter.item(key))
    for key in ("model:cell:phantom_body", "model:Pointer ray")
}
tool = adapter.item("model:cell:pointer_tool")
result["tool_shown_without_robot"] = bool(tool.GetDisplayNode().GetVisibility())

# 5b. The simulated camera: cover the markers, uncover them, move the phantom.
press(track.cover, "Cover markers")
harness.wait_until(lambda: words()["tracking"] != "current", 30, "tracking to lose the markers")
harness.wait_until(lambda: track.alignment.text != "", 30, "the alignment note")
harness.process_events(0.6)
result["words_covered"] = words()
result["cover_button_covered"] = track.cover.text
result["chain_covered"] = driver.table_texts(track.chain)
result["alignment_note_covered"] = track.alignment.text
harness.screenshot_window(out / "workflow_markers_covered.png")
press(track.cover, "Uncover markers")
harness.wait_until(lambda: words()["tracking"] == "current", 30, "tracking to recover")
harness.wait_until(lambda: (state.navigation or {}).get("valid"), 30, "valid navigation again")
harness.process_events(0.6)
phantom_node = adapter.item("transform:phantom")
before_move = driver.parent_matrix_mm(phantom_node)
for spin, value in zip(track.shift_mm, plan["shift_mm"], strict=True):
    spin.setValue(value)
press(track.move, "Move phantom")
harness.wait_until(
    lambda: abs(driver.parent_matrix_mm(phantom_node)[0][3] - before_move[0][3]) > 10.0,
    30,
    "the phantom to move",
)
harness.process_events(2.0)
harness.wait_until(lambda: (state.navigation or {}).get("valid"), 30, "valid navigation moved")
harness.process_events(0.6)
result["phantom_in_base_before_mm"] = before_move
result["phantom_in_base_after_mm"] = driver.parent_matrix_mm(phantom_node)
result["phantom_in_image_after_mm"] = driver.world_matrix_mm(phantom_node)
wait_until_tracking_is_shown()
result["words_after_move"] = words()

# 6. Plan and Execute without a robot stack: refused, with the reason and what to do.
driver.expand(widget, "Plan", "Execute")
planning, execute = sections["Plan"], sections["Execute"]
harness.process_events(0.6)
result["plan_target_text"] = planning.target.text
result["plan_base_readout"] = planning.base.values()
result["plan_standoff"] = planning.standoff.text
# A standoff and a direction entered by the user: taken over, and refused in place.
result["standoff_limit_mm"] = planning.standoff_mm.maximum
planning.standoff_mm.setValue(72.5)
driver.choose(planning.direction, "user")
for spin, value in zip(planning.direction_xyz, plan["direction"], strict=True):
    spin.setValue(value)
harness.wait_until(lambda: "72.50 mm" in planning.standoff.text, 30, "the entered standoff")
harness.wait_until(lambda: "entered" in planning.standoff.text, 30, "the entered direction")
harness.process_events(0.6)
result["plan_standoff_entered"] = planning.standoff.text
result["approach_entered"] = {
    "standoff_m": state.navigation["approach"]["standoff_m"],
    "direction_phantom": state.navigation["approach"]["approach_direction_phantom"],
}
result["layout"]["approach_entered_light"] = driver.layout_record(widget)
harness.screenshot_window(out / "workflow_approach_entered.png")
driver.choose(planning.direction, "default")
planning.standoff_mm.setValue(50.0)
harness.wait_until(lambda: "50.00 mm" in planning.standoff.text, 30, "the first standoff again")
harness.wait_until(lambda: "entered" not in planning.standoff.text, 30, "the default direction")
press(planning.plan, "Plan approach")
harness.wait_until(
    lambda: driver.error_message(widget, "Plan", "plan") != "", 30, "the plan request's answer"
)
result["plan_error"] = {
    "message": planning.errors["plan"].message,
    "action": planning.errors["plan"].action,
    "support": planning.errors["plan"].support,
}
result["plan_word"] = planning.status.word
result["robot_label"] = execute.backend.text
result["robot_word"] = execute.status.word
result["robot_detail"] = execute.reasons.text
result["execute_enabled"] = bool(execute.execute.enabled)
result["execute_reason"] = execute.execute.property("reason")
press(execute.stop, "Stop robot")
harness.wait_until(
    lambda: driver.error_message(widget, "Execute", "execute") != "", 30, "the stop's answer"
)
result["stop_error"] = execute.errors["execute"].message
harness.process_events(0.5)
result["layout"]["plan_execute_light"] = driver.layout_record(widget)
harness.screenshot_window(out / "workflow_plan_execute_light.png")

# 7. The same content in the dark theme and at the narrow width.
driver.expand(widget, "Track", "Plan", "Execute")
driver.set_theme(True)
harness.process_events(0.6)
track.chain.selectRow(1)
harness.process_events(0.6)
result["chain_row_written_out"] = track.chain_detail.text
result["chain_row_matrix"] = track.chain_matrix.text
result["layout"]["live_dark"] = driver.layout_record(widget)
harness.screenshot_window(out / "workflow_live_dark.png")
harness.set_panel_width(300)
harness.process_events(0.8)
result["layout"]["live_dark_narrow"] = driver.layout_record(widget)
harness.screenshot_window(out / "workflow_live_dark_narrow.png")
driver.set_theme(False)
harness.process_events(0.8)
result["layout"]["live_light_narrow"] = driver.layout_record(widget)
harness.screenshot_window(out / "workflow_live_light_narrow.png")
harness.set_panel_width(int(plan["panel_width"]))
harness.process_events(0.5)

# 8. Stop tracking: the alignment ends and the panel says so.
driver.expand(widget, "Track")
press(track.stop, "Stop tracking")
harness.wait_until(lambda: words()["tracking"] == "stopped", 30, "tracking to stop")
harness.wait_until(
    lambda: (
        not (state.navigation or {}).get("chain_complete", True)
        or not (state.navigation or {}).get("valid", True)
    ),
    30,
    "navigation to notice",
)
harness.wait_until(lambda: track.alignment.text != "", 30, "the alignment note")
harness.process_events(0.5)
result["words_stopped"] = words()
result["alignment_note_stopped"] = track.alignment.text
result["camera_visible_stopped"] = bool(track.camera.visible)
result["base_link_stopped_mm"] = driver.world_matrix_mm(adapter.item("transform:base_link"))
harness.screenshot_window(out / "workflow_tracking_stopped.png")

# 9. Results: the comparison, a report, the jobs.
driver.expand(widget, "Results")
results = sections["Results"]
harness.process_events(0.6)
result["comparison_table"] = driver.table_texts(results.comparison)
press(results.generate, "Generate report")
harness.wait_until(lambda: results.reports.rowCount == 1, 120, "the report in the table")
wait_idle()
harness.wait_until(
    lambda: driver.table_texts(results.reports)[0][2] != "", 20, "the report's state"
)
result["reports_table"] = driver.table_texts(results.reports)
result["jobs_table"] = driver.table_texts(results.jobs)
result["export_enabled"] = bool(results.export.enabled)
result["layout"]["results_light"] = driver.layout_record(widget)
harness.screenshot_window(out / "workflow_results_light.png")
driver.set_theme(True)
harness.process_events(0.6)
result["layout"]["results_dark"] = driver.layout_record(widget)
harness.screenshot_window(out / "workflow_results_dark.png")
driver.set_theme(False)

result["project_id"] = state.project_id
result["application_errors"] = driver.application_errors()
result["view_with_module"] = driver.view_record()
result["shutdown"] = widget.logic.shutdown()
result["view_after"] = driver.view_record()
harness.write_result(out / "result.json", result)
harness.finish(0)
