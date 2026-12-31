"""Plan, execute, invalidate and stop from the panel, and lose the robot during a motion.

The service, the project with a target, live tracking and the robot stack exist already. The
script works with the panel's own controls; Execute and Stop are clicked with the mouse.
Whatever it records is what the panel shows.

Arguments: the output directory and the id of the project.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import module_driver as driver
import qt
import slicer_harness as harness

import slicer

out, project_id = Path(sys.argv[1]), sys.argv[2]
result: dict = {}
widget = driver.open_module(460)
driver.wait_connected(widget)
driver.open_project(widget, project_id)
state = driver.state(widget)
register, track = widget.sections["Register"], widget.sections["Track"]
planning, execute = widget.sections["Plan"], widget.sections["Execute"]
cells = widget.strip.cells
ENDED = ("stopped", "completed", "motion failed", "no longer valid", "outcome unknown")


def click(button, what: str) -> float:
    """Click a button with the mouse once it may be used; returns when, in seconds."""
    harness.wait_until(lambda: button.enabled, 40, f"{what} to be offered")
    pressed: list[float] = []
    button.connect("clicked()", lambda: pressed.append(time.monotonic()))
    place, before = None, ()
    while place != before:  # live content above the button may still move it
        before = place
        widget.scroll.ensureWidgetVisible(button)
        harness.process_events(0.15)
        middle = button.mapToGlobal(qt.QPoint(button.width // 2, button.height // 2))
        place = (middle.x(), middle.y())
    subprocess.run(
        ["xdotool", "mousemove", str(place[0]), str(place[1]), "click", "1"],
        check=True,
        env=slicer.util.startupEnvironment(),
    )
    harness.wait_until(lambda: pressed, 10, f"the click on {what}")
    return pressed[0]


def plan(speed_percent: float, standoff_mm: float) -> str:
    before = None if state.plan is None else state.plan.plan_id
    planning.speed.setValue(speed_percent)
    planning.standoff_mm.setValue(standoff_mm)
    harness.wait_until(
        lambda: f"{standoff_mm:.2f} mm" in planning.standoff.text, 30, "the standoff to be taken"
    )
    click(planning.plan, "Plan approach")
    harness.wait_until(
        lambda: state.plan is not None and state.plan.plan_id != before, 60, "the new plan"
    )
    harness.wait_until(lambda: cells["plan"].word == "ready", 60, "the plan to be ready")
    return state.plan.plan_id


def joints_shown() -> list[str]:
    """The numbers of the Execute section's readout, as they are on screen."""
    return [str(value.text) for _name, value, _unit in execute.readouts._rows]


def shown() -> dict:
    return {
        "plan": cells["plan"].word,
        "robot": cells["robot"].word,
        "record": execute.record.text,
        "readouts": joints_shown(),
        "notice": widget.strip.notice_text.text if widget.strip.notice.isVisible() else "",
        "execute_enabled": bool(execute.execute.enabled),
        "execute_reason": str(execute.execute.property("reason") or ""),
    }


def start_motion() -> list:
    before = joints_shown()
    click(execute.execute, "Execute plan")
    harness.wait_until(lambda: cells["robot"].word == "moving", 30, "the robot to move")
    harness.wait_until(lambda: joints_shown() != before, 10, "live joint values")
    return joints_shown()


driver.expand(widget, "Plan", "Execute")
register.targets.selectRow(0)
harness.wait_until(lambda: cells["tracking"].word == "current", 40, "current tracking")
harness.wait_until(lambda: state.display is not None, 60, "the workcell")

# A complete motion.
result["completed_plan"] = plan(30.0, 60.0)
result["moving_readouts"] = start_motion()
harness.wait_until(lambda: cells["plan"].word == "completed", 90, "the end of the motion")
harness.wait_until(lambda: "Motion took" in execute.record.text, 20, "the record of the motion")
harness.process_events(1.0)
result["completed"] = shown()
harness.screenshot_window(out / "robot_completed_light.png")

# The button frames the phantom, the approach and the robot's tool.
click(planning.frame, "Frame scene in 3D")
harness.process_events(0.5)
result["framed"] = {
    key: driver.position_in_view(widget.logic.adapter.item(key))
    for key in ("model:cell:phantom_body", "model:Pointer ray", "model:cell:pointer_tool")
}

# The phantom moves after planning: the plan is refused before anything is asked.
result["stale_plan"] = plan(5.0, 90.0)
driver.expand(widget, "Track", "Plan", "Execute")
track.simulation_box.set_open(True)
track.shift_mm[0].setValue(15.0)
click(track.move, "Move phantom")
harness.wait_until(lambda: cells["plan"].word == "no longer valid", 20, "the plan to end")
driver.expand(widget, "Plan", "Execute")
harness.process_events(1.0)
result["invalidated"] = shown()
harness.write_result(out / "stale.json", {"plan_id": result["stale_plan"]})
driver.request_step(out, "ask_for_the_stale_plan")
driver.set_theme(True)
harness.screenshot_window(out / "robot_invalidated_dark.png")
driver.set_theme(False)

# A motion stopped on its way.
result["stopped_plan"] = plan(2.0, 150.0)
start_motion()
harness.process_events(1.0)
clicked = click(execute.stop, "Stop robot")
harness.wait_until(lambda: cells["plan"].word in ENDED, 20, "the end of the stopped motion")
harness.check(cells["plan"].word == "stopped", f"the motion was not stopped: {shown()}")
result["stop_shown_after_s"] = time.monotonic() - clicked
harness.wait_until(lambda: "At rest" in execute.record.text, 20, "the record of the stop")
result["stopped"] = shown()

# The robot stack dies during a motion: nothing is claimed about how it ended.
result["lost_plan"] = plan(2.0, 60.0)
start_motion()
driver.request_step(out, "kill_robot")
lost = time.monotonic()
harness.wait_until(
    lambda: cells["robot"].word not in ("moving", "ready", "stopping"), 30, "the loss to show"
)
result["loss_shown_after_s"] = time.monotonic() - lost
harness.wait_until(lambda: cells["plan"].word == "outcome unknown", 30, "the outcome to be open")
harness.process_events(1.0)
result["lost"] = shown()

result["application_errors"] = driver.application_errors()
result["shutdown"] = widget.logic.shutdown()
harness.write_result(out / "result.json", result)
harness.finish(0)
