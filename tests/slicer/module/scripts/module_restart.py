"""Keep the module open while the service is stopped and started again.

Arguments: the output directory and the id of a project the service knows.
"""

from __future__ import annotations

import sys
from pathlib import Path

import module_driver as driver
import slicer_harness as harness
from MRIRobotWorkbenchLib import view_model as vm
from MRIRobotWorkbenchLib.clock import monotonic_ns

out, project_id = Path(sys.argv[1]), sys.argv[2]
result: dict = {}
widget = driver.open_module()
driver.wait_connected(widget)
driver.open_project(widget, project_id)
state = driver.state(widget)
harness.process_events(0.7)


def strip() -> dict:
    return {
        "words": {key: cell.word for key, cell in widget.strip.cells.items()},
        "connection": widget.strip.connection.word,
        "reconnect_visible": widget.strip.reconnect.isVisibleTo(widget.parent),
    }


result["before"] = strip()

driver.request_step(out, "stop_service")
harness.wait_until(lambda: not state.connected, 20, "the module to notice the stopped service")
harness.process_events(0.7)
result["stopped"] = strip()
connection = vm.connection_view(state, monotonic_ns())
result["stopped_note"] = widget.sections["Project"].note.text
result["stopped_detail"] = {
    "message": connection.detail,
    "action": connection.action,
    "code": connection.code,
}
result["stopped_controls"] = {
    name: permission.reason
    for name, permission in vm.controls(state, monotonic_ns()).items()
    if name in ("create_project", "save_project", "place_target")
}
result["alive_while_stopped"] = driver.tick_gaps(widget, 3.0)
widget.strip.reconnect.click()  # the service is still down: the control answers, nothing hangs
result["alive_after_reconnect_click"] = driver.tick_gaps(widget, 2.0)
result["still_stopped"] = strip()["connection"]
harness.process_events(3.5)  # past the grace period of the event stream
result["stream_while_stopped"] = {"phase": state.stream_phase, "attempt": state.stream_attempt}
driver.expand(widget, "Project")
harness.screenshot_window(out / "service_stopped_light.png")
result["layout_stopped"] = driver.layout_problems(widget)

driver.request_step(out, "start_service")
harness.wait_until(lambda: state.connected, 30, "the module to reconnect by itself")
harness.wait_until(lambda: state.stream_phase == "open", 30, "the event stream to come back")
harness.process_events(0.7)
result["restarted"] = strip()

created = driver.request_step(out, "create_target_outside")
harness.wait_until(
    lambda: any(target["id"] == created["id"] for target in state.targets),
    20,
    "a target created after the restart to arrive over the event stream",
)
result["targets_after_restart"] = [target["label"] for target in state.targets]
result["log"] = [entry.text for entry in state.log]
harness.screenshot_window(out / "service_restarted_light.png")

result["application_errors"] = driver.application_errors()
result["shutdown"] = widget.logic.shutdown()
harness.write_result(out / "result.json", result)
harness.finish(0)
