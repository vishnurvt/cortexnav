"""Point the module at a server that accepts and never answers, then at a closed port,
then at the real service.

Arguments: the output directory, the address of the real service, and an address on which
nothing listens. The module starts with the address of the silent server.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import module_driver as driver
import slicer_harness as harness
from MRIRobotWorkbenchLib import view_model as vm
from MRIRobotWorkbenchLib.clock import monotonic_ns

out, service_url, closed_url = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
result: dict = {}
started = time.monotonic()
widget = driver.open_module()
state = driver.state(widget)
project = widget.sections["Project"]


def connection() -> dict:
    view = vm.connection_view(state, monotonic_ns())
    return {
        "phase": state.phase,
        "strip": widget.strip.connection.word,
        "message": view.detail,
        "action": view.action,
        "code": view.code,
        "reconnect_visible": widget.strip.reconnect.isVisibleTo(widget.parent),
        "reconnect_enabled": widget.strip.reconnect.enabled,
        "words": {key: cell.word for key, cell in widget.strip.cells.items()},
    }


# 1. The server never answers. The interface keeps running while the request waits.
result["silent_while_waiting"] = driver.tick_gaps(widget, 1.5)
result["silent_first_phase"] = state.phase
project.name.setText("Typed while waiting")
driver.expand(widget, "Project", "Import")
result["typed_while_waiting"] = project.name.text
harness.wait_until(lambda: state.phase == "unreachable", 20, "the request to time out")
result["silent_seconds_to_report"] = time.monotonic() - started
harness.process_events(0.7)
result["silent"] = connection()
result["silent_note"] = project.note.text
result["silent_create_reason"] = project.create.property("reason")
result["silent_alive"] = driver.tick_gaps(widget, 4.0)
driver.expand(widget, "Project")
harness.screenshot_window(out / "unresponsive_light.png")
driver.set_theme(True)
harness.screenshot_window(out / "unresponsive_dark.png")
result["layout_unresponsive"] = driver.layout_problems(widget)
driver.set_theme(False)

# 2. A closed port: refused at once, and said so.
project.address.setText(closed_url)
began = time.monotonic()
project.connect_button.click()
harness.wait_until(
    lambda: (
        state.connection_error is not None and state.connection_error.code == "SERVICE_UNREACHABLE"
    ),
    10,
    "the refused connection to be reported",
)
result["closed_seconds_to_report"] = time.monotonic() - began
harness.process_events(0.7)
result["closed"] = connection()
result["closed_alive"] = driver.tick_gaps(widget, 2.0)

# 3. An address that is not on this machine is refused before any request.
project.address.setText("http://192.0.2.10:8765")
project.connect_button.click()
harness.process_events(0.7)
result["foreign_error"] = driver.error_message(widget, "Project", "project")
result["foreign_action"] = project.errors["project"].action

# 4. Recovery: the real address and the strip's Reconnect.
project.address.setText(service_url)
widget.strip.reconnect.click()
harness.wait_until(lambda: state.connected, 20, "the module to connect to the real service")
harness.process_events(0.7)
result["recovered"] = connection()
result["recovered_error"] = driver.error_message(widget, "Project", "project")
project.name.setText("After recovery")
harness.process_events(0.7)
project.create.click()
harness.wait_until(lambda: state.project is not None, 20, "a project to be created")
result["project_id"] = state.project_id

result["application_errors"] = driver.application_errors()
result["shutdown"] = widget.logic.shutdown()
harness.write_result(out / "result.json", result)
harness.finish(0)
