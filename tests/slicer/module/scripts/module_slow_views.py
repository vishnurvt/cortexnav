"""The panel while the views are slow and tracked poses arrive much faster than they draw.

Every draw of the 3D view is held up, and the newest tracking event of the real service is
repeated from a second thread as fast as a hundred cameras would send it. Then a button is
clicked with the mouse and a wait with a short limit is made.

Arguments: the output directory, the id of a project, and how long a draw is held up, in
seconds.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

import module_driver as driver
import qt
import slicer_harness as harness
import vtk

import slicer

out, project_id, hold_s = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3])
result: dict = {}
widget = driver.open_module()
driver.wait_connected(widget)
driver.open_project(widget, project_id)
state, controller = driver.state(widget), widget.logic.controller
driver.expand(widget, "Track", "Execute")
track, execute = widget.sections["Track"], widget.sections["Execute"]
harness.wait_until(lambda: track.start.enabled, 20, "Start tracking to be offered")

events: list = []
receive = controller.receive_event


def keep(project: str, event) -> None:
    if event.type == "tracking.sample":
        events[:] = [(project, event)]
    receive(project, event)


controller.receive_event = keep
track.start.click()
harness.wait_until(lambda: state.display is not None and events, 60, "tracked poses and geometry")
harness.process_events(1.0)

window = slicer.app.layoutManager().threeDWidget(0).threeDView().renderWindow()
draws: list[float] = []


def held_up(_caller, _event) -> None:
    time.sleep(hold_s)
    draws.append(time.monotonic())


window.AddObserver(vtk.vtkCommand.StartEvent, held_up)
sent = [0]
ended = threading.Event()


def repeat() -> None:
    while not ended.wait(0.002):
        receive(*events[0])
        sent[0] += 1


placed: list[float] = []
place = widget.logic.adapter.place_frames


def count_updates(*arguments) -> None:
    placed.append(time.monotonic())
    place(*arguments)


widget.logic.adapter.place_frames = count_updates
sender = threading.Thread(target=repeat, daemon=True)
sender.start()
harness.process_events(5.0)

# A click with the real mouse on the stop button, timed until its handler runs.
clicked: list[float] = []
execute.stop.connect("clicked()", lambda: clicked.append(time.monotonic()))
widget.scroll.ensureWidgetVisible(execute.stop)
harness.process_events(0.5)
middle = execute.stop.mapToGlobal(qt.QPoint(execute.stop.width // 2, execute.stop.height // 2))
result["stop_enabled"] = bool(execute.stop.enabled)
subprocess.run(
    ["xdotool", "mousemove", str(middle.x()), str(middle.y()), "click", "1"],
    check=True,
    env=slicer.util.startupEnvironment(),
)
pressed = time.monotonic()
harness.wait_until(lambda: clicked, 20, "the click to be handled")
result["click_handled_after_s"] = clicked[0] - pressed

# A wait whose condition never holds ends at its limit.
started = time.monotonic()
try:
    harness.wait_until(lambda: False, 2.0, "nothing")
except harness.HarnessTimeoutError:
    result["wait_of_2_s_ended_after_s"] = time.monotonic() - started
harness.process_events(3.0)
ended.set()
sender.join()
result["events_sent"] = sent[0]
result["draws"], result["updates"] = len(draws), len(placed)
result["events_waiting"] = controller.queue.pending()
result["tracking_word"] = widget.strip.cells["tracking"].word
result["shutdown"] = widget.logic.shutdown()
harness.write_result(out / "result.json", result)
harness.finish(0)
