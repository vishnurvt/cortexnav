"""Load the probe module, use its widget, and run its background HTTP readers.

Arguments: the output directory and the port of a running ``loopback_server``.
"""

from __future__ import annotations

import itertools
import os
import sys
import threading
import time
from pathlib import Path

import qt
import slicer_harness as harness

import slicer

out, port = Path(sys.argv[1]), int(sys.argv[2])
os.environ["CORTEXNAV_PROBE_CLEANUP_FILE"] = str(out / "cleanup.json")

harness.check(hasattr(slicer.modules, "cortexnavprobe"), "the probe module was not discovered")
widget = harness.select_module("CortexNavProbe")
harness.set_panel_width(520)

# Its controls respond, and the status area stays put when everything is open and scrolled down.
widget.count_button.click()
widget.count_button.click()
for section in widget.sections:
    section.collapsed = False
harness.process_events(0.2)


def status_top() -> int:
    return widget.status.mapToGlobal(qt.QPoint(0, 0)).y()


def outer_scroll_range() -> int:
    parent = widget.status.parentWidget()
    while parent is not None:
        if parent.inherits("QScrollArea"):
            return parent.verticalScrollBar().maximum
        parent = parent.parentWidget()
    raise AssertionError("the module panel has no scroll area")


top_before = status_top()
bar = widget.scroll.verticalScrollBar()
bar.setValue(bar.maximum)
harness.process_events(0.2)
top_after = status_top()
harness.screenshot_window(out / "module.png")
bar.setValue(0)

# Hiding Slicer's own panel furniture leaves the module more room.
height_with_furniture = widget.parent.height
slicer.util.setDataProbeVisible(False)
slicer.util.setApplicationLogoVisible(False)
slicer.util.setModuleHelpSectionVisible(False)
harness.process_events(0.2)
height_without_furniture = widget.parent.height
harness.screenshot_window(out / "module_compact.png")

# A slow request: how long does the main thread ever go without a timer tick?
ticks: list[float] = []
timer = qt.QTimer()
timer.setTimerType(qt.Qt.PreciseTimer)
timer.setInterval(5)
timer.connect("timeout()", lambda: ticks.append(time.monotonic()))
harness.process_events(0.2)
timer.start()
begin = time.monotonic()
widget.logic.request(port)
harness.wait_until(lambda: any(m[0] == "response" for m in widget.messages), 15, "the response")
request_s = time.monotonic() - begin
timer.stop()
gaps = [later - earlier for earlier, later in itertools.pairwise(ticks)]
translation = slicer.util.arrayFromTransformMatrix(widget.transform_node)[:3, 3].tolist()

# A stream that stays open. Slicer is closed while its thread is still blocked in a read.
widget.logic.stream(port)


def events() -> list[tuple[str, dict[str, float], float]]:
    return [message for message in widget.messages if message[0] == "event"]


harness.wait_until(lambda: len(events()) == 5, 15, "five streamed events")
harness.write_result(
    out / "probe.json",
    {
        "module_path": slicer.modules.cortexnavprobe.path,
        "selected_module": slicer.util.selectedModule(),
        "count": widget.count_label.text,
        "status_top_before_scroll": top_before,
        "status_top_after_scroll": top_after,
        "inner_scroll_range": bar.maximum,
        "outer_scroll_range": outer_scroll_range(),
        "panel_height_with_furniture": height_with_furniture,
        "panel_height_without_furniture": height_without_furniture,
        "request_s": request_s,
        "ticks": len(ticks),
        "largest_gap_ms": max(gaps) * 1000,
        "translation_mm": translation,
        "applied_on_main_thread": widget.message_threads == {threading.main_thread().ident},
        "read_off_main_thread": threading.main_thread().ident not in widget.logic.worker_threads,
        "event_numbers": [payload["number"] for _, payload, _ in events()],
        "event_delays_ms": [(at - payload["sent_at"]) * 1000 for _, payload, at in events()],
    },
)
harness.finish(0)
