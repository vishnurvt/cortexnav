"""Open the module, read its empty states, check the layout in both themes at two panel
widths, and create a project through its own controls.

Arguments: the output directory.
"""

from __future__ import annotations

import sys
from pathlib import Path

import module_driver as driver
import slicer_harness as harness

import slicer

out = Path(sys.argv[1])
result: dict = {}

module = slicer.modules.mrirobotworkbench
result["title"] = module.title
result["categories"] = list(module.categories)
default_width = slicer.util.mainWindow().findChild("QDockWidget", "PanelDockWidget").width
widget = driver.open_module()
result["default_panel_width"] = default_width
driver.wait_connected(widget)
harness.process_events(0.7)

# The strip is the first thing in the panel and stays put when the sections scroll.
result["strip_words"] = {key: cell.word for key, cell in widget.strip.cells.items()}
result["connection_word"] = widget.strip.connection.word
result["reconnect_visible"] = widget.strip.reconnect.isVisibleTo(widget.parent)
result["section_order"] = list(widget.sections)

# Every section says what to do first.
driver.expand(widget, *widget.sections)
result["empty_states"] = {title: section.note.text for title, section in widget.sections.items()}
result["robot_label"] = widget.sections["Execute"].backend.text
top_before = widget.strip.mapToGlobal(driver.qt.QPoint(0, 0)).y()
bar = widget.scroll.verticalScrollBar()
bar.setValue(bar.maximum)
harness.process_events(0.3)
result["strip_moved_px"] = widget.strip.mapToGlobal(driver.qt.QPoint(0, 0)).y() - top_before
result["scroll_range"] = bar.maximum
bar.setValue(0)

# Layout at the default width and at a narrow one, in both themes.
result["layout"] = {}
for theme, dark in (("light", False), ("dark", True)):
    driver.set_theme(dark)
    for label, width in (("default", default_width), ("narrow", 300)):
        harness.set_panel_width(width)
        harness.process_events(0.5)
        actual = widget.parent.width
        for name, titles in (
            ("start", ("Project",)),
            ("all", tuple(widget.sections)),
        ):
            driver.expand(widget, *titles)
            problems = driver.layout_problems(widget)
            shot = out / f"empty_{theme}_{label}_{name}.png"
            harness.screenshot_window(shot)
            result["layout"][f"{theme}_{label}_{name}"] = {
                "panel_width": actual,
                "problems": problems,
                "horizontal_scroll": widget.scroll.horizontalScrollBar().maximum,
            }
driver.set_theme(False)
harness.set_panel_width(default_width)

# Create a project with the section's own controls.
driver.expand(widget, "Project")
project = widget.sections["Project"]
result["create_disabled_reason"] = (
    "" if project.create.enabled else project.create.property("reason")
)
project.name.setText("Bench study")
harness.process_events(0.7)
harness.check(project.create.enabled, f"Create project: {project.create.property('reason')}")
project.create.click()
harness.wait_until(lambda: driver.state(widget).project is not None, 20, "the project to open")
harness.wait_until(lambda: driver.state(widget).stream_phase == "open", 20, "the event stream")
harness.process_events(0.7)
result["project_id"] = driver.state(widget).project_id
result["project_facts"] = {key: label.text for key, label in project.fact_labels.items()}
result["strip_words_with_project"] = {key: cell.word for key, cell in widget.strip.cells.items()}
result["connection_with_project"] = widget.strip.connection.word
driver.expand(widget, *widget.sections)
result["states_with_project"] = {
    title: section.note.text for title, section in widget.sections.items()
}
result["layout"]["project_default"] = {
    "panel_width": widget.parent.width,
    "problems": driver.layout_problems(widget),
    "horizontal_scroll": widget.scroll.horizontalScrollBar().maximum,
}
driver.expand(widget, "Project")
harness.screenshot_window(out / "project_created_light_default.png")

result["application_errors"] = driver.application_errors()
ended = widget.logic.shutdown()
result["shutdown"] = ended
harness.write_result(out / "result.json", result)
harness.finish(0)
