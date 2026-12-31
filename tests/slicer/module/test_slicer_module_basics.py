"""The module in the real Slicer against the real service: loading, empty states, layout."""

from __future__ import annotations

from typing import Any

import pytest

pytestmark = pytest.mark.slicer


def test_module_loads_shows_its_states_and_creates_a_project(
    run_module: Any, module_service: Any
) -> None:
    run, result, out = run_module("module_basics.py", module_service.url)
    assert run.status == 0, run.output + run.log[-4000:]
    assert result["title"] == "CortexNav"
    assert result["section_order"] == [
        "Project",
        "Import",
        "Register",
        "Track",
        "Plan",
        "Execute",
        "Results",
    ]
    # The strip: service reachable, nothing else known without a project; no robot runs here.
    assert result["connection_word"] == "Service connected"
    assert result["reconnect_visible"] is False
    assert result["strip_words"] == {
        "registration": "no project",
        "tracking": "no project",
        "robot": "not connected",
        "plan": "no project",
    }
    assert result["strip_moved_px"] == 0
    assert result["scroll_range"] > 0
    assert result["robot_label"] == "Kinematic simulation (mock hardware)"
    # Every section has an empty state that says what to do first.
    empty = result["empty_states"]
    assert empty["Project"].startswith("No project is open. Create a project")
    for title in ("Import", "Register", "Track", "Plan", "Execute", "Results"):
        assert empty[title].startswith("Open or create a project first"), (title, empty[title])
    assert result["create_disabled_reason"] == "Enter a name for the project first."

    # Layout: nothing clipped, cut off or overlapping, and no horizontal scrolling.
    assert result["default_panel_width"] > 300
    for name, layout in result["layout"].items():
        assert layout["problems"] == [], (name, layout)
        assert layout["horizontal_scroll"] == 0, name
        if "_narrow_" in name:
            assert layout["panel_width"] < result["default_panel_width"], layout
    for theme in ("light", "dark"):
        for width in ("default", "narrow"):
            for view in ("start", "all"):
                assert (out / f"empty_{theme}_{width}_{view}.png").stat().st_size > 10_000

    # The project exists in the service exactly as the module shows it.
    project_id = result["project_id"]
    stored = module_service.call("GET", f"/projects/{project_id}")
    assert stored["name"] == "Bench study"
    assert result["project_facts"]["Name"] == "Bench study"
    assert result["project_facts"]["Identifier"] == project_id
    assert result["project_facts"]["Directory"] == stored["path"]
    assert result["project_facts"]["Contents"] == "Nothing stored yet"
    assert result["strip_words_with_project"]["registration"] == "not registered"
    assert result["strip_words_with_project"]["plan"] == "none yet"
    assert result["connection_with_project"] == "Service connected \u00b7 live updates on"
    states = result["states_with_project"]
    # The service of this test runs no import handler; the module says so from what the
    # service reports about itself, not from anything built into the module.
    assert states["Import"] == (
        "The installed service (version 0.1.0) does not offer volume import yet: it has no "
        "handler for the job kind volume_import."
    )
    assert states["Track"].startswith("Tracking has not been started in this project")
    assert states["Plan"].startswith("Select a navigation target")
    assert states["Register"] == "Import a volume first: a point is marked in an image."
    assert result["application_errors"] == []
    assert result["shutdown"] == {"stream_ended": True, "workers_ended": True}
