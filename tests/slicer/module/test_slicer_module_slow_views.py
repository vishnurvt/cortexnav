"""The panel stays usable while the views draw slowly and tracked poses arrive fast."""

from __future__ import annotations

from typing import Any

import pytest

pytestmark = pytest.mark.slicer

HOLD_S = 0.4
"""How long every draw of the 3D view is held up, seconds."""


@pytest.mark.timeout(240)
def test_a_click_and_a_time_limit_work_while_the_views_are_slow(
    run_module: Any, module_service: Any, phantom_project: str
) -> None:
    run, result, _out = run_module(
        "module_slow_views.py", module_service.url, phantom_project, str(HOLD_S), timeout_s=180
    )
    assert run.status == 0, run.output + run.log[-4000:]
    # A click may wait for one update and the draws that belong to it, not for the events.
    assert result["stop_enabled"] is True
    assert result["click_handled_after_s"] < 3.0
    assert 2.0 <= result["wait_of_2_s_ended_after_s"] < 5.0
    assert result["events_sent"] > 1000
    assert result["draws"] >= 3
    # Updates follow what the views can draw, and nothing piles up.
    assert result["updates"] <= result["draws"] + 1
    assert result["updates"] < result["events_sent"] / 50
    assert result["events_waiting"] <= 20
    assert result["shutdown"] == {"stream_ended": True, "workers_ended": True}
