"""The module when the service stops, restarts, never answers or is not there."""

from __future__ import annotations

from typing import Any

import pytest

pytestmark = pytest.mark.slicer

UNKNOWN = {
    "registration": "unavailable",
    "tracking": "unavailable",
    "robot": "unavailable",
    "plan": "unavailable",
}


def _alive(measured: dict[str, float], seconds: float) -> None:
    """The module's 20 ms timer kept running and the main thread never stalled."""
    assert measured["ticks"] >= seconds * 50 * 0.6, measured
    assert measured["longest_gap_s"] < 0.25, measured


def test_service_stopped_and_restarted_while_the_module_is_open(
    run_module: Any, module_service: Any, phantom_project: str
) -> None:
    service = module_service
    port = service.port

    def create_target_outside() -> Any:
        body = {
            "label": "After restart",
            "frame": "image_reference",
            "position_m": [0.012, -0.034, 0.056],
            "source_volume_id": "phantom_t1",
        }
        return service.call("POST", f"/projects/{phantom_project}/targets", body)["target"]

    run, result, _out = run_module(
        "module_restart.py",
        service.url,
        phantom_project,
        steps={
            "stop_service": service.stop,
            "start_service": lambda: service.start(port=port).url,
            "create_target_outside": create_target_outside,
        },
    )
    assert run.status == 0, run.output + run.log[-4000:]
    assert result["before"]["connection"] == "Service connected \u00b7 live updates on"
    assert result["before"]["reconnect_visible"] is False

    stopped = result["stopped"]
    assert stopped["connection"] == "Service unavailable"
    assert stopped["reconnect_visible"] is True
    assert stopped["words"] == UNKNOWN
    detail = result["stopped_detail"]
    assert detail["code"] == "SERVICE_UNREACHABLE"
    assert "connection refused" in detail["message"]
    assert "Reconnect" in detail["action"]
    assert result["stopped_note"] == f"{detail['message']} {detail['action']}"
    assert "Start the service" in result["stopped_note"]
    assert result["stopped_controls"] == {
        "create_project": "The service is not reachable.",
        "save_project": "The service is not reachable. Choose Reconnect.",
        "place_target": "The service is not reachable. Choose Reconnect.",
    }
    _alive(result["alive_while_stopped"], 3.0)
    _alive(result["alive_after_reconnect_click"], 2.0)
    assert result["still_stopped"] == "Service unavailable"
    assert result["stream_while_stopped"]["phase"] in ("waiting", "connecting")
    assert result["stream_while_stopped"]["attempt"] >= 2
    assert result["layout_stopped"] == []

    # It comes back by itself, with live updates, and missed nothing.
    restarted = result["restarted"]
    assert restarted["connection"] == "Service connected \u00b7 live updates on"
    assert restarted["reconnect_visible"] is False
    assert restarted["words"]["registration"] == "not registered"
    assert result["targets_after_restart"] == ["After restart"]
    assert any(line.startswith("Connected to ") for line in result["log"])
    assert result["application_errors"] == []
    assert result["shutdown"] == {"stream_ended": True, "workers_ended": True}


def test_an_unresponsive_server_and_a_closed_port_never_block_the_interface(
    run_module: Any, module_service: Any, silent_server: Any, service_process: Any
) -> None:
    closed_url = f"http://127.0.0.1:{service_process.closed_port()}"
    run, result, out = run_module(
        "module_unresponsive.py", silent_server.url, module_service.url, closed_url
    )
    assert run.status == 0, run.output + run.log[-4000:]
    assert silent_server.accepted >= 1

    # While the first request hangs, the interface runs and takes input.
    assert result["silent_first_phase"] == "connecting"
    _alive(result["silent_while_waiting"], 1.5)
    assert result["typed_while_waiting"] == "Typed while waiting"
    silent = result["silent"]
    assert silent["phase"] == "unreachable"
    assert silent["strip"] == "Service unavailable"
    assert silent["code"] == "SERVICE_NO_ANSWER"
    assert "no answer within 2 s" in silent["message"]
    assert silent["reconnect_visible"] is True
    assert silent["reconnect_enabled"] is True
    assert silent["words"] == UNKNOWN
    assert "sent no complete answer (no answer within 2 s)" in result["silent_note"]
    assert result["silent_note"].endswith("then choose Reconnect.")
    assert result["silent_create_reason"] == "The service is not reachable."
    _alive(result["silent_alive"], 4.0)
    assert result["layout_unresponsive"] == []

    closed = result["closed"]
    assert closed["code"] == "SERVICE_UNREACHABLE"
    assert "connection refused" in closed["message"]
    assert closed["reconnect_visible"] is True
    assert result["closed_seconds_to_report"] < 3.0
    _alive(result["closed_alive"], 2.0)

    assert "127.0.0.1" in result["foreign_error"]
    assert "http://127.0.0.1:8765" in result["foreign_action"]

    recovered = result["recovered"]
    assert recovered["strip"] == "Service connected"
    assert recovered["reconnect_visible"] is False
    assert recovered["words"]["robot"] == "not connected"
    assert result["recovered_error"] == ""
    stored = module_service.call("GET", f"/projects/{result['project_id']}")
    assert stored["name"] == "After recovery"
    assert result["application_errors"] == []
    assert result["shutdown"] == {"stream_ended": True, "workers_ended": True}
    for name in ("unresponsive_light", "unresponsive_dark"):
        assert (out / f"{name}.png").stat().st_size > 10_000
