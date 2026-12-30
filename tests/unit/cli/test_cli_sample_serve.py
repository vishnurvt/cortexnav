"""``cortexnav fetch-sample`` without a network, and ``cortexnav serve`` as a real process."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from mri_robot_core.clock import monotonic_ns, ns_to_s
from mri_robot_core.sample_data import sample_sources

ENTRY_POINT = Path(sys.executable).parent / "cortexnav"


def test_offline_with_an_empty_cache_fails_with_the_structured_error(
    tmp_path: Path, cli: Callable[..., Any]
) -> None:
    outcome = cli("fetch-sample", "--offline", "--cache-dir", str(tmp_path / "samples"))
    assert outcome.code == 1
    assert outcome.stdout == ""
    first, second = outcome.stderr.splitlines()
    assert first.startswith("error: [SAMPLE_UNAVAILABLE]")
    assert "sample:MRHead" in first
    assert second.startswith("action: ")
    assert list((tmp_path / "samples").rglob("*.nrrd")) == []


def test_offline_failure_in_json(tmp_path: Path, cli: Callable[..., Any]) -> None:
    outcome = cli("fetch-sample", "--offline", "--cache-dir", str(tmp_path), "--json")
    assert outcome.code == 1
    error = outcome.json()["error"]
    assert error["code"] == "SAMPLE_UNAVAILABLE"
    assert error["recoverable"] is True


def test_an_unknown_sample_name_is_an_error(tmp_path: Path, cli: Callable[..., Any]) -> None:
    outcome = cli("fetch-sample", "--offline", "--name", "NoSuch", "--cache-dir", str(tmp_path))
    assert outcome.code == 1
    assert outcome.stderr.startswith("error: [")
    assert "INTERNAL" not in outcome.stderr


def test_the_catalogue_is_listed_with_checksums_and_terms(cli: Callable[..., Any]) -> None:
    outcome = cli("fetch-sample", "--list", "--json")
    assert outcome.code == 0
    listed = outcome.json()["sources"]
    assert [entry["name"] for entry in listed] == [entry.name for entry in sample_sources()]
    for entry in listed:
        assert len(entry["sha256"]) == 64
        assert entry["url"].startswith("https://")
        assert entry["terms"]
        assert entry["attribution"]


def test_serve_check_prints_the_settings_without_starting(
    tmp_path: Path, cli: Callable[..., Any]
) -> None:
    outcome = cli(
        "serve", "--check", "--home", str(tmp_path / "home"), "--port", "0",
        "--data-root", str(tmp_path), "--log-level", "warning", "--json",
    )  # fmt: skip
    assert outcome.code == 0, outcome.stderr
    settings = outcome.json()
    assert settings["home"] == str(tmp_path / "home")
    assert settings["host"] == "127.0.0.1"
    assert settings["port"] == 0
    assert settings["data_roots"] == [str(tmp_path)]
    assert settings["log_level"] == "WARNING"
    assert settings["runtime_file"] == str(tmp_path / "home" / "service.json")
    assert not (tmp_path / "home" / "service.json").exists()


def test_serve_refuses_an_address_that_is_not_loopback(
    tmp_path: Path, cli: Callable[..., Any]
) -> None:
    outcome = cli("serve", "--check", "--home", str(tmp_path / "home"), "--host", "0.0.0.0")
    assert outcome.code == 1
    first, second = outcome.stderr.splitlines()
    assert first.startswith("error: [")
    assert "INTERNAL" not in first
    assert second.startswith("action: ")


def _wait_for(condition: Callable[[], Any], timeout_s: float, what: str) -> Any:
    """Poll ``condition`` until it returns something true; fail after ``timeout_s`` seconds."""
    deadline = monotonic_ns() + int(timeout_s * 1e9)
    while monotonic_ns() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError(f"timed out after {timeout_s:g} s waiting for {what}")


def test_serve_runs_the_real_service_and_stops_cleanly(tmp_path: Path) -> None:
    home = tmp_path / "home"
    environment = {key: value for key, value in os.environ.items() if key != "CORTEXNAV_PORT"}
    started = monotonic_ns()
    process = subprocess.Popen(
        [str(ENTRY_POINT), "serve", "--home", str(home), "--port", "0"],
        cwd=tmp_path,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        runtime_file = home / "service.json"

        def published() -> dict[str, Any] | None:
            assert process.poll() is None, "the service exited during start-up"
            if not runtime_file.is_file():
                return None
            try:
                described: dict[str, Any] = json.loads(runtime_file.read_text(encoding="utf-8"))
            except ValueError:
                return None
            return described if described.get("pid") == process.pid else None

        described = _wait_for(published, 60.0, "the service to publish its runtime file")
        assert described["host"] == "127.0.0.1"
        assert described["port"] > 0
        with httpx.Client(base_url=described["url"], trust_env=False, timeout=10.0) as client:
            answer = _wait_for(
                lambda: _get(client, "/health"), 30.0, "the service to answer /health"
            )
            assert answer.status_code == 200
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=60) == 0
        assert ns_to_s(monotonic_ns() - started) < 120.0
        assert not runtime_file.exists(), "a clean stop removes the runtime file"
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=30)
        assert process.stdout is not None
        process.stdout.close()


def _get(client: httpx.Client, path: str) -> httpx.Response | None:
    try:
        return client.get(path)
    except httpx.TransportError:
        return None
