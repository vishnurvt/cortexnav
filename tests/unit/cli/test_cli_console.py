"""The command line's shared behaviour: help, version, error lines and exit codes."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import typer
from typer.testing import CliRunner

from mri_robot_cli import console
from mri_robot_cli.checkout import (
    LOCATION_DEFAULTS,
    find_checkout,
    location,
    read_env_local,
    require_checkout,
)
from mri_robot_core.errors import CortexNavError, ErrorCode

COMMANDS = (
    "doctor",
    "fixtures",
    "fetch-sample",
    "import",
    "register",
    "tracking",
    "serve",
    "benchmark",
    "report",
)
REPOSITORY = Path(__file__).resolve().parents[3]


def test_help_lists_every_command_and_no_demo(cli: Callable[..., Any]) -> None:
    outcome = cli("--help")
    assert outcome.code == 0
    listed = [line.split()[0] for line in outcome.stdout.split("Commands:")[1].splitlines() if line]
    assert sorted(listed) == sorted(COMMANDS)
    assert "demo" not in listed


def test_running_without_a_command_prints_the_help(cli: Callable[..., Any]) -> None:
    outcome = cli()
    assert "Usage:" in outcome.stdout + outcome.stderr
    assert "Commands:" in outcome.stdout + outcome.stderr


@pytest.mark.parametrize(
    "arguments",
    [
        ("doctor",),
        ("fixtures",),
        ("fetch-sample",),
        ("import",),
        ("register",),
        ("register", "points"),
        ("register", "images"),
        ("tracking",),
        ("tracking", "replay"),
        ("serve",),
        ("benchmark",),
        ("report",),
    ],
)
def test_every_command_has_help_with_the_json_option(
    cli: Callable[..., Any], arguments: tuple[str, ...]
) -> None:
    outcome = cli(*arguments, "--help")
    assert outcome.code == 0
    assert "Usage: cortexnav " + " ".join(arguments) in outcome.stdout
    if arguments not in {("register",), ("tracking",)}:
        assert "--json" in outcome.stdout


def test_version_is_the_installed_package_version(cli: Callable[..., Any]) -> None:
    outcome = cli("--version")
    assert outcome.code == 0
    assert outcome.stdout.startswith("cortexnav ")
    assert outcome.stdout.split()[1][0].isdigit()


def test_an_unknown_command_is_a_usage_error(cli: Callable[..., Any]) -> None:
    outcome = cli("demo")
    assert outcome.code == console.EXIT_USAGE
    assert "No such command" in outcome.stderr


def test_error_lines_state_code_explanation_affected_and_action() -> None:
    error = CortexNavError(
        ErrorCode.NOT_FOUND,
        "The file is not there.",
        "file:x.json",
        recoverable=True,
        action="Check the path.",
    )
    what, action = console.error_lines(error)
    assert what == "error: [NOT_FOUND] The file is not there. (affected: file:x.json)"
    assert action == "action: Check the path."
    assert "\n" not in what
    assert "\n" not in action


def _app_raising(exception: Exception) -> typer.Typer:
    app = typer.Typer()

    @app.command()
    def run(json_mode: console.JsonOption = False) -> None:
        with console.handled(json_mode):
            raise exception

    return app


def test_a_structured_error_is_two_lines_on_stderr_and_exit_code_one() -> None:
    error = CortexNavError(ErrorCode.INVALID_INPUT, "Bad value.", "field", action="Fix it.")
    result = CliRunner().invoke(_app_raising(error), [])
    assert result.exit_code == console.EXIT_ERROR
    assert result.stdout == ""
    assert result.stderr.splitlines() == [
        "error: [INVALID_INPUT] Bad value. (affected: field)",
        "action: Fix it.",
    ]


def test_json_mode_prints_the_error_as_one_document_on_stdout() -> None:
    error = CortexNavError(ErrorCode.INVALID_INPUT, "Bad value.", "field", action="Fix it.")
    result = CliRunner().invoke(_app_raising(error), ["--json"])
    assert result.exit_code == console.EXIT_ERROR
    assert result.stderr == ""
    document = json.loads(result.stdout)
    assert document["error"]["code"] == "INVALID_INPUT"
    assert document["error"]["affected"] == "field"
    assert document["error"]["action"] == "Fix it."


def test_an_unexpected_exception_becomes_an_internal_error_naming_the_way_to_a_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(console.TRACEBACK_VARIABLE, raising=False)
    result = CliRunner().invoke(_app_raising(ZeroDivisionError("division by zero")), [])
    assert result.exit_code == console.EXIT_ERROR
    first, second = result.stderr.splitlines()
    assert first.startswith("error: [INTERNAL] Unexpected ZeroDivisionError: division by zero")
    assert f"{console.TRACEBACK_VARIABLE}=1" in second


def test_the_traceback_variable_lets_an_unexpected_exception_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(console.TRACEBACK_VARIABLE, "1")
    result = CliRunner().invoke(_app_raising(ZeroDivisionError("division by zero")), [])
    assert isinstance(result.exception, ZeroDivisionError)
    assert result.exit_code != 0


def test_jsonable_carries_arrays_paths_and_replaces_non_finite_numbers() -> None:
    converted = console.jsonable(
        {
            "matrix": np.eye(2),
            "path": Path("a") / "b",
            "bad": float("nan"),
            "code": ErrorCode.NOT_FOUND,
            "count": np.int64(3),
        }
    )
    assert converted["matrix"] == [[1.0, 0.0], [0.0, 1.0]]
    assert converted["path"] == str(Path("a") / "b")
    assert converted["bad"] is None
    assert converted["code"] == "NOT_FOUND"
    assert json.loads(json.dumps(converted))["count"] == 3


def test_the_checkout_is_found_from_a_folder_inside_it() -> None:
    assert find_checkout(REPOSITORY / "src" / "mri_robot_cli") == REPOSITORY
    assert require_checkout("The test", REPOSITORY / "fixtures") == REPOSITORY


def test_outside_a_checkout_the_error_says_where_to_run_from(tmp_path: Path) -> None:
    assert find_checkout(tmp_path) is None
    with pytest.raises(CortexNavError) as caught:
        require_checkout("The benchmark command", tmp_path)
    assert caught.value.code is ErrorCode.NOT_FOUND
    assert "source checkout" in caught.value.message
    assert "pyproject.toml" in caught.value.action


def test_env_local_is_read_with_comments_quotes_and_carriage_returns(tmp_path: Path) -> None:
    (tmp_path / ".env.local").write_bytes(
        b'# locations\r\nCORTEXNAV_HOME=/data/home\r\nSLICER_BIN="/opt/My Slicer/Slicer"\r\n\r\n'
        b"not an assignment\r\nCORTEXNAV_HOME=/data/second\r\n"
    )
    assert read_env_local(tmp_path) == {
        "CORTEXNAV_HOME": "/data/second",
        "SLICER_BIN": "/opt/My Slicer/Slicer",
    }
    assert read_env_local(tmp_path / "missing") == {}


def test_a_location_prefers_the_environment_then_env_local_then_the_default(
    tmp_path: Path,
) -> None:
    (tmp_path / ".env.local").write_text("CORTEXNAV_HOME=/from/file\n", encoding="utf-8")
    from_environment = location("CORTEXNAV_HOME", {"CORTEXNAV_HOME": "/from/env"}, tmp_path)
    assert (from_environment.value, from_environment.source) == ("/from/env", "environment")
    from_file = location("CORTEXNAV_HOME", {}, tmp_path)
    assert (from_file.value, from_file.source) == ("/from/file", ".env.local")
    default = location("CORTEXNAV_VENV", {}, tmp_path)
    assert (default.value, default.source) == (LOCATION_DEFAULTS["CORTEXNAV_VENV"], "default")
    assert default.path == Path.home() / ".venvs" / "cortexnav"
    unset = location("SLICER_BIN", {}, tmp_path)
    assert (unset.value, unset.source, unset.path) == (None, "unset", None)
