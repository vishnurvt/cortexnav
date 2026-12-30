"""``cortexnav benchmark`` and ``cortexnav report``: real runs in the checkout, and the
plain refusal outside one."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mri_robot_cli.benchmark_cmd import gate_summary

REPOSITORY = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def evidence(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("cli-evidence") / "evidence"


@pytest.fixture(scope="module")
def first_run(evidence: Path) -> dict[str, Any]:
    """One real run of the quickest suite through the installed entry point."""
    done = subprocess.run(
        [
            str(Path(sys.executable).parent / "cortexnav"),
            "benchmark",
            "--quick",
            "--only",
            "coordinates",
            "--out",
            str(evidence),
            "--json",
        ],
        cwd=REPOSITORY / "src",
        env=dict(os.environ),
        capture_output=True,
        text=True,
        timeout=280,
        check=False,
    )
    return {"code": done.returncode, "stdout": done.stdout, "stderr": done.stderr}


def test_benchmark_runs_the_suite_from_a_folder_inside_the_checkout(
    first_run: dict[str, Any], evidence: Path
) -> None:
    assert first_run["code"] == 0, first_run["stderr"][-3000:]
    document = json.loads(first_run["stdout"])
    assert document["exit_code"] == 0
    assert document["evidence_dir"] == str(evidence)
    assert document["command"] == [
        "python", "-m", "benchmarks", "--quick", "--out", str(evidence), "--only", "coordinates",
    ]  # fmt: skip
    for name in (
        "numerical_results.csv",
        "gates.json",
        "run_manifest.json",
        "benchmark_report.html",
    ):
        assert (evidence / name).is_file(), name
    # The suite's own progress went to standard error, so standard output is one document.
    assert "coordinates" in first_run["stderr"]


def test_the_gate_summary_counts_what_gates_json_holds(
    first_run: dict[str, Any], evidence: Path
) -> None:
    summary = json.loads(first_run["stdout"])["gates"]
    gates = json.loads((evidence / "gates.json").read_text(encoding="utf-8"))["gates"]
    assert summary == gate_summary(evidence)
    assert summary["available"] is True
    assert summary["gates"] == len(gates)
    assert sum(summary["by_status"].values()) == len(gates)
    measured = [gate for gate in gates if gate["suite"] == "coordinates"]
    assert measured
    assert {gate["status"] for gate in measured} == {"passed"}
    assert summary["by_status"]["passed"] >= len(measured)


def test_report_renders_again_from_the_existing_tables(
    first_run: dict[str, Any], evidence: Path, installed: Callable[..., Any]
) -> None:
    assert first_run["code"] == 0
    report = evidence / "benchmark_report.html"
    report.unlink()
    outcome = installed("report", "--out", str(evidence))
    assert outcome.code == 0, outcome.stderr[-3000:]
    assert report.is_file()
    assert f"evidence: {evidence}" in outcome.stdout
    assert "exit code: 0" in outcome.stdout


def test_report_on_a_folder_that_does_not_exist_passes_on_the_usage_error(
    tmp_path: Path, installed: Callable[..., Any]
) -> None:
    outcome = installed("report", "--out", str(tmp_path / "absent"))
    assert outcome.code == 2
    assert "--report-only needs an existing evidence directory" in outcome.stderr


def test_an_unknown_suite_is_refused_by_the_benchmarks_package(
    tmp_path: Path, installed: Callable[..., Any]
) -> None:
    outcome = installed("benchmark", "--only", "no_such_suite", "--out", str(tmp_path / "out"))
    assert outcome.code == 2
    assert "no_such_suite" in outcome.stderr
    assert not (tmp_path / "out" / "gates.json").exists()


@pytest.mark.parametrize("command", ["benchmark", "report"])
def test_outside_a_checkout_the_command_says_so_and_runs_nothing(
    command: str, tmp_path: Path, installed: Callable[..., Any]
) -> None:
    outcome = installed(command, cwd=tmp_path)
    assert outcome.code == 1
    assert outcome.stdout == ""
    first, second = outcome.stderr.splitlines()
    assert first.startswith("error: [NOT_FOUND]")
    assert "needs a CortexNav source checkout" in first
    assert "not installed with the product" in first
    assert second.startswith("action: Change to the root of the CortexNav repository")
    assert list(tmp_path.iterdir()) == []


def test_outside_a_checkout_in_json(tmp_path: Path, installed: Callable[..., Any]) -> None:
    outcome = installed("benchmark", "--quick", "--json", cwd=tmp_path)
    assert outcome.code == 1
    error = outcome.json()["error"]
    assert error["code"] == "NOT_FOUND"
    assert error["affected"] == "checkout"


def test_quick_and_full_exclude_each_other(cli: Callable[..., Any]) -> None:
    outcome = cli("benchmark", "--quick", "--full")
    assert outcome.code == 2
    assert "exclude each other" in outcome.stderr


def test_a_missing_gates_file_is_reported_as_not_available(tmp_path: Path) -> None:
    assert gate_summary(tmp_path) == {"available": False}
    (tmp_path / "gates.json").write_text("[1, 2", encoding="utf-8")
    assert gate_summary(tmp_path) == {"available": False}
