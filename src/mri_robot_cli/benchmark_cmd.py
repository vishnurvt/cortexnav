"""``cortexnav benchmark`` and ``cortexnav report``: front ends to the ``benchmarks`` package.

The benchmark suites are a repository-level package that is not installed with the
product, so both commands need a source checkout. They run ``python -m benchmarks`` from
the checkout root with this interpreter and pass its exit code on:

* 0: every gate of the suites that ran has passed;
* 1: a gate failed or could not be measured;
* 2: a suite ended with an error.

Outside a checkout both commands fail with a structured error and exit code 1 before
anything is run.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Any

import typer

from mri_robot_cli.checkout import require_checkout
from mri_robot_cli.console import JsonOption, emit, handled

__all__ = ["benchmark_command", "gate_summary", "report_command", "run_benchmarks_module"]

DEFAULT_EVIDENCE = Path("artifacts") / "evidence"


def run_benchmarks_module(root: Path, arguments: list[str], *, quiet: bool) -> int:
    """Run ``python -m benchmarks`` with ``arguments`` in the checkout ``root``.

    With ``quiet`` the module's own output goes to standard error, so that standard output
    stays free for one JSON document. Returns the module's exit code.
    """
    command = [sys.executable, "-m", "benchmarks", *arguments]
    done = subprocess.run(command, cwd=root, check=False, stdout=sys.stderr if quiet else None)
    return done.returncode


def gate_summary(evidence: Path) -> dict[str, Any]:
    """Count the gates in ``gates.json`` of an evidence directory by status.

    Returns ``{"available": False}`` when the file is absent or unreadable.
    """
    try:
        document = json.loads((evidence / "gates.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"available": False}
    gates = document.get("gates") if isinstance(document, dict) else document
    if not isinstance(gates, list):
        return {"available": False}
    counts: dict[str, int] = {}
    for gate in gates:
        status = str(gate.get("status", "unknown")) if isinstance(gate, dict) else "unknown"
        counts[status] = counts.get(status, 0) + 1
    return {"available": True, "gates": len(gates), "by_status": counts}


def _evidence_dir(root: Path, out: Path | None) -> Path:
    return root / DEFAULT_EVIDENCE if out is None else out.expanduser().absolute()


def _finish(json_mode: bool, code: int, evidence: Path, command: list[str]) -> None:
    document = {
        "exit_code": code,
        "evidence_dir": str(evidence),
        "command": ["python", "-m", "benchmarks", *command],
        "gates": gate_summary(evidence),
        "report": str(evidence / "benchmark_report.html"),
    }
    emit(json_mode, document, [f"evidence: {evidence}", f"exit code: {code}"])
    raise typer.Exit(code)


def benchmark_command(
    quick: Annotated[
        bool,
        typer.Option("--quick", help="The fixed quick subset, a few minutes (the default)."),
    ] = False,
    full: Annotated[bool, typer.Option("--full", help="Every declared case.")] = False,
    only: Annotated[
        list[str] | None,
        typer.Option(
            "--only",
            help="Run only this suite; may be repeated. The rows of the other suites are kept.",
        ),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Evidence directory. Default: artifacts/evidence."),
    ] = None,
    work_dir: Annotated[
        Path | None,
        typer.Option(
            "--work-dir",
            help="Keep rendered fixtures here and reuse them. Default: a temporary folder "
            "that is removed.",
        ),
    ] = None,
    manifest: Annotated[
        Path | None, typer.Option("--manifest", help="Another benchmark manifest.")
    ] = None,
    json_mode: JsonOption = False,
) -> None:
    """Run the benchmark suites and write the evidence tables, the gates and the reports.

    Needs a source checkout: run it from inside the repository. The exit code is the one
    of the benchmarks package: 0 when every gate that was measured passed, 1 when a gate
    failed or was not measured, 2 when a suite ended with an error.
    """
    with handled(json_mode):
        if quick and full:
            raise typer.BadParameter("--quick and --full exclude each other.")
        root = require_checkout("The benchmark command")
        evidence = _evidence_dir(root, out)
        arguments = ["--full" if full else "--quick", "--out", str(evidence)]
        for suite in only or []:
            arguments += ["--only", suite]
        if work_dir is not None:
            arguments += ["--work-dir", str(work_dir.expanduser().absolute())]
        if manifest is not None:
            arguments += ["--manifest", str(manifest.expanduser().absolute())]
        code = run_benchmarks_module(root, arguments, quiet=json_mode)
    _finish(json_mode, code, evidence, arguments)


def report_command(
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            help="Evidence directory to render the reports in. Default: artifacts/evidence.",
        ),
    ] = None,
    json_mode: JsonOption = False,
) -> None:
    """Evaluate the gates and render the reports from the tables already in the evidence
    directory, without running any suite.

    Needs a source checkout: run it from inside the repository.
    """
    with handled(json_mode):
        root = require_checkout("The report command")
        evidence = _evidence_dir(root, out)
        arguments = ["--report-only", "--out", str(evidence)]
        code = run_benchmarks_module(root, arguments, quiet=json_mode)
    _finish(json_mode, code, evidence, arguments)
