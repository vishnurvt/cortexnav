"""The run made through the application's window, taken over from the file it wrote.

The window cannot be driven from here, so this suite runs nothing. The interactive form of
the demonstration writes a summary of its steps. Copy it into the evidence directory as
``slicer_window_run.json`` and run ``python -m benchmarks --only slicer_window``; its steps
and checks then become rows of kind ``slicer_window`` in the table of full-stack checks.
Until the file exists the run is reported as not measured. A summary of the headless form is
refused: it is not a run through the window.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from benchmarks.context import SuiteBlockedError, SuiteContext, SuiteOutput
from benchmarks.suites.full_stack import step_rows
from mri_robot_cli.demo.results import DemoSummary
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.reporting import FULL_STACK_FILE, StackCheckRow

__all__ = ["RUN_FILE", "RUN_KIND", "read_run", "run"]

RUN_FILE: Final = "slicer_window_run.json"
RUN_KIND: Final = "slicer_window"


def read_run(path: Path) -> DemoSummary:
    """Read the summary of an interactive run.

    Raises ``CortexNavError(ARTIFACT_CORRUPTED)`` for a file that is no such summary and
    ``INVALID_INPUT`` for one of a run without the window.
    """
    try:
        summary = DemoSummary.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, ValidationError) as error:
        raise CortexNavError(
            ErrorCode.ARTIFACT_CORRUPTED,
            f"{path.name} is not the summary of a demonstration run ({type(error).__name__}).",
            f"file:{path.name}",
            action="Copy demo_summary.json of an interactive run to this file again.",
        ) from error
    if summary.form != "interactive":
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"{path.name} records a {summary.form} run, which did not use the window.",
            f"file:{path.name}",
            action="Make the run with the interactive form of the demonstration.",
        )
    return summary


def run(context: SuiteContext) -> SuiteOutput:
    """Turn the recorded run into rows, or say that there is none."""
    path = None if context.evidence_dir is None else context.evidence_dir / RUN_FILE
    if path is None or not path.is_file():
        raise SuiteBlockedError(
            f"no run made through the application's window is recorded: {RUN_FILE} is not in "
            "the evidence directory."
        )
    summary = read_run(path)
    run_id = f"window {summary.started_utc}"
    rows: list[StackCheckRow] = [
        row for step in summary.steps for row in step_rows(run_id, RUN_KIND, step)
    ]
    return SuiteOutput(
        tables={FULL_STACK_FILE: rows},
        cases={"recorded runs": 1, "steps": len(summary.steps)},
        notes=(
            f"Recorded by that run at {summary.started_utc} and not repeated here: "
            f"{summary.status.value}. {summary.message}",
        ),
        unmet=tuple(
            f"window run, {row.check_id}: {row.observed}" for row in rows if not row.passed
        ),
    )
