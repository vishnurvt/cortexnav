"""The benchmark entry point: runs suites and writes the evidence directory.

One run does this, in order:

1. reads the benchmark manifest;
2. runs the chosen suites, each of which returns rows;
3. merges the rows into the result tables of the evidence directory, replacing the rows of
   the suites that ran and keeping those of the others;
4. writes the environment manifest and the run manifest;
5. evaluates the gates from the tables and writes ``gates.json``;
6. renders ``benchmark_report.html`` and ``benchmark_report.md`` from those files.

The exit code is 0 only when every gate of the suites that were asked for has passed and
every injected failure ended as declared. It is 1 when one of them did not or could not be
measured, and 2 when a suite ended with an error. A suite that ends with an error, or that
is blocked because something it needs is missing, has its rows cleared, so its gates read as
not measured and never as the result of an earlier run.

Quick mode leaves out the suites that start the service and the robot stack. They are
recorded as not run with that reason, unless the evidence directory already holds a full run
of them on the same fixture manifest, which is kept. They do not count against a quick run.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from benchmarks.context import SuiteBlockedError, SuiteContext, SuiteOutput
from benchmarks.manifest import (
    REPOSITORY_ROOT,
    BenchmarkManifest,
    LoadedManifest,
    Mode,
    load_manifest,
)
from benchmarks.registry import SUITES, Suite
from mri_robot_core.clock import monotonic_ns, ns_to_s, utc_now_iso
from mri_robot_core.errors import CortexNavError
from mri_robot_core.models import CoreModel
from mri_robot_core.reporting import (
    ENVIRONMENT_FILE,
    FAILURE_SCENARIOS_FILE,
    GATES_FILE,
    RUN_MANIFEST_FILE,
    TABLE_FILES,
    GateResult,
    GateStatus,
    ReportPaths,
    RunManifest,
    SuiteRun,
    collect_environment_manifest,
    evaluate_gates,
    format_gate_value,
    load_evidence,
    read_rows,
    read_run_manifest,
    write_environment_manifest,
    write_failure_scenarios,
    write_gates,
    write_reports,
    write_rows,
    write_run_manifest,
)

__all__ = ["DEFAULT_OUTPUT", "RunResult", "fixture_summary", "main", "run_benchmarks"]

DEFAULT_OUTPUT: Final = REPOSITORY_ROOT / "artifacts" / "evidence"
_ENV_FILE: Final = REPOSITORY_ROOT / ".env.local"

EXIT_PASSED: Final = 0
EXIT_GATE_NOT_PASSED: Final = 1
EXIT_SUITE_ERROR: Final = 2


@dataclass(frozen=True)
class RunResult:
    """What a benchmark run left behind.

    ``gates`` are all gates as evaluated from the evidence directory; ``ran`` names the
    suites of this run and ``errors`` maps a suite that ended with an error to its message.
    ``blocked`` maps a suite that was asked for and could not run to the reason, and
    ``unmet`` lists what did not end as declared outside the gates.
    """

    exit_code: int
    gates: tuple[GateResult, ...]
    ran: tuple[str, ...]
    errors: Mapping[str, str]
    reports: ReportPaths
    blocked: Mapping[str, str] = field(default_factory=dict)
    unmet: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Outcome:
    """How one suite ended: its output, or the error or the reason that left it without."""

    output: SuiteOutput | None = None
    error: str = ""
    blocked: str = ""


def fixture_summary(manifest: BenchmarkManifest) -> dict[str, str]:
    """The fixtures and seeds of a manifest in a few labelled lines, for the report head."""
    algebra, imports = manifest.coordinate_algebra, manifest.image_import
    points, images = manifest.point_registration, manifest.image_registration
    tracking, timing = manifest.tracking, manifest.performance
    robot, live = manifest.robot, manifest.live_stack
    inside = [case for case in images.cases if case.group == "capture_range"]
    cross = sum(case.moving_modality != "t1" for case in inside)
    return {
        "Coordinate algebra fixtures": (
            f"{algebra.transform_count} random transforms and {algebra.chain_count} frame "
            f"chains, {algebra.points_per_transform} points each, seed {algebra.seed}; quick "
            f"mode takes the first {algebra.quick_transform_count} and "
            f"{algebra.quick_chain_count}. {algebra.scale}"
        ),
        "Import fixtures": (
            f"{len(imports.grids)} analytic grids with {imports.landmark_count} landmarks each, "
            f"seed {imports.seed}, and the default phantom data set. {imports.scale}"
        ),
        "Point registration fixtures": (
            f"Seeds {points.seeds[0]} to {points.seeds[-1]} ({len(points.seeds)} seeds) for the "
            f"noisy and the outlier cases, {len(points.degenerate)} degenerate fixtures. "
            f"{points.scale}"
        ),
        "Image registration fixtures": (
            f"{len(inside)} pairs inside the capture range ({len(inside) - cross} in the same "
            f"contrast, {cross} across contrasts) and {len(images.cases) - len(inside)} outside "
            f"it; the range is taken from {images.capture_range.source}. {images.scale}"
        ),
        "Tracking fixtures": (
            f"{len(tracking.sequences)} declared sequences, {len(tracking.realtime_sequences)} "
            f"of them also replayed in real time. {tracking.scale}"
        ),
        "Robot scenarios": (
            f"{len(robot.reachable)} reachable targets, {robot.repetitions} runs of each; "
            f"{len(robot.refused)} unreachable or invalid requests; {robot.stop.repetitions} "
            f"stops during motion; {len(robot.invalidation)} changes between planning and "
            f"execution. {robot.scale}"
        ),
        "Service and robot processes": live.policy,
        "Full-stack runs": manifest.full_stack.description,
        "Failure scenarios": manifest.failure_scenarios.description,
        "Timing policy": timing.warmup_policy,
    }


def _run_suite(suite: Suite, context: SuiteContext, log: Callable[[str], None]) -> _Outcome:
    """Run one suite; a missing prerequisite and an error are outcomes, not exceptions."""
    if context.quick and suite.full_only:
        return _Outcome(blocked=suite.full_only)
    try:
        return _Outcome(output=suite.run(context))
    except SuiteBlockedError as reason:
        log(f"{suite.name}: not run: {reason}")
        return _Outcome(blocked=str(reason))
    except Exception as error:
        message = error.message if isinstance(error, CortexNavError) else repr(error)
        log(f"{suite.name}: ended with an error: {message}")
        log(traceback.format_exc())
        return _Outcome(error=message)


def _merge_tables(
    out: Path, outcomes: Mapping[str, _Outcome], keep_existing: bool
) -> dict[str, tuple[str, ...]]:
    """Write the tables: new rows for the suites that ran, existing rows for the others.

    A table is written only when a suite has produced it, so a table that exists says that
    something was measured. Returns the table files each suite that ran now owns rows in.
    """
    written: dict[str, list[str]] = {name: [] for name in outcomes}
    for file_name, model in TABLE_FILES.items():
        owners = [suite for suite in SUITES.values() if file_name in suite.owns]
        path = out / file_name
        if not any(suite.name in outcomes for suite in owners):
            continue
        existing: list[CoreModel] = (
            list(read_rows(path, model)) if keep_existing and path.is_file() else []
        )
        rows: list[CoreModel] = []
        for suite in owners:
            outcome = outcomes.get(suite.name)
            if outcome is None:
                rows.extend(row for row in existing if suite.owns[file_name](row))
            elif not outcome.blocked:
                output = outcome.output
                rows.extend(output.tables.get(file_name, []) if output is not None else [])
                written[suite.name].append(file_name)
        ran = any(suite.name in outcomes and not outcomes[suite.name].blocked for suite in owners)
        if rows or ran:
            write_rows(path, rows, model)
        else:
            path.unlink(missing_ok=True)
    return {name: tuple(files) for name, files in written.items()}


def _write_scenarios(out: Path, outcomes: Mapping[str, _Outcome]) -> None:
    """Write the injected failures of this run; a suite that ended without them clears them."""
    outcome = outcomes.get("failure_scenarios")
    if outcome is None:
        return
    path = out / FAILURE_SCENARIOS_FILE
    if outcome.output is None:
        path.unlink(missing_ok=True)
    else:
        write_failure_scenarios(path, outcome.output.scenarios)


def _clear_foreign(out: Path) -> None:
    """Remove the tables that another fixture manifest left in ``out``."""
    for name in (*TABLE_FILES, FAILURE_SCENARIOS_FILE):
        (out / name).unlink(missing_ok=True)


def _previous_run(
    out: Path, loaded: LoadedManifest, log: Callable[[str], None]
) -> RunManifest | None:
    """The run manifest already in ``out``, when it belongs to the same fixture manifest."""
    path = out / RUN_MANIFEST_FILE
    if not path.is_file():
        return None
    try:
        previous = read_run_manifest(path)
    except CortexNavError as error:
        log(f"The existing run manifest is not used: {error.message}")
        return None
    if previous.fixture_manifest_sha256 != loaded.sha256:
        log(
            "The evidence directory holds results of another fixture manifest; the tables of "
            "the benchmark suites are started afresh."
        )
        _clear_foreign(out)
        return None
    return previous


def run_benchmarks(
    *,
    mode: Mode,
    only: Sequence[str] = (),
    out: Path = DEFAULT_OUTPUT,
    work_dir: Path | None = None,
    manifest_path: Path | None = None,
    command: str = "python -m benchmarks",
    log: Callable[[str], None] = print,
) -> RunResult:
    """Run suites into the evidence directory ``out`` and render the reports.

    ``only`` names the suites to run; empty means all that belong to the mode.
    ``work_dir`` keeps the rendered fixtures for a later run; by default they go to a
    temporary directory that is removed.
    """
    loaded = load_manifest(manifest_path)
    left_out = tuple(
        name for name, suite in SUITES.items() if not only and mode == "quick" and suite.full_only
    )
    names = tuple(name for name in SUITES if name not in left_out and (not only or name in only))
    out.mkdir(parents=True, exist_ok=True)
    previous = _previous_run(out, loaded, log)
    scratch = work_dir or Path(tempfile.mkdtemp(prefix="cortexnav-benchmarks-"))
    scratch.mkdir(parents=True, exist_ok=True)
    context = SuiteContext(loaded.manifest, mode, scratch, log, out)

    outcomes: dict[str, _Outcome] = {}
    timings: dict[str, tuple[str, str, float]] = {}
    try:
        for name in names:
            log(f"--- {SUITES[name].title} ({mode})")
            started, began = utc_now_iso(), monotonic_ns()
            outcomes[name] = _run_suite(SUITES[name], context, log)
            timings[name] = (started, utc_now_iso(), ns_to_s(monotonic_ns() - began))
    finally:
        if work_dir is None:
            shutil.rmtree(scratch, ignore_errors=True)

    known = {} if previous is None else dict(previous.suites)
    for name in left_out:
        # A full run of these suites on the same fixtures is kept; otherwise say why not.
        if name not in known or known[name].blocked:
            now = utc_now_iso()
            outcomes[name], timings[name] = (
                _Outcome(blocked=SUITES[name].full_only),
                (now, now, 0.0),
            )
    files = _merge_tables(out, outcomes, keep_existing=previous is not None)
    _write_scenarios(out, outcomes)
    environment = collect_environment_manifest(
        REPOSITORY_ROOT,
        test_configuration={
            "mode": mode,
            "suites": list(names),
            "fixture_manifest_id": loaded.manifest.id,
            "fixture_manifest_sha256": loaded.sha256,
            "command": command,
        },
        env_file=_ENV_FILE if _ENV_FILE.is_file() else None,
    )
    write_environment_manifest(out / ENVIRONMENT_FILE, environment)
    source: Mapping[str, Any] = environment.get("source", {})
    for name, outcome in outcomes.items():
        output = outcome.output
        started, finished, duration = timings[name]
        known[name] = SuiteRun(
            suite=name,
            mode=mode,
            command=command,
            started_utc=started,
            finished_utc=finished,
            duration_s=duration,
            commit=source.get("commit"),
            dirty=source.get("dirty"),
            cases=dict(output.cases) if output is not None else {},
            files=files[name],
            notes=output.notes if output is not None else _error_note(name, outcome),
            blocked=outcome.blocked,
        )
    write_run_manifest(
        out / RUN_MANIFEST_FILE,
        RunManifest(
            fixture_manifest_id=loaded.manifest.id,
            fixture_manifest_sha256=loaded.sha256,
            fixture_manifest=loaded.document,
            fixture_summary=fixture_summary(loaded.manifest),
            suites={name: known[name] for name in SUITES if name in known},
        ),
    )
    return _finish(out, {name: outcomes[name] for name in names}, log)


def _error_note(name: str, outcome: _Outcome) -> tuple[str, ...]:
    if not outcome.error:
        return ()
    return (f"The {name} suite ended with an error and its rows were cleared: {outcome.error}",)


def _finish(out: Path, outcomes: Mapping[str, _Outcome], log: Callable[[str], None]) -> RunResult:
    """Evaluate the gates from the files in ``out``, render the reports and decide the exit."""
    evidence = load_evidence(out)
    gates = evaluate_gates(evidence.tables, evidence.blocked_suites())
    ran = tuple(outcomes)
    errors = {name: outcome.error for name, outcome in outcomes.items() if outcome.error}
    blocked = {name: outcome.blocked for name, outcome in outcomes.items() if outcome.blocked}
    unmet = tuple(
        line
        for outcome in outcomes.values()
        if outcome.output is not None
        for line in outcome.output.unmet
    )
    write_gates(out / GATES_FILE, gates, evaluated_utc=utc_now_iso())
    reports = write_reports(out)
    log("--- Gates")
    for gate in gates:
        measured = format_gate_value(gate.measured, gate.display) or "no value"
        limit = f"{gate.comparison} {format_gate_value(gate.threshold, gate.display)}"
        log(
            f"{gate.status.value.upper():<13}{gate.title}: {measured} (limit {limit}, "
            f"n = {gate.sample_count}). {gate.detail}"
        )
    not_passed = [
        gate for gate in gates if gate.suite in ran and gate.status is not GateStatus.PASSED
    ]
    for gate in not_passed:
        log(f"Not passed in this run: {gate.title} ({gate.status.value}). {gate.detail}")
    for line in unmet:
        log(f"Not as declared in this run: {line}")
    for name, reason in blocked.items():
        log(f"Not run: {name}. {reason}")
    log(f"Report: {reports.html}")
    # Without the failure scenarios nothing was shown about them. The record of a run through
    # the window is optional: its absence is reported and does not fail a run.
    short = bool(not_passed or unmet or "failure_scenarios" in blocked)
    exit_code = EXIT_SUITE_ERROR if errors else EXIT_GATE_NOT_PASSED if short else EXIT_PASSED
    return RunResult(exit_code, gates, ran, errors, reports, blocked, unmet)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks",
        description=(
            "Run the benchmark suites, write the result tables, the gate results and the "
            "environment manifest, and render the report."
        ),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--quick",
        action="store_true",
        help="a small fixed subset of the cases without the robot, a few minutes (the default)",
    )
    mode.add_argument("--full", action="store_true", help="every declared case; needs ROS 2")
    mode.add_argument(
        "--report-only",
        action="store_true",
        help="run nothing; evaluate the gates and render the reports from the files in --out",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="SUITE",
        choices=list(SUITES),
        help="run only this suite; may be given more than once. Suites: " + ", ".join(SUITES),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="evidence directory (default: artifacts/evidence in the repository)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="keep rendered fixtures here and reuse them; by default a temporary directory",
    )
    parser.add_argument(
        "--manifest", type=Path, default=None, help="another benchmark manifest to run"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point; returns the process exit code."""
    parser = _parser()
    arguments = parser.parse_args(argv)
    if not (arguments.full or arguments.report_only):
        for name in arguments.only:
            if SUITES[name].full_only:
                parser.error(f"the suite {name!r} does not run in quick mode; add --full")
    if arguments.report_only:
        if not arguments.out.is_dir():
            parser.error(f"--report-only needs an existing evidence directory; got {arguments.out}")
        return _finish(arguments.out, {}, print).exit_code
    given = list(argv) if argv is not None else sys.argv[1:]
    result = run_benchmarks(
        mode="full" if arguments.full else "quick",
        only=arguments.only,
        out=arguments.out,
        work_dir=arguments.work_dir,
        manifest_path=arguments.manifest,
        command=" ".join(["python -m benchmarks", *given]),
    )
    return result.exit_code
