"""The benchmark entry point: runs suites and writes the evidence directory.

One run does this, in order:

1. reads the benchmark manifest;
2. runs the chosen suites, each of which returns rows;
3. merges the rows into the result tables of the evidence directory, replacing the rows of
   the suites that ran and keeping those of the others;
4. writes the environment manifest and the run manifest;
5. evaluates the gates from the tables and writes ``gates.json``;
6. renders ``benchmark_report.html`` and ``benchmark_report.md`` from those files.

The exit code is 0 only when every gate of the suites that ran has passed. It is 1 when one
of them failed or could not be measured, and 2 when a suite ended with an error. A suite
that ends with an error has its rows cleared, so its gates read as not measured and never
as the result of an earlier run.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from benchmarks.context import SuiteContext, SuiteOutput
from benchmarks.manifest import (
    REPOSITORY_ROOT,
    BenchmarkManifest,
    LoadedManifest,
    Mode,
    load_manifest,
)
from benchmarks.registry import PLANNED, SUITES, Suite
from mri_robot_core.clock import monotonic_ns, ns_to_s, utc_now_iso
from mri_robot_core.errors import CortexNavError
from mri_robot_core.models import CoreModel
from mri_robot_core.reporting import (
    ENVIRONMENT_FILE,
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
    """

    exit_code: int
    gates: tuple[GateResult, ...]
    ran: tuple[str, ...]
    errors: Mapping[str, str]
    reports: ReportPaths


def fixture_summary(manifest: BenchmarkManifest) -> dict[str, str]:
    """The fixtures and seeds of a manifest in a few labelled lines, for the report head."""
    algebra, imports = manifest.coordinate_algebra, manifest.image_import
    points, images = manifest.point_registration, manifest.image_registration
    tracking, timing = manifest.tracking, manifest.performance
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
        "Timing policy": timing.warmup_policy,
    }


def _run_suite(
    suite: Suite, context: SuiteContext, log: Callable[[str], None]
) -> tuple[SuiteOutput | None, str]:
    """Run one suite; return its output, or ``None`` and the error it ended with."""
    try:
        return suite.run(context), ""
    except Exception as error:
        message = error.message if isinstance(error, CortexNavError) else repr(error)
        log(f"{suite.name}: ended with an error: {message}")
        log(traceback.format_exc())
        return None, message


def _merge_tables(
    out: Path, outputs: Mapping[str, SuiteOutput | None], keep_existing: bool
) -> dict[str, tuple[str, ...]]:
    """Write the tables: new rows for the suites that ran, existing rows for the others.

    Returns the table files each suite that ran now owns rows in.
    """
    written: dict[str, list[str]] = {name: [] for name in outputs}
    for file_name, model in TABLE_FILES.items():
        owners = [suite for suite in SUITES.values() if file_name in suite.owns]
        if not any(suite.name in outputs for suite in owners):
            continue
        path = out / file_name
        existing: list[CoreModel] = (
            list(read_rows(path, model)) if keep_existing and path.is_file() else []
        )
        rows: list[CoreModel] = []
        for suite in owners:
            if suite.name in outputs:
                output = outputs[suite.name]
                rows.extend(output.tables.get(file_name, []) if output is not None else [])
                written[suite.name].append(file_name)
            else:
                rows.extend(row for row in existing if suite.owns[file_name](row))
        write_rows(path, rows, model)
    return {name: tuple(files) for name, files in written.items()}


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

    ``only`` names the suites to run; empty means all. ``work_dir`` keeps the rendered
    fixtures for a later run; by default they go to a temporary directory that is removed.
    """
    loaded = load_manifest(manifest_path)
    names = tuple(name for name in SUITES if not only or name in only)
    out.mkdir(parents=True, exist_ok=True)
    previous = _previous_run(out, loaded, log)
    scratch = work_dir or Path(tempfile.mkdtemp(prefix="cortexnav-benchmarks-"))
    scratch.mkdir(parents=True, exist_ok=True)
    context = SuiteContext(loaded.manifest, mode, scratch, log)

    outputs: dict[str, SuiteOutput | None] = {}
    errors: dict[str, str] = {}
    timings: dict[str, tuple[str, str, float]] = {}
    try:
        for name in names:
            log(f"--- {SUITES[name].title} ({mode})")
            started, began = utc_now_iso(), monotonic_ns()
            outputs[name], message = _run_suite(SUITES[name], context, log)
            timings[name] = (started, utc_now_iso(), ns_to_s(monotonic_ns() - began))
            if message:
                errors[name] = message
    finally:
        if work_dir is None:
            shutil.rmtree(scratch, ignore_errors=True)

    files = _merge_tables(out, outputs, keep_existing=previous is not None)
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
    suites = dict(previous.suites) if previous is not None else {}
    for name in names:
        output = outputs[name]
        started, finished, duration = timings[name]
        suites[name] = SuiteRun(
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
            notes=(
                output.notes
                if output is not None
                else (
                    f"The {name} suite ended with an error and its rows were cleared: "
                    f"{errors[name]}",
                )
            ),
        )
    write_run_manifest(
        out / RUN_MANIFEST_FILE,
        RunManifest(
            fixture_manifest_id=loaded.manifest.id,
            fixture_manifest_sha256=loaded.sha256,
            fixture_manifest=loaded.document,
            fixture_summary=fixture_summary(loaded.manifest),
            suites={name: suites[name] for name in SUITES if name in suites},
        ),
    )
    return _finish(out, names, errors, log)


def _finish(
    out: Path, ran: Sequence[str], errors: Mapping[str, str], log: Callable[[str], None]
) -> RunResult:
    """Evaluate the gates from the files in ``out``, render the reports and decide the exit."""
    gates = evaluate_gates(load_evidence(out).tables)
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
    log(f"Report: {reports.html}")
    exit_code = EXIT_SUITE_ERROR if errors else EXIT_GATE_NOT_PASSED if not_passed else EXIT_PASSED
    return RunResult(exit_code, gates, tuple(ran), dict(errors), reports)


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
        help="a small fixed subset of the cases, a few minutes (the default)",
    )
    mode.add_argument("--full", action="store_true", help="every declared case")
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
        choices=[*SUITES, *PLANNED],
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
    for name in arguments.only:
        if name in PLANNED:
            parser.error(
                f"the suite {name!r} is not available yet: {PLANNED[name]}. Its gates are "
                "reported as not measured."
            )
    if arguments.report_only:
        if not arguments.out.is_dir():
            parser.error(f"--report-only needs an existing evidence directory; got {arguments.out}")
        return _finish(arguments.out, (), {}, print).exit_code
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
