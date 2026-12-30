"""Builds the content of a report from an evidence set.

:func:`build_document` turns an :class:`~mri_robot_core.reporting.evidence.Evidence` into a
:class:`Document`: sections made of paragraphs, tables, charts and folded detail. The HTML
and the Markdown report are two renderings of that one document, so they cannot disagree.

Rules the builder keeps
-----------------------
* Every number shown comes from the evidence: a table row, the environment manifest, the
  run manifest. The builder holds no measured value of its own.
* A section whose table is absent says that it was not measured and shows no number.
* Results come first and failures are listed openly, before any folded detail.
* A value that does not apply is shown as a dash, never as zero.

Display units: millimetres, degrees and milliseconds for people; the tables themselves stay
in metres, radians and seconds.
"""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

from mri_robot_core.reporting.evidence import Evidence, FailureScenario
from mri_robot_core.reporting.gates import (
    GateResult,
    GateStatus,
    evaluate_gates,
    format_gate_value,
    gate_counts,
)
from mri_robot_core.reporting.plots import (
    CaseErrors,
    PairedErrors,
    SequenceBars,
    TimingSamples,
    case_error_chart,
    paired_error_chart,
    timing_chart,
    tracking_sequence_chart,
    uncertainty_chart,
)
from mri_robot_core.reporting.statistics import PERCENTILE_MIN_SAMPLES, Summary, summarize
from mri_robot_core.reporting.tables import (
    FULL_STACK_FILE,
    GUARD_FILE,
    NUMERICAL_FILE,
    PERFORMANCE_FILE,
    REGISTRATION_FILE,
    ROBOT_FILE,
    TRACKING_FILE,
    VALIDITY_FILE,
    PerformanceRow,
    RegistrationRow,
    RobotRow,
    StackCheckRow,
    TrackingRow,
)

__all__ = [
    "Block",
    "Column",
    "Document",
    "Figure",
    "Fold",
    "Paragraph",
    "Raw",
    "ReportSubject",
    "Section",
    "Subheading",
    "Table",
    "build_document",
]

DASH: Final = "\u2013"
"""Shown where a value does not apply or was not measured."""

_NOT_CLINICAL: Final = "They are not clinical validation."


# --------------------------------------------------------------------------------------
# Document model
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ReportSubject:
    """What a report is about.

    ``kind`` is ``benchmark`` for an evidence set written by the benchmark suites and
    ``project`` for the stored results of one project. ``data_origin`` says whether the
    data behind the results is ``synthetic`` (generated fixtures), ``imported`` (images
    brought in by a user, for which no ground truth exists) or ``mixed``.
    """

    kind: Literal["benchmark", "project"] = "benchmark"
    title: str = "CortexNav benchmark report"
    identifier: str = ""
    data_origin: Literal["synthetic", "imported", "mixed"] = "synthetic"


@dataclass(frozen=True)
class Paragraph:
    """Text. ``role`` is ``text``, ``lead`` (the first thing to read), ``absent`` (the
    section has no data) or ``failure`` (something did not meet its requirement)."""

    text: str
    role: Literal["text", "lead", "absent", "failure"] = "text"


@dataclass(frozen=True)
class Subheading:
    """A heading inside a section."""

    text: str


@dataclass(frozen=True)
class Column:
    """A table column. ``kind`` is ``text``, ``number`` (right-aligned, tabular figures) or
    ``status``. A status cell is ``<state>|<word>`` with the state ``ok``, ``bad`` or
    ``none``; it is shown as the word with the icon of its state."""

    title: str
    kind: Literal["text", "number", "status"] = "text"


@dataclass(frozen=True)
class Table:
    """A table with a caption that states the unit, the sample and the source.

    A cell may hold a second line after a line break; it is shown smaller under the first.
    ``summary`` marks tables that also go into the Markdown summary.
    """

    caption: str
    columns: tuple[Column, ...]
    rows: tuple[tuple[str, ...], ...]
    summary: bool = False


@dataclass(frozen=True)
class Figure:
    """A chart as inline SVG, with its caption."""

    svg: str
    caption: str


@dataclass(frozen=True)
class Raw:
    """Preformatted text, such as a configuration file."""

    text: str


@dataclass(frozen=True)
class Fold:
    """Detail that is folded on screen and expanded in print."""

    title: str
    blocks: tuple[Paragraph | Subheading | Table | Figure | Raw, ...]


Block = Paragraph | Subheading | Table | Figure | Raw | Fold


@dataclass(frozen=True)
class Section:
    """A numbered part of the report."""

    id: str
    title: str
    blocks: tuple[Block, ...]


@dataclass(frozen=True)
class Document:
    """A whole report, ready to be rendered.

    ``commands`` are the command lines that produced the evidence, as the run manifest
    recorded them; empty when there is no run manifest.
    """

    title: str
    subtitle: str
    statement: str
    sections: tuple[Section, ...]
    gates: tuple[GateResult, ...]
    commands: tuple[str, ...] = ()


# --------------------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------------------


def _fixed(value: float | None, factor: float, digits: int) -> str:
    return DASH if value is None else f"{factor * value:.{digits}f}"


def _mm(value_m: float | None) -> str:
    return _fixed(value_m, 1000.0, 3)


def _deg(value_rad: float | None) -> str:
    return _fixed(value_rad, 180.0 / math.pi, 3)


def _ms(value_s: float | None) -> str:
    return _fixed(value_s, 1000.0, 2)


def _seconds(value_s: float | None) -> str:
    return _fixed(value_s, 1.0, 2)


def _sci(value: float | None) -> str:
    return DASH if value is None else f"{value:.2e}"


def _count(value: int | None) -> str:
    return DASH if value is None else str(value)


def _text(value: object) -> str:
    return DASH if value is None or value == "" else str(value)


def _yes_no(value: bool | None) -> str:
    return DASH if value is None else ("yes" if value else "no")


def _values(items: Sequence[Any], get: Callable[[Any], float | None]) -> list[float]:
    return [value for item in items if (value := get(item)) is not None]


def _stat_cells(summary: Summary, fmt: Callable[[float | None], str]) -> tuple[str, ...]:
    """Median, p95, minimum and maximum of a summary, formatted."""
    return (fmt(summary.median), fmt(summary.p95), fmt(summary.minimum), fmt(summary.maximum))


def _triple(summary: Summary, fmt: Callable[[float | None], str]) -> str:
    """Median, p95 and maximum of a summary in one cell."""
    return " / ".join((fmt(summary.median), fmt(summary.p95), fmt(summary.maximum)))


def _worst(summary: Summary, fmt: Callable[[float | None], str]) -> str:
    return ", ".join(f"{case.case_id} ({fmt(case.value)})" for case in summary.worst) or DASH


_P95_NOTE: Final = (
    f"p95 is given from {PERCENTILE_MIN_SAMPLES} values on; below that the maximum stands "
    "for the tail."
)


# --------------------------------------------------------------------------------------
# Test conditions
# --------------------------------------------------------------------------------------


def _known(environment: Mapping[str, Any], path: str) -> str:
    """Value at a dotted path of the environment manifest, or ``unknown`` with the reason."""
    node: Any = environment
    for part in path.split("."):
        node = node.get(part) if isinstance(node, Mapping) else None
    if node is None:
        reason = environment.get("unknown", {}).get(path)
        return f"unknown ({reason})" if reason else "unknown"
    return str(node)


def _environment_rows(environment: Mapping[str, Any]) -> list[tuple[str, str]]:
    def known(path: str) -> str:
        return _known(environment, path)

    memory = environment.get("memory", {}).get("total_bytes")
    packages = environment.get("python", {}).get("packages", {})
    wsl = environment.get("os", {}).get("wsl")
    dirty = environment.get("source", {}).get("dirty")
    changed = environment.get("source", {}).get("changed_paths")
    discipline = environment.get("clock", {}).get("discipline", {})
    rate = discipline.get("disciplined_rate_error_ppm")
    tree = {True: f"with uncommitted changes in {changed} paths", False: "clean tree"}.get(
        dirty, known("source.dirty")
    )
    clock = f"{known('clock.monotonic_source')} for every duration and age"
    if rate is not None:
        state = "within" if discipline.get("nominal") else "outside"
        clock += (
            f"; the kernel steers ordinary monotonic time by {rate:.1f} ppm, {state} the "
            "range of normal time synchronisation"
        )
    return [
        ("Environment recorded", known("collected_utc")),
        (
            "Processor",
            f"{known('cpu.model')}, {known('cpu.logical_threads')} threads",
        ),
        (
            "Memory",
            known("memory.total_bytes")
            if memory is None
            else f"{memory / 2**30:.1f} GiB ({memory} bytes)",
        ),
        (
            "Operating system",
            f"{known('os.distribution.name')} {known('os.distribution.version_id')}, kernel "
            f"{known('os.kernel_release')}"
            + {True: ", under WSL", False: ""}.get(wsl, ", WSL unknown"),
        ),
        ("Graphics processor", f"{known('gpu.name')}; not used by the benchmarks"),
        ("Python", f"{known('python.version')} ({known('python.implementation')})"),
        (
            "Libraries",
            ", ".join(
                f"{name} {version if version is not None else 'not installed'}"
                for name, version in packages.items()
            )
            or "unknown",
        ),
        ("Source commit", f"{known('source.commit')}, {tree}"),
        ("Clock", clock),
    ]


def _conditions(evidence: Evidence, subject: ReportSubject) -> Section:
    blocks: list[Block] = []
    rows: list[tuple[str, str]] = []
    if subject.identifier:
        rows.append(("Project" if subject.kind == "project" else "Subject", subject.identifier))
    if evidence.environment is not None:
        rows.extend(_environment_rows(evidence.environment))
    run = evidence.run
    if run is not None:
        rows.append(
            (
                "Fixture manifest",
                f"{run.fixture_manifest_id}, SHA-256 {run.fixture_manifest_sha256}",
            )
        )
        rows.extend(run.fixture_summary.items())
    if rows:
        blocks.append(
            Table(
                "Machine, software and fixtures behind the results in this report",
                (Column("Item"), Column("Value")),
                tuple(rows),
                summary=True,
            )
        )
    if evidence.environment is None:
        blocks.append(
            Paragraph("The machine and software were not recorded with these results.", "absent")
        )
    if run is not None and run.suites:
        blocks.append(
            Table(
                "Benchmark suites that produced the tables, as last run",
                (
                    Column("Suite"),
                    Column("Mode"),
                    Column("Started (UTC)"),
                    Column("Duration (s)", "number"),
                    Column("Cases"),
                    Column("Commit"),
                    Column("Command"),
                ),
                tuple(
                    (
                        item.suite,
                        item.mode,
                        item.started_utc,
                        _seconds(item.duration_s),
                        ", ".join(f"{count} {kind}" for kind, count in item.cases.items()) or DASH,
                        _text(item.commit[:12] if item.commit else None)
                        + (" + changes" if item.dirty else ""),
                        item.command,
                    )
                    for item in run.suites.values()
                    if not item.blocked
                ),
                summary=True,
            )
        )
        blocks.extend(
            Paragraph(f"The {name} suite did not run: {reason}", "absent")
            for name, reason in evidence.blocked_suites().items()
        )
        notes = [note for item in run.suites.values() for note in item.notes]
        blocks.extend(Paragraph(note) for note in dict.fromkeys(notes))
    elif subject.kind == "benchmark":
        blocks.append(
            Paragraph("No record of the benchmark run is in this evidence set.", "absent")
        )
    for name, problem in evidence.problems.items():
        blocks.append(Paragraph(f"{name} was present but could not be used. {problem}", "failure"))
    return Section("conditions", "What was measured, and on what", tuple(blocks))


# --------------------------------------------------------------------------------------
# Gates
# --------------------------------------------------------------------------------------

_COMPARISON: Final = {"<": "<", "<=": "\u2264", ">=": "\u2265"}
_STATUS_WORD: Final = {
    GateStatus.PASSED: "ok|passed",
    GateStatus.FAILED: "bad|failed",
    GateStatus.NOT_MEASURED: "none|not measured",
}


def _gate_section(gates: Sequence[GateResult]) -> Section:
    counts = gate_counts(gates)
    blocks: list[Block] = [
        Paragraph(
            f"{counts['passed']} of {len(gates)} gates passed, {counts['failed']} failed and "
            f"{counts['not_measured']} were not measured. A gate without a measurement is "
            "not counted as passed.",
            "lead",
        )
    ]
    for gate in gates:
        if gate.status is GateStatus.FAILED:
            measured = format_gate_value(gate.measured, gate.display) or "no finite value"
            blocks.append(
                Paragraph(
                    f"Failed: {gate.title}. Measured {measured}; required "
                    f"{_COMPARISON[gate.comparison]} "
                    f"{format_gate_value(gate.threshold, gate.display)}. {gate.detail}",
                    "failure",
                )
            )
    blocks.append(
        Table(
            "Acceptance gates on the declared synthetic fixtures: measured value, limit, "
            "number of cases and the table the measurement comes from",
            (
                Column("Gate"),
                Column("Measured", "number"),
                Column("Limit", "number"),
                Column("Cases", "number"),
                Column("Result", "status"),
                Column("Source and detail"),
            ),
            tuple(
                (
                    f"{gate.title}\n{gate.requirement}",
                    (format_gate_value(gate.measured, gate.display) or DASH) + f"\n{gate.quantity}",
                    f"{_COMPARISON[gate.comparison]} "
                    f"{format_gate_value(gate.threshold, gate.display)}",
                    str(gate.sample_count) if gate.sample_count else DASH,
                    _STATUS_WORD[gate.status],
                    f"{gate.source_file}\n{gate.detail}",
                )
                for gate in gates
            ),
            summary=True,
        )
    )
    return Section("gates", "Acceptance gates", tuple(blocks))


# --------------------------------------------------------------------------------------
# Numerical correctness
# --------------------------------------------------------------------------------------


def _absent(what: str, file_name: str, reason: str = "") -> Paragraph:
    text = f"Not measured. {what} ({file_name} is not in this evidence set.)"
    return Paragraph(f"{text} {reason}" if reason else text, "absent")


def _numerical_section(evidence: Evidence) -> Section:
    rows = evidence.tables.numerical
    if rows is None:
        return Section(
            "numerical",
            "Numerical correctness",
            (_absent("No coordinate or import check has been recorded.", NUMERICAL_FILE),),
        )
    blocks: list[Block] = []
    for suite, title, lead in (
        (
            "coordinate_algebra",
            "Coordinate algebra",
            "Inverse, composition, unit and axis conversions and frame-graph chains of the "
            "coordinate library, compared with a reference computed separately in extended "
            "precision.",
        ),
        (
            "import_equivalence",
            "Image import",
            "Where the importers place landmarks of matched NIfTI and DICOM files, compared "
            "with each other and with the analytic definition of the grid the files were "
            "written on.",
        ),
        (
            "import_fixture",
            "Import fixture files",
            "The same files read by a library that shares no reader with the importers, "
            "compared with the analytic definition. These rows show that the files mean "
            "what the definition says; they are not a statement about the importers and "
            "take no part in a gate.",
        ),
    ):
        selected = [row for row in rows if row.suite == suite]
        if not selected and suite == "import_fixture":
            continue
        blocks.append(Subheading(title))
        if not selected:
            blocks.append(
                Paragraph(f"Not measured. No {title.lower()} check is in the table.", "absent")
            )
            continue
        blocks.append(Paragraph(lead))
        blocks.append(
            Table(
                f"{title}: largest error of each check, in metres; n = {len(selected)} checks "
                f"over {sum(row.sample_count for row in selected)} points ({NUMERICAL_FILE})",
                (
                    Column("Check"),
                    Column("Case"),
                    Column("Points", "number"),
                    Column("Largest error (m)", "number"),
                    Column("Coordinate scale (m)", "number"),
                    Column("Detail"),
                ),
                tuple(
                    (
                        row.check,
                        row.case_id,
                        str(row.sample_count),
                        _sci(row.max_error_m),
                        _fixed(row.scale_m, 1.0, 3),
                        _text(row.detail),
                    )
                    for row in selected
                ),
            )
        )
    return Section("numerical", "Numerical correctness", tuple(blocks))


# --------------------------------------------------------------------------------------
# Registration
# --------------------------------------------------------------------------------------

_POINT_GROUPS: Final = (
    ("noiseless", "Noiseless"),
    ("noisy", "Measurement noise"),
    ("outlier_ordinary", "Outliers, ordinary fit"),
    ("outlier_robust", "Outliers, robust fit"),
    ("degenerate", "Degenerate fixtures"),
    ("project", "Project registrations"),
)


def _seed_label(row: RegistrationRow) -> str:
    return row.case_id if row.seed is None else f"seed {row.seed}"


def _status_cell(row: RegistrationRow) -> str:
    """Status in words, with the failure code on a second line when there is one."""
    status = row.status.replace("_", " ")
    return f"{status}\n{row.failure_code}" if row.failure_code else status


def _registration_case_rows(rows: Sequence[RegistrationRow]) -> tuple[tuple[str, ...], ...]:
    return tuple(
        (
            f"{row.case_id}\n{_text(row.method).replace('_', ' ')}",
            _status_cell(row),
            f"{_count(row.inlier_count)} / {_count(row.pair_count)}",
            _mm(row.fre_rms_m),
            _mm(row.tre_rms_m),
            _mm(row.tre_median_m),
            _mm(row.tre_max_m),
            _deg(row.rotation_error_rad),
            _ms(row.wall_time_s),
        )
        for row in rows
    )


_CASE_COLUMNS: Final = (
    Column("Case and method"),
    Column("Status"),
    Column("Inliers / pairs", "number"),
    Column("FRE (mm)", "number"),
    Column("TRE RMS (mm)", "number"),
    Column("TRE median (mm)", "number"),
    Column("TRE max (mm)", "number"),
    Column("Rotation error (deg)", "number"),
    Column("Time (ms)", "number"),
)


def _point_blocks(rows: Sequence[RegistrationRow], gates: Mapping[str, GateResult]) -> list[Block]:
    blocks: list[Block] = [Subheading("Point registration")]
    if not rows:
        blocks.append(Paragraph("Not measured. No point registration is in the table.", "absent"))
        return blocks
    blocks.append(
        Paragraph(
            "The transform is estimated from fiducial pairs only. The error is then measured "
            "at independent targets that took no part in the fit, by applying the returned "
            "transform to their true image positions. Fiducial registration error (FRE) is "
            "the residual of the fit itself and is listed beside it for comparison."
        )
    )
    summary_rows: list[tuple[str, ...]] = []
    for group, title in _POINT_GROUPS:
        selected = [row for row in rows if row.group == group]
        if not selected:
            continue
        invalid = [row for row in selected if row.status != "valid"]
        tre = summarize(
            _values(selected, lambda row: row.tre_rms_m),
            [row.case_id for row in selected if row.tre_rms_m is not None],
            failures=sum(row.tre_rms_m is None for row in selected),
        )
        fre = summarize(_values(selected, lambda row: row.fre_rms_m))
        wall = summarize(_values(selected, lambda row: row.wall_time_s))
        summary_rows.append(
            (
                title,
                str(len(selected)),
                str(len(invalid)),
                *_stat_cells(tre, _mm),
                _worst(tre, _mm),
                _mm(fre.median),
                _ms(wall.median),
            )
        )
    blocks.append(
        Table(
            "Point registration by fixture: RMS error at the independent targets of each "
            "case, in millimetres, with the median fiducial residual (FRE) and the median "
            "wall time beside it. A case reported as not valid is included with the error "
            f"it left. {_P95_NOTE} ({REGISTRATION_FILE})",
            (
                Column("Fixture"),
                Column("Cases", "number"),
                Column("Not valid", "number"),
                Column("Median (mm)", "number"),
                Column("p95 (mm)", "number"),
                Column("Min (mm)", "number"),
                Column("Max (mm)", "number"),
                Column("Worst cases"),
                Column("FRE (mm)", "number"),
                Column("Time (ms)", "number"),
            ),
            tuple(summary_rows),
            summary=True,
        )
    )
    expected_valid = [
        row
        for row in rows
        if row.group in ("noiseless", "noisy", "outlier_robust") and row.status != "valid"
    ]
    for row in expected_valid:
        blocks.append(
            Paragraph(
                f"No valid result: {row.case_id} ({row.group}) ended as {row.status}"
                + (f", {row.failure_code}" if row.failure_code else "")
                + (f". {row.detail}" if row.detail else "."),
                "failure",
            )
        )
    noisy = [row for row in rows if row.group == "noisy"]
    if noisy:
        gate = gates["point_noisy"]
        targets = next((row.tre_count for row in noisy if row.tre_count), None)
        blocks.append(
            Figure(
                case_error_chart(
                    [
                        CaseErrors(
                            _seed_label(row),
                            None if row.tre_rms_m is None else 1000.0 * row.tre_rms_m,
                            None if row.tre_median_m is None else 1000.0 * row.tre_median_m,
                            None if row.tre_max_m is None else 1000.0 * row.tre_max_m,
                            note="" if row.tre_rms_m is not None else row.status,
                        )
                        for row in noisy
                    ],
                    unit="mm",
                    quantity="Error at the held-out targets of each seed",
                    mark_name="RMS over the targets",
                    range_name="median to maximum over the targets",
                    gate=1000.0 * gate.threshold,
                    gate_text=f"gate {format_gate_value(gate.threshold, gate.display)}",
                    description="Held-out target error of every noisy point registration seed",
                ),
                f"Point registration with measurement noise: error at {_text(targets)} held-out "
                f"targets for each of {len(noisy)} seeds, in millimetres. The gate applies to "
                "the median over seeds of the RMS values.",
            )
        )
    ordinary = {row.seed: row for row in rows if row.group == "outlier_ordinary"}
    robust = {row.seed: row for row in rows if row.group == "outlier_robust"}
    shared = [seed for seed in robust if seed in ordinary]
    if shared:
        blocks.append(
            Figure(
                paired_error_chart(
                    [
                        PairedErrors(
                            _seed_label(robust[seed]),
                            None if (value := ordinary[seed].tre_rms_m) is None else 1000.0 * value,
                            None if (value := robust[seed].tre_rms_m) is None else 1000.0 * value,
                        )
                        for seed in shared
                    ],
                    unit="mm",
                    quantity="RMS error at the held-out targets",
                    reference_name="ordinary least-squares fit",
                    improved_name="robust fit",
                    description="Robust against ordinary fit on fiducials with gross outliers",
                ),
                f"Fiducials with gross outliers: RMS error at the held-out targets of the "
                f"ordinary and the robust fit for each of {len(shared)} seeds, in millimetres "
                "on a logarithmic axis. The ordinary fit is shown for comparison even where "
                "the registration reported it as unusable.",
            )
        )
    degenerate = [row for row in rows if row.group == "degenerate"]
    if degenerate:
        blocks.append(
            Table(
                f"Degenerate fiducial sets and what the registration did with them; "
                f"n = {len(degenerate)} fixtures ({REGISTRATION_FILE})",
                (
                    Column("Case and method"),
                    Column("Status"),
                    Column("Transform returned"),
                    Column("Result", "status"),
                    Column("Detail"),
                ),
                tuple(
                    (
                        f"{row.case_id}\n{_text(row.method).replace('_', ' ')}",
                        _status_cell(row),
                        _yes_no(row.transform_returned),
                        "ok|rejected" if row.status != "valid" else "bad|accepted",
                        _text(row.detail),
                    )
                    for row in degenerate
                ),
            )
        )
    blocks.append(
        Fold(
            f"Every point registration case ({len(rows)} rows)",
            (
                Table(
                    "Point registration, one row per case or seed: fiducial residual (FRE), "
                    "error at the independent targets (TRE), rotation error against the true "
                    f"transform and wall time ({REGISTRATION_FILE})",
                    _CASE_COLUMNS,
                    _registration_case_rows(rows),
                ),
            ),
        )
    )
    return blocks


def _image_blocks(rows: Sequence[RegistrationRow], gates: Mapping[str, GateResult]) -> list[Block]:
    blocks: list[Block] = [Subheading("Image registration")]
    if not rows:
        blocks.append(Paragraph("Not measured. No image registration is in the table.", "absent"))
        return blocks
    inside = [row for row in rows if row.group == "capture_range"]
    blocks.append(
        Paragraph(
            "Each case renders the phantom twice with a known rigid displacement between the "
            "two images and registers the moving image to the fixed one. The error is the "
            "distance, at landmarks the registration never saw, between where the returned "
            "transform puts them and where they truly are."
        )
    )
    if inside:
        gate = gates["image_registration"]
        landmark = summarize(
            _values(inside, lambda row: row.tre_median_m),
            [row.case_id for row in inside if row.tre_median_m is not None],
            failures=sum(row.tre_median_m is None for row in inside),
        )
        wall = summarize(_values(inside, lambda row: row.wall_time_s))
        blocks.append(
            Table(
                "Image registration inside the capture range: median landmark error of each "
                "case, in millimetres. A case reported as not valid is included with the "
                f"error it left. {_P95_NOTE} ({REGISTRATION_FILE})",
                (
                    Column("Cases", "number"),
                    Column("Not valid", "number"),
                    Column("Median (mm)", "number"),
                    Column("p95 (mm)", "number"),
                    Column("Min (mm)", "number"),
                    Column("Max (mm)", "number"),
                    Column("Worst cases"),
                    Column("Median wall time (s)", "number"),
                    Column("Max wall time (s)", "number"),
                ),
                (
                    (
                        str(len(inside)),
                        str(sum(row.status != "valid" for row in inside)),
                        *_stat_cells(landmark, _mm),
                        _worst(landmark, _mm),
                        _seconds(wall.median),
                        _seconds(wall.maximum),
                    ),
                ),
                summary=True,
            )
        )
        for row in inside:
            if row.status != "valid":
                blocks.append(
                    Paragraph(
                        f"Not valid: {row.case_id} ended as {row.status}"
                        + (f", {row.failure_code}" if row.failure_code else "")
                        + (f". {row.detail}" if row.detail else "."),
                        "failure",
                    )
                )
        blocks.append(
            Figure(
                case_error_chart(
                    [
                        CaseErrors(
                            row.case_id,
                            None if row.tre_median_m is None else 1000.0 * row.tre_median_m,
                            None if row.tre_median_m is None else 1000.0 * row.tre_median_m,
                            None if row.tre_max_m is None else 1000.0 * row.tre_max_m,
                            highlighted=row.group == "capture_range",
                            note=""
                            if row.group == "capture_range" and row.status == "valid"
                            else row.status.replace("_", " "),
                        )
                        for row in rows
                    ],
                    unit="mm, logarithmic",
                    quantity="Error at the independent landmarks of each case",
                    mark_name="median over the landmarks",
                    range_name="to the maximum over the landmarks",
                    gate=1000.0 * gate.threshold,
                    gate_text=f"gate {format_gate_value(gate.threshold, gate.display)}",
                    description="Landmark error of every image registration case",
                    log=True,
                ),
                f"Image registration: landmark error of each of {len(rows)} cases, in "
                "millimetres on a logarithmic axis. Hollow squares are cases outside the "
                "documented capture range, to which the gate does not apply; a status beside "
                "a row is what the registration reported when it was not valid.",
            )
        )
    blocks.append(
        Table(
            f"Image registration, one row per case; n = {len(rows)}. Applied is the true "
            "rotation and shift between the two images; the errors are over the landmarks of "
            f"the case ({REGISTRATION_FILE})",
            (
                Column("Case"),
                Column("Capture range"),
                Column("Contrast"),
                Column("Applied (deg)", "number"),
                Column("Applied (mm)", "number"),
                Column("Status"),
                Column("Landmarks", "number"),
                Column("Median (mm)", "number"),
                Column("Max (mm)", "number"),
                Column("Rotation error (deg)", "number"),
                Column("Time (s)", "number"),
            ),
            tuple(
                (
                    row.case_id,
                    "inside" if row.group == "capture_range" else "outside",
                    _text(row.modality),
                    _fixed(row.applied_rotation_rad, 180.0 / math.pi, 1),
                    _fixed(row.applied_translation_m, 1000.0, 1),
                    row.status.replace("_", " "),
                    _count(row.tre_count),
                    _mm(row.tre_median_m),
                    _mm(row.tre_max_m),
                    _deg(row.rotation_error_rad),
                    _seconds(row.wall_time_s),
                )
                for row in rows
            ),
        )
    )
    return blocks


def _registration_section(evidence: Evidence, gates: Mapping[str, GateResult]) -> Section:
    rows = evidence.tables.registration
    if rows is None:
        return Section(
            "registration",
            "Registration accuracy",
            (_absent("No registration result has been recorded.", REGISTRATION_FILE),),
        )
    blocks = _point_blocks([row for row in rows if row.kind == "point"], gates)
    blocks.extend(_image_blocks([row for row in rows if row.kind == "image"], gates))
    return Section("registration", "Registration accuracy", tuple(blocks))


# --------------------------------------------------------------------------------------
# Tracking
# --------------------------------------------------------------------------------------

_UNCERTAINTY_EDGES_M: Final = (0.0, 0.0001, 0.0002, 0.0003, 0.0005, math.inf)


def _by_sequence(rows: Sequence[TrackingRow]) -> dict[str, list[TrackingRow]]:
    grouped: dict[str, list[TrackingRow]] = {}
    for row in rows:
        grouped.setdefault(row.sequence_id, []).append(row)
    return grouped


def _sequence_table(grouped: Mapping[str, Sequence[TrackingRow]]) -> Table:
    body: list[tuple[str, ...]] = []
    for sequence_id, rows in grouped.items():
        accepted = [row for row in rows if row.accepted]
        reasons = Counter(row.validity_reason for row in rows if not row.accepted)
        translation = summarize(_values(accepted, lambda row: row.translation_error_m))
        rotation = summarize(_values(accepted, lambda row: row.rotation_error_rad))
        phantom = summarize(_values(accepted, lambda row: row.phantom_error_m))
        body.append(
            (
                sequence_id + ("\nclean" if rows[0].clean else "\nstressed"),
                str(len(rows)),
                str(sum(row.declared_visible for row in rows)),
                str(len(accepted)),
                str(sum(row.declared_visible and not row.accepted for row in rows)),
                _triple(translation, _mm),
                _triple(rotation, _deg),
                _triple(phantom, _mm),
                ", ".join(f"{count} {reason}" for reason, count in sorted(reasons.items()))
                or "none",
                str(sum(not row.tracking_usable for row in rows)),
            )
        )
    return Table(
        "Tracking by sequence. Errors are over the accepted frames, as median / p95 / maximum; "
        "position is the error of the board origin and phantom that of the phantom origin. "
        "Visible counts the frames the fixture declares visible, the only ones the accuracy "
        "limits apply to; Missed counts those of them that were not accepted. A partly "
        "covered board can still give an accepted pose, so Accepted may exceed Visible. "
        f"{_P95_NOTE} ({TRACKING_FILE})",
        (
            Column("Sequence"),
            Column("Frames", "number"),
            Column("Visible", "number"),
            Column("Accepted", "number"),
            Column("Missed", "number"),
            Column("Position (mm)", "number"),
            Column("Orientation (deg)", "number"),
            Column("Phantom (mm)", "number"),
            Column("Rejected"),
            Column("Not usable", "number"),
        ),
        tuple(body),
        summary=True,
    )


def _uncertainty_table(rows: Sequence[TrackingRow]) -> Table:
    body: list[tuple[str, ...]] = []
    edges = _UNCERTAINTY_EDGES_M
    for low, high in itertools.pairwise(edges):
        selected = [
            row
            for row in rows
            if row.predicted_phantom_std_m is not None
            and row.phantom_error_m is not None
            and low <= row.predicted_phantom_std_m < high
        ]
        label = (
            f"{1000.0 * low:.1f} to {1000.0 * high:.1f}"
            if math.isfinite(high)
            else f"over {1000.0 * low:.1f}"
        )
        if not selected:
            body.append((label, "0", DASH, DASH, DASH, DASH))
            continue
        predicted = [row.predicted_phantom_std_m or 0.0 for row in selected]
        observed = [row.phantom_error_m or 0.0 for row in selected]
        within = sum(o <= 2.0 * p for o, p in zip(observed, predicted, strict=True))
        body.append(
            (
                label,
                str(len(selected)),
                _mm(math.sqrt(sum(value**2 for value in predicted) / len(predicted))),
                _mm(math.sqrt(sum(value**2 for value in observed) / len(observed))),
                f"{100.0 * within / len(selected):.0f}",
                _mm(max(observed)),
            )
        )
    return Table(
        "Predicted against observed error at the phantom origin, for every frame that gave a "
        f"pose, accepted or rejected, grouped by the predicted value ({TRACKING_FILE})",
        (
            Column("Predicted (mm)"),
            Column("Frames", "number"),
            Column("Predicted RMS (mm)", "number"),
            Column("Observed RMS (mm)", "number"),
            Column("Within twice the prediction (%)", "number"),
            Column("Largest error (mm)", "number"),
        ),
        tuple(body),
        summary=True,
    )


def _tracking_section(evidence: Evidence, gates: Mapping[str, GateResult]) -> Section:
    rows = evidence.tables.tracking
    lapses = evidence.tables.validity
    blocks: list[Block] = []
    if rows is None:
        blocks.append(_absent("No tracking result has been recorded.", TRACKING_FILE))
    elif not rows:
        blocks.append(Paragraph("Not measured. The tracking table holds no frame.", "absent"))
    else:
        grouped = _by_sequence(rows)
        blocks.append(
            Paragraph(
                "Each sequence is a set of camera images rendered from known board poses. The "
                "tracker sees the images and the calibration only. Afterwards each frame's "
                "pose is compared with the true pose. Every frame is kept in the counts, "
                "including dropped, hidden and rejected ones."
            )
        )
        blocks.append(_sequence_table(grouped))
        gate = gates["tracking_clean_translation"]
        bars = []
        for sequence_id, items in grouped.items():
            accepted = [row for row in items if row.accepted]
            error = summarize(_values(accepted, lambda row: row.translation_error_m))
            dropped = sum(row.dropped for row in items)
            bars.append(
                SequenceBars(
                    sequence_id,
                    items[0].clean,
                    None if error.median is None else 1000.0 * error.median,
                    None if error.p95 is None else 1000.0 * error.p95,
                    None if error.maximum is None else 1000.0 * error.maximum,
                    len(accepted),
                    len(items) - len(accepted) - dropped,
                    dropped,
                )
            )
        blocks.append(
            Figure(
                tracking_sequence_chart(
                    bars,
                    unit="mm",
                    quantity="Position error of accepted frames",
                    gate=1000.0 * gate.threshold,
                    gate_text=f"gate {format_gate_value(gate.threshold, gate.display)}",
                    description="Tracking error and frame outcomes for every sequence",
                ),
                f"Tracking for each of {len(grouped)} sequences ({len(rows)} frames). Left: "
                "position error of the accepted frames in millimetres on a logarithmic axis; "
                "the gate applies to the median over the clean sequences. Right: what became "
                "of each frame.",
            )
        )
        posed = [
            row
            for row in rows
            if row.predicted_phantom_std_m is not None and row.phantom_error_m is not None
        ]
        if posed:
            blocks.append(Subheading("Predicted and observed uncertainty"))
            blocks.append(
                Figure(
                    uncertainty_chart(
                        [1000.0 * (row.predicted_phantom_std_m or 0.0) for row in posed],
                        [1000.0 * (row.phantom_error_m or 0.0) for row in posed],
                        [row.accepted for row in posed],
                        unit="mm",
                        limit=None,
                        limit_text="",
                        description="Observed tracking error against the predicted uncertainty",
                    ),
                    f"Observed error against the tracker's own prediction for {len(posed)} "
                    "frames with a pose, in millimetres on logarithmic axes.",
                )
            )
            blocks.append(_uncertainty_table(posed))
        blocks.append(
            Fold(
                f"Frames that were not accepted ({sum(not row.accepted for row in rows)} rows)",
                (
                    Table(
                        "Every frame the tracker did not accept, with the error of its pose "
                        f"where it had one ({TRACKING_FILE})",
                        (
                            Column("Sequence"),
                            Column("Frame", "number"),
                            Column("Declared visible"),
                            Column("Reason"),
                            Column("Position error (mm)", "number"),
                            Column("Phantom error (mm)", "number"),
                            Column("Predicted (mm)", "number"),
                            Column("Usable after it"),
                            Column("Age of last accepted (ms)", "number"),
                        ),
                        tuple(
                            (
                                row.sequence_id,
                                str(row.frame_index),
                                _yes_no(row.declared_visible),
                                row.validity_reason,
                                _mm(row.translation_error_m),
                                _mm(row.phantom_error_m),
                                _mm(row.predicted_phantom_std_m),
                                _yes_no(row.tracking_usable),
                                _fixed(row.accepted_age_s, 1000.0, 1),
                            )
                            for row in rows
                            if not row.accepted
                        ),
                    ),
                ),
            )
        )
    blocks.append(Subheading("Loss of validity in real time"))
    if lapses is None:
        blocks.append(_absent("No real-time replay has been recorded.", VALIDITY_FILE))
    elif not lapses:
        blocks.append(
            Paragraph(
                "Not measured. The real-time replays that were run observed no loss of validity.",
                "absent",
            )
        )
    else:
        blocks.append(
            Paragraph(
                "Sequences are replayed at the camera cadence while the tracking state is "
                "polled. Each row is one moment at which tracking stopped being usable: the "
                "age of the newest accepted frame at the last poll that found it usable and "
                "at the first that did not, and the error raised when the pose was asked for."
            )
        )
        blocks.append(
            Table(
                f"Losses of tracking validity observed in real time; n = {len(lapses)} "
                f"({VALIDITY_FILE})",
                (
                    Column("Sequence"),
                    Column("Reason"),
                    Column("Age limit (ms)", "number"),
                    Column("Last usable at age (ms)", "number"),
                    Column("First not usable at age (ms)", "number"),
                    Column("Error when asked for the pose"),
                    Column("Poll interval (ms)", "number"),
                ),
                tuple(
                    (
                        row.sequence_id,
                        row.reason_code,
                        _fixed(row.max_age_s, 1000.0, 0),
                        _fixed(row.last_usable_age_s, 1000.0, 1),
                        _fixed(row.first_unusable_age_s, 1000.0, 1),
                        _text(row.require_valid_code),
                        _fixed(row.poll_interval_s, 1000.0, 1),
                    )
                    for row in lapses
                ),
                summary=True,
            )
        )
    return Section("tracking", "Tracking performance", tuple(blocks))


# --------------------------------------------------------------------------------------
# Robot
# --------------------------------------------------------------------------------------


def _load(value: float | None) -> str:
    return DASH if value is None else f"{value:.1f}"


_MOTION_STATISTICS: Final[
    tuple[tuple[str, str, Callable[[RobotRow], float | None], Callable[[float | None], str]], ...]
] = (
    ("Planning time", "ms", lambda row: row.planning_time_s, _ms),
    ("Execution duration", "s", lambda row: row.execution_duration_s, _seconds),
    ("Endpoint position error", "mm", lambda row: row.endpoint_position_error_m, _mm),
    ("Endpoint orientation error", "deg", lambda row: row.endpoint_orientation_error_rad, _deg),
    ("Pointing error to the planned target", "mm", lambda row: row.pointing_error_m, _mm),
    ("Pointing error to the design target", "mm", lambda row: row.design_target_error_m, _mm),
    (
        "Stop request to acknowledged",
        "ms",
        lambda row: row.stop_request_to_acknowledge_s,
        _ms,
    ),
    ("Stop request to at rest", "ms", lambda row: row.stop_request_to_rest_s, _ms),
    ("Largest gap between monitor checks", "ms", lambda row: row.max_tick_gap_s, _ms),
    ("Median tracking age during the motion", "ms", lambda row: row.tracking_age_median_s, _ms),
    ("Largest tracking age during the motion", "ms", lambda row: row.tracking_age_max_s, _ms),
    ("Load average of the machine", "1", lambda row: row.load_average_1m, _load),
)
"""Quantities summarised over the robot runs: name, unit, value of a row and its format."""


def _robot_unexpected(rows: Sequence[RobotRow]) -> list[Block]:
    """One paragraph for each run that did not end as declared."""
    found: list[Block] = []
    for row in rows:
        wrong_code = row.expected_error_code and row.expected_error_code != row.error_code
        if row.observed_outcome != row.expected_outcome or wrong_code:
            expected = row.expected_outcome + (
                f" ({row.expected_error_code})" if row.expected_error_code else ""
            )
            observed = row.observed_outcome + (f" ({row.error_code})" if row.error_code else "")
            found.append(
                Paragraph(
                    f"Unexpected outcome: {row.scenario_id} was expected to end as {expected} "
                    f"and ended as {observed}." + (f" {row.detail}" if row.detail else ""),
                    "failure",
                )
            )
        if row.invalidation_outcome == "stale_plan_executed":
            found.append(Paragraph(f"A stale plan was executed in {row.scenario_id}.", "failure"))
    return found


def _robot_reachable(rows: Sequence[RobotRow]) -> list[Block]:
    """Endpoint errors of the reachable scenarios, grouped by scenario."""
    groups: dict[str, list[RobotRow]] = {}
    for row in rows:
        if row.category == "reachable" and row.case_id:
            groups.setdefault(row.case_id, []).append(row)
    if not groups:
        return []

    def largest(
        items: Sequence[RobotRow],
        get: Callable[[RobotRow], float | None],
        fmt: Callable[[float | None], str],
    ) -> str:
        return fmt(max(_values(items, get), default=None))

    return [
        Table(
            f"Reachable targets, repeated runs of each: largest error over the runs; "
            f"n = {sum(map(len, groups.values()))} runs ({ROBOT_FILE})",
            (
                Column("Scenario"),
                Column("Completed runs", "number"),
                Column("Attempts", "number"),
                Column("Endpoint (mm)", "number"),
                Column("Endpoint (deg)", "number"),
                Column("Pointing (mm)", "number"),
                Column("To design target (mm)", "number"),
                Column("Tip apart from first run (mm)", "number"),
            ),
            tuple(
                (
                    case_id,
                    f"{sum(row.observed_outcome == 'succeeded' for row in items)} of {len(items)}",
                    str(sum(row.attempts for row in items)),
                    largest(items, lambda row: row.endpoint_position_error_m, _mm),
                    largest(items, lambda row: row.endpoint_orientation_error_rad, _deg),
                    largest(items, lambda row: row.pointing_error_m, _mm),
                    largest(items, lambda row: row.design_target_error_m, _mm),
                    largest(items, lambda row: row.repeat_distance_m, _mm),
                )
                for case_id, items in groups.items()
            ),
            summary=True,
        )
    ]


def _robot_statistics(rows: Sequence[RobotRow]) -> list[Block]:
    """Distributions over every run that has the quantity, and a chart of the times."""
    lines: list[tuple[str, ...]] = []
    charted: list[TimingSamples] = []
    for name, unit, get, fmt in _MOTION_STATISTICS:
        having = [row for row in rows if get(row) is not None]
        values = _values(having, get)
        if len(values) < 2:
            continue
        summary = summarize(values, [row.scenario_id for row in having], worst=1)
        lines.append((f"{name} ({unit})", str(summary.count), *_stat_cells(summary, fmt)))
        lines[-1] += (_worst(summary, fmt),)
        if fmt is _ms:
            charted.append(TimingSamples(name, values, summary.p95))
    if not lines:
        return []
    blocks: list[Block] = [
        Paragraph(
            "Distributions over all runs that have the quantity. A motion is checked by a "
            "monitor at a fixed interval; the largest gap between two checks and the age of "
            "the newest accepted camera frame show how the system behaved in time on this "
            "machine. " + _P95_NOTE
        ),
        Table(
            f"Robot motions: distribution of errors and times ({ROBOT_FILE})",
            (
                Column("Quantity"),
                Column("Runs", "number"),
                Column("Median", "number"),
                Column("p95", "number"),
                Column("Min", "number"),
                Column("Max", "number"),
                Column("Largest in"),
            ),
            tuple(lines),
            summary=True,
        ),
    ]
    if charted:
        blocks.append(
            Figure(
                timing_chart(charted, description="Distribution of the times of robot motions"),
                "Times measured on robot motions, in milliseconds on a logarithmic axis. Each "
                "tick is one run.",
            )
        )
    limits = sorted({row.tracking_age_limit_s for row in rows if row.tracking_age_limit_s})
    samples = sum(row.tracking_age_samples or 0 for row in rows)
    if limits and samples:
        unusable = sum(row.tracking_unusable_samples or 0 for row in rows)
        blocks.append(
            Paragraph(
                f"The tracking age was read {samples} times during the motions; the limit was "
                f"{', '.join(_fixed(limit, 1000.0, 0) for limit in limits)} ms, and {unusable} "
                "readings found tracking not usable."
            )
        )
    return blocks


def _robot_refused(rows: Sequence[RobotRow]) -> list[Block]:
    """Requests that must not move the robot: what was expected and what happened."""
    selected = [row for row in rows if row.category in ("unreachable", "invalid", "invalidation")]
    if not selected:
        return []

    def met(row: RobotRow) -> bool:
        return (
            row.observed_outcome == row.expected_outcome
            and row.error_code == (row.expected_error_code or row.error_code)
            and row.invalidation_outcome != "stale_plan_executed"
            and not row.motions_started
        )

    return [
        Table(
            "Requests that must not move the robot: expected and observed outcome, and how far "
            f"any joint moved; n = {len(selected)} ({ROBOT_FILE})",
            (
                Column("Scenario"),
                Column("Kind"),
                Column("Expected"),
                Column("Observed"),
                Column("Motions started", "number"),
                Column("Joint change (rad)", "number"),
                Column("Attempts", "number"),
                Column("Result", "status"),
            ),
            tuple(
                (
                    f"{row.scenario_id}\n{row.detail}" if row.detail else row.scenario_id,
                    row.category,
                    row.expected_outcome
                    + (f"\n{row.expected_error_code}" if row.expected_error_code else ""),
                    row.observed_outcome + (f"\n{row.error_code}" if row.error_code else ""),
                    _count(row.motions_started),
                    _sci(row.joint_change_rad),
                    str(row.attempts),
                    "ok|as expected" if met(row) else "bad|not as expected",
                )
                for row in selected
            ),
            summary=True,
        )
    ]


def _robot_rows(rows: Sequence[RobotRow]) -> Table:
    """Every robot run, one row each."""
    return Table(
        f"Robot scenarios, one row each; n = {len(rows)} ({ROBOT_FILE})",
        (
            Column("Scenario"),
            Column("Kind"),
            Column("Expected"),
            Column("Observed"),
            Column("Error code"),
            Column("Attempts", "number"),
            Column("Planning (ms)", "number"),
            Column("Execution (s)", "number"),
            Column("Endpoint (mm)", "number"),
            Column("Endpoint (deg)", "number"),
            Column("Pointing (mm)", "number"),
            Column("Stop to acknowledge (ms)", "number"),
            Column("Stop to rest (ms)", "number"),
            Column("Largest monitor gap (ms)", "number"),
            Column("Largest tracking age (ms)", "number"),
            Column("Invalidation"),
        ),
        tuple(
            (
                f"{row.scenario_id}\n{row.detail}" if row.detail else row.scenario_id,
                row.category,
                row.expected_outcome,
                row.observed_outcome,
                _text(row.error_code),
                str(row.attempts),
                _ms(row.planning_time_s),
                _seconds(row.execution_duration_s),
                _mm(row.endpoint_position_error_m),
                _deg(row.endpoint_orientation_error_rad),
                _mm(row.pointing_error_m),
                _ms(row.stop_request_to_acknowledge_s),
                _ms(row.stop_request_to_rest_s),
                _ms(row.max_tick_gap_s),
                _ms(row.tracking_age_max_s),
                _text(row.invalidation_outcome.replace("_", " ")),
            )
            for row in rows
        ),
        summary=not any(row.case_id for row in rows),
    )


def _stack_blocks(checks: Sequence[StackCheckRow], slicer_reason: str) -> list[Block]:
    """The checks of the full-stack runs, and whether a run through the window is there."""
    blocks: list[Block] = [
        Paragraph(
            f"Not met: {row.run_id}, {row.check_id}. Expected: {row.expected}. Observed: "
            f"{row.observed}." + (f" {row.detail}" if row.detail else ""),
            "failure",
        )
        for row in checks
        if not row.passed
    ]
    blocks.append(
        Table(
            f"Checks made during full-stack runs; n = {len(checks)} ({FULL_STACK_FILE})",
            (
                Column("Run"),
                Column("Kind"),
                Column("Gate"),
                Column("Check"),
                Column("Expected"),
                Column("Observed"),
                Column("Result", "status"),
            ),
            tuple(
                (
                    row.run_id,
                    row.run_kind.replace("_", " "),
                    row.gate,
                    row.check_id,
                    row.expected,
                    row.observed + (f"\n{row.detail}" if row.detail else ""),
                    "ok|met" if row.passed else "bad|not met",
                )
                for row in checks
            ),
            summary=True,
        )
    )
    if not any(row.run_kind == "slicer_window" for row in checks):
        blocks.append(
            Paragraph(
                "Not measured. No run made through the application's window is in this table; "
                "the runs above were driven through the service." + slicer_reason,
                "absent",
            )
        )
    return blocks


def _robot_section(evidence: Evidence) -> Section:
    rows = evidence.tables.robot
    checks = evidence.tables.full_stack
    blocked = {
        name: f"The {name} suite did not run: {reason}"
        for name, reason in evidence.blocked_suites().items()
    }
    blocks: list[Block] = []
    if rows is None:
        blocks.append(
            _absent(
                "No robot scenario run through the planning and execution stack has been recorded.",
                ROBOT_FILE,
                blocked.get("robot", ""),
            )
        )
    elif not rows:
        blocks.append(
            Paragraph(
                "Not measured. The robot table holds no scenario. " + blocked.get("robot", ""),
                "absent",
            )
        )
    else:
        blocks.append(
            Paragraph(
                "The robot is a kinematic simulation on mock hardware. Endpoint errors compare "
                "the pointer tip computed from the reported joints with the commanded "
                "standoff pose."
            )
        )
        blocks.extend(_robot_unexpected(rows))
        blocks.extend(_robot_reachable(rows))
        blocks.extend(_robot_statistics(rows))
        blocks.extend(_robot_refused(rows))
        blocks.append(_robot_rows(rows))
    blocks.append(Subheading("Runs through the whole stack"))
    if checks is None:
        blocks.append(
            _absent(
                "No normal or interrupted run through the application, the service and the "
                "robot stack has been recorded.",
                FULL_STACK_FILE,
                blocked.get("full_stack", ""),
            )
        )
    elif not checks:
        blocks.append(
            Paragraph(
                "Not measured. The full-stack table holds no check. "
                + blocked.get("full_stack", ""),
                "absent",
            )
        )
    else:
        reason = blocked.get("slicer_window", "")
        blocks.extend(_stack_blocks(checks, f" {reason}" if reason else ""))
    return Section("robot", "Robot mock behaviour", tuple(blocks))


# --------------------------------------------------------------------------------------
# Performance
# --------------------------------------------------------------------------------------


def _performance_groups(
    rows: Sequence[PerformanceRow],
) -> dict[tuple[str, str], list[PerformanceRow]]:
    grouped: dict[tuple[str, str], list[PerformanceRow]] = {}
    for row in rows:
        grouped.setdefault((row.metric, row.case_id), []).append(row)
    return grouped


def _performance_section(evidence: Evidence) -> Section:
    rows = evidence.tables.performance
    if rows is None:
        return Section(
            "performance",
            "Performance",
            (_absent("No timing or size has been recorded.", PERFORMANCE_FILE),),
        )
    blocks: list[Block] = [
        Paragraph(
            "Timings are wall-clock durations of desktop Python under a general-purpose "
            "operating system, read from the raw monotonic clock. They are not hard "
            "real-time figures and they vary with machine load. Repetitions marked as "
            "warm-up ran before measurement and are left out of every statistic. " + _P95_NOTE
        )
    ]
    durations: list[tuple[str, ...]] = []
    charted: list[TimingSamples] = []
    sizes: list[tuple[str, ...]] = []
    rates: list[tuple[str, ...]] = []
    for (metric, case_id), items in _performance_groups(rows).items():
        measured = [row for row in items if not row.warmup]
        warmups = len(items) - len(measured)
        label = metric.replace("_", " ")
        detail = next((row.detail for row in items if row.detail), "")
        timed = _values(measured, lambda row: row.duration_s)
        if timed:
            summary = summarize(timed)
            durations.append(
                (
                    f"{label}\n{detail}" if detail else label,
                    case_id,
                    str(summary.count),
                    str(warmups),
                    _ms(summary.median),
                    _ms(summary.p95),
                    _ms(summary.minimum),
                    _ms(summary.maximum),
                )
            )
            charted.append(TimingSamples(f"{label}, {case_id}", timed, summary.p95))
        for row in measured:
            if row.size_bytes is not None:
                sizes.append(
                    (
                        f"{label}\n{row.detail}" if row.detail else label,
                        case_id,
                        str(row.size_bytes),
                        f"{row.size_bytes / 2**20:.2f}",
                    )
                )
        rate_values = _values(measured, lambda row: row.rate_hz)
        if rate_values:
            summary = summarize(rate_values)
            rates.append(
                (
                    f"{label}\n{detail}" if detail else label,
                    case_id,
                    str(summary.count),
                    _fixed(summary.median, 1.0, 2),
                    _fixed(summary.minimum, 1.0, 2),
                    _fixed(summary.maximum, 1.0, 2),
                )
            )
    if durations:
        blocks.append(
            Table(
                "Durations in milliseconds: median, 95th percentile, minimum and maximum over "
                f"the measured repetitions ({PERFORMANCE_FILE})",
                (
                    Column("Operation"),
                    Column("On"),
                    Column("Repetitions", "number"),
                    Column("Warm-up", "number"),
                    Column("Median (ms)", "number"),
                    Column("p95 (ms)", "number"),
                    Column("Min (ms)", "number"),
                    Column("Max (ms)", "number"),
                ),
                tuple(durations),
                summary=True,
            )
        )
        blocks.append(
            Figure(
                timing_chart(charted, description="Distribution of every measured duration"),
                f"Every measured repetition of {len(charted)} operations, in milliseconds on a "
                "logarithmic axis.",
            )
        )
    if rates:
        blocks.append(
            Table(
                f"Rates in hertz ({PERFORMANCE_FILE})",
                (
                    Column("Quantity"),
                    Column("On"),
                    Column("Runs", "number"),
                    Column("Median (Hz)", "number"),
                    Column("Min (Hz)", "number"),
                    Column("Max (Hz)", "number"),
                ),
                tuple(rates),
                summary=True,
            )
        )
    if sizes:
        blocks.append(
            Table(
                f"Sizes and peak memory ({PERFORMANCE_FILE})",
                (
                    Column("Quantity"),
                    Column("On"),
                    Column("Bytes", "number"),
                    Column("MiB", "number"),
                ),
                tuple(sizes),
                summary=True,
            )
        )
    if len(blocks) == 1:
        blocks = [Paragraph("Not measured. The performance table holds no repetition.", "absent")]
    return Section("performance", "Performance", tuple(blocks))


# --------------------------------------------------------------------------------------
# Failure scenarios
# --------------------------------------------------------------------------------------


def _scenario_blocks(scenarios: Sequence[FailureScenario]) -> list[Block]:
    """The injected failures: a table of all, then every variant of each, nothing folded."""
    blocks: list[Block] = []
    variants = [(scenario, item) for scenario in scenarios for item in scenario.variants]
    passed = sum(scenario.passed for scenario in scenarios)
    blocks.append(
        Paragraph(
            f"{passed} of {len(scenarios)} scenarios ended as expected"
            + (f", with {len(variants)} ways of injecting them" if variants else "")
            + ". Each failure was caused in the running system and the outcome read from its "
            "interfaces.",
            "lead",
        )
    )
    for scenario in scenarios:
        if not scenario.passed:
            blocks.append(
                Paragraph(
                    f"Not as expected: {scenario.title}. Expected: {scenario.expected} "
                    f"Observed: {scenario.observed}",
                    "failure",
                )
            )
    kept = {True: "yes", False: "no", None: DASH}
    blocks.append(
        Table(
            f"Injected failures, expected and observed behaviour; n = {len(scenarios)}",
            (
                Column("Scenario"),
                Column("Expected"),
                Column("Observed"),
                Column("Results kept"),
                Column("Shown as done without confirmation"),
                Column("Result", "status"),
            ),
            tuple(
                (
                    f"{scenario.title}\n{scenario.id}",
                    scenario.expected,
                    scenario.observed + (f"\n{scenario.detail}" if scenario.detail else ""),
                    kept[scenario.recoverable_preserved],
                    kept[scenario.completed_without_acknowledgement],
                    "ok|as expected" if scenario.passed else "bad|not as expected",
                )
                for scenario in scenarios
            ),
            summary=True,
        )
    )
    if variants:
        blocks.append(
            Table(
                "Every way in which a failure was injected: what was done, what had to happen, "
                f"what happened, and how the surviving results were checked; n = {len(variants)}",
                (
                    Column("Injected"),
                    Column("Expected"),
                    Column("Observed"),
                    Column("Results kept"),
                    Column("Evidence"),
                    Column("Result", "status"),
                ),
                tuple(
                    (
                        f"{item.injected}\n{scenario.id}: {item.id}"
                        + (f", {item.attempts} attempts" if item.attempts > 1 else ""),
                        item.expected,
                        item.observed,
                        f"{kept[item.preserved]}\n{item.preserved_check}",
                        "; ".join(f"{name}: {_plain(v)}" for name, v in item.evidence.items())
                        or DASH,
                        "ok|as expected" if item.passed else "bad|not as expected",
                    )
                    for scenario, item in variants
                ),
            )
        )
    return blocks


def _plain(value: Any) -> str:
    """A JSON value as short text for a table cell."""
    if isinstance(value, str):
        return value
    if isinstance(value, float):
        return f"{value:.4g}"
    return json.dumps(value)


def _failure_section(evidence: Evidence) -> Section:
    guards = evidence.tables.guards
    registration = evidence.tables.registration or ()
    scenarios = evidence.failure_scenarios
    blocks: list[Block] = [Subheading("Injected errors at the library level")]
    if guards is None:
        blocks.append(_absent("No injected error has been recorded.", GUARD_FILE))
    elif not guards:
        blocks.append(Paragraph("Not measured. The guard table holds no case.", "absent"))
    else:
        missed = [row for row in guards if not row.detected]
        blocks.append(
            Paragraph(
                f"{len(guards) - len(missed)} of {len(guards)} cases were handled as a "
                "correct system must handle them. The cases are deliberately wrong inputs "
                "and, for each kind of error, a control without the error that must be "
                "accepted.",
                "lead",
            )
        )
        for row in missed:
            blocks.append(
                Paragraph(
                    f"Not as expected: {row.case_id} ({row.category}). Injected: "
                    f"{row.injected}. Expected: {row.expected}. Observed: {row.observed_status}"
                    + (f", {row.observed_code}." if row.observed_code else "."),
                    "failure",
                )
            )
        blocks.append(
            Table(
                f"Deliberately wrong inputs, their controls and what happened to each; "
                f"n = {len(guards)} "
                f"({GUARD_FILE})",
                (
                    Column("Kind"),
                    Column("Case"),
                    Column("Where"),
                    Column("Input"),
                    Column("Expected"),
                    Column("Observed"),
                    Column("Result", "status"),
                ),
                tuple(
                    (
                        row.category.replace("_", " "),
                        row.case_id,
                        row.subsystem,
                        row.injected,
                        row.expected,
                        row.observed_status
                        + (f"\n{row.observed_code}" if row.observed_code else ""),
                        "ok|as expected" if row.detected else "bad|not as expected",
                    )
                    for row in guards
                ),
                summary=True,
            )
        )
    outside = [row for row in registration if row.group == "outside_capture_range"]
    if outside:
        blocks.append(Subheading("Image registration outside its capture range"))
        blocks.append(
            Table(
                "Image registration started outside the documented capture range: the status "
                f"it reported and the error it left; n = {len(outside)} ({REGISTRATION_FILE})",
                (
                    Column("Case"),
                    Column("Applied rotation (deg)", "number"),
                    Column("Applied shift (mm)", "number"),
                    Column("Status"),
                    Column("Median landmark error (mm)", "number"),
                    Column("Detail"),
                ),
                tuple(
                    (
                        row.case_id,
                        _fixed(row.applied_rotation_rad, 180.0 / math.pi, 1),
                        _fixed(row.applied_translation_m, 1000.0, 1),
                        row.status,
                        _mm(row.tre_median_m),
                        _text(row.detail),
                    )
                    for row in outside
                ),
                summary=True,
            )
        )
    blocks.append(Subheading("Failures injected into the whole stack"))
    if scenarios is None:
        reason = evidence.blocked_suites().get("failure_scenarios", "")
        blocks.append(
            Paragraph(
                "Not measured. No failure scenario run through the application, the service "
                "and the robot stack is in this evidence set."
                + (f" The failure_scenarios suite did not run: {reason}" if reason else ""),
                "absent",
            )
        )
    elif not scenarios:
        blocks.append(Paragraph("Not measured. The failure scenario file is empty.", "absent"))
    else:
        blocks.extend(_scenario_blocks(scenarios))
    return Section("failures", "Failure scenarios", tuple(blocks))


# --------------------------------------------------------------------------------------
# Limitations, software, raw detail
# --------------------------------------------------------------------------------------

_LIMITATIONS: Final = (
    "Every error figure in this report was measured on synthetic fixtures made by this "
    "project: rendered phantom volumes, simulated annotations and a rendered camera, with "
    "the true answer kept in a separate place that only the evaluation code reads. The "
    "figures are acceptance results for the software on those fixtures. " + _NOT_CLINICAL,
    "The results say nothing about accuracy on patients, on real scanners, with a real "
    "camera and marker board, or with a physical robot.",
    "The synthetic volumes model partial volume, a smooth bias field and noise. They do not "
    "model motion, geometric distortion or other scanner artefacts.",
    "The synthetic camera models lens distortion, defocus, motion blur, noise, covering and "
    "dropped frames. It does not model glare, shadows, rolling shutter, compression or an "
    "error in the calibration itself.",
    "Image registration is rigid and is assessed inside its documented capture range. "
    "Outside that range a result is expected to be reported as unusable, not to be correct.",
    "The robot side is a kinematic simulation on mock hardware. It has no dynamics and no "
    "contact, and it is not a safety function.",
    "Timings are desktop Python under a general-purpose operating system and depend on the "
    "machine and its load. They are not hard real-time figures.",
    "The gate limits are acceptance values for a research demonstration. They are not "
    "device specifications.",
    "A gate or section shown as not measured has no result in this evidence set.",
)

_SOFTWARE: Final = (
    ("SimpleITK", "python", "SimpleITK", "Image registration: metric, optimiser, resampling"),
    (
        "OpenCV",
        "python",
        "opencv-contrib-python-headless",
        "Marker detection and pose estimation for tracking",
    ),
    ("NumPy", "python", "numpy", "Arrays and linear algebra, also in the evaluation code"),
    ("SciPy", "python", "scipy", "Numerical routines of the core library"),
    ("NiBabel", "python", "nibabel", "Reading and writing NIfTI files"),
    ("pydicom", "python", "pydicom", "Reading and writing DICOM files"),
    ("Matplotlib", "python", "matplotlib", "The charts in this report"),
    ("3D Slicer", "slicer", "version", "The desktop application; used by the full-stack runs"),
    ("MoveIt 2", "ros", "ros-{distro}-moveit", "Motion planning; used by the robot scenarios"),
    (
        "Universal Robots ROS 2 description",
        "ros",
        "ros-{distro}-ur-description",
        "The UR5e model; used by the robot scenarios",
    ),
)
"""Software named in the report: display name, manifest section, key and what it is for."""


def _software_version(environment: Mapping[str, Any], section: str, key: str) -> str:
    """Version of one piece of software from the environment manifest, or why it is unknown."""
    unknown = environment.get("unknown", {})
    if section == "python":
        value = environment.get("python", {}).get("packages", {}).get(key)
        reason = unknown.get(f"python.packages.{key}")
    elif section == "ros":
        distro = environment.get("ros", {}).get("distribution")
        name = key.format(distro=distro)
        value = environment.get("ros", {}).get("packages", {}).get(name)
        reason = unknown.get(f"ros.packages.{name}") or unknown.get("ros.distribution")
    else:
        value = environment.get(section, {}).get(key)
        reason = unknown.get(f"{section}.{key}")
    if value is not None:
        return str(value)
    return f"unknown ({reason})" if reason else "unknown"


def _software_table(environment: Mapping[str, Any]) -> Table:
    return Table(
        "Open-source software the measurements rely on, with the version found on this machine",
        (Column("Software"), Column("Version"), Column("Used for")),
        tuple(
            (name, _software_version(environment, section, key), purpose)
            for name, section, key, purpose in _SOFTWARE
        ),
        summary=True,
    )


def _limitations_section(evidence: Evidence, subject: ReportSubject) -> Section:
    blocks: list[Block] = [Paragraph(text) for text in _LIMITATIONS]
    if subject.data_origin != "synthetic":
        blocks.append(
            Paragraph(
                "This report includes results on imported images. No ground truth exists for "
                "them, so no accuracy is stated for them and the error columns stay empty."
            )
        )
    blocks.append(Subheading("Software and attribution"))
    if evidence.environment is None:
        blocks.append(
            Paragraph(
                "The measurements rely on SimpleITK, OpenCV, NumPy, SciPy, NiBabel, pydicom and "
                "Matplotlib; the full system also uses 3D Slicer, MoveIt 2 and the Universal "
                "Robots ROS 2 description. Their versions were not recorded with these results.",
                "absent",
            )
        )
    else:
        blocks.append(_software_table(evidence.environment))
    return Section("limitations", "Limitations", tuple(blocks))


def _raw_section(evidence: Evidence, gates: Sequence[GateResult]) -> Section:
    blocks: list[Block] = []
    if evidence.run is not None:
        blocks.append(
            Fold(
                "Fixture manifest: every case and seed",
                (Raw(json.dumps(evidence.run.fixture_manifest, indent=2)),),
            )
        )
    if evidence.environment is not None:
        blocks.append(
            Fold("Environment manifest", (Raw(json.dumps(evidence.environment, indent=2)),))
        )
    blocks.append(
        Fold(
            "Gate results as data",
            (Raw(json.dumps([gate.model_dump(mode="json") for gate in gates], indent=2)),),
        )
    )
    blocks.append(
        Paragraph(
            "Evidence files read for this report: " + (", ".join(evidence.files) or "none") + "."
        )
    )
    return Section("configuration", "Configuration and diagnostics", tuple(blocks))


# --------------------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------------------

_STATEMENTS: Final = {
    "synthetic": (
        "All results in this report were measured on synthetic fixtures generated by this "
        "project. " + _NOT_CLINICAL
    ),
    "imported": (
        "This report describes a research simulation. Error figures exist only where ground "
        "truth exists, which is on synthetic fixtures; none is given for imported images. "
        "Nothing here is clinical validation."
    ),
    "mixed": (
        "This report describes a research simulation. Error figures were measured on "
        "synthetic fixtures; none is given for imported images. Nothing here is clinical "
        "validation."
    ),
}


def build_document(evidence: Evidence, subject: ReportSubject | None = None) -> Document:
    """Build the report document for ``evidence``.

    The gates are evaluated here, from the tables in the evidence, so the gate table always
    agrees with the tables it is printed beside.
    """
    subject = subject or ReportSubject()
    gates = evaluate_gates(evidence.tables, evidence.blocked_suites())
    by_id = {gate.id: gate for gate in gates}
    environment = evidence.environment or {}
    parts = [
        str(environment["collected_utc"]) if "collected_utc" in environment else "",
        f"commit {str(environment['source']['commit'])[:12]}"
        if environment.get("source", {}).get("commit")
        else "",
        subject.identifier,
    ]
    sections = (
        _conditions(evidence, subject),
        _gate_section(gates),
        _numerical_section(evidence),
        _registration_section(evidence, by_id),
        _tracking_section(evidence, by_id),
        _robot_section(evidence),
        _performance_section(evidence),
        _failure_section(evidence),
        _limitations_section(evidence, subject),
        _raw_section(evidence, gates),
    )
    return Document(
        title=subject.title,
        subtitle=" \u00b7 ".join(part for part in parts if part),
        statement=_STATEMENTS[subject.data_origin],
        sections=sections,
        gates=gates,
        commands=tuple(
            dict.fromkeys(item.command for item in evidence.run.suites.values())
            if evidence.run is not None
            else ()
        ),
    )
