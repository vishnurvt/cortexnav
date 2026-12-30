"""Renders reports: one standalone HTML file and one Markdown summary.

``benchmark_report.html`` is a single file that needs nothing else: its style sheet and its
charts are inside it, it loads no font, script, image or address, and it prints on A4 and
Letter with folded detail expanded. ``benchmark_report.md`` is the portable summary: the
commands, the machine, the gates, the main tables, the limitations and the software the
measurements rely on.

Both are renderings of the same :class:`~mri_robot_core.reporting.document.Document`, built
from the files of one evidence directory. :func:`write_reports` does that for a directory
the benchmarks wrote; :func:`render_project_report` does it for the stored results of one
project and is what the service calls.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Final, Literal

from jinja2 import Environment, StrictUndefined

from mri_robot_core.clock import utc_now_iso
from mri_robot_core.models import CoreModel
from mri_robot_core.reporting.document import (
    Block,
    Document,
    Figure,
    Fold,
    Paragraph,
    Raw,
    ReportSubject,
    Subheading,
    Table,
    build_document,
)
from mri_robot_core.reporting.environment import ENVIRONMENT_FILE, write_environment_manifest
from mri_robot_core.reporting.evidence import Evidence, load_evidence
from mri_robot_core.reporting.gates import (
    GATES_FILE,
    GateResult,
    evaluate_gates,
    gate_counts,
    write_gates,
)
from mri_robot_core.reporting.tables import (
    REGISTRATION_FILE,
    ROBOT_FILE,
    TRACKING_FILE,
    RegistrationRow,
    RobotRow,
    TrackingRow,
    write_rows,
)

__all__ = [
    "HTML_REPORT_FILE",
    "MARKDOWN_REPORT_FILE",
    "ReportPaths",
    "render_html",
    "render_markdown",
    "render_project_report",
    "write_reports",
]

HTML_REPORT_FILE: Final = "benchmark_report.html"
MARKDOWN_REPORT_FILE: Final = "benchmark_report.md"

_HERE: Final = Path(__file__).resolve().parent
_MD_RULE: Final = (" --- ", " ---: ")
"""Column rule of a Markdown table: left-aligned text, right-aligned numbers."""

_BLOCK_TYPES: Final[Mapping[type, str]] = {
    Paragraph: "paragraph",
    Subheading: "subheading",
    Table: "table",
    Figure: "figure",
    Raw: "raw",
    Fold: "fold",
}


@dataclass(frozen=True)
class ReportPaths:
    """Where the two reports were written, with the gates they show."""

    html: Path
    markdown: Path
    gates: tuple[GateResult, ...]


# --------------------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------------------


def _block_data(block: Block) -> dict[str, Any]:
    """A block as a dictionary with its ``type``, for the template."""
    data: dict[str, Any] = {"type": _BLOCK_TYPES[type(block)]}
    if isinstance(block, Fold):
        data["title"] = block.title
        data["blocks"] = [_block_data(inner) for inner in block.blocks]
        return data
    assert is_dataclass(block)
    data.update(asdict(block))
    return data


def render_html(document: Document) -> str:
    """Render ``document`` as one standalone HTML page.

    All text is escaped. The only markup taken as it is are the charts, which Matplotlib
    wrote and which hold escaped text themselves.
    """
    environment = Environment(
        autoescape=True, undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True
    )
    template = environment.from_string((_HERE / "report.html.j2").read_text(encoding="utf-8"))
    sections = [
        {
            "id": section.id,
            "title": section.title,
            "blocks": [_block_data(block) for block in section.blocks],
        }
        for section in document.sections
    ]
    page: str = template.render(
        document={
            "title": document.title,
            "subtitle": document.subtitle,
            "statement": document.statement,
            "sections": sections,
        },
        counts=gate_counts(document.gates),
        css=(_HERE / "report.css").read_text(encoding="utf-8"),
    )
    return "\n".join(line for line in page.splitlines() if line.strip()) + "\n"


# --------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------


def _md_cell(text: str, kind: str) -> str:
    if kind == "status":
        text = text.split("|", 1)[1]
    return text.replace("|", "\\|").replace("\n", "; ")


def _md_table(table: Table) -> list[str]:
    lines = [
        f"*{table.caption}*",
        "",
        "| " + " | ".join(column.title for column in table.columns) + " |",
        "|" + "|".join(_MD_RULE[column.kind == "number"] for column in table.columns) + "|",
    ]
    for row in table.rows:
        cells = (
            _md_cell(text, column.kind) for text, column in zip(row, table.columns, strict=True)
        )
        lines.append("| " + " | ".join(cells) + " |")
    return [*lines, ""]


def _md_blocks(blocks: Sequence[Block]) -> list[str]:
    """Paragraphs and summary tables; a subheading is kept only when something follows it."""
    lines: list[str] = []
    heading: list[str] = []
    for block in blocks:
        if isinstance(block, Subheading):
            heading = [f"### {block.text}", ""]
            continue
        if isinstance(block, Paragraph):
            body = [block.text, ""]
        elif isinstance(block, Table) and block.summary:
            body = _md_table(block)
        else:
            continue
        lines.extend([*heading, *body])
        heading = []
    return lines


def render_markdown(document: Document) -> str:
    """Render the portable Markdown summary of ``document``.

    It holds the commands that produced the evidence, the test conditions, the gate table,
    the main result tables, the limitations and the software attribution. Charts, per-case
    tables and raw configuration are in the HTML report only.
    """
    counts = gate_counts(document.gates)
    lines = [f"# {document.title}", ""]
    if document.subtitle:
        lines.extend([document.subtitle, ""])
    lines.extend(
        [
            f"> {document.statement}",
            "",
            f"Gates: {counts['passed']} passed, {counts['failed']} failed, "
            f"{counts['not_measured']} not measured.",
            "",
            f"Charts, per-case tables and the raw configuration are in `{HTML_REPORT_FILE}`.",
            "",
            "## Commands",
            "",
        ]
    )
    if document.commands:
        lines.extend(["```", *document.commands, "```", ""])
    else:
        lines.extend(["No command was recorded with these results.", ""])
    for section in document.sections:
        body = _md_blocks(section.blocks)
        if body:
            lines.extend([f"## {section.title}", "", *body])
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------


def _write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.partial-{os.getpid()}")
    with partial.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    partial.replace(path)
    return path


def write_reports(
    evidence_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    subject: ReportSubject | None = None,
) -> ReportPaths:
    """Render both reports from the files in ``evidence_dir``.

    The reports are written to ``output_dir``, by default the evidence directory itself.
    Tables that are missing appear as not measured.

    Raises ``CortexNavError(NOT_FOUND)`` when ``evidence_dir`` is not a directory.
    """
    evidence = load_evidence(evidence_dir)
    return _write(evidence, Path(output_dir or evidence_dir), subject)


def _write(evidence: Evidence, target: Path, subject: ReportSubject | None) -> ReportPaths:
    document = build_document(evidence, subject)
    return ReportPaths(
        html=_write_text(target / HTML_REPORT_FILE, render_html(document)),
        markdown=_write_text(target / MARKDOWN_REPORT_FILE, render_markdown(document)),
        gates=document.gates,
    )


def render_project_report(
    output_dir: str | Path,
    *,
    project_id: str,
    project_name: str,
    data_origin: Literal["synthetic", "imported", "mixed"],
    registration_rows: Sequence[RegistrationRow] | None = None,
    tracking_rows: Sequence[TrackingRow] | None = None,
    robot_rows: Sequence[RobotRow] | None = None,
    environment: Mapping[str, Any] | None = None,
) -> ReportPaths:
    """Write the result tables of one project and render its report from them.

    The caller turns the project's stored results into rows; this function knows nothing
    about how a project is stored. ``None`` for a table means the project has no such
    results, and the report then says that part was not measured. Error columns can only be
    filled where ground truth exists, so for imported images they stay empty and the gates
    that need them are reported as not measured.

    ``output_dir`` receives the tables that were given, ``gates.json``, the environment
    manifest when one is given, and the two reports. A table left there by an earlier call
    is removed when it is no longer given, so the report never mixes two states.
    ``data_origin`` chooses the statement at the head of the report: ``synthetic`` for
    generated phantom data, ``imported`` for images a user brought in, ``mixed`` for both.
    """
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    tables: tuple[tuple[str, Sequence[CoreModel] | None, type[CoreModel]], ...] = (
        (REGISTRATION_FILE, registration_rows, RegistrationRow),
        (TRACKING_FILE, tracking_rows, TrackingRow),
        (ROBOT_FILE, robot_rows, RobotRow),
    )
    for name, rows, model in tables:
        if rows is not None:
            write_rows(target / name, rows, model)
        else:
            (target / name).unlink(missing_ok=True)
    if environment is not None:
        write_environment_manifest(target / ENVIRONMENT_FILE, environment)
    evidence = load_evidence(target)
    write_gates(target / GATES_FILE, evaluate_gates(evidence.tables), evaluated_utc=utc_now_iso())
    subject = ReportSubject(
        kind="project",
        title=f"CortexNav project report: {project_name}",
        identifier=project_id,
        data_origin=data_origin,
    )
    return _write(evidence, target, subject)
