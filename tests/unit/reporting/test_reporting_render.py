"""Reports rendered from small result sets and from nothing at all.

The result sets are the hand-written rows of this folder's ``conftest.py``, so every figure
a report may show is known here. Values in the assertions are the row values in the units
the report prints: millimetres, degrees, milliseconds.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.reporting import (
    TABLE_FILES,
    FailureScenario,
    FailureVariant,
    GateStatus,
    RegistrationRow,
    ResultTables,
    RobotRow,
    StackCheckRow,
    TrackingRow,
    load_evidence,
    read_gates,
    read_rows,
    render_project_report,
    write_failure_scenarios,
    write_reports,
    write_rows,
)

MEASURED_SECTIONS = ("numerical", "registration", "tracking", "robot", "performance", "failures")
DASH = "\u2013"
"""What a cell shows when a value does not apply."""
ATTRIBUTED = ("SimpleITK", "OpenCV", "3D Slicer", "MoveIt", "Universal Robots")


def write_tables(directory: Path, tables: ResultTables) -> None:
    by_file = {
        "registration_results.csv": tables.registration,
        "tracking_results.csv": tables.tracking,
        "robot_results.csv": tables.robot,
        "numerical_results.csv": tables.numerical,
        "guard_results.csv": tables.guards,
        "tracking_validity_results.csv": tables.validity,
        "performance_results.csv": tables.performance,
        "full_stack_results.csv": tables.full_stack,
    }
    for name, rows in by_file.items():
        if rows is not None:
            write_rows(directory / name, rows, TABLE_FILES[name])


@pytest.fixture
def evidence_dir(tables: ResultTables, tmp_path: Path) -> Path:
    directory = tmp_path / "evidence"
    directory.mkdir()
    write_tables(directory, tables)
    return directory


def test_an_empty_evidence_set_gives_a_report_without_any_result(
    tmp_path: Path, page_check: Callable[[str], Any]
) -> None:
    paths = write_reports(tmp_path)

    html = paths.html.read_text(encoding="utf-8")
    page = page_check(html)
    assert all(gate.status is GateStatus.NOT_MEASURED for gate in paths.gates)
    assert "0 of 18 gates passed, 0 failed and 18 were not measured" in page.section_text("gates")
    for section in MEASURED_SECTIONS:
        text = page.section_text(section)
        assert "Not measured" in text, section
        assert not re.search(r"\d", text.replace("3D Slicer", "")), (section, text)
    assert "figure" not in page.tags


def test_an_empty_report_shows_no_passed_gate_and_no_chart(tmp_path: Path) -> None:
    paths = write_reports(tmp_path)

    markdown = paths.markdown.read_text(encoding="utf-8")
    assert "Gates: 0 passed, 0 failed, 18 not measured." in markdown
    assert "| passed |" not in markdown
    assert markdown.count("| not measured |") == 18
    assert "No command was recorded with these results." in markdown


def test_the_report_is_one_standalone_well_formed_page(
    evidence_dir: Path, page_check: Callable[[str], Any]
) -> None:
    paths = write_reports(evidence_dir)

    html = paths.html.read_text(encoding="utf-8")
    page = page_check(html)
    assert page.tags.count("html") == 1
    assert page.tags.count("h1") == 1
    assert "figure" in page.tags
    assert "@media print" in html
    assert "max-width: 960px" in html
    assert "not clinical validation" in " ".join(page.text)
    assert sorted(
        item.name for item in evidence_dir.iterdir() if item.suffix in (".html", ".md")
    ) == [
        "benchmark_report.html",
        "benchmark_report.md",
    ]


def test_sections_come_in_the_declared_order(
    evidence_dir: Path, page_check: Callable[[str], Any]
) -> None:
    page = page_check(write_reports(evidence_dir).html.read_text(encoding="utf-8"))

    assert list(page.sections) == [
        "conditions",
        "gates",
        "numerical",
        "registration",
        "tracking",
        "robot",
        "performance",
        "failures",
        "limitations",
        "configuration",
    ]


def test_the_report_leads_with_counts_and_names_the_failed_gate(
    evidence_dir: Path, page_check: Callable[[str], Any]
) -> None:
    paths = write_reports(evidence_dir)

    page = page_check(paths.html.read_text(encoding="utf-8"))
    gates = page.section_text("gates")
    assert "11 of 18 gates passed, 1 failed and 6 were not measured" in gates
    assert "Failed: Image registration." in gates
    assert "1 without a valid result: pair-b" in gates
    markdown = paths.markdown.read_text(encoding="utf-8")
    assert markdown.index("Gates: 11 passed, 1 failed, 6 not measured.") < markdown.index("## ")
    assert markdown.count("| failed |") == 1
    assert markdown.count("| not measured |") == 6


def test_figures_in_the_report_are_the_values_of_the_tables(
    evidence_dir: Path, page_check: Callable[[str], Any]
) -> None:
    page = page_check(write_reports(evidence_dir).html.read_text(encoding="utf-8"))

    gates = page.section_text("gates")
    registration = page.section_text("registration")
    tracking = page.section_text("tracking")
    performance = page.section_text("performance")
    for shown in (
        "4.00e-15 m",
        "2.50e-09 m",
        "0.300 mm",
        "0.500 mm",
        "0.115 deg",
        "200.0 ms",
        "249.6 ms",
    ):
        assert shown in gates, shown
    # Noisy seeds 0.2, 0.3 and 0.4 mm; ordinary fit 4 mm against robust 0.25 mm.
    assert "noisy-2 (0.400), noisy-3 (0.300), noisy-1 (0.200)" in registration
    assert "ordinary-1 (4.000)" in registration
    assert "robust-1 (0.250)" in registration
    # Image cases: 0.29 mm valid, 4.9 mm not valid, 44 mm outside the capture range.
    for shown in ("0.290", "4.900", "44.000", "7.25", "12.00"):
        assert shown in registration, shown
    assert "Not valid: pair-b ended as excessive_residual" in registration
    # Clean frames 0.2 to 0.8 mm; the lapse was seen between 249.6 and 250.7 ms.
    assert f"0.500 / {DASH} / 0.800" in tracking
    assert "1 dropped_frame, 2 no_detection" in tracking
    assert "249.6" in tracking
    assert "250.7" in tracking
    # Three measured repetitions of 11, 12 and 13 ms; the 500 ms warm-up is left out.
    assert "12.00" in performance
    assert "13.00" in performance
    assert "500" not in performance
    assert "19.98" in performance
    assert "2048" in performance


def test_a_changed_value_changes_the_report_and_nothing_else_does(
    evidence_dir: Path, registration_rows: list[RegistrationRow]
) -> None:
    before = write_reports(evidence_dir).markdown.read_text(encoding="utf-8")
    assert write_reports(evidence_dir).markdown.read_text(encoding="utf-8") == before

    changed = [
        row.model_copy(update={"tre_rms_m": 0.000777}) if row.case_id == "noisy-2" else row
        for row in registration_rows
    ]
    write_rows(evidence_dir / "registration_results.csv", changed, RegistrationRow)
    after = write_reports(evidence_dir).markdown.read_text(encoding="utf-8")

    assert "noisy-2 (0.777)" in after
    assert "noisy-2 (0.400)" not in after


def test_a_part_without_a_table_says_not_measured_beside_parts_that_have_one(
    evidence_dir: Path, page_check: Callable[[str], Any]
) -> None:
    page = page_check(write_reports(evidence_dir).html.read_text(encoding="utf-8"))

    robot = page.section_text("robot")
    assert robot.count("Not measured") == 2
    assert not re.search(r"\d", robot)
    assert "robot_results.csv is not in this evidence set" in robot


def test_few_samples_show_no_percentile(
    evidence_dir: Path, page_check: Callable[[str], Any]
) -> None:
    page = page_check(write_reports(evidence_dir).html.read_text(encoding="utf-8"))

    assert "p95 is given from 20 values on" in page.section_text("registration")
    markdown = (evidence_dir / "benchmark_report.md").read_text(encoding="utf-8")
    noisy = next(line for line in markdown.splitlines() if line.startswith("| Measurement noise"))
    assert noisy.split("|")[5].strip() == DASH


def test_robot_and_full_stack_results_appear_once_their_tables_exist(
    evidence_dir: Path, page_check: Callable[[str], Any]
) -> None:
    write_rows(
        evidence_dir / "robot_results.csv",
        [
            RobotRow(
                scenario_id="preset-a",
                category="reachable",
                expected_outcome="succeeded",
                observed_outcome="succeeded",
                planning_time_s=0.42,
                endpoint_position_error_m=0.00037,
                endpoint_orientation_error_rad=0.003,
                pointing_error_m=0.00021,
            )
        ],
        RobotRow,
    )
    write_rows(
        evidence_dir / "full_stack_results.csv",
        [
            StackCheckRow(
                run_id="interrupted-1",
                run_kind="interrupted",
                gate="persistence",
                check_id="job-not-successful",
                expected="interrupted",
                observed="succeeded",
                passed=False,
            )
        ],
        StackCheckRow,
    )
    write_failure_scenarios(
        evidence_dir / "failure_scenarios.json",
        [
            FailureScenario(
                id="tracking-lost",
                title="Tracking lost before execution",
                expected="Execution is refused.",
                observed="Execution was refused with TRACKING_STALE.",
                passed=True,
            )
        ],
    )

    paths = write_reports(evidence_dir)

    page = page_check(paths.html.read_text(encoding="utf-8"))
    statuses = {gate.id: gate.status for gate in paths.gates}
    assert statuses["robot_endpoint_position"] is GateStatus.PASSED
    assert statuses["persistence"] is GateStatus.FAILED
    assert statuses["cancellation"] is GateStatus.NOT_MEASURED
    assert "0.370" in page.section_text("robot")
    assert "interrupted-1" in page.section_text("robot")
    assert "Tracking lost before execution" in page.section_text("failures")
    assert "Failed: Persistence." in page.section_text("gates")


def test_robot_runs_show_errors_times_and_what_must_not_move(
    evidence_dir: Path, page_check: Callable[[str], Any]
) -> None:
    runs = [
        RobotRow(
            scenario_id=f"near#{number}",
            case_id="near",
            repetition=number,
            category="reachable",
            expected_outcome="succeeded",
            observed_outcome="succeeded",
            attempts=attempts,
            endpoint_position_error_m=error,
            endpoint_orientation_error_rad=0.001,
            pointing_error_m=0.0001,
            repeat_distance_m=0.0,
            max_tick_gap_s=gap,
            tracking_age_samples=40,
            tracking_age_median_s=0.061,
            tracking_age_max_s=0.137,
            tracking_age_limit_s=0.25,
            tracking_unusable_samples=0,
        )
        for number, error, gap, attempts in ((1, 0.00012, 0.031, 1), (2, 0.00019, 0.058, 2))
    ]
    refused = RobotRow(
        scenario_id="behind",
        case_id="behind",
        category="unreachable",
        expected_outcome="refused",
        expected_error_code="TARGET_UNREACHABLE",
        observed_outcome="refused",
        error_code="INVALID_INPUT",
        joint_change_rad=0.0,
        motions_started=0,
    )
    write_rows(evidence_dir / "robot_results.csv", [*runs, refused], RobotRow)

    text = page_check(write_reports(evidence_dir).html.read_text(encoding="utf-8")).section_text(
        "robot"
    )

    assert "2 of 2" in text
    assert "0.190" in text
    assert "read 80 times" in text
    assert "the limit was 250 ms" in text
    # A wrong error code is an unexpected outcome although the request was refused.
    assert "expected to end as refused (TARGET_UNREACHABLE)" in text
    assert "ended as refused (INVALID_INPUT)" in text
    assert "not as expected" in text


def test_a_window_run_is_shown_as_not_measured_until_it_is_recorded(
    evidence_dir: Path, page_check: Callable[[str], Any]
) -> None:
    def text_with(*kinds: str) -> str:
        rows = [
            StackCheckRow(
                run_id=kind,
                run_kind=kind,
                gate="steps",
                check_id="tracking",
                expected="succeeded",
                observed="succeeded",
                passed=True,
            )
            for kind in kinds
        ]
        write_rows(evidence_dir / "full_stack_results.csv", rows, StackCheckRow)
        html = write_reports(evidence_dir).html.read_text(encoding="utf-8")
        return page_check(html).section_text("robot")

    assert "No run made through the application's window" in text_with("normal", "interrupted")
    assert "No run made through the application's window" not in text_with("slicer_window")


def test_every_variant_of_a_failure_is_shown_with_its_evidence_and_nothing_is_folded(
    evidence_dir: Path, page_check: Callable[[str], Any]
) -> None:
    variants = tuple(
        FailureVariant(
            id=name,
            injected=f"The {name} is taken away.",
            expected="refused, BRIDGE_UNAVAILABLE",
            observed=observed,
            preserved=True,
            preserved_check=f"{count} objects were read again.",
            completed_without_acknowledgement=False,
            passed=observed == "refused, BRIDGE_UNAVAILABLE",
            evidence={"code": observed.split(", ")[-1], "affected": "robot"},
        )
        for name, observed, count in (
            ("bridge", "refused, BRIDGE_UNAVAILABLE", 11),
            ("camera", "accepted, NOTHING", 12),
        )
    )
    write_failure_scenarios(
        evidence_dir / "failure_scenarios.json",
        [
            FailureScenario(
                id="loss",
                title="Something goes away",
                expected="refused",
                observed="one was accepted",
                passed=False,
                recoverable_preserved=True,
                completed_without_acknowledgement=False,
                variants=variants,
            )
        ],
    )

    html = write_reports(evidence_dir).html.read_text(encoding="utf-8")

    text = page_check(html).section_text("failures")
    assert "0 of 1 scenarios ended as expected" in text
    for words in (
        "The bridge is taken away.",
        "refused, BRIDGE_UNAVAILABLE",
        "accepted, NOTHING",
        "11 objects were read again.",
        "12 objects were read again.",
        "Not as expected: Something goes away.",
    ):
        assert words in text
    failures = html[html.index('id="failures"') :]
    assert "<details" not in failures[: failures.index("</section>")]


def test_an_unreadable_table_is_reported_and_its_part_is_not_measured(
    evidence_dir: Path, page_check: Callable[[str], Any]
) -> None:
    (evidence_dir / "tracking_results.csv").write_text("sequence_id\nclean-a\n", encoding="utf-8")

    evidence = load_evidence(evidence_dir)
    page = page_check(write_reports(evidence_dir).html.read_text(encoding="utf-8"))

    assert evidence.tables.tracking is None
    assert "tracking_results.csv" in evidence.problems
    assert "tracking_results.csv cannot be read" in " ".join(page.text)
    assert "Not measured" in page.section_text("tracking")


def test_reports_can_be_written_beside_the_evidence(evidence_dir: Path, tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"

    paths = write_reports(evidence_dir, output_dir=target)

    assert paths.html == target / "benchmark_report.html"
    assert paths.markdown.is_file()
    assert not (evidence_dir / "benchmark_report.html").exists()


def test_a_missing_evidence_directory_is_a_structured_error(tmp_path: Path) -> None:
    with pytest.raises(CortexNavError) as raised:
        write_reports(tmp_path / "absent")

    assert raised.value.code is ErrorCode.NOT_FOUND


def test_the_markdown_summary_carries_attribution_and_limitations(evidence_dir: Path) -> None:
    markdown = write_reports(evidence_dir).markdown.read_text(encoding="utf-8")

    for name in ATTRIBUTED:
        assert name in markdown, name
    assert "## Limitations" in markdown
    assert "not clinical validation" in markdown
    assert "<svg" not in markdown
    assert not re.search(r"^### .*\n\n(### |## )", markdown, flags=re.MULTILINE)


def test_a_project_report_is_rendered_from_plain_rows(
    registration_rows: list[RegistrationRow],
    tracking_rows: list[TrackingRow],
    tmp_path: Path,
    page_check: Callable[[str], Any],
) -> None:
    target = tmp_path / "project-report"

    paths = render_project_report(
        target,
        project_id="prj_0123",
        project_name="Phantom session",
        data_origin="synthetic",
        registration_rows=registration_rows,
        tracking_rows=tracking_rows,
    )

    page = page_check(paths.html.read_text(encoding="utf-8"))
    assert "CortexNav project report: Phantom session" in " ".join(page.text)
    assert "prj_0123" in " ".join(page.text)
    assert read_rows(target / "registration_results.csv", RegistrationRow) == registration_rows
    stored, _ = read_gates(target / "gates.json")
    assert stored == paths.gates
    assert "Not measured" in page.section_text("robot")
    assert "Not measured" in page.section_text("performance")


def test_a_project_report_drops_a_table_that_is_no_longer_given(
    registration_rows: list[RegistrationRow], tracking_rows: list[TrackingRow], tmp_path: Path
) -> None:
    render_project_report(
        tmp_path,
        project_id="prj_0123",
        project_name="Phantom session",
        data_origin="synthetic",
        registration_rows=registration_rows,
        tracking_rows=tracking_rows,
    )

    paths = render_project_report(
        tmp_path,
        project_id="prj_0123",
        project_name="Phantom session",
        data_origin="synthetic",
        registration_rows=registration_rows,
    )

    statuses = {gate.id: gate.status for gate in paths.gates}
    assert not (tmp_path / "tracking_results.csv").exists()
    assert statuses["tracking_clean_translation"] is GateStatus.NOT_MEASURED
    assert statuses["point_noisy"] is GateStatus.PASSED


def test_a_project_on_imported_images_makes_no_accuracy_statement(
    tmp_path: Path, page_check: Callable[[str], Any]
) -> None:
    row = RegistrationRow(
        kind="point",
        group="project",
        case_id="reg_01",
        method="weighted_least_squares",
        status="valid",
        transform_returned=True,
        pair_count=6,
        inlier_count=6,
        fre_rms_m=0.0011,
    )

    paths = render_project_report(
        tmp_path,
        project_id="prj_0456",
        project_name="Imported study",
        data_origin="imported",
        registration_rows=[row],
    )

    page = page_check(paths.html.read_text(encoding="utf-8"))
    text = " ".join(page.text)
    assert all(gate.status is GateStatus.NOT_MEASURED for gate in paths.gates)
    assert "1.100" in page.section_text("registration")
    assert "none is given for imported images" in text
    assert "Nothing here is clinical validation" in text
    assert "synthetic fixtures generated by this project" not in text.split("Limitations")[0]
