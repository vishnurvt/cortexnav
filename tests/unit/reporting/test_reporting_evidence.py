"""Evidence directories: run manifests, failure scenarios and loading what is there."""

from __future__ import annotations

from pathlib import Path

import pytest

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.reporting import (
    FailureScenario,
    FailureVariant,
    NumericalRow,
    ResultTables,
    RunManifest,
    SuiteRun,
    load_evidence,
    read_failure_scenarios,
    read_run_manifest,
    write_failure_scenarios,
    write_reports,
    write_rows,
    write_run_manifest,
)


def run_manifest() -> RunManifest:
    return RunManifest(
        fixture_manifest_id="unit-fixture",
        fixture_manifest_sha256="ab" * 32,
        fixture_manifest={"id": "unit-fixture", "seeds": [101, 102, 103]},
        fixture_summary={"Point registration seeds": "3 seeds, 101 to 103"},
        suites={
            "coordinates": SuiteRun(
                suite="coordinates",
                mode="quick",
                command="python -m benchmarks --quick --only coordinates",
                started_utc="2026-03-01T12:00:00.000Z",
                finished_utc="2026-03-01T12:00:02.500Z",
                duration_s=2.5,
                commit="0123456789abcdef",
                dirty=False,
                cases={"checks": 34},
                files=("numerical_results.csv",),
                notes=("No warm-up.",),
            )
        },
    )


def test_a_run_manifest_round_trips(tmp_path: Path) -> None:
    manifest = run_manifest()

    path = write_run_manifest(tmp_path / "run_manifest.json", manifest)

    assert read_run_manifest(path) == manifest


def test_failure_scenarios_round_trip(tmp_path: Path) -> None:
    scenarios = [
        FailureScenario(
            id="restart-mid-job",
            title="Service restarted during a registration",
            expected="The job is shown as interrupted.",
            observed="The job was shown as interrupted.",
            passed=True,
        ),
        FailureScenario(
            id="stop-during-motion",
            title="Stop requested during a motion",
            expected="The motion stops.",
            observed="The motion ran to its end.",
            passed=False,
            detail="Acknowledged after the last trajectory point.",
            injected="A stop is requested.",
            recoverable_preserved=True,
            completed_without_acknowledgement=True,
            variants=(
                FailureVariant(
                    id="slow-motion",
                    injected="A stop is requested during a slow motion.",
                    expected="STOPPED",
                    observed="SUCCEEDED",
                    preserved=True,
                    preserved_check="12 objects were read again.",
                    completed_without_acknowledgement=True,
                    passed=False,
                    attempts=2,
                    duration_s=4.25,
                    evidence={"code": "INVALID_STATE", "ids": ["plan_1"]},
                ),
            ),
        ),
    ]

    path = write_failure_scenarios(tmp_path / "failure_scenarios.json", scenarios)

    assert read_failure_scenarios(path) == scenarios


@pytest.mark.parametrize("text", ["{", "[]", '{"schema": "other"}', '{"format": "x"}'])
def test_damaged_evidence_files_are_structured_errors(tmp_path: Path, text: str) -> None:
    for name, read in (
        ("run_manifest.json", read_run_manifest),
        ("failure_scenarios.json", read_failure_scenarios),
    ):
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        with pytest.raises(CortexNavError) as raised:
            read(path)
        assert raised.value.code is ErrorCode.ARTIFACT_CORRUPTED


def test_missing_evidence_files_are_structured_errors(tmp_path: Path) -> None:
    for read in (read_run_manifest, read_failure_scenarios):
        with pytest.raises(CortexNavError) as raised:
            read(tmp_path / "absent.json")
        assert raised.value.code is ErrorCode.ARTIFACT_MISSING


def test_loading_keeps_absent_tables_apart_from_empty_ones(tmp_path: Path) -> None:
    write_rows(tmp_path / "numerical_results.csv", [], NumericalRow)

    evidence = load_evidence(tmp_path)

    assert evidence.tables == ResultTables(numerical=[])
    assert evidence.files == ("numerical_results.csv",)
    assert evidence.environment is None
    assert evidence.run is None
    assert evidence.failure_scenarios is None
    assert evidence.problems == {}


def test_loading_reports_each_unreadable_file_and_keeps_the_rest(
    tables: ResultTables, tmp_path: Path
) -> None:
    assert tables.numerical is not None
    write_rows(tmp_path / "numerical_results.csv", tables.numerical, NumericalRow)
    for name in (
        "run_manifest.json",
        "environment_manifest.json",
        "failure_scenarios.json",
        "guard_results.csv",
    ):
        (tmp_path / name).write_text("damaged", encoding="utf-8")

    evidence = load_evidence(tmp_path)

    assert evidence.tables.numerical == list(tables.numerical)
    assert evidence.tables.guards is None
    assert sorted(evidence.problems) == [
        "environment_manifest.json",
        "failure_scenarios.json",
        "guard_results.csv",
        "run_manifest.json",
    ]
    assert evidence.files == ("numerical_results.csv",)


def test_a_file_in_place_of_the_directory_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "evidence"
    path.write_text("", encoding="utf-8")

    with pytest.raises(CortexNavError) as raised:
        load_evidence(path)

    assert raised.value.code is ErrorCode.NOT_FOUND


def test_the_report_states_the_commands_and_fixtures_of_the_run(tmp_path: Path) -> None:
    write_run_manifest(tmp_path / "run_manifest.json", run_manifest())

    paths = write_reports(tmp_path)

    markdown = paths.markdown.read_text(encoding="utf-8")
    html = paths.html.read_text(encoding="utf-8")
    assert "python -m benchmarks --quick --only coordinates" in markdown
    assert "3 seeds, 101 to 103" in markdown
    assert "unit-fixture" in html
    assert "ab" * 32 in html


def test_a_blocked_suite_is_kept_with_its_reason(tmp_path: Path) -> None:
    ran, blocked = (
        SuiteRun(
            suite=name,
            mode="full",
            command="c",
            started_utc="2026-12-30T10:00:00Z",
            finished_utc="2026-12-30T10:00:01Z",
            duration_s=1.0,
            blocked=reason,
        )
        for name, reason in (("tracking", ""), ("robot", "MoveIt 2: not installed."))
    )
    manifest = RunManifest(
        fixture_manifest_id="m",
        fixture_manifest_sha256="0" * 64,
        fixture_manifest={},
        suites={"tracking": ran, "robot": blocked},
    )
    write_run_manifest(tmp_path / "run_manifest.json", manifest)

    assert load_evidence(tmp_path).blocked_suites() == {"robot": "MoveIt 2: not installed."}
