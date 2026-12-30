"""The benchmark entry point: files written, merging, exit codes and the command line."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from benchmarks.manifest import BenchmarkManifest
from benchmarks.runner import DEFAULT_OUTPUT, RunResult, main, run_benchmarks

from mri_robot_core.reporting import (
    GateStatus,
    NumericalRow,
    RegistrationRow,
    load_evidence,
    read_gates,
    read_rows,
    read_run_manifest,
)

FAST = ("coordinates", "point_registration")


def write_manifest(path: Path, manifest: BenchmarkManifest) -> Path:
    path.write_text(json.dumps(manifest.model_dump(mode="json", by_alias=True)), encoding="utf-8")
    return path


def quiet(_line: str) -> None:
    """The runner's progress lines are not part of what these tests check."""


def statuses(result: RunResult) -> dict[str, GateStatus]:
    return {gate.id: gate.status for gate in result.gates}


@pytest.fixture(scope="module")
def first_run(
    reduced_file: Path, work_dir: Path, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, RunResult]:
    """One run of the two quickest suites into a fresh evidence directory."""
    out = tmp_path_factory.mktemp("evidence")
    result = run_benchmarks(
        mode="quick",
        only=FAST,
        out=out,
        work_dir=work_dir,
        manifest_path=reduced_file,
        command="python -m benchmarks --quick --only coordinates --only point_registration",
        log=quiet,
    )
    return out, result


def test_a_run_writes_tables_gates_manifests_and_both_reports(
    first_run: tuple[Path, RunResult],
) -> None:
    out, result = first_run

    assert sorted(path.name for path in out.iterdir()) == [
        "benchmark_report.html",
        "benchmark_report.md",
        "environment_manifest.json",
        "gates.json",
        "numerical_results.csv",
        "registration_results.csv",
        "run_manifest.json",
    ]
    assert result.ran == FAST
    assert result.errors == {}
    assert result.reports.html == out / "benchmark_report.html"
    stored, _ = read_gates(out / "gates.json")
    assert stored == result.gates


def test_the_exit_code_is_zero_when_every_gate_of_the_suites_that_ran_passed(
    first_run: tuple[Path, RunResult],
) -> None:
    _, result = first_run
    found = statuses(result)

    assert result.exit_code == 0
    for identifier in (
        "coordinate_algebra",
        "point_noiseless",
        "point_noisy",
        "outlier_robust",
        "degenerate_rejected",
    ):
        assert found[identifier] is GateStatus.PASSED, identifier
    # Gates of suites that did not run stay unmeasured and do not count against this run.
    for identifier in (
        "import_equivalence",
        "image_registration",
        "tracking_timeout",
        "robot_endpoint_position",
        "persistence",
    ):
        assert found[identifier] is GateStatus.NOT_MEASURED, identifier


def test_the_run_manifest_records_the_fixtures_and_each_suite(
    first_run: tuple[Path, RunResult], reduced_file: Path
) -> None:
    out, _ = first_run
    run = read_run_manifest(out / "run_manifest.json")
    environment = json.loads((out / "environment_manifest.json").read_text(encoding="utf-8"))

    assert run.fixture_manifest_id == "benchmark-reduced"
    assert run.fixture_manifest == json.loads(reduced_file.read_text(encoding="utf-8"))
    assert list(run.suites) == list(FAST)
    assert run.suites["coordinates"].mode == "quick"
    assert run.suites["coordinates"].files == ("numerical_results.csv",)
    assert run.suites["point_registration"].cases["noisy seeds"] == 3
    assert run.suites["coordinates"].duration_s > 0.0
    assert "--only coordinates" in run.suites["coordinates"].command
    assert environment["test_configuration"]["suites"] == list(FAST)
    assert environment["test_configuration"]["fixture_manifest_sha256"] == (
        run.fixture_manifest_sha256
    )


def test_the_report_states_the_command_and_shows_unrun_parts_as_not_measured(
    first_run: tuple[Path, RunResult],
) -> None:
    out, result = first_run
    markdown = result.reports.markdown.read_text(encoding="utf-8")

    assert "python -m benchmarks --quick --only coordinates --only point_registration" in markdown
    assert "Not measured. No tracking result has been recorded." in markdown
    assert "Not measured. No robot scenario" in markdown
    assert markdown.count("| not measured |") == sum(
        gate.status is GateStatus.NOT_MEASURED for gate in result.gates
    )
    assert "://" not in (out / "benchmark_report.html").read_text(encoding="utf-8")


def test_running_one_suite_again_replaces_only_its_own_rows(
    first_run: tuple[Path, RunResult], reduced_file: Path, work_dir: Path
) -> None:
    out, _ = first_run
    before_points = read_rows(out / "registration_results.csv", RegistrationRow)
    before_numbers = read_rows(out / "numerical_results.csv", NumericalRow)

    result = run_benchmarks(
        mode="quick",
        only=("coordinates",),
        out=out,
        work_dir=work_dir,
        manifest_path=reduced_file,
        log=quiet,
    )

    run = read_run_manifest(out / "run_manifest.json")
    assert result.exit_code == 0
    assert result.ran == ("coordinates",)
    assert read_rows(out / "registration_results.csv", RegistrationRow) == before_points
    assert read_rows(out / "numerical_results.csv", NumericalRow) == before_numbers
    assert list(run.suites) == list(FAST)
    assert statuses(result)["point_noisy"] is GateStatus.PASSED


def test_report_only_renders_again_without_running_anything(
    first_run: tuple[Path, RunResult], capsys: pytest.CaptureFixture[str]
) -> None:
    out, _ = first_run
    tables_before = {
        path.name: path.read_bytes() for path in out.iterdir() if path.suffix == ".csv"
    }
    (out / "benchmark_report.html").unlink()

    code = main(["--report-only", "--out", str(out)])

    printed = capsys.readouterr().out
    assert code == 0
    assert (out / "benchmark_report.html").is_file()
    assert "PASSED" in printed
    assert "NOT_MEASURED" in printed
    assert tables_before == {
        path.name: path.read_bytes() for path in out.iterdir() if path.suffix == ".csv"
    }


def test_a_gate_that_fails_gives_exit_code_one_and_is_named_with_its_cases(
    reduced: BenchmarkManifest, work_dir: Path, tmp_path: Path
) -> None:
    # Fiducials localised twenty times worse than the gate assumes: 5 mm instead of 0.25 mm.
    points = reduced.point_registration.model_copy(update={"noise_sigma_m": 0.005})
    manifest = write_manifest(
        tmp_path / "noisy.json", reduced.model_copy(update={"point_registration": points})
    )
    lines: list[str] = []

    result = run_benchmarks(
        mode="quick",
        only=("point_registration",),
        out=tmp_path / "evidence",
        work_dir=work_dir,
        manifest_path=manifest,
        log=lines.append,
    )

    noisy = next(gate for gate in result.gates if gate.id == "point_noisy")
    assert result.exit_code == 1
    assert noisy.status is GateStatus.FAILED
    assert noisy.sample_count == 3
    assert any(
        line.startswith("Not passed in this run: Noisy point registration") for line in lines
    )
    markdown = result.reports.markdown.read_text(encoding="utf-8")
    assert "Failed: Noisy point registration." in markdown
    rows = read_rows(tmp_path / "evidence" / "registration_results.csv", RegistrationRow)
    assert len([row for row in rows if row.group == "noisy"]) == 3


def test_a_suite_that_ends_with_an_error_gives_exit_code_two_and_clears_its_rows(
    reduced_file: Path, work_dir: Path, tmp_path: Path
) -> None:
    out = tmp_path / "evidence"
    both = ("coordinates", "import")
    first = run_benchmarks(
        mode="quick", only=both, out=out, work_dir=work_dir, manifest_path=reduced_file, log=quiet
    )
    assert first.exit_code == 0
    assert statuses(first)["import_equivalence"] is GateStatus.PASSED

    # A work directory in which the import suite cannot make its folder: a file is in the way.
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    (blocked / "import").write_text("in the way", encoding="utf-8")
    lines: list[str] = []

    result = run_benchmarks(
        mode="quick",
        only=("import",),
        out=out,
        work_dir=blocked,
        manifest_path=reduced_file,
        log=lines.append,
    )

    found = statuses(result)
    rows = read_rows(out / "numerical_results.csv", NumericalRow)
    run = read_run_manifest(out / "run_manifest.json")
    assert result.exit_code == 2
    assert list(result.errors) == ["import"]
    assert found["import_equivalence"] is GateStatus.NOT_MEASURED
    assert found["coordinate_algebra"] is GateStatus.PASSED
    assert rows
    assert {row.suite for row in rows} == {"coordinate_algebra"}
    assert "ended with an error" in run.suites["import"].notes[0]
    assert run.suites["import"].cases == {}
    assert any(line.startswith("import: ended with an error") for line in lines)


def test_unknown_suites_and_those_that_need_full_mode_are_refused_by_name(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    for name, message in (("robot", "add --full"), ("nonsense", "invalid choice")):
        with pytest.raises(SystemExit) as raised:
            main(["--only", name, "--out", str(tmp_path / "evidence")])
        assert raised.value.code == 2
        assert message in capsys.readouterr().err
    assert not (tmp_path / "evidence").exists()


def test_report_only_needs_an_existing_directory(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["--report-only", "--out", str(tmp_path / "absent")])

    assert raised.value.code == 2
    assert "existing evidence directory" in capsys.readouterr().err


def test_quick_and_full_cannot_be_combined(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["--quick", "--full"])

    assert raised.value.code == 2
    assert "not allowed with" in capsys.readouterr().err


def test_the_command_line_runs_a_suite_and_returns_its_exit_code(
    reduced_file: Path, work_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "evidence"

    code = main(
        [
            "--quick",
            "--only",
            "coordinates",
            "--out",
            str(out),
            "--work-dir",
            str(work_dir),
            "--manifest",
            str(reduced_file),
        ]
    )

    printed = capsys.readouterr().out
    assert code == 0
    assert "PASSED       Coordinate algebra" in printed
    assert load_evidence(out).tables.numerical
    assert (
        read_run_manifest(out / "run_manifest.json")
        .suites["coordinates"]
        .command.startswith("python -m benchmarks --quick --only coordinates")
    )


def test_the_default_evidence_directory_is_inside_the_repository_artifacts() -> None:
    assert DEFAULT_OUTPUT.parts[-2:] == ("artifacts", "evidence")
