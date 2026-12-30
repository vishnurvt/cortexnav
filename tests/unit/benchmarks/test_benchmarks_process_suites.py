"""How the runner treats suites that need processes, and what their parts decide.

The suites themselves run on real processes in the system tests and in full mode. Here
their results are written by hand, to check the bookkeeping around them.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from benchmarks import runner
from benchmarks.context import SuiteContext, SuiteOutput
from benchmarks.failures import SCENARIOS
from benchmarks.failures.stage import summarise
from benchmarks.live import bench
from benchmarks.manifest import BenchmarkManifest
from benchmarks.registry import SUITES
from benchmarks.runner import run_benchmarks
from benchmarks.suites import full_stack
from benchmarks.suites.full_stack import step_rows
from benchmarks.suites.slicer_window import RUN_FILE, RUN_KIND

from mri_robot_cli.demo.results import Check, DemoSummary, StepResult, StepStatus
from mri_robot_cli.doctor import Check as DoctorCheck
from mri_robot_core.reporting import (
    FULL_STACK_FILE,
    PERFORMANCE_FILE,
    ROBOT_FILE,
    FailureScenario,
    FailureVariant,
    GateStatus,
    PerformanceRow,
    RobotRow,
    StackCheckRow,
    read_failure_scenarios,
    read_rows,
    read_run_manifest,
)

LIVE = ("robot", "full_stack", "failure_scenarios")
Runs = Callable[..., runner.RunResult]


def robot_row(**values: Any) -> RobotRow:
    given = {
        "scenario_id": "reach#1",
        "case_id": "reach",
        "category": "reachable",
        "expected_outcome": "succeeded",
        "observed_outcome": "succeeded",
        "endpoint_position_error_m": 2e-5,
        "endpoint_orientation_error_rad": 1e-4,
        "pointing_error_m": 3e-5,
    }
    return RobotRow(**(given | values))


def variant(passed: bool = True, **values: Any) -> FailureVariant:
    given = {
        "id": "v",
        "injected": "A file is deleted.",
        "expected": "refused",
        "observed": "refused" if passed else "accepted",
        "preserved": True,
        "preserved_check": "Read again.",
        "completed_without_acknowledgement": False,
        "passed": passed,
    }
    return FailureVariant(**(given | values))


@pytest.fixture
def give(monkeypatch: pytest.MonkeyPatch) -> Callable[[str, SuiteOutput | Exception], None]:
    """Lets a registered suite return a written result, or end with an error."""

    def set_result(name: str, result: SuiteOutput | Exception) -> None:
        def run(_context: SuiteContext) -> SuiteOutput:
            if isinstance(result, Exception):
                raise result
            return result

        suites = dict(runner.SUITES)
        suites[name] = replace(suites[name], run=run)
        monkeypatch.setattr(runner, "SUITES", suites)

    return set_result


@pytest.fixture
def runs(reduced_file: Path, work_dir: Path, tmp_path: Path) -> Runs:
    """Runs suites into one evidence directory of the test."""

    def run(mode: str, *only: str, manifest: Path = reduced_file) -> runner.RunResult:
        return run_benchmarks(
            mode=mode,  # type: ignore[arg-type]
            only=only,
            out=tmp_path / "evidence",
            work_dir=work_dir,
            manifest_path=manifest,
            log=lambda _line: None,
        )

    return run


def status(result: runner.RunResult, identifier: str) -> GateStatus:
    return next(gate.status for gate in result.gates if gate.id == identifier)


# --------------------------------------------------------------------------------------
# Blocked suites
# --------------------------------------------------------------------------------------


@pytest.fixture
def only_quickest(monkeypatch: pytest.MonkeyPatch) -> None:
    """Leaves the quickest numerical suite and the ones that need processes in the registry."""
    kept = ("coordinates", *LIVE, "slicer_window")
    monkeypatch.setattr(runner, "SUITES", {name: SUITES[name] for name in kept})


def test_a_quick_run_says_why_the_robot_suites_did_not_run_and_still_passes(
    only_quickest: None, runs: Runs, tmp_path: Path
) -> None:
    result = runs("quick")

    recorded = read_run_manifest(tmp_path / "evidence" / "run_manifest.json").suites
    endpoint = next(gate for gate in result.gates if gate.id == "robot_endpoint_position")
    markdown = result.reports.markdown.read_text(encoding="utf-8")
    assert result.exit_code == 0
    for name in LIVE:
        assert "--full" in recorded[name].blocked
    assert RUN_FILE in recorded["slicer_window"].blocked
    assert endpoint.status is GateStatus.NOT_MEASURED
    assert "quick mode starts no processes" in endpoint.detail
    assert "The robot suite did not run: quick mode starts no processes" in markdown
    for name in (ROBOT_FILE, FULL_STACK_FILE, "failure_scenarios.json"):
        assert not (tmp_path / "evidence" / name).exists()


def test_a_quick_run_keeps_the_robot_results_of_an_earlier_full_run(
    only_quickest: None, runs: Runs, give: Any, tmp_path: Path
) -> None:
    give("robot", SuiteOutput(tables={ROBOT_FILE: [robot_row()]}, cases={"runs": 1}))
    assert runs("full", "robot").exit_code == 1  # The invalidation gate has no case.

    result = runs("quick")

    recorded = read_run_manifest(tmp_path / "evidence" / "run_manifest.json").suites
    assert result.exit_code == 0
    assert (recorded["robot"].mode, recorded["robot"].blocked) == ("full", "")
    assert recorded["full_stack"].blocked
    assert status(result, "robot_endpoint_position") is GateStatus.PASSED


def test_a_full_run_without_the_robot_workspace_is_blocked_and_clears_older_rows(
    runs: Runs, give: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    give("robot", SuiteOutput(tables={ROBOT_FILE: [robot_row()]}, cases={}))
    runs("full", "robot")
    assert (tmp_path / "evidence" / ROBOT_FILE).is_file()
    monkeypatch.setattr(runner, "SUITES", SUITES)

    def checks(_context: object) -> list[DoctorCheck]:
        return [
            DoctorCheck(id=name, title=name, status="missing", detail=f"no {name} here")
            for name in ("ros2_humble", "moveit", "ur_description", "ros2_control")
        ] + [DoctorCheck(id="robot_workspace", title="x", status="present", detail="built")]

    monkeypatch.setattr(bench, "run_checks", checks)

    result = runs("full", "robot")

    assert result.exit_code == 1
    assert "no ros2_humble here" in result.blocked["robot"]
    assert status(result, "robot_endpoint_position") is GateStatus.NOT_MEASURED
    assert not (tmp_path / "evidence" / ROBOT_FILE).exists()


# --------------------------------------------------------------------------------------
# Failure scenarios and unmet declarations
# --------------------------------------------------------------------------------------


def scenario(*variants: FailureVariant) -> FailureScenario:
    return summarise(SCENARIOS[0], list(variants))


def test_failure_scenarios_are_written_shown_side_by_side_and_decide_the_exit_code(
    runs: Runs, give: Any, tmp_path: Path
) -> None:
    good, bad = scenario(variant()), scenario(variant(), variant(False, id="w"))
    path = tmp_path / "evidence" / "failure_scenarios.json"

    give("failure_scenarios", SuiteOutput(tables={}, cases={}, scenarios=(good,)))
    passed = runs("full", "failure_scenarios")
    assert passed.exit_code == 0
    assert read_failure_scenarios(path) == [good]

    unmet = ("failure scenario x: Failed: w.",)
    give("failure_scenarios", SuiteOutput(tables={}, cases={}, scenarios=(bad,), unmet=unmet))
    failed = runs("full", "failure_scenarios")
    markdown = failed.reports.markdown.read_text(encoding="utf-8")
    assert (failed.exit_code, failed.unmet) == (1, unmet)
    assert "accepted" in markdown

    give("failure_scenarios", RuntimeError("the machine went away"))
    assert runs("full", "failure_scenarios").exit_code == 2
    assert not path.exists()


def test_results_of_another_fixture_manifest_do_not_stay_beside_new_ones(
    runs: Runs, give: Any, reduced: BenchmarkManifest, tmp_path: Path
) -> None:
    give("robot", SuiteOutput(tables={ROBOT_FILE: [robot_row()]}, cases={}))
    runs("full", "robot")
    other = tmp_path / "other.json"
    document = reduced.model_copy(update={"id": "another"}).model_dump(mode="json", by_alias=True)
    other.write_text(json.dumps(document), encoding="utf-8")

    runs("quick", "coordinates", manifest=other)

    assert not (tmp_path / "evidence" / ROBOT_FILE).exists()


def test_a_scenario_passes_only_when_every_variant_does() -> None:
    both = scenario(variant(), variant(False, id="w", preserved=False))

    assert both.passed is False
    assert both.recoverable_preserved is False
    assert both.completed_without_acknowledgement is False
    assert both.detail == "Failed: w."
    assert both.observed == "v: refused; w: accepted"
    assert scenario(variant()).passed is True


def test_the_fifteen_scenarios_are_declared_in_order_with_their_expectations() -> None:
    assert [item.title for item in SCENARIOS] == [
        "Left/right orientation error",
        "Incorrect mm/m calibration",
        "Ambiguous NIfTI qform/sform",
        "Mixed DICOM series and duplicate slice positions",
        "Missing/irregular DICOM slice geometry",
        "Collinear or nearly degenerate fiducials",
        "Swapped fiducial identities and outliers",
        "Image registration outside its capture range",
        "Camera occlusion, delayed frames and corrupted calibration",
        "Target or calibration edited after a plan is created",
        "Phantom movement during mock execution",
        "Unreachable pose and collision-blocked plan",
        "Backend restart during scientific processing",
        "Bridge unavailable before planning or disconnected during an action",
        "Missing/corrupted saved artifact on project reopen",
    ]
    variants = [item for entry in SCENARIOS for item in entry.variants]
    assert len({item.id for item in variants}) == len(variants)
    assert all(item.expected and item.injected.endswith(".") for item in variants)


# --------------------------------------------------------------------------------------
# Rows from the steps of a demonstration run
# --------------------------------------------------------------------------------------


def step(identifier: str, state: StepStatus, *checks: bool) -> StepResult:
    return StepResult(
        id=identifier,
        title=identifier,
        status=state,
        message=f"{identifier} says so",
        checks=[Check(name=f"c{i}", passed=ok, detail="d") for i, ok in enumerate(checks)],
    )


def test_steps_become_rows_and_the_checks_of_two_steps_belong_to_gates() -> None:
    plain = step_rows("r", "normal", step("tracking", StepStatus.SUCCEEDED, True))
    stored = step_rows("r", "normal", step("persistence", StepStatus.SUCCEEDED, True, True))
    stopped = step_rows("r", "normal", step("stop_motion", StepStatus.FAILED, True, False))
    skipped = step_rows("r", "normal", step("rviz_capture", StepStatus.SKIPPED))

    assert [(row.gate, row.passed) for row in plain] == [("steps", True)]
    assert [row.gate for row in stored] == ["steps", "persistence", "persistence"]
    assert [(row.gate, row.passed) for row in stopped] == [
        ("steps", False),
        ("cancellation", True),
        ("cancellation", False),
        ("cancellation", False),
    ]
    assert (skipped[0].passed, skipped[0].observed) == (True, "skipped")


def test_a_gate_step_that_never_ran_does_not_leave_its_gate_unmentioned() -> None:
    rows = step_rows("r", "normal", step("persistence", StepStatus.NOT_RUN))

    assert [(row.gate, row.passed) for row in rows] == [("steps", False), ("persistence", False)]


def test_the_performance_table_is_shared_without_overlap() -> None:
    owners = {
        metric: [
            suite.name
            for suite in SUITES.values()
            if PERFORMANCE_FILE in suite.owns
            and suite.owns[PERFORMANCE_FILE](
                PerformanceRow(metric=metric, case_id="c", repetition=0, warmup=False)
            )
        ]
        for metric in ("image import", *full_stack.METRICS)
    }

    assert owners.pop("image import") == ["performance"]
    assert set(map(tuple, owners.values())) == {("full_stack",)}


# --------------------------------------------------------------------------------------
# The run made through the window
# --------------------------------------------------------------------------------------


def summary(form: str) -> str:
    document = DemoSummary(
        statement="s",
        form=form,  # type: ignore[arg-type]
        status=StepStatus.FAILED,
        failed_step="persistence",
        message="Restart and reopen: a file is missing",
        started_utc="2026-12-30T10:00:00.000000Z",
        finished_utc="2026-12-30T10:05:00.000000Z",
        duration_s=300.0,
        demo_manifest={},
        seeds={},
        input_sha256={},
        versions={},
        ports={},
        processes=[],
        project=None,
        files={},
        steps=[
            step("import", StepStatus.SUCCEEDED),
            step("persistence", StepStatus.FAILED, True, False),
        ],
        cleanup_problems=[],
    )
    return json.dumps(document.to_json())


def test_a_recorded_window_run_is_taken_over_and_leaves_the_other_rows_alone(
    runs: Runs, give: Any, tmp_path: Path
) -> None:
    own = StackCheckRow(
        run_id="normal",
        run_kind="normal",
        gate="persistence",
        check_id="c",
        expected="e",
        observed="e",
        passed=True,
    )
    give("full_stack", SuiteOutput(tables={FULL_STACK_FILE: [own]}, cases={}))
    runs("full", "full_stack")
    absent = runs("quick", "slicer_window")
    assert absent.exit_code == 0
    assert RUN_FILE in absent.blocked["slicer_window"]
    assert read_rows(tmp_path / "evidence" / FULL_STACK_FILE, StackCheckRow) == [own]

    (tmp_path / "evidence" / RUN_FILE).write_text(summary("interactive"), encoding="utf-8")
    result = runs("quick", "slicer_window")

    rows = read_rows(tmp_path / "evidence" / FULL_STACK_FILE, StackCheckRow)
    assert rows[0] == own
    assert {row.run_kind for row in rows[1:]} == {RUN_KIND}
    assert [row.passed for row in rows[1:]] == [True, False, True, False, False]
    # A window run that failed counts against the run that records it.
    assert result.exit_code == 1
    assert any("window run" in line for line in result.unmet)


@pytest.mark.parametrize("content", [summary("headless"), "{}", "not JSON"])
def test_a_file_that_is_no_window_run_is_an_error(runs: Runs, tmp_path: Path, content: str) -> None:
    (tmp_path / "evidence").mkdir()
    (tmp_path / "evidence" / RUN_FILE).write_text(content, encoding="utf-8")

    result = runs("quick", "slicer_window")

    assert result.exit_code == 2
    assert RUN_FILE in result.errors["slicer_window"]
