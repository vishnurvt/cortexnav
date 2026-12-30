"""Gate evaluation: passed, failed and not measured, each from the rows that decide it."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.reporting import (
    GATE_DEFINITIONS,
    GateResult,
    GateStatus,
    NumericalRow,
    RegistrationRow,
    ResultTables,
    RobotRow,
    StackCheckRow,
    TrackingRow,
    evaluate_gates,
    format_gate_value,
    gate_counts,
    read_gates,
    write_gates,
)

EXPECTED_IDS = (
    "coordinate_algebra",
    "import_equivalence",
    "reflection_unit_guard",
    "point_noiseless",
    "point_noisy",
    "outlier_robust",
    "degenerate_rejected",
    "image_registration",
    "tracking_clean_translation",
    "tracking_clean_rotation",
    "tracking_hidden_validity",
    "tracking_timeout",
    "robot_endpoint_position",
    "robot_endpoint_orientation",
    "pointing_geometry",
    "invalidation",
    "persistence",
    "cancellation",
)


def by_id(tables: ResultTables) -> dict[str, GateResult]:
    return {gate.id: gate for gate in evaluate_gates(tables)}


def reachable(scenario: str, **values: object) -> RobotRow:
    base: dict[str, object] = {
        "scenario_id": scenario,
        "category": "reachable",
        "expected_outcome": "succeeded",
        "observed_outcome": "succeeded",
        "endpoint_position_error_m": 0.0004,
        "endpoint_orientation_error_rad": 0.004,
        "pointing_error_m": 0.0002,
    }
    return RobotRow.model_validate({**base, **values})


def test_the_declared_gates_and_their_limits() -> None:
    limits = {gate.id: (gate.comparison, gate.threshold, gate.unit) for gate in GATE_DEFINITIONS}

    assert tuple(gate.id for gate in GATE_DEFINITIONS) == EXPECTED_IDS
    assert limits["coordinate_algebra"] == ("<", 1e-9, "m")
    assert limits["import_equivalence"] == ("<", 1e-6, "m")
    assert limits["point_noiseless"] == ("<", 1e-6, "m")
    assert limits["point_noisy"] == ("<", 0.0015, "m")
    assert limits["image_registration"] == ("<", 0.002, "m")
    assert limits["tracking_clean_translation"] == ("<", 0.002, "m")
    assert limits["tracking_clean_rotation"] == ("<", math.radians(1.0), "rad")
    assert limits["tracking_hidden_validity"] == ("<=", 0.25, "s")
    assert limits["tracking_timeout"] == ("<=", 0.25, "s")
    assert limits["robot_endpoint_position"] == ("<", 0.001, "m")
    assert limits["robot_endpoint_orientation"] == ("<", math.radians(1.0), "rad")
    assert limits["pointing_geometry"] == ("<", 0.001, "m")
    for name in (
        "reflection_unit_guard",
        "outlier_robust",
        "degenerate_rejected",
        "invalidation",
        "persistence",
        "cancellation",
    ):
        assert limits[name] == (">=", 1.0, "fraction")


@pytest.mark.parametrize("tables", [ResultTables(), ResultTables(registration=[], tracking=[])])
def test_without_measurements_every_gate_is_not_measured(tables: ResultTables) -> None:
    gates = evaluate_gates(tables)

    assert len(gates) == 18
    for gate in gates:
        assert gate.status is GateStatus.NOT_MEASURED
        assert gate.measured is None
        assert gate.sample_count == 0
        assert gate.detail
    assert gate_counts(gates) == {"passed": 0, "failed": 0, "not_measured": 18}


def test_measured_values_and_sample_counts_come_from_the_rows(tables: ResultTables) -> None:
    gates = by_id(tables)

    measured = {name: (gate.measured, gate.sample_count) for name, gate in gates.items()}
    assert measured["coordinate_algebra"] == (4.0e-15, 1)
    assert measured["import_equivalence"] == (2.5e-9, 1)
    assert measured["reflection_unit_guard"] == (1.0, 4)
    assert measured["point_noiseless"] == (2.0e-16, 1)
    assert measured["point_noisy"] == (pytest.approx(0.0003), 3)
    assert measured["outlier_robust"] == (1.0, 1)
    assert measured["degenerate_rejected"] == (1.0, 1)
    assert measured["tracking_clean_translation"] == (pytest.approx(0.0005), 4)
    assert measured["tracking_clean_rotation"] == (pytest.approx(0.002), 4)
    assert measured["tracking_hidden_validity"] == (0.20, 3)
    assert measured["tracking_timeout"] == (0.2496, 1)
    statuses = {name: gate.status.value for name, gate in gates.items()}
    assert statuses["image_registration"] == "failed"
    assert [name for name, status in statuses.items() if status == "not_measured"] == list(
        EXPECTED_IDS[12:]
    )
    assert gate_counts(list(gates.values())) == {"passed": 11, "failed": 1, "not_measured": 6}


def test_a_case_without_a_valid_result_counts_against_the_median(tables: ResultTables) -> None:
    gate = by_id(tables)["image_registration"]

    # One valid case and one invalid one: the median falls between them, on no value.
    assert gate.status is GateStatus.FAILED
    assert gate.measured is None
    assert (gate.sample_count, gate.failures) == (2, 1)
    assert "pair-b" in gate.detail
    assert "pair-far" not in gate.detail
    assert "median falls on a case without a value" in gate.detail


def test_the_case_outside_the_capture_range_is_not_part_of_the_gate(
    registration_rows: list[RegistrationRow],
) -> None:
    kept = [row for row in registration_rows if row.case_id != "pair-b"]

    gate = by_id(ResultTables(registration=kept))["image_registration"]

    assert gate.status is GateStatus.PASSED
    assert gate.measured == 0.00029
    assert gate.sample_count == 1


@pytest.mark.parametrize(
    ("value", "status"),
    [(0.0014999, GateStatus.PASSED), (0.0015, GateStatus.FAILED), (0.0031, GateStatus.FAILED)],
)
def test_a_strict_limit_is_not_met_at_the_limit(
    registration_rows: list[RegistrationRow], value: float, status: GateStatus
) -> None:
    rows = [
        row.model_copy(update={"tre_rms_m": value}) if row.group == "noisy" else row
        for row in registration_rows
    ]

    gate = by_id(ResultTables(registration=rows))["point_noisy"]

    assert gate.status is status
    assert gate.measured == value


@pytest.mark.parametrize(
    ("age", "status"), [(0.25, GateStatus.PASSED), (0.2501, GateStatus.FAILED)]
)
def test_an_inclusive_limit_is_met_at_the_limit(
    tracking_rows: list[TrackingRow], age: float, status: GateStatus
) -> None:
    rows = [
        row.model_copy(update={"accepted_age_s": age})
        if (row.sequence_id, row.frame_index) == ("stress-a", 2)
        else row
        for row in tracking_rows
    ]

    gate = by_id(ResultTables(tracking=rows))["tracking_hidden_validity"]

    assert gate.status is status
    assert gate.measured == age


def test_tracking_reported_usable_before_any_accepted_frame_fails(
    tracking_rows: list[TrackingRow],
) -> None:
    rows = [
        row.model_copy(update={"accepted_age_s": None})
        if (row.sequence_id, row.frame_index) == ("stress-a", 1)
        else row
        for row in tracking_rows
    ]

    gate = by_id(ResultTables(tracking=rows))["tracking_hidden_validity"]

    assert gate.status is GateStatus.FAILED
    assert gate.failures == 1
    assert "before any frame had been accepted" in gate.detail


def test_a_clean_frame_that_was_not_accepted_counts_as_a_detection_failure(
    tracking_rows: list[TrackingRow],
) -> None:
    rows = [
        row.model_copy(update={"accepted": False, "translation_error_m": None})
        if row.sequence_id == "clean-a" and row.frame_index in (1, 2, 3)
        else row
        for row in tracking_rows
    ]

    gate = by_id(ResultTables(tracking=rows))["tracking_clean_translation"]

    # One accepted frame out of four: the median is on a frame without a pose.
    assert gate.status is GateStatus.FAILED
    assert gate.measured is None
    assert (gate.sample_count, gate.failures) == (4, 3)
    assert "Detection failures: 3" in gate.detail


def test_a_tracking_table_without_stress_leaves_the_stress_gate_unmeasured(
    tracking_rows: list[TrackingRow],
) -> None:
    clean = [row for row in tracking_rows if row.clean]

    gates = by_id(ResultTables(tracking=clean))

    assert gates["tracking_hidden_validity"].status is GateStatus.NOT_MEASURED
    assert gates["tracking_clean_translation"].status is GateStatus.PASSED


@pytest.mark.parametrize(
    ("update", "reason"),
    [
        ({"first_unusable_age_s": 0.2499, "last_usable_age_s": 0.2489}, "before the age threshold"),
        ({"require_valid_code": ""}, "raised TRACKING_STALE in 0 of 1"),
        ({"last_usable_age_s": 0.2511, "first_unusable_age_s": 0.2521}, "1 losses of validity"),
    ],
)
def test_a_timeout_that_is_early_late_or_not_raised_fails(
    tables: ResultTables, update: dict[str, object], reason: str
) -> None:
    assert tables.validity is not None
    lapse = tables.validity[0].model_copy(update=update)

    gate = by_id(ResultTables(validity=[lapse]))["tracking_timeout"]

    assert gate.status is GateStatus.FAILED
    assert reason in gate.detail


def test_a_lapse_for_another_reason_does_not_measure_the_timeout(tables: ResultTables) -> None:
    assert tables.validity is not None
    lapse = tables.validity[0].model_copy(update={"reason_code": "TRACKING_LOW_QUALITY"})

    assert by_id(ResultTables(validity=[lapse]))["tracking_timeout"].status is (
        GateStatus.NOT_MEASURED
    )


def test_an_undetected_guard_case_fails_the_gate_and_is_named(tables: ResultTables) -> None:
    assert tables.guards is not None
    rows = [
        row.model_copy(update={"detected": False}) if row.category == "factor_1000" else row
        for row in tables.guards
    ]

    gate = by_id(ResultTables(guards=rows))["reflection_unit_guard"]

    assert gate.status is GateStatus.FAILED
    assert gate.measured == 0.75
    assert (gate.sample_count, gate.failures) == (4, 1)
    assert "factor_1000-case" in gate.detail


def test_a_guard_table_missing_a_kind_of_error_is_not_measured(tables: ResultTables) -> None:
    assert tables.guards is not None
    rows = [row for row in tables.guards if row.category != "unknown_unit"]

    gate = by_id(ResultTables(guards=rows))["reflection_unit_guard"]

    assert gate.status is GateStatus.NOT_MEASURED
    assert "unknown_unit" in gate.detail


def test_checks_of_fixture_files_are_outside_the_numerical_gates() -> None:
    rows = [
        NumericalRow(
            suite="import_fixture",
            check="fixture_file_vs_definition",
            case_id="grid-a",
            sample_count=24,
            max_error_m=0.5,
            scale_m=0.1,
        )
    ]

    gates = by_id(ResultTables(numerical=rows))

    assert gates["import_equivalence"].status is GateStatus.NOT_MEASURED
    assert gates["coordinate_algebra"].status is GateStatus.NOT_MEASURED


def test_a_numerical_error_at_the_limit_fails() -> None:
    row = NumericalRow(
        suite="coordinate_algebra",
        check="inverse",
        case_id="batch-9",
        sample_count=32,
        max_error_m=1e-9,
        scale_m=2.0,
    )

    gate = by_id(ResultTables(numerical=[row]))["coordinate_algebra"]

    assert gate.status is GateStatus.FAILED
    assert "batch-9 (inverse)" in gate.detail


def test_a_noiseless_registration_that_is_not_valid_fails_whatever_its_error(
    registration_rows: list[RegistrationRow],
) -> None:
    rows = [
        row.model_copy(update={"status": "excessive_residual"}) if row.group == "noiseless" else row
        for row in registration_rows
    ]

    gate = by_id(ResultTables(registration=rows))["point_noiseless"]

    assert gate.status is GateStatus.FAILED
    assert gate.measured is None
    assert "Not valid: noiseless" in gate.detail


@pytest.mark.parametrize(
    "update", [{"tre_rms_m": 0.005}, {"status": "excessive_residual"}, {"tre_rms_m": None}]
)
def test_a_robust_fit_that_is_not_better_fails(
    registration_rows: list[RegistrationRow], update: dict[str, object]
) -> None:
    rows = [
        row.model_copy(update=update) if row.group == "outlier_robust" else row
        for row in registration_rows
    ]

    gate = by_id(ResultTables(registration=rows))["outlier_robust"]

    assert gate.status is GateStatus.FAILED
    assert gate.measured == 0.0
    assert "Not improved: robust-1" in gate.detail


def test_a_robust_fit_without_its_ordinary_counterpart_is_not_measured(
    registration_rows: list[RegistrationRow],
) -> None:
    rows = [row for row in registration_rows if row.group != "outlier_ordinary"]

    assert by_id(ResultTables(registration=rows))["outlier_robust"].status is (
        GateStatus.NOT_MEASURED
    )


def test_an_accepted_degenerate_fixture_fails(registration_rows: list[RegistrationRow]) -> None:
    rows = [
        row.model_copy(update={"status": "valid"}) if row.group == "degenerate" else row
        for row in registration_rows
    ]

    gate = by_id(ResultTables(registration=rows))["degenerate_rejected"]

    assert gate.status is GateStatus.FAILED
    assert "Accepted: collinear" in gate.detail


def test_robot_gates_pass_from_reachable_scenarios() -> None:
    robot = [
        reachable("preset-a"),
        reachable("preset-b", endpoint_position_error_m=0.0007, pointing_error_m=0.0005),
        RobotRow(
            scenario_id="target-moved",
            category="invalidation",
            expected_outcome="refused",
            observed_outcome="refused",
            error_code="PLAN_STALE",
            invalidation_outcome="execution_prevented",
        ),
    ]

    gates = by_id(ResultTables(robot=robot))

    assert gates["robot_endpoint_position"].measured == 0.0007
    assert gates["robot_endpoint_position"].sample_count == 2
    assert gates["robot_endpoint_orientation"].measured == 0.004
    assert gates["pointing_geometry"].measured == 0.0005
    assert gates["invalidation"].measured == 1.0
    for name in (
        "robot_endpoint_position",
        "robot_endpoint_orientation",
        "pointing_geometry",
        "invalidation",
    ):
        assert gates[name].status is GateStatus.PASSED


def test_robot_gates_fail_on_an_unfinished_motion_and_an_executed_stale_plan() -> None:
    robot = [
        reachable("preset-a"),
        reachable(
            "preset-b",
            observed_outcome="aborted",
            endpoint_position_error_m=None,
            endpoint_orientation_error_rad=None,
            pointing_error_m=0.0031,
        ),
        RobotRow(
            scenario_id="scene-changed",
            category="invalidation",
            expected_outcome="refused",
            observed_outcome="succeeded",
            invalidation_outcome="stale_plan_executed",
        ),
    ]

    gates = by_id(ResultTables(robot=robot))

    assert gates["robot_endpoint_position"].status is GateStatus.FAILED
    assert "Without a completed endpoint: preset-b" in gates["robot_endpoint_position"].detail
    assert gates["pointing_geometry"].status is GateStatus.FAILED
    assert gates["invalidation"].status is GateStatus.FAILED
    assert gates["invalidation"].measured == 0.0
    assert "scene-changed" in gates["invalidation"].detail


def test_full_stack_checks_decide_persistence_and_cancellation() -> None:
    def check(gate: str, check_id: str, passed: bool) -> StackCheckRow:
        return StackCheckRow(
            run_id="interrupted-1",
            run_kind="interrupted",
            gate=gate,
            check_id=check_id,
            expected="kept",
            observed="kept" if passed else "lost",
            passed=passed,
        )

    rows = [
        check("persistence", "inputs-kept", True),
        check("persistence", "job-not-successful", True),
        check("cancellation", "worker-ended", True),
        check("cancellation", "action-ended", False),
    ]

    gates = by_id(ResultTables(full_stack=rows))

    assert gates["persistence"].status is GateStatus.PASSED
    assert gates["persistence"].sample_count == 2
    assert gates["cancellation"].status is GateStatus.FAILED
    assert gates["cancellation"].measured == 0.5
    assert "interrupted-1/action-ended" in gates["cancellation"].detail


def test_gates_round_trip_through_their_file(tables: ResultTables, tmp_path: Path) -> None:
    gates = evaluate_gates(tables)

    path = write_gates(tmp_path / "gates.json", gates, evaluated_utc="2026-03-01T12:00:00.000Z")
    back, evaluated = read_gates(path)

    assert back == gates
    assert evaluated == "2026-03-01T12:00:00.000Z"
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["counts"] == {"passed": 11, "failed": 1, "not_measured": 6}
    assert document["gates"][7]["measured"] is None
    assert [item.name for item in tmp_path.iterdir()] == ["gates.json"]


def test_a_missing_or_damaged_gate_file_is_a_structured_error(tmp_path: Path) -> None:
    with pytest.raises(CortexNavError) as missing:
        read_gates(tmp_path / "gates.json")
    assert missing.value.code is ErrorCode.ARTIFACT_MISSING

    for text in (
        "{",
        "[]",
        '{"schema": "other"}',
        '{"schema": "cortexnav.gates"}',
        '{"schema": "cortexnav.gates", "evaluated_utc": "x", "gates": [{"id": "a"}]}',
    ):
        path = tmp_path / "gates.json"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(CortexNavError) as damaged:
            read_gates(path)
        assert damaged.value.code is ErrorCode.ARTIFACT_CORRUPTED


def test_gate_results_cannot_be_changed_after_evaluation(tables: ResultTables) -> None:
    gate = evaluate_gates(tables)[0]

    with pytest.raises(ValidationError, match="frozen"):
        gate.status = GateStatus.FAILED  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        tables.registration = []  # type: ignore[misc]


@pytest.mark.parametrize(
    ("value", "display", "text"),
    [
        (3.3e-15, "m_sci", "3.30e-15 m"),
        (0.000149, "mm", "0.149 mm"),
        (math.radians(0.5), "deg", "0.500 deg"),
        (0.2498, "ms", "249.8 ms"),
        (0.75, "percent", "75 %"),
        (None, "mm", ""),
    ],
)
def test_gate_values_are_written_with_their_unit(
    value: float | None, display: str, text: str
) -> None:
    assert format_gate_value(value, display) == text


def test_an_unknown_display_unit_is_refused() -> None:
    with pytest.raises(ValueError, match="furlong"):
        format_gate_value(1.0, "furlong")


def test_the_reason_a_suite_did_not_run_is_given_only_where_nothing_was_measured() -> None:
    gates = {
        gate.id: gate
        for gate in evaluate_gates(
            ResultTables(robot=[reachable("preset-a")]), {"robot": "MoveIt 2 is not installed."}
        )
    }

    assert gates["robot_endpoint_position"].status is GateStatus.PASSED
    assert "did not run" not in gates["robot_endpoint_position"].detail
    assert gates["invalidation"].status is GateStatus.NOT_MEASURED
    assert "The robot suite did not run: MoveIt 2 is not installed." in gates["invalidation"].detail
    assert "did not run" not in gates["persistence"].detail


def test_an_invalidation_that_could_not_be_tried_is_not_counted_as_prevented() -> None:
    robot = [
        RobotRow(
            scenario_id=name,
            category="invalidation",
            expected_outcome="refused",
            observed_outcome=observed,
            invalidation_outcome=outcome,
        )
        for name, observed, outcome in (
            ("target-moved", "refused", "execution_prevented"),
            ("scene-changed", "not_planned", "not_tested"),
        )
    ]

    gate = by_id(ResultTables(robot=robot))["invalidation"]

    assert (gate.status, gate.measured, gate.failures) == (GateStatus.FAILED, 0.5, 1)
    assert "Not tested, because no plan was made: scene-changed." in gate.detail
    assert "Not prevented" not in gate.detail


def test_repeated_runs_are_counted_as_runs_of_their_scenario() -> None:
    robot = [
        reachable(f"preset-a#{number}", case_id="preset-a", endpoint_position_error_m=error)
        for number, error in ((1, 0.0002), (2, 0.0006), (3, 0.0001))
    ]

    gate = by_id(ResultTables(robot=robot))["robot_endpoint_position"]

    assert (gate.measured, gate.sample_count) == (0.0006, 3)
    assert "3 runs of 1 reachable scenarios" in gate.detail
    assert "preset-a#2" in gate.detail
