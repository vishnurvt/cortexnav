"""Each suite on a reduced case list, and what each reports when the code under test is wrong.

The reduced list is cut from the repository's benchmark manifest in ``conftest.py``. Tests
that inject a defect replace one function of the code under test for the duration of the
test and check that the suite's own reference notices; nothing is replaced in the tests
that state what the real code achieves.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from benchmarks import metrics
from benchmarks.context import SuiteContext, SuiteOutput
from benchmarks.manifest import BenchmarkManifest
from benchmarks.registry import SUITES, suite_names
from benchmarks.suites import coordinates, image_import, image_registration, point_registration

from mri_robot_core import coordinates as coordinate_library
from mri_robot_core.reporting import (
    GUARD_CATEGORIES,
    GUARD_FILE,
    NUMERICAL_FILE,
    PERFORMANCE_FILE,
    REGISTRATION_FILE,
    TRACKING_FILE,
    VALIDITY_FILE,
    GateStatus,
    ResultTables,
    evaluate_gates,
)

Run = Callable[[str], SuiteOutput]


def gate(tables: ResultTables, identifier: str) -> Any:
    return next(item for item in evaluate_gates(tables) if item.id == identifier)


def test_the_registry_lists_the_suites_in_run_order() -> None:
    assert suite_names() == (
        "coordinates",
        "import",
        "guards",
        "point_registration",
        "image_registration",
        "tracking",
        "performance",
        "robot",
        "full_stack",
        "failure_scenarios",
        "slicer_window",
    )


def test_the_suites_that_start_processes_need_full_mode_and_say_so() -> None:
    needing = {name for name, suite in SUITES.items() if suite.full_only}

    assert needing == {"robot", "full_stack", "failure_scenarios"}
    assert all("--full" in SUITES[name].full_only for name in needing)


def test_every_table_row_belongs_to_exactly_one_suite(suite_output: Run) -> None:
    for name in ("coordinates", "import", "point_registration"):
        for file_name, rows in suite_output(name).tables.items():
            for row in rows:
                owners = [
                    suite.name
                    for suite in SUITES.values()
                    if file_name in suite.owns and suite.owns[file_name](row)
                ]
                assert owners == [name], (file_name, row)


# --------------------------------------------------------------------------------------
# Coordinate algebra
# --------------------------------------------------------------------------------------


def test_coordinate_algebra_agrees_with_the_extended_reference(suite_output: Run) -> None:
    output = suite_output("coordinates")
    rows = output.tables[NUMERICAL_FILE]

    assert output.cases == {"transforms": 10, "chains": 10}
    assert {row.check for row in rows} == {
        "apply_to_points",
        "inverse",
        "inverse_round_trip",
        "composition",
        "lps_mm_to_ras_m",
        "lps_mm_round_trip",
        "quaternion_round_trip",
        "affine_lps_mm_to_ras_m",
        "chain_base_from_voxel",
        "chain_voxel_from_base",
    }
    assert all(row.suite == "coordinate_algebra" and row.sample_count >= 32 for row in rows)
    assert max(row.max_error_m for row in rows) < 1e-12
    assert min(row.scale_m for row in rows) > 0.05
    result = gate(ResultTables(numerical=rows), "coordinate_algebra")
    assert result.status is GateStatus.PASSED
    assert result.sample_count == len(rows) == 10


def test_coordinate_algebra_is_the_same_on_every_run(
    context: SuiteContext, suite_output: Run
) -> None:
    again = coordinates.run(context).tables[NUMERICAL_FILE]

    assert again == suite_output("coordinates").tables[NUMERICAL_FILE]


def test_a_wrong_inverse_in_the_library_fails_the_coordinate_gate(
    context: SuiteContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    def careless_inverse(matrix: Any) -> Any:
        """Transposes the rotation but only negates the translation."""
        T = np.array(matrix, dtype=np.float64)
        T[:3, :3] = T[:3, :3].T.copy()
        T[:3, 3] = -T[:3, 3]
        return T

    monkeypatch.setattr(coordinate_library, "invert_rigid", careless_inverse)

    rows = coordinates.run(context).tables[NUMERICAL_FILE]

    worst = {row.check: row.max_error_m for row in rows}
    assert worst["inverse"] > 1e-3
    assert worst["inverse_round_trip"] > 1e-3
    assert worst["apply_to_points"] < 1e-12
    result = gate(ResultTables(numerical=rows), "coordinate_algebra")
    assert result.status is GateStatus.FAILED
    assert "inverse" in result.detail


# --------------------------------------------------------------------------------------
# Image import
# --------------------------------------------------------------------------------------


def test_import_places_landmarks_where_the_grid_definition_says(suite_output: Run) -> None:
    output = suite_output("import")
    rows = output.tables[NUMERICAL_FILE]
    checks = {(row.suite, row.check, row.case_id) for row in rows}

    assert ("import_equivalence", "nifti_import_vs_definition", "oblique-pir") in checks
    assert ("import_equivalence", "dicom_import_vs_definition", "oblique-pir") in checks
    assert ("import_equivalence", "nifti_import_vs_dicom_import", "oblique-pir") in checks
    assert ("import_equivalence", "nifti_import_vs_definition", "left-handed-las") in checks
    # A classic DICOM series cannot hold a left-handed grid, so that grid has no DICOM form.
    assert ("import_equivalence", "dicom_import_vs_definition", "left-handed-las") not in checks
    assert ("import_fixture", "nifti_file_read_by_simpleitk", "left-handed-las") in checks
    assert sum(row.check == "phantom_nifti_vs_dicom_import" for row in rows) >= 2
    assert all(row.sample_count >= 24 for row in rows)
    assert max(row.max_error_m for row in rows) < 1e-6
    result = gate(ResultTables(numerical=rows), "import_equivalence")
    assert result.status is GateStatus.PASSED
    assert result.sample_count == sum(row.suite == "import_equivalence" for row in rows)


def test_the_analytic_grid_is_worked_out_apart_from_the_importers(
    reduced: BenchmarkManifest,
) -> None:
    grid = next(item for item in reduced.image_import.grids if item.id == "oblique-pir")
    analytic = image_import.AnalyticGrid(grid)
    shape = np.array(grid.shape_ijk)
    centre_index = (shape - 1) / 2.0
    step = np.array([[1.0, 0.0, 0.0]])

    centre = np.asarray(analytic.positions_m(centre_index.reshape(1, 3)), dtype=np.float64)
    moved = np.asarray(analytic.positions_m(centre_index.reshape(1, 3) + step), dtype=np.float64)
    affine = analytic.affine_ras_m()

    # The grid centre sits at the declared centre, and one index step is one voxel long.
    np.testing.assert_allclose(centre[0], grid.centre_m, atol=1e-15)
    assert np.linalg.norm(moved - centre) == pytest.approx(grid.spacing_m[0], rel=1e-14)
    np.testing.assert_allclose(
        metrics.apply(affine, centre_index.reshape(1, 3)), centre, atol=1e-15
    )
    # Axis codes PIR: a right-handed set, so the determinant is positive.
    assert np.linalg.det(affine[:3, :3]) > 0


def test_an_importer_that_mirrors_left_and_right_fails_the_import_gate(
    context: SuiteContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_import = image_import.import_volume

    def mirrored_import(path: Path) -> Any:
        volume = real_import(path)
        affine = np.array(volume.affine_ras_m_from_voxel, dtype=np.float64)
        affine[0, :] *= -1.0
        return SimpleNamespace(data_ijk=volume.data_ijk, affine_ras_m_from_voxel=affine)

    monkeypatch.setattr(image_import, "import_volume", mirrored_import)

    rows = image_import.run(context).tables[NUMERICAL_FILE]

    by_check = {(row.check, row.case_id): row.max_error_m for row in rows}
    assert by_check[("nifti_import_vs_definition", "oblique-pir")] > 0.01
    assert by_check[("dicom_import_vs_definition", "oblique-pir")] > 0.01
    # The files themselves, read without the importers, still agree with the definition.
    assert by_check[("nifti_file_read_by_simpleitk", "oblique-pir")] < 1e-6
    assert gate(ResultTables(numerical=rows), "import_equivalence").status is GateStatus.FAILED


# --------------------------------------------------------------------------------------
# Guards
# --------------------------------------------------------------------------------------


def test_every_injected_error_is_caught_and_every_control_is_accepted(suite_output: Run) -> None:
    rows = suite_output("guards").tables[GUARD_FILE]
    controls = [row for row in rows if row.case_id.endswith("control")]
    injected = [row for row in rows if not row.case_id.endswith("control")]

    assert {row.category for row in rows} == set(GUARD_CATEGORIES)
    assert len({row.case_id for row in rows}) == len(rows)
    assert len({row.subsystem for row in rows}) >= 4
    assert len(controls) >= 4
    assert all(row.observed_status == "accepted" and row.detected for row in controls)
    assert all(row.detected for row in injected), [
        row.case_id for row in injected if not row.detected
    ]
    refused = {row.case_id: row.observed_status for row in injected}
    assert "accepted" not in {
        status for case, status in refused.items() if case != "nifti-unit-supplied-by-caller"
    }
    for category in GUARD_CATEGORIES:
        assert any(row.category == category for row in injected), category
    result = gate(ResultTables(guards=rows), "reflection_unit_guard")
    assert result.status is GateStatus.PASSED
    assert result.sample_count == len(rows)


# --------------------------------------------------------------------------------------
# Point registration
# --------------------------------------------------------------------------------------


def test_point_registration_rows_cover_every_declared_kind_of_case(suite_output: Run) -> None:
    output = suite_output("point_registration")
    rows = output.tables[REGISTRATION_FILE]
    groups = [row.group for row in rows]

    assert output.cases == {
        "noiseless": 2,
        "noisy seeds": 3,
        "outlier seeds": 3,
        "degenerate": 3,
    }
    assert groups.count("noiseless") == 2
    assert groups.count("noisy") == 3
    assert groups.count("outlier_ordinary") == groups.count("outlier_robust") == 3
    assert groups.count("degenerate") == 3
    assert all(row.kind == "point" for row in rows)
    assert {row.seed for row in rows if row.group == "noisy"} == {101, 102, 103}


def test_point_registration_meets_its_gates_on_the_reduced_seeds(suite_output: Run) -> None:
    rows = suite_output("point_registration").tables[REGISTRATION_FILE]
    tables = ResultTables(registration=rows)

    for row in rows:
        if row.group == "noiseless":
            assert row.status == "valid"
            assert row.tre_rms_m is not None
            assert row.tre_rms_m < 1e-9
            assert row.tre_count == 24
        if row.group == "noisy":
            assert row.status == "valid"
            assert row.tre_rms_m is not None
            # 0.25 mm of noise on twelve fiducials cannot give an exact fit or a gross one.
            assert 1e-5 < row.tre_rms_m < 1.5e-3
            assert row.tre_median_m is not None
            assert row.tre_max_m is not None
            assert row.tre_median_m <= row.tre_max_m
        if row.group == "degenerate":
            assert row.status != "valid"
            assert not row.transform_returned
            assert row.tre_rms_m is None
            assert row.failure_code
    for identifier in ("point_noiseless", "point_noisy", "outlier_robust", "degenerate_rejected"):
        assert gate(tables, identifier).status is GateStatus.PASSED, identifier
    assert gate(tables, "point_noisy").sample_count == 3


def test_the_robust_fit_sets_the_gross_errors_aside(
    suite_output: Run, reduced: BenchmarkManifest
) -> None:
    rows = suite_output("point_registration").tables[REGISTRATION_FILE]
    outliers = reduced.point_registration.outliers
    ordinary = {row.seed: row for row in rows if row.group == "outlier_ordinary"}
    robust = {row.seed: row for row in rows if row.group == "outlier_robust"}

    for seed, row in robust.items():
        assert row.pair_count == len(outliers.fiducial_ids)
        assert row.outlier_count == outliers.outlier_count
        assert row.tre_rms_m is not None
        assert ordinary[seed].tre_rms_m is not None
        assert row.tre_rms_m < 0.5 * (ordinary[seed].tre_rms_m or 0.0)
        assert ordinary[seed].status != "valid"


def test_a_shifted_transform_shows_as_exactly_that_error_at_the_targets(
    context: SuiteContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_register = point_registration.register_points
    shift_m = 0.003

    def shifted_register(*arguments: Any, **options: Any) -> Any:
        outcome = real_register(*arguments, **options)
        transform = outcome.T_phantom_from_image
        if transform is None:
            return outcome
        matrix = np.array(transform.matrix, dtype=np.float64)
        matrix[0, 3] += shift_m
        moved = transform.model_copy(update={"matrix": tuple(map(tuple, matrix.tolist()))})
        return dataclasses.replace(outcome, T_phantom_from_image=moved)

    monkeypatch.setattr(point_registration, "register_points", shifted_register)

    rows = point_registration.run(context).tables[REGISTRATION_FILE]

    for row in rows:
        if row.group == "noiseless":
            assert row.tre_rms_m == pytest.approx(shift_m, abs=1e-9)
            assert row.tre_max_m == pytest.approx(shift_m, abs=1e-9)
            assert row.translation_error_m == pytest.approx(shift_m, abs=1e-9)
            assert row.rotation_error_rad == pytest.approx(0.0, abs=1e-9)
    tables = ResultTables(registration=rows)
    assert gate(tables, "point_noiseless").status is GateStatus.FAILED
    assert gate(tables, "point_noisy").status is GateStatus.FAILED


def test_fiducial_pairs_carry_their_frames_and_identifiers() -> None:
    design = point_registration.load_design()
    image_m = design.fiducials_m + 0.01

    pairs = point_registration.build_pairs(design.fiducial_ids, image_m, design.fiducials_m)

    assert len(pairs) == len(design.fiducial_ids) == 12
    assert len(design.targets_m) == 24
    assert pairs[0].image_point.frame == "image_reference"
    assert pairs[0].phantom_point.frame == "phantom"
    assert pairs[0].label == design.fiducial_ids[0]
    assert len({pair.id for pair in pairs}) == 12
    np.testing.assert_allclose(pairs[3].image_point.position_m, image_m[3])
    np.testing.assert_allclose(pairs[3].phantom_point.position_m, design.fiducials_m[3])


# --------------------------------------------------------------------------------------
# Image registration
# --------------------------------------------------------------------------------------


def test_the_true_displacement_turns_about_the_phantom_centre_and_shifts_it(
    reduced: BenchmarkManifest,
) -> None:
    settings = reduced.image_registration
    case = settings.cases[0]
    T_reference_from_phantom = settings.T_image_reference_from_phantom.matrix()
    centre = T_reference_from_phantom[:3, 3].reshape(1, 3)

    T_moving_from_reference = image_registration.true_displacement(T_reference_from_phantom, case)

    assert metrics.rotation_angle(T_moving_from_reference[:3, :3]) == pytest.approx(
        abs(case.angle_rad), abs=1e-12
    )
    np.testing.assert_allclose(
        metrics.apply(T_moving_from_reference, centre),
        centre + np.array(case.translation_m),
        atol=1e-15,
    )
    # A point on the rotation axis through the centre only shifts.
    axis = np.array(case.axis) / np.linalg.norm(case.axis)
    on_axis = centre + 0.04 * axis
    np.testing.assert_allclose(
        metrics.apply(T_moving_from_reference, on_axis),
        on_axis + np.array(case.translation_m),
        atol=1e-15,
    )


def test_image_registration_recovers_the_small_displacement(
    suite_output: Run, reduced: BenchmarkManifest
) -> None:
    output = suite_output("image_registration")
    (row,) = output.tables[REGISTRATION_FILE]
    case = reduced.image_registration.cases[0]

    assert output.cases == {"inside capture range": 1, "outside capture range": 0}
    assert (row.kind, row.group, row.case_id) == ("image", "capture_range", "same-rot05")
    assert row.modality == "t1 to t1"
    assert row.applied_rotation_rad == pytest.approx(abs(case.angle_rad))
    assert row.applied_translation_m == pytest.approx(
        math.sqrt(sum(v * v for v in case.translation_m))
    )
    assert row.status == "valid"
    assert row.tre_count == 36
    assert row.tre_median_m is not None
    assert row.tre_max_m is not None
    # Far better than leaving the images where they were, which leaves the applied shift.
    assert row.tre_median_m < 0.002 < row.applied_translation_m
    assert row.tre_median_m <= row.tre_max_m
    assert row.wall_time_s is not None
    assert row.wall_time_s > 0.0
    result = gate(ResultTables(registration=[row]), "image_registration")
    assert result.status is GateStatus.PASSED
    assert result.measured == row.tre_median_m


# --------------------------------------------------------------------------------------
# Tracking
# --------------------------------------------------------------------------------------


def test_clean_frames_are_accepted_within_the_limits(suite_output: Run) -> None:
    rows = [row for row in suite_output("tracking").tables[TRACKING_FILE] if row.clean]

    assert {row.sequence_id for row in rows} == {"clean-static"}
    assert [row.frame_index for row in rows] == list(range(len(rows)))
    assert all(row.declared_visible and row.accepted and not row.dropped for row in rows)
    assert all(row.translation_error_m is not None for row in rows)
    assert max(row.translation_error_m or 0.0 for row in rows) < 0.002
    assert max(row.rotation_error_rad or 0.0 for row in rows) < math.radians(1.0)
    assert all(row.tracking_usable for row in rows)
    tables = ResultTables(tracking=rows)
    assert gate(tables, "tracking_clean_translation").status is GateStatus.PASSED
    assert gate(tables, "tracking_clean_translation").sample_count == len(rows)
    assert gate(tables, "tracking_clean_rotation").status is GateStatus.PASSED


def test_a_covered_board_stops_being_usable_within_the_age_limit(suite_output: Run) -> None:
    output = suite_output("tracking")
    rows = [row for row in output.tables[TRACKING_FILE] if row.sequence_id == "occlusion"]
    undeclared = [row for row in rows if not row.declared_visible]
    hidden = [row for row in rows if row.true_visible_marker_count == 0]

    assert output.cases["sequences"] == 2
    assert output.cases["frames"] == len(output.tables[TRACKING_FILE])
    assert hidden
    assert not any(row.accepted or row.declared_visible for row in hidden)
    assert all(row.translation_error_m is None for row in hidden)
    assert any(row.tracking_usable for row in hidden)  # still fresh just after the cover
    assert any(not row.tracking_usable for row in hidden)  # and no longer once it is old
    for row in rows:
        if row.tracking_usable:
            assert row.accepted_age_s is not None
            assert row.accepted_age_s <= 0.25
        elif row.accepted_age_s is not None:
            assert row.accepted_age_s > 0.25
    result = gate(ResultTables(tracking=output.tables[TRACKING_FILE]), "tracking_hidden_validity")
    assert result.status is GateStatus.PASSED
    assert result.sample_count == len(undeclared) >= len(hidden)


def test_the_real_time_replay_sees_validity_end_just_after_the_limit(suite_output: Run) -> None:
    lapses = suite_output("tracking").tables[VALIDITY_FILE]

    assert lapses
    for index, lapse in enumerate(lapses):
        assert (lapse.sequence_id, lapse.lapse_index) == ("occlusion", index)
        assert lapse.reason_code == "TRACKING_STALE"
        assert lapse.require_valid_code == "TRACKING_STALE"
        assert lapse.max_age_s == 0.25
        assert lapse.last_usable_age_s <= 0.25 < lapse.first_unusable_age_s
        # The poll runs every millisecond; scheduling may delay it, but not by a frame period.
        assert lapse.first_unusable_age_s < 0.30
    result = gate(ResultTables(validity=lapses), "tracking_timeout")
    assert result.status is GateStatus.PASSED
    assert result.sample_count == len(lapses)


# --------------------------------------------------------------------------------------
# Performance
# --------------------------------------------------------------------------------------


def test_performance_rows_state_repetitions_warmup_and_units(suite_output: Run) -> None:
    output = suite_output("performance")
    rows = output.tables[PERFORMANCE_FILE]
    counts: dict[tuple[str, bool], int] = {}
    for row in rows:
        counts[(row.metric, row.warmup)] = counts.get((row.metric, row.warmup), 0) + 1

    # Two measured repetitions after one warm-up, for each of the two forms or methods.
    assert counts[("image import", False)] == 4
    assert counts[("image import", True)] == 2
    assert counts[("point registration", False)] == 4
    assert counts[("point registration", True)] == 2
    assert counts[("image registration", False)] == 1
    assert ("image registration", True) not in counts
    assert counts[("project save", False)] == counts[("project reopen", False)] == 2
    assert counts[("peak process memory", False)] == 3
    assert counts[("tracking update rate", False)] == 1
    assert counts[("tracking acquisition to pose", False)] >= 20
    assert output.cases["repetitions"] == sum(not row.warmup for row in rows)
    assert output.cases["warm-up runs"] == sum(row.warmup for row in rows)
    assert any("warm-up" in note for note in output.notes)
    for row in rows:
        given = [row.duration_s is not None, row.size_bytes is not None, row.rate_hz is not None]
        assert sum(given) == 1, row


def test_measured_durations_sizes_and_rates_are_plausible(suite_output: Run) -> None:
    rows = suite_output("performance").tables[PERFORMANCE_FILE]
    by_metric: dict[str, list[Any]] = {}
    for row in rows:
        by_metric.setdefault(row.metric, []).append(row)

    assert all(0.0 < row.duration_s < 120.0 for row in rows if row.duration_s is not None)
    memory = {row.case_id: row.size_bytes for row in by_metric["peak process memory"]}
    assert 20e6 < memory["no volume"] < 4e9
    assert all(value >= memory["no volume"] * 0.9 for value in memory.values())
    (rate,) = by_metric["tracking update rate"]
    assert rate.rate_hz == pytest.approx(20.0, rel=0.1)
    latencies = [row.duration_s for row in by_metric["tracking acquisition to pose"]]
    assert max(latencies) < 0.25
    sizes = {row.case_id: row.size_bytes for row in by_metric["project size on disk"]}
    assert 0 < sizes["manifest"] < sizes["project directory"]
