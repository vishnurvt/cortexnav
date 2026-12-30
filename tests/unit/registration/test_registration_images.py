"""Rigid image registration: accuracy gate, direction, outputs, cancellation, failures."""

from __future__ import annotations

import json

import numpy as np
import pytest
import SimpleITK as sitk  # noqa: N813 - the library's conventional alias

from mri_robot_core.clock import monotonic_ns
from mri_robot_core.coordinates import apply_to_points, make_rigid, rotation_from_euler_xyz
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import FRAME_IMAGE_REFERENCE, RegistrationStatus, Transform
from mri_robot_core.registration import (
    QUALITY_FLAGS,
    GridImage,
    ImageFitSettings,
    default_image_registration_parameters,
    evaluate_landmark_error,
    register_images_rigid,
    resample_moving_to_fixed_grid,
    rigid_ras_m_from_itk_transform_text,
)

MOVING_FRAME = "image_moving:vol_moving"
NOISY_OTHER = {"modality": "B", "noise_sigma": 0.02, "bias": 0.15}

GATE_CASES = {
    "same-small": {"rotation_deg": (4, -3, 5), "translation_mm": (3, -4, 2)},
    "same-rotation-x": {"rotation_deg": (18, 0, 0), "translation_mm": (0, 6, -5)},
    "same-oblique-noise": {
        "rotation_deg": (-10, 12, 8),
        "translation_mm": (8, 5, -6),
        "noise_sigma": 0.03,
        "seed": 2,
    },
    "same-translation": {"translation_mm": (-12, 9, 7), "noise_sigma": 0.01, "seed": 3},
    "same-flipped-grid": {
        "rotation_deg": (6, -4, 8),
        "translation_mm": (5, -7, 4),
        "flip_moving_first_axis": True,
    },
    "same-rotation-large": {
        "rotation_deg": (0, 22, -8),
        "translation_mm": (6, 0, 4),
        "noise_sigma": 0.02,
        "seed": 8,
    },
    "other-clean": {"rotation_deg": (6, -4, 8), "translation_mm": (5, -7, 4), "modality": "B"},
    "other-noise-bias": {
        "rotation_deg": (6, -4, 8),
        "translation_mm": (5, -7, 4),
        "seed": 3,
        **NOISY_OTHER,
    },
    "other-rotation-z": {
        "rotation_deg": (0, 0, 15),
        "translation_mm": (-6, 4, 3),
        "modality": "B",
        "noise_sigma": 0.01,
        "bias": 0.1,
        "seed": 4,
    },
    "other-oblique": {
        "rotation_deg": (-9, 7, -12),
        "translation_mm": (4, 8, -5),
        "seed": 5,
        **NOISY_OTHER,
    },
    "other-translation": {
        "translation_mm": (10, -8, 6),
        "modality": "B",
        "noise_sigma": 0.02,
        "bias": 0.2,
        "seed": 6,
    },
    "other-rotation-y": {
        "rotation_deg": (0, -14, 0),
        "modality": "B",
        "noise_sigma": 0.015,
        "bias": 0.1,
        "seed": 7,
    },
}
"""Rotations, translations, noise levels and two contrasts; six cases of each contrast."""

WITHOUT_PROBE = {"probe_rotation_deg": 0.0}
"""Skips the capture probe in tests that are about something else."""


def _landmark_error_m(case, outcome):
    reference, moving = case.landmarks()
    return evaluate_landmark_error(outcome.T_image_moving_from_image_reference, reference, moving)


@pytest.fixture(scope="module")
def gate_runs(image_case_factory):
    """Every gate case registered once with the default settings."""
    runs = {}
    for name, perturbation in GATE_CASES.items():
        case = image_case_factory(name, **perturbation)
        runs[name] = (case, register_images_rigid(case.fixed, case.moving, registration_id=name))
    return runs


@pytest.fixture(scope="module")
def baseline(gate_runs):
    """A clean same-contrast case and its registration."""
    return gate_runs["same-small"]


# --------------------------------------------------------------------------------------
# Accuracy gate
# --------------------------------------------------------------------------------------


@pytest.mark.gate
def test_median_landmark_error_is_below_two_millimetres_across_cases(gate_runs):
    lines = []
    medians_mm = []
    for name, (case, outcome) in gate_runs.items():
        assert outcome.T_image_moving_from_image_reference is not None, name
        summary = _landmark_error_m(case, outcome)
        medians_mm.append(1000.0 * summary.median_m)
        lines.append(
            f"{name:<22} contrast {case.modality}  median {1000.0 * summary.median_m:5.2f} mm  "
            f"max {1000.0 * summary.max_m:5.2f} mm  {outcome.status.value:<18} "
            f"{outcome.elapsed_s:4.1f} s"
        )
    overall_mm = float(np.median(medians_mm))
    report = "\n".join(
        [
            *lines,
            f"median over {len(medians_mm)} cases {overall_mm:.2f} mm, worst case "
            f"{max(medians_mm):.2f} mm (12 independent landmarks per case)",
        ]
    )
    print(report)
    assert len(gate_runs) >= 10
    assert {case.modality for case, _ in gate_runs.values()} == {"A", "B"}
    assert overall_mm < 2.0, report
    assert max(medians_mm) < 2.0, report


@pytest.mark.gate
def test_every_gate_case_is_valid_unless_its_field_of_view_cuts_the_object(gate_runs):
    not_valid = {}
    for name, (case, outcome) in gate_runs.items():
        if outcome.is_valid:
            assert _landmark_error_m(case, outcome).median_m < 0.002, name
            assert outcome.result.diagnostics["quality_flags"] == []
        else:
            assert outcome.status is RegistrationStatus.EXCESSIVE_RESIDUAL, name
            not_valid[name] = outcome.result.diagnostics["quality_flags"]

    # In one case the displaced object reaches a face of the tight moving grid. Its error is
    # 0.9 mm, but a cut object is outside the range in which validity was demonstrated.
    assert not_valid == {"other-oblique": ["field_of_view_cuts_object"]}
    cut = gate_runs["other-oblique"][1].result.diagnostics["field_of_view"]
    assert cut["worst_face"]["image"] == "moving"
    assert cut["worst_face"]["share"] > 0.01


@pytest.mark.gate
def test_the_cut_gate_case_is_valid_on_a_moving_grid_with_a_margin(image_case_factory):
    case = image_case_factory(
        "other-oblique-margin", moving_shape=(44, 52, 48), **GATE_CASES["other-oblique"]
    )

    outcome = register_images_rigid(case.fixed, case.moving)

    assert outcome.status is RegistrationStatus.VALID, outcome.result.status_detail
    assert _landmark_error_m(case, outcome).median_m < 0.002
    assert outcome.result.diagnostics["field_of_view"]["worst_face"]["share"] == 0.0


# --------------------------------------------------------------------------------------
# Direction
# --------------------------------------------------------------------------------------


def test_both_directions_carry_their_frames_and_are_exact_inverses(baseline):
    _, outcome = baseline
    forward = outcome.T_image_moving_from_image_reference
    backward = outcome.T_image_reference_from_image_moving

    assert (forward.parent_frame, forward.child_frame) == (MOVING_FRAME, FRAME_IMAGE_REFERENCE)
    assert (backward.parent_frame, backward.child_frame) == (FRAME_IMAGE_REFERENCE, MOVING_FRAME)
    assert forward.name == f"T_{MOVING_FRAME}_from_image_reference"
    assert forward.id == "same-small.T_image_moving_from_image_reference"
    assert backward.id == "same-small.T_image_reference_from_image_moving"
    assert outcome.result.T_image_moving_from_image_reference_id == forward.id
    assert outcome.result.T_image_reference_from_image_moving_id == backward.id
    assert forward.valid
    assert backward.valid
    np.testing.assert_allclose(forward.as_array() @ backward.as_array(), np.eye(4), atol=1e-12)
    rotation = forward.as_array()[:3, :3]
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("name", ["same-rotation-x", "other-translation", "same-flipped-grid"])
def test_a_known_landmark_maps_correctly_both_ways_and_wrongly_when_reversed(gate_runs, name):
    case, outcome = gate_runs[name]
    forward = outcome.T_image_moving_from_image_reference.as_array()
    backward = outcome.T_image_reference_from_image_moving.as_array()
    # The centre of the small bright sphere, in image_reference, and where the case's true
    # displacement puts it in the moving image.
    landmark_reference_m = np.array([-0.012, -0.034, 0.034])
    landmark_moving_m = apply_to_points(
        case.T_image_moving_from_image_reference, landmark_reference_m
    )
    displacement_m = float(np.linalg.norm(landmark_moving_m - landmark_reference_m))
    assert displacement_m > 0.008, "the case must move the landmark for the test to mean anything"

    to_moving = apply_to_points(forward, landmark_reference_m)
    to_reference = apply_to_points(backward, landmark_moving_m)

    assert np.linalg.norm(to_moving - landmark_moving_m) < 0.002
    assert np.linalg.norm(to_reference - landmark_reference_m) < 0.002
    # Used the wrong way round, each transform misses by about twice the displacement.
    assert np.linalg.norm(apply_to_points(backward, landmark_reference_m) - landmark_moving_m) > (
        1.5 * displacement_m
    )
    assert np.linalg.norm(apply_to_points(forward, landmark_moving_m) - landmark_reference_m) > (
        1.5 * displacement_m
    )


def test_the_moving_image_shows_the_landmark_where_the_forward_transform_says(baseline):
    # Independent of any landmark bookkeeping: the brightest structure of the fixed image is
    # looked up in the moving image through the transform, by voxel value.
    case, outcome = baseline
    fixed, moving = case.fixed, case.moving
    sphere_reference_m = np.array([-0.012, -0.034, 0.034])
    forward = outcome.T_image_moving_from_image_reference.as_array()

    def value_at(image, point_m):
        index = np.linalg.solve(image.affine_ras_m_from_voxel, [*point_m, 1.0])[:3]
        return float(image.data_ijk[tuple(np.rint(index).astype(int))])

    assert value_at(fixed, sphere_reference_m) > 0.9
    assert value_at(moving, apply_to_points(forward, sphere_reference_m)) > 0.9
    # The same lookup through the inverse lands in ordinary tissue.
    backward = outcome.T_image_reference_from_image_moving.as_array()
    assert value_at(moving, apply_to_points(backward, sphere_reference_m)) < 0.8


# --------------------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------------------


def test_the_resampled_moving_image_is_on_exactly_the_fixed_grid(baseline):
    case, outcome = baseline
    resampled = outcome.resampled_moving

    assert resampled.shape_ijk == case.fixed.shape_ijk
    np.testing.assert_allclose(
        resampled.affine_ras_m_from_voxel, case.fixed.affine_ras_m_from_voxel, atol=1e-15
    )
    assert resampled.volume_id == case.moving.volume_id
    assert resampled.data_ijk.dtype == np.float32
    before = resample_moving_to_fixed_grid(case.fixed, case.moving)
    fixed_data = np.asarray(case.fixed.data_ijk)
    difference_after = float(np.abs(resampled.data_ijk - fixed_data).mean())
    difference_before = float(np.abs(before.data_ijk - fixed_data).mean())
    assert difference_after < 0.25 * difference_before
    assert np.corrcoef(resampled.data_ijk.ravel(), fixed_data.ravel())[0, 1] > 0.98


def test_resampling_with_the_returned_transform_reproduces_the_output(baseline):
    case, outcome = baseline

    again = resample_moving_to_fixed_grid(
        case.fixed, case.moving, outcome.T_image_moving_from_image_reference
    )

    np.testing.assert_allclose(again.data_ijk, outcome.resampled_moving.data_ijk, atol=1e-5)
    with pytest.raises(CortexNavError) as caught:
        resample_moving_to_fixed_grid(
            case.fixed, case.moving, outcome.T_image_reference_from_image_moving
        )
    assert caught.value.code is ErrorCode.FRAME_MISMATCH
    with pytest.raises(CortexNavError) as caught:
        resample_moving_to_fixed_grid(case.fixed, case.moving, interpolator="nearest")
    assert caught.value.code is ErrorCode.INVALID_INPUT


def test_the_trace_covers_every_level_and_the_stop_reason_is_recorded(baseline):
    _, outcome = baseline
    result = outcome.result
    trace = result.metric_trace

    assert trace, "the metric trace is empty"
    assert [point.level for point in trace] == sorted(point.level for point in trace)
    assert {point.level for point in trace} == {0, 1, 2}
    for level in range(3):
        iterations = [point.iteration for point in trace if point.level == level]
        assert iterations == list(range(len(iterations)))
    assert result.iterations == len(trace)
    assert all(np.isfinite(point.metric) for point in trace)
    levels = result.diagnostics["levels"]
    assert [entry["level"] for entry in levels] == [0, 1, 2]
    for entry in levels:
        assert "Step too small" in entry["stop_reason"] or "Maximum number" in entry["stop_reason"]
        assert 1 <= entry["iterations"] <= result.parameters.max_iterations
    assert result.stop_reason == levels[-1]["stop_reason"]
    assert result.final_metric == result.diagnostics["metric_at_result"]
    assert result.diagnostics["metric_at_result"] < result.diagnostics["metric_at_start"]
    assert 0.5 < result.diagnostics["overlap_fraction"] <= 1.0
    assert "not measured" in result.diagnostics["accuracy"]


def test_the_transform_file_and_the_configuration_describe_the_run(baseline):
    case, outcome = baseline
    forward = outcome.T_image_moving_from_image_reference.as_array()

    np.testing.assert_allclose(
        rigid_ras_m_from_itk_transform_text(outcome.transform_file_text), forward, atol=1e-9
    )
    configuration = json.loads(json.dumps(outcome.processing_configuration))
    assert configuration["parameters"]["metric"] == "mattes_mutual_information"
    assert configuration["parameters"]["interpolator"] == "linear"
    assert configuration["parameters"]["optimizer"] == "regular_step_gradient_descent"
    assert configuration["parameters"]["shrink_factors"] == [4, 2, 1]
    assert configuration["parameters"]["smoothing_sigmas_m"] == [0.004, 0.002, 0.0]
    assert configuration["parameters"]["seed"] == 0
    assert configuration["sampling_seed_given_to_simpleitk"] == 1
    assert configuration["settings"] == json.loads(json.dumps(ImageFitSettings().__dict__))
    assert configuration["initialisation"] == "moments"
    assert len(configuration["sampling_fraction_per_level"]) == 3
    assert configuration["library"]["SimpleITK"]
    assert "fixed-image points to moving-image points" in configuration["transform_direction"]
    assert configuration["fixed"]["shape_ijk"] == list(case.fixed.shape_ijk)
    assert configuration["moving"]["frame"] == MOVING_FRAME
    json.dumps(outcome.result.model_dump(mode="json"))


def test_the_record_carries_identity_revisions_and_timing(image_case_factory):
    case = image_case_factory("record", rotation_deg=(3, 2, -4), translation_mm=(2, -3, 1))

    outcome = register_images_rigid(
        case.fixed,
        case.moving,
        default_image_registration_parameters(additional=WITHOUT_PROBE),
        registration_id="reg-9",
        version=4,
        input_revisions={"volume:vol_fixed": 2, "volume:vol_moving": 5},
        job_id="job-3",
        created_utc="2030-01-02T03:04:05.000000Z",
    )

    result = outcome.result
    assert (result.id, result.version, result.job_id) == ("reg-9", 4, "job-3")
    assert (result.fixed_volume_id, result.moving_volume_id) == ("vol_fixed", "vol_moving")
    assert result.input_revisions == {"volume:vol_fixed": 2, "volume:vol_moving": 5}
    assert result.created_utc == "2030-01-02T03:04:05.000000Z"
    assert outcome.T_image_moving_from_image_reference.version == 4
    assert "capture_probe" not in result.diagnostics
    assert 0.0 < outcome.elapsed_s == result.diagnostics["elapsed_s"]
    assert outcome.is_valid
    assert outcome.error() is None
    outcome.raise_for_status()


# --------------------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------------------


def test_the_same_seed_repeats_exactly_and_another_seed_samples_differently(image_case_factory):
    case = image_case_factory(
        "seeded", rotation_deg=(5, -6, 4), translation_mm=(4, 3, -5), seed=9, **NOISY_OTHER
    )

    def run(seed):
        parameters = default_image_registration_parameters(seed=seed, additional=WITHOUT_PROBE)
        return register_images_rigid(case.fixed, case.moving, parameters)

    first, second, other = run(0), run(0), run(1)

    assert (
        first.T_image_moving_from_image_reference.matrix
        == second.T_image_moving_from_image_reference.matrix
    )
    assert first.result.metric_trace == second.result.metric_trace
    assert first.result.metric_trace != other.result.metric_trace
    assert _landmark_error_m(case, first).median_m < 0.002
    assert _landmark_error_m(case, other).median_m < 0.002


@pytest.mark.parametrize(
    ("additional", "interpolator"),
    [
        ({"sampling_strategy": "regular"}, "linear"),
        ({"sampling_strategy": "none"}, "linear"),
        ({"initializer": "geometry"}, "linear"),
        ({"initializer": "none"}, "linear"),
        ({}, "bspline"),
    ],
    ids=["regular-sampling", "every-voxel", "geometry-start", "identity-start", "bspline"],
)
def test_each_declared_alternative_setting_registers_and_is_recorded(
    image_case_factory, additional, interpolator
):
    case = image_case_factory("settings", rotation_deg=(5, -4, 6), translation_mm=(4, -5, 3))
    parameters = default_image_registration_parameters(
        interpolator=interpolator, additional={**WITHOUT_PROBE, **additional}
    )

    outcome = register_images_rigid(case.fixed, case.moving, parameters)

    assert outcome.status is RegistrationStatus.VALID, outcome.result.status_detail
    assert _landmark_error_m(case, outcome).median_m < 0.001
    configuration = outcome.processing_configuration
    assert configuration["parameters"]["interpolator"] == interpolator
    for name, value in additional.items():
        assert configuration["settings"][name] == value
    assert configuration["initialisation"] == additional.get("initializer", "moments")


# --------------------------------------------------------------------------------------
# Progress and cancellation
# --------------------------------------------------------------------------------------


def test_progress_is_reported_in_order_and_never_goes_back(image_case_factory):
    case = image_case_factory("progress", rotation_deg=(3, 2, -4), translation_mm=(2, -3, 1))
    reports = []

    outcome = register_images_rigid(case.fixed, case.moving, progress=reports.append)

    stages = [report.stage for report in reports]
    assert stages[-2:] == ["checking", "resampling"]
    assert set(stages[:-2]) == {"optimising"}
    fractions = [report.fraction for report in reports]
    assert fractions == sorted(fractions)
    assert fractions[0] >= 0.0
    assert fractions[-1] <= 1.0
    optimising = [report for report in reports if report.stage == "optimising"]
    assert len(optimising) == outcome.result.iterations
    assert {report.level for report in optimising} == {0, 1, 2}
    assert all(report.level_count == 3 and report.max_iterations == 300 for report in reports)
    assert [report.metric for report in optimising] == [
        point.metric for point in outcome.result.metric_trace
    ]


@pytest.mark.failure_scenario
def test_cancelling_a_running_registration_stops_it_quickly(image_case_factory):
    case = image_case_factory(
        "cancel", rotation_deg=(8, -6, 10), translation_mm=(6, -5, 7), seed=3, **NOISY_OTHER
    )
    state = {"polls": 0, "requested_ns": None}

    def should_cancel():
        state["polls"] += 1
        if state["polls"] >= 25 and state["requested_ns"] is None:
            state["requested_ns"] = monotonic_ns()
        return state["requested_ns"] is not None

    uninterrupted = register_images_rigid(case.fixed, case.moving)
    with pytest.raises(CortexNavError) as caught:
        register_images_rigid(case.fixed, case.moving, should_cancel=should_cancel)
    stopped_after_s = (monotonic_ns() - state["requested_ns"]) / 1e9

    assert caught.value.code is ErrorCode.JOB_CANCELLED
    # Two polls precede the optimiser and the 25th poll asked to stop: 22 iterations ran.
    assert caught.value.details["iterations"] == 22
    assert uninterrupted.result.iterations > 100, "the run must be long enough to interrupt"
    assert state["polls"] == 25, "nothing is polled again once cancellation was requested"
    report = (
        f"stopped {1000.0 * stopped_after_s:.0f} ms after the request; the uninterrupted run "
        f"takes {uninterrupted.elapsed_s:.2f} s and {uninterrupted.result.iterations} iterations"
    )
    print(report)
    assert stopped_after_s < 0.25 * uninterrupted.elapsed_s, report
    assert stopped_after_s < 1.0, report


@pytest.mark.failure_scenario
def test_a_cancellation_requested_before_the_start_does_no_work(baseline):
    case, _ = baseline

    with pytest.raises(CortexNavError) as caught:
        register_images_rigid(case.fixed, case.moving, should_cancel=lambda: True)

    assert caught.value.code is ErrorCode.JOB_CANCELLED
    assert caught.value.details["iterations"] == 0


@pytest.mark.failure_scenario
def test_cancelling_during_the_checks_after_optimisation_also_stops(image_case_factory):
    case = image_case_factory("cancel-late", rotation_deg=(3, 2, -4), translation_mm=(2, -3, 1))
    state = {"checking": False}

    def progress(report):
        state["checking"] = state["checking"] or report.stage == "checking"

    with pytest.raises(CortexNavError) as caught:
        register_images_rigid(
            case.fixed, case.moving, progress=progress, should_cancel=lambda: state["checking"]
        )

    assert caught.value.code is ErrorCode.JOB_CANCELLED
    assert caught.value.details["iterations"] > 0


@pytest.mark.failure_scenario
def test_an_exception_from_a_callback_is_raised_unchanged(baseline):
    case, _ = baseline

    def progress(report):
        if report.iteration == 3:
            raise RuntimeError("the progress display went away")

    with pytest.raises(RuntimeError, match="the progress display went away"):
        register_images_rigid(case.fixed, case.moving, progress=progress)


# --------------------------------------------------------------------------------------
# Failures and quality classification
# --------------------------------------------------------------------------------------

OUT_OF_RANGE_CASES = {
    "half-turn-same-contrast": {"rotation_deg": (175, 4, -3), "translation_mm": (4, -3, 5)},
    "quarter-turn-other-contrast": {
        "rotation_deg": (5, -4, 90),
        "translation_mm": (3, 5, -4),
        "seed": 4,
        **NOISY_OTHER,
    },
    "seventy-degrees-oblique": {
        "rotation_deg": (40, -45, 35),
        "translation_mm": (-5, 4, 6),
        "noise_sigma": 0.02,
        "seed": 6,
    },
}


@pytest.mark.failure_scenario
@pytest.mark.parametrize("name", list(OUT_OF_RANGE_CASES))
def test_a_start_outside_the_capture_range_is_never_a_confident_success(image_case_factory, name):
    case = image_case_factory(name, **OUT_OF_RANGE_CASES[name])

    outcome = register_images_rigid(case.fixed, case.moving, registration_id=name)

    error_mm = 1000.0 * _landmark_error_m(case, outcome).median_m
    flags = outcome.result.diagnostics["quality_flags"]
    print(f"{name}: landmark error {error_mm:.1f} mm, status {outcome.status.value}, {flags}")
    assert error_mm > 10.0, "the case must really be outside the capture range"
    assert outcome.status is RegistrationStatus.EXCESSIVE_RESIDUAL
    assert flags
    assert set(flags) <= set(QUALITY_FLAGS)
    assert not outcome.T_image_moving_from_image_reference.valid
    assert not outcome.T_image_reference_from_image_moving.valid
    assert outcome.T_image_moving_from_image_reference.invalid_reason == (
        outcome.result.status_detail
    )
    assert "failed its quality checks" in outcome.result.status_detail
    with pytest.raises(CortexNavError) as caught:
        outcome.raise_for_status()
    assert caught.value.code is ErrorCode.REGISTRATION_QUALITY_FAILED


def test_a_supplied_start_brings_a_half_turn_back_into_range(image_case_factory, volume_tools):
    name = "half-turn-same-contrast"
    case = image_case_factory(name, **OUT_OF_RANGE_CASES[name])
    centre = volume_tools.object_centre_m
    half_turn = rotation_from_euler_xyz(np.pi, 0.0, 0.0)
    start = Transform.from_array(
        make_rigid(half_turn, centre - half_turn @ centre),
        id="T-start",
        parent_frame=MOVING_FRAME,
        child_frame=FRAME_IMAGE_REFERENCE,
        source="operator_estimate",
    )

    outcome = register_images_rigid(
        case.fixed, case.moving, initial_T_image_moving_from_image_reference=start
    )

    assert outcome.status is RegistrationStatus.VALID, outcome.result.status_detail
    assert _landmark_error_m(case, outcome).median_m < 0.002
    assert outcome.processing_configuration["initialisation"] == "supplied:T-start"
    with pytest.raises(CortexNavError) as caught:
        register_images_rigid(
            case.fixed, case.moving, initial_T_image_moving_from_image_reference=start.inverse()
        )
    assert caught.value.code is ErrorCode.FRAME_MISMATCH


@pytest.mark.failure_scenario
def test_images_that_do_not_overlap_fail_without_a_transform(baseline):
    case, _ = baseline
    far_affine = np.array(case.moving.affine_ras_m_from_voxel)
    far_affine[:3, 3] += [1.0, 0.0, 0.0]
    far_away = GridImage(case.moving.data_ijk, far_affine, "vol_moving")
    parameters = default_image_registration_parameters(additional={"initializer": "none"})

    outcome = register_images_rigid(case.fixed, far_away, parameters)

    assert outcome.status is RegistrationStatus.FAILED_COMPUTATION
    assert outcome.T_image_moving_from_image_reference is None
    assert outcome.T_image_reference_from_image_moving is None
    assert outcome.resampled_moving is None
    assert outcome.transform_file_text is None
    assert outcome.result.T_image_moving_from_image_reference_id is None
    assert outcome.result.final_metric is None
    assert "SimpleITK could not complete" in outcome.result.status_detail
    assert outcome.result.diagnostics["exception"]
    with pytest.raises(CortexNavError) as caught:
        outcome.raise_for_status()
    assert caught.value.code is ErrorCode.REGISTRATION_FAILED


@pytest.mark.failure_scenario
@pytest.mark.parametrize(
    ("additional", "max_iterations", "flag"),
    [
        ({"max_plausible_rotation_rad": 0.05}, 300, "outside_plausible_range"),
        ({"min_overlap_fraction": 0.99}, 300, "low_overlap"),
        ({"convergence_shift_m": 1e-9}, 3, "not_converged"),
    ],
)
def test_each_declared_check_marks_the_result_invalid(
    image_case_factory, additional, max_iterations, flag
):
    case = image_case_factory("checks", rotation_deg=(9, -7, 11), translation_mm=(5, 6, -4))
    parameters = default_image_registration_parameters(
        max_iterations=max_iterations, additional={**WITHOUT_PROBE, **additional}
    )

    outcome = register_images_rigid(case.fixed, case.moving, parameters)

    assert flag in outcome.result.diagnostics["quality_flags"]
    assert outcome.status is RegistrationStatus.EXCESSIVE_RESIDUAL
    assert QUALITY_FLAGS[flag] in outcome.result.status_detail
    assert not outcome.T_image_moving_from_image_reference.valid
    assert outcome.resampled_moving is not None


@pytest.mark.failure_scenario
def test_a_result_worse_than_its_start_is_flagged(image_case_factory):
    # Start at the true alignment and force three 3 cm steps: the optimiser can only leave it.
    case = image_case_factory("worse", rotation_deg=(9, -7, 11), translation_mm=(5, 6, -4))
    truth = Transform.from_array(
        case.T_image_moving_from_image_reference,
        id="T-truth",
        parent_frame=MOVING_FRAME,
        child_frame=FRAME_IMAGE_REFERENCE,
        source="test",
    )
    parameters = default_image_registration_parameters(
        max_iterations=1,
        additional={**WITHOUT_PROBE, "max_step_m": 0.03, "min_step_m": 0.029},
    )

    outcome = register_images_rigid(
        case.fixed, case.moving, parameters, initial_T_image_moving_from_image_reference=truth
    )

    diagnostics = outcome.result.diagnostics
    assert "metric_worse_than_start" in diagnostics["quality_flags"]
    assert diagnostics["metric_at_result"] > diagnostics["metric_at_start"]
    assert outcome.status is RegistrationStatus.EXCESSIVE_RESIDUAL


@pytest.mark.parametrize(
    "change",
    [
        {"additional": {"histogram_bin": 32}},
        {"additional": {"histogram_bins": 2}},
        {"additional": {"initializer": "centre"}},
        {"additional": {"sampling_strategy": "all"}},
        {"additional": {"min_step_m": 0.01}},
        {"additional": {"number_of_threads": 0}},
        {"additional": {"probe_flips": "yes"}},
        {"interpolator": "nearest"},
    ],
)
def test_unknown_or_invalid_settings_are_refused(baseline, change):
    case, _ = baseline
    parameters = default_image_registration_parameters(**change)

    with pytest.raises(CortexNavError) as caught:
        register_images_rigid(case.fixed, case.moving, parameters)

    assert caught.value.code is ErrorCode.INVALID_INPUT


@pytest.mark.parametrize("field", ["metric", "optimizer"])
def test_only_the_declared_metric_and_optimiser_are_supported(baseline, field):
    case, _ = baseline
    parameters = default_image_registration_parameters().updated(**{field: "something_else"})

    with pytest.raises(CortexNavError) as caught:
        register_images_rigid(case.fixed, case.moving, parameters)

    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert "something_else" in str(caught.value)


def test_a_volume_cannot_be_registered_to_itself_under_one_identifier(baseline):
    case, _ = baseline
    same_id = GridImage(case.moving.data_ijk, case.moving.affine_ras_m_from_voxel, "vol_fixed")

    with pytest.raises(CortexNavError) as caught:
        register_images_rigid(case.fixed, same_id)

    assert caught.value.code is ErrorCode.INVALID_INPUT


def test_the_thread_setting_is_restored_after_a_run(baseline):
    case, _ = baseline
    before = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    parameters = default_image_registration_parameters(
        max_iterations=2, additional={**WITHOUT_PROBE, "number_of_threads": 2}
    )

    register_images_rigid(case.fixed, case.moving, parameters)

    assert sitk.ProcessObject.GetGlobalDefaultNumberOfThreads() == before
