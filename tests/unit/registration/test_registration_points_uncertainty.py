"""Reproducibility of the seeded parts of point registration, and bootstrap dispersion."""

from __future__ import annotations

import numpy as np
import pytest

from mri_robot_core.coordinates import apply_to_points
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import FRAME_PHANTOM, PointRegistrationMethod, RegistrationStatus
from mri_robot_core.registration import (
    BOOTSTRAP_METHOD,
    bootstrap_target_dispersion,
    default_point_registration_parameters,
    measure_bootstrap_coverage,
    register_points,
)


def _noisy_pairs(point_scene, sigma_m, seed=21, outliers=()):
    rng = np.random.default_rng(seed)
    image_m = point_scene.image_fiducials_m + rng.normal(scale=sigma_m, size=(10, 3))
    for index in outliers:
        image_m[index] += [0.02, -0.012, 0.017]
    return point_scene.pairs(image_m)


def _targets(point_scene):
    image_points, _ = point_scene.evaluation_points()
    return image_points


def _robust(ransac_seed, bootstrap_seed=0, bootstrap_samples=0):
    return default_point_registration_parameters(
        PointRegistrationMethod.RANSAC_WEIGHTED_REFINEMENT,
        ransac_seed=ransac_seed,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
    )


# --------------------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------------------


def test_same_seed_gives_the_same_robust_result(point_scene):
    pairs = _noisy_pairs(point_scene, 0.00025, outliers=(2, 7))

    first = register_points(pairs, _robust(11))
    second = register_points(pairs, _robust(11))

    assert first.T_phantom_from_image.matrix == second.T_phantom_from_image.matrix
    assert first.result.inlier_ids == second.result.inlier_ids
    assert first.result.residuals == second.result.residuals
    ransac_first = first.result.diagnostics["ransac"]
    ransac_second = second.result.diagnostics["ransac"]
    assert ransac_first == ransac_second
    assert ransac_first["seed"] == 11
    assert ransac_first["iterations"] == 500
    assert ransac_first["sample_size"] == 3
    assert ransac_first["threshold_m"] == 0.002
    assert len(ransac_first["best_sample_ids"]) == 3


def test_a_different_seed_draws_different_samples(point_scene):
    pairs = _noisy_pairs(point_scene, 0.00025, outliers=(2, 7))

    first = register_points(pairs, _robust(11))
    other = register_points(pairs, _robust(12))

    first_ransac = first.result.diagnostics["ransac"]
    other_ransac = other.result.diagnostics["ransac"]
    assert first_ransac["sample_sequence_sha256"] != other_ransac["sample_sequence_sha256"]
    # The data decide the consensus, so both seeds agree on which pairs are outliers.
    assert first.result.outlier_ids == other.result.outlier_ids == ("F2", "F7")
    np.testing.assert_allclose(
        first.T_phantom_from_image.as_array(), other.T_phantom_from_image.as_array(), atol=1e-12
    )


def test_same_seed_gives_the_same_bootstrap(point_scene):
    pairs = _noisy_pairs(point_scene, 0.00025)
    parameters = default_point_registration_parameters(bootstrap_samples=400, bootstrap_seed=5)

    first = register_points(pairs, parameters, targets=_targets(point_scene))
    second = register_points(pairs, parameters, targets=_targets(point_scene))

    assert first.result.bootstrap == second.result.bootstrap
    assert first.result.bootstrap.seed == 5
    assert first.result.bootstrap.method == BOOTSTRAP_METHOD
    assert first.result.bootstrap.samples_requested == 400


def test_a_different_seed_resamples_differently(point_scene):
    pairs = _noisy_pairs(point_scene, 0.00025)
    targets = _targets(point_scene)

    first = bootstrap_target_dispersion(pairs, targets, samples=400, seed=5)
    other = bootstrap_target_dispersion(pairs, targets, samples=400, seed=6)

    first_radii = np.array([target.rms_radius_m for target in first.targets])
    other_radii = np.array([target.rms_radius_m for target in other.targets])
    assert not np.array_equal(first_radii, other_radii)
    # Different draws of the same distribution: the radii agree to within sampling error.
    np.testing.assert_allclose(first_radii, other_radii, rtol=0.25)


# --------------------------------------------------------------------------------------
# Bootstrap dispersion
# --------------------------------------------------------------------------------------


def test_bootstrap_reports_mean_covariance_and_radii_per_target(point_scene):
    pairs = _noisy_pairs(point_scene, 0.00025)
    targets = _targets(point_scene)

    summary = bootstrap_target_dispersion(pairs, targets, samples=600, seed=1)

    assert [target.target_id for target in summary.targets] == [point.id for point in targets]
    assert 2 <= summary.samples_used <= summary.samples_requested == 600
    fitted = register_points(pairs)
    estimate = apply_to_points(
        fitted.T_phantom_from_image.as_array(), np.array([point.position_m for point in targets])
    )
    for target, position in zip(summary.targets, estimate, strict=True):
        assert target.frame == FRAME_PHANTOM
        covariance = np.array(target.covariance_m2)
        np.testing.assert_allclose(covariance, covariance.T, atol=0.0)
        assert np.linalg.eigvalsh(covariance).min() >= -1e-18
        # RMS radius squared is the trace of the covariance (up to the n-1 normalisation).
        assert target.rms_radius_m**2 == pytest.approx(np.trace(covariance), rel=0.01)
        assert target.p95_radius_m > target.rms_radius_m > 0.0
        # The bootstrap mean stays close to the estimate of the full fit.
        assert np.linalg.norm(np.array(target.mean_position_m) - position) < target.rms_radius_m


def test_dispersion_grows_with_fiducial_noise(point_scene):
    targets = _targets(point_scene)
    radii = {}
    for sigma_m in (0.0, 0.0001, 0.0005):
        summary = bootstrap_target_dispersion(
            _noisy_pairs(point_scene, sigma_m), targets, samples=500, seed=3
        )
        radii[sigma_m] = np.array([target.rms_radius_m for target in summary.targets])

    assert radii[0.0].max() < 1e-12
    assert (radii[0.0005] > radii[0.0001]).all()
    ratio = float(np.median(radii[0.0005] / radii[0.0001]))
    assert 3.5 < ratio < 6.5, f"dispersion ratio for five times the noise: {ratio:.2f}"


def test_dispersion_grows_with_distance_from_the_fiducials(point_scene, make_points):
    pairs = _noisy_pairs(point_scene, 0.00025)
    centroid = point_scene.image_fiducials_m.mean(axis=0)
    targets = make_points(
        "image_reference", np.array([centroid, centroid + np.array([0.25, 0.0, 0.0])]), prefix="T"
    )

    summary = bootstrap_target_dispersion(pairs, targets, samples=500, seed=3)

    near, far = summary.targets
    assert far.rms_radius_m > 2.0 * near.rms_radius_m


def test_degenerate_resamples_are_skipped_and_counted(point_scene):
    # With five fiducials, many resamples draw only three or four distinct ones and are
    # collinear, coplanar or too thin; they must not contribute.
    pairs = _noisy_pairs(point_scene, 0.00025)[:5]
    criteria = default_point_registration_parameters()
    outcome = register_points(
        pairs,
        criteria.updated(bootstrap_samples=500, bootstrap_seed=2),
        targets=_targets(point_scene),
    )

    assert outcome.status is RegistrationStatus.VALID
    summary = outcome.result.bootstrap
    assert 2 <= summary.samples_used < summary.samples_requested == 500
    assert outcome.result.diagnostics["bootstrap"]["samples_skipped_degenerate"] == (
        500 - summary.samples_used
    )


def test_bootstrap_uses_only_the_inliers_of_a_robust_fit(point_scene):
    targets = _targets(point_scene)
    clean = register_points(
        _noisy_pairs(point_scene, 0.00025),
        _robust(1, bootstrap_seed=4, bootstrap_samples=400),
        targets=targets,
    )
    contaminated = register_points(
        _noisy_pairs(point_scene, 0.00025, outliers=(2, 7)),
        _robust(1, bootstrap_seed=4, bootstrap_samples=400),
        targets=targets,
    )

    clean_radius = np.median([target.rms_radius_m for target in clean.result.bootstrap.targets])
    contaminated_radius = np.median(
        [target.rms_radius_m for target in contaminated.result.bootstrap.targets]
    )
    # Two 2 cm outliers would inflate the spread by orders of magnitude if they were resampled.
    assert contaminated_radius < 3.0 * clean_radius
    assert contaminated.result.diagnostics["bootstrap"]["pairs_resampled"] == 8


def test_no_bootstrap_without_targets_or_for_an_invalid_fit(point_scene):
    parameters = default_point_registration_parameters(bootstrap_samples=200, bootstrap_seed=1)

    without_targets = register_points(_noisy_pairs(point_scene, 0.00025), parameters)
    invalid = register_points(
        _noisy_pairs(point_scene, 0.00025, outliers=(2, 7)),
        parameters,
        targets=_targets(point_scene),
    )

    assert without_targets.status is RegistrationStatus.VALID
    assert without_targets.result.bootstrap is None
    assert "no targets" in without_targets.result.diagnostics["bootstrap"]["skipped"]
    assert invalid.status is RegistrationStatus.EXCESSIVE_RESIDUAL
    assert invalid.result.bootstrap is None


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"samples": 0}, ErrorCode.INVALID_INPUT),
        ({"seed": -1}, ErrorCode.INVALID_INPUT),
        ({"weights": [1.0, 2.0]}, ErrorCode.INVALID_INPUT),
        ({"pair_count": 2}, ErrorCode.INSUFFICIENT_FIDUCIALS),
        ({"target_frame": "image_moving:vol_b"}, ErrorCode.FRAME_MISMATCH),
        ({"duplicate_target": True}, ErrorCode.INVALID_INPUT),
    ],
)
def test_bootstrap_rejects_bad_arguments(point_scene, make_points, change, code):
    pairs = _noisy_pairs(point_scene, 0.00025)[: change.get("pair_count", 10)]
    positions = point_scene.phantom_targets_m[:2]
    targets = make_points(change.get("target_frame", "image_reference"), positions, prefix="T")
    if change.get("duplicate_target"):
        targets[1] = targets[1].updated(id="T0")

    with pytest.raises(CortexNavError) as caught:
        bootstrap_target_dispersion(
            pairs,
            targets,
            samples=change.get("samples", 100),
            seed=change.get("seed", 0),
            weights=change.get("weights"),
        )

    assert caught.value.code is code


@pytest.mark.failure_scenario
def test_bootstrap_fails_when_no_resample_is_well_conditioned(point_scene):
    # Four fiducials: every resample with a repeated fiducial has three distinct points and
    # is coplanar, so almost none is usable.
    pairs = _noisy_pairs(point_scene, 0.00025)[:4]

    with pytest.raises(CortexNavError) as caught:
        bootstrap_target_dispersion(pairs, _targets(point_scene), samples=5, seed=0)

    assert caught.value.code is ErrorCode.DEGENERATE_FIDUCIALS
    assert caught.value.details["samples_requested"] == 5


# --------------------------------------------------------------------------------------
# Empirical coverage
# --------------------------------------------------------------------------------------


def _phantom_points(point_scene, make_points):
    fiducials = [pair.phantom_point for pair in point_scene.pairs()]
    targets = make_points(FRAME_PHANTOM, point_scene.phantom_targets_m[:8], prefix="T")
    return fiducials, targets


def test_coverage_is_measured_and_plausible(point_scene, make_points):
    fiducials, targets = _phantom_points(point_scene, make_points)

    coverage = measure_bootstrap_coverage(
        fiducials, targets, noise_sigma_m=0.00025, trials=60, seed=9, bootstrap_samples=300
    )

    assert coverage.nominal == 0.95
    assert coverage.trials_used == coverage.trials_requested == 60
    assert coverage.target_evaluations == 60 * 8
    assert 0.6 < coverage.coverage_p95 <= 1.0, coverage
    assert 0.2 < coverage.coverage_rms < coverage.coverage_p95, coverage
    assert 0.0 < coverage.mean_rms_radius_m < coverage.mean_p95_radius_m < 0.001
    # The bootstrap spread and the true error are of the same order.
    assert 0.5 < coverage.mean_rms_radius_m / coverage.rms_true_error_m < 2.0


def test_coverage_is_reproducible_and_seed_dependent(point_scene, make_points):
    fiducials, targets = _phantom_points(point_scene, make_points)
    arguments = {"noise_sigma_m": 0.00025, "trials": 12, "bootstrap_samples": 100}

    first = measure_bootstrap_coverage(fiducials, targets, seed=1, **arguments)
    second = measure_bootstrap_coverage(fiducials, targets, seed=1, **arguments)
    other = measure_bootstrap_coverage(fiducials, targets, seed=2, **arguments)

    assert first == second
    assert first.mean_p95_radius_m != other.mean_p95_radius_m


@pytest.mark.parametrize(
    "change",
    [{"trials": 0}, {"bootstrap_samples": 1}, {"noise_sigma_m": -1e-4}, {"no_targets": True}],
)
def test_coverage_rejects_bad_arguments(point_scene, make_points, change):
    fiducials, targets = _phantom_points(point_scene, make_points)
    arguments = {"noise_sigma_m": 0.00025, "trials": 5, "seed": 0, "bootstrap_samples": 50}
    arguments.update({key: value for key, value in change.items() if key != "no_targets"})

    with pytest.raises(CortexNavError) as caught:
        measure_bootstrap_coverage(
            fiducials, [] if change.get("no_targets") else targets, **arguments
        )

    assert caught.value.code is ErrorCode.INVALID_INPUT


def test_coverage_refuses_targets_that_are_fiducials(point_scene):
    fiducials = [pair.phantom_point for pair in point_scene.pairs()]

    with pytest.raises(CortexNavError) as caught:
        measure_bootstrap_coverage(
            fiducials, fiducials[:2], noise_sigma_m=0.00025, trials=5, seed=0
        )

    assert caught.value.code is ErrorCode.INVALID_INPUT


@pytest.mark.failure_scenario
def test_coverage_reports_when_no_trial_is_valid(point_scene, make_points):
    fiducials, targets = _phantom_points(point_scene, make_points)

    with pytest.raises(CortexNavError) as caught:
        # 2 cm of noise per axis puts every simulated fit far over the 2 mm residual limit.
        measure_bootstrap_coverage(fiducials, targets, noise_sigma_m=0.02, trials=5, seed=0)

    assert caught.value.code is ErrorCode.REGISTRATION_FAILED
