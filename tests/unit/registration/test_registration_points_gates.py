"""Acceptance gates of point registration: exact recovery, noise, and gross outliers."""

from __future__ import annotations

import numpy as np
import pytest

from mri_robot_core.models import PointRegistrationMethod, RegistrationStatus
from mri_robot_core.registration import default_point_registration_parameters, register_points

NOISE_SIGMA_M = 0.00025
SEEDS = tuple(range(100, 130))
ROBUST = default_point_registration_parameters(
    PointRegistrationMethod.RANSAC_WEIGHTED_REFINEMENT, ransac_seed=7
)


@pytest.mark.gate
def test_noiseless_registration_is_exact_at_independent_targets(point_scene, held_out_error):
    outcome = register_points(point_scene.pairs())

    assert outcome.status is RegistrationStatus.VALID
    errors_m = held_out_error(outcome)
    rms_m = float(np.sqrt((errors_m**2).mean()))
    assert rms_m < 1e-6, f"independent-target RMS error {rms_m:.3e} m"
    assert outcome.result.fre_rms_m < 1e-9
    transform = outcome.T_phantom_from_image
    assert transform.valid
    assert (transform.parent_frame, transform.child_frame) == ("phantom", "image_reference")
    np.testing.assert_allclose(transform.as_array(), point_scene.T_phantom_from_image, atol=1e-12)


@pytest.mark.gate
def test_quarter_millimetre_noise_keeps_held_out_error_below_the_limit(point_scene, held_out_error):
    per_seed_rms_m = []
    pooled_m = []
    for seed in SEEDS:
        noise = np.random.default_rng(seed).normal(scale=NOISE_SIGMA_M, size=(10, 3))
        outcome = register_points(point_scene.pairs(point_scene.image_fiducials_m + noise))
        assert outcome.status is RegistrationStatus.VALID, outcome.result.status_detail
        errors_m = held_out_error(outcome)
        per_seed_rms_m.append(float(np.sqrt((errors_m**2).mean())))
        pooled_m.extend(errors_m)

    median_mm = 1000.0 * float(np.median(per_seed_rms_m))
    report = (
        f"held-out TRE over {len(SEEDS)} seeds, 20 targets each: median of per-seed RMS "
        f"{median_mm:.3f} mm, p95 {1000.0 * np.percentile(per_seed_rms_m, 95):.3f} mm, max "
        f"{1000.0 * max(per_seed_rms_m):.3f} mm; single targets: p95 "
        f"{1000.0 * np.percentile(pooled_m, 95):.3f} mm, max {1000.0 * max(pooled_m):.3f} mm"
    )
    print(report)
    assert median_mm < 1.5, report
    assert 1000.0 * max(pooled_m) < 1.5, report


def _with_gross_outliers(point_scene, seed):
    """Image fiducials with 0.25 mm noise and two of ten displaced by 15 to 30 mm."""
    rng = np.random.default_rng(seed)
    image_m = point_scene.image_fiducials_m + rng.normal(scale=NOISE_SIGMA_M, size=(10, 3))
    outliers = sorted(int(index) for index in rng.choice(10, size=2, replace=False))
    for index in outliers:
        direction = rng.normal(size=3)
        image_m[index] += rng.uniform(0.015, 0.030) * direction / np.linalg.norm(direction)
    return image_m, [f"F{index}" for index in outliers]


@pytest.mark.gate
def test_robust_fit_beats_ordinary_fit_with_twenty_percent_gross_outliers(
    point_scene, held_out_error
):
    ordinary_mm = []
    robust_mm = []
    for seed in SEEDS:
        image_m, outlier_ids = _with_gross_outliers(point_scene, seed)
        pairs = point_scene.pairs(image_m)

        ordinary = register_points(pairs)
        robust = register_points(pairs, ROBUST)

        assert ordinary.status is RegistrationStatus.EXCESSIVE_RESIDUAL
        assert not ordinary.T_phantom_from_image.valid
        assert robust.status is RegistrationStatus.VALID, robust.result.status_detail
        assert list(robust.result.outlier_ids) == outlier_ids
        assert len(robust.result.inlier_ids) == 8
        ordinary_mm.append(1000.0 * float(np.sqrt((held_out_error(ordinary) ** 2).mean())))
        robust_mm.append(1000.0 * float(np.sqrt((held_out_error(robust) ** 2).mean())))

    report = (
        f"independent TRE with 2 of 10 fiducials displaced, {len(SEEDS)} seeds: ordinary fit "
        f"median {np.median(ordinary_mm):.2f} mm (min {min(ordinary_mm):.2f}); robust fit "
        f"median {np.median(robust_mm):.3f} mm, p95 {np.percentile(robust_mm, 95):.3f} mm, max "
        f"{max(robust_mm):.3f} mm"
    )
    print(report)
    assert all(r < o for r, o in zip(robust_mm, ordinary_mm, strict=True)), report
    assert max(robust_mm) < 1.5, report
    assert float(np.median(ordinary_mm)) > 1.5, report


@pytest.mark.gate
def test_robust_fit_rejects_a_degenerate_consensus(point_scene):
    # Eight fiducials in one plane agree with each other; the two that would give the set
    # depth are displaced. The consensus is then coplanar and must not be accepted.
    phantom_m = point_scene.phantom_fiducials_m.copy()
    phantom_m[:8, 2] = 0.02
    scene = type(point_scene)(
        phantom_m, point_scene.phantom_targets_m, point_scene.T_phantom_from_image
    )
    image_m = scene.image_fiducials_m.copy()
    image_m[8] += [0.02, -0.01, 0.015]
    image_m[9] += [-0.015, 0.02, 0.01]

    outcome = register_points(scene.pairs(image_m), ROBUST)

    assert outcome.status is RegistrationStatus.DEGENERATE_GEOMETRY
    assert outcome.T_phantom_from_image is None
    assert outcome.result.T_phantom_from_image_id is None
    geometry = outcome.result.diagnostics["geometry"]
    assert geometry["problem"] == "coplanar"
    assert geometry["inliers"]["coplanarity_ratio"] < 0.05
    assert outcome.result.diagnostics["ransac"]["consensus_size"] == 8


def test_robust_fit_skips_and_counts_collinear_samples(point_scene):
    # Five of the twelve fiducials lie on one line, so some three-point samples are collinear.
    line = np.outer(np.linspace(-0.06, 0.06, 5), [0.5, 0.6, 0.62]) + np.array([0.01, 0.0, 0.02])
    phantom_m = np.vstack([point_scene.phantom_fiducials_m[:7], line])
    scene = type(point_scene)(
        phantom_m, point_scene.phantom_targets_m, point_scene.T_phantom_from_image
    )

    outcome = register_points(scene.pairs(), ROBUST)

    assert outcome.status is RegistrationStatus.VALID
    ransac = outcome.result.diagnostics["ransac"]
    assert 0 < ransac["degenerate_samples"] < ransac["iterations"]
    assert len(outcome.result.inlier_ids) == 12
