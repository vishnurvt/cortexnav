"""The weighted rigid least-squares kernel, its conditioning measures and its weights."""

from __future__ import annotations

import numpy as np
import pytest

from mri_robot_core.coordinates import apply_to_points
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.registration import (
    GeometryCriteria,
    fit_rigid_weighted,
    pair_weights,
    point_set_conditioning,
)


def test_fit_recovers_an_oblique_transform_with_a_large_translation(point_scene):
    image_m = point_scene.image_fiducials_m

    fit = fit_rigid_weighted(image_m, point_scene.phantom_fiducials_m)

    np.testing.assert_allclose(fit.T_dst_from_src, point_scene.T_phantom_from_image, atol=1e-12)
    assert np.linalg.det(fit.T_dst_from_src[:3, :3]) == pytest.approx(1.0, abs=1e-12)
    assert not fit.reflection_corrected
    assert fit.similarity_scale_estimate == pytest.approx(1.0, abs=1e-12)


def test_integer_weights_equal_repeating_the_points(point_scene):
    rng = np.random.default_rng(2)
    image_m = point_scene.image_fiducials_m + rng.normal(scale=0.001, size=(10, 3))
    phantom_m = point_scene.phantom_fiducials_m
    counts = np.array([1, 3, 1, 2, 1, 1, 4, 1, 2, 1])

    weighted = fit_rigid_weighted(image_m, phantom_m, counts.astype(float))
    repeated = fit_rigid_weighted(
        np.repeat(image_m, counts, axis=0), np.repeat(phantom_m, counts, axis=0)
    )

    np.testing.assert_allclose(weighted.T_dst_from_src, repeated.T_dst_from_src, atol=1e-12)


def test_a_small_weight_takes_a_bad_point_out_of_the_fit(point_scene):
    image_m = point_scene.image_fiducials_m.copy()
    image_m[4] += [0.02, -0.015, 0.01]
    weights = np.ones(10)
    weights[4] = 1e-9

    equal = fit_rigid_weighted(image_m, point_scene.phantom_fiducials_m)
    down_weighted = fit_rigid_weighted(image_m, point_scene.phantom_fiducials_m, weights)

    truth = point_scene.T_phantom_from_image
    assert np.abs(down_weighted.T_dst_from_src - truth).max() < 1e-9
    assert np.abs(equal.T_dst_from_src - truth).max() > 1e-4


def test_a_mirrored_set_is_fitted_by_a_rotation_and_reported(point_scene):
    mirrored = point_scene.image_fiducials_m * np.array([-1.0, 1.0, 1.0])

    fit = fit_rigid_weighted(mirrored, point_scene.phantom_fiducials_m)

    assert np.linalg.det(fit.T_dst_from_src[:3, :3]) == pytest.approx(1.0, abs=1e-12)
    assert fit.reflection_corrected
    residual = apply_to_points(fit.T_dst_from_src, mirrored) - point_scene.phantom_fiducials_m
    smallest_extent = point_set_conditioning(point_scene.phantom_fiducials_m).principal_extents_m[2]
    rms = float(np.sqrt((residual**2).sum(axis=1).mean()))
    assert rms == pytest.approx(2.0 * smallest_extent, rel=1e-9)


def test_scale_is_reported_and_never_applied(point_scene):
    fit = fit_rigid_weighted(
        point_scene.image_fiducials_m, 1000.0 * point_scene.phantom_fiducials_m
    )

    assert fit.similarity_scale_estimate == pytest.approx(1000.0, rel=1e-9)
    rotation = fit.T_dst_from_src[:3, :3]
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)


@pytest.mark.parametrize(
    ("source", "destination", "weights", "code"),
    [
        (np.zeros((4, 3)), np.zeros((5, 3)), None, ErrorCode.INVALID_INPUT),
        (np.zeros((4, 2)), np.zeros((4, 2)), None, ErrorCode.INVALID_INPUT),
        (np.eye(3)[:2], np.eye(3)[:2], None, ErrorCode.INSUFFICIENT_FIDUCIALS),
        (np.eye(3), np.eye(3), [1.0, 0.0, 1.0], ErrorCode.INVALID_INPUT),
        (np.eye(3), np.eye(3), [1.0, 1.0], ErrorCode.INVALID_INPUT),
        (
            np.array([[0.0, 0, 0], [1, 0, 0], [np.nan, 0, 0]]),
            np.eye(3),
            None,
            ErrorCode.NON_FINITE_VALUE,
        ),
        (
            np.array([[0.0, 0, 0], [0.01, 0, 0], [0.02, 0, 0], [0.05, 0, 0]]),
            np.array([[0.0, 0, 0], [0, 0.01, 0], [0, 0.02, 0], [0, 0.05, 0]]),
            None,
            ErrorCode.DEGENERATE_FIDUCIALS,
        ),
    ],
)
def test_fit_rejects_input_that_determines_no_transform(source, destination, weights, code):
    with pytest.raises(CortexNavError) as caught:
        fit_rigid_weighted(source, destination, weights)

    assert caught.value.code is code


def test_conditioning_measures_extents_and_the_closest_pair():
    points = np.array(
        [[0.0, 0.0, 0.0], [0.04, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 0.01], [0.0005, 0.0, 0.0]]
    )

    conditioning = point_set_conditioning(points)

    assert conditioning.count == 5
    assert conditioning.min_separation_m == pytest.approx(0.0005)
    assert conditioning.closest_pair == (0, 4)
    s1, s2, s3 = conditioning.principal_extents_m
    assert s1 > s2 > s3 > 0.0
    assert conditioning.collinearity_ratio == pytest.approx(s2 / s1)
    assert conditioning.coplanarity_ratio == pytest.approx(s3 / s1)
    centred = points - points.mean(axis=0)
    assert conditioning.rms_spread_m == pytest.approx(
        float(np.sqrt((centred**2).sum(axis=1).mean()))
    )
    assert conditioning.rms_spread_m == pytest.approx(float(np.sqrt(s1**2 + s2**2 + s3**2)))


@pytest.mark.parametrize(
    ("points", "kind"),
    [
        (np.tile([0.01, 0.02, 0.03], (5, 1)), "coincident"),
        (np.outer(np.linspace(0.0, 0.1, 6), [0.6, 0.0, 0.8]), "collinear"),
        (
            np.array([[0.0, 0, 0], [0.08, 0, 0], [0, 0.07, 0], [0.08, 0.07, 0], [0.03, 0.04, 0.0]]),
            "coplanar",
        ),
        (
            np.array(
                [
                    [0.0, 0, 0],
                    [0.012, 0, 0],
                    [0, 0.011, 0],
                    [0.012, 0.011, 0.0],
                    [0.005, 0.006, 0.004],
                ]
            ),
            "thin",
        ),
    ],
)
def test_geometry_criteria_name_the_problem(points, kind):
    criteria = GeometryCriteria(min_smallest_extent_m=0.002)

    problem = criteria.problem(point_set_conditioning(points), what="test points")

    assert problem is not None
    assert problem[0] == kind
    assert "test points" in problem[1]


def test_geometry_criteria_accept_a_well_spread_set(point_scene):
    criteria = GeometryCriteria(min_smallest_extent_m=0.002)
    conditioning = point_set_conditioning(point_scene.phantom_fiducials_m)

    assert criteria.problem(conditioning, what="phantom fiducials") is None
    assert not criteria.degenerate_mask(np.array(conditioning.principal_extents_m))


def test_conditioning_rejects_an_empty_set():
    with pytest.raises(CortexNavError) as caught:
        point_set_conditioning(np.zeros((0, 3)))

    assert caught.value.code is ErrorCode.INVALID_INPUT


def _with(pairs, index, *, weight=None, image_variance=None, phantom_variance=None):
    pair = pairs[index]
    changes = {}
    if weight is not None:
        changes["weight"] = weight
    if image_variance is not None:
        covariance = tuple(tuple(row) for row in np.diag(image_variance).tolist())
        changes["image_point"] = pair.image_point.updated(covariance_m2=covariance)
    if phantom_variance is not None:
        covariance = tuple(tuple(row) for row in np.diag(phantom_variance).tolist())
        changes["phantom_point"] = pair.phantom_point.updated(covariance_m2=covariance)
    pairs[index] = pair.updated(**changes)


def test_weights_default_to_the_pair_weights_normalised_to_mean_one(point_scene):
    pairs = point_scene.pairs()[:4]
    _with(pairs, 1, weight=3.0)

    weights, mode = pair_weights(pairs)

    assert mode == "pair_weight_only"
    np.testing.assert_allclose(weights, np.array([1.0, 3.0, 1.0, 1.0]) / 1.5)


def test_weights_use_the_mean_axis_variance_of_both_measurements(point_scene):
    pairs = point_scene.pairs()[:3]
    # Variances per axis in m^2: the trace is what counts, not how it is spread over the axes.
    _with(pairs, 0, image_variance=[1e-6, 1e-6, 1e-6])
    _with(pairs, 1, image_variance=[4e-6, 1e-6, 1e-6], phantom_variance=[2e-6, 2e-6, 2e-6])
    _with(pairs, 2, image_variance=[0.5e-6, 0.5e-6, 2e-6], weight=2.0)

    weights, mode = pair_weights(pairs)

    assert mode == "pair_weight_over_isotropic_variance"
    expected = np.array([1.0 / 1e-6, 1.0 / 4e-6, 2.0 / 1e-6])
    np.testing.assert_allclose(weights, expected / expected.mean())


def test_incomplete_covariances_are_ignored_and_said_so(point_scene):
    pairs = point_scene.pairs()[:3]
    _with(pairs, 0, image_variance=[1e-6, 1e-6, 1e-6])

    weights, mode = pair_weights(pairs)

    assert mode == "covariance_ignored_incomplete"
    np.testing.assert_allclose(weights, np.ones(3))


def test_covariances_can_be_switched_off(point_scene):
    pairs = point_scene.pairs()[:3]
    for index in range(3):
        _with(pairs, index, image_variance=[(index + 1) * 1e-6] * 3)

    weights, mode = pair_weights(pairs, use_covariance=False)

    assert mode == "covariance_disabled"
    np.testing.assert_allclose(weights, np.ones(3))


def test_a_vanishing_variance_is_floored(point_scene):
    pairs = point_scene.pairs()[:3]
    _with(pairs, 0, image_variance=[1e-20, 1e-20, 1e-20])
    _with(pairs, 1, image_variance=[1e-12, 1e-12, 1e-12])
    _with(pairs, 2, image_variance=[1e-10, 1e-10, 1e-10])

    weights, _ = pair_weights(pairs)

    assert weights[0] == pytest.approx(weights[1])
    assert weights[1] == pytest.approx(100.0 * weights[2])
