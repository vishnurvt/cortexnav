"""Input checks and reported failures of point registration."""

from __future__ import annotations

import numpy as np
import pytest

from mri_robot_core.coordinates import apply_to_points
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import PointRegistrationMethod, RegistrationStatus
from mri_robot_core.registration import (
    PointFitSettings,
    default_point_registration_parameters,
    register_points,
)

ROBUST = default_point_registration_parameters(
    PointRegistrationMethod.RANSAC_WEIGHTED_REFINEMENT, ransac_seed=3
)


def _scene_with(point_scene, phantom_m):
    return type(point_scene)(
        np.asarray(phantom_m), point_scene.phantom_targets_m, point_scene.T_phantom_from_image
    )


def _assert_no_transform(outcome, status, code):
    assert outcome.status is status
    assert outcome.T_phantom_from_image is None
    assert outcome.result.T_phantom_from_image_id is None
    assert outcome.result.fre_rms_m is None
    assert outcome.result.status_detail
    with pytest.raises(CortexNavError) as caught:
        outcome.raise_for_status()
    assert caught.value.code is code


# --------------------------------------------------------------------------------------
# Degenerate geometry
# --------------------------------------------------------------------------------------


@pytest.mark.failure_scenario
def test_collinear_fiducials_are_rejected_with_measured_conditioning(point_scene):
    line = np.outer(np.linspace(-0.07, 0.07, 6), [0.36, -0.48, 0.8]) + np.array([0.01, 0.02, 0.03])

    outcome = register_points(_scene_with(point_scene, line).pairs())

    _assert_no_transform(
        outcome, RegistrationStatus.DEGENERATE_GEOMETRY, ErrorCode.DEGENERATE_FIDUCIALS
    )
    geometry = outcome.result.diagnostics["geometry"]
    assert geometry["problem"] == "collinear"
    assert geometry["image"]["collinearity_ratio"] < 1e-6
    assert len(geometry["image"]["principal_extents_m"]) == 3
    assert "collinear" in outcome.result.status_detail


@pytest.mark.failure_scenario
def test_coplanar_fiducials_are_rejected_with_measured_conditioning(point_scene):
    phantom_m = point_scene.phantom_fiducials_m.copy()
    phantom_m[:, 2] = 0.3 * phantom_m[:, 0] - 0.2 * phantom_m[:, 1] + 0.01

    outcome = register_points(_scene_with(point_scene, phantom_m).pairs())

    _assert_no_transform(
        outcome, RegistrationStatus.DEGENERATE_GEOMETRY, ErrorCode.DEGENERATE_FIDUCIALS
    )
    geometry = outcome.result.diagnostics["geometry"]
    assert geometry["problem"] == "coplanar"
    # Zero up to rounding, which depends on the processor: 6.6e-9 was seen.
    assert geometry["phantom"]["coplanarity_ratio"] < 1e-6
    assert outcome.result.diagnostics["geometry_criteria"]["min_singular_ratio_coplanar"] == 0.05


def _slab(point_scene, thickness_scale):
    """The fiducials flattened towards their best-fit plane by ``thickness_scale``."""
    phantom_m = point_scene.phantom_fiducials_m
    centred = phantom_m - phantom_m.mean(axis=0)
    _, _, axes = np.linalg.svd(centred, full_matrices=False)
    normal = axes[2]
    flattened = centred - np.outer(centred @ normal, normal) * (1.0 - thickness_scale)
    return flattened + phantom_m.mean(axis=0)


@pytest.mark.failure_scenario
def test_nearly_coplanar_fiducials_are_rejected_at_the_documented_ratio(point_scene):
    rejected = register_points(_scene_with(point_scene, _slab(point_scene, 0.04)).pairs())
    accepted = register_points(_scene_with(point_scene, _slab(point_scene, 0.20)).pairs())

    assert rejected.status is RegistrationStatus.DEGENERATE_GEOMETRY
    ratio = rejected.result.diagnostics["geometry"]["phantom"]["coplanarity_ratio"]
    assert 0.0 < ratio < 0.05
    assert f"{ratio:.3g}" in rejected.result.status_detail
    assert accepted.status is RegistrationStatus.VALID
    assert accepted.result.diagnostics["geometry"]["phantom"]["coplanarity_ratio"] > 0.05


@pytest.mark.failure_scenario
def test_a_set_too_thin_to_expose_a_mirror_error_is_rejected(point_scene):
    # Small fiducial cluster: well proportioned, but its smallest extent is under the 2 mm
    # needed for a mirrored set to exceed the residual limit.
    phantom_m = 0.05 * point_scene.phantom_fiducials_m
    settings = {"min_point_separation_m": 0.0001}

    outcome = register_points(
        _scene_with(point_scene, phantom_m).pairs(),
        default_point_registration_parameters(additional=settings),
    )

    assert outcome.status is RegistrationStatus.DEGENERATE_GEOMETRY
    geometry = outcome.result.diagnostics["geometry"]
    assert geometry["problem"] == "thin"
    assert geometry["phantom"]["principal_extents_m"][2] < 0.002
    assert geometry["phantom"]["coplanarity_ratio"] > 0.05


@pytest.mark.failure_scenario
def test_coincident_fiducials_are_rejected(point_scene):
    phantom_m = np.tile([0.01, 0.02, 0.03], (5, 1))

    outcome = register_points(_scene_with(point_scene, phantom_m).pairs())

    _assert_no_transform(
        outcome, RegistrationStatus.DEGENERATE_GEOMETRY, ErrorCode.DEGENERATE_FIDUCIALS
    )
    assert "one position" in outcome.result.status_detail


# --------------------------------------------------------------------------------------
# Too few, duplicated, non-finite, wrong frame
# --------------------------------------------------------------------------------------


@pytest.mark.failure_scenario
def test_fewer_than_four_included_pairs_is_insufficient(point_scene):
    pairs = point_scene.pairs()[:5]
    pairs[1] = pairs[1].updated(included=False)
    pairs[3] = pairs[3].updated(image_point=pairs[3].image_point.updated(included=False))

    outcome = register_points(pairs)

    _assert_no_transform(
        outcome, RegistrationStatus.INSUFFICIENT_DATA, ErrorCode.INSUFFICIENT_FIDUCIALS
    )
    assert outcome.result.diagnostics["included_pair_count"] == 3
    assert outcome.result.diagnostics["excluded_pair_ids"] == ["F1", "F3"]
    assert "3 fiducial pair(s)" in outcome.result.status_detail


def test_no_pairs_at_all_is_insufficient():
    outcome = register_points([])

    assert outcome.status is RegistrationStatus.INSUFFICIENT_DATA
    assert outcome.T_phantom_from_image is None


def test_excluded_pairs_get_a_residual_but_take_no_part(point_scene):
    image_m = point_scene.image_fiducials_m.copy()
    image_m[2] += [0.03, 0.0, 0.0]
    pairs = point_scene.pairs(image_m)
    pairs[2] = pairs[2].updated(included=False)

    outcome = register_points(pairs)

    assert outcome.status is RegistrationStatus.VALID
    assert outcome.result.fre_rms_m < 1e-9
    residual = {item.pair_id: item for item in outcome.result.residuals}
    assert residual["F2"].residual_m == pytest.approx(0.03, rel=1e-6)
    assert not residual["F2"].used_in_fit
    assert "F2" not in outcome.result.inlier_ids
    assert "F2" not in outcome.result.outlier_ids
    assert outcome.fitted_pair_ids == tuple(f"F{i}" for i in range(10) if i != 2)


def test_residuals_are_phantom_minus_mapped_image(point_scene):
    rng = np.random.default_rng(4)
    image_m = point_scene.image_fiducials_m + rng.normal(scale=0.0004, size=(10, 3))

    outcome = register_points(point_scene.pairs(image_m))

    mapped = apply_to_points(outcome.T_phantom_from_image.as_array(), image_m)
    expected = point_scene.phantom_fiducials_m - mapped
    vectors = np.array([item.residual_vector_m for item in outcome.result.residuals])
    np.testing.assert_allclose(vectors, expected, atol=1e-15)
    lengths = np.array([item.residual_m for item in outcome.result.residuals])
    np.testing.assert_allclose(lengths, np.linalg.norm(expected, axis=1), atol=1e-15)
    assert outcome.result.fre_rms_m == pytest.approx(float(np.sqrt((lengths**2).mean())))
    assert outcome.result.diagnostics["fit"]["max_residual_m"] == pytest.approx(lengths.max())


@pytest.mark.failure_scenario
@pytest.mark.parametrize("kind", ["pair", "image", "phantom"])
def test_duplicate_identifiers_are_refused(point_scene, kind):
    pairs = point_scene.pairs()
    if kind == "pair":
        pairs[4] = pairs[4].updated(id="F1")
    elif kind == "image":
        pairs[4] = pairs[4].updated(image_point=pairs[4].image_point.updated(id="image-F1"))
    else:
        pairs[4] = pairs[4].updated(phantom_point=pairs[4].phantom_point.updated(id="phantom-F1"))

    with pytest.raises(CortexNavError) as caught:
        register_points(pairs)

    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert caught.value.details["duplicate_ids"] == [{"pair": "F1"}.get(kind, f"{kind}-F1")]


@pytest.mark.failure_scenario
@pytest.mark.parametrize(("side", "offset_m"), [("image", 0.0), ("phantom", 0.0006)])
def test_duplicate_and_near_duplicate_points_are_reported(point_scene, side, offset_m):
    image_m = point_scene.image_fiducials_m.copy()
    phantom_m = point_scene.phantom_fiducials_m.copy()
    target = image_m if side == "image" else phantom_m
    target[6] = target[2] + [offset_m, 0.0, 0.0]

    outcome = register_points(_scene_with(point_scene, phantom_m).pairs(image_m))

    _assert_no_transform(
        outcome, RegistrationStatus.DEGENERATE_GEOMETRY, ErrorCode.DEGENERATE_FIDUCIALS
    )
    duplicate = outcome.result.diagnostics["duplicate_points"]
    assert duplicate["set"] == side
    assert duplicate["pair_ids"] == ["F2", "F6"]
    assert duplicate["point_ids"] == [f"{side}-F2", f"{side}-F6"]
    assert duplicate["separation_m"] == pytest.approx(offset_m, abs=1e-12)
    assert f"{side}-F2" in outcome.result.status_detail


@pytest.mark.failure_scenario
def test_non_finite_positions_are_refused(point_scene):
    pairs = point_scene.pairs()
    bad_point = pairs[3].image_point.model_copy(update={"position_m": (float("nan"), 0.0, 0.0)})
    pairs[3] = pairs[3].model_copy(update={"image_point": bad_point})

    with pytest.raises(CortexNavError) as caught:
        register_points(pairs)

    assert caught.value.code is ErrorCode.NON_FINITE_VALUE
    assert caught.value.details["point_ids"] == ["image-F3"]


@pytest.mark.failure_scenario
def test_image_points_in_two_image_frames_are_refused(point_scene):
    pairs = point_scene.pairs()
    other = point_scene.pairs(image_frame="image_moving:vol_b")
    pairs[5] = other[5]

    with pytest.raises(CortexNavError) as caught:
        register_points(pairs)

    assert caught.value.code is ErrorCode.FRAME_MISMATCH
    assert "image-F5" in str(caught.value)


@pytest.mark.failure_scenario
def test_pairs_in_another_frame_than_declared_are_refused(point_scene):
    with pytest.raises(CortexNavError) as caught:
        register_points(point_scene.pairs(), image_frame="image_moving:vol_b")

    assert caught.value.code is ErrorCode.FRAME_MISMATCH


@pytest.mark.failure_scenario
def test_a_phantom_point_outside_the_phantom_frame_is_refused(point_scene):
    pairs = point_scene.pairs()
    stray = pairs[0].phantom_point.model_copy(update={"frame": "base_link"})
    pairs[0] = pairs[0].model_copy(update={"phantom_point": stray})

    with pytest.raises(CortexNavError) as caught:
        register_points(pairs)

    assert caught.value.code is ErrorCode.FRAME_MISMATCH


@pytest.mark.failure_scenario
def test_a_non_image_frame_is_refused(point_scene):
    with pytest.raises(CortexNavError) as caught:
        register_points(point_scene.pairs(), image_frame="phantom")

    assert caught.value.code is ErrorCode.FRAME_MISMATCH


@pytest.mark.failure_scenario
def test_targets_in_another_frame_are_refused(point_scene, make_points):
    targets = make_points("image_moving:vol_b", point_scene.phantom_targets_m[:3], prefix="T")

    with pytest.raises(CortexNavError) as caught:
        register_points(point_scene.pairs(), targets=targets)

    assert caught.value.code is ErrorCode.FRAME_MISMATCH


def test_a_moving_image_frame_is_carried_into_the_transform(point_scene):
    outcome = register_points(point_scene.pairs(image_frame="image_moving:vol_b"))

    assert outcome.status is RegistrationStatus.VALID
    assert outcome.result.image_frame == "image_moving:vol_b"
    assert outcome.T_phantom_from_image.child_frame == "image_moving:vol_b"
    assert outcome.T_phantom_from_image.parent_frame == "phantom"


# --------------------------------------------------------------------------------------
# Unit errors, swapped identities, mirrored sets
# --------------------------------------------------------------------------------------


@pytest.mark.failure_scenario
@pytest.mark.parametrize(
    ("image_scale", "phantom_scale", "verdict"),
    [(1000.0, 1.0, "phantom_1000x_smaller"), (1.0, 1000.0, "phantom_1000x_larger")],
)
@pytest.mark.parametrize("parameters", [None, ROBUST], ids=["least_squares", "ransac"])
def test_a_millimetre_metre_mistake_is_reported_as_a_unit_error(
    point_scene, image_scale, phantom_scale, verdict, parameters
):
    rng = np.random.default_rng(8)
    image_m = point_scene.image_fiducials_m + rng.normal(scale=0.00025, size=(10, 3))
    pairs = _scene_with(point_scene, phantom_scale * point_scene.phantom_fiducials_m).pairs(
        image_scale * image_m
    )

    outcome = register_points(pairs, parameters)

    assert outcome.status is RegistrationStatus.EXCESSIVE_RESIDUAL
    assert "unit error" in outcome.result.status_detail
    assert "millimetre/metre" in outcome.result.status_detail
    scale = outcome.result.diagnostics["scale"]
    assert scale["verdict"] == verdict
    assert scale["unit_error_suspected"]
    expected_ratio = phantom_scale / image_scale
    assert scale["spread_ratio_phantom_over_image"] == pytest.approx(expected_ratio, rel=0.02)
    fit = outcome.result.diagnostics["fit"]
    assert fit["similarity_scale_estimate_not_applied"] == pytest.approx(expected_ratio, rel=0.02)
    assert not outcome.T_phantom_from_image.valid
    rotation = outcome.T_phantom_from_image.as_array()[:3, :3]
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-9)
    with pytest.raises(CortexNavError) as caught:
        outcome.raise_for_status()
    assert caught.value.code is ErrorCode.UNIT_MISMATCH


def test_a_moderate_size_mismatch_is_mentioned_without_calling_it_a_unit_error(point_scene):
    pairs = _scene_with(point_scene, 1.5 * point_scene.phantom_fiducials_m).pairs(
        point_scene.image_fiducials_m
    )

    outcome = register_points(pairs)

    assert outcome.status is RegistrationStatus.EXCESSIVE_RESIDUAL
    assert outcome.result.diagnostics["scale"]["verdict"] == "size_mismatch"
    assert not outcome.result.diagnostics["scale"]["unit_error_suspected"]
    assert "scale is never estimated" in outcome.result.status_detail
    assert outcome.error().code is ErrorCode.REGISTRATION_QUALITY_FAILED


def _swapped(point_scene, first, second, seed=5):
    rng = np.random.default_rng(seed)
    image_m = point_scene.image_fiducials_m + rng.normal(scale=0.00025, size=(10, 3))
    phantom_m = point_scene.phantom_fiducials_m.copy()
    phantom_m[[first, second]] = phantom_m[[second, first]]
    return _scene_with(point_scene, phantom_m).pairs(image_m), image_m


@pytest.mark.failure_scenario
def test_swapped_identities_are_flagged_and_not_repaired(point_scene):
    pairs, image_m = _swapped(point_scene, 1, 4)

    outcome = register_points(pairs)

    assert outcome.status is RegistrationStatus.EXCESSIVE_RESIDUAL
    swaps = outcome.result.diagnostics["suspected_swaps"]
    assert swaps[0]["pair_ids"] == ["F1", "F4"]
    assert swaps[0]["fre_if_swapped_m"] < 0.001 < swaps[0]["fre_as_given_m"]
    assert "'F1' and 'F4' look swapped" in outcome.result.status_detail
    assert "Nothing was changed" in outcome.result.status_detail
    # The data are fitted as given: both swapped pairs keep the residual of the exchange,
    # which is the distance between the two phantom fiducials, and nothing is relabelled.
    distance = float(np.linalg.norm(np.subtract(*point_scene.phantom_fiducials_m[[1, 4]])))
    residual = {item.pair_id: item.residual_m for item in outcome.result.residuals}
    assert residual["F1"] == pytest.approx(distance, abs=0.002)
    assert residual["F4"] == pytest.approx(distance, abs=0.002)
    assert not outcome.T_phantom_from_image.valid
    assert outcome.pairs == tuple(pairs)
    np.testing.assert_array_equal([pair.image_point.position_m for pair in outcome.pairs], image_m)


@pytest.mark.failure_scenario
def test_robust_fit_drops_swapped_pairs_and_still_names_the_swap(point_scene, held_out_error):
    pairs, _ = _swapped(point_scene, 1, 4)

    outcome = register_points(pairs, ROBUST)

    assert outcome.status is RegistrationStatus.VALID
    assert outcome.result.outlier_ids == ("F1", "F4")
    assert outcome.result.diagnostics["suspected_swaps"][0]["pair_ids"] == ["F1", "F4"]
    assert "look swapped" in outcome.result.status_detail
    assert held_out_error(outcome).max() < 0.001


def test_correct_identities_raise_no_swap_suspicion(point_scene):
    rng = np.random.default_rng(6)
    image_m = point_scene.image_fiducials_m + rng.normal(scale=0.00025, size=(10, 3))

    outcome = register_points(point_scene.pairs(image_m))

    assert outcome.status is RegistrationStatus.VALID
    assert outcome.result.diagnostics["suspected_swaps"] == []
    assert not outcome.result.diagnostics["handedness"]["reflection_suspected"]
    assert outcome.result.status_detail == ""


@pytest.mark.failure_scenario
@pytest.mark.parametrize("parameters", [None, ROBUST], ids=["least_squares", "ransac"])
def test_a_mirrored_point_set_is_not_fitted_by_a_reflection(point_scene, parameters):
    rng = np.random.default_rng(9)
    image_m = point_scene.image_fiducials_m + rng.normal(scale=0.00025, size=(10, 3))
    mirrored = image_m * np.array([-1.0, 1.0, 1.0])

    outcome = register_points(point_scene.pairs(mirrored), parameters)

    assert outcome.status is not RegistrationStatus.VALID
    if outcome.T_phantom_from_image is not None:
        rotation = outcome.T_phantom_from_image.as_array()[:3, :3]
        assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-9)
        assert not outcome.T_phantom_from_image.valid
    if parameters is None:
        assert outcome.status is RegistrationStatus.EXCESSIVE_RESIDUAL
        handedness = outcome.result.diagnostics["handedness"]
        assert handedness["reflection_suspected"]
        assert handedness["fre_if_mirrored_m"] < 0.001
        assert outcome.result.diagnostics["fit"]["reflection_corrected"]
        assert "mirror image" in outcome.result.status_detail
        assert "never returned" in outcome.result.status_detail


# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "additional",
    [
        {"min_singular_ratio_coplaner": 0.1},
        {"ransac_sample_size": 2},
        {"ransac_sample_size": 3.5},
        {"use_covariance": 1},
        {"swap_fre_ratio": 1.0},
        {"min_singular_ratio_collinear": "0.1"},
    ],
)
def test_unknown_or_invalid_settings_are_refused(point_scene, additional):
    parameters = default_point_registration_parameters(additional=additional)

    with pytest.raises(CortexNavError) as caught:
        register_points(point_scene.pairs(), parameters)

    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert next(iter(additional)) in str(caught.value)


def test_settings_are_recorded_with_the_result(point_scene):
    parameters = default_point_registration_parameters(
        additional={"min_singular_ratio_coplanar": 0.08, "mirror_detection_margin": 3}
    )

    outcome = register_points(point_scene.pairs(), parameters)

    diagnostics = outcome.result.diagnostics
    assert diagnostics["settings"]["min_singular_ratio_coplanar"] == 0.08
    assert diagnostics["settings"]["mirror_detection_margin"] == 3.0
    assert diagnostics["geometry_criteria"]["min_smallest_extent_m"] == pytest.approx(0.003)
    assert outcome.result.parameters == parameters
    assert PointFitSettings.from_additional({}).ransac_sample_size == 3


def test_a_sample_size_larger_than_the_data_is_refused(point_scene):
    parameters = default_point_registration_parameters(
        PointRegistrationMethod.RANSAC_WEIGHTED_REFINEMENT, additional={"ransac_sample_size": 11}
    )

    with pytest.raises(CortexNavError) as caught:
        register_points(point_scene.pairs(), parameters)

    assert caught.value.code is ErrorCode.INVALID_INPUT


def test_the_record_carries_identity_revisions_and_timing(point_scene):
    outcome = register_points(
        point_scene.pairs(),
        registration_id="reg-7",
        version=3,
        job_id="job-1",
        created_utc="2030-01-02T03:04:05.000000Z",
    )

    result = outcome.result
    assert (result.id, result.version, result.job_id) == ("reg-7", 3, "job-1")
    assert result.T_phantom_from_image_id == "reg-7.T_phantom_from_image"
    assert outcome.T_phantom_from_image.id == result.T_phantom_from_image_id
    assert outcome.T_phantom_from_image.version == 3
    assert result.input_revisions == {f"fiducial_pair:F{i}": 1 for i in range(10)}
    assert result.created_utc == "2030-01-02T03:04:05.000000Z"
    assert 0.0 < outcome.elapsed_s < 5.0
    assert result.diagnostics["elapsed_s"] == outcome.elapsed_s
