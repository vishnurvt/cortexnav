"""Target registration error is measured only at independent points."""

from __future__ import annotations

import numpy as np
import pytest

from mri_robot_core.coordinates import apply_to_points
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import (
    FRAME_PHANTOM,
    PointRegistrationMethod,
    RegistrationStatus,
    Transform,
    TransformKind,
)
from mri_robot_core.registration import (
    INDEPENDENCE_DISTANCE_M,
    default_point_registration_parameters,
    evaluate_landmark_error,
    evaluate_target_registration_error,
    register_points,
)


@pytest.fixture
def noisy_outcome(point_scene):
    rng = np.random.default_rng(31)
    image_m = point_scene.image_fiducials_m + rng.normal(scale=0.0003, size=(10, 3))
    return register_points(point_scene.pairs(image_m), registration_id="reg-eval", version=2)


def test_error_is_mapped_minus_reference_with_summary_statistics(point_scene, noisy_outcome):
    image_points, references = point_scene.evaluation_points()

    summary = evaluate_target_registration_error(noisy_outcome, image_points, references)

    mapped = apply_to_points(
        noisy_outcome.T_phantom_from_image.as_array(),
        np.array([point.position_m for point in image_points]),
    )
    expected = mapped - point_scene.phantom_targets_m
    lengths = np.linalg.norm(expected, axis=1)
    np.testing.assert_allclose(np.array(summary.error_vectors_m), expected, atol=1e-15)
    np.testing.assert_allclose(np.array(summary.errors_m), lengths, atol=1e-15)
    assert summary.count == 20
    assert summary.point_ids == tuple(f"T{i}" for i in range(20))
    assert summary.rms_m == pytest.approx(float(np.sqrt((lengths**2).mean())))
    assert summary.mean_m == pytest.approx(float(lengths.mean()))
    assert summary.median_m == pytest.approx(float(np.median(lengths)))
    assert summary.p95_m == pytest.approx(float(np.percentile(lengths, 95)))
    assert summary.max_m == pytest.approx(float(lengths.max()))
    assert summary.frame == FRAME_PHANTOM
    assert summary.child_frame == "image_reference"
    assert (summary.registration_id, summary.registration_version) == ("reg-eval", 2)
    assert summary.registration_status is RegistrationStatus.VALID
    assert summary.fitted_pair_ids == tuple(f"F{i}" for i in range(10))
    # Target error is not the fiducial residual: the two numbers differ.
    assert summary.rms_m != pytest.approx(noisy_outcome.result.fre_rms_m, rel=1e-3)


def test_reference_points_are_matched_by_id_not_by_order(point_scene, noisy_outcome):
    image_points, references = point_scene.evaluation_points()

    in_order = evaluate_target_registration_error(noisy_outcome, image_points, references)
    shuffled = evaluate_target_registration_error(noisy_outcome, image_points, references[::-1])

    assert in_order.errors_m == shuffled.errors_m


@pytest.mark.failure_scenario
@pytest.mark.parametrize("fitted_id", ["F3", "image-F3", "phantom-F3"])
def test_points_carrying_a_fitted_identifier_are_refused(
    point_scene, noisy_outcome, make_points, fitted_id
):
    image_points, references = point_scene.evaluation_points()
    image_points[0] = image_points[0].updated(id=fitted_id)
    references[0] = references[0].updated(id=fitted_id)

    with pytest.raises(CortexNavError) as caught:
        evaluate_target_registration_error(noisy_outcome, image_points, references)

    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert caught.value.details["fitted_ids"] == [fitted_id]
    assert "fiducial registration error" in str(caught.value)


@pytest.mark.failure_scenario
def test_the_fitted_fiducials_themselves_are_refused(noisy_outcome):
    image_points = [pair.image_point for pair in noisy_outcome.pairs]
    references = [
        pair.phantom_point.updated(id=pair.image_point.id) for pair in noisy_outcome.pairs
    ]

    with pytest.raises(CortexNavError) as caught:
        evaluate_target_registration_error(noisy_outcome, image_points, references)

    assert caught.value.code is ErrorCode.INVALID_INPUT


@pytest.mark.failure_scenario
def test_a_fitted_fiducial_under_a_new_identifier_is_refused(
    point_scene, noisy_outcome, make_points
):
    image_points, references = point_scene.evaluation_points()
    fitted_position = np.array(noisy_outcome.pairs[5].image_point.position_m)
    image_points[2] = image_points[2].updated(
        position_m=tuple(fitted_position + np.array([0.2 * INDEPENDENCE_DISTANCE_M, 0.0, 0.0]))
    )

    with pytest.raises(CortexNavError) as caught:
        evaluate_target_registration_error(noisy_outcome, image_points, references)

    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert caught.value.details["fitted_fiducial_id"] == "image-F5"
    assert "'T2'" in str(caught.value)


@pytest.mark.failure_scenario
def test_a_rejected_outlier_still_counts_as_fitted(point_scene, make_points):
    image_m = point_scene.image_fiducials_m.copy()
    image_m[6] += [0.02, 0.01, -0.02]
    outcome = register_points(
        point_scene.pairs(image_m),
        default_point_registration_parameters(PointRegistrationMethod.RANSAC_WEIGHTED_REFINEMENT),
    )
    assert outcome.result.outlier_ids == ("F6",)
    pair = outcome.pairs[6]

    with pytest.raises(CortexNavError) as caught:
        evaluate_target_registration_error(
            outcome, [pair.image_point], [pair.phantom_point.updated(id=pair.image_point.id)]
        )

    assert caught.value.code is ErrorCode.INVALID_INPUT


def test_an_excluded_pair_is_independent_and_may_be_evaluated(point_scene):
    pairs = point_scene.pairs()
    pairs[9] = pairs[9].updated(included=False)
    outcome = register_points(pairs)
    held_out = pairs[9]

    summary = evaluate_target_registration_error(
        outcome,
        [held_out.image_point],
        [held_out.phantom_point.updated(id=held_out.image_point.id)],
    )

    assert summary.count == 1
    assert summary.max_m < 1e-9
    assert "F9" not in summary.fitted_pair_ids


def test_an_invalid_registration_can_still_be_measured(point_scene):
    image_m = point_scene.image_fiducials_m.copy()
    image_m[1] += [0.03, 0.0, 0.0]
    outcome = register_points(point_scene.pairs(image_m))
    image_points, references = point_scene.evaluation_points()

    summary = evaluate_target_registration_error(outcome, image_points, references)

    assert summary.registration_status is RegistrationStatus.EXCESSIVE_RESIDUAL
    assert summary.rms_m > 0.001


@pytest.mark.failure_scenario
def test_a_registration_without_a_transform_cannot_be_evaluated(point_scene):
    outcome = register_points(point_scene.pairs()[:3])
    image_points, references = point_scene.evaluation_points()

    with pytest.raises(CortexNavError) as caught:
        evaluate_target_registration_error(outcome, image_points, references)

    assert caught.value.code is ErrorCode.REGISTRATION_FAILED


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        ("image_frame", ErrorCode.FRAME_MISMATCH),
        ("reference_frame", ErrorCode.FRAME_MISMATCH),
        ("missing_reference", ErrorCode.INVALID_INPUT),
        ("extra_reference", ErrorCode.INVALID_INPUT),
        ("duplicate_id", ErrorCode.INVALID_INPUT),
        ("empty", ErrorCode.INVALID_INPUT),
    ],
)
def test_mismatched_evaluation_input_is_refused(
    point_scene, noisy_outcome, make_points, mutate, code
):
    image_points, references = point_scene.evaluation_points()
    if mutate == "image_frame":
        image_points = make_points("image_moving:vol_b", point_scene.phantom_targets_m, prefix="T")
    elif mutate == "reference_frame":
        references = make_points("base_link", point_scene.phantom_targets_m, prefix="T")
    elif mutate == "missing_reference":
        references = references[:-1]
    elif mutate == "extra_reference":
        image_points = image_points[:-1]
    elif mutate == "duplicate_id":
        image_points[1] = image_points[1].updated(id="T0")
    else:
        image_points, references = [], []

    with pytest.raises(CortexNavError) as caught:
        evaluate_target_registration_error(noisy_outcome, image_points, references)

    assert caught.value.code is code


def test_landmark_error_checks_the_frames_of_the_transform(point_scene, make_points):
    T_phantom_from_image = Transform.from_array(
        point_scene.T_phantom_from_image,
        id="T-true",
        parent_frame=FRAME_PHANTOM,
        child_frame="image_reference",
        source="test",
    )
    image_points, references = point_scene.evaluation_points()

    summary = evaluate_landmark_error(T_phantom_from_image, image_points, references)

    assert summary.max_m < 1e-12
    assert summary.transform_id == "T-true"
    with pytest.raises(CortexNavError) as caught:
        # Points given in the parent frame where the child frame is expected.
        evaluate_landmark_error(T_phantom_from_image, references, image_points)
    assert caught.value.code is ErrorCode.FRAME_MISMATCH
    with pytest.raises(CortexNavError) as caught:
        evaluate_landmark_error(T_phantom_from_image.inverse(), image_points, references)
    assert caught.value.code is ErrorCode.FRAME_MISMATCH


def test_landmark_error_refuses_a_voxel_affine(point_scene):
    affine = Transform.from_array(
        np.diag([0.001, 0.001, 0.002, 1.0]),
        id="A-voxel",
        parent_frame="image_reference",
        child_frame="voxel:vol_a",
        source="test",
        kind=TransformKind.AFFINE,
    )
    image_points, references = point_scene.evaluation_points()

    with pytest.raises(CortexNavError) as caught:
        evaluate_landmark_error(affine, image_points, references)

    assert caught.value.code is ErrorCode.INVALID_TRANSFORM
