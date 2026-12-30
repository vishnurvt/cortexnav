"""The benchmarks' own error measures, against values worked out by hand."""

from __future__ import annotations

import math

import numpy as np
import pytest
from benchmarks import metrics

# A turn of 90 degrees about +z takes +x to +y, and +y to -x.
QUARTER_TURN_Z = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def test_rotation_follows_the_right_hand_rule_and_ignores_the_axis_length() -> None:
    rotation = metrics.axis_angle_matrix([0.0, 0.0, 7.5], math.pi / 2)

    np.testing.assert_allclose(rotation, QUARTER_TURN_Z, atol=1e-16)
    assert rotation.dtype == np.float64


def test_rotation_about_an_oblique_axis_matches_the_hand_derived_matrix() -> None:
    # 120 degrees about (1, 1, 1) permutes the axes cyclically: x -> y -> z -> x.
    rotation = metrics.axis_angle_matrix([1.0, 1.0, 1.0], 2.0 * math.pi / 3.0)

    np.testing.assert_allclose(
        rotation, [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], atol=1e-15
    )


def test_the_extended_rotation_is_orthonormal_beyond_double_precision() -> None:
    rotation = metrics.rodrigues_extended([0.31, -0.52, 0.8], 0.6108652382)

    assert rotation.dtype == np.longdouble
    residual = np.abs(rotation @ rotation.T - np.eye(3, dtype=np.longdouble)).max()
    assert float(residual) < 8.0 * float(np.finfo(np.longdouble).eps)


def test_apply_rotates_then_translates_each_point() -> None:
    T_a_from_b = metrics.rigid(QUARTER_TURN_Z, [0.010, -0.020, 0.030])
    points_b = np.array([[0.1, 0.0, 0.0], [0.0, 0.2, 0.05]])

    mapped = metrics.apply(T_a_from_b, points_b)

    # (0.1, 0, 0) -> (0, 0.1, 0) + t; (0, 0.2, 0.05) -> (-0.2, 0, 0.05) + t.
    np.testing.assert_allclose(mapped, [[0.010, 0.080, 0.030], [-0.190, -0.020, 0.080]], atol=1e-17)
    np.testing.assert_allclose(
        np.asarray(metrics.apply_extended(T_a_from_b, points_b), dtype=np.float64), mapped
    )


def test_the_inverse_undoes_the_transform() -> None:
    T_a_from_b = metrics.rigid(
        metrics.axis_angle_matrix([0.2, -0.7, 0.4], 1.1), [0.31, -0.12, 0.45]
    )

    T_b_from_a = metrics.invert_extended(T_a_from_b)

    # R^T and -R^T t, written out for the translation.
    expected_translation = -(T_a_from_b[:3, :3].T @ T_a_from_b[:3, 3])
    np.testing.assert_allclose(
        np.asarray(T_b_from_a[:3, 3], dtype=np.float64), expected_translation, atol=1e-16
    )
    product = metrics.compose_extended(T_b_from_a, T_a_from_b)
    assert float(np.abs(product - np.eye(4)).max()) < 1e-15


def test_composition_multiplies_left_to_right() -> None:
    turn = metrics.rigid(QUARTER_TURN_Z, [0.0, 0.0, 0.0])
    shift = metrics.rigid(np.eye(3), [1.0, 0.0, 0.0])

    turn_after_shift = np.asarray(metrics.compose_extended(turn, shift), dtype=np.float64)
    shift_after_turn = np.asarray(metrics.compose_extended(shift, turn), dtype=np.float64)

    # Shifting along x and then turning puts the origin at +y; the other order leaves it at +x.
    np.testing.assert_allclose(turn_after_shift[:3, 3], [0.0, 1.0, 0.0], atol=1e-16)
    np.testing.assert_allclose(shift_after_turn[:3, 3], [1.0, 0.0, 0.0], atol=1e-16)
    np.testing.assert_array_equal(
        np.asarray(metrics.compose_extended(), dtype=np.float64), np.eye(4)
    )


def test_distances_rms_and_median() -> None:
    a = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [1.0, 2.0, 2.0]])
    b = np.zeros((3, 3))

    np.testing.assert_allclose(metrics.distances(a, b), [0.0, 5.0, 3.0])
    assert metrics.rms([3.0, 4.0]) == pytest.approx(math.sqrt(12.5))
    assert metrics.median([5.0, 1.0, 3.0, 100.0]) == 4.0


@pytest.mark.parametrize("angle", [0.0, 1e-9, 0.25, math.pi / 2, 3.0, math.pi])
def test_rotation_angle_is_recovered_from_small_to_half_turn(angle: float) -> None:
    rotation = metrics.axis_angle_matrix([0.45, -0.35, 0.82], angle)

    assert metrics.rotation_angle(rotation) == pytest.approx(angle, abs=1e-12)


def test_rotation_difference_ignores_translation_and_the_common_rotation() -> None:
    base = metrics.axis_angle_matrix([0.3, 0.9, -0.2], 0.8)
    extra = metrics.axis_angle_matrix([0.0, 0.0, 1.0], 0.0123)
    T_a = metrics.rigid(base, [0.1, 0.2, 0.3])
    T_b = metrics.rigid(base @ extra, [-0.4, 0.0, 0.9])

    assert metrics.rotation_difference(T_a, T_b) == pytest.approx(0.0123, abs=1e-13)
    assert metrics.rotation_difference(T_a, T_a) == pytest.approx(0.0, abs=1e-13)


def test_the_measures_share_no_code_with_the_packages_under_test() -> None:
    source = metrics.__file__
    assert source is not None
    with open(source, encoding="utf-8") as handle:
        imports = [line for line in handle if line.startswith(("import ", "from "))]

    assert not [line for line in imports if "mri_robot" in line or "scipy" in line]
