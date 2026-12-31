"""Coordinate algebra: constants, validation, operations, conversions and index order.

Expected values come from hand-derived literals, exact rational arithmetic, NumPy's general
matrix inverse or SciPy's rotation class, never from the function under test.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from mri_robot_core import coordinates as co
from mri_robot_core.errors import CortexNavError, ErrorCode

Array = NDArray[np.float64]

GATE_M = 1e-9
"""Acceptance gate: forward/inverse and composition error below 1e-9 m in float64."""


def rigid(rotation: Array, translation: tuple[float, float, float]) -> Array:
    """Assemble a 4x4 matrix by hand, without the module under test."""
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


@contextmanager
def raises(code: ErrorCode, *fragments: str) -> Iterator[pytest.ExceptionInfo[CortexNavError]]:
    """Expect a ``CortexNavError`` with this code whose message contains every fragment."""
    with pytest.raises(CortexNavError) as caught:
        yield caught
    error = caught.value
    assert error.code is code, f"expected {code}, got {error.code}: {error.message}"
    for fragment in fragments:
        assert fragment in error.message, f"{fragment!r} not in {error.message!r}"


finite_angle = st.floats(-math.pi, math.pi, allow_nan=False, allow_infinity=False)
coordinate_m = st.floats(-10.0, 10.0, allow_nan=False, allow_infinity=False)
rotation_vectors = st.tuples(finite_angle, finite_angle, finite_angle)
triples_m = st.tuples(coordinate_m, coordinate_m, coordinate_m)


@st.composite
def rigid_transforms(draw: st.DrawFn) -> Array:
    """Random rigid transforms built with SciPy, translations within 10 m."""
    rotation = Rotation.from_rotvec(draw(rotation_vectors)).as_matrix()
    return rigid(rotation, draw(triples_m))


# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------


class TestConstants:
    def test_values_match_the_contract(self) -> None:
        assert np.array_equal(co.S_MM_TO_M, np.diag([0.001, 0.001, 0.001, 1.0]))
        assert np.array_equal(co.S_M_TO_MM, np.diag([1000.0, 1000.0, 1000.0, 1.0]))
        assert np.array_equal(co.C_LPS_TO_RAS, np.diag([-1.0, -1.0, 1.0, 1.0]))
        assert np.array_equal(co.C_RAS_TO_LPS, co.C_LPS_TO_RAS)

    def test_inverse_pairs(self) -> None:
        assert np.allclose(co.S_MM_TO_M @ co.S_M_TO_MM, np.eye(4), rtol=0, atol=1e-15)
        assert np.array_equal(co.C_LPS_TO_RAS @ co.C_LPS_TO_RAS, np.eye(4))
        assert np.array_equal(co.P_IJK_FROM_KJI @ co.P_IJK_FROM_KJI, np.eye(4))

    @pytest.mark.parametrize(
        "name", ["S_MM_TO_M", "S_M_TO_MM", "C_LPS_TO_RAS", "C_RAS_TO_LPS", "P_IJK_FROM_KJI"]
    )
    def test_constants_are_read_only_float64(self, name: str) -> None:
        constant = getattr(co, name)
        assert constant.dtype == np.float64
        assert constant.shape == (4, 4)
        with pytest.raises(ValueError, match="read-only"):
            constant[0, 0] = 5.0

    def test_axis_change_is_a_half_turn_not_a_mirror(self) -> None:
        # Negating two axes is a proper rotation; a left/right mirror negates one.
        assert np.linalg.det(co.C_LPS_TO_RAS[:3, :3]) == pytest.approx(1.0)

    def test_tolerances_are_ordered_sensibly(self) -> None:
        assert 0 < co.HOMOGENEOUS_ROW_ATOL < co.ROTATION_ORTHOGONALITY_ATOL
        assert co.ROTATION_ORTHOGONALITY_ATOL < co.ROTATION_DETERMINANT_ATOL
        assert co.ROTATION_ORTHOGONALITY_ATOL < co.ORTHONORMALIZE_MAX_DRIFT < 1e-3
        assert co.AFFINE_MAX_CONDITION_NUMBER >= 1e6


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------


class TestRequireFinite:
    def test_returns_a_float64_copy(self) -> None:
        source = [[1, 2], [3, 4]]
        result = co.require_finite(source)
        assert result.dtype == np.float64
        result[0, 0] = 99.0
        assert source[0][0] == 1

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_non_finite_value_is_detected(self, bad: float) -> None:
        values = np.arange(12.0).reshape(3, 4)
        values[1, 2] = bad
        with raises(
            ErrorCode.NON_FINITE_VALUE, "pose", "1 non-finite value(s) out of 12", "(1, 2)"
        ):
            co.require_finite(values, name="pose")

    def test_counts_every_non_finite_entry(self) -> None:
        with pytest.raises(CortexNavError) as caught:
            co.require_finite([np.nan, 1.0, np.inf, np.nan])
        assert caught.value.details == {"count": 3, "first_index": [0]}

    @pytest.mark.parametrize(
        "bad",
        [["a", "b"], [1 + 2j, 3.0], [True, False], [[1.0, 2.0], [3.0]], [None, 1.0], "text"],
    )
    def test_non_numeric_input_is_refused(self, bad: object) -> None:
        with raises(ErrorCode.INVALID_INPUT):
            co.require_finite(bad)  # type: ignore[arg-type]


class TestRequireHomogeneous:
    def test_accepts_and_copies(self, random_rigid: Callable[..., Array]) -> None:
        source = random_rigid()
        result = co.require_homogeneous(source)
        assert np.array_equal(result, source)
        result[0, 3] = 42.0
        assert source[0, 3] != 42.0

    @pytest.mark.parametrize("shape", [(3, 3), (3, 4), (4, 3), (4,), (4, 4, 1), (16,)])
    def test_wrong_shape(self, shape: tuple[int, ...]) -> None:
        with raises(ErrorCode.INVALID_TRANSFORM, "T_x_from_y", f"shape {shape}", "4x4"):
            co.require_homogeneous(np.zeros(shape), name="T_x_from_y")

    def test_non_finite_entry(self, random_rigid: Callable[..., Array]) -> None:
        matrix = random_rigid()
        matrix[2, 3] = np.nan
        with raises(ErrorCode.NON_FINITE_VALUE, "(2, 3)"):
            co.require_homogeneous(matrix)

    @pytest.mark.parametrize("factor", [0.001, 1000.0])
    def test_whole_matrix_unit_scaling_is_detected(
        self, random_rigid: Callable[..., Array], factor: float
    ) -> None:
        # The classic unit mistake: multiplying the whole 4x4 matrix by the unit factor.
        wrong = factor * random_rigid()
        with raises(
            ErrorCode.INVALID_TRANSFORM, "bottom row", f"{factor:.6g}", "S @ T @ inverse(S)"
        ):
            co.require_homogeneous(wrong)

    def test_perspective_row_is_detected(self, random_rigid: Callable[..., Array]) -> None:
        matrix = random_rigid()
        matrix[3, 0] = 1e-9
        with raises(ErrorCode.INVALID_TRANSFORM, "bottom row", "deviation 1e-09"):
            co.require_homogeneous(matrix)

    def test_row_within_tolerance_is_made_exact(self, random_rigid: Callable[..., Array]) -> None:
        matrix = random_rigid()
        matrix[3] = [1e-14, -1e-14, 0.0, 1.0 + 1e-13]
        assert co.require_homogeneous(matrix)[3].tolist() == [0.0, 0.0, 0.0, 1.0]


class TestRequireAffine:
    def test_voxel_affine_with_spacing_is_accepted(self, oblique_image) -> None:
        result = co.require_affine(oblique_image.A_lps_mm_from_voxel)
        assert np.array_equal(result, oblique_image.A_lps_mm_from_voxel)
        co.require_affine(oblique_image.A_ras_m_from_voxel)

    def test_singular_affine(self, oblique_image) -> None:
        singular = oblique_image.A_ras_m_from_voxel.copy()
        singular[:3, 2] = singular[:3, 0] * 2.0
        with raises(ErrorCode.INVALID_TRANSFORM, "not invertible", "condition number"):
            co.require_affine(singular, name="A_image_from_voxel")

    def test_zero_linear_part(self) -> None:
        matrix = np.eye(4)
        matrix[:3, :3] = 0.0
        with raises(ErrorCode.INVALID_TRANSFORM, "condition number inf"):
            co.require_affine(matrix)

    def test_ill_conditioned_affine(self) -> None:
        matrix = np.diag([1.0, 1.0, 1e-9, 1.0])
        with raises(ErrorCode.INVALID_TRANSFORM, "condition number 1e+09", "limit 1e+08"):
            co.require_affine(matrix)

    def test_condition_number_does_not_depend_on_units(self, oblique_image) -> None:
        # The same grid in millimetres and in micrometres is equally invertible.
        co.require_affine(oblique_image.A_ras_m_from_voxel)
        micro = oblique_image.A_ras_m_from_voxel.copy()
        micro[:3] *= 1e6
        co.require_affine(micro)


class TestRequireRigid:
    def test_rigid_transform_is_accepted(self, exact_rotation: Array) -> None:
        matrix = rigid(exact_rotation, (0.12, -0.045, 0.3))
        assert np.array_equal(co.require_rigid(matrix), matrix)

    def test_single_precision_rotation_is_accepted(
        self, random_rigid: Callable[..., Array]
    ) -> None:
        matrix = random_rigid().astype(np.float32).astype(np.float64)
        co.require_rigid(matrix)

    def test_factor_1000_scale_is_detected(self, exact_rotation: Array) -> None:
        # A rotation block left in millimetres per metre.
        wrong = rigid(1000.0 * exact_rotation, (0.1, 0.2, 0.3))
        with raises(ErrorCode.INVALID_TRANSFORM, "T_cam", "scale", "1000, 1000, 1000"):
            co.require_rigid(wrong, name="T_cam")

    def test_voxel_spacing_in_a_rigid_slot_is_detected(self, oblique_image) -> None:
        with raises(ErrorCode.INVALID_TRANSFORM, "scale", "0.0009, 0.0018, 0.0027") as caught:
            co.require_rigid(oblique_image.A_ras_m_from_voxel)
        assert caught.value.details["scale_factors"] == pytest.approx([0.0009, 0.0018, 0.0027])

    def test_small_scale_error_is_detected(self, exact_rotation: Array) -> None:
        with raises(ErrorCode.INVALID_TRANSFORM, "scale"):
            co.require_rigid(rigid(exact_rotation * (1.0 + 1e-5), (0.0, 0.0, 0.0)))

    def test_shear_is_detected(self, exact_rotation: Array) -> None:
        shear = np.array([[1.0, 0.3, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        with raises(ErrorCode.INVALID_TRANSFORM, "shear", "0.287348"):
            co.require_rigid(rigid(exact_rotation @ shear, (0.0, 0.1, 0.0)))

    @pytest.mark.parametrize("axis", [0, 1, 2])
    def test_reflection_is_detected(self, exact_rotation: Array, axis: int) -> None:
        mirror = np.eye(3)
        mirror[axis, axis] = -1.0
        with raises(ErrorCode.INVALID_TRANSFORM, "reflection", "determinant -1"):
            co.require_rigid(rigid(exact_rotation @ mirror, (0.0, 0.0, 0.0)))

    def test_non_finite_is_detected(self, exact_rotation: Array) -> None:
        matrix = rigid(exact_rotation, (0.0, np.inf, 0.0))
        with raises(ErrorCode.NON_FINITE_VALUE):
            co.require_rigid(matrix)

    def test_require_rotation(self, exact_rotation: Array) -> None:
        assert np.array_equal(co.require_rotation(exact_rotation), exact_rotation)
        with raises(ErrorCode.INVALID_TRANSFORM, "shape (4, 4)", "3x3"):
            co.require_rotation(np.eye(4))
        with raises(ErrorCode.INVALID_TRANSFORM, "reflection"):
            co.require_rotation(np.diag([1.0, -1.0, 1.0]))


class TestRigidityReport:
    def test_rotation(self, exact_rotation: Array) -> None:
        report = co.rigidity_report(exact_rotation)
        assert report.is_rigid
        assert report.failure is None
        assert not report.is_reflection
        assert report.orthogonality_error < 1e-15
        assert report.determinant == pytest.approx(1.0, abs=1e-15)
        assert report.scale_factors == pytest.approx((1.0, 1.0, 1.0), abs=1e-15)
        assert report.singular_values == pytest.approx((1.0, 1.0, 1.0), abs=1e-15)
        assert report.shear < 1e-15

    def test_anisotropic_scale(self, exact_rotation: Array) -> None:
        report = co.rigidity_report(
            rigid(exact_rotation @ np.diag([2.0, 3.0, 4.0]), (1.0, 2.0, 3.0))
        )
        assert not report.is_rigid
        assert report.scale_factors == pytest.approx((2.0, 3.0, 4.0), rel=1e-14)
        assert report.singular_values == pytest.approx((4.0, 3.0, 2.0), rel=1e-14)
        assert report.determinant == pytest.approx(24.0, rel=1e-14)
        assert report.orthogonality_error == pytest.approx(15.0, rel=1e-14)  # 4**2 - 1
        assert report.shear == pytest.approx(0.0, abs=1e-15)
        assert "scale" in report.failure
        assert "shear" not in report.failure

    def test_shear(self) -> None:
        sheared = np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        report = co.rigidity_report(sheared)
        assert not report.is_rigid
        assert report.determinant == pytest.approx(1.0)
        assert report.shear == pytest.approx(0.5 / math.sqrt(1.25), rel=1e-14)
        assert report.scale_factors == pytest.approx((1.0, math.sqrt(1.25), 1.0), rel=1e-14)
        assert report.orthogonality_error == pytest.approx(0.5, rel=1e-14)
        assert "shear" in report.failure

    def test_reflection(self) -> None:
        report = co.rigidity_report(np.diag([-1.0, 1.0, 1.0]))
        assert not report.is_rigid
        assert report.is_reflection
        assert report.determinant == pytest.approx(-1.0)
        assert report.orthogonality_error == 0.0
        assert report.failure.startswith("it contains a reflection")

    def test_never_raises_for_a_non_rigid_matrix_but_refuses_bad_input(self) -> None:
        assert not co.rigidity_report(np.zeros((3, 3))).is_rigid
        with raises(ErrorCode.INVALID_TRANSFORM, "shape (2, 2)"):
            co.rigidity_report(np.eye(2))
        with raises(ErrorCode.NON_FINITE_VALUE):
            co.rigidity_report(np.full((3, 3), np.nan))


# --------------------------------------------------------------------------------------
# Operations
# --------------------------------------------------------------------------------------


def _exact(matrix: list[list[Fraction]], point: list[Fraction]) -> list[Fraction]:
    """Apply a 3x4 rational matrix to a rational point exactly."""
    return [sum(row[c] * point[c] for c in range(3)) + row[3] for row in matrix]


class TestInverse:
    def test_rigid_inverse_matches_general_inverse(
        self, random_rigid: Callable[..., Array]
    ) -> None:
        for _ in range(20):
            matrix = random_rigid()
            assert np.allclose(co.invert_rigid(matrix), np.linalg.inv(matrix), rtol=0, atol=1e-14)

    def test_rigid_inverse_hand_example(self, exact_rotation: Array) -> None:
        # inverse([R | t]) = [R^T | -R^T t]; with t = (0.9, -1.8, 2.7), -R^T t = (3.1, 1.3, -0.2).
        inverse = co.invert_rigid(rigid(exact_rotation, (0.9, -1.8, 2.7)))
        assert np.allclose(inverse[:3, :3], exact_rotation.T, rtol=0, atol=1e-16)
        assert np.allclose(inverse[:3, 3], [3.1, 1.3, -0.2], rtol=0, atol=1e-15)
        assert inverse[3].tolist() == [0.0, 0.0, 0.0, 1.0]

    def test_rigid_inverse_refuses_an_affine(self, oblique_image) -> None:
        with raises(ErrorCode.INVALID_TRANSFORM, "not a rigid transform"):
            co.invert_rigid(oblique_image.A_ras_m_from_voxel)

    def test_affine_inverse_recovers_voxel_indices(self, oblique_image) -> None:
        voxel_from_ras_m = co.invert_affine(oblique_image.A_ras_m_from_voxel)
        indices = co.apply_to_points(voxel_from_ras_m, oblique_image.ras_m)
        assert np.allclose(indices, oblique_image.indices, rtol=0, atol=1e-9)
        assert voxel_from_ras_m[3].tolist() == [0.0, 0.0, 0.0, 1.0]

    def test_affine_inverse_refuses_a_singular_matrix(self) -> None:
        with raises(ErrorCode.INVALID_TRANSFORM, "not invertible"):
            co.invert_affine(np.diag([1.0, 0.0, 1.0, 1.0]))

    def test_inputs_are_not_modified(self, random_rigid: Callable[..., Array]) -> None:
        matrix = random_rigid()
        before = matrix.copy()
        co.invert_rigid(matrix)
        co.invert_affine(matrix)
        co.compose(matrix, matrix)
        assert np.array_equal(matrix, before)


class TestCompose:
    def test_order_is_left_to_right(self, random_rigid: Callable[..., Array], rng) -> None:
        T_a_from_b, T_b_from_c = random_rigid(), random_rigid()
        point_c = rng.uniform(-1.0, 1.0, size=3)
        point_b = T_b_from_c[:3, :3] @ point_c + T_b_from_c[:3, 3]
        point_a = T_a_from_b[:3, :3] @ point_b + T_a_from_b[:3, 3]
        T_a_from_c = co.compose(T_a_from_b, T_b_from_c)
        assert np.allclose(co.apply_to_points(T_a_from_c, point_c), point_a, rtol=0, atol=1e-14)
        wrong_order = co.compose(T_b_from_c, T_a_from_b)
        assert np.linalg.norm(co.apply_to_points(wrong_order, point_c) - point_a) > 1e-3

    def test_matches_matrix_product(
        self, random_rigid: Callable[..., Array], oblique_image
    ) -> None:
        a, b, c = random_rigid(), random_rigid(), oblique_image.A_ras_m_from_voxel
        assert np.allclose(co.compose(a, b, c), a @ b @ c, rtol=0, atol=1e-15)
        assert co.compose(a, b, c)[3].tolist() == [0.0, 0.0, 0.0, 1.0]

    def test_single_factor_is_copied(self, random_rigid: Callable[..., Array]) -> None:
        matrix = random_rigid()
        result = co.compose(matrix)
        assert np.array_equal(result, matrix)
        assert result is not matrix

    def test_needs_at_least_one_matrix(self) -> None:
        with raises(ErrorCode.INVALID_INPUT, "at least one"):
            co.compose()

    def test_bad_factor_is_named_by_position(self, random_rigid: Callable[..., Array]) -> None:
        with raises(ErrorCode.INVALID_TRANSFORM, "matrices[1]", "shape (3, 3)"):
            co.compose(random_rigid(), np.eye(3), random_rigid())
        with raises(ErrorCode.INVALID_TRANSFORM, "matrices[2]", "bottom row"):
            co.compose(random_rigid(), random_rigid(), 1000.0 * random_rigid())


class TestApply:
    def test_single_point_and_batch(self, oblique_image) -> None:
        affine = oblique_image.A_ras_m_from_voxel
        single = co.apply_to_points(affine, oblique_image.landmark("deep").index_ijk)
        assert single.shape == (3,)
        assert np.allclose(single, oblique_image.landmark("deep").ras_m, rtol=0, atol=1e-15)
        batch = co.apply_to_points(affine, oblique_image.indices)
        assert batch.shape == (len(oblique_image.landmarks), 3)
        assert np.allclose(batch, oblique_image.ras_m, rtol=0, atol=1e-15)

    def test_empty_batch(self, random_rigid: Callable[..., Array]) -> None:
        assert co.apply_to_points(random_rigid(), np.empty((0, 3))).shape == (0, 3)

    @pytest.mark.parametrize("shape", [(2,), (4,), (5, 2), (5, 4), (2, 3, 1), ()])
    def test_wrong_point_shape(
        self, random_rigid: Callable[..., Array], shape: tuple[int, ...]
    ) -> None:
        with raises(ErrorCode.INVALID_INPUT, "points", "(3,) or (N, 3)"):
            co.apply_to_points(random_rigid(), np.zeros(shape))

    def test_non_finite_point(self, random_rigid: Callable[..., Array]) -> None:
        with raises(ErrorCode.NON_FINITE_VALUE, "points"):
            co.apply_to_points(random_rigid(), [0.0, np.nan, 0.0])

    def test_vectors_ignore_translation(self, exact_rotation: Array) -> None:
        matrix = rigid(exact_rotation, (5.0, -6.0, 7.0))
        # R @ (9, 18, -27) = (-27, -9, -18), derived by hand from the rational entries.
        assert np.allclose(co.apply_to_vectors(matrix, [9.0, 18.0, -27.0]), [-27.0, -9.0, -18.0])
        assert np.allclose(co.apply_to_points(matrix, [9.0, 18.0, -27.0]), [-22.0, -15.0, -11.0])

    def test_vectors_keep_their_length_under_a_rigid_transform(
        self, random_rigid: Callable[..., Array], rng
    ) -> None:
        vectors = rng.normal(size=(50, 3))
        mapped = co.apply_to_vectors(random_rigid(), vectors)
        assert np.allclose(
            np.linalg.norm(mapped, axis=1), np.linalg.norm(vectors, axis=1), rtol=0, atol=1e-14
        )

    def test_affine_maps_voxel_directions_with_spacing(self, oblique_image) -> None:
        step_k = co.apply_to_vectors(oblique_image.A_ras_m_from_voxel, [0.0, 0.0, 1.0])
        assert np.linalg.norm(step_k) == pytest.approx(0.0027, rel=1e-13)


class TestGate:
    """Coordinate algebra gate: errors below 1e-9 m in float64 on well-conditioned cases."""

    @pytest.mark.gate
    def test_forward_then_inverse_returns_the_point(
        self, random_rigid: Callable[..., Array], rng
    ) -> None:
        worst = 0.0
        for _ in range(200):
            transform = random_rigid(2.0)
            points = rng.uniform(-2.0, 2.0, size=(64, 3))
            there = co.apply_to_points(transform, points)
            back = co.apply_to_points(co.invert_rigid(transform), there)
            worst = max(worst, float(np.max(np.linalg.norm(back - points, axis=1))))
        assert worst < GATE_M

    @pytest.mark.gate
    def test_inverse_times_forward_is_identity(self, random_rigid: Callable[..., Array]) -> None:
        worst = 0.0
        for _ in range(200):
            transform = random_rigid(2.0)
            for product in (
                co.compose(co.invert_rigid(transform), transform),
                co.compose(transform, co.invert_rigid(transform)),
            ):
                worst = max(worst, float(np.max(np.abs(product - np.eye(4)))))
        assert worst < GATE_M

    @pytest.mark.gate
    def test_composition_equals_step_by_step_application(
        self, random_rigid: Callable[..., Array], oblique_image, rng
    ) -> None:
        worst = 0.0
        affine = oblique_image.A_ras_m_from_voxel
        for _ in range(100):
            chain = [random_rigid(1.5) for _ in range(4)]
            indices = rng.uniform(0.0, 128.0, size=(32, 3))
            stepwise = indices @ affine[:3, :3].T + affine[:3, 3]
            for transform in reversed(chain):
                stepwise = stepwise @ transform[:3, :3].T + transform[:3, 3]
            composed = co.apply_to_points(co.compose(*chain, affine), indices)
            worst = max(worst, float(np.max(np.linalg.norm(composed - stepwise, axis=1))))
        assert worst < GATE_M

    @pytest.mark.gate
    def test_chain_against_exact_rational_arithmetic(self) -> None:
        # Every number here is an exact fraction, so the reference has no rounding at all.
        ninth = Fraction(1, 9)
        rotation = [[1, -8, 4], [4, 4, 7], [-8, 1, 4]]
        affine = [  # RAS metres from voxel: spacing (0.9, 1.8, 2.7) mm, LPS to RAS, mm to m
            [Fraction(-1, 10000), Fraction(16, 10000), Fraction(-12, 10000), Fraction(865, 10000)],
            [
                Fraction(-4, 10000),
                Fraction(-8, 10000),
                Fraction(-21, 10000),
                Fraction(-11225, 100000),
            ],
            [Fraction(-8, 10000), Fraction(2, 10000), Fraction(12, 10000), Fraction(-4, 100)],
        ]
        T_phantom_from_image = [
            [ninth * v for v in row] + [t]
            for row, t in zip(
                rotation, [Fraction(3, 25), Fraction(-9, 200), Fraction(3, 10)], strict=True
            )
        ]
        transposed = [list(column) for column in zip(*rotation, strict=True)]
        T_base_from_phantom = [
            [ninth * v for v in row] + [t]
            for row, t in zip(
                transposed, [Fraction(9, 20), Fraction(1, 8), Fraction(21, 200)], strict=True
            )
        ]

        def as_float(rows: list[list[Fraction]]) -> Array:
            return np.vstack([np.array(rows, dtype=np.float64), [0.0, 0.0, 0.0, 1.0]])

        composed = co.compose(
            as_float(T_base_from_phantom), as_float(T_phantom_from_image), as_float(affine)
        )
        inverse = co.invert_affine(composed)
        worst_forward = worst_back = 0.0
        for index in ([10, 20, 30], [5, 0, 120], [5, 100, 20], [23, 127, 129], [0, 0, 0]):
            exact_index = [Fraction(v) for v in index]
            exact = _exact(
                T_base_from_phantom, _exact(T_phantom_from_image, _exact(affine, exact_index))
            )
            reference = np.array([float(v) for v in exact])
            forward = co.apply_to_points(composed, index)
            worst_forward = max(worst_forward, float(np.linalg.norm(forward - reference)))
            back = co.apply_to_points(inverse, reference)
            # One voxel index unit is at most 2.7 mm here, so scale the index error to metres.
            worst_back = max(worst_back, 0.0027 * float(np.linalg.norm(back - np.array(index))))
        assert worst_forward < GATE_M
        assert worst_back < GATE_M


# --------------------------------------------------------------------------------------
# Unit and axis conversions
# --------------------------------------------------------------------------------------


class TestRigidUnitConversion:
    def test_hand_example(self, exact_rotation: Array) -> None:
        T_mm = rigid(exact_rotation, (120.0, -45.0, 300.0))
        T_m = co.rigid_mm_to_m(T_mm)
        assert np.array_equal(T_m[:3, :3], exact_rotation)
        assert np.allclose(T_m[:3, 3], [0.12, -0.045, 0.3], rtol=0, atol=1e-16)
        assert T_m[3].tolist() == [0.0, 0.0, 0.0, 1.0]
        # The same physical point through both: (9, 18, -27) mm maps to (93, -54, 282) mm.
        assert np.allclose(co.apply_to_points(T_mm, [9.0, 18.0, -27.0]), [93.0, -54.0, 282.0])
        assert np.allclose(
            co.apply_to_points(T_m, [0.009, 0.018, -0.027]),
            [0.093, -0.054, 0.282],
            rtol=0,
            atol=1e-16,
        )

    def test_is_the_similarity_transform_not_a_scalar_multiply(
        self, random_rigid: Callable[..., Array]
    ) -> None:
        T_mm = random_rigid(400.0)
        similarity = co.S_MM_TO_M @ T_mm @ np.linalg.inv(co.S_MM_TO_M)
        converted = co.rigid_mm_to_m(T_mm)
        assert np.allclose(converted, similarity, rtol=0, atol=1e-15)
        scalar_multiply = 0.001 * T_mm
        assert not np.allclose(converted, scalar_multiply, rtol=0, atol=1e-6)
        assert converted[3, 3] == 1.0
        assert scalar_multiply[3, 3] == 0.001
        co.require_rigid(converted)
        with raises(ErrorCode.INVALID_TRANSFORM):
            co.require_rigid(scalar_multiply)

    def test_m_to_mm_is_the_inverse_similarity(self, random_rigid: Callable[..., Array]) -> None:
        T_m = random_rigid(0.4)
        similarity = co.S_M_TO_MM @ T_m @ np.linalg.inv(co.S_M_TO_MM)
        assert np.allclose(co.rigid_m_to_mm(T_m), similarity, rtol=0, atol=1e-12)
        assert np.allclose(co.rigid_mm_to_m(co.rigid_m_to_mm(T_m)), T_m, rtol=0, atol=1e-15)

    def test_refuses_a_voxel_affine(self, oblique_image) -> None:
        with raises(ErrorCode.INVALID_TRANSFORM, "not a rigid transform"):
            co.rigid_mm_to_m(oblique_image.A_lps_mm_from_voxel)

    def test_unit_conversion_commutes_with_point_conversion(
        self, random_rigid: Callable[..., Array], rng
    ) -> None:
        T_mm = random_rigid(300.0)
        points_mm = rng.uniform(-200.0, 200.0, size=(20, 3))
        via_mm = (points_mm @ T_mm[:3, :3].T + T_mm[:3, 3]) / 1000.0
        via_m = co.apply_to_points(co.rigid_mm_to_m(T_mm), points_mm / 1000.0)
        assert np.allclose(via_m, via_mm, rtol=0, atol=1e-15)


class TestRigidAxisConversion:
    def test_hand_example(self, exact_rotation: Array) -> None:
        T_lps = rigid(exact_rotation, (120.0, -45.0, 300.0))
        T_ras = co.rigid_lps_to_ras(T_lps)
        expected_rotation = np.array([[1.0, -8.0, -4.0], [4.0, 4.0, -7.0], [8.0, -1.0, 4.0]]) / 9.0
        assert np.array_equal(T_ras[:3, :3], expected_rotation)
        assert T_ras[:3, 3].tolist() == [-120.0, 45.0, 300.0]
        assert T_ras[3].tolist() == [0.0, 0.0, 0.0, 1.0]
        # The point (9, 18, -27) LPS maps to (93, -54, 282) LPS, which is (-93, 54, 282) RAS.
        assert np.allclose(co.apply_to_points(T_ras, [-9.0, -18.0, -27.0]), [-93.0, 54.0, 282.0])

    def test_is_the_conjugation(self, random_rigid: Callable[..., Array]) -> None:
        T_lps = random_rigid()
        conjugated = co.C_LPS_TO_RAS @ T_lps @ np.linalg.inv(co.C_LPS_TO_RAS)
        assert np.allclose(co.rigid_lps_to_ras(T_lps), conjugated, rtol=0, atol=1e-16)
        assert np.array_equal(co.rigid_ras_to_lps(co.rigid_lps_to_ras(T_lps)), T_lps)

    def test_result_stays_rigid_and_has_no_negative_zero(self) -> None:
        T_ras = co.rigid_lps_to_ras(rigid(np.eye(3), (0.0, 0.0, 0.5)))
        co.require_rigid(T_ras)
        assert not np.signbit(T_ras).any()

    def test_commutes_with_point_conversion(self, random_rigid: Callable[..., Array], rng) -> None:
        T_lps = random_rigid()
        points_lps = rng.uniform(-0.3, 0.3, size=(20, 3))
        mapped_lps = points_lps @ T_lps[:3, :3].T + T_lps[:3, 3]
        flip = np.array([-1.0, -1.0, 1.0])
        via_ras = co.apply_to_points(co.rigid_lps_to_ras(T_lps), points_lps * flip)
        assert np.allclose(via_ras, mapped_lps * flip, rtol=0, atol=1e-15)

    def test_combined_simpleitk_boundary(self, random_rigid: Callable[..., Array]) -> None:
        T_lps_mm = random_rigid(250.0)
        boundary = co.S_MM_TO_M @ co.C_LPS_TO_RAS
        expected = boundary @ T_lps_mm @ np.linalg.inv(boundary)
        assert np.allclose(co.rigid_lps_mm_to_ras_m(T_lps_mm), expected, rtol=0, atol=1e-15)
        assert np.allclose(
            co.rigid_ras_m_to_lps_mm(co.rigid_lps_mm_to_ras_m(T_lps_mm)),
            T_lps_mm,
            rtol=0,
            atol=1e-12,
        )

    def test_slicer_boundary(self, random_rigid: Callable[..., Array]) -> None:
        T_ras_mm = random_rigid(250.0)
        T_ras_m = co.rigid_ras_mm_to_ras_m(T_ras_mm)
        assert np.array_equal(T_ras_m[:3, :3], T_ras_mm[:3, :3])
        assert np.allclose(T_ras_m[:3, 3], T_ras_mm[:3, 3] / 1000.0, rtol=0, atol=1e-16)
        assert np.allclose(co.rigid_ras_m_to_ras_mm(T_ras_m), T_ras_mm, rtol=0, atol=1e-12)


class TestAffineConversion:
    def test_lps_mm_to_ras_m_matches_hand_derived_affine(self, oblique_image) -> None:
        converted = co.affine_lps_mm_to_ras_m(oblique_image.A_lps_mm_from_voxel)
        assert np.allclose(converted, oblique_image.A_ras_m_from_voxel, rtol=0, atol=1e-15)
        assert converted[3].tolist() == [0.0, 0.0, 0.0, 1.0]

    def test_formula(self, oblique_image) -> None:
        source = oblique_image.A_lps_mm_from_voxel
        assert np.array_equal(
            co.affine_lps_mm_to_ras_m(source), co.S_MM_TO_M @ co.C_LPS_TO_RAS @ source
        )

    def test_landmarks_land_where_the_analysis_says(self, oblique_image) -> None:
        converted = co.affine_lps_mm_to_ras_m(oblique_image.A_lps_mm_from_voxel)
        positions = co.apply_to_points(converted, oblique_image.indices)
        assert np.allclose(positions, oblique_image.ras_m, rtol=0, atol=1e-15)

    def test_left_right_flip_is_detected_by_the_landmarks(self, oblique_image) -> None:
        # Forgetting the LPS-to-RAS change puts the left marker on the right.
        forgot_axes = co.S_MM_TO_M @ oblique_image.A_lps_mm_from_voxel
        left = oblique_image.landmark("left_marker")
        wrong = co.apply_to_points(forgot_axes, left.index_ijk)
        right = co.apply_to_points(
            co.affine_lps_mm_to_ras_m(oblique_image.A_lps_mm_from_voxel), left.index_ijk
        )
        assert right[0] == pytest.approx(-0.058)  # negative R: the patient's left
        assert wrong[0] == pytest.approx(+0.058)
        assert np.linalg.norm(wrong - np.array(left.ras_m)) > 0.1

    def test_factor_1000_is_detected_by_the_landmarks(self, oblique_image) -> None:
        forgot_units = co.C_LPS_TO_RAS @ oblique_image.A_lps_mm_from_voxel
        positions = co.apply_to_points(forgot_units, oblique_image.indices)
        assert np.allclose(positions, 1000.0 * oblique_image.ras_m, rtol=1e-12)
        assert np.max(np.linalg.norm(positions - oblique_image.ras_m, axis=1)) > 100.0

    def test_ras_m_to_lps_mm_is_the_inverse(self, oblique_image) -> None:
        back = co.affine_ras_m_to_lps_mm(oblique_image.A_ras_m_from_voxel)
        assert np.allclose(back, oblique_image.A_lps_mm_from_voxel, rtol=0, atol=1e-12)
        assert np.array_equal(
            back, co.C_RAS_TO_LPS @ co.S_M_TO_MM @ oblique_image.A_ras_m_from_voxel
        )

    def test_ras_mm_and_ras_m(self, oblique_image) -> None:
        to_m = co.affine_ras_mm_to_ras_m(oblique_image.A_ras_mm_from_voxel)
        assert np.allclose(to_m, oblique_image.A_ras_m_from_voxel, rtol=0, atol=1e-15)
        to_mm = co.affine_ras_m_to_ras_mm(oblique_image.A_ras_m_from_voxel)
        assert np.allclose(to_mm, oblique_image.A_ras_mm_from_voxel, rtol=0, atol=1e-12)

    def test_spacing_survives_as_metres(self, oblique_image) -> None:
        report = co.rigidity_report(co.affine_lps_mm_to_ras_m(oblique_image.A_lps_mm_from_voxel))
        assert report.scale_factors == pytest.approx((0.0009, 0.0018, 0.0027), rel=1e-13)
        assert report.shear < 1e-14
        assert not report.is_reflection

    def test_refuses_a_singular_affine(self) -> None:
        with raises(ErrorCode.INVALID_TRANSFORM, "not invertible"):
            co.affine_lps_mm_to_ras_m(np.diag([1.0, 1.0, 0.0, 1.0]))


class TestPointConversion:
    def test_units(self) -> None:
        assert np.allclose(
            co.points_mm_to_m([93.0, -54.0, 282.0]), [0.093, -0.054, 0.282], rtol=0, atol=1e-15
        )
        assert np.allclose(co.points_m_to_mm([[0.093, -0.054, 0.282]]), [[93.0, -54.0, 282.0]])
        assert co.points_m_to_mm(np.zeros((4, 3))).shape == (4, 3)

    def test_axes(self, oblique_image) -> None:
        ras_mm = co.points_lps_to_ras(oblique_image.lps_mm)
        assert np.array_equal(ras_mm, oblique_image.lps_mm * [-1.0, -1.0, 1.0])
        assert np.array_equal(co.points_ras_to_lps(ras_mm), oblique_image.lps_mm)
        assert not np.signbit(co.points_lps_to_ras([0.0, 0.0, 1.0])).any()

    def test_landmarks_through_point_conversions(self, oblique_image) -> None:
        ras_m = co.points_mm_to_m(co.points_lps_to_ras(oblique_image.lps_mm))
        assert np.allclose(ras_m, oblique_image.ras_m, rtol=0, atol=1e-16)

    def test_shape_and_finiteness_are_checked(self) -> None:
        with raises(ErrorCode.INVALID_INPUT, "(3,) or (N, 3)"):
            co.points_mm_to_m([1.0, 2.0])
        with raises(ErrorCode.NON_FINITE_VALUE):
            co.points_lps_to_ras([1.0, np.inf, 0.0])


# --------------------------------------------------------------------------------------
# Rigid helpers
# --------------------------------------------------------------------------------------


class TestRotationConstructors:
    def test_axis_angle_hand_example(self, exact_rotation: Array) -> None:
        # A quarter turn about (-1, 2, 2) / 3 is a a^T + [a]x, which is the rational matrix.
        rotation = co.rotation_from_axis_angle([-1.0, 2.0, 2.0], math.pi / 2)
        assert np.allclose(rotation, exact_rotation, rtol=0, atol=1e-15)

    def test_axis_angle_right_hand_rule(self) -> None:
        quarter_about_z = co.rotation_from_axis_angle([0.0, 0.0, 7.0], math.pi / 2)
        assert np.allclose(quarter_about_z @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], rtol=0, atol=1e-15)

    def test_axis_angle_matches_scipy(self, rng) -> None:
        for _ in range(50):
            rotvec = rng.normal(size=3)
            angle = float(np.linalg.norm(rotvec))
            expected = Rotation.from_rotvec(rotvec).as_matrix()
            assert np.allclose(
                co.rotation_from_axis_angle(rotvec, angle), expected, rtol=0, atol=1e-14
            )

    def test_axis_angle_refuses_bad_input(self) -> None:
        with raises(ErrorCode.INVALID_INPUT, "zero length"):
            co.rotation_from_axis_angle([0.0, 0.0, 0.0], 1.0)
        with raises(ErrorCode.NON_FINITE_VALUE):
            co.rotation_from_axis_angle([1.0, 0.0, 0.0], math.nan)
        with raises(ErrorCode.INVALID_INPUT, "three components"):
            co.rotation_from_axis_angle([1.0, 0.0], 1.0)
        with raises(ErrorCode.INVALID_INPUT, "single angle"):
            co.rotation_from_axis_angle([1.0, 0.0, 0.0], [0.1, 0.2])  # type: ignore[arg-type]

    def test_euler_hand_examples(self) -> None:
        roll = co.rotation_from_euler_xyz(math.pi / 2, 0.0, 0.0)
        assert np.allclose(roll @ [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], rtol=0, atol=1e-15)
        # Roll a quarter turn, then yaw a quarter turn about the fixed z axis: y -> z -> z.
        both = co.rotation_from_euler_xyz(math.pi / 2, 0.0, math.pi / 2)
        assert np.allclose(both @ [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], rtol=0, atol=1e-15)
        assert np.allclose(both @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], rtol=0, atol=1e-15)

    def test_euler_matches_scipy_fixed_axis_convention(self, rng) -> None:
        for _ in range(50):
            angles = rng.uniform(-math.pi, math.pi, size=3)
            expected = Rotation.from_euler("xyz", angles).as_matrix()
            assert np.allclose(co.rotation_from_euler_xyz(*angles), expected, rtol=0, atol=1e-14)

    def test_make_rigid(self, exact_rotation: Array) -> None:
        matrix = co.make_rigid(exact_rotation, [0.12, -0.045, 0.3])
        assert np.array_equal(matrix, rigid(exact_rotation, (0.12, -0.045, 0.3)))
        with raises(ErrorCode.INVALID_TRANSFORM, "scale"):
            co.make_rigid(2.0 * exact_rotation, [0.0, 0.0, 0.0])
        with raises(ErrorCode.INVALID_INPUT, "three components"):
            co.make_rigid(exact_rotation, [0.0, 0.0, 0.0, 1.0])
        with raises(ErrorCode.NON_FINITE_VALUE):
            co.make_rigid(exact_rotation, [0.0, np.nan, 0.0])


class TestRotationAngle:
    def test_known_angles(self, exact_rotation: Array) -> None:
        assert co.rotation_angle_rad(np.eye(3)) == 0.0
        assert co.rotation_angle_rad(exact_rotation) == pytest.approx(math.pi / 2, abs=1e-15)
        assert co.rotation_angle_rad(np.diag([-1.0, -1.0, 1.0])) == pytest.approx(
            math.pi, abs=1e-15
        )

    @pytest.mark.parametrize("angle", [1e-10, 1e-6, 0.3, 1.0, 3.0, math.pi - 1e-6])
    def test_accuracy_at_small_and_large_angles(self, angle: float) -> None:
        rotation = Rotation.from_rotvec(angle * np.array([2.0, -1.0, 2.0]) / 3.0).as_matrix()
        assert co.rotation_angle_rad(rotation) == pytest.approx(angle, abs=1e-14, rel=1e-9)

    def test_refuses_a_non_rotation(self) -> None:
        with raises(ErrorCode.INVALID_TRANSFORM, "scale"):
            co.rotation_angle_rad(2.0 * np.eye(3))


class TestTransformDelta:
    def test_translation_and_rotation_are_reported_separately(
        self, random_rigid: Callable[..., Array]
    ) -> None:
        T_a = random_rigid()
        moved = T_a.copy()
        moved[:3, 3] += [0.003, 0.004, 0.012]  # a 3-4-12-13 box: 13 mm
        moved[:3, :3] = T_a[:3, :3] @ Rotation.from_rotvec([0.0, 0.02, 0.0]).as_matrix()
        translation_m, rotation_rad = co.transform_delta(T_a, moved)
        assert translation_m == pytest.approx(0.013, abs=1e-14)
        assert rotation_rad == pytest.approx(0.02, abs=1e-14)

    def test_identical_transforms(self, random_rigid: Callable[..., Array]) -> None:
        T = random_rigid()
        assert co.transform_delta(T, T) == (0.0, pytest.approx(0.0, abs=1e-14))

    def test_is_symmetric(self, random_rigid: Callable[..., Array]) -> None:
        T_a, T_b = random_rigid(), random_rigid()
        forward, backward = co.transform_delta(T_a, T_b), co.transform_delta(T_b, T_a)
        assert forward[0] == pytest.approx(backward[0], abs=1e-15)
        assert forward[1] == pytest.approx(backward[1], abs=1e-14)

    def test_rotation_matches_scipy_relative_rotation(
        self, random_rigid: Callable[..., Array]
    ) -> None:
        T_a, T_b = random_rigid(), random_rigid()
        relative = Rotation.from_matrix(T_a[:3, :3]).inv() * Rotation.from_matrix(T_b[:3, :3])
        assert co.transform_delta(T_a, T_b)[1] == pytest.approx(relative.magnitude(), abs=1e-13)

    @pytest.mark.parametrize(
        ("shift_m", "turn_deg", "exceeds"),
        [(0.0019, 0.0, False), (0.0021, 0.0, True), (0.0, 0.99, False), (0.0, 1.01, True)],
    )
    def test_supports_the_plan_invalidation_rule(
        self, random_rigid: Callable[..., Array], shift_m: float, turn_deg: float, exceeds: bool
    ) -> None:
        planned = random_rigid()
        now = planned.copy()
        now[:3, 3] += [shift_m, 0.0, 0.0]
        now[:3, :3] = planned[:3, :3] @ Rotation.from_euler("z", turn_deg, degrees=True).as_matrix()
        translation_m, rotation_rad = co.transform_delta(planned, now)
        assert (translation_m > 0.002 or rotation_rad > math.radians(1.0)) is exceeds

    def test_refuses_non_rigid_input(
        self, random_rigid: Callable[..., Array], oblique_image
    ) -> None:
        with raises(ErrorCode.INVALID_TRANSFORM, "T_b"):
            co.transform_delta(random_rigid(), oblique_image.A_ras_m_from_voxel)


class TestOrthonormalize:
    def test_repairs_numerical_drift(self, exact_rotation: Array, rng) -> None:
        drifted = exact_rotation + rng.normal(scale=1e-7, size=(3, 3))
        repaired = co.orthonormalize_rotation(drifted)
        # The last digits depend on the processor's linear algebra routines: 1.6e-15 was seen.
        assert co.rigidity_report(repaired).orthogonality_error < 1e-14
        assert np.linalg.det(repaired) == pytest.approx(1.0, abs=1e-14)
        assert np.max(np.abs(repaired - exact_rotation)) < 1e-6

    def test_leaves_a_rotation_unchanged(self, exact_rotation: Array) -> None:
        assert np.allclose(
            co.orthonormalize_rotation(exact_rotation), exact_rotation, rtol=0, atol=1e-15
        )

    def test_is_the_nearest_rotation(self, exact_rotation: Array, rng) -> None:
        drifted = exact_rotation + rng.normal(scale=1e-6, size=(3, 3))
        repaired = co.orthonormalize_rotation(drifted)
        for _ in range(20):
            nudge = Rotation.from_rotvec(rng.normal(scale=1e-6, size=3)).as_matrix()
            assert np.linalg.norm(repaired - drifted) <= np.linalg.norm(nudge @ repaired - drifted)

    @pytest.mark.parametrize("scale", [1.001, 0.999, 1000.0, 0.001])
    def test_never_hides_a_scale_error(self, exact_rotation: Array, scale: float) -> None:
        with raises(ErrorCode.INVALID_TRANSFORM, "too far from a rotation", "scale factors"):
            co.orthonormalize_rotation(scale * exact_rotation)

    def test_never_hides_a_reflection_or_shear(self, exact_rotation: Array) -> None:
        with raises(ErrorCode.INVALID_TRANSFORM, "determinant -1"):
            co.orthonormalize_rotation(exact_rotation @ np.diag([1.0, 1.0, -1.0]))
        shear = np.array([[1.0, 0.01, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        with raises(ErrorCode.INVALID_TRANSFORM, "too far from a rotation"):
            co.orthonormalize_rotation(exact_rotation @ shear)

    def test_shape_is_checked(self) -> None:
        with raises(ErrorCode.INVALID_TRANSFORM, "3x3"):
            co.orthonormalize_rotation(np.eye(4))


class TestQuaternion:
    def test_hand_example(self) -> None:
        half = math.sqrt(0.5)
        quarter_about_z = co.rotation_from_quaternion_xyzw([0.0, 0.0, half, half])
        assert np.allclose(quarter_about_z @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], rtol=0, atol=1e-15)
        assert np.allclose(
            co.quaternion_xyzw_from_rotation(quarter_about_z),
            [0.0, 0.0, half, half],
            rtol=0,
            atol=1e-15,
        )

    def test_matches_scipy_in_both_directions(self, rng) -> None:
        rotations = Rotation.random(200, random_state=rng)
        for index in range(len(rotations)):
            rotation = rotations[index]
            matrix = rotation.as_matrix()
            quaternion = co.quaternion_xyzw_from_rotation(matrix)
            expected = rotation.as_quat()  # SciPy also uses (x, y, z, w)
            expected = expected if expected[3] >= 0 else -expected
            assert quaternion[3] >= 0.0
            assert np.allclose(quaternion, expected, rtol=0, atol=1e-14)
            assert np.allclose(
                co.rotation_from_quaternion_xyzw(quaternion), matrix, rtol=0, atol=1e-14
            )

    @pytest.mark.parametrize(
        "axis", [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 2.0, -2.0]]
    )
    def test_half_turns_are_stable(self, axis: list[float]) -> None:
        matrix = Rotation.from_rotvec(math.pi * np.array(axis) / np.linalg.norm(axis)).as_matrix()
        quaternion = co.quaternion_xyzw_from_rotation(matrix)
        assert np.linalg.norm(quaternion) == pytest.approx(1.0, abs=1e-15)
        assert np.allclose(co.rotation_from_quaternion_xyzw(quaternion), matrix, rtol=0, atol=1e-14)

    def test_bad_quaternions(self) -> None:
        with raises(ErrorCode.INVALID_TRANSFORM, "norm 2"):
            co.rotation_from_quaternion_xyzw([0.0, 0.0, 0.0, 2.0])
        with raises(ErrorCode.INVALID_TRANSFORM, "norm 0"):
            co.rotation_from_quaternion_xyzw([0.0, 0.0, 0.0, 0.0])
        with raises(ErrorCode.INVALID_INPUT, "four components"):
            co.rotation_from_quaternion_xyzw([0.0, 0.0, 1.0])
        with raises(ErrorCode.NON_FINITE_VALUE):
            co.rotation_from_quaternion_xyzw([0.0, np.nan, 0.0, 1.0])

    def test_single_precision_quaternion_is_normalised(self) -> None:
        quaternion = np.array([0.1, -0.7, 0.2, 0.68], dtype=np.float64)
        quaternion = (quaternion / np.linalg.norm(quaternion)).astype(np.float32)
        co.require_rotation(co.rotation_from_quaternion_xyzw(quaternion))


# --------------------------------------------------------------------------------------
# Array index order
# --------------------------------------------------------------------------------------


class TestIndexOrder:
    def test_values_move_with_their_indices(self) -> None:
        data_ijk = np.arange(3 * 4 * 5, dtype=np.int16).reshape(3, 4, 5)
        data_kji = co.ijk_to_kji_array(data_ijk)
        assert data_kji.shape == (5, 4, 3)
        assert data_kji.dtype == np.int16
        assert data_kji.flags.c_contiguous
        for i, j, k in [(0, 0, 0), (2, 3, 4), (1, 0, 3), (2, 1, 0)]:
            assert data_kji[k, j, i] == data_ijk[i, j, k]

    def test_round_trip_and_copy(self) -> None:
        data_ijk = np.arange(2 * 3 * 7, dtype=np.float32).reshape(2, 3, 7)
        data_kji = co.ijk_to_kji_array(data_ijk)
        back = co.kji_to_ijk_array(data_kji)
        assert np.array_equal(back, data_ijk)
        assert back.dtype == np.float32
        data_kji[0, 0, 0] = -1.0
        assert data_ijk[0, 0, 0] == 0.0

    def test_affine_takes_ijk_order(self, oblique_image) -> None:
        affine = oblique_image.A_ras_m_from_voxel
        deep = oblique_image.landmark("deep")
        i, j, k = deep.index_ijk
        from_kji = co.apply_to_points(affine @ co.P_IJK_FROM_KJI, [k, j, i])
        assert np.allclose(from_kji, deep.ras_m, rtol=0, atol=1e-15)
        # Feeding a KJI index straight into the affine is the mistake this guards against.
        assert np.linalg.norm(co.apply_to_points(affine, [k, j, i]) - np.array(deep.ras_m)) > 0.01

    @pytest.mark.parametrize("shape", [(4, 5), (2, 3, 4, 5), (7,)])
    def test_only_three_dimensional_arrays(self, shape: tuple[int, ...]) -> None:
        with raises(ErrorCode.INVALID_INPUT, "exactly three"):
            co.ijk_to_kji_array(np.zeros(shape))
        with raises(ErrorCode.INVALID_INPUT, "data_kji"):
            co.kji_to_ijk_array(np.zeros(shape))


# --------------------------------------------------------------------------------------
# Properties
# --------------------------------------------------------------------------------------


class TestProperties:
    @given(transform=rigid_transforms(), point=triples_m)
    @settings(max_examples=200)
    def test_forward_inverse_round_trip(
        self, transform: Array, point: tuple[float, float, float]
    ) -> None:
        there = co.apply_to_points(transform, point)
        back = co.apply_to_points(co.invert_rigid(transform), there)
        assert np.linalg.norm(back - np.array(point)) < GATE_M

    @given(a=rigid_transforms(), b=rigid_transforms(), c=rigid_transforms())
    @settings(max_examples=200)
    def test_inverse_of_a_product_is_the_reversed_product_of_inverses(
        self, a: Array, b: Array, c: Array
    ) -> None:
        left = co.invert_rigid(co.compose(a, b, c))
        right = co.compose(co.invert_rigid(c), co.invert_rigid(b), co.invert_rigid(a))
        assert np.max(np.abs(left - right)) < GATE_M

    @given(transform=rigid_transforms())
    @settings(max_examples=200)
    def test_conversions_round_trip_and_stay_rigid(self, transform: Array) -> None:
        assert np.max(np.abs(co.rigid_mm_to_m(co.rigid_m_to_mm(transform)) - transform)) < 1e-12
        assert np.array_equal(co.rigid_ras_to_lps(co.rigid_lps_to_ras(transform)), transform)
        for converted in (
            co.rigid_m_to_mm(transform),
            co.rigid_lps_to_ras(transform),
            co.rigid_ras_m_to_lps_mm(transform),
            co.invert_rigid(transform),
        ):
            co.require_rigid(converted)
            assert converted[3].tolist() == [0.0, 0.0, 0.0, 1.0]

    @given(rotvec=rotation_vectors)
    @settings(max_examples=200)
    def test_quaternion_round_trip(self, rotvec: tuple[float, float, float]) -> None:
        matrix = Rotation.from_rotvec(rotvec).as_matrix()
        again = co.rotation_from_quaternion_xyzw(co.quaternion_xyzw_from_rotation(matrix))
        assert np.max(np.abs(again - matrix)) < 1e-13

    @given(transform=rigid_transforms(), other=rigid_transforms())
    @settings(max_examples=100)
    def test_delta_is_zero_only_for_equal_transforms(self, transform: Array, other: Array) -> None:
        translation_m, rotation_rad = co.transform_delta(transform, other)
        assert translation_m == pytest.approx(
            np.linalg.norm(transform[:3, 3] - other[:3, 3]), abs=1e-12
        )
        assert 0.0 <= rotation_rad <= math.pi
        assert co.transform_delta(transform, transform)[0] == 0.0
