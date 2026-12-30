"""The adapter's rigid-transform helpers, against SciPy as the independent answer."""

from __future__ import annotations

from types import ModuleType

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

# Rotation vectors (radians) that send the quaternion conversion down each of its branches:
# positive trace, then x, y and z as the largest diagonal element.
ROTATION_VECTORS = {
    "small oblique": (0.31, -0.52, 0.77),
    "about x, past 120 deg": (2.9, 0.2, -0.3),
    "about y, past 120 deg": (0.25, -2.8, 0.4),
    "about z, past 120 deg": (-0.3, 0.35, 3.0),
    "half turn about an oblique axis": tuple(np.pi * np.array([2.0, -3.0, 6.0]) / 7.0),
    "identity": (0.0, 0.0, 0.0),
}


def rigid(rotation_vector: tuple[float, ...], xyz: tuple[float, float, float]) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_rotvec(rotation_vector).as_matrix()
    matrix[:3, 3] = xyz
    return matrix


def same_rotation(quaternion_a: object, quaternion_b: object) -> bool:
    """q and -q are the same rotation."""
    a, b = np.asarray(quaternion_a), np.asarray(quaternion_b)
    return bool(np.allclose(a, b, atol=1e-12) or np.allclose(a, -b, atol=1e-12))


@pytest.mark.parametrize("name", list(ROTATION_VECTORS))
def test_quaternion_from_matrix(transforms: ModuleType, name: str) -> None:
    matrix = rigid(ROTATION_VECTORS[name], (0.4, -0.1, 0.3))
    quaternion = transforms.quaternion_from_matrix(matrix.tolist())
    assert np.linalg.norm(quaternion) == pytest.approx(1.0, abs=1e-15)
    assert same_rotation(quaternion, Rotation.from_matrix(matrix[:3, :3]).as_quat())


@pytest.mark.parametrize("name", list(ROTATION_VECTORS))
def test_matrix_from_pose_round_trip(transforms: ModuleType, name: str) -> None:
    matrix = rigid(ROTATION_VECTORS[name], (0.412, -0.137, 0.268))
    quaternion = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    rebuilt = transforms.matrix_from_pose((0.412, -0.137, 0.268), 3.0 * quaternion)
    np.testing.assert_allclose(rebuilt, matrix, atol=1e-12)
    transforms.check_rigid(rebuilt)


def test_zero_quaternion_is_not_a_rotation(transforms: ModuleType) -> None:
    with pytest.raises(ValueError, match="zero quaternion"):
        transforms.matrix_from_pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0))


def test_matrix_from_xyz_rpy_is_fixed_axis_roll_pitch_yaw(transforms: ModuleType) -> None:
    rpy = (0.4, -1.1, 2.3)
    matrix = np.array(transforms.matrix_from_xyz_rpy((0.05, -0.02, 0.12), rpy))
    expected = Rotation.from_euler("xyz", rpy).as_matrix()
    np.testing.assert_allclose(matrix[:3, :3], expected, atol=1e-12)
    np.testing.assert_array_equal(matrix[:, 3], [0.05, -0.02, 0.12, 1.0])
    np.testing.assert_array_equal(matrix[3], [0.0, 0.0, 0.0, 1.0])
    # Roll first, about the fixed x axis: a point on y goes to z.
    quarter_roll = np.array(transforms.matrix_from_xyz_rpy((0, 0, 0), (np.pi / 2, 0, 0)))
    np.testing.assert_allclose(quarter_roll[:3, :3] @ [0, 1, 0], [0, 0, 1], atol=1e-15)


def test_check_rigid(transforms: ModuleType) -> None:
    good = rigid(ROTATION_VECTORS["small oblique"], (0.4, -0.1, 0.3))
    transforms.check_rigid(good.tolist())
    transforms.check_rigid(transforms.identity())
    cases = {
        "scale of one part in a thousand": (np.diag([1.001, 1.001, 1.001, 1.0]), "orthonormal"),
        "millimetre scale": (np.diag([1000.0, 1000.0, 1000.0, 1.0]), "orthonormal"),
        "shear": (
            np.array([[1, 0.01, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]]),
            "orthonormal",
        ),
        "reflection": (np.diag([1.0, -1.0, 1.0, 1.0]), "determinant -1; reflections"),
    }
    for label, (factor, fragment) in cases.items():
        with pytest.raises(transforms.NotRigidError, match=fragment):
            transforms.check_rigid((good @ factor).tolist())
        assert label
    for row in ([0.0, 0.0, 0.0, 0.5], [1e-6, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0 + 1e-9]):
        bad = good.copy()
        bad[3] = row
        with pytest.raises(transforms.NotRigidError, match="last row"):
            transforms.check_rigid(bad.tolist())


def test_rigid_tolerance_is_the_documented_one(transforms: ModuleType) -> None:
    """1e-6 on R^T R and on the determinant; a uniform scale s changes them by 2s and 3s."""
    assert transforms.RIGID_TOLERANCE == 1.0e-6
    good = rigid(ROTATION_VECTORS["small oblique"], (0.0, 0.0, 0.0))
    for excess, fragment in (
        (3.0e-7, None),
        (4.0e-7, "differs from 1 by 1.2e-06"),
        (6.0e-7, "R\\^T R"),
    ):
        scaled = good.copy()
        scaled[:3, :3] *= 1.0 + excess
        if fragment is None:
            transforms.check_rigid(scaled.tolist())
            continue
        with pytest.raises(transforms.NotRigidError, match=fragment):
            transforms.check_rigid(scaled.tolist())


def test_transform_json(transforms: ModuleType) -> None:
    matrix = rigid(ROTATION_VECTORS["small oblique"], (1, 2, 3))
    document = transforms.transform_json("base_link", "pointer_tip", matrix)
    assert document == {
        "parent_frame": "base_link",
        "child_frame": "pointer_tip",
        "convention": "column_vector_T_parent_from_child",
        "translation_unit": "m",
        "matrix": matrix.tolist(),
    }
    assert all(type(value) is float for row in document["matrix"] for value in row)
