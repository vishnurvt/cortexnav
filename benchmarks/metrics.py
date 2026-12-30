"""Error measures of the benchmarks, written with NumPy alone.

Nothing here imports the packages under test: a mistake in their geometry code cannot be
repeated here by sharing it. Lengths are metres and angles radians. A transform
``T_a_from_b`` is a 4x4 matrix that maps a column vector in frame B into frame A.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Extended = NDArray[np.longdouble]

__all__ = [
    "apply",
    "apply_extended",
    "axis_angle_matrix",
    "compose_extended",
    "distances",
    "invert_extended",
    "median",
    "rigid",
    "rms",
    "rodrigues_extended",
    "rotation_angle",
    "rotation_difference",
]


def rodrigues_extended(axis: Sequence[float], angle_rad: float) -> Extended:
    """Rotation by ``angle_rad`` about ``axis`` (right-hand rule), in extended precision.

    Rodrigues' formula ``R = I + sin(a) K + (1 - cos(a)) K^2`` with ``K`` the cross-product
    matrix of the unit axis. The axis need not be normalised.
    """
    a = np.asarray(axis, dtype=np.longdouble)
    x, y, z = a / np.sqrt(np.sum(a * a))
    zero = np.longdouble(0.0)
    K = np.array([[zero, -z, y], [z, zero, -x], [-y, x, zero]], dtype=np.longdouble)
    angle = np.longdouble(angle_rad)
    identity = np.eye(3, dtype=np.longdouble)
    result: Extended = identity + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    return result


def axis_angle_matrix(axis: Sequence[float], angle_rad: float) -> Array:
    """Rotation by ``angle_rad`` about ``axis`` as a float64 3x3 matrix."""
    return np.asarray(rodrigues_extended(axis, angle_rad), dtype=np.float64)


def rigid(rotation: NDArray[Any], translation_m: Sequence[float] | NDArray[Any]) -> Array:
    """The 4x4 rigid transform with the given rotation and translation (metres)."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(rotation, dtype=np.float64)
    T[:3, 3] = np.asarray(translation_m, dtype=np.float64)
    return T


def apply(T_a_from_b: NDArray[Any], points_b: NDArray[Any]) -> Array:
    """Map ``(N, 3)`` points from frame B to frame A: ``p_A = R p_B + t``."""
    T = np.asarray(T_a_from_b, dtype=np.float64)
    points = np.asarray(points_b, dtype=np.float64).reshape(-1, 3)
    result: Array = points @ T[:3, :3].T + T[:3, 3]
    return result


def apply_extended(T_a_from_b: NDArray[Any], points_b: NDArray[Any]) -> Extended:
    """As :func:`apply`, with every operation in extended precision."""
    T = np.asarray(T_a_from_b, dtype=np.longdouble)
    points = np.asarray(points_b, dtype=np.longdouble).reshape(-1, 3)
    result: Extended = points @ T[:3, :3].T + T[:3, 3]
    return result


def invert_extended(T_a_from_b: NDArray[Any]) -> Extended:
    """Inverse of a rigid transform in extended precision: ``[R^T, -R^T t]``."""
    T = np.asarray(T_a_from_b, dtype=np.longdouble)
    result = np.eye(4, dtype=np.longdouble)
    result[:3, :3] = T[:3, :3].T
    result[:3, 3] = -(T[:3, :3].T @ T[:3, 3])
    return result


def compose_extended(*matrices: NDArray[Any]) -> Extended:
    """Product of 4x4 matrices, left to right, in extended precision."""
    result = np.eye(4, dtype=np.longdouble)
    for matrix in matrices:
        result = result @ np.asarray(matrix, dtype=np.longdouble)
    return result


def distances(points_a: NDArray[Any], points_b: NDArray[Any]) -> Array:
    """Euclidean distance between matching rows of two ``(N, 3)`` arrays, in their unit."""
    difference = np.asarray(points_a, dtype=np.longdouble) - np.asarray(
        points_b, dtype=np.longdouble
    )
    result: Array = np.asarray(
        np.sqrt(np.sum(difference * difference, axis=-1)), dtype=np.float64
    ).reshape(-1)
    return result


def rms(values: NDArray[Any] | Sequence[float]) -> float:
    """Root mean square of the values."""
    array = np.asarray(values, dtype=np.float64)
    return float(np.sqrt(np.mean(array * array)))


def median(values: NDArray[Any] | Sequence[float]) -> float:
    """Median of the values."""
    return float(np.median(np.asarray(values, dtype=np.float64)))


def rotation_angle(rotation: NDArray[Any]) -> float:
    """Angle in radians, from 0 to pi, of a 3x3 rotation matrix.

    Uses both the antisymmetric part (sine) and the trace (cosine), which stays accurate
    for small angles where the trace alone loses digits.
    """
    R = np.asarray(rotation, dtype=np.float64)
    sine = 0.5 * math.sqrt(
        (R[2, 1] - R[1, 2]) ** 2 + (R[0, 2] - R[2, 0]) ** 2 + (R[1, 0] - R[0, 1]) ** 2
    )
    cosine = 0.5 * (float(np.trace(R)) - 1.0)
    return math.atan2(sine, cosine)


def rotation_difference(T_a: NDArray[Any], T_b: NDArray[Any]) -> float:
    """Angle in radians between the rotations of two 4x4 transforms."""
    A = np.asarray(T_a, dtype=np.float64)[:3, :3]
    B = np.asarray(T_b, dtype=np.float64)[:3, :3]
    return rotation_angle(A.T @ B)
