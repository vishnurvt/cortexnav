# Copyright 2026 CortexNav contributors
# SPDX-License-Identifier: Apache-2.0
"""Rigid transforms at the HTTP boundary of the robot bridge.

A transform is serialised as ``T_<parent>_from_<child>``: a 4x4 matrix given as four rows
(row-major), acting on column vectors, that maps a point expressed in the child frame into
the parent frame. Translations are in metres.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

CONVENTION = "column_vector_T_parent_from_child"
TRANSLATION_UNIT = "m"

#: Largest accepted deviation of R^T R from the identity and of det(R) from one.
RIGID_TOLERANCE = 1.0e-6

Matrix4 = list[list[float]]
Quaternion = tuple[float, float, float, float]


class NotRigidError(ValueError):
    """The matrix is not a proper rigid transform."""


def identity() -> Matrix4:
    """The 4x4 identity."""
    return [[1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]


def check_rigid(matrix: Sequence[Sequence[float]]) -> None:
    """Raise :class:`NotRigidError` unless ``matrix`` is a 4x4 rigid transform.

    The rotation block must be orthonormal with determinant +1 (no scale, shear or
    reflection) and the last row must be ``[0, 0, 0, 1]``.
    """
    last = matrix[3]
    if any(abs(last[c]) > 1.0e-12 for c in range(3)) or abs(last[3] - 1.0) > 1.0e-12:
        raise NotRigidError("the last row must be [0, 0, 0, 1]")
    r = [[float(matrix[i][j]) for j in range(3)] for i in range(3)]
    worst = 0.0
    for i in range(3):
        for j in range(3):
            dot = sum(r[k][i] * r[k][j] for k in range(3))
            worst = max(worst, abs(dot - (1.0 if i == j else 0.0)))
    if worst > RIGID_TOLERANCE:
        raise NotRigidError(
            "the rotation block is not orthonormal (largest deviation of R^T R from identity "
            f"{worst:.3g}); scale and shear are not allowed"
        )
    det = (
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    )
    if det < 0.0:
        raise NotRigidError(
            f"the rotation block has determinant {det:.6g}; reflections are not allowed"
        )
    if abs(det - 1.0) > RIGID_TOLERANCE:
        raise NotRigidError(
            f"the determinant of the rotation block differs from 1 by {det - 1.0:.3g}; "
            "scale is not allowed"
        )


def quaternion_from_matrix(matrix: Sequence[Sequence[float]]) -> Quaternion:
    """Unit quaternion (x, y, z, w) of the rotation block of a rigid transform."""
    m = matrix
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2][1] - m[1][2]) / s
        y = (m[0][2] - m[2][0]) / s
        z = (m[1][0] - m[0][1]) / s
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        w = (m[2][1] - m[1][2]) / s
        x = 0.25 * s
        y = (m[0][1] + m[1][0]) / s
        z = (m[0][2] + m[2][0]) / s
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        w = (m[0][2] - m[2][0]) / s
        x = (m[0][1] + m[1][0]) / s
        y = 0.25 * s
        z = (m[1][2] + m[2][1]) / s
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
        w = (m[1][0] - m[0][1]) / s
        x = (m[0][2] + m[2][0]) / s
        y = (m[1][2] + m[2][1]) / s
        z = 0.25 * s
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    return (x / norm, y / norm, z / norm, w / norm)


def matrix_from_pose(position: Sequence[float], quaternion_xyzw: Sequence[float]) -> Matrix4:
    """4x4 transform from a translation in metres and a quaternion (x, y, z, w)."""
    x, y, z, w = (float(v) for v in quaternion_xyzw)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm == 0.0:
        raise ValueError("a zero quaternion is not a rotation")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    px, py, pz = (float(v) for v in position)
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w), px],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w), py],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y), pz],
        [0.0, 0.0, 0.0, 1.0],
    ]


def matrix_from_xyz_rpy(xyz: Sequence[float], rpy: Sequence[float]) -> Matrix4:
    """4x4 transform from a URDF origin: translation in metres, fixed-axis roll, pitch, yaw."""
    roll, pitch, yaw = (float(v) for v in rpy)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, float(xyz[0])],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, float(xyz[1])],
        [-sp, cp * sr, cp * cr, float(xyz[2])],
        [0.0, 0.0, 0.0, 1.0],
    ]


def transform_json(
    parent_frame: str, child_frame: str, matrix: Sequence[Sequence[float]]
) -> dict[str, Any]:
    """Serialise ``T_<parent_frame>_from_<child_frame>``."""
    return {
        "parent_frame": parent_frame,
        "child_frame": child_frame,
        "convention": CONVENTION,
        "translation_unit": TRANSLATION_UNIT,
        "matrix": [[float(v) for v in row] for row in matrix],
    }
