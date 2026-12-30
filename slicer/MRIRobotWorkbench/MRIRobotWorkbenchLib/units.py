"""Conversions at the boundary between the service and Slicer.

The service speaks RAS in metres and radians. Slicer's scene is RAS in millimetres, and
people read millimetres and degrees. The axes are the same on both sides, so only lengths
are scaled; nothing is flipped here.

Two kinds of 4x4 matrix cross this boundary and they scale differently:

* A rigid transform between two physical frames, ``T_parent_from_child`` in metres. In
  millimetres it is ``S @ T @ inverse(S)`` with ``S = diag(1000, 1000, 1000, 1)``: the
  rotation is unchanged and only the translation column is multiplied by 1000.
* A voxel affine, which maps unitless ``(i, j, k)`` indices to metres. In millimetres it is
  ``S @ A``: the first three rows, spacing included, are multiplied by 1000.

The service's voxel arrays are indexed ``[i, j, k]``; Slicer's are ``[k, j, i]``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = [
    "MM_PER_M",
    "affine_m_to_ijk_to_ras_mm",
    "array_ijk_to_kji",
    "m_to_mm",
    "mm_to_m",
    "point_m_to_mm",
    "point_mm_to_m",
    "rad_to_deg",
    "transform_m_to_mm",
    "transform_mm_to_m",
    "transform_point_m",
    "voxel_index_from_position_m",
]

MM_PER_M = 1000.0

Vector = tuple[float, float, float]


def m_to_mm(value_m: float) -> float:
    """Convert a length from metres to millimetres."""
    return float(value_m) * MM_PER_M


def mm_to_m(value_mm: float) -> float:
    """Convert a length from millimetres to metres."""
    return float(value_mm) / MM_PER_M


def rad_to_deg(value_rad: float) -> float:
    """Convert an angle from radians to degrees."""
    return math.degrees(float(value_rad))


def _vector(values: Sequence[float], name: str) -> Vector:
    if len(values) != 3:
        raise ValueError(f"{name} needs three components, got {len(values)}")
    found = (float(values[0]), float(values[1]), float(values[2]))
    if not all(math.isfinite(value) for value in found):
        raise ValueError(f"{name} has a component that is not finite")
    return found


def point_m_to_mm(position_m: Sequence[float]) -> Vector:
    """Convert a position from metres to millimetres, in the same frame and axes."""
    x, y, z = _vector(position_m, "position_m")
    return (x * MM_PER_M, y * MM_PER_M, z * MM_PER_M)


def point_mm_to_m(position_mm: Sequence[float]) -> Vector:
    """Convert a position from millimetres to metres, in the same frame and axes."""
    x, y, z = _vector(position_mm, "position_mm")
    return (x / MM_PER_M, y / MM_PER_M, z / MM_PER_M)


def _matrix(matrix: Any, name: str) -> np.ndarray:
    array = np.array(matrix, dtype=np.float64)
    if array.shape != (4, 4):
        raise ValueError(f"{name} must be 4x4, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} has an element that is not finite")
    if not np.allclose(array[3], (0.0, 0.0, 0.0, 1.0), atol=1e-12):
        raise ValueError(f"the last row of {name} must be 0 0 0 1")
    return array


def transform_m_to_mm(T_parent_from_child_m: Any) -> np.ndarray:
    """Return a rigid transform with its translation in millimetres instead of metres.

    The rotation block is unchanged. The result maps millimetre coordinates in the child
    frame to millimetre coordinates in the parent frame.
    """
    result = _matrix(T_parent_from_child_m, "the transform").copy()
    result[:3, 3] *= MM_PER_M
    return result


def transform_mm_to_m(T_parent_from_child_mm: Any) -> np.ndarray:
    """Return a rigid transform with its translation in metres instead of millimetres."""
    result = _matrix(T_parent_from_child_mm, "the transform").copy()
    result[:3, 3] /= MM_PER_M
    return result


def affine_m_to_ijk_to_ras_mm(affine_ras_m_from_voxel: Any) -> np.ndarray:
    """Return Slicer's IJK-to-RAS matrix (millimetres) for a voxel affine given in metres.

    The affine maps ``(i, j, k)`` indices to RAS metres. Indices have no unit, so the whole
    of its first three rows is multiplied by 1000.
    """
    result = _matrix(affine_ras_m_from_voxel, "the voxel affine").copy()
    result[:3, :] *= MM_PER_M
    return result


def voxel_index_from_position_m(
    affine_ras_m_from_voxel: Any, position_m: Sequence[float]
) -> Vector:
    """Return the continuous ``(i, j, k)`` index of a RAS position in metres.

    ``position_m`` must be expressed in the image frame of the volume the affine belongs
    to. The index is not rounded; the centre of voxel ``(0, 0, 0)`` is ``(0.0, 0.0, 0.0)``.
    Raises ``ValueError`` when the affine cannot be inverted.
    """
    affine = _matrix(affine_ras_m_from_voxel, "the voxel affine")
    x, y, z = _vector(position_m, "position_m")
    try:
        index = np.linalg.solve(affine, np.array([x, y, z, 1.0]))
    except np.linalg.LinAlgError as exc:
        raise ValueError("the voxel affine cannot be inverted") from exc
    return (float(index[0]), float(index[1]), float(index[2]))


def transform_point_m(T_parent_from_child_m: Any, position_child_m: Sequence[float]) -> Vector:
    """Map a position in the child frame into the parent frame; metres in, metres out."""
    matrix = _matrix(T_parent_from_child_m, "the transform")
    x, y, z = _vector(position_child_m, "position_child_m")
    mapped = matrix @ np.array([x, y, z, 1.0])
    return (float(mapped[0]), float(mapped[1]), float(mapped[2]))


def array_ijk_to_kji(array_ijk: Any) -> np.ndarray:
    """Return a voxel array indexed ``[i, j, k]`` as a contiguous array indexed ``[k, j, i]``."""
    array = np.asarray(array_ijk)
    if array.ndim != 3:
        raise ValueError(f"a voxel array has three dimensions, got {array.ndim}")
    return np.ascontiguousarray(array.transpose(2, 1, 0))
