"""Coordinate algebra: units, axis conventions, validation, composition and inversion.

Conventions (see ``docs/coordinate-conventions.md``):

* Homogeneous column vectors; matrices multiply on the left. ``T_A_from_B`` maps a point
  expressed in frame B into frame A, so ``p_A = T_A_from_B @ p_B`` and
  ``T_A_from_C = T_A_from_B @ T_B_from_C``.
* Right-handed physical frames. Metres and radians inside the core.
* Canonical image coordinates are RAS in metres. SimpleITK and DICOM use LPS in
  millimetres, 3D Slicer uses RAS in millimetres; both are converted at the adapter boundary
  with the functions in this module and nowhere else.
* Everything is ``float64``. Functions return new arrays and never modify their inputs.

Two kinds of 4x4 matrix exist and they are validated differently:

* a **rigid** transform has an orthonormal rotation with determinant +1 and no scale, shear
  or reflection (:func:`require_rigid`);
* a voxel **affine** carries voxel spacing and is only required to be invertible
  (:func:`require_affine`). It is never validated as rigid.

This module depends on NumPy only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mri_robot_core.errors import CortexNavError, ErrorCode

__all__ = [
    "AFFINE_MAX_CONDITION_NUMBER",
    "C_LPS_TO_RAS",
    "C_RAS_TO_LPS",
    "HOMOGENEOUS_ROW_ATOL",
    "ORTHONORMALIZE_MAX_DRIFT",
    "P_IJK_FROM_KJI",
    "QUATERNION_NORM_ATOL",
    "ROTATION_DETERMINANT_ATOL",
    "ROTATION_ORTHOGONALITY_ATOL",
    "S_MM_TO_M",
    "S_M_TO_MM",
    "Matrix",
    "RigidityReport",
    "affine_lps_mm_to_ras_m",
    "affine_ras_m_to_lps_mm",
    "affine_ras_m_to_ras_mm",
    "affine_ras_mm_to_ras_m",
    "apply_to_points",
    "apply_to_vectors",
    "compose",
    "ijk_to_kji_array",
    "invert_affine",
    "invert_rigid",
    "kji_to_ijk_array",
    "make_rigid",
    "orthonormalize_rotation",
    "points_lps_to_ras",
    "points_m_to_mm",
    "points_mm_to_m",
    "points_ras_to_lps",
    "quaternion_xyzw_from_rotation",
    "require_affine",
    "require_finite",
    "require_homogeneous",
    "require_rigid",
    "require_rotation",
    "rigid_lps_mm_to_ras_m",
    "rigid_lps_to_ras",
    "rigid_m_to_mm",
    "rigid_mm_to_m",
    "rigid_ras_m_to_lps_mm",
    "rigid_ras_m_to_ras_mm",
    "rigid_ras_mm_to_ras_m",
    "rigid_ras_to_lps",
    "rigidity_report",
    "rotation_angle_rad",
    "rotation_from_axis_angle",
    "rotation_from_euler_xyz",
    "rotation_from_quaternion_xyzw",
    "transform_delta",
]

Matrix = NDArray[np.float64]
"""A ``float64`` NumPy array."""


def _read_only(matrix: Matrix) -> Matrix:
    matrix.setflags(write=False)
    return matrix


# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

S_MM_TO_M: Final[Matrix] = _read_only(np.diag([0.001, 0.001, 0.001, 1.0]))
"""Homogeneous scaling that maps a point in millimetres to the same point in metres."""

S_M_TO_MM: Final[Matrix] = _read_only(np.diag([1000.0, 1000.0, 1000.0, 1.0]))
"""Inverse of :data:`S_MM_TO_M`: metres to millimetres."""

C_LPS_TO_RAS: Final[Matrix] = _read_only(np.diag([-1.0, -1.0, 1.0, 1.0]))
"""Axis change from LPS (DICOM, SimpleITK) to RAS: negate x and y. It is its own inverse."""

C_RAS_TO_LPS: Final[Matrix] = _read_only(np.diag([-1.0, -1.0, 1.0, 1.0]))
"""Axis change from RAS to LPS. Numerically equal to :data:`C_LPS_TO_RAS`."""

P_IJK_FROM_KJI: Final[Matrix] = _read_only(
    np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
)
"""Permutation that reverses a homogeneous index vector: ``(k, j, i, 1) -> (i, j, k, 1)``.

It is its own inverse. If ``A_world_from_ijk`` takes indices in ``(i, j, k)`` order, the
affine that takes them in ``(k, j, i)`` order is ``A_world_from_ijk @ P_IJK_FROM_KJI``.
"""

# --------------------------------------------------------------------------------------
# Tolerances
# --------------------------------------------------------------------------------------

HOMOGENEOUS_ROW_ATOL: Final[float] = 1e-12
"""Largest allowed deviation of the bottom row from ``[0, 0, 0, 1]``.

Every constructor in this module writes the row exactly and products of exact rows stay
exact, so the row is normally exact. The tolerance only admits values that went through a
text format with twelve or more digits. The mistake this check exists for, multiplying a
whole 4x4 matrix by a unit factor, moves the corner element to 0.001 or 1000 and is far
outside it.
"""

ROTATION_ORTHOGONALITY_ATOL: Final[float] = 1e-6
"""Largest allowed entry of ``|R^T R - I|`` for a rotation.

A rotation that passed through single precision (ROS messages, image headers, text files
with seven digits) has an orthogonality error near 2e-7, so 1e-6 accepts it. A scale error
of one part per million already exceeds the tolerance, and the mistakes this guards against
(a factor of 1000, voxel spacing left inside a "rigid" matrix, shear) exceed it by many
orders of magnitude.
"""

ROTATION_DETERMINANT_ATOL: Final[float] = 2e-6
"""Largest allowed ``|det(R) - 1|`` for a rotation.

An orthogonality error ``e`` bounds ``|det(R) - 1|`` by about ``1.5 e``, so this is the
determinant tolerance implied by :data:`ROTATION_ORTHOGONALITY_ATOL`. The check exists to
catch reflections, which are orthonormal but have determinant -1.
"""

AFFINE_MAX_CONDITION_NUMBER: Final[float] = 1e8
"""Largest allowed 2-norm condition number of an affine's 3x3 linear part.

The condition number does not depend on the length unit. A voxel grid has a condition number
equal to its largest spacing ratio, rarely above 1e2, so 1e8 is far outside any real image
geometry while still leaving about eight correct digits after a float64 inversion.
"""

ORTHONORMALIZE_MAX_DRIFT: Final[float] = 1e-4
"""Largest orthogonality error :func:`orthonormalize_rotation` will repair.

Accumulated round-off and rotations read from text with at least four significant digits
stay below this. A larger error is a real scale, shear or unit mistake and is refused.
"""

QUATERNION_NORM_ATOL: Final[float] = 1e-6
"""Largest allowed ``| |q| - 1 |`` for a unit quaternion; admits single-precision input."""


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------


def _to_float64(values: ArrayLike, name: str) -> Matrix:
    """Return a fresh ``float64`` copy of a real numeric array-like."""
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"{name} is not a regular numeric array: {exc}.",
            name,
        ) from exc
    if array.dtype.kind not in "fiu":
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"{name} must hold real numbers; its array type is {array.dtype}.",
            name,
            details={"dtype": str(array.dtype)},
        )
    return np.array(array, dtype=np.float64)


def _fmt(values: ArrayLike) -> str:
    """Format numbers for an error message."""
    return ", ".join(f"{float(v):.6g}" for v in np.ravel(np.asarray(values)))


def require_finite(values: ArrayLike, *, name: str = "values") -> Matrix:
    """Return ``values`` as a ``float64`` array, or raise if any entry is NaN or infinite.

    Raises ``CortexNavError(NON_FINITE_VALUE)`` stating how many entries are non-finite and
    where the first one is.
    """
    array = _to_float64(values, name)
    bad = ~np.isfinite(array)
    if bad.any():
        count = int(bad.sum())
        first = tuple(int(i) for i in np.argwhere(bad)[0])
        raise CortexNavError(
            ErrorCode.NON_FINITE_VALUE,
            f"{name} has {count} non-finite value(s) out of {array.size}; the first is "
            f"{float(array[first])} at index {first}.",
            name,
            details={"count": count, "first_index": list(first)},
        )
    return array


def require_homogeneous(matrix: ArrayLike, *, name: str = "matrix") -> Matrix:
    """Validate the shape, finiteness and bottom row of a homogeneous 4x4 matrix.

    Returns a ``float64`` copy whose bottom row is exactly ``[0, 0, 0, 1]``.

    Raises ``CortexNavError(INVALID_TRANSFORM)`` when the shape is not ``(4, 4)`` or the
    bottom row differs from ``[0, 0, 0, 1]`` by more than :data:`HOMOGENEOUS_ROW_ATOL`, and
    ``CortexNavError(NON_FINITE_VALUE)`` when an entry is NaN or infinite.
    """
    array = _to_float64(matrix, name)
    if array.shape != (4, 4):
        raise CortexNavError(
            ErrorCode.INVALID_TRANSFORM,
            f"{name} has shape {array.shape}; a homogeneous transform is a 4x4 matrix.",
            name,
            details={"shape": list(array.shape)},
        )
    array = require_finite(array, name=name)
    deviation = float(np.max(np.abs(array[3] - np.array([0.0, 0.0, 0.0, 1.0]))))
    if deviation > HOMOGENEOUS_ROW_ATOL:
        raise CortexNavError(
            ErrorCode.INVALID_TRANSFORM,
            f"{name} has bottom row [{_fmt(array[3])}]; it must be [0, 0, 0, 1] "
            f"(deviation {deviation:.3g}, tolerance {HOMOGENEOUS_ROW_ATOL:.0e}). A unit "
            "change is S @ T @ inverse(S), never a multiplication of the whole matrix.",
            name,
            details={"bottom_row": array[3].tolist(), "deviation": deviation},
        )
    array[3] = (0.0, 0.0, 0.0, 1.0)
    return array


def require_affine(matrix: ArrayLike, *, name: str = "affine") -> Matrix:
    """Validate an invertible homogeneous 4x4 affine, such as a voxel-to-world matrix.

    Scale (voxel spacing) is allowed. Returns a ``float64`` copy with an exact bottom row.

    Raises ``CortexNavError(INVALID_TRANSFORM)`` when the 3x3 linear part is singular or its
    condition number exceeds :data:`AFFINE_MAX_CONDITION_NUMBER`, in addition to the checks
    of :func:`require_homogeneous`.
    """
    array = require_homogeneous(matrix, name=name)
    singular = np.linalg.svd(array[:3, :3], compute_uv=False)
    smallest, largest = float(singular[-1]), float(singular[0])
    if smallest <= 0.0 or largest / smallest > AFFINE_MAX_CONDITION_NUMBER:
        condition = math.inf if smallest <= 0.0 else largest / smallest
        raise CortexNavError(
            ErrorCode.INVALID_TRANSFORM,
            f"{name} is not invertible: its linear part has singular values "
            f"[{_fmt(singular)}], condition number {condition:.3g} "
            f"(limit {AFFINE_MAX_CONDITION_NUMBER:.0e}).",
            name,
            details={"singular_values": singular.tolist(), "condition_number": condition},
        )
    return array


@dataclass(frozen=True)
class RigidityReport:
    """How far a 3x3 linear part is from a proper rotation. All values are dimensionless.

    Attributes
    ----------
    orthogonality_error:
        ``max |R^T R - I|``. Zero for an orthonormal matrix.
    determinant:
        ``det(R)``. +1 for a rotation, -1 for a reflection.
    scale_factors:
        Lengths of the three columns: the scale applied along each input axis. For a voxel
        affine in metres these are the voxel spacings in metres.
    singular_values:
        Principal stretches, largest first. All 1 for a rotation or a reflection.
    shear:
        Largest ``|cos|`` of the angle between two different columns. Zero for orthogonal
        axes.
    is_reflection:
        ``determinant < 0``.
    is_rigid:
        True when the orthogonality error and the determinant are within
        :data:`ROTATION_ORTHOGONALITY_ATOL` and :data:`ROTATION_DETERMINANT_ATOL`.
    failure:
        ``None`` when rigid; otherwise a sentence naming what failed and by how much.
    """

    orthogonality_error: float
    determinant: float
    scale_factors: tuple[float, float, float]
    singular_values: tuple[float, float, float]
    shear: float
    is_reflection: bool
    is_rigid: bool
    failure: str | None


def _linear_part(matrix: ArrayLike, name: str) -> Matrix:
    """Return the finite 3x3 linear part of a 3x3 or 4x4 matrix."""
    array = require_finite(matrix, name=name)
    if array.shape == (4, 4):
        return array[:3, :3].copy()
    if array.shape == (3, 3):
        return array
    raise CortexNavError(
        ErrorCode.INVALID_TRANSFORM,
        f"{name} has shape {array.shape}; expected a 3x3 rotation or a 4x4 transform.",
        name,
        details={"shape": list(array.shape)},
    )


def rigidity_report(matrix: ArrayLike, *, name: str = "matrix") -> RigidityReport:
    """Measure how far the linear part of ``matrix`` is from a proper rotation.

    ``matrix`` is a 3x3 matrix or a 4x4 homogeneous matrix (its upper-left 3x3 block is
    examined). The function does not raise for a non-rigid matrix; it describes it. It does
    raise ``CortexNavError`` for a wrong shape or non-finite entries, which cannot be
    measured.
    """
    linear = _linear_part(matrix, name)
    gram = linear.T @ linear
    orthogonality_error = float(np.max(np.abs(gram - np.eye(3))))
    determinant = float(np.linalg.det(linear))
    norms = np.sqrt(np.diag(gram))
    singular = np.linalg.svd(linear, compute_uv=False)
    shear = 0.0
    for a, b in ((0, 1), (0, 2), (1, 2)):
        if norms[a] > 0.0 and norms[b] > 0.0:
            shear = max(shear, abs(float(gram[a, b] / (norms[a] * norms[b]))))
    scale_error = float(np.max(np.abs(np.diag(gram) - 1.0)))
    axis_coupling = float(np.max(np.abs(gram - np.diag(np.diag(gram)))))
    is_rigid = (
        orthogonality_error <= ROTATION_ORTHOGONALITY_ATOL
        and abs(determinant - 1.0) <= ROTATION_DETERMINANT_ATOL
    )
    failure: str | None = None
    if not is_rigid:
        parts: list[str] = []
        if determinant < 0.0:
            parts.append(f"a reflection (determinant {determinant:.6g}, expected +1)")
        if scale_error > ROTATION_ORTHOGONALITY_ATOL:
            parts.append(f"scale (axis scale factors {_fmt(norms)}, expected 1)")
        if axis_coupling > ROTATION_ORTHOGONALITY_ATOL:
            parts.append(f"shear (largest cosine between axes {shear:.6g}, expected 0)")
        failure = (
            f"it contains {' and '.join(parts)}; max |R^T R - I| is "
            f"{orthogonality_error:.3g} (tolerance {ROTATION_ORTHOGONALITY_ATOL:.0e})"
        )
    return RigidityReport(
        orthogonality_error=orthogonality_error,
        determinant=determinant,
        scale_factors=(float(norms[0]), float(norms[1]), float(norms[2])),
        singular_values=(float(singular[0]), float(singular[1]), float(singular[2])),
        shear=shear,
        is_reflection=determinant < 0.0,
        is_rigid=is_rigid,
        failure=failure,
    )


def _raise_not_rigid(report: RigidityReport, name: str, what: str) -> None:
    raise CortexNavError(
        ErrorCode.INVALID_TRANSFORM,
        f"{name} is not a {what}: {report.failure}.",
        name,
        details={
            "orthogonality_error": report.orthogonality_error,
            "determinant": report.determinant,
            "scale_factors": list(report.scale_factors),
            "shear": report.shear,
        },
    )


def require_rotation(rotation: ArrayLike, *, name: str = "rotation") -> Matrix:
    """Validate a 3x3 proper rotation (orthonormal, determinant +1) and return a copy.

    Raises ``CortexNavError(INVALID_TRANSFORM)`` naming scale, shear or reflection and its
    size, or ``CortexNavError(NON_FINITE_VALUE)``.
    """
    array = require_finite(rotation, name=name)
    if array.shape != (3, 3):
        raise CortexNavError(
            ErrorCode.INVALID_TRANSFORM,
            f"{name} has shape {array.shape}; a rotation is a 3x3 matrix.",
            name,
            details={"shape": list(array.shape)},
        )
    report = rigidity_report(array, name=name)
    if not report.is_rigid:
        _raise_not_rigid(report, name, "proper rotation")
    return array


def require_rigid(matrix: ArrayLike, *, name: str = "transform") -> Matrix:
    """Validate a rigid 4x4 transform and return a ``float64`` copy.

    A rigid transform has an orthonormal rotation with determinant +1: no scale, no shear
    and no reflection. Translation is in the caller's length unit (metres inside the core).

    Raises ``CortexNavError(INVALID_TRANSFORM)`` naming what failed and by how much, or
    ``CortexNavError(NON_FINITE_VALUE)``. Do not use this for voxel affines; they carry
    spacing and are checked with :func:`require_affine`.
    """
    array = require_homogeneous(matrix, name=name)
    report = rigidity_report(array, name=name)
    if not report.is_rigid:
        _raise_not_rigid(report, name, "rigid transform")
    return array


# --------------------------------------------------------------------------------------
# Operations
# --------------------------------------------------------------------------------------


def _assemble(linear: Matrix, translation: Matrix) -> Matrix:
    """Build a 4x4 matrix from a 3x3 linear part and a translation, with an exact last row."""
    out = np.eye(4)
    out[:3, :3] = linear
    out[:3, 3] = translation
    return out + 0.0  # normalises any negative zero


def invert_rigid(T_a_from_b: ArrayLike, *, name: str = "transform") -> Matrix:
    """Return ``T_b_from_a`` for a rigid ``T_a_from_b``.

    Uses the closed form ``[R^T, -R^T t]``, which keeps the result exactly rigid. The
    translation unit is unchanged. Raises as :func:`require_rigid`.
    """
    T = require_rigid(T_a_from_b, name=name)
    rotation_t = T[:3, :3].T
    return _assemble(rotation_t, -rotation_t @ T[:3, 3])


def invert_affine(A_a_from_b: ArrayLike, *, name: str = "affine") -> Matrix:
    """Return ``A_b_from_a`` for an invertible affine ``A_a_from_b``.

    Suitable for voxel affines (``A_world_from_voxel`` gives ``A_voxel_from_world``). Raises
    as :func:`require_affine`.
    """
    A = require_affine(A_a_from_b, name=name)
    linear_inv = np.asarray(np.linalg.inv(A[:3, :3]), dtype=np.float64)
    return _assemble(linear_inv, -linear_inv @ A[:3, 3])


def compose(*matrices: ArrayLike) -> Matrix:
    """Return the left-to-right product ``matrices[0] @ matrices[1] @ ...``.

    With ``T_a_from_b, T_b_from_c`` the result is ``T_a_from_c``: the rightmost transform
    is applied to a point first. Every factor must be a finite homogeneous 4x4 matrix; the
    caller is responsible for the frames matching (the frame graph does that by name).

    Raises ``CortexNavError(INVALID_INPUT)`` when called without arguments, and as
    :func:`require_homogeneous` for a bad factor.
    """
    if not matrices:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            "compose() needs at least one matrix.",
            "matrices",
        )
    result = require_homogeneous(matrices[0], name="matrices[0]")
    for index, matrix in enumerate(matrices[1:], start=1):
        result = result @ require_homogeneous(matrix, name=f"matrices[{index}]")
    result[3] = (0.0, 0.0, 0.0, 1.0)
    return result


def _require_triples(values: ArrayLike, name: str) -> Matrix:
    array = require_finite(values, name=name)
    if array.shape == (3,) or (array.ndim == 2 and array.shape[1] == 3):
        return array
    raise CortexNavError(
        ErrorCode.INVALID_INPUT,
        f"{name} has shape {array.shape}; expected (3,) or (N, 3).",
        name,
        details={"shape": list(array.shape)},
    )


def apply_to_points(
    T_a_from_b: ArrayLike, points_b: ArrayLike, *, name: str = "transform"
) -> Matrix:
    """Map points expressed in frame B into frame A: ``p_A = T_a_from_b @ p_B``.

    ``points_b`` has shape ``(3,)`` or ``(N, 3)``; the result has the same shape. The matrix
    may be rigid or affine (for a voxel affine the points are voxel indices). Units follow
    the matrix: a metre-valued transform takes and returns metres.
    """
    T = require_homogeneous(T_a_from_b, name=name)
    points = _require_triples(points_b, "points")
    result: Matrix = points @ T[:3, :3].T + T[:3, 3]
    return result


def apply_to_vectors(
    T_a_from_b: ArrayLike, vectors_b: ArrayLike, *, name: str = "transform"
) -> Matrix:
    """Map free vectors (directions, displacements) from frame B into frame A.

    Only the 3x3 linear part is applied; the translation is ignored. ``vectors_b`` has shape
    ``(3,)`` or ``(N, 3)``. With a rigid transform the lengths are preserved.
    """
    T = require_homogeneous(T_a_from_b, name=name)
    vectors = _require_triples(vectors_b, "vectors")
    result: Matrix = vectors @ T[:3, :3].T
    return result


# --------------------------------------------------------------------------------------
# Unit and axis conversions
# --------------------------------------------------------------------------------------


def _scale_translation(T: Matrix, factor: float) -> Matrix:
    out = T.copy()
    out[:3, 3] *= factor
    return out


def rigid_mm_to_m(T_mm: ArrayLike, *, name: str = "transform") -> Matrix:
    """Convert a rigid transform between millimetre frames into one between metre frames.

    Equal to ``S_MM_TO_M @ T_mm @ inverse(S_MM_TO_M)``: the rotation is unchanged and the
    translation is multiplied by 0.001. It is evaluated in that closed form so the rotation
    block stays bit-exact. This is not a multiplication of the whole matrix.
    """
    return _scale_translation(require_rigid(T_mm, name=name), 0.001)


def rigid_m_to_mm(T_m: ArrayLike, *, name: str = "transform") -> Matrix:
    """Inverse of :func:`rigid_mm_to_m`: ``S_M_TO_MM @ T_m @ inverse(S_M_TO_MM)``."""
    return _scale_translation(require_rigid(T_m, name=name), 1000.0)


def _conjugate_lps_ras(T: Matrix) -> Matrix:
    out: Matrix = C_LPS_TO_RAS @ T @ C_LPS_TO_RAS + 0.0
    return out


def rigid_lps_to_ras(T_lps: ArrayLike, *, name: str = "transform") -> Matrix:
    """Re-express a rigid transform whose two frames are both LPS in RAS axes.

    ``T_ras = C_LPS_TO_RAS @ T_lps @ inverse(C_LPS_TO_RAS)``. Both the input and the output
    frame change axes, so the matrix is conjugated; the length unit is unchanged. Use this
    only for anatomical image frames, never for camera, robot or phantom frames.
    """
    return _conjugate_lps_ras(require_rigid(T_lps, name=name))


def rigid_ras_to_lps(T_ras: ArrayLike, *, name: str = "transform") -> Matrix:
    """Inverse of :func:`rigid_lps_to_ras`: ``C_RAS_TO_LPS @ T_ras @ inverse(C_RAS_TO_LPS)``."""
    return _conjugate_lps_ras(require_rigid(T_ras, name=name))


def rigid_lps_mm_to_ras_m(T_lps_mm: ArrayLike, *, name: str = "transform") -> Matrix:
    """Convert a rigid transform between LPS-millimetre frames to RAS-metre frames.

    This is the SimpleITK boundary for rigid transforms: axis change, then unit change.
    """
    return rigid_mm_to_m(rigid_lps_to_ras(T_lps_mm, name=name), name=name)


def rigid_ras_m_to_lps_mm(T_ras_m: ArrayLike, *, name: str = "transform") -> Matrix:
    """Inverse of :func:`rigid_lps_mm_to_ras_m`."""
    return rigid_ras_to_lps(rigid_m_to_mm(T_ras_m, name=name), name=name)


def rigid_ras_mm_to_ras_m(T_ras_mm: ArrayLike, *, name: str = "transform") -> Matrix:
    """Convert a rigid transform between RAS-millimetre frames (3D Slicer) to RAS metres."""
    return rigid_mm_to_m(T_ras_mm, name=name)


def rigid_ras_m_to_ras_mm(T_ras_m: ArrayLike, *, name: str = "transform") -> Matrix:
    """Inverse of :func:`rigid_ras_mm_to_ras_m`."""
    return rigid_m_to_mm(T_ras_m, name=name)


def affine_lps_mm_to_ras_m(A_lps_mm_from_voxel: ArrayLike, *, name: str = "affine") -> Matrix:
    """Convert a voxel affine with LPS-millimetre output into one with RAS-metre output.

    ``A_ras_m_from_voxel = S_MM_TO_M @ C_LPS_TO_RAS @ A_lps_mm_from_voxel``. Only the output
    side changes; the input stays a voxel index in ``(i, j, k)`` order.
    """
    A = require_affine(A_lps_mm_from_voxel, name=name)
    out: Matrix = S_MM_TO_M @ C_LPS_TO_RAS @ A + 0.0
    return out


def affine_ras_m_to_lps_mm(A_ras_m_from_voxel: ArrayLike, *, name: str = "affine") -> Matrix:
    """Inverse of :func:`affine_lps_mm_to_ras_m`: ``C_RAS_TO_LPS @ S_M_TO_MM @ A``."""
    A = require_affine(A_ras_m_from_voxel, name=name)
    out: Matrix = C_RAS_TO_LPS @ S_M_TO_MM @ A + 0.0
    return out


def affine_ras_mm_to_ras_m(A_ras_mm_from_voxel: ArrayLike, *, name: str = "affine") -> Matrix:
    """Convert a voxel affine with RAS-millimetre output (NIfTI, Slicer) to RAS metres.

    ``A_ras_m_from_voxel = S_MM_TO_M @ A_ras_mm_from_voxel``.
    """
    A = require_affine(A_ras_mm_from_voxel, name=name)
    out: Matrix = S_MM_TO_M @ A
    return out


def affine_ras_m_to_ras_mm(A_ras_m_from_voxel: ArrayLike, *, name: str = "affine") -> Matrix:
    """Inverse of :func:`affine_ras_mm_to_ras_m`: ``S_M_TO_MM @ A_ras_m_from_voxel``."""
    A = require_affine(A_ras_m_from_voxel, name=name)
    out: Matrix = S_M_TO_MM @ A
    return out


def points_mm_to_m(points_mm: ArrayLike) -> Matrix:
    """Convert points or vectors of shape ``(3,)`` or ``(N, 3)`` from millimetres to metres."""
    return _require_triples(points_mm, "points") * 0.001


def points_m_to_mm(points_m: ArrayLike) -> Matrix:
    """Convert points or vectors of shape ``(3,)`` or ``(N, 3)`` from metres to millimetres."""
    return _require_triples(points_m, "points") * 1000.0


_LPS_RAS_SIGNS: Final[Matrix] = _read_only(np.array([-1.0, -1.0, 1.0]))


def points_lps_to_ras(points_lps: ArrayLike) -> Matrix:
    """Convert points or vectors from LPS to RAS axes: negate x and y. Units are unchanged."""
    return _require_triples(points_lps, "points") * _LPS_RAS_SIGNS + 0.0


def points_ras_to_lps(points_ras: ArrayLike) -> Matrix:
    """Convert points or vectors from RAS to LPS axes: negate x and y. Units are unchanged."""
    return _require_triples(points_ras, "points") * _LPS_RAS_SIGNS + 0.0


# --------------------------------------------------------------------------------------
# Rigid helpers
# --------------------------------------------------------------------------------------


def _require_vector3(values: ArrayLike, name: str) -> Matrix:
    array = require_finite(values, name=name)
    if array.shape != (3,):
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"{name} has shape {array.shape}; expected three components.",
            name,
            details={"shape": list(array.shape)},
        )
    return array


def _require_angle(value: Any, name: str) -> float:
    angle = require_finite(value, name=name)
    if angle.ndim != 0:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"{name} must be a single angle in radians; got an array of shape {angle.shape}.",
            name,
            details={"shape": list(angle.shape)},
        )
    return float(angle)


def _angle_of(rotation: Matrix) -> float:
    """Rotation angle in ``[0, pi]`` of an already validated 3x3 rotation.

    Uses ``atan2(|axis part|, trace part)``, which stays accurate for very small angles and
    for angles near pi, where ``arccos`` of the trace loses precision.
    """
    sine = 0.5 * math.sqrt(
        (rotation[2, 1] - rotation[1, 2]) ** 2
        + (rotation[0, 2] - rotation[2, 0]) ** 2
        + (rotation[1, 0] - rotation[0, 1]) ** 2
    )
    cosine = 0.5 * (float(np.trace(rotation)) - 1.0)
    return math.atan2(sine, cosine)


def make_rigid(rotation: ArrayLike, translation: ArrayLike, *, name: str = "transform") -> Matrix:
    """Build a rigid 4x4 transform from a 3x3 proper rotation and a translation.

    ``translation`` has three components in the caller's length unit (metres in the core).
    Raises as :func:`require_rotation` when ``rotation`` is not a proper rotation.
    """
    R = require_rotation(rotation, name=f"{name} rotation")
    t = _require_vector3(translation, f"{name} translation")
    return _assemble(R, t)


def rotation_from_axis_angle(axis: ArrayLike, angle_rad: float) -> Matrix:
    """Return the 3x3 rotation by ``angle_rad`` about ``axis`` (right-hand rule).

    ``axis`` need not be normalised but must not be the zero vector.
    """
    direction = _require_vector3(axis, "axis")
    angle = _require_angle(angle_rad, "angle_rad")
    length = float(np.linalg.norm(direction))
    if length == 0.0:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            "The rotation axis has zero length, so it does not define a direction.",
            "axis",
        )
    x, y, z = direction / length
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    rotation: Matrix = np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)
    return rotation


def rotation_from_euler_xyz(rx_rad: float, ry_rad: float, rz_rad: float) -> Matrix:
    """Return ``Rz(rz) @ Ry(ry) @ Rx(rx)``.

    That is a rotation about the fixed x axis, then the fixed y axis, then the fixed z axis
    (equivalently intrinsic z-y'-x''). It matches the roll, pitch, yaw convention of URDF
    and ROS. Angles are in radians.
    """
    rx = _require_angle(rx_rad, "rx_rad")
    ry = _require_angle(ry_rad, "ry_rad")
    rz = _require_angle(rz_rad, "rz_rad")
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    rotation: Matrix = Rz @ Ry @ Rx
    return rotation


def rotation_angle_rad(rotation: ArrayLike, *, name: str = "rotation") -> float:
    """Return the rotation angle of a 3x3 proper rotation, in radians, in ``[0, pi]``."""
    return _angle_of(require_rotation(rotation, name=name))


def transform_delta(T_a: ArrayLike, T_b: ArrayLike) -> tuple[float, float]:
    """Return how far two rigid transforms between the same frames differ.

    Both arguments are ``T_parent_from_child`` for the same parent and child, in metres.
    The result is ``(translation_m, rotation_rad)``:

    * ``translation_m`` is the distance between the two positions of the child origin,
      ``|t_a - t_b|``;
    * ``rotation_rad`` is the angle of the relative rotation ``R_a^T @ R_b``, in ``[0, pi]``.

    The measure is symmetric. It is the quantity compared with the plan-invalidation limits
    (2 mm, 1 degree) and with the frame-cycle tolerances.
    """
    A = require_rigid(T_a, name="T_a")
    B = require_rigid(T_b, name="T_b")
    translation = float(np.linalg.norm(A[:3, 3] - B[:3, 3]))
    return translation, _angle_of(A[:3, :3].T @ B[:3, :3])


def orthonormalize_rotation(rotation: ArrayLike, *, name: str = "rotation") -> Matrix:
    """Return the proper rotation nearest to a slightly drifted 3x3 rotation.

    The nearest rotation in the Frobenius norm is ``U @ V^T`` from the singular value
    decomposition. This is meant for round-off accumulated over many products or for
    rotations read from low-precision text. It refuses, with
    ``CortexNavError(INVALID_TRANSFORM)``, any matrix whose orthogonality error exceeds
    :data:`ORTHONORMALIZE_MAX_DRIFT` or that contains a reflection, because that is a real
    scale, shear or handedness error and must not be hidden.
    """
    array = require_finite(rotation, name=name)
    if array.shape != (3, 3):
        raise CortexNavError(
            ErrorCode.INVALID_TRANSFORM,
            f"{name} has shape {array.shape}; a rotation is a 3x3 matrix.",
            name,
            details={"shape": list(array.shape)},
        )
    report = rigidity_report(array, name=name)
    if report.is_reflection or report.orthogonality_error > ORTHONORMALIZE_MAX_DRIFT:
        raise CortexNavError(
            ErrorCode.INVALID_TRANSFORM,
            f"{name} is too far from a rotation to be numerical drift: max |R^T R - I| is "
            f"{report.orthogonality_error:.3g} (repair limit {ORTHONORMALIZE_MAX_DRIFT:.0e}), "
            f"determinant {report.determinant:.6g}, axis scale factors "
            f"{_fmt(report.scale_factors)}. Fix the scale, shear or reflection at its source.",
            name,
            details={
                "orthogonality_error": report.orthogonality_error,
                "determinant": report.determinant,
                "scale_factors": list(report.scale_factors),
            },
        )
    u, _, vt = np.linalg.svd(array)
    nearest: Matrix = u @ vt
    return nearest


def rotation_from_quaternion_xyzw(quaternion_xyzw: ArrayLike) -> Matrix:
    """Return the 3x3 rotation of a unit quaternion given as ``(x, y, z, w)``.

    The order is the one used by ROS messages: vector part first, scalar part last. The norm
    must be within :data:`QUATERNION_NORM_ATOL` of 1; it is then normalised exactly.
    """
    q = require_finite(quaternion_xyzw, name="quaternion_xyzw")
    if q.shape != (4,):
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"quaternion_xyzw has shape {q.shape}; expected four components (x, y, z, w).",
            "quaternion_xyzw",
            details={"shape": list(q.shape)},
        )
    norm = float(np.linalg.norm(q))
    if abs(norm - 1.0) > QUATERNION_NORM_ATOL:
        raise CortexNavError(
            ErrorCode.INVALID_TRANSFORM,
            f"quaternion_xyzw has norm {norm:.9g}; a rotation needs a unit quaternion "
            f"(tolerance {QUATERNION_NORM_ATOL:.0e}).",
            "quaternion_xyzw",
            details={"norm": norm},
        )
    x, y, z, w = q / norm
    rotation: Matrix = np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )
    return rotation


def quaternion_xyzw_from_rotation(rotation: ArrayLike, *, name: str = "rotation") -> Matrix:
    """Return the unit quaternion ``(x, y, z, w)`` of a 3x3 proper rotation, with ``w >= 0``.

    Uses the branch with the largest pivot, so it is stable for every rotation angle.
    """
    R = require_rotation(rotation, name=name)
    trace = float(np.trace(R))
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = np.array(
            [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4.0]
        )
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = np.empty(4)
        q[i] = s / 4.0
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
        q[3] = (R[k, j] - R[j, k]) / s
    q = q / np.linalg.norm(q)
    if q[3] < 0.0:
        q = -q
    result: Matrix = q + 0.0
    return result


# --------------------------------------------------------------------------------------
# Array index order
# --------------------------------------------------------------------------------------


def _reverse_axes(data: ArrayLike, name: str) -> NDArray[Any]:
    array = np.asarray(data)
    if array.ndim != 3:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"{name} has {array.ndim} dimension(s); a scalar volume array has exactly three.",
            name,
            details={"shape": list(array.shape)},
        )
    return np.ascontiguousarray(np.transpose(array, (2, 1, 0)))


def ijk_to_kji_array(data_ijk: ArrayLike) -> NDArray[Any]:
    """Reorder a core volume array ``data_ijk[i, j, k]`` into ``data_kji[k, j, i]``.

    The core indexes volumes as ``data_ijk`` with ``i`` first. SimpleITK
    (``GetArrayFromImage``) and 3D Slicer (``arrayFromVolume``) expose the same voxels as a
    NumPy array indexed ``[k, j, i]``. The result is a new C-contiguous array of the same
    dtype with ``data_kji[k, j, i] == data_ijk[i, j, k]``.

    The voxel affine does not change: it always takes an index vector in ``(i, j, k)``
    order. An index read from a KJI array must be reversed before the affine is applied, or
    the affine post-multiplied by :data:`P_IJK_FROM_KJI`.
    """
    return _reverse_axes(data_ijk, "data_ijk")


def kji_to_ijk_array(data_kji: ArrayLike) -> NDArray[Any]:
    """Reorder an adapter array ``data_kji[k, j, i]`` into the core's ``data_ijk[i, j, k]``.

    Inverse of :func:`ijk_to_kji_array`; returns a new C-contiguous array of the same dtype.
    """
    return _reverse_axes(data_kji, "data_kji")
