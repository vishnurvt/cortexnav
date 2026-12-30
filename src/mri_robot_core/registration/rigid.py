"""Weighted rigid least squares, point-set conditioning and the weighting rule.

This is the numerical kernel under :mod:`mri_robot_core.registration.points`. It works on
plain ``(N, 3)`` arrays in metres and knows nothing about frames; the callers in this
package attach and check the frames.

The fit
-------
Given source points ``a_i``, destination points ``b_i`` and positive weights ``w_i``,
:func:`fit_rigid_weighted` returns the rigid ``T_dst_from_src = [R | t]`` minimising

    sum_i  w_i * | b_i - (R a_i + t) |^2

over proper rotations ``R`` (orthonormal, determinant +1) and translations ``t``. With the
weighted centroids ``a_bar`` and ``b_bar`` and the cross-covariance

    H = sum_i  w_i (a_i - a_bar) (b_i - b_bar)^T = U S V^T,

the solution is ``R = V diag(1, 1, d) U^T`` with ``d = sign(det(V U^T))`` and
``t = b_bar - R a_bar``. The factor ``d`` keeps ``R`` a rotation: when the best orthogonal
match is a mirror image, the mirror is refused and the best rotation is returned instead,
which leaves a large residual for the caller to report. Scale is never estimated.

Conditioning
------------
:func:`point_set_conditioning` measures a point set by the RMS extents of its centred points
along their principal axes (the singular values of the centred coordinates divided by
``sqrt(N)``), largest first, in metres. :class:`GeometryCriteria` turns those into the
documented rejection rule for collinear, coplanar and thin configurations.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mri_robot_core.coordinates import Matrix, require_finite
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import FiducialPair
from mri_robot_core.registration._common import format_mm

__all__ = [
    "DEFAULT_MIN_SINGULAR_RATIO_COLLINEAR",
    "DEFAULT_MIN_SINGULAR_RATIO_COPLANAR",
    "MIN_VARIANCE_M2",
    "GeometryCriteria",
    "PointSetConditioning",
    "RigidFit",
    "fit_rigid_weighted",
    "pair_weights",
    "point_set_conditioning",
]

DEFAULT_MIN_SINGULAR_RATIO_COLLINEAR: Final = 0.10
"""Smallest accepted ratio of the second to the first principal RMS extent.

Below it the fiducials form a needle. The rotation about the needle's long axis is fixed
only by the short lever arms across it, so its uncertainty is at least ten times that of
the other two rotations, and it grows without bound as the ratio goes to zero.
"""

DEFAULT_MIN_SINGULAR_RATIO_COPLANAR: Final = 0.05
"""Smallest accepted ratio of the third to the first principal RMS extent.

Below it the fiducials are a thin sheet. A sheet still fixes a rotation, but it cannot tell
a point set from its mirror image through the sheet, so a left/right error fits almost as
well as the truth and positions away from the sheet are poorly constrained.
"""

MIN_VARIANCE_M2: Final = 1e-12
"""Floor of the isotropic measurement variance used for weighting: (1 micrometre) squared.

A fiducial declared with zero covariance would otherwise receive infinite weight.
"""

_RANK_RTOL: Final = 1e-12
"""Relative size below which a singular value of the cross-covariance counts as zero."""


@dataclass(frozen=True)
class RigidFit:
    """One weighted rigid least-squares solution.

    Attributes
    ----------
    T_dst_from_src:
        Rigid 4x4 transform mapping source points onto destination points, in metres.
    reflection_corrected:
        True when the best orthogonal match was a mirror image and the determinant
        correction was needed to return a rotation. On well-spread, correctly labelled
        fiducials this is false; true is a sign of mirrored or planar data.
    cross_covariance_singular_values:
        Singular values of the weighted cross-covariance, largest first, in square metres.
    similarity_scale_estimate:
        The isotropic scale a similarity fit would have chosen. It is reported only as a
        diagnostic of unit errors and is never applied.
    """

    T_dst_from_src: Matrix
    reflection_corrected: bool
    cross_covariance_singular_values: tuple[float, float, float]
    similarity_scale_estimate: float


def _as_points(values: ArrayLike, name: str) -> Matrix:
    array = require_finite(values, name=name)
    if array.ndim != 2 or array.shape[1] != 3:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"{name} has shape {array.shape}; expected (N, 3) positions in metres.",
            name,
            details={"shape": list(array.shape)},
        )
    return array


def _as_weights(weights: ArrayLike | None, count: int) -> Matrix:
    if weights is None:
        return np.ones(count)
    array = require_finite(weights, name="weights")
    if array.shape != (count,):
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"weights has shape {array.shape}; expected one weight for each of the {count} "
            "point pairs.",
            "weights",
            details={"shape": list(array.shape), "pairs": count},
        )
    if (array <= 0.0).any():
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"weights must be positive; the smallest is {float(array.min()):.6g}.",
            "weights",
            details={"smallest": float(array.min())},
        )
    return array


def kabsch(
    points_src_m: Matrix, points_dst_m: Matrix, weights: Matrix
) -> tuple[Matrix, bool, Matrix, float]:
    """Solve the weighted rigid fit for already validated arrays.

    Returns ``(T_dst_from_src, reflection_corrected, singular_values, scale_estimate)``.
    Raises ``numpy.linalg.LinAlgError`` when the decomposition does not converge.
    """
    total = float(weights.sum())
    centroid_src = (weights[:, None] * points_src_m).sum(axis=0) / total
    centroid_dst = (weights[:, None] * points_dst_m).sum(axis=0) / total
    centred_src = points_src_m - centroid_src
    centred_dst = points_dst_m - centroid_dst
    cross = (weights[:, None] * centred_src).T @ centred_dst
    u, singular, vt = np.linalg.svd(cross)
    determinant = float(np.linalg.det(vt.T @ u.T))
    correction = np.array([1.0, 1.0, 1.0 if determinant >= 0.0 else -1.0])
    rotation = (vt.T * correction) @ u.T
    T_dst_from_src = np.eye(4)
    T_dst_from_src[:3, :3] = rotation
    T_dst_from_src[:3, 3] = centroid_dst - rotation @ centroid_src
    source_variance = float((weights * (centred_src**2).sum(axis=1)).sum())
    scale = float((singular * correction).sum() / source_variance) if source_variance > 0 else 0.0
    return T_dst_from_src, determinant < 0.0, singular, scale


def fit_rigid_weighted(
    points_src_m: ArrayLike, points_dst_m: ArrayLike, weights: ArrayLike | None = None
) -> RigidFit:
    """Return the weighted least-squares rigid transform mapping source onto destination.

    Parameters
    ----------
    points_src_m, points_dst_m:
        ``(N, 3)`` positions in metres; row ``i`` of one corresponds to row ``i`` of the
        other. The frames are the caller's: the result maps the frame of ``points_src_m``
        into the frame of ``points_dst_m``.
    weights:
        ``N`` positive dimensionless weights; ``None`` means equal weights.

    Raises
    ------
    CortexNavError
        ``INVALID_INPUT`` for mismatched shapes or non-positive weights,
        ``NON_FINITE_VALUE`` for NaN or infinite entries, ``INSUFFICIENT_FIDUCIALS`` for
        fewer than three pairs, ``DEGENERATE_FIDUCIALS`` when the points are coincident or
        collinear so that no rotation is determined, and ``REGISTRATION_FAILED`` when the
        decomposition does not converge.

    This function applies no application-level quality rule (minimum of four pairs,
    coplanarity, residual limits); :func:`mri_robot_core.registration.register_points` does.
    """
    src = _as_points(points_src_m, "points_src_m")
    dst = _as_points(points_dst_m, "points_dst_m")
    if src.shape != dst.shape:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"{src.shape[0]} source points but {dst.shape[0]} destination points; every "
            "point needs its correspondence.",
            "points_dst_m",
            details={"source": int(src.shape[0]), "destination": int(dst.shape[0])},
        )
    if src.shape[0] < 3:
        raise CortexNavError(
            ErrorCode.INSUFFICIENT_FIDUCIALS,
            f"A rigid fit needs at least three point pairs; got {src.shape[0]}.",
            "points_src_m",
            details={"pairs": int(src.shape[0])},
        )
    w = _as_weights(weights, src.shape[0])
    try:
        T, corrected, singular, scale = kabsch(src, dst, w)
    except np.linalg.LinAlgError as exc:
        raise CortexNavError(
            ErrorCode.REGISTRATION_FAILED,
            f"The singular value decomposition of the cross-covariance failed: {exc}.",
            "points_src_m",
        ) from exc
    if singular[0] <= 0.0 or singular[1] <= _RANK_RTOL * singular[0]:
        raise CortexNavError(
            ErrorCode.DEGENERATE_FIDUCIALS,
            "The point pairs are coincident or collinear, so they do not determine a "
            f"rotation (cross-covariance singular values {singular[0]:.3g}, "
            f"{singular[1]:.3g}, {singular[2]:.3g} m^2).",
            "points_src_m",
            details={"cross_covariance_singular_values": singular.tolist()},
        )
    return RigidFit(
        T_dst_from_src=T,
        reflection_corrected=corrected,
        cross_covariance_singular_values=(
            float(singular[0]),
            float(singular[1]),
            float(singular[2]),
        ),
        similarity_scale_estimate=scale,
    )


def kabsch_batch(
    points_src_m: Matrix, points_dst_m: Matrix, weights: Matrix
) -> tuple[Matrix, Matrix]:
    """Solve many weighted rigid fits at once.

    ``points_src_m`` and ``points_dst_m`` have shape ``(B, N, 3)`` and ``weights`` shape
    ``(B, N)`` with non-negative entries (a zero weight removes a pair from that fit).
    Returns rotations of shape ``(B, 3, 3)`` and translations of shape ``(B, 3)``, in
    metres, each the same solution :func:`fit_rigid_weighted` gives for that batch entry.
    """
    total = weights.sum(axis=1, keepdims=True)
    centroid_src = np.einsum("bn,bnc->bc", weights, points_src_m) / total
    centroid_dst = np.einsum("bn,bnc->bc", weights, points_dst_m) / total
    centred_src = points_src_m - centroid_src[:, None, :]
    centred_dst = points_dst_m - centroid_dst[:, None, :]
    cross = np.einsum("bn,bni,bnj->bij", weights, centred_src, centred_dst)
    u, _, vt = np.linalg.svd(cross)
    v = np.swapaxes(vt, 1, 2)
    ut = np.swapaxes(u, 1, 2)
    determinant = np.linalg.det(v @ ut)
    correction = np.ones((weights.shape[0], 3))
    correction[:, 2] = np.where(determinant >= 0.0, 1.0, -1.0)
    rotation = (v * correction[:, None, :]) @ ut
    translation = centroid_dst - np.einsum("bij,bj->bi", rotation, centroid_src)
    return rotation, translation


# --------------------------------------------------------------------------------------
# Conditioning
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PointSetConditioning:
    """Shape and spread of one point set. Lengths are in metres.

    Attributes
    ----------
    count:
        Number of points.
    centroid_m:
        Unweighted centroid.
    principal_extents_m:
        RMS extents of the centred points along their principal axes, largest first: the
        singular values of the centred coordinate matrix divided by ``sqrt(count)``.
    collinearity_ratio:
        Second extent over the first; near zero for points on a line.
    coplanarity_ratio:
        Third extent over the first; near zero for points in a plane.
    rms_spread_m:
        RMS distance of the points from their centroid.
    min_separation_m:
        Smallest distance between two points, or ``None`` with fewer than two points.
    closest_pair:
        Indices of the two closest points, or ``None`` with fewer than two points.
    """

    count: int
    centroid_m: tuple[float, float, float]
    principal_extents_m: tuple[float, float, float]
    collinearity_ratio: float
    coplanarity_ratio: float
    rms_spread_m: float
    min_separation_m: float | None
    closest_pair: tuple[int, int] | None

    def as_dict(self) -> dict[str, Any]:
        """Return the measurements as JSON-ready values."""
        return {
            "count": self.count,
            "centroid_m": list(self.centroid_m),
            "principal_extents_m": list(self.principal_extents_m),
            "collinearity_ratio": self.collinearity_ratio,
            "coplanarity_ratio": self.coplanarity_ratio,
            "rms_spread_m": self.rms_spread_m,
            "min_separation_m": self.min_separation_m,
        }


def principal_extents(points_m: Matrix) -> Matrix:
    """Return the principal RMS extents of point sets, largest first, in metres.

    ``points_m`` has shape ``(..., N, 3)``; the result has shape ``(..., 3)``.
    """
    centred = points_m - points_m.mean(axis=-2, keepdims=True)
    scatter = np.swapaxes(centred, -1, -2) @ centred / points_m.shape[-2]
    eigenvalues = np.linalg.eigvalsh(scatter)[..., ::-1]
    extents: Matrix = np.sqrt(np.clip(eigenvalues, 0.0, None))
    return extents


def point_set_conditioning(points_m: ArrayLike) -> PointSetConditioning:
    """Measure the spread and shape of an ``(N, 3)`` point set given in metres.

    Raises ``CortexNavError`` for a wrong shape, an empty set or non-finite values.
    """
    points = _as_points(points_m, "points_m")
    count = int(points.shape[0])
    if count == 0:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            "points_m is empty; a point set needs at least one point to be measured.",
            "points_m",
        )
    extents = principal_extents(points)
    largest = float(extents[0])
    min_separation: float | None = None
    closest: tuple[int, int] | None = None
    if count >= 2:
        distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        distances[np.diag_indices(count)] = np.inf
        flat = int(np.argmin(distances))
        first, second = divmod(flat, count)
        closest = (min(first, second), max(first, second))
        min_separation = float(distances[first, second])
    centroid = points.mean(axis=0)
    return PointSetConditioning(
        count=count,
        centroid_m=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
        principal_extents_m=(largest, float(extents[1]), float(extents[2])),
        collinearity_ratio=float(extents[1] / largest) if largest > 0.0 else 0.0,
        coplanarity_ratio=float(extents[2] / largest) if largest > 0.0 else 0.0,
        rms_spread_m=float(np.sqrt((extents**2).sum())),
        min_separation_m=min_separation,
        closest_pair=closest,
    )


@dataclass(frozen=True)
class GeometryCriteria:
    """The numerical rule that rejects ill-conditioned fiducial configurations.

    With principal RMS extents ``s1 >= s2 >= s3`` of a point set (metres), the set is
    rejected when any of these holds:

    * ``s1 == 0``: every point coincides;
    * ``s2 / s1 < min_singular_ratio_collinear``: the points are collinear or nearly so;
    * ``s3 / s1 < min_singular_ratio_coplanar``: the points are coplanar or nearly so;
    * ``s3 < min_smallest_extent_m``: the set is too thin for a mirror-image error to be
      seen. A mirrored copy of a point set fits the original with an RMS residual of
      exactly ``2 * s3``, so this bound is what makes a left/right error exceed the
      residual limit. :func:`mri_robot_core.registration.register_points` sets it to the
      residual limit, so a mirrored set leaves at least twice the allowed residual.
    """

    min_singular_ratio_collinear: float = DEFAULT_MIN_SINGULAR_RATIO_COLLINEAR
    min_singular_ratio_coplanar: float = DEFAULT_MIN_SINGULAR_RATIO_COPLANAR
    min_smallest_extent_m: float = 0.0

    def as_dict(self) -> dict[str, float]:
        """Return the thresholds as JSON-ready values."""
        return {
            "min_singular_ratio_collinear": self.min_singular_ratio_collinear,
            "min_singular_ratio_coplanar": self.min_singular_ratio_coplanar,
            "min_smallest_extent_m": self.min_smallest_extent_m,
        }

    def degenerate_mask(self, extents_m: Matrix) -> NDArray[np.bool_]:
        """Apply the rule to principal extents of shape ``(..., 3)``; true means rejected."""
        s1, s2, s3 = extents_m[..., 0], extents_m[..., 1], extents_m[..., 2]
        mask: NDArray[np.bool_] = (
            (s1 <= 0.0)
            | (s2 < self.min_singular_ratio_collinear * s1)
            | (s3 < self.min_singular_ratio_coplanar * s1)
            | (s3 < self.min_smallest_extent_m)
        )
        return mask

    def collinear_mask(self, extents_m: Matrix) -> NDArray[np.bool_]:
        """True where the points are coincident or collinear; used for minimal samples."""
        s1, s2 = extents_m[..., 0], extents_m[..., 1]
        mask: NDArray[np.bool_] = (s1 <= 0.0) | (s2 < self.min_singular_ratio_collinear * s1)
        return mask

    def problem(self, conditioning: PointSetConditioning, *, what: str) -> tuple[str, str] | None:
        """Return ``(kind, explanation)`` when ``conditioning`` is rejected, else ``None``.

        ``kind`` is ``coincident``, ``collinear``, ``coplanar`` or ``thin``; ``what`` names
        the point set in the explanation (for example ``"image fiducials"``).
        """
        s1, s2, s3 = conditioning.principal_extents_m
        extents = f"principal RMS extents {format_mm(s1)}, {format_mm(s2)}, {format_mm(s3)}"
        if s1 <= 0.0:
            return "coincident", f"The {what} all lie at one position."
        if s2 < self.min_singular_ratio_collinear * s1:
            return (
                "collinear",
                f"The {what} are collinear or nearly so: {extents}; the second-to-first "
                f"ratio is {conditioning.collinearity_ratio:.3g} and must be at least "
                f"{self.min_singular_ratio_collinear:.3g}.",
            )
        if s3 < self.min_singular_ratio_coplanar * s1:
            return (
                "coplanar",
                f"The {what} are coplanar or nearly so: {extents}; the third-to-first "
                f"ratio is {conditioning.coplanarity_ratio:.3g} and must be at least "
                f"{self.min_singular_ratio_coplanar:.3g}.",
            )
        if s3 < self.min_smallest_extent_m:
            return (
                "thin",
                f"The {what} are too thin: {extents}; the smallest extent must be at least "
                f"{format_mm(self.min_smallest_extent_m)} for a mirror-image error to "
                "exceed the residual limit.",
            )
        return None


# --------------------------------------------------------------------------------------
# Weights
# --------------------------------------------------------------------------------------


def _mean_axis_variance(pair: FiducialPair) -> float | None:
    """Return the isotropic variance of one pair in square metres, or ``None`` without one."""
    covariances = [
        point.covariance_m2
        for point in (pair.image_point, pair.phantom_point)
        if point.covariance_m2 is not None
    ]
    if not covariances:
        return None
    traces = [float(np.trace(np.array(covariance, dtype=np.float64))) for covariance in covariances]
    return sum(traces) / 3.0


def pair_weights(
    pairs: Sequence[FiducialPair], *, use_covariance: bool = True
) -> tuple[Matrix, str]:
    """Return the least-squares weight of each pair, normalised to a mean of one.

    The rule, in full:

    * Every pair starts from its own dimensionless ``weight``.
    * A fiducial may carry a 3x3 measurement covariance in the axes of its frame. The error
      of a pair is the difference of its two measurements, with covariance
      ``C_phantom + R C_image R^T``. Its trace does not depend on the unknown rotation
      ``R``, so the pair's **isotropic variance** is taken as
      ``(trace(C_image) + trace(C_phantom)) / 3``, the mean variance per axis, with a
      missing covariance on one side counted as zero. The anisotropy of the covariance is
      not used: the closed-form solution needs scalar weights.
    * When ``use_covariance`` is true and every pair has a covariance on at least one side,
      the weight is ``pair.weight / max(variance, MIN_VARIANCE_M2)``.
    * When only some pairs have a covariance, the variances are not comparable with the
      plain weights, so all covariances are ignored and only ``pair.weight`` is used.

    Returns ``(weights, mode)`` where ``mode`` is ``pair_weight_over_isotropic_variance``,
    ``pair_weight_only``, ``covariance_ignored_incomplete`` or ``covariance_disabled``.
    """
    base = np.array([pair.weight for pair in pairs], dtype=np.float64)
    if not np.isfinite(base).all() or (base <= 0.0).any():
        bad = next(pair for pair, value in zip(pairs, base, strict=True) if not value > 0.0)
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"Fiducial pair {bad.id!r} has weight {bad.weight!r}; weights must be positive "
            "and finite.",
            f"fiducial_pair:{bad.id}",
        )
    variances = [_mean_axis_variance(pair) for pair in pairs]
    known = [variance for variance in variances if variance is not None]
    if not known:
        mode = "pair_weight_only"
        weights = base
    elif not use_covariance:
        mode = "covariance_disabled"
        weights = base
    elif len(known) < len(variances):
        mode = "covariance_ignored_incomplete"
        weights = base
    else:
        mode = "pair_weight_over_isotropic_variance"
        weights = base / np.maximum(np.array(known, dtype=np.float64), MIN_VARIANCE_M2)
    normalised: Matrix = weights / weights.mean() if weights.size else weights
    return normalised, mode
