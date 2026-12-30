"""Bootstrap dispersion of target positions estimated through a point registration.

The fiducial pairs of a fit are resampled with replacement, the weighted rigid fit is
repeated on each resample, and every target is mapped through each refitted transform. The
spread of the mapped positions is summarised per target.

What this is and is not
-----------------------
The summary is a **model-dependent dispersion**. It describes how much the estimate moves
when the same fiducials are reweighted at random. It is not a validated confidence interval
and it is not target registration error:

* with few fiducials the resamples repeat pairs, so the spread is usually smaller than the
  true sampling variability of the estimate;
* it sees only what the fiducial residuals show. A bias shared by all fiducials (a wrong
  phantom model, a systematic localisation offset) is invisible to it;
* after a robust fit it resamples the inliers only and does not repeat the outlier
  rejection.

:func:`mri_robot_core.registration.coverage.measure_bootstrap_coverage` measures how often
the true position falls inside the reported radius on synthetic data.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
from numpy.typing import ArrayLike

from mri_robot_core.coordinates import Matrix, require_finite
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import (
    FRAME_PHANTOM,
    BootstrapSummary,
    BootstrapTargetSummary,
    FiducialPair,
    Point,
)
from mri_robot_core.registration._common import duplicates, positions_m, require_frame
from mri_robot_core.registration.rigid import GeometryCriteria, kabsch_batch, pair_weights

__all__ = ["BOOTSTRAP_METHOD", "bootstrap_target_dispersion"]

BOOTSTRAP_METHOD: Final = "pairs resampled with replacement, weighted rigid refit"
"""Label stored with every bootstrap summary."""

_CHUNK: Final = 4096
"""Resamples solved per batch, to bound memory."""


def _multiset_extents(points_m: Matrix, counts: Matrix) -> Matrix:
    """Principal RMS extents of resampled point sets, shape ``(B, 3)``, largest first.

    ``points_m`` is ``(N, 3)`` and ``counts`` is ``(B, N)``: how often each point was drawn.
    """
    total = counts.sum(axis=1, keepdims=True)
    mean = counts @ points_m / total
    centred = points_m[None, :, :] - mean[:, None, :]
    scatter = np.einsum("bn,bni,bnj->bij", counts, centred, centred) / total[:, :, None]
    eigenvalues = np.linalg.eigvalsh(scatter)[:, ::-1]
    extents: Matrix = np.sqrt(np.clip(eigenvalues, 0.0, None))
    return extents


def _resample_counts(rng: np.random.Generator, samples: int, count: int) -> Matrix:
    """Draw ``samples`` resamples of ``count`` indices with replacement, as draw counts."""
    indices = rng.integers(0, count, size=(samples, count))
    counts = np.zeros((samples, count))
    np.add.at(counts, (np.arange(samples)[:, None], indices), 1.0)
    return counts


def bootstrap_target_dispersion(
    pairs: Sequence[FiducialPair],
    targets: Sequence[Point],
    *,
    samples: int,
    seed: int,
    weights: ArrayLike | None = None,
    criteria: GeometryCriteria | None = None,
) -> BootstrapSummary:
    """Summarise how target positions vary when the fiducial pairs are resampled.

    Parameters
    ----------
    pairs:
        The pairs a registration was fitted to (its inliers), image points in one image
        frame and phantom points in ``phantom``, in metres.
    targets:
        Points in the same image frame. They are mapped into ``phantom``.
    samples:
        Number of resamples to draw.
    seed:
        Seed of the NumPy ``default_rng`` that draws the resamples. The same seed, pairs
        and targets give the same summary.
    weights:
        Least-squares weight of each pair. ``None`` applies the rule of
        :func:`~mri_robot_core.registration.rigid.pair_weights`.
    criteria:
        Conditioning rule applied to every resample. A resample that fails it (for example
        one that drew only coplanar fiducials) is skipped and counted: ``samples_used`` is
        then lower than ``samples_requested``.

    Returns
    -------
    BootstrapSummary
        For each target, in ``phantom`` and metres: the mean position, the 3x3 covariance,
        the RMS distance from the mean and the 95th percentile of that distance.

    Raises
    ------
    CortexNavError
        ``INSUFFICIENT_FIDUCIALS`` with fewer than three pairs, ``FRAME_MISMATCH`` for
        points outside the expected frames, ``INVALID_INPUT`` for a bad argument, and
        ``DEGENERATE_FIDUCIALS`` when fewer than two resamples were usable.
    """
    pairs = tuple(pairs)
    targets = tuple(targets)
    if samples < 1:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The number of bootstrap samples must be at least 1; got {samples}.",
            "samples",
        )
    if seed < 0:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT, f"The bootstrap seed must not be negative; got {seed}.", "seed"
        )
    if len(pairs) < 3:
        raise CortexNavError(
            ErrorCode.INSUFFICIENT_FIDUCIALS,
            f"A bootstrap needs at least three fitted pairs; got {len(pairs)}.",
            "pairs",
        )
    repeated = duplicates([target.id for target in targets])
    if repeated:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"Duplicate target id(s): {', '.join(repeated)}.",
            f"target:{repeated[0]}",
        )
    image_frame = pairs[0].image_point.frame
    require_frame([pair.image_point for pair in pairs], image_frame, what="Image fiducials")
    require_frame([pair.phantom_point for pair in pairs], FRAME_PHANTOM, what="Phantom fiducials")
    require_frame(targets, image_frame, what="Bootstrap targets")
    image_m = positions_m([pair.image_point for pair in pairs], name="image fiducials")
    phantom_m = positions_m([pair.phantom_point for pair in pairs], name="phantom fiducials")
    targets_m = positions_m(targets, name="bootstrap targets")
    if weights is None:
        pair_weight, _ = pair_weights(pairs)
    else:
        pair_weight = require_finite(weights, name="weights")
        if pair_weight.shape != (len(pairs),) or (pair_weight <= 0.0).any():
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"weights must hold one positive value for each of the {len(pairs)} pairs.",
                "weights",
            )
    rule = criteria or GeometryCriteria()
    rng = np.random.default_rng(seed)
    mapped_chunks: list[Matrix] = []
    for start in range(0, samples, _CHUNK):
        counts = _resample_counts(rng, min(_CHUNK, samples - start), len(pairs))
        usable = ~(
            rule.degenerate_mask(_multiset_extents(image_m, counts))
            | rule.degenerate_mask(_multiset_extents(phantom_m, counts))
        )
        counts = counts[usable]
        if counts.shape[0] == 0:
            continue
        rotation, translation = kabsch_batch(
            np.broadcast_to(image_m, (counts.shape[0], *image_m.shape)),
            np.broadcast_to(phantom_m, (counts.shape[0], *phantom_m.shape)),
            counts * pair_weight[None, :],
        )
        mapped_chunks.append(
            np.einsum("bij,mj->bmi", rotation, targets_m) + translation[:, None, :]
        )
    used = sum(chunk.shape[0] for chunk in mapped_chunks)
    if used < 2:
        raise CortexNavError(
            ErrorCode.DEGENERATE_FIDUCIALS,
            f"Only {used} of {samples} bootstrap resamples were well conditioned; the spread "
            "of the target estimates cannot be measured from them.",
            "pairs",
            details={"samples_requested": samples, "samples_used": used},
        )
    mapped = np.concatenate(mapped_chunks, axis=0)
    summaries = []
    for index, target in enumerate(targets):
        positions = mapped[:, index, :]
        mean = positions.mean(axis=0)
        centred = positions - mean
        covariance = centred.T @ centred / (used - 1)
        covariance = 0.5 * (covariance + covariance.T)
        radius = np.linalg.norm(centred, axis=1)
        summaries.append(
            BootstrapTargetSummary(
                target_id=target.id,
                frame=FRAME_PHANTOM,
                mean_position_m=tuple(float(value) for value in mean),
                covariance_m2=tuple(tuple(float(value) for value in row) for row in covariance),
                rms_radius_m=float(np.sqrt((radius**2).mean())),
                p95_radius_m=float(np.percentile(radius, 95.0)),
            )
        )
    return BootstrapSummary(
        method=BOOTSTRAP_METHOD,
        seed=seed,
        samples_requested=samples,
        samples_used=used,
        targets=tuple(summaries),
    )
