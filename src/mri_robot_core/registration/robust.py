"""Robust selection and diagnostics for point registration.

These functions work on ``(N, 3)`` arrays in metres: image-frame positions and their phantom
counterparts, row for row. They decide nothing about validity; they measure, and
:mod:`mri_robot_core.registration.points` turns the measurements into a status.

* :func:`ransac_consensus` finds the largest set of pairs that agree with one rigid
  transform and refits it.
* :func:`scale_diagnosis` compares the sizes of the two point sets, which a rigid transform
  must keep equal; a ratio near 1000 is a millimetre/metre mistake.
* :func:`suspected_swaps` finds pairs whose identities look exchanged.
* :func:`handedness_check` measures how well a mirror image would fit.

None of them changes the data or the model: scale is never estimated, a reflection is never
returned and a swap is never applied.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from mri_robot_core.coordinates import Matrix
from mri_robot_core.registration.rigid import GeometryCriteria, kabsch, principal_extents

__all__ = [
    "SCALE_MISMATCH_TOLERANCE",
    "SWAP_CANDIDATE_LIMIT",
    "UNIT_ERROR_FACTOR",
    "UNIT_ERROR_FACTOR_BAND",
    "RansacResult",
    "fit_fre",
    "handedness_check",
    "ransac_consensus",
    "residual_vectors",
    "rms_length",
    "scale_diagnosis",
    "suspected_swaps",
    "unit_error_sentence",
]

UNIT_ERROR_FACTOR: Final = 1000.0
"""Ratio of spreads that a millimetre/metre mistake produces."""

UNIT_ERROR_FACTOR_BAND: Final = 3.0
"""A spread ratio within this factor of 1000 (or of 1/1000) is reported as a unit error.

Noise and a few gross outliers change the ratio of spreads by far less than a factor of
three, and no other plausible mistake lands between 333 and 3000.
"""

SCALE_MISMATCH_TOLERANCE: Final = 1.2
"""A spread ratio beyond this factor from one is mentioned as a size mismatch."""

SWAP_CANDIDATE_LIMIT: Final = 32
"""Largest number of pairs examined for swapped identities (those with the largest
residuals are kept). The check costs two fits for each two-element subset."""


def residual_vectors(T_phantom_from_image: Matrix, image_m: Matrix, phantom_m: Matrix) -> Matrix:
    """Return ``phantom - T @ image`` for every pair, shape ``(N, 3)``, in metres."""
    mapped = image_m @ T_phantom_from_image[:3, :3].T + T_phantom_from_image[:3, 3]
    vectors: Matrix = phantom_m - mapped
    return vectors


def rms_length(vectors: Matrix) -> float:
    """Root mean square length of the rows of ``vectors``, in their unit; zero when empty."""
    return float(np.sqrt((vectors**2).sum(axis=1).mean())) if vectors.size else 0.0


def fit_fre(image_m: Matrix, phantom_m: Matrix, weights: Matrix) -> float:
    """Unweighted RMS residual, in metres, of the weighted rigid fit to the given pairs."""
    T_phantom_from_image, _, _, _ = kabsch(image_m, phantom_m, weights)
    return rms_length(residual_vectors(T_phantom_from_image, image_m, phantom_m))


def scale_diagnosis(spread_image_m: float, spread_phantom_m: float) -> dict[str, Any]:
    """Compare the sizes of the two point sets; a rigid transform keeps them equal."""
    ratio = spread_phantom_m / spread_image_m
    verdict = "consistent"
    for factor, name in (
        (UNIT_ERROR_FACTOR, "phantom_1000x_larger"),
        (1.0 / UNIT_ERROR_FACTOR, "phantom_1000x_smaller"),
    ):
        if factor / UNIT_ERROR_FACTOR_BAND <= ratio <= factor * UNIT_ERROR_FACTOR_BAND:
            verdict = name
    if verdict == "consistent" and not (
        1.0 / SCALE_MISMATCH_TOLERANCE <= ratio <= SCALE_MISMATCH_TOLERANCE
    ):
        verdict = "size_mismatch"
    return {
        "rms_spread_image_m": spread_image_m,
        "rms_spread_phantom_m": spread_phantom_m,
        "spread_ratio_phantom_over_image": ratio,
        "verdict": verdict,
        "unit_error_suspected": verdict.startswith("phantom_1000x"),
    }


def unit_error_sentence(scale: Mapping[str, Any]) -> str:
    """Describe a suspected unit error from the result of :func:`scale_diagnosis`."""
    ratio = float(scale["spread_ratio_phantom_over_image"])
    return (
        f"The phantom fiducials span {ratio:.4g} times the image fiducials (RMS spread "
        f"{scale['rms_spread_phantom_m']:.6g} m against {scale['rms_spread_image_m']:.6g} m). "
        "A factor near 1000 is the pattern of a millimetre/metre unit error. Scale is never "
        "estimated: convert both point sets to metres and register again."
    )


@dataclass(frozen=True)
class RansacResult:
    """Result of the robust consensus search.

    ``inlier_mask`` marks the pairs of the final consensus set and ``T_phantom_from_image``
    is the weighted fit to exactly those pairs. Both are ``None`` when every random sample
    was collinear and no hypothesis could be formed. ``diagnostics`` records the seed, the
    threshold, the iteration count, the winning sample and a digest of every sample drawn.
    """

    inlier_mask: NDArray[np.bool_] | None
    T_phantom_from_image: Matrix | None
    diagnostics: dict[str, Any]


def _squared_residuals(T_phantom_from_image: Matrix, image_m: Matrix, phantom_m: Matrix) -> Matrix:
    squared: Matrix = (residual_vectors(T_phantom_from_image, image_m, phantom_m) ** 2).sum(axis=1)
    return squared


def _refine_consensus(
    image_m: Matrix,
    phantom_m: Matrix,
    weights: Matrix,
    mask: NDArray[np.bool_],
    threshold_sq: float,
    max_rounds: int,
) -> tuple[NDArray[np.bool_], Matrix | None, int, bool]:
    """Refit the consensus set and reclassify every pair until the set stops changing.

    Returns ``(mask, T_phantom_from_image, rounds, converged)``. The transform is always the
    fit to exactly the returned mask; it is ``None`` when fewer than three pairs remain.
    """
    T_phantom_from_image: Matrix | None = None
    rounds = 0
    while rounds < max_rounds and mask.sum() >= 3:
        rounds += 1
        T_phantom_from_image, _, _, _ = kabsch(image_m[mask], phantom_m[mask], weights[mask])
        updated: NDArray[np.bool_] = (
            _squared_residuals(T_phantom_from_image, image_m, phantom_m) <= threshold_sq
        )
        if bool((updated == mask).all()):
            return mask, T_phantom_from_image, rounds, True
        mask = updated
    if mask.sum() >= 3:
        T_phantom_from_image, _, _, _ = kabsch(image_m[mask], phantom_m[mask], weights[mask])
    else:
        T_phantom_from_image = None
    return mask, T_phantom_from_image, rounds, False


def ransac_consensus(
    image_m: Matrix,
    phantom_m: Matrix,
    weights: Matrix,
    ids: Sequence[str],
    *,
    threshold_m: float,
    iterations: int,
    seed: int,
    sample_size: int,
    refinement_rounds: int,
    criteria: GeometryCriteria,
) -> RansacResult:
    """Random sample consensus followed by refit-and-reclassify on the consensus set.

    Each of the ``iterations`` draws ``sample_size`` distinct pairs with a NumPy
    ``default_rng`` seeded with ``seed``, fits them, and scores the hypothesis by the
    truncated cost ``sum(min(r_i^2, threshold_m^2))`` over all pairs. The lowest cost wins;
    on a tie the earlier sample is kept. Collinear samples are skipped and counted. All
    iterations are always run, so the same seed gives the same samples and the same result.

    The pairs within ``threshold_m`` of the winning hypothesis form the first consensus set.
    It is then refitted with the weights and every pair is reclassified, for at most
    ``refinement_rounds`` rounds or until the set no longer changes.
    """
    count = len(ids)
    threshold_sq = threshold_m**2
    rng = np.random.default_rng(seed)
    digest = hashlib.sha256()
    best_cost = np.inf
    best_T: Matrix | None = None
    best_sample: NDArray[np.int64] | None = None
    best_iteration = -1
    degenerate_samples = 0
    for iteration in range(iterations):
        sample = np.sort(rng.choice(count, size=sample_size, replace=False)).astype(np.int64)
        digest.update(sample.tobytes())
        extents = np.stack(
            [principal_extents(image_m[sample]), principal_extents(phantom_m[sample])]
        )
        if criteria.collinear_mask(extents).any():
            degenerate_samples += 1
            continue
        T_sample, _, _, _ = kabsch(image_m[sample], phantom_m[sample], weights[sample])
        squared = _squared_residuals(T_sample, image_m, phantom_m)
        cost = float(np.minimum(squared, threshold_sq).sum())
        if cost < best_cost:
            best_cost, best_T, best_sample, best_iteration = cost, T_sample, sample, iteration
    diagnostics: dict[str, Any] = {
        "seed": seed,
        "threshold_m": threshold_m,
        "iterations": iterations,
        "sample_size": sample_size,
        "degenerate_samples": degenerate_samples,
        "sample_sequence_sha256": digest.hexdigest(),
        "score": "sum of min(residual^2, threshold^2) over included pairs",
    }
    if best_T is None or best_sample is None:
        diagnostics["outcome"] = "every sample was collinear"
        return RansacResult(None, None, diagnostics)
    first: NDArray[np.bool_] = _squared_residuals(best_T, image_m, phantom_m) <= threshold_sq
    mask, T_refined, rounds, converged = _refine_consensus(
        image_m, phantom_m, weights, first, threshold_sq, refinement_rounds
    )
    diagnostics.update(
        best_iteration=best_iteration,
        best_sample_ids=[ids[index] for index in best_sample],
        best_cost_m2=best_cost,
        consensus_size_before_refinement=int(first.sum()),
        refinement_rounds=rounds,
        refinement_converged=converged,
        consensus_size=int(mask.sum()),
        consensus_ids=[pair_id for pair_id, inside in zip(ids, mask, strict=True) if inside],
    )
    return RansacResult(mask, T_refined, diagnostics)


def suspected_swaps(
    image_m: Matrix,
    phantom_m: Matrix,
    weights: Matrix,
    ids: Sequence[str],
    fit_mask: NDArray[np.bool_],
    residual_m: Matrix,
    ratio: float,
) -> list[dict[str, Any]]:
    """Find two-pair identity swaps that would sharply lower the residual.

    For every two pairs ``i`` and ``j``, the fit is repeated on the pairs used in the
    estimate together with ``i`` and ``j``, once as given and once with their phantom points
    exchanged. The swap is reported when the exchanged FRE is at most ``ratio`` times the FRE
    as given. Nothing is changed in the data.
    """
    order = np.argsort(-residual_m, kind="stable")[:SWAP_CANDIDATE_LIMIT]
    candidates = sorted(int(index) for index in order)
    as_given: dict[bytes, float] = {}
    found: list[dict[str, Any]] = []
    for first, second in combinations(candidates, 2):
        subset = fit_mask.copy()
        subset[[first, second]] = True
        key = subset.tobytes()
        if key not in as_given:
            as_given[key] = fit_fre(image_m[subset], phantom_m[subset], weights[subset])
        fre_given = as_given[key]
        exchanged = phantom_m.copy()
        exchanged[[first, second]] = phantom_m[[second, first]]
        fre_swapped = fit_fre(image_m[subset], exchanged[subset], weights[subset])
        if fre_given > 0.0 and fre_swapped <= ratio * fre_given:
            found.append(
                {
                    "pair_ids": [ids[first], ids[second]],
                    "fre_as_given_m": fre_given,
                    "fre_if_swapped_m": fre_swapped,
                }
            )
    found.sort(key=lambda item: item["fre_if_swapped_m"] / item["fre_as_given_m"])
    return found


def handedness_check(
    image_m: Matrix, phantom_m: Matrix, weights: Matrix, fre_m: float
) -> dict[str, Any]:
    """Check whether a mirror image of the image points would fit much better.

    The image points are mirrored through the plane ``x = 0`` and fitted again with a proper
    rotation. Mirroring followed by any rotation reaches every improper orthogonal map, so
    this measures the best mirror-image fit without ever returning one.
    """
    mirrored = image_m * np.array([-1.0, 1.0, 1.0])
    mirrored_fre = fit_fre(mirrored, phantom_m, weights)
    return {
        "fre_if_mirrored_m": mirrored_fre,
        "reflection_suspected": bool(fre_m > 0.0 and mirrored_fre <= 0.5 * fre_m),
    }
