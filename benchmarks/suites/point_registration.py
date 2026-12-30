"""Point registration: error at held-out targets, from a transform the suite chose.

The phantom's designed fiducials and targets are read from its design file. The suite
places them in an image frame with the true ``T_phantom_from_image`` of the benchmark
manifest, adds what the case calls for (measurement noise, gross outliers) to the image
side of the fiducials, and hands the pairs to the registration. The registration never
sees the targets or the true transform.

The error is then measured here: the returned ``T_phantom_from_image`` is applied to the
true image positions of the targets, which took no part in the fit, and compared with
their designed phantom positions. This is target registration error at independent
points. The fiducial residual the registration reports about itself is recorded beside it
and plays no part in any gate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from benchmarks import metrics
from benchmarks.context import SuiteContext, SuiteOutput
from benchmarks.manifest import REPOSITORY_ROOT, DegenerateCase
from benchmarks.metrics import Array
from mri_robot_core.models import (
    FRAME_IMAGE_REFERENCE,
    FRAME_PHANTOM,
    Fiducial,
    FiducialPair,
    PointRegistrationMethod,
)
from mri_robot_core.registration import (
    PointRegistrationOutcome,
    default_point_registration_parameters,
    register_points,
)
from mri_robot_core.reporting import REGISTRATION_FILE, RegistrationRow

__all__ = ["PhantomDesign", "build_pairs", "load_design", "run"]

_DESIGN_FILE: Final = REPOSITORY_ROOT / "fixtures" / "manifests" / "phantom_default.json"
_NOISE_STREAM: Final = 1
_OUTLIER_STREAM: Final = 2
_LINE_DIRECTION: Final = np.array([0.42, -0.31, 0.85])
_PLANE_NORMAL: Final = np.array([0.36, 0.48, 0.8])
_LINE_STEP_M: Final = 0.03


@dataclass(frozen=True)
class PhantomDesign:
    """Designed landmark positions in the phantom frame, metres."""

    fiducial_ids: tuple[str, ...]
    fiducials_m: Array
    target_ids: tuple[str, ...]
    targets_m: Array


def load_design() -> PhantomDesign:
    """Read the designed fiducials and targets of the default phantom from its design file."""
    document = json.loads(_DESIGN_FILE.read_text(encoding="utf-8"))
    return PhantomDesign(
        tuple(item["id"] for item in document["fiducials"]),
        np.array([item["position_m"] for item in document["fiducials"]], dtype=np.float64),
        tuple(item["id"] for item in document["targets"]),
        np.array([item["position_m"] for item in document["targets"]], dtype=np.float64),
    )


def build_pairs(ids: tuple[str, ...], image_m: Array, phantom_m: Array) -> list[FiducialPair]:
    """Fiducial pairs from matching rows of image and phantom positions, in metres."""
    pairs = []
    for identifier, image, phantom in zip(ids, image_m, phantom_m, strict=True):
        pairs.append(
            FiducialPair(
                id=f"pair-{identifier}",
                label=identifier,
                image_point=Fiducial(
                    id=f"image-{identifier}",
                    label=identifier,
                    frame=FRAME_IMAGE_REFERENCE,
                    position_m=tuple(float(value) for value in image),
                    provenance="benchmark fixture",
                ),
                phantom_point=Fiducial(
                    id=f"phantom-{identifier}",
                    label=identifier,
                    frame=FRAME_PHANTOM,
                    position_m=tuple(float(value) for value in phantom),
                    provenance="phantom design",
                ),
            )
        )
    return pairs


@dataclass(frozen=True)
class _Truth:
    """The true transform and the targets on both sides of it."""

    T_phantom_from_image: Array
    T_image_from_phantom: Array
    targets_phantom_m: Array
    targets_image_m: Array


def _row(
    group: str,
    case_id: str,
    outcome: PointRegistrationOutcome,
    truth: _Truth,
    *,
    seed: int | None,
    noise_sigma_m: float | None,
    detail: str = "",
) -> RegistrationRow:
    """Measure one outcome against the truth and return its table row."""
    result = outcome.result
    transform = outcome.T_phantom_from_image
    error = outcome.error()
    measured: dict[str, Any] = {}
    if transform is not None:
        estimate = np.array(transform.matrix, dtype=np.float64)
        errors = metrics.distances(
            metrics.apply(estimate, truth.targets_image_m), truth.targets_phantom_m
        )
        centre_image = truth.targets_image_m.mean(axis=0, keepdims=True)
        measured = {
            "tre_count": len(errors),
            "tre_rms_m": metrics.rms(errors),
            "tre_median_m": metrics.median(errors),
            "tre_max_m": float(errors.max()),
            "rotation_error_rad": metrics.rotation_difference(estimate, truth.T_phantom_from_image),
            "translation_error_m": float(
                metrics.distances(
                    metrics.apply(estimate, centre_image),
                    metrics.apply(truth.T_phantom_from_image, centre_image),
                )[0]
            ),
        }
    return RegistrationRow(
        kind="point",
        group=group,
        case_id=case_id,
        seed=seed,
        method=result.parameters.method.value,
        status=result.status.value,
        failure_code=error.code.value if error is not None else "",
        transform_returned=transform is not None,
        pair_count=len(outcome.pairs),
        inlier_count=len(result.inlier_ids),
        outlier_count=len(result.outlier_ids),
        fre_rms_m=result.fre_rms_m,
        noise_sigma_m=noise_sigma_m,
        wall_time_s=outcome.elapsed_s,
        detail=detail or result.status_detail,
        **measured,
    )


def _fit(
    pairs: list[FiducialPair], method: PointRegistrationMethod, seed: int = 0
) -> PointRegistrationOutcome:
    parameters = default_point_registration_parameters(method, ransac_seed=seed)
    return register_points(pairs, parameters, registration_id="benchmark")


def _degenerate_points(case: DegenerateCase, rng: np.random.Generator) -> Array:
    """Phantom-frame positions of a degenerate fiducial set, in metres."""
    line = _LINE_DIRECTION / np.linalg.norm(_LINE_DIRECTION)
    start = np.array([-0.06, 0.03, -0.04])
    count = case.point_count
    if case.shape == "line":
        on_line: Array = start + _LINE_STEP_M * np.arange(count)[:, None] * line
        return on_line
    if case.shape == "line_with_outliers":
        # All but two points on the line; the last two well off it, so the set as a whole
        # is not degenerate. Their image positions are then made grossly wrong.
        on_line = start + _LINE_STEP_M * np.arange(count - 2)[:, None] * line
        off_line = np.array([[0.03, 0.05, 0.01], [-0.02, -0.04, 0.06]])
        return np.vstack([on_line, off_line])
    if case.shape == "one_point":
        return np.tile(np.array([0.021, -0.034, 0.047]), (count, 1))
    if case.shape == "three_points":
        return np.array([[0.05, 0.01, 0.02], [-0.04, 0.06, 0.01], [0.0, -0.05, 0.06]])
    normal = _PLANE_NORMAL / np.linalg.norm(_PLANE_NORMAL)
    u = np.cross(normal, [0.0, 0.0, 1.0])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    coefficients = rng.uniform(-0.07, 0.07, (count, 2))
    in_plane: Array = (
        np.array([0.004, -0.006, 0.02]) + coefficients[:, :1] * u + coefficients[:, 1:] * v
    )
    return in_plane


def _degenerate_row(case: DegenerateCase, truth: _Truth) -> RegistrationRow:
    rng = np.random.default_rng(case.seed)
    phantom = _degenerate_points(case, rng)
    image = metrics.apply(truth.T_image_from_phantom, phantom)
    image = image + case.noise_sigma_m * rng.standard_normal(image.shape)
    if case.shape == "line_with_outliers":
        # The last two points are thrown far off the line; what agrees is still a line.
        image[-2:] += rng.uniform(0.02, 0.04, (2, 3)) * rng.choice([-1.0, 1.0], (2, 3))
    ids = tuple(f"D{index + 1:02d}" for index in range(len(phantom)))
    outcome = _fit(build_pairs(ids, image, phantom), PointRegistrationMethod(case.method))
    return _row(
        "degenerate",
        case.id,
        outcome,
        truth,
        seed=case.seed,
        noise_sigma_m=case.noise_sigma_m,
        detail=f"{case.description}. {outcome.result.status_detail}",
    )


def run(context: SuiteContext) -> SuiteOutput:
    """Run the point registration cases and return their rows."""
    settings = context.manifest.point_registration
    design = load_design()
    T_phantom_from_image = settings.T_phantom_from_image.matrix()
    T_image_from_phantom = np.asarray(
        metrics.invert_extended(T_phantom_from_image), dtype=np.float64
    )
    truth = _Truth(
        T_phantom_from_image,
        T_image_from_phantom,
        design.targets_m,
        metrics.apply(T_image_from_phantom, design.targets_m),
    )
    fiducials_image = metrics.apply(T_image_from_phantom, design.fiducials_m)
    wls, ransac = (
        PointRegistrationMethod.WEIGHTED_LEAST_SQUARES,
        PointRegistrationMethod.RANSAC_WEIGHTED_REFINEMENT,
    )
    rows: list[RegistrationRow] = []

    exact = build_pairs(design.fiducial_ids, fiducials_image, design.fiducials_m)
    for method in (wls, ransac):
        rows.append(
            _row(
                "noiseless",
                f"noiseless-{method.value}",
                _fit(exact, method),
                truth,
                seed=None,
                noise_sigma_m=0.0,
            )
        )

    seeds = settings.quick_seeds if context.quick else settings.seeds
    sigma = settings.noise_sigma_m
    for seed in seeds:
        rng = np.random.default_rng([seed, _NOISE_STREAM])
        noisy = fiducials_image + sigma * rng.standard_normal(fiducials_image.shape)
        outcome = _fit(build_pairs(design.fiducial_ids, noisy, design.fiducials_m), wls)
        rows.append(_row("noisy", f"noisy-{seed}", outcome, truth, seed=seed, noise_sigma_m=sigma))

    outliers = settings.outliers
    chosen = [design.fiducial_ids.index(identifier) for identifier in outliers.fiducial_ids]
    for seed in seeds:
        rng = np.random.default_rng([seed, _OUTLIER_STREAM])
        image = fiducials_image[chosen] + sigma * rng.standard_normal((len(chosen), 3))
        moved = sorted(rng.choice(len(chosen), outliers.outlier_count, replace=False).tolist())
        for index in moved:
            direction = rng.standard_normal(3)
            length = rng.uniform(outliers.min_offset_m, outliers.max_offset_m)
            image[index] += length * direction / np.linalg.norm(direction)
        pairs = build_pairs(outliers.fiducial_ids, image, design.fiducials_m[chosen])
        moved_ids = ", ".join(outliers.fiducial_ids[index] for index in moved)
        for group, method in (("outlier_ordinary", wls), ("outlier_robust", ransac)):
            outcome = _fit(pairs, method, seed)
            rows.append(
                _row(
                    group,
                    f"{group.replace('_', '-')}-{seed}",
                    outcome,
                    truth,
                    seed=seed,
                    noise_sigma_m=sigma,
                    detail=f"Gross errors on {moved_ids}. {outcome.result.status_detail}",
                )
            )

    rows.extend(_degenerate_row(case, truth) for case in settings.degenerate)
    context.log(f"point registration: {len(rows)} cases")
    return SuiteOutput(
        {REGISTRATION_FILE: rows},
        {
            "noiseless": 2,
            "noisy seeds": len(seeds),
            "outlier seeds": len(seeds),
            "degenerate": len(settings.degenerate),
        },
        (
            f"Point registration outliers: {outliers.outlier_count} of "
            f"{len(outliers.fiducial_ids)} fiducials ({100 * outliers.fraction:.0f} %) displaced "
            f"by {1000 * outliers.min_offset_m:g} to {1000 * outliers.max_offset_m:g} mm.",
        ),
    )
