"""Empirical coverage of the bootstrap radius on synthetic data.

The bootstrap summary reports, for each target, a radius that contained 95 % of the
resampled estimates. Whether the *true* position falls inside that radius 95 % of the time
is a separate question, and it can only be answered where the truth is known.

:func:`measure_bootstrap_coverage` answers it by simulation: it places known phantom
fiducials in a random image pose, adds Gaussian localisation noise, registers, bootstraps,
and counts how often the true target position lies within the reported radius of the
bootstrap mean. The fraction it returns is a property of the simulated conditions (number
and layout of fiducials, noise level), not a general guarantee.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from mri_robot_core.coordinates import (
    Matrix,
    apply_to_points,
    make_rigid,
    rotation_from_quaternion_xyzw,
)
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import (
    FRAME_IMAGE_REFERENCE,
    FRAME_PHANTOM,
    Fiducial,
    FiducialPair,
    Point,
    PointRegistrationParameters,
)
from mri_robot_core.registration._common import duplicates, positions_m, require_frame
from mri_robot_core.registration.points import (
    default_point_registration_parameters,
    register_points,
)

__all__ = ["BootstrapCoverage", "measure_bootstrap_coverage"]


@dataclass(frozen=True)
class BootstrapCoverage:
    """How often the true target position fell inside the bootstrap radius.

    Attributes
    ----------
    nominal:
        The fraction the 95th-percentile radius would contain if it were an exact interval.
    coverage_p95:
        Fraction of target evaluations whose true position lay within ``p95_radius_m`` of
        the bootstrap mean.
    coverage_rms:
        The same for ``rms_radius_m``.
    target_evaluations:
        Number of (trial, target) combinations counted.
    trials_requested, trials_used:
        Simulated registrations asked for, and those that produced a valid registration
        with a bootstrap summary. The difference is the number of failed trials.
    mean_p95_radius_m, mean_rms_radius_m:
        Mean reported radii over the counted evaluations, in metres.
    rms_true_error_m:
        RMS distance between the bootstrap mean and the true position, in metres.
    noise_sigma_m:
        Standard deviation per axis of the simulated localisation noise, in metres.
    seed, bootstrap_samples:
        Settings of the simulation.
    """

    nominal: float
    coverage_p95: float
    coverage_rms: float
    target_evaluations: int
    trials_requested: int
    trials_used: int
    mean_p95_radius_m: float
    mean_rms_radius_m: float
    rms_true_error_m: float
    noise_sigma_m: float
    seed: int
    bootstrap_samples: int

    def as_dict(self) -> dict[str, Any]:
        """Return the measurements as JSON-ready values."""
        return asdict(self)


def _random_rigid(rng: np.random.Generator) -> Matrix:
    """Draw a uniformly random rotation and a translation within 0.2 m per axis."""
    quaternion = rng.normal(size=4)
    quaternion /= np.linalg.norm(quaternion)
    return make_rigid(rotation_from_quaternion_xyzw(quaternion), rng.uniform(-0.2, 0.2, size=3))


def measure_bootstrap_coverage(
    fiducials_phantom: Sequence[Fiducial],
    targets_phantom: Sequence[Point],
    *,
    noise_sigma_m: float,
    trials: int,
    seed: int,
    bootstrap_samples: int = 500,
    parameters: PointRegistrationParameters | None = None,
) -> BootstrapCoverage:
    """Measure the empirical coverage of the bootstrap radius by simulation.

    Parameters
    ----------
    fiducials_phantom:
        The true fiducial positions in ``phantom``, in metres.
    targets_phantom:
        The true target positions in ``phantom``, in metres. They are never fitted.
    noise_sigma_m:
        Standard deviation per axis of the Gaussian noise added to every simulated image
        fiducial, in metres.
    trials:
        Number of simulated registrations. Each draws a new image pose and new noise.
    seed:
        Seed of the simulation; the same arguments give the same result.
    bootstrap_samples:
        Resamples per registration.
    parameters:
        Registration settings; their bootstrap fields are replaced by this function's.

    Raises ``CortexNavError`` for points outside ``phantom``, duplicate ids, a non-positive
    count, or when no trial produced a valid registration.
    """
    fiducials_phantom = tuple(fiducials_phantom)
    targets_phantom = tuple(targets_phantom)
    require_frame(fiducials_phantom, FRAME_PHANTOM, what="Phantom fiducials")
    require_frame(targets_phantom, FRAME_PHANTOM, what="Phantom targets")
    repeated = duplicates(
        [point.id for point in fiducials_phantom] + [point.id for point in targets_phantom]
    )
    if repeated:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"Duplicate point id(s): {', '.join(repeated)}; targets must be distinct from the "
            "fiducials.",
            f"point:{repeated[0]}",
        )
    if trials < 1 or bootstrap_samples < 2 or not targets_phantom or noise_sigma_m < 0.0:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            "Coverage needs at least one trial, two bootstrap samples, one target and a "
            f"non-negative noise level; got trials={trials}, "
            f"bootstrap_samples={bootstrap_samples}, targets={len(targets_phantom)}, "
            f"noise_sigma_m={noise_sigma_m}.",
            "trials",
        )
    base = parameters or default_point_registration_parameters()
    fiducials_m = positions_m(fiducials_phantom, name="phantom fiducials")
    targets_m = positions_m(targets_phantom, name="phantom targets")
    rng = np.random.default_rng(seed)
    inside_p95 = inside_rms = evaluations = used = 0
    sum_p95 = sum_rms = sum_sq_error = 0.0
    for trial in range(trials):
        T_image_from_phantom = _random_rigid(rng)
        noise = rng.normal(scale=noise_sigma_m, size=fiducials_m.shape)
        observed_image_m = apply_to_points(T_image_from_phantom, fiducials_m) + noise
        bootstrap_seed = int(rng.integers(0, 2**31 - 1))
        pairs = [
            FiducialPair(
                id=f"pair-{fiducial.id}",
                label=fiducial.label,
                image_point=Fiducial(
                    id=f"image-{fiducial.id}",
                    label=fiducial.label,
                    frame=FRAME_IMAGE_REFERENCE,
                    position_m=tuple(float(value) for value in position),
                    provenance="coverage_simulation",
                ),
                phantom_point=fiducial,
            )
            for fiducial, position in zip(fiducials_phantom, observed_image_m, strict=True)
        ]
        targets_image = [
            Point(
                id=target.id,
                label=target.label,
                frame=FRAME_IMAGE_REFERENCE,
                position_m=tuple(float(value) for value in position),
            )
            for target, position in zip(
                targets_phantom, apply_to_points(T_image_from_phantom, targets_m), strict=True
            )
        ]
        outcome = register_points(
            pairs,
            base.updated(bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed),
            registration_id=f"coverage-trial-{trial}",
            targets=targets_image,
        )
        summary = outcome.result.bootstrap
        if not outcome.is_valid or summary is None:
            continue
        used += 1
        for target_summary, truth in zip(summary.targets, targets_m, strict=True):
            error = float(np.linalg.norm(np.array(target_summary.mean_position_m) - truth))
            evaluations += 1
            inside_p95 += error <= target_summary.p95_radius_m
            inside_rms += error <= target_summary.rms_radius_m
            sum_p95 += target_summary.p95_radius_m
            sum_rms += target_summary.rms_radius_m
            sum_sq_error += error * error
    if evaluations == 0:
        raise CortexNavError(
            ErrorCode.REGISTRATION_FAILED,
            f"None of the {trials} simulated registrations was valid, so coverage could not "
            "be measured. Check the fiducial layout and the noise level against the limits.",
            "fiducials_phantom",
            details={"trials": trials},
        )
    return BootstrapCoverage(
        nominal=0.95,
        coverage_p95=inside_p95 / evaluations,
        coverage_rms=inside_rms / evaluations,
        target_evaluations=evaluations,
        trials_requested=trials,
        trials_used=used,
        mean_p95_radius_m=sum_p95 / evaluations,
        mean_rms_radius_m=sum_rms / evaluations,
        rms_true_error_m=float(np.sqrt(sum_sq_error / evaluations)),
        noise_sigma_m=noise_sigma_m,
        seed=seed,
        bootstrap_samples=bootstrap_samples,
    )
