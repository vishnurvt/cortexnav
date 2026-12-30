"""Measure timings and bootstrap coverage of the registration code on the synthetic fixtures.

Run from the repository root::

    python tests/unit/registration/registration_measurements.py

It prints the numbers quoted in ``docs/registration.md``: the duration of typical point and
image registrations (taken from each outcome's ``elapsed_s``, which is measured with the
monotonic clock) and the empirical coverage of the bootstrap radius.

This is a measurement script, not a test: pytest does not collect it.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk  # noqa: N813 - the library's conventional alias

from mri_robot_core.models import FRAME_PHANTOM, PointRegistrationMethod
from mri_robot_core.registration import (
    default_image_registration_parameters,
    default_point_registration_parameters,
    evaluate_landmark_error,
    measure_bootstrap_coverage,
    register_images_rigid,
    register_points,
)

_CONFTEST = Path(__file__).with_name("conftest.py")
_spec = importlib.util.spec_from_file_location("registration_fixtures", _CONFTEST)
assert _spec is not None
assert _spec.loader is not None
fixtures = importlib.util.module_from_spec(_spec)
sys.modules["registration_fixtures"] = fixtures
_spec.loader.exec_module(fixtures)

NOISE_SIGMA_M = 0.00025


def _milliseconds(durations_s: list[float]) -> str:
    return (
        f"median {1000.0 * float(np.median(durations_s)):.2f} ms, "
        f"max {1000.0 * max(durations_s):.2f} ms over {len(durations_s)} runs"
    )


def point_timings() -> None:
    """Time point registration of ten noisy fiducial pairs."""
    scene = fixtures.PointScene(
        fixtures.PHANTOM_FIDUCIALS_M, fixtures.PHANTOM_TARGETS_M, fixtures.T_PHANTOM_FROM_IMAGE_TRUE
    )
    rng = np.random.default_rng(1)
    pairs = scene.pairs(scene.image_fiducials_m + rng.normal(scale=NOISE_SIGMA_M, size=(10, 3)))
    targets, _ = scene.evaluation_points()
    robust = PointRegistrationMethod.RANSAC_WEIGHTED_REFINEMENT
    settings = {
        "weighted least squares": (default_point_registration_parameters(), 200),
        "RANSAC, 500 samples": (default_point_registration_parameters(robust), 50),
        "RANSAC, 500 samples, and bootstrap, 1000 resamples of 20 targets": (
            default_point_registration_parameters(robust, bootstrap_samples=1000),
            20,
        ),
    }
    print("Point registration, 10 fiducial pairs")
    for label, (parameters, repeats) in settings.items():
        register_points(pairs, parameters, targets=targets)
        durations = [
            register_points(pairs, parameters, targets=targets).elapsed_s for _ in range(repeats)
        ]
        print(f"  {label}: {_milliseconds(durations)}")


def coverage() -> None:
    """Measure how often the true target lies inside the bootstrap radius."""
    scene = fixtures.PointScene(
        fixtures.PHANTOM_FIDUCIALS_M, fixtures.PHANTOM_TARGETS_M, fixtures.T_PHANTOM_FROM_IMAGE_TRUE
    )
    fiducials = [pair.phantom_point for pair in scene.pairs()]
    targets = fixtures.points_in(FRAME_PHANTOM, fixtures.PHANTOM_TARGETS_M, prefix="T")
    print("Bootstrap coverage, 20 targets, 300 simulated registrations, 500 resamples each")
    for count, sigma_m in ((10, 0.00025), (10, 0.0005), (6, 0.00025)):
        result = measure_bootstrap_coverage(
            fiducials[:count],
            targets,
            noise_sigma_m=sigma_m,
            trials=300,
            seed=5,
            bootstrap_samples=500,
        )
        print(
            f"  {count} fiducials, noise {1000.0 * sigma_m:.2f} mm per axis: the 95th-percentile "
            f"radius held the truth in {100.0 * result.coverage_p95:.1f} % of "
            f"{result.target_evaluations} evaluations and the RMS radius in "
            f"{100.0 * result.coverage_rms:.1f} %; mean radii "
            f"{1000.0 * result.mean_p95_radius_m:.3f} mm and "
            f"{1000.0 * result.mean_rms_radius_m:.3f} mm, RMS true error "
            f"{1000.0 * result.rms_true_error_m:.3f} mm ({result.trials_used} trials used)"
        )


def image_timings() -> None:
    """Time rigid image registration with and without the capture probe."""
    cases = {
        "same contrast, no noise": {"rotation_deg": (4, -3, 5), "translation_mm": (3, -4, 2)},
        "other contrast, noise and bias": {
            "rotation_deg": (6, -4, 8),
            "translation_mm": (5, -7, 4),
            "modality": "B",
            "noise_sigma": 0.02,
            "bias": 0.15,
            "seed": 3,
        },
    }
    print(
        f"Image registration, fixed {fixtures.FIXED_SHAPE} and moving {fixtures.MOVING_SHAPE} "
        "voxels, one thread"
    )
    for label, perturbation in cases.items():
        case = fixtures.make_image_case(label, **perturbation)
        reference, moving = case.landmarks()
        for probe, additional in (("with", {}), ("without", {"probe_rotation_deg": 0.0})):
            parameters = default_image_registration_parameters(additional=additional)
            outcomes = [
                register_images_rigid(case.fixed, case.moving, parameters) for _ in range(3)
            ]
            error = evaluate_landmark_error(
                outcomes[0].T_image_moving_from_image_reference, reference, moving
            )
            durations = [outcome.elapsed_s for outcome in outcomes]
            print(
                f"  {label}, {probe} capture probe: median {float(np.median(durations)):.2f} s "
                f"over {len(durations)} runs, {outcomes[0].result.iterations} iterations, "
                f"median landmark error {1000.0 * error.median_m:.2f} mm, "
                f"{outcomes[0].status.value}"
            )


def main() -> None:
    print(
        f"Python {platform.python_version()}, NumPy {np.__version__}, SimpleITK "
        f"{sitk.Version_VersionString()}, {os.cpu_count()} logical CPUs, {platform.machine()}"
    )
    point_timings()
    coverage()
    image_timings()


if __name__ == "__main__":
    main()
