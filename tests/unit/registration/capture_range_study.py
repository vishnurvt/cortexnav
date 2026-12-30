"""Measure the capture range of the rigid image registration on the synthetic test volumes.

Run from the repository root::

    python tests/unit/registration/capture_range_study.py
    python tests/unit/registration/capture_range_study.py --rotations 90 180 --translations
    python tests/unit/registration/capture_range_study.py --initializer none --rotations

For each perturbation the moving volume is rendered with a known rigid displacement, the
registration is run with its default settings, and the median error at twelve independent
landmarks is compared with 2 mm. Each row of the table covers four directions (the three
axes and one oblique direction) and reports how many cases were recovered, how many were
reported ``valid``, how many were wrong yet reported valid, the errors, and which quality
checks fired. The numbers in ``docs/registration.md`` come from this script.

This is a measurement script, not a test: pytest does not collect it.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from mri_robot_core.registration import (
    default_image_registration_parameters,
    evaluate_landmark_error,
    register_images_rigid,
)

_CONFTEST = Path(__file__).with_name("conftest.py")
_spec = importlib.util.spec_from_file_location("registration_fixtures", _CONFTEST)
assert _spec is not None
assert _spec.loader is not None
fixtures = importlib.util.module_from_spec(_spec)
sys.modules["registration_fixtures"] = fixtures
_spec.loader.exec_module(fixtures)

DIRECTIONS = {
    "x": (1.0, 0.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "z": (0.0, 0.0, 1.0),
    "oblique": (0.5, -0.6, 0.62),
}
IMAGE_PAIRS: dict[str, dict[str, Any]] = {
    "same contrast": {"modality": "A", "noise_sigma": 0.0, "bias": 0.0},
    "other contrast, noise, bias": {"modality": "B", "noise_sigma": 0.02, "bias": 0.15},
}
ROTATIONS_DEG = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 90.0, 135.0, 180.0)
TRANSLATIONS_MM = (5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0)
RECOVERED_BELOW_M = 0.002
RENDER_SEED = 11


def euler_deg_for(direction: tuple[float, float, float], angle_deg: float) -> tuple[float, ...]:
    """Euler x, y, z angles in degrees of a rotation by ``angle_deg`` about ``direction``."""
    unit = np.array(direction) / np.linalg.norm(direction)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        angles = Rotation.from_rotvec(np.radians(angle_deg) * unit).as_euler("xyz", degrees=True)
    return tuple(float(angle) for angle in angles)


def perturbation(
    kind: str, direction: tuple[float, float, float], magnitude: float
) -> dict[str, Any]:
    """Keyword arguments of ``make_image_case`` for one perturbation."""
    if kind == "rotation":
        return {"rotation_deg": euler_deg_for(direction, magnitude)}
    unit = np.array(direction) / np.linalg.norm(direction)
    return {"translation_mm": tuple(float(value) for value in magnitude * unit)}


def measure(kind: str, magnitude: float, initializer: str) -> None:
    """Run the four directions for both image pairs and print one table row for each pair."""
    parameters = default_image_registration_parameters(additional={"initializer": initializer})
    for label, pair in IMAGE_PAIRS.items():
        recovered = valid = wrong_valid = 0
        errors_m: list[float] = []
        fired: dict[str, int] = {}
        for name, direction in DIRECTIONS.items():
            case = fixtures.make_image_case(
                f"{kind}-{name}-{magnitude:g}",
                seed=RENDER_SEED,
                **perturbation(kind, direction, magnitude),
                **pair,
            )
            outcome = register_images_rigid(case.fixed, case.moving, parameters)
            for flag in outcome.result.diagnostics.get("quality_flags", ["failed_computation"]):
                fired[flag] = fired.get(flag, 0) + 1
            if outcome.T_image_moving_from_image_reference is None:
                errors_m.append(float("nan"))
                continue
            reference, moving = case.landmarks()
            error_m = evaluate_landmark_error(
                outcome.T_image_moving_from_image_reference, reference, moving
            ).median_m
            errors_m.append(error_m)
            is_recovered = error_m < RECOVERED_BELOW_M
            recovered += is_recovered
            valid += outcome.is_valid
            wrong_valid += outcome.is_valid and not is_recovered
        count = len(DIRECTIONS)
        shown = ", ".join(f"{1000.0 * error_m:.2f}" for error_m in errors_m)
        checks = ", ".join(f"{flag} x{n}" for flag, n in sorted(fired.items())) or "none"
        print(
            f"| {kind} | {magnitude:g} | {label} | {recovered}/{count} | {valid}/{count} | "
            f"{wrong_valid} | {shown} | {checks} |",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rotations", type=float, nargs="*", default=list(ROTATIONS_DEG))
    parser.add_argument("--translations", type=float, nargs="*", default=list(TRANSLATIONS_MM))
    parser.add_argument("--initializer", choices=("moments", "geometry", "none"), default="moments")
    arguments = parser.parse_args()
    print(f"initializer: {arguments.initializer}")
    print()
    print(
        "| kind | magnitude (deg or mm) | images | recovered (< 2 mm) | reported valid | "
        "wrong but valid | median landmark error for x, y, z, oblique (mm) | checks that fired |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for angle_deg in arguments.rotations:
        measure("rotation", angle_deg, arguments.initializer)
    for distance_mm in arguments.translations:
        measure("translation", distance_mm, arguments.initializer)


if __name__ == "__main__":
    main()
