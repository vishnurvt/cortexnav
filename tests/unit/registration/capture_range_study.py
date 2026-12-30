"""Measure the capture range of the rigid image registration on the synthetic test volumes.

Run from the repository root::

    python tests/unit/registration/capture_range_study.py
    python tests/unit/registration/capture_range_study.py --scene wide --rotations
    python tests/unit/registration/capture_range_study.py --scene wide --initializer none
    python tests/unit/registration/capture_range_study.py --scene cut

For each perturbation the moving volume is rendered with a known rigid displacement, the
registration is run with its default settings, and the median error at twelve independent
landmarks is compared with 2 mm. Each row of the table covers four directions (the three
axes and one oblique direction) and reports how many cases were recovered, how many were
reported ``valid``, how many were wrong yet reported valid, the errors, the two
field-of-view measures, and which quality checks fired. A summary by state follows the
table. The numbers in ``docs/registration.md`` come from this script.

Scenes:

``standard``
    The fixed and moving grids of the test fixtures. The moving grid leaves 10 to 28 mm
    around the object, so larger translations push the object out of it.
``wide``
    The same with a moving grid large enough to hold the object after a 60 mm translation.
``cut``
    Both grids are displaced so that they cut the object at the same place, as two scans
    of a head that both end at the neck do. Three placements of the cut are run.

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
ROTATIONS_DEG = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 34.0, 40.0, 50.0, 60.0, 90.0, 135.0, 180.0)
TRANSLATIONS_MM = (5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0)
CUT_ROTATIONS_DEG = (5.0, 10.0, 20.0)
CUT_TRANSLATIONS_MM = (10.0, 20.0)
WIDE_MOVING_SHAPE = (62, 78, 72)
CUTS_MM: dict[str, tuple[float, float, float]] = {
    "cut at -x": (30.0, 0.0, 0.0),
    "cut at -y": (0.0, 35.0, 0.0),
    "cut at +z": (0.0, 0.0, -40.0),
}
"""Displacement of both grids relative to the object, in object axes, for the cut scene.

A grid displaced towards +x loses the -x end of the object, which is what the label names.
"""
STATES = (
    "valid",
    "field of view cuts the object",
    "other quality check failed",
    "failed computation",
)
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


def scene_arguments(
    scene: str, cut_mm: tuple[float, float, float], perturbed: dict[str, Any]
) -> dict[str, Any]:
    """Grid arguments of ``make_image_case`` for a scene and one perturbation."""
    if scene == "wide":
        return {"moving_shape": WIDE_MOVING_SHAPE}
    if scene != "cut":
        return {}
    # The moving grid is put where the fixed grid sits relative to the displaced object, so
    # both cut it at the same place; the grid's orientation does not follow the rotation.
    T_moving_from_reference = fixtures.make_image_case(
        "pose", **perturbed
    ).T_image_moving_from_image_reference
    centre = np.array(fixtures.OBJECT_BLOBS[0].centre_m)
    cut_m = np.array(cut_mm) / 1000.0
    moved_m = (
        T_moving_from_reference[:3, :3] @ (centre + cut_m) + T_moving_from_reference[:3, 3]
    ) - centre
    return {
        "fixed_grid_shift_mm": cut_mm,
        "moving_grid_shift_mm": tuple(float(value) for value in 1000.0 * moved_m),
    }


def state_of(outcome: Any) -> str:
    """The state a run ended in, one of ``STATES``."""
    if outcome.is_valid:
        return STATES[0]
    flags = outcome.result.diagnostics.get("quality_flags")
    if flags is None:
        return STATES[3]
    return STATES[1] if flags == ["field_of_view_cuts_object"] else STATES[2]


def measure(
    scene: str,
    label: str,
    kind: str,
    magnitude: float,
    initializer: str,
    cut_mm: tuple[float, float, float],
    runs: list[tuple[str, float, str]],
) -> None:
    """Run the four directions for both image pairs and print one table row for each pair."""
    parameters = default_image_registration_parameters(additional={"initializer": initializer})
    for pair_label, pair in IMAGE_PAIRS.items():
        recovered = valid = wrong_valid = 0
        errors_m: list[float] = []
        face_shares: list[float] = []
        unmatched: list[float] = []
        fired: dict[str, int] = {}
        for name, direction in DIRECTIONS.items():
            perturbed = perturbation(kind, direction, magnitude)
            case_name = f"{label} {kind} {magnitude:g} {name}, {pair_label}"
            case = fixtures.make_image_case(
                case_name,
                seed=RENDER_SEED,
                **perturbed,
                **pair,
                **scene_arguments(scene, cut_mm, perturbed),
            )
            outcome = register_images_rigid(case.fixed, case.moving, parameters)
            diagnostics = outcome.result.diagnostics
            for flag in diagnostics.get("quality_flags", ["failed_computation"]):
                fired[flag] = fired.get(flag, 0) + 1
            if outcome.T_image_moving_from_image_reference is None:
                errors_m.append(float("nan"))
                runs.append((state_of(outcome), float("nan"), case_name))
                continue
            reference, moving = case.landmarks()
            error_m = evaluate_landmark_error(
                outcome.T_image_moving_from_image_reference, reference, moving
            ).median_m
            errors_m.append(error_m)
            face_shares.append(diagnostics["field_of_view"]["worst_face"]["share"])
            unmatched.append(diagnostics["field_of_view"]["worst_unmatched"]["share"])
            runs.append((state_of(outcome), error_m, case_name))
            is_recovered = error_m < RECOVERED_BELOW_M
            recovered += is_recovered
            valid += outcome.is_valid
            wrong_valid += outcome.is_valid and not is_recovered
        count = len(DIRECTIONS)
        shown = ", ".join(f"{1000.0 * error_m:.2f}" for error_m in errors_m)
        faces = ", ".join(f"{100.0 * share:.0f}" for share in face_shares)
        beyond = ", ".join(f"{100.0 * share:.1f}" for share in unmatched)
        checks = ", ".join(f"{flag} x{n}" for flag, n in sorted(fired.items())) or "none"
        print(
            f"| {label} | {kind} | {magnitude:g} | {pair_label} | {recovered}/{count} | "
            f"{valid}/{count} | {wrong_valid} | {shown} | {faces} | {beyond} | {checks} |",
            flush=True,
        )


def summarise(runs: list[tuple[str, float, str]]) -> None:
    """Print, for each state, the number of runs, how many were recovered and the worst error."""
    print()
    print("| state | runs | recovered (< 2 mm) | largest median landmark error (mm) | in case |")
    print("|---|---|---|---|---|")
    for state in STATES:
        members = [(error_m, name) for run_state, error_m, name in runs if run_state == state]
        measured = [(error_m, name) for error_m, name in members if np.isfinite(error_m)]
        recovered = sum(error_m < RECOVERED_BELOW_M for error_m, _ in measured)
        worst = max(measured, default=None)
        worst_text = "n/a | n/a" if worst is None else f"{1000.0 * worst[0]:.2f} | {worst[1]}"
        print(f"| {state} | {len(members)} | {recovered} | {worst_text} |")
    wrong_valid = [
        name
        for run_state, error_m, name in runs
        if run_state == STATES[0] and not error_m < RECOVERED_BELOW_M
    ]
    print()
    print(f"runs: {len(runs)}; reported valid with an error of 2 mm or more: {len(wrong_valid)}")
    for name in wrong_valid:
        print(f"  {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", choices=("standard", "wide", "cut"), default="standard")
    parser.add_argument("--rotations", type=float, nargs="*", default=None)
    parser.add_argument("--translations", type=float, nargs="*", default=None)
    parser.add_argument("--initializer", choices=("moments", "geometry", "none"), default="moments")
    arguments = parser.parse_args()
    cut = arguments.scene == "cut"
    rotations = arguments.rotations
    if rotations is None:
        rotations = list(CUT_ROTATIONS_DEG if cut else ROTATIONS_DEG)
    translations = arguments.translations
    if translations is None:
        translations = list(CUT_TRANSLATIONS_MM if cut else TRANSLATIONS_MM)
    print(f"scene: {arguments.scene}; initializer: {arguments.initializer}")
    print()
    print(
        "| scene | kind | magnitude (deg or mm) | images | recovered (< 2 mm) | reported valid | "
        "wrong but valid | median landmark error for x, y, z, oblique (mm) | largest "
        "foreground share of a grid face (%) | largest share of foreground beyond a face "
        "of the other grid (%) | checks that fired |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    runs: list[tuple[str, float, str]] = []
    placements = CUTS_MM if cut else {arguments.scene: (0.0, 0.0, 0.0)}
    for label, cut_mm in placements.items():
        for angle_deg in rotations:
            measure(
                arguments.scene, label, "rotation", angle_deg, arguments.initializer, cut_mm, runs
            )
        for distance_mm in translations:
            measure(
                arguments.scene,
                label,
                "translation",
                distance_mm,
                arguments.initializer,
                cut_mm,
                runs,
            )
    summarise(runs)


if __name__ == "__main__":
    main()
