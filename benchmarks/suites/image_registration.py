"""Image registration: landmark error after registering two renderings of the phantom.

For each case of the manifest the phantom is rendered twice. The fixed image shows it at
the manifest's ``T_image_reference_from_phantom``. For the moving image the phantom is
turned about its own centre and shifted, as the case says, and rendered on another oblique
grid, in the same or another contrast, with the case's noise and bias. The registration
gets the two voxel arrays and their grid affines and nothing else.

The two phantom poses give the true position of every designed fiducial and target in both
images. The error is the distance between where the returned
``T_image_moving_from_image_reference`` carries each fixed-image position and where that
landmark truly is in the moving image. The registration works on intensities and never
sees these points, so they are independent of it.

One case lies outside the documented capture range. It is run and reported, and the gate
does not apply to it: what matters there is that a wrong result is not reported as valid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from benchmarks import metrics
from benchmarks.context import SuiteContext, SuiteOutput
from benchmarks.manifest import AcquisitionGrid, ImageCase, ImageRegistration, Mode
from benchmarks.metrics import Array
from benchmarks.suites.point_registration import load_design
from mri_robot_core.phantom import AcquisitionConfig, render_acquisition
from mri_robot_core.phantom_spec import load_phantom_spec
from mri_robot_core.registration import (
    METRIC_MATTES,
    GridImage,
    ImageRegistrationOutcome,
    register_images_rigid,
)
from mri_robot_core.reporting import REGISTRATION_FILE, RegistrationRow

__all__ = ["ImagePair", "build_pair", "run"]

_FIXED_STREAM = 1
_MOVING_STREAM = 2


@dataclass(frozen=True)
class ImagePair:
    """Two rendered images and the truth about them.

    ``landmarks_reference_m`` and ``landmarks_moving_m`` are the true positions of the same
    landmarks in the fixed and in the moving image frame, in metres.
    """

    fixed: GridImage
    moving: GridImage
    T_image_moving_from_image_reference: Array
    landmarks_reference_m: Array
    landmarks_moving_m: Array
    centre_reference_m: Array


def _acquisition(
    grid: AcquisitionGrid, volume_id: str, modality: str, noise: float, bias: float
) -> AcquisitionConfig:
    return AcquisitionConfig.model_validate(
        {
            "volume_id": volume_id,
            "label": volume_id,
            "modality": modality,
            "shape_ijk": grid.shape_ijk,
            "spacing_m": grid.spacing_m,
            "axis_codes": grid.axis_codes,
            "tilt_euler_xyz_rad": grid.tilt_euler_xyz_rad,
            "fov_centre_m": grid.fov_centre_m,
            "noise_sigma": noise,
            "bias_amplitude": bias,
            "echo_time_ms": 15.0 if modality == "t1" else 90.0,
            "repetition_time_ms": 500.0 if modality == "t1" else 4000.0,
        }
    )


def true_displacement(T_image_reference_from_phantom: Array, case: ImageCase) -> Array:
    """The true ``T_image_moving_from_image_reference`` of a case.

    A rotation about the phantom's centre ``c`` (its position in the reference frame)
    followed by a shift ``d``: ``p_moving = R (p_reference - c) + c + d``.
    """
    rotation = metrics.rodrigues_extended(case.axis, case.angle_rad)
    centre = np.asarray(T_image_reference_from_phantom[:3, 3], dtype=np.longdouble)
    shift = np.asarray(case.translation_m, dtype=np.longdouble)
    return metrics.rigid(rotation, centre + shift - rotation @ centre)


def build_pair(settings: ImageRegistration, mode: Mode, case: ImageCase) -> ImagePair:
    """Render the fixed and the moving image of a case and work out its truth."""
    grids = settings.grids[mode]
    spec = load_phantom_spec()
    design = load_design()
    T_reference_from_phantom = settings.T_image_reference_from_phantom.matrix()
    T_moving_from_reference = true_displacement(T_reference_from_phantom, case)
    T_moving_from_phantom = np.asarray(
        metrics.compose_extended(T_moving_from_reference, T_reference_from_phantom),
        dtype=np.float64,
    )
    fixed = _acquisition(
        grids.fixed, "fixed", "t1", case.fixed_noise_sigma, case.fixed_bias_amplitude
    )
    moving = _acquisition(
        grids.moving,
        "moving",
        case.moving_modality,
        case.moving_noise_sigma,
        case.moving_bias_amplitude,
    )
    fixed_data, fixed_affine = render_acquisition(
        spec, fixed, T_reference_from_phantom, seed=case.seed, stream=_FIXED_STREAM
    )
    moving_data, moving_affine = render_acquisition(
        spec, moving, T_moving_from_phantom, seed=case.seed, stream=_MOVING_STREAM
    )
    landmarks = np.vstack([design.fiducials_m, design.targets_m])
    return ImagePair(
        GridImage(fixed_data, fixed_affine, "fixed"),
        GridImage(moving_data, moving_affine, "moving"),
        T_moving_from_reference,
        metrics.apply(T_reference_from_phantom, landmarks),
        metrics.apply(T_moving_from_phantom, landmarks),
        T_reference_from_phantom[:3, 3].reshape(1, 3),
    )


def _row(case: ImageCase, pair: ImagePair, outcome: ImageRegistrationOutcome) -> RegistrationRow:
    """Measure one outcome against the truth and return its table row."""
    result = outcome.result
    transform = outcome.T_image_moving_from_image_reference
    error = outcome.error()
    measured: dict[str, Any] = {}
    if transform is not None:
        estimate = np.array(transform.matrix, dtype=np.float64)
        errors = metrics.distances(
            metrics.apply(estimate, pair.landmarks_reference_m), pair.landmarks_moving_m
        )
        measured = {
            "tre_count": len(errors),
            "tre_rms_m": metrics.rms(errors),
            "tre_median_m": metrics.median(errors),
            "tre_max_m": float(errors.max()),
            "rotation_error_rad": metrics.rotation_difference(
                estimate, pair.T_image_moving_from_image_reference
            ),
            "translation_error_m": float(
                metrics.distances(
                    metrics.apply(estimate, pair.centre_reference_m),
                    metrics.apply(
                        pair.T_image_moving_from_image_reference, pair.centre_reference_m
                    ),
                )[0]
            ),
        }
    flags = result.diagnostics.get("quality_flags") or []
    detail = (
        f"noise {case.fixed_noise_sigma:g} and {case.moving_noise_sigma:g} of full signal, bias "
        f"{case.fixed_bias_amplitude:g} and {case.moving_bias_amplitude:g}; quality flags: "
        + (", ".join(str(flag) for flag in flags) if isinstance(flags, list) and flags else "none")
    )
    return RegistrationRow(
        kind="image",
        group=case.group,
        case_id=case.id,
        seed=case.seed,
        method=f"rigid, {METRIC_MATTES}",
        modality=f"t1 to {case.moving_modality}",
        status=result.status.value,
        failure_code=error.code.value if error is not None else "",
        transform_returned=transform is not None,
        applied_rotation_rad=abs(case.angle_rad),
        applied_translation_m=float(np.linalg.norm(case.translation_m)),
        wall_time_s=outcome.elapsed_s,
        detail=detail,
        **measured,
    )


def run(context: SuiteContext) -> SuiteOutput:
    """Register every image pair of the mode and return the rows."""
    settings = context.manifest.image_registration
    cases = [case for case in settings.cases if case.quick or not context.quick]
    rows: list[RegistrationRow] = []
    for case in cases:
        pair = build_pair(settings, context.mode, case)
        outcome = register_images_rigid(pair.fixed, pair.moving, registration_id="benchmark")
        row = _row(case, pair, outcome)
        rows.append(row)
        median = "no transform" if row.tre_median_m is None else f"{1000 * row.tre_median_m:.3f} mm"
        context.log(
            f"image registration: {case.id} {row.status}, median landmark error {median}, "
            f"{outcome.elapsed_s:.1f} s"
        )
    grids = settings.grids[context.mode]
    return SuiteOutput(
        {REGISTRATION_FILE: rows},
        {
            "inside capture range": sum(case.group == "capture_range" for case in cases),
            "outside capture range": sum(case.group != "capture_range" for case in cases),
        },
        (
            f"Image registration grids ({context.mode}): fixed "
            f"{'x'.join(map(str, grids.fixed.shape_ijk))} voxels of "
            f"{' x '.join(f'{1000 * s:g}' for s in grids.fixed.spacing_m)} mm, moving "
            f"{'x'.join(map(str, grids.moving.shape_ijk))} voxels of "
            f"{' x '.join(f'{1000 * s:g}' for s in grids.moving.spacing_m)} mm.",
        ),
    )
