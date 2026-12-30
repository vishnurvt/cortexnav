"""Rigid registration of a moving volume onto the fixed reference volume, with SimpleITK.

Direction
---------
SimpleITK returns the transform that maps points of the fixed image to points of the moving
image; it is the transform used to resample the moving image onto the fixed grid. This
module stores it as ``T_image_moving_from_image_reference`` and its inverse as
``T_image_reference_from_image_moving``, the transform that carries annotations made in the
moving image into fixed-image coordinates. Both are :class:`~mri_robot_core.models.Transform`
records in RAS metres with explicit frames. No direction is ever inferred from a file name.

Method
------
* Similarity: Mattes mutual information, which depends only on the statistical relation
  between the two intensities and so suits images of different contrast.
* Transform: rigid (three rotations, three translations), rotating about a fixed centre.
* Optimiser: regular-step gradient descent with parameter scales estimated from physical
  shifts, so that a step means the same displacement for a rotation and a translation.
* Multi-resolution: a pyramid of shrink factors and Gaussian smoothing, coarse to fine.
* Sampling: a seeded random subset of fixed-image voxels at each level.
* Interpolation: linear, during optimisation and for the resampled output.
* Initialisation: the centres of mass of the two images are aligned (``moments``, the
  default), or their geometric centres (``geometry``), or nothing (``none``), or a
  transform supplied by the caller.

Outputs are returned in memory. This module writes nothing to the project: the caller
commits the results only after a clean return, so a cancelled or failed run leaves no
output that could pass for a complete one.

Quality
-------
Without ground truth no accuracy can be stated, and none is. The result carries diagnostics
and a status. ``valid`` means only that none of the declared failure checks fired; see
:data:`QUALITY_FLAGS`.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any, Final

import numpy as np
import SimpleITK as sitk  # noqa: N813 - the library's conventional alias

from mri_robot_core.clock import monotonic_ns, utc_now_iso
from mri_robot_core.coordinates import (
    Matrix,
    apply_to_points,
    invert_rigid,
    rigid_ras_m_to_lps_mm,
    rotation_angle_rad,
    rotation_from_axis_angle,
)
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import (
    FRAME_IMAGE_REFERENCE,
    ImageRegistrationParameters,
    ImageRegistrationResult,
    MetricTracePoint,
    RegistrationStatus,
    Transform,
    image_moving_frame,
)
from mri_robot_core.registration._common import (
    format_mm,
    json_safe,
    require_setting,
    settings_from_additional,
)
from mri_robot_core.registration.field_of_view import measure_field_of_view
from mri_robot_core.registration.sitk_adapter import (
    GridImage,
    grid_image_from_sitk,
    itk_transform_text,
    rigid_ras_m_from_sitk_transform,
    sitk_image_from_grid,
    sitk_transform_from_rigid_ras_m,
)

__all__ = [
    "METRIC_MATTES",
    "OPTIMIZER_REGULAR_STEP",
    "QUALITY_FLAGS",
    "ImageFitSettings",
    "ImageRegistrationOutcome",
    "ImageRegistrationProgress",
    "default_image_registration_parameters",
    "register_images_rigid",
    "resample_moving_to_fixed_grid",
]

METRIC_MATTES: Final = "mattes_mutual_information"
"""The only supported similarity metric."""

OPTIMIZER_REGULAR_STEP: Final = "regular_step_gradient_descent"
"""The only supported optimiser."""

_INTERPOLATORS: Final[Mapping[str, int]] = {
    "linear": sitk.sitkLinear,
    "bspline": sitk.sitkBSpline,
}

_ITERATION_LIMIT_TEXT: Final = "Maximum number of iterations"
"""How SimpleITK's stop description reads when the optimiser ran out of iterations."""

QUALITY_FLAGS: Final[Mapping[str, str]] = {
    "metric_worse_than_start": (
        "The similarity at the final transform is worse than at the starting transform."
    ),
    "not_converged": (
        "The optimiser reached the iteration limit on the finest level while the transform "
        "was still moving."
    ),
    "outside_plausible_range": (
        "The optimiser moved further from its start than the declared plausible range."
    ),
    "low_overlap": (
        "Under the result, too little of the fixed image falls inside the moving image; the "
        "images have slid apart."
    ),
    "better_alignment_from_another_start": (
        "A coarse search from a rotated start found a clearly better similarity, so the "
        "result is a local optimum outside the capture range."
    ),
    "field_of_view_cuts_object": (
        "The field of view of an image cuts the object, so the similarity was computed on a "
        "cut object and its optimum can lie away from the true alignment."
    ),
}
"""The declared failure checks. A result is ``valid`` only when none of them fired."""


# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ImageFitSettings:
    """Further settings read from ``ImageRegistrationParameters.additional``.

    Every field can be overridden by a key of the same name; unknown keys are rejected.

    Attributes
    ----------
    histogram_bins:
        Bins of the Mattes joint histogram along each intensity axis.
    sampling_strategy:
        ``random`` (seeded random voxels), ``regular`` (a seeded regular lattice) or
        ``none`` (every voxel).
    min_samples_per_level:
        Each level samples at least this many voxels (or all it has): the fraction used on
        a level is ``max(sampling_fraction, min_samples_per_level / voxels_on_level)``,
        capped at one. It keeps the coarse levels of small volumes from starving the
        histogram.
    max_step_m, min_step_m:
        Largest and smallest step of the optimiser, as a physical displacement in metres.
        The optimiser starts at ``max_step_m`` and stops when its step falls below
        ``min_step_m``.
    relaxation_factor:
        Factor by which the step shrinks each time the gradient changes direction.
    gradient_magnitude_tolerance:
        The optimiser also stops when the gradient magnitude falls below this.
    initializer:
        ``moments``, ``geometry`` or ``none``; ignored when the caller supplies an initial
        transform.
    number_of_threads:
        Threads SimpleITK may use. With one thread a run is repeatable bit for bit; with
        more, sums are accumulated in a varying order and results can differ in the last
        digits.
    default_pixel_value:
        Value given to resampled voxels that fall outside the moving image.
    max_plausible_rotation_rad, max_plausible_shift_m:
        The declared plausible range: how far the optimiser may move from its start, as a
        rotation angle and as the displacement of the fixed image's centre, before the
        result is flagged. They are set just beyond the measured capture range.
    metric_rtol:
        Relative tolerance used when two similarity values are compared.
    min_overlap_fraction:
        Smallest share of fixed-image voxels that must map inside the moving image under
        the result. Mutual information can improve while two images slide apart until only
        background overlaps; a small overlap exposes that.
    convergence_window, convergence_shift_m:
        When the finest level ends at the iteration limit, the run counts as converged only
        if, over the last ``convergence_window`` iterations, no corner of the fixed image
        moved by more than ``convergence_shift_m`` under the changing transform. A
        regular-step optimiser can circle its optimum with a small fixed step until the
        limit; that is harmless, while steady travel is not.
    max_face_foreground_share:
        Largest share of any boundary face of either image's grid that may be foreground;
        see :mod:`mri_robot_core.registration.field_of_view`. The share is zero when the
        object lies inside the field of view. Above the limit the field of view cuts the
        object and the result is not ``valid``.
    max_foreground_beyond_face:
        Largest share of one image's foreground that may lie beyond any single face of the
        other image's grid under the result. The share is zero when both images show the
        whole object. Above the limit the result is not ``valid``.
    probe_rotation_deg:
        Angle of the alternative starts of the capture probe; zero disables the probe. The
        probe restarts a coarse search from the result rotated by plus and minus this angle
        about each axis of the fixed image and flags the result when one of them reaches a
        similarity better by more than ``probe_margin`` (relative).
    probe_flips:
        Also start the probe from the result turned by a quarter turn (both ways) and a half
        turn about each axis of the fixed image, which is where a result lands when the two
        images disagree about an axis convention.
    probe_margin:
        Relative improvement that counts as clearly better in the probe.
    probe_iterations:
        Iteration limit of each probe search.
    """

    histogram_bins: int = 32
    sampling_strategy: str = "random"
    min_samples_per_level: int = 30000
    max_step_m: float = 0.002
    min_step_m: float = 1e-7
    relaxation_factor: float = 0.5
    gradient_magnitude_tolerance: float = 1e-8
    initializer: str = "moments"
    number_of_threads: int = 1
    default_pixel_value: float = 0.0
    max_plausible_rotation_rad: float = 0.6
    max_plausible_shift_m: float = 0.05
    metric_rtol: float = 1e-3
    min_overlap_fraction: float = 0.3
    convergence_window: int = 20
    convergence_shift_m: float = 1e-4
    max_face_foreground_share: float = 0.01
    max_foreground_beyond_face: float = 0.01
    probe_rotation_deg: float = 45.0
    probe_flips: bool = True
    probe_margin: float = 0.05
    probe_iterations: int = 60

    @classmethod
    def from_additional(cls, additional: Mapping[str, Any]) -> ImageFitSettings:
        """Build the settings from ``additional``, validating names, types and ranges."""
        what = "image registration"
        settings = settings_from_additional(cls, additional, what=what)
        for name, ok in (
            ("histogram_bins", 4 <= settings.histogram_bins <= 256),
            ("sampling_strategy", settings.sampling_strategy in ("random", "regular", "none")),
            ("min_samples_per_level", settings.min_samples_per_level >= 1),
            ("max_step_m", settings.max_step_m > 0.0),
            ("min_step_m", 0.0 < settings.min_step_m < settings.max_step_m),
            ("relaxation_factor", 0.0 < settings.relaxation_factor < 1.0),
            ("gradient_magnitude_tolerance", settings.gradient_magnitude_tolerance >= 0.0),
            ("initializer", settings.initializer in ("moments", "geometry", "none")),
            ("number_of_threads", settings.number_of_threads >= 1),
            ("max_plausible_rotation_rad", 0.0 < settings.max_plausible_rotation_rad <= np.pi),
            ("max_plausible_shift_m", settings.max_plausible_shift_m > 0.0),
            ("metric_rtol", settings.metric_rtol >= 0.0),
            ("min_overlap_fraction", 0.0 <= settings.min_overlap_fraction <= 1.0),
            ("convergence_window", settings.convergence_window >= 1),
            ("convergence_shift_m", settings.convergence_shift_m > 0.0),
            ("max_face_foreground_share", 0.0 <= settings.max_face_foreground_share <= 1.0),
            ("max_foreground_beyond_face", 0.0 <= settings.max_foreground_beyond_face <= 1.0),
            ("probe_rotation_deg", 0.0 <= settings.probe_rotation_deg <= 180.0),
            ("probe_margin", settings.probe_margin >= 0.0),
            ("probe_iterations", settings.probe_iterations >= 1),
        ):
            require_setting(ok, name, getattr(settings, name), what=what)
        return settings


def default_image_registration_parameters(
    *,
    shrink_factors: tuple[int, ...] = (4, 2, 1),
    smoothing_sigmas_m: tuple[float, ...] = (0.004, 0.002, 0.0),
    sampling_fraction: float = 0.01,
    seed: int = 0,
    max_iterations: int = 300,
    interpolator: str = "linear",
    additional: Mapping[str, Any] | None = None,
) -> ImageRegistrationParameters:
    """Return the documented default settings of the rigid image registration.

    ``max_iterations`` applies to each resolution level. ``sampling_fraction`` is the share
    of fixed-image voxels sampled on a level, subject to
    :attr:`ImageFitSettings.min_samples_per_level`.
    """
    return ImageRegistrationParameters(
        metric=METRIC_MATTES,
        interpolator=interpolator,
        optimizer=OPTIMIZER_REGULAR_STEP,
        shrink_factors=shrink_factors,
        smoothing_sigmas_m=smoothing_sigmas_m,
        sampling_fraction=sampling_fraction,
        seed=seed,
        max_iterations=max_iterations,
        additional=dict(additional or {}),
    )


def _check_parameters(parameters: ImageRegistrationParameters) -> None:
    for field, value, allowed in (
        ("metric", parameters.metric, (METRIC_MATTES,)),
        ("optimizer", parameters.optimizer, (OPTIMIZER_REGULAR_STEP,)),
        ("interpolator", parameters.interpolator, tuple(_INTERPOLATORS)),
    ):
        if value not in allowed:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"Unsupported {field} {value!r}; supported: {', '.join(allowed)}.",
                f"parameters.{field}",
                details={"supported": list(allowed)},
            )


# --------------------------------------------------------------------------------------
# Progress and outcome
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ImageRegistrationProgress:
    """One progress report.

    ``stage`` is ``optimising``, ``checking`` or ``resampling``. During ``optimising``,
    ``level`` counts resolution levels from zero (coarsest), ``iteration`` counts optimiser
    iterations on that level and ``metric`` is the current similarity value (lower is
    better). ``fraction`` runs from 0 to 1 and never decreases; it is an estimate, because
    the optimiser may stop before its iteration limit.
    """

    stage: str
    level: int
    level_count: int
    iteration: int
    max_iterations: int
    metric: float | None
    fraction: float


ProgressCallback = Callable[[ImageRegistrationProgress], None]
CancelCheck = Callable[[], bool]


@dataclass(frozen=True)
class ImageRegistrationOutcome:
    """Everything one call of :func:`register_images_rigid` produced, in memory.

    Attributes
    ----------
    result:
        The storable record: status, iteration count, metric trace, stop reason and
        diagnostics. Its ``artifact_ids`` is empty; the caller fills it when it stores the
        outputs.
    T_image_moving_from_image_reference:
        Maps fixed-image points into the moving image (the resampling transform). RAS
        metres. ``None`` when the computation failed; marked ``valid=False`` when a quality
        check fired.
    T_image_reference_from_image_moving:
        Its inverse: maps moving-image annotations into fixed-image coordinates.
    resampled_moving:
        The moving image resampled onto exactly the fixed grid (same shape and affine), as
        ``float32``. Its ``volume_id`` is the moving volume's.
    transform_file_text:
        The ITK transform file (``.tfm`` text) of the fixed-to-moving transform in LPS
        millimetres, ready to be written by the caller.
    processing_configuration:
        The complete configuration of the run: parameters, resolved settings, library
        version, both grid geometries and the stated transform direction.
    elapsed_s:
        Measured duration of the call in seconds.
    """

    result: ImageRegistrationResult
    T_image_moving_from_image_reference: Transform | None
    T_image_reference_from_image_moving: Transform | None
    resampled_moving: GridImage | None
    transform_file_text: str | None
    processing_configuration: dict[str, Any]
    elapsed_s: float

    @property
    def status(self) -> RegistrationStatus:
        """The registration status."""
        return self.result.status

    @property
    def is_valid(self) -> bool:
        """True when the status is ``valid``."""
        return self.result.status is RegistrationStatus.VALID

    def error(self) -> CortexNavError | None:
        """Return the structured error for a non-valid status, or ``None`` when valid."""
        if self.is_valid:
            return None
        fallback = (
            ErrorCode.REGISTRATION_QUALITY_FAILED
            if self.result.status is RegistrationStatus.EXCESSIVE_RESIDUAL
            else ErrorCode.REGISTRATION_FAILED
        )
        return CortexNavError(
            ErrorCode(self.result.diagnostics.get("error_code") or fallback.value),
            self.result.status_detail,
            f"registration:{self.result.id}",
            details={
                "status": self.result.status.value,
                "quality_flags": self.result.diagnostics.get("quality_flags", []),
            },
        )

    def raise_for_status(self) -> None:
        """Raise the structured error of a non-valid status; do nothing when valid."""
        error = self.error()
        if error is not None:
            raise error


# --------------------------------------------------------------------------------------
# SimpleITK plumbing
# --------------------------------------------------------------------------------------


class _CancelledError(Exception):
    """Raised inside this module when the caller's cancel check returned true."""


@dataclass
class _Run:
    """Mutable state shared by the optimiser callbacks of one call."""

    should_cancel: CancelCheck | None
    progress: ProgressCallback | None
    level_count: int
    max_iterations: int
    cancelled: bool = False
    iterations: int = 0
    callback_error: Exception | None = None

    def poll(self) -> bool:
        """Ask the caller whether to stop; remember a positive answer."""
        if not self.cancelled and self.should_cancel is not None and self.should_cancel():
            self.cancelled = True
        return self.cancelled

    def check(self) -> None:
        """Raise when cancellation has been requested."""
        if self.poll():
            raise _CancelledError

    def report(self, stage: str, level: int, iteration: int, metric: float | None) -> None:
        if self.progress is None:
            return
        if stage == "optimising":
            done = (level + min(iteration / self.max_iterations, 1.0)) / self.level_count
            fraction = 0.9 * done
        else:
            fraction = 0.95 if stage == "checking" else 0.98
        self.progress(
            ImageRegistrationProgress(
                stage=stage,
                level=level,
                level_count=self.level_count,
                iteration=iteration,
                max_iterations=self.max_iterations,
                metric=metric,
                fraction=fraction,
            )
        )


def _itk_seed(seed: int) -> int:
    """Map the stored seed to the value given to SimpleITK.

    SimpleITK reads a seed of zero as "use the wall clock", which would make a run with
    ``seed=0`` unrepeatable. The stored seed is therefore shifted by one.
    """
    return seed + 1


def _level_fractions(
    fixed_voxels: int,
    parameters: ImageRegistrationParameters,
    settings: ImageFitSettings,
) -> list[float]:
    """Sampling fraction of each resolution level."""
    fractions = []
    for shrink in parameters.shrink_factors:
        voxels = max(fixed_voxels // (shrink**3), 1)
        fractions.append(
            min(1.0, max(parameters.sampling_fraction, settings.min_samples_per_level / voxels))
        )
    return fractions


def _configure(
    parameters: ImageRegistrationParameters,
    settings: ImageFitSettings,
    fractions: list[float],
    *,
    levels: slice = slice(None),
    max_iterations: int | None = None,
) -> Any:
    """Build a SimpleITK registration method for the given resolution levels."""
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=settings.histogram_bins)
    strategy = {
        "random": method.RANDOM,
        "regular": method.REGULAR,
        "none": method.NONE,
    }[settings.sampling_strategy]
    method.SetMetricSamplingStrategy(strategy)
    if settings.sampling_strategy != "none":
        method.SetMetricSamplingPercentagePerLevel(fractions[levels], _itk_seed(parameters.seed))
    method.SetInterpolator(_INTERPOLATORS[parameters.interpolator])
    method.SetOptimizerAsRegularStepGradientDescent(
        learningRate=settings.max_step_m * 1000.0,
        minStep=settings.min_step_m * 1000.0,
        numberOfIterations=max_iterations or parameters.max_iterations,
        relaxationFactor=settings.relaxation_factor,
        gradientMagnitudeTolerance=settings.gradient_magnitude_tolerance,
    )
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetShrinkFactorsPerLevel(list(parameters.shrink_factors[levels]))
    method.SetSmoothingSigmasPerLevel(
        [sigma_m * 1000.0 for sigma_m in parameters.smoothing_sigmas_m[levels]]
    )
    method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    return method


def _evaluate_metric(
    fixed: Any,
    moving: Any,
    T_lps_mm_moving_from_fixed: Any,
    parameters: ImageRegistrationParameters,
    settings: ImageFitSettings,
    fractions: list[float],
) -> float:
    """Similarity of the full-resolution images at a transform (lower is better).

    Every call uses the same seeded sample of voxels, so values at different transforms are
    comparable with each other. They are not comparable between image pairs.
    """
    method = _configure(parameters, settings, fractions, levels=slice(-1, None))
    method.SetShrinkFactorsPerLevel([1])
    method.SetSmoothingSigmasPerLevel([0.0])
    method.SetInitialTransform(T_lps_mm_moving_from_fixed, inPlace=False)
    return float(method.MetricEvaluate(fixed, moving))


def _fixed_centre_lps_mm(fixed: Any) -> tuple[float, float, float]:
    centre = fixed.TransformContinuousIndexToPhysicalPoint(
        [(size - 1) / 2.0 for size in fixed.GetSize()]
    )
    return (float(centre[0]), float(centre[1]), float(centre[2]))


def _euler_about(centre_lps_mm: tuple[float, float, float], T_lps_mm: Matrix) -> Any:
    """Return an ``Euler3DTransform`` with the given centre that equals a rigid 4x4 matrix."""
    euler_moving_from_fixed = sitk.Euler3DTransform()
    euler_moving_from_fixed.SetCenter(centre_lps_mm)
    euler_moving_from_fixed.SetMatrix(tuple(float(value) for value in T_lps_mm[:3, :3].ravel()))
    centre = np.array(centre_lps_mm)
    mapped_centre = T_lps_mm[:3, :3] @ centre + T_lps_mm[:3, 3]
    euler_moving_from_fixed.SetTranslation(tuple(float(value) for value in mapped_centre - centre))
    return euler_moving_from_fixed


def _initial_transform(
    fixed: Any,
    moving: Any,
    settings: ImageFitSettings,
    initial: Transform | None,
    moving_frame: str,
) -> tuple[Any, str]:
    """Return the starting ``Euler3DTransform`` (LPS, mm) and a description of its origin."""
    if initial is not None:
        if initial.parent_frame != moving_frame or initial.child_frame != FRAME_IMAGE_REFERENCE:
            raise CortexNavError(
                ErrorCode.FRAME_MISMATCH,
                f"The initial transform must be T_{moving_frame}_from_{FRAME_IMAGE_REFERENCE}; "
                f"got {initial.name}. If you hold the opposite direction, pass its inverse.",
                f"transform:{initial.id}",
                details={"expected": f"T_{moving_frame}_from_{FRAME_IMAGE_REFERENCE}"},
            )
        T_lps_mm = rigid_ras_m_to_lps_mm(initial.as_array(), name=initial.name)
        return _euler_about(_fixed_centre_lps_mm(fixed), T_lps_mm), f"supplied:{initial.id}"
    if settings.initializer == "none":
        return _euler_about(_fixed_centre_lps_mm(fixed), np.eye(4)), "none"
    mode = (
        sitk.CenteredTransformInitializerFilter.MOMENTS
        if settings.initializer == "moments"
        else sitk.CenteredTransformInitializerFilter.GEOMETRY
    )
    initialised = sitk.CenteredTransformInitializer(fixed, moving, sitk.Euler3DTransform(), mode)
    return sitk.Euler3DTransform(initialised), settings.initializer


def _optimise(
    fixed: Any,
    moving: Any,
    start: Any,
    method: Any,
    run: _Run,
    trace: list[MetricTracePoint] | None,
    levels: list[dict[str, Any]] | None,
    recent: deque[tuple[float, ...]] | None = None,
) -> Any:
    """Run one SimpleITK optimisation, feeding the trace, progress and cancellation.

    ``recent`` receives the transform parameters of the latest iterations of the current
    level; its ``maxlen`` sets how many are kept.
    """
    method.SetInitialTransform(start, inPlace=False)

    def on_level() -> None:
        level = int(method.GetCurrentLevel())
        if recent is not None:
            recent.clear()
        if levels is not None:
            if levels:
                levels[-1]["stop_reason"] = method.GetOptimizerStopConditionDescription()
            levels.append({"level": level, "iterations": 0, "stop_reason": ""})

    def record_iteration() -> None:
        level = int(method.GetCurrentLevel())
        iteration = int(method.GetOptimizerIteration())
        metric = float(method.GetMetricValue())
        run.iterations += 1
        if recent is not None:
            recent.append(tuple(float(value) for value in method.GetOptimizerPosition()))
        if trace is not None and np.isfinite(metric):
            trace.append(MetricTracePoint(level=level, iteration=iteration, metric=metric))
        if levels is not None and levels:
            levels[-1]["iterations"] = iteration + 1
            levels[-1].setdefault("first_metric", metric)
            levels[-1]["last_metric"] = metric
        if trace is not None:
            run.report("optimising", level, iteration, metric)

    def on_iteration() -> None:
        # An exception must not cross SimpleITK's callback boundary: it is kept, the
        # optimiser is stopped, and it is raised again once Execute has returned.
        try:
            if run.callback_error is not None or run.poll():
                method.StopRegistration()
                return
            record_iteration()
        except Exception as exc:
            run.callback_error = exc
            method.StopRegistration()

    method.AddCommand(sitk.sitkMultiResolutionIterationEvent, on_level)
    method.AddCommand(sitk.sitkIterationEvent, on_iteration)
    result = method.Execute(fixed, moving)
    if run.callback_error is not None:
        raise run.callback_error
    if run.cancelled:
        raise _CancelledError
    if levels is not None and levels:
        levels[-1]["stop_reason"] = method.GetOptimizerStopConditionDescription()
    return result


def _fixed_corners_lps_mm(fixed: Any) -> Matrix:
    """The eight corner voxel centres of the fixed image, shape ``(8, 3)``, LPS millimetres."""
    last = [size - 1 for size in fixed.GetSize()]
    corners = [
        fixed.TransformIndexToPhysicalPoint([i, j, k])
        for i in (0, last[0])
        for j in (0, last[1])
        for k in (0, last[2])
    ]
    return np.array(corners, dtype=np.float64)


def _window_shift_m(start: Any, recent: deque[tuple[float, ...]], fixed: Any) -> float | None:
    """Largest movement of a fixed-image corner between the oldest and newest kept iteration.

    In metres. ``None`` when fewer than two iterations were kept.
    """
    if len(recent) < 2:
        return None
    corners = _fixed_corners_lps_mm(fixed)
    mapped = []
    for parameters in (recent[0], recent[-1]):
        euler_moving_from_fixed = sitk.Euler3DTransform(start)
        euler_moving_from_fixed.SetParameters(parameters)
        mapped.append(apply_to_points(_matrix_lps_mm(euler_moving_from_fixed), corners))
    return float(np.linalg.norm(mapped[1] - mapped[0], axis=1).max()) / 1000.0


def _overlap_fraction(fixed: Any, moving: Any, T_lps_mm_moving_from_fixed: Any) -> float:
    """Share of fixed-image voxel centres that the transform maps inside the moving image."""
    inside_moving = sitk.Image(moving.GetSize(), sitk.sitkUInt8)
    inside_moving.CopyInformation(moving)
    inside_moving = inside_moving + 1
    mapped = sitk.Resample(
        inside_moving,
        fixed,
        T_lps_mm_moving_from_fixed,
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8,
    )
    return float(sitk.GetArrayViewFromImage(mapped).mean())


def _departure(
    T_start_lps_mm: Matrix, T_final_lps_mm: Matrix, centre: Matrix
) -> tuple[float, float]:
    """How far the optimiser moved: rotation angle (rad) and shift of the centre (m)."""
    relative = T_final_lps_mm[:3, :3] @ T_start_lps_mm[:3, :3].T
    rotation = rotation_angle_rad(_clean_rotation(relative))
    shift_mm = float(
        np.linalg.norm(
            apply_to_points(T_final_lps_mm, centre) - apply_to_points(T_start_lps_mm, centre)
        )
    )
    return rotation, shift_mm / 1000.0


def _clean_rotation(rotation: Matrix) -> Matrix:
    u, _, vt = np.linalg.svd(rotation)
    cleaned: Matrix = u @ vt
    return cleaned


def _matrix_lps_mm(sitk_moving_from_fixed: Any) -> Matrix:
    """4x4 matrix of a rigid SimpleITK transform in its own LPS millimetres."""
    return rigid_ras_m_to_lps_mm(rigid_ras_m_from_sitk_transform(sitk_moving_from_fixed))


def _probe_angles_deg(settings: ImageFitSettings) -> list[float]:
    """Signed rotation angles of the probe starts about each axis of the fixed image."""
    angles = [settings.probe_rotation_deg, -settings.probe_rotation_deg]
    if settings.probe_flips:
        angles.extend(angle for angle in (90.0, -90.0, 180.0) if angle not in angles)
    return angles


def _probe(
    fixed: Any,
    moving: Any,
    final: Any,
    final_metric: float,
    parameters: ImageRegistrationParameters,
    settings: ImageFitSettings,
    fractions: list[float],
    run: _Run,
) -> dict[str, Any]:
    """Search again from rotated starts, to expose a result outside the capture range.

    The result is rotated about each axis of the fixed image, through its centre, by the
    angles of :func:`_probe_angles_deg`. Each rotated start is optimised on the coarsest
    level only, and the similarity it reaches is evaluated on the full-resolution images
    with the same voxel sample as the result. When the best alternative comes within
    ``probe_margin`` of the result it is refined on the remaining levels and evaluated
    again. An alternative that ends clearly better than the result shows that the result is
    not the best alignment.

    The probe cannot prove that a result is the global optimum; it only catches
    alternatives near its starts. It never replaces the result.
    """
    centre = _fixed_centre_lps_mm(fixed)
    centre_mm = np.array(centre)
    T_final = _matrix_lps_mm(final)
    direction = np.array(fixed.GetDirection(), dtype=np.float64).reshape(3, 3)
    margin = settings.probe_margin * abs(final_metric)
    best: dict[str, Any] | None = None
    best_transform: Any = None
    starts: list[dict[str, Any]] = []
    for axis in range(3):
        for angle_deg in _probe_angles_deg(settings):
            run.check()
            Q = np.eye(4)
            Q[:3, :3] = rotation_from_axis_angle(direction[:, axis], np.radians(angle_deg))
            Q[:3, 3] = centre_mm - Q[:3, :3] @ centre_mm
            method = _configure(
                parameters,
                settings,
                fractions,
                levels=slice(0, 1),
                max_iterations=settings.probe_iterations,
            )
            entry: dict[str, Any] = {"axis": axis, "angle_deg": angle_deg, "metric": None}
            starts.append(entry)
            try:
                found = _optimise(
                    fixed, moving, _euler_about(centre, T_final @ Q), method, run, None, None
                )
                entry["metric"] = _evaluate_metric(
                    fixed, moving, found, parameters, settings, fractions
                )
            except RuntimeError:
                if run.cancelled or run.callback_error is not None:
                    raise
                continue
            if best is None or entry["metric"] < best["metric"]:
                best, best_transform = entry, found
    report: dict[str, Any] = {
        "margin": settings.probe_margin,
        "result_metric": final_metric,
        "starts": starts,
        "best_alternative": None,
        "better_alignment_found": False,
    }
    if best is None:
        return report
    best_metric = float(best["metric"])
    alternative = dict(best)
    if final_metric - margin <= best_metric < final_metric + margin and len(fractions) > 1:
        run.check()
        method = _configure(parameters, settings, fractions, levels=slice(1, None))
        try:
            best_transform = _optimise(
                fixed,
                moving,
                _euler_about(centre, _matrix_lps_mm(best_transform)),
                method,
                run,
                None,
                None,
            )
            best_metric = _evaluate_metric(
                fixed, moving, best_transform, parameters, settings, fractions
            )
            alternative["refined_metric"] = best_metric
        except RuntimeError:
            if run.cancelled or run.callback_error is not None:
                raise
    alternative["T_image_moving_from_image_reference"] = rigid_ras_m_from_sitk_transform(
        best_transform
    )
    report["best_alternative"] = alternative
    report["better_alignment_found"] = bool(best_metric < final_metric - margin)
    return report


class _Threads:
    """Set SimpleITK's process-wide default thread count for the duration of a call."""

    def __init__(self, count: int) -> None:
        self._count = count
        self._previous = 0

    def __enter__(self) -> None:
        self._previous = int(sitk.ProcessObject.GetGlobalDefaultNumberOfThreads())
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(self._count)

    def __exit__(self, *exc: object) -> None:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(self._previous)


# --------------------------------------------------------------------------------------
# Public functions
# --------------------------------------------------------------------------------------


def resample_moving_to_fixed_grid(
    fixed: GridImage,
    moving: GridImage,
    T_image_moving_from_image_reference: Transform | None = None,
    *,
    interpolator: str = "linear",
    default_pixel_value: float = 0.0,
) -> GridImage:
    """Resample the moving image onto exactly the fixed image's grid.

    For each fixed-grid voxel centre ``p`` in ``image_reference``, the moving image is
    sampled at ``T_image_moving_from_image_reference @ p``. With ``None`` the two image
    frames are taken to coincide, which shows the alignment before registration.

    Returns a ``float32`` volume with the fixed image's shape and affine and the moving
    volume's id.

    Raises ``CortexNavError(FRAME_MISMATCH)`` when the transform is not
    ``T_image_moving:<moving id>_from_image_reference``.
    """
    if interpolator not in _INTERPOLATORS:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"Unsupported interpolator {interpolator!r}; supported: {', '.join(_INTERPOLATORS)}.",
            "interpolator",
        )
    moving_frame = image_moving_frame(moving.volume_id)
    if T_image_moving_from_image_reference is None:
        sitk_moving_from_fixed = sitk.Euler3DTransform()
    else:
        supplied = T_image_moving_from_image_reference
        if supplied.parent_frame != moving_frame or supplied.child_frame != FRAME_IMAGE_REFERENCE:
            raise CortexNavError(
                ErrorCode.FRAME_MISMATCH,
                f"Resampling the moving image needs T_{moving_frame}_from_"
                f"{FRAME_IMAGE_REFERENCE}; got {supplied.name}.",
                f"transform:{supplied.id}",
            )
        sitk_moving_from_fixed = sitk_transform_from_rigid_ras_m(supplied.as_array())
    resampled = sitk.Resample(
        sitk_image_from_grid(moving),
        sitk_image_from_grid(fixed),
        sitk_moving_from_fixed,
        _INTERPOLATORS[interpolator],
        float(default_pixel_value),
        sitk.sitkFloat32,
    )
    return grid_image_from_sitk(resampled, volume_id=moving.volume_id)


def _transform_pair(
    T_image_moving_from_image_reference: Matrix,
    *,
    registration_id: str,
    moving_frame: str,
    version: int,
    created_utc: str,
    invalid_reason: str | None,
) -> tuple[Transform, Transform]:
    """Build both named directions as transform records."""
    common: dict[str, Any] = {
        "source": "image_registration",
        "version": version,
        "timestamp_utc": created_utc,
        "valid": invalid_reason is None,
        "invalid_reason": invalid_reason,
    }
    forward = Transform.from_array(
        T_image_moving_from_image_reference,
        id=f"{registration_id}.T_image_moving_from_image_reference",
        parent_frame=moving_frame,
        child_frame=FRAME_IMAGE_REFERENCE,
        **common,
    )
    backward = Transform.from_array(
        invert_rigid(T_image_moving_from_image_reference),
        id=f"{registration_id}.T_image_reference_from_image_moving",
        parent_frame=FRAME_IMAGE_REFERENCE,
        child_frame=moving_frame,
        **common,
    )
    return forward, backward


def register_images_rigid(
    fixed: GridImage,
    moving: GridImage,
    parameters: ImageRegistrationParameters | None = None,
    *,
    registration_id: str = "image-registration",
    version: int = 1,
    input_revisions: Mapping[str, int] | None = None,
    initial_T_image_moving_from_image_reference: Transform | None = None,
    progress: ProgressCallback | None = None,
    should_cancel: CancelCheck | None = None,
    job_id: str | None = None,
    created_utc: str | None = None,
) -> ImageRegistrationOutcome:
    """Rigidly register ``moving`` onto ``fixed`` and return both transform directions.

    Parameters
    ----------
    fixed:
        The reference volume; its physical frame is ``image_reference``.
    moving:
        The volume to align; its physical frame is ``image_moving:<moving.volume_id>``.
    parameters:
        Metric, interpolator, optimiser, pyramid, sampling and seed, with further settings
        in ``additional`` (see :class:`ImageFitSettings`). ``None`` means
        :func:`default_image_registration_parameters`.
    registration_id, version:
        Identity of the stored result. The transform ids are
        ``<registration_id>.T_image_moving_from_image_reference`` and
        ``<registration_id>.T_image_reference_from_image_moving``.
    input_revisions:
        Revision of each input for the stored record; ``None`` records revision 1 of both
        volumes under ``volume:<id>``.
    initial_T_image_moving_from_image_reference:
        Optional starting transform, in that direction. It replaces the initialiser.
    progress:
        Called on every optimiser iteration and at the later stages.
    should_cancel:
        Polled on every optimiser iteration and between stages. When it returns true the
        optimiser is stopped at once and ``CortexNavError(JOB_CANCELLED)`` is raised;
        nothing is returned.
    job_id, created_utc:
        Provenance for the record.

    Returns
    -------
    ImageRegistrationOutcome
        Status ``valid`` when no declared failure check fired; ``excessive_residual`` when
        one did (transforms are returned marked ``valid=False``, for inspection);
        ``failed_computation`` when SimpleITK could not run the registration (no
        transforms).

    Raises
    ------
    CortexNavError
        ``JOB_CANCELLED`` on cancellation; ``INVALID_INPUT`` for unsupported settings or
        equal volume ids; ``FRAME_MISMATCH`` for an initial transform in the wrong
        direction; ``NON_FINITE_VALUE``, ``UNSUPPORTED_IMAGE`` or ``INVALID_TRANSFORM`` for
        volumes that cannot be handed to SimpleITK. An exception raised by ``progress`` or
        ``should_cancel`` stops the optimiser and is raised unchanged.
    """
    started_ns = monotonic_ns()
    params = parameters or default_image_registration_parameters()
    _check_parameters(params)
    settings = ImageFitSettings.from_additional(params.additional)
    if fixed.volume_id == moving.volume_id:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The fixed and the moving volume are both {fixed.volume_id!r}; a registration "
            "needs two different volumes.",
            f"volume:{moving.volume_id}",
        )
    moving_frame = image_moving_frame(moving.volume_id)
    created = created_utc or utc_now_iso()
    run = _Run(should_cancel, progress, len(params.shrink_factors), params.max_iterations)
    trace: list[MetricTracePoint] = []
    levels: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {"levels": levels}
    configuration = _processing_configuration(params, settings, fixed, moving)
    try:
        with _Threads(settings.number_of_threads):
            attempt = _attempt(
                fixed,
                moving,
                params,
                settings,
                initial_T_image_moving_from_image_reference,
                run=run,
                trace=trace,
                levels=levels,
                diagnostics=diagnostics,
                configuration=configuration,
            )
    except _CancelledError:
        raise CortexNavError(
            ErrorCode.JOB_CANCELLED,
            f"Image registration {registration_id!r} was cancelled after {run.iterations} "
            "optimiser iteration(s). No output was produced.",
            f"registration:{registration_id}",
            details={"iterations": run.iterations},
        ) from None

    forward: Transform | None = None
    backward: Transform | None = None
    transform_text: str | None = None
    if attempt.T_image_moving_from_image_reference is not None:
        is_valid = attempt.status is RegistrationStatus.VALID
        forward, backward = _transform_pair(
            attempt.T_image_moving_from_image_reference,
            registration_id=registration_id,
            moving_frame=moving_frame,
            version=version,
            created_utc=created,
            invalid_reason=None if is_valid else attempt.detail,
        )
        transform_text = itk_transform_text(attempt.T_image_moving_from_image_reference)
    elapsed_s = (monotonic_ns() - started_ns) / 1e9
    diagnostics["elapsed_s"] = elapsed_s
    diagnostics["accuracy"] = (
        "not measured: accuracy needs independent landmarks with known positions"
    )
    result = ImageRegistrationResult(
        id=registration_id,
        version=version,
        status=attempt.status,
        status_detail=attempt.detail,
        fixed_volume_id=fixed.volume_id,
        moving_volume_id=moving.volume_id,
        input_revisions=(
            {f"volume:{fixed.volume_id}": 1, f"volume:{moving.volume_id}": 1}
            if input_revisions is None
            else dict(input_revisions)
        ),
        parameters=params,
        T_image_moving_from_image_reference_id=None if forward is None else forward.id,
        T_image_reference_from_image_moving_id=None if backward is None else backward.id,
        iterations=int(sum(level["iterations"] for level in levels)),
        final_metric=attempt.final_metric,
        stop_reason=attempt.stop_reason,
        metric_trace=tuple(trace),
        diagnostics=json_safe(diagnostics),
        job_id=job_id,
        created_utc=created,
    )
    return ImageRegistrationOutcome(
        result=result,
        T_image_moving_from_image_reference=forward,
        T_image_reference_from_image_moving=backward,
        resampled_moving=attempt.resampled,
        transform_file_text=transform_text,
        processing_configuration=json_safe(configuration),
        elapsed_s=elapsed_s,
    )


def _processing_configuration(
    parameters: ImageRegistrationParameters,
    settings: ImageFitSettings,
    fixed: GridImage,
    moving: GridImage,
) -> dict[str, Any]:
    """Everything needed to repeat the run, apart from the voxel values."""
    return {
        "parameters": parameters.model_dump(mode="json"),
        "settings": asdict(settings),
        "sampling_seed_given_to_simpleitk": _itk_seed(parameters.seed),
        "library": {"SimpleITK": sitk.Version_VersionString()},
        "transform_direction": (
            "T_image_moving_from_image_reference maps fixed-image points to moving-image "
            "points (the resampling transform); T_image_reference_from_image_moving is its "
            "inverse. Records are RAS metres; the transform file is LPS millimetres, "
            "fixed to moving."
        ),
        "fixed": {
            "volume_id": fixed.volume_id,
            "frame": FRAME_IMAGE_REFERENCE,
            "shape_ijk": list(fixed.shape_ijk),
            "affine_ras_m_from_voxel": np.asarray(fixed.affine_ras_m_from_voxel).tolist(),
        },
        "moving": {
            "volume_id": moving.volume_id,
            "frame": image_moving_frame(moving.volume_id),
            "shape_ijk": list(moving.shape_ijk),
            "affine_ras_m_from_voxel": np.asarray(moving.affine_ras_m_from_voxel).tolist(),
        },
    }


@dataclass
class _Attempt:
    """What one registration attempt produced."""

    status: RegistrationStatus = RegistrationStatus.VALID
    detail: str = ""
    T_image_moving_from_image_reference: Matrix | None = None
    resampled: GridImage | None = None
    final_metric: float | None = None
    stop_reason: str = ""


def _attempt(
    fixed: GridImage,
    moving: GridImage,
    parameters: ImageRegistrationParameters,
    settings: ImageFitSettings,
    initial: Transform | None,
    *,
    run: _Run,
    trace: list[MetricTracePoint],
    levels: list[dict[str, Any]],
    diagnostics: dict[str, Any],
    configuration: dict[str, Any],
) -> _Attempt:
    """Initialise, optimise, check and resample; classify a SimpleITK failure."""
    run.check()
    fixed_image = sitk_image_from_grid(fixed)
    moving_image = sitk_image_from_grid(moving)
    fractions = _level_fractions(int(np.prod(fixed.shape_ijk)), parameters, settings)
    configuration["sampling_fraction_per_level"] = fractions
    attempt = _Attempt()
    recent: deque[tuple[float, ...]] = deque(maxlen=settings.convergence_window + 1)
    try:
        start, configuration["initialisation"] = _initial_transform(
            fixed_image, moving_image, settings, initial, image_moving_frame(moving.volume_id)
        )
        run.check()
        method = _configure(parameters, settings, fractions)
        final = _optimise(fixed_image, moving_image, start, method, run, trace, levels, recent)
        attempt.stop_reason = levels[-1]["stop_reason"] if levels else ""
        run.report("checking", len(levels) - 1, 0, None)
        attempt.final_metric = _evaluate_metric(
            fixed_image, moving_image, final, parameters, settings, fractions
        )
        flags = _quality_flags(
            diagnostics,
            fixed_image=fixed_image,
            start=start,
            final=final,
            initial_metric=_evaluate_metric(
                fixed_image, moving_image, start, parameters, settings, fractions
            ),
            final_metric=attempt.final_metric,
            stop_reason=attempt.stop_reason,
            window_shift_m=_window_shift_m(start, recent, fixed_image),
            overlap_fraction=_overlap_fraction(fixed_image, moving_image, final),
            settings=settings,
        )
        field_of_view = measure_field_of_view(fixed, moving, rigid_ras_m_from_sitk_transform(final))
        diagnostics["field_of_view"] = {
            **field_of_view.as_dict(),
            "max_face_foreground_share": settings.max_face_foreground_share,
            "max_foreground_beyond_face": settings.max_foreground_beyond_face,
        }
        if (
            field_of_view.worst_face_share[2] > settings.max_face_foreground_share
            or field_of_view.worst_unmatched[2] > settings.max_foreground_beyond_face
        ):
            flags.append("field_of_view_cuts_object")
        if settings.probe_rotation_deg > 0.0:
            probe = _probe(
                fixed_image,
                moving_image,
                final,
                attempt.final_metric,
                parameters,
                settings,
                fractions,
                run,
            )
            diagnostics["capture_probe"] = probe
            if probe["better_alignment_found"]:
                flags.append("better_alignment_from_another_start")
        run.check()
        run.report("resampling", len(levels) - 1, 0, None)
        resampled = sitk.Resample(
            moving_image,
            fixed_image,
            final,
            _INTERPOLATORS[parameters.interpolator],
            float(settings.default_pixel_value),
            sitk.sitkFloat32,
        )
        attempt.resampled = grid_image_from_sitk(resampled, volume_id=moving.volume_id)
        attempt.T_image_moving_from_image_reference = rigid_ras_m_from_sitk_transform(final)
    except RuntimeError as exc:
        if run.callback_error is not None:
            raise
        if run.cancelled:
            raise _CancelledError from exc
        message = " ".join(str(exc).split())
        diagnostics["exception"] = message[-2000:]
        diagnostics["error_code"] = ErrorCode.REGISTRATION_FAILED.value
        return _Attempt(
            status=RegistrationStatus.FAILED_COMPUTATION,
            detail=f"SimpleITK could not complete the registration: {message[-400:]}",
            stop_reason=attempt.stop_reason or "exception",
        )
    diagnostics["quality_flags"] = flags
    diagnostics["error_code"] = None
    if flags:
        attempt.status = RegistrationStatus.EXCESSIVE_RESIDUAL
        attempt.detail, code = _failure_detail(flags, field_of_view.describe())
        diagnostics["error_code"] = code.value
    return attempt


def _failure_detail(flags: list[str], field_of_view: str) -> tuple[str, ErrorCode]:
    """Explain the fired checks and choose the error code that names the recovery.

    A result whose only fault is the field of view gets ``FIELD_OF_VIEW_TRUNCATED``: the
    optimisation worked and the remedy is in the images. Anything else is a failed
    optimisation and gets ``REGISTRATION_QUALITY_FAILED``.
    """
    truncated = "field_of_view_cuts_object" in flags
    reasons = " ".join(QUALITY_FLAGS[flag] for flag in flags)
    if truncated:
        reasons += (
            f" {field_of_view} Use images whose field of view holds the whole object with "
            "a margin, then register again."
        )
    if flags == ["field_of_view_cuts_object"]:
        return (
            f"The registration ran but its result cannot be relied on: {reasons} The "
            "transforms are marked invalid.",
            ErrorCode.FIELD_OF_VIEW_TRUNCATED,
        )
    return (
        f"The registration ran but failed its quality checks: {reasons} Inspect the "
        "overlays before using it; the transforms are marked invalid.",
        ErrorCode.REGISTRATION_QUALITY_FAILED,
    )


def _quality_flags(
    diagnostics: dict[str, Any],
    *,
    fixed_image: Any,
    start: Any,
    final: Any,
    initial_metric: float,
    final_metric: float,
    stop_reason: str,
    window_shift_m: float | None,
    overlap_fraction: float,
    settings: ImageFitSettings,
) -> list[str]:
    """Apply the declared failure checks and record what they measured."""
    centre = np.array(_fixed_centre_lps_mm(fixed_image))
    rotation_rad, shift_m = _departure(_matrix_lps_mm(start), _matrix_lps_mm(final), centre)
    at_limit = _ITERATION_LIMIT_TEXT in stop_reason
    converged = not at_limit or (
        window_shift_m is not None and window_shift_m <= settings.convergence_shift_m
    )
    diagnostics.update(
        metric_at_start=initial_metric,
        metric_at_result=final_metric,
        rotation_from_start_rad=rotation_rad,
        centre_shift_from_start_m=shift_m,
        plausible_range={
            "max_rotation_rad": settings.max_plausible_rotation_rad,
            "max_shift_m": settings.max_plausible_shift_m,
        },
        iteration_limit_reached=at_limit,
        final_level_window_shift_m=window_shift_m,
        overlap_fraction=overlap_fraction,
        converged=converged,
    )
    flags: list[str] = []
    if final_metric > initial_metric + settings.metric_rtol * abs(initial_metric):
        flags.append("metric_worse_than_start")
    if not converged:
        flags.append("not_converged")
    if overlap_fraction < settings.min_overlap_fraction:
        flags.append("low_overlap")
    if (
        rotation_rad > settings.max_plausible_rotation_rad
        or shift_m > settings.max_plausible_shift_m
    ):
        flags.append("outside_plausible_range")
        diagnostics["plausible_range"]["exceeded_by"] = (
            f"rotation {np.degrees(rotation_rad):.3g} deg, centre shift {format_mm(shift_m)}"
        )
    return flags
