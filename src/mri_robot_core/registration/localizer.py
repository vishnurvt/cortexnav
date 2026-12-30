"""Refine an approximate fiducial position to the centroid of the marker in the image.

A click on a marker is rarely at its centre. :func:`localize_fiducial` measures the centre
from the image itself, so that image-space fiducial positions are measured, not typed in.

Method
------
All distances are physical: voxel centres are mapped to RAS metres through the affine, so
anisotropic and oblique grids are handled without resampling.

1. Around the current centre (first the click), the **window** is every voxel centre within
   ``radius_m`` and the **shell** is every voxel centre between ``radius_m`` and
   ``SHELL_FACTOR * radius_m``.
2. The background is the median of the shell and the noise is 1.4826 times the median
   absolute deviation of the shell.
3. Each window voxel gets the weight ``max(s - max(threshold_fraction * peak,
   NOISE_SIGMAS * noise), 0)``, where ``s`` is its intensity above the background (below it
   for a dark marker) and ``peak`` is the largest ``s`` in the window. Thresholding at a
   fraction of the peak keeps neighbouring tissue of moderate intensity out of the centroid.
4. The new centre is the weighted mean of the voxel positions. Steps 1 to 4 repeat until
   the centre moves less than ``tolerance_m``, so the window ends up centred on the marker
   and does not cut it asymmetrically.

A marker is reported only when its peak stands ``min_contrast_to_noise`` noise deviations
above the background, its contrast is at least ``min_relative_contrast`` of the image's
intensity range, at least ``MIN_SUPPORT_VOXELS`` voxels carry weight, the weight is
concentrated inside the window (``min_containment``), and the centre stays within
``radius_m`` of the click. Otherwise ``FIDUCIAL_NOT_FOUND`` is raised with the measured
values.

Containment is 1 for a compact marker no larger than 80 % of the radius. A rod through the
window gives about 0.8 and a sheet about 0.64, so the default limit of 0.9 rejects both.

The search window must lie inside the volume, at the click and at the refined centre: a
marker cut by the edge of the volume has no measurable centre.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mri_robot_core.coordinates import Matrix, apply_to_points, invert_affine, require_affine
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import (
    CoreModel,
    Count,
    FiniteFloat,
    NonNegativeFloat,
    Point,
    PositiveFloat,
    UnitInterval,
    Vector3,
    is_image_frame,
)
from mri_robot_core.registration._common import format_mm

__all__ = [
    "DEFAULT_LOCALIZER_RADIUS_M",
    "MIN_SUPPORT_VOXELS",
    "NOISE_SIGMAS",
    "SHELL_FACTOR",
    "FiducialLocalization",
    "localize_fiducial",
]

DEFAULT_LOCALIZER_RADIUS_M: Final = 0.006
"""Default search radius, 6 mm: a few millimetres of click error around a marker of a few
millimetres."""

SHELL_FACTOR: Final = 1.6
"""Outer radius of the background shell as a multiple of the search radius. The shell then
has about three times the volume of the window, enough voxels for a stable median."""

NOISE_SIGMAS: Final = 3.0
"""Voxels within this many noise deviations of the background never carry weight."""

MIN_SUPPORT_VOXELS: Final = 4
"""Fewest weighted voxels for a centroid to be meaningful. A single bright voxel is noise or
a marker too small for the grid; its centre cannot be measured below the voxel size."""

MIN_SHELL_VOXELS: Final = 12
"""Fewest shell voxels needed to estimate the background."""

MAX_CONTRAST_TO_NOISE: Final = 1e6
"""Reported contrast-to-noise is capped here; a noiseless image would give infinity."""

_BOUNDARY_FRACTION: Final = 0.8
"""Weight beyond this fraction of the radius counts as touching the window boundary."""


class FiducialLocalization(CoreModel):
    """A refined fiducial position with the measurements that support it.

    ``point`` is the refined position in the image frame of the click, in metres.
    ``background``, ``noise_sigma`` and ``peak_contrast`` are in the image's own intensity
    units. ``containment`` is the share of the centroid weight that lies within 80 % of the
    search radius of the refined centre. ``quality`` is
    ``containment * min(1, contrast_to_noise / (2 * min_contrast_to_noise))``: 1 for a
    compact marker well above the detection limit, at most 0.5 for one at the limit.
    """

    point: Point
    initial_position_m: Vector3
    shift_m: NonNegativeFloat
    radius_m: PositiveFloat
    polarity: Literal["bright", "dark"]
    background: FiniteFloat
    noise_sigma: NonNegativeFloat
    peak_contrast: NonNegativeFloat
    contrast_to_noise: NonNegativeFloat
    support_voxels: Count
    containment: UnitInterval
    quality: UnitInterval
    iterations: Count
    converged: bool


def _not_found(reason: str, approximate: Point, details: dict[str, Any]) -> CortexNavError:
    return CortexNavError(
        ErrorCode.FIDUCIAL_NOT_FOUND,
        f"No marker was found at {approximate.id!r}: {reason}",
        f"point:{approximate.id}",
        details=details,
    )


def _check_arguments(
    data: NDArray[Any],
    approximate: Point,
    polarity: str,
    limits: dict[str, tuple[float, bool]],
) -> None:
    """Reject input that cannot describe a localisation problem."""
    if data.ndim != 3 or data.dtype.kind not in "fiu":
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"data_ijk must be a real-valued 3D array; got shape {data.shape} and type "
            f"{data.dtype}.",
            "data_ijk",
        )
    if not is_image_frame(approximate.frame):
        raise CortexNavError(
            ErrorCode.FRAME_MISMATCH,
            f"The approximate position {approximate.id!r} is expressed in "
            f"{approximate.frame!r}; a marker is localised in an image frame.",
            f"point:{approximate.id}",
        )
    if polarity not in ("bright", "dark"):
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"polarity must be 'bright' or 'dark'; got {polarity!r}.",
            "polarity",
        )
    for name, (value, ok) in limits.items():
        if not ok:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT, f"{name} is out of range: {value!r}.", name
            )


@dataclass(frozen=True)
class _Neighbourhood:
    """Voxels near the click: positions in RAS metres and intensities, row for row."""

    positions_m: Matrix
    values: Matrix


def _face_margin_m(A_voxel_from_image: Matrix, shape: tuple[int, ...], position_m: Matrix) -> float:
    """Distance in metres from a position to the nearest face of the volume.

    The volume is the union of its voxels, so its faces lie half a voxel beyond the outermost
    voxel centres. The result is negative for a position outside the volume.
    """
    index = apply_to_points(A_voxel_from_image, position_m)
    per_metre = np.linalg.norm(A_voxel_from_image[:3, :3], axis=1)
    extent = np.array(shape, dtype=np.float64)
    return float(np.min(np.minimum(index + 0.5, extent - 0.5 - index) / per_metre))


def _require_window_inside(
    A_voxel_from_image: Matrix,
    shape: tuple[int, ...],
    position_m: Matrix,
    radius_m: float,
    approximate: Point,
    *,
    what: str,
) -> None:
    """Refuse a search window that the edge of the volume would cut."""
    margin_m = _face_margin_m(A_voxel_from_image, shape, position_m)
    if margin_m < 0.0:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The {what} {approximate.id!r} lies outside the volume of shape "
            f"{tuple(int(n) for n in shape)}, {format_mm(-margin_m)} beyond its nearest face.",
            f"point:{approximate.id}",
            details={"face_margin_m": margin_m},
        )
    if margin_m < radius_m:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The {what} {approximate.id!r} is {format_mm(margin_m)} from the edge of the "
            f"volume, closer than the search radius of {format_mm(radius_m)}; a marker cut by "
            "the edge cannot be centred. Reduce the radius or use a marker inside the volume.",
            f"point:{approximate.id}",
            details={"face_margin_m": margin_m, "radius_m": radius_m},
        )


def _neighbourhood(
    data: NDArray[Any],
    A_image_from_voxel: Matrix,
    A_voxel_from_image: Matrix,
    approximate: Point,
    reach_m: float,
) -> _Neighbourhood:
    """Collect every voxel whose centre is within ``reach_m`` of the click."""
    click_m = approximate.as_array()
    click_index = apply_to_points(A_voxel_from_image, click_m)
    half = np.ceil(reach_m * np.linalg.norm(A_voxel_from_image[:3, :3], axis=1)).astype(int) + 1
    low = np.maximum(np.floor(click_index).astype(int) - half, 0)
    high = np.minimum(np.ceil(click_index).astype(int) + half + 1, np.array(data.shape))
    grid = np.meshgrid(
        *(np.arange(lo, hi) for lo, hi in zip(low, high, strict=True)), indexing="ij"
    )
    indices = np.stack([axis.ravel() for axis in grid], axis=1).astype(np.float64)
    box = (slice(low[0], high[0]), slice(low[1], high[1]), slice(low[2], high[2]))
    values = np.asarray(data[box], dtype=np.float64).ravel()
    positions = apply_to_points(A_image_from_voxel, indices)
    near = np.linalg.norm(positions - click_m, axis=1) <= reach_m
    if not np.isfinite(values[near]).all():
        raise CortexNavError(
            ErrorCode.NON_FINITE_VALUE,
            f"The image contains NaN or infinite values near {approximate.id!r}.",
            "data_ijk",
        )
    return _Neighbourhood(positions_m=positions[near], values=values[near])


@dataclass(frozen=True)
class _Centroid:
    """One evaluation of the weighted centroid around a centre."""

    centre_m: Matrix
    background: float
    noise: float
    peak: float
    support: int
    containment: float


def _centroid(
    region: _Neighbourhood,
    centre_m: Matrix,
    *,
    radius_m: float,
    sign: float,
    threshold_fraction: float,
) -> _Centroid | None:
    """Weighted centroid of the window around ``centre_m``; ``None`` when nothing stands out.

    Raises ``CortexNavError(INVALID_INPUT)`` when the window or its shell hold too few voxels.
    """
    distance = np.linalg.norm(region.positions_m - centre_m, axis=1)
    window = distance <= radius_m
    shell = (distance > radius_m) & (distance <= SHELL_FACTOR * radius_m)
    if int(shell.sum()) < MIN_SHELL_VOXELS or int(window.sum()) < MIN_SUPPORT_VOXELS:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"A search radius of {format_mm(radius_m)} holds {int(window.sum())} voxel(s) "
            f"and its background shell {int(shell.sum())}; that is too few for this voxel "
            "size. Enlarge the radius.",
            "radius_m",
            details={"window_voxels": int(window.sum()), "shell_voxels": int(shell.sum())},
        )
    background = float(np.median(region.values[shell]))
    noise = 1.4826 * float(np.median(np.abs(region.values[shell] - background)))
    signal = sign * (region.values[window] - background)
    peak = float(signal.max())
    weights = np.clip(signal - max(threshold_fraction * peak, NOISE_SIGMAS * noise), 0.0, None)
    total = float(weights.sum())
    if peak <= 0.0 or total <= 0.0:
        return None
    inner = distance[window] <= _BOUNDARY_FRACTION * radius_m
    return _Centroid(
        centre_m=(weights[:, None] * region.positions_m[window]).sum(axis=0) / total,
        background=background,
        noise=noise,
        peak=peak,
        support=int((weights > 0.0).sum()),
        containment=float(weights[inner].sum() / total),
    )


def localize_fiducial(
    data_ijk: ArrayLike,
    affine_ras_m_from_voxel: ArrayLike,
    approximate: Point,
    *,
    radius_m: float = DEFAULT_LOCALIZER_RADIUS_M,
    polarity: Literal["bright", "dark"] = "bright",
    threshold_fraction: float = 0.5,
    min_contrast_to_noise: float = 8.0,
    min_relative_contrast: float = 0.05,
    min_containment: float = 0.9,
    max_iterations: int = 30,
    tolerance_m: float = 1e-7,
) -> FiducialLocalization:
    """Refine an approximate marker position to the intensity-weighted centroid.

    Parameters
    ----------
    data_ijk:
        The volume, indexed ``[i, j, k]``.
    affine_ras_m_from_voxel:
        4x4 affine mapping ``(i, j, k)`` voxel indices to RAS metres in the image frame.
    approximate:
        The click: a point in the image frame of this volume, in metres.
    radius_m:
        Search radius in metres. The marker and the click error must fit inside it, and the
        refined centre is never further than this from the click.
    polarity:
        ``"bright"`` for a marker brighter than its surroundings, ``"dark"`` for a darker one.
    threshold_fraction:
        Fraction of the peak contrast below which a voxel carries no weight.
    min_contrast_to_noise, min_relative_contrast, min_containment:
        Detection limits described in the module documentation.
    max_iterations, tolerance_m:
        Stop rule of the re-centring loop.

    Returns
    -------
    FiducialLocalization
        The refined point (same frame, id, label and source ids as ``approximate``) and its
        quality measures.

    Raises
    ------
    CortexNavError
        ``FIDUCIAL_NOT_FOUND`` when no marker meets the detection limits, ``FRAME_MISMATCH``
        when the click is not in an image frame, ``INVALID_INPUT`` for a click outside the
        volume, a radius too small for the voxel size or a bad argument, and
        ``NON_FINITE_VALUE`` when the neighbourhood contains NaN or infinity.
    """
    data = np.asarray(data_ijk)
    _check_arguments(
        data,
        approximate,
        polarity,
        {
            "radius_m": (radius_m, radius_m > 0.0),
            "threshold_fraction": (threshold_fraction, 0.0 <= threshold_fraction < 1.0),
            "min_contrast_to_noise": (min_contrast_to_noise, min_contrast_to_noise > 0.0),
            "min_relative_contrast": (min_relative_contrast, 0.0 <= min_relative_contrast <= 1.0),
            "min_containment": (min_containment, 0.0 <= min_containment <= 1.0),
            "max_iterations": (max_iterations, max_iterations >= 1),
            "tolerance_m": (tolerance_m, tolerance_m > 0.0),
        },
    )
    A_image_from_voxel = require_affine(affine_ras_m_from_voxel, name="affine_ras_m_from_voxel")
    A_voxel_from_image = invert_affine(A_image_from_voxel, name="affine_ras_m_from_voxel")
    click_m = approximate.as_array()
    _require_window_inside(
        A_voxel_from_image, data.shape, click_m, radius_m, approximate, what="position"
    )
    region = _neighbourhood(
        data, A_image_from_voxel, A_voxel_from_image, approximate, (1.0 + SHELL_FACTOR) * radius_m
    )
    details: dict[str, Any] = {"radius_m": radius_m, "polarity": polarity}
    sign = 1.0 if polarity == "bright" else -1.0

    centre = click_m.copy()
    converged = False
    iterations = 0
    found: _Centroid | None = None
    while iterations < max_iterations and not converged:
        iterations += 1
        found = _centroid(
            region, centre, radius_m=radius_m, sign=sign, threshold_fraction=threshold_fraction
        )
        if found is None:
            raise _not_found(
                f"nothing within {format_mm(radius_m)} is {polarity}er than its surroundings.",
                approximate,
                details,
            )
        shift = float(np.linalg.norm(found.centre_m - click_m))
        if shift > radius_m:
            raise _not_found(
                f"the nearest {polarity} structure is centred {format_mm(shift)} from the "
                f"position, beyond the search radius of {format_mm(radius_m)}.",
                approximate,
                {**details, "shift_m": shift},
            )
        converged = float(np.linalg.norm(found.centre_m - centre)) < tolerance_m
        centre = found.centre_m
    assert found is not None
    _require_window_inside(
        A_voxel_from_image, data.shape, centre, radius_m, approximate, what="refined centre of"
    )

    contrast_to_noise = (
        min(found.peak / found.noise, MAX_CONTRAST_TO_NOISE)
        if found.noise > 0.0
        else MAX_CONTRAST_TO_NOISE
    )
    intensity_range = float(data.max()) - float(data.min())
    relative_contrast = found.peak / intensity_range if intensity_range > 0.0 else 0.0
    details.update(
        background=found.background,
        noise_sigma=found.noise,
        peak_contrast=found.peak,
        contrast_to_noise=contrast_to_noise,
        relative_contrast=relative_contrast,
        support_voxels=found.support,
        containment=found.containment,
    )
    for failed, reason in (
        (
            contrast_to_noise < min_contrast_to_noise,
            f"the strongest {polarity} structure differs from the background by "
            f"{contrast_to_noise:.3g} noise deviations; a marker needs at least "
            f"{min_contrast_to_noise:.3g}.",
        ),
        (
            relative_contrast < min_relative_contrast,
            f"the contrast is {relative_contrast:.3g} of the image's intensity range; a marker "
            f"needs at least {min_relative_contrast:.3g}.",
        ),
        (
            found.support < MIN_SUPPORT_VOXELS,
            f"only {found.support} voxel(s) stand out, fewer than the {MIN_SUPPORT_VOXELS} "
            "needed to measure a centre.",
        ),
        (
            found.containment < min_containment,
            f"the {polarity} structure reaches the edge of the {format_mm(radius_m)} search "
            f"radius (containment {found.containment:.3g}, needed {min_containment:.3g}); it "
            "is larger than a marker, or the radius is too small.",
        ),
    ):
        if failed:
            raise _not_found(reason, approximate, details)
    return FiducialLocalization(
        point=approximate.updated(position_m=tuple(float(value) for value in centre)),
        initial_position_m=tuple(float(value) for value in click_m),
        shift_m=float(np.linalg.norm(centre - click_m)),
        radius_m=radius_m,
        polarity=polarity,
        background=found.background,
        noise_sigma=found.noise,
        peak_contrast=found.peak,
        contrast_to_noise=contrast_to_noise,
        support_voxels=found.support,
        containment=found.containment,
        quality=found.containment * min(1.0, contrast_to_noise / (2.0 * min_contrast_to_noise)),
        iterations=iterations,
        converged=converged,
    )
