"""Sub-pixel marker corners from straight-line fits to the marker's four sides.

A blurred corner is rounded, and refiners that look for the corner point itself are pulled
towards the inside of the marker by a few tenths of a pixel. The middle of a side has no such
bias: symmetric blur leaves the edge where it was. So each side is measured at several places
along its length, a line is fitted to it, and the corners are where neighbouring lines meet.
"""

from __future__ import annotations

from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from mri_robot_core.coordinates import Matrix

__all__ = ["refine_quads"]

_PROFILES: Final = 12
"""Places along each side at which the edge is located."""
_SPAN: Final = (0.12, 0.88)
"""Part of each side that is used, keeping clear of the rounded corners."""
_SAMPLES: Final = 25
"""Grey values read across the edge at each place."""
_REACH_MODULES: Final = 1.0
"""Half-length of a profile in marker modules: across the black border on one side, into the
white gap on the other."""
_WINDOW_MODULES: Final = (0.8, 0.5, 0.5, 0.5)
"""Half-width of the part of the profile that locates the edge, per iteration: wide first, to
find an edge that is off, then narrow, to stay clear of the marker's inner pattern."""
_BLACK_BAND_MODULES: Final = (0.5, 1.0)
"""Depth inside the edge at which the black level is read where the pattern behind the border
is black too, so that no white surface is near."""
_BORDER_BAND_MODULES: Final = (0.35, 0.65)
"""The same for a marker without such a place: the middle of the border."""
_BLACK_CLEARANCE_MODULES: Final = 0.4
"""How far to each side the pattern must be black for the black level to be read."""
_WHITE_BAND_MODULES: Final = (0.65, 0.95)
"""Distance outside the edge at which the white level is read: the middle of the gap."""
_MAX_WHITE_DIFFERENCE: Final = 0.25
"""Largest difference between the white beside a side and the brightest side's white, as a
share of the contrast. More means that something lies over the marker's surroundings."""
_MIN_CONTRAST: Final = 12.0
"""Smallest dark-to-bright step, in grey levels, that is measured as an edge."""


def _black_behind(patterns: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """Tell, for every profile, whether the pattern behind the border is black around it.

    ``patterns`` holds each marker as printed, one value per module, border included:
    ``(M, n, n)``. The result has shape ``(M, 4, P)`` in the order of the quads' sides.
    """
    n = patterns.shape[1]
    rows = np.stack(
        [
            patterns[:, 1, :],
            patterns[:, :, -2],
            patterns[:, -2, ::-1],
            patterns[:, ::-1, 1],
        ],
        axis=1,
    )
    s = np.linspace(*_SPAN, _PROFILES) * n
    black = np.ones((*rows.shape[:2], _PROFILES), dtype=bool)
    for shift in (-_BLACK_CLEARANCE_MODULES, _BLACK_CLEARANCE_MODULES):
        black &= rows[:, :, np.floor(s + shift).astype(int)] == 0
    return black


def _black_level(
    grey: NDArray[np.float32], across: Matrix, black_behind: NDArray[np.bool_]
) -> Matrix:
    """Return each marker's black level.

    Blur brightens the border from both sides: from the white gap outside and from white
    cells behind it. The level is therefore read deep inside, where the pattern is black.
    """

    def band(limits: tuple[float, float]) -> Matrix:
        inside = (-across >= limits[0]) & (-across <= limits[1])
        return np.asarray(grey[..., inside].mean(axis=-1), dtype=np.float64)

    places = black_behind.sum(axis=(1, 2))
    deep = (band(_BLACK_BAND_MODULES) * black_behind).sum(axis=(1, 2)) / np.maximum(places, 1)
    return np.where(places > 0, deep, np.median(band(_BORDER_BAND_MODULES), axis=(1, 2)))


def _edge_offsets(
    gray: NDArray[np.float32],
    start: Matrix,
    side: Matrix,
    normal: Matrix,
    module: Matrix,
    window_modules: float,
    black_behind: NDArray[np.bool_],
) -> tuple[Matrix, Matrix, NDArray[np.bool_]]:
    """Locate the edge on every profile.

    Returns signed offsets along the outward normal in pixels, shape ``(M, 4, P)``, weights
    that are zero where there is no dark-to-bright step, and a flag per side telling whether
    the surface beside it is as white as beside the marker's other sides.
    """
    along = np.linspace(*_SPAN, _PROFILES)
    across = np.asarray(np.linspace(-_REACH_MODULES, _REACH_MODULES, _SAMPLES), dtype=np.float64)
    points = (
        start[:, :, None, None, :]
        + along[None, None, :, None, None] * side[:, :, None, None, :]
        + (across[None, None, None, :] * module[:, :, None, None])[..., None]
        * normal[:, :, None, None, :]
    )
    flat = points.astype(np.float32).reshape(-1, _PROFILES * _SAMPLES, 2)
    sampled = cv2.remap(
        gray, flat[..., 0], flat[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    grey = np.asarray(sampled, dtype=np.float32).reshape(points.shape[:-1])
    dark = _black_level(grey, across, black_behind)[:, None]
    outside = (across >= _WHITE_BAND_MODULES[0]) & (across <= _WHITE_BAND_MODULES[1])
    bright = np.median(grey[..., outside].mean(axis=-1), axis=-1)
    contrast = (bright - dark).astype(np.float64)
    whitest = contrast.max(axis=1, keepdims=True)
    clear = (contrast > _MIN_CONTRAST) & (contrast >= (1.0 - _MAX_WHITE_DIFFERENCE) * whitest)
    # The area under the normalised profile gives the edge position without searching for it.
    inner = np.abs(across) <= window_modules + 1e-9
    level = (grey[..., inner] - dark[..., None, None]) / np.where(clear, contrast, 1.0)[
        ..., None, None
    ]
    reach = (across[inner][-1] * module)[:, :, None]
    offsets = (1.0 - 2.0 * level.mean(axis=-1)) * reach
    usable = clear[..., None] & (np.abs(offsets) < reach)
    return np.where(usable, offsets, 0.0), usable.astype(np.float64), clear


def _fit_lines(offsets: Matrix, weights: Matrix) -> tuple[Matrix, Matrix, NDArray[np.bool_]]:
    """Fit ``offset = a + b * s`` on every side, ``s`` running from 0 to 1 along it.

    One reweighting step takes the influence away from profiles that disagree with the rest,
    such as those crossing the edge of something lying over the board.
    """
    s = np.linspace(*_SPAN, _PROFILES)
    for _ in range(2):
        total = np.maximum(weights.sum(axis=-1), 1e-12)
        mean_s = (weights * s).sum(axis=-1) / total
        mean_d = (weights * offsets).sum(axis=-1) / total
        ds = s - mean_s[..., None]
        spread = np.maximum((weights * ds**2).sum(axis=-1), 1e-12)
        b = (weights * ds * (offsets - mean_d[..., None])).sum(axis=-1) / spread
        a = mean_d - b * mean_s
        residual = np.abs(offsets - a[..., None] - b[..., None] * s)
        scale = np.maximum(1.5 * np.median(residual, axis=-1), 0.05)[..., None]
        weights = weights * np.minimum(1.0, scale / np.maximum(residual, 1e-12))
    return a, b, (weights > 0.0).sum(axis=-1) >= _PROFILES // 2


def refine_quads(
    gray: NDArray[np.uint8], quads: Matrix, patterns: NDArray[np.uint8]
) -> tuple[Matrix, NDArray[np.bool_]]:
    """Refine marker outlines found by the ArUco detector.

    ``quads`` is ``(M, 4, 2)`` in pixels, corners clockwise in the image from the marker's own
    top-left. ``patterns`` is ``(M, n, n)``: each marker as printed, one value per module
    including the black border, 0 for black.

    Returns refined corners of the same shape and a flag per marker: ``False`` when a side
    could not be measured, when the surface beside one side is darker than beside the others
    (something covers part of the marker or its surroundings, and the outline cannot be
    trusted), or when the outline moved by more than a module. Such a marker's corners should
    not be used.
    """
    modules_per_side = patterns.shape[1]
    black_behind = _black_behind(patterns)
    original = np.asarray(quads, dtype=np.float64)
    corners = original.copy()
    image = gray.astype(np.float32)
    good = np.ones(len(corners), dtype=bool)
    following = np.roll(corners, -1, axis=1)
    lengths = np.maximum(np.linalg.norm(following - corners, axis=2), 1e-9)
    area = 0.5 * np.abs(
        (corners[..., 0] * following[..., 1] - corners[..., 1] * following[..., 0]).sum(axis=1)
    )
    # Width of a module measured across each side, which perspective makes narrower than a
    # module measured along it.
    module = area[:, None] / lengths / modules_per_side
    for window in _WINDOW_MODULES:
        side = np.roll(corners, -1, axis=1) - corners
        length = np.maximum(np.linalg.norm(side, axis=2, keepdims=True), 1e-9)
        # Clockwise in an image whose y axis points down: outward is the side turned by -90.
        normal = np.stack([side[..., 1], -side[..., 0]], axis=-1) / length
        offsets, weights, clear = _edge_offsets(
            image, corners, side, normal, module, window, black_behind
        )
        a, b, measured = _fit_lines(offsets, weights)
        good &= (measured & clear).all(axis=1)
        begin = corners + a[..., None] * normal
        direction = side + b[..., None] * normal
        before, before_dir = np.roll(begin, 1, axis=1), np.roll(direction, 1, axis=1)
        cross = before_dir[..., 0] * direction[..., 1] - before_dir[..., 1] * direction[..., 0]
        parallel = np.abs(cross) < 1e-6 * length[..., 0] ** 2
        good &= ~parallel.any(axis=1)
        gap = begin - before
        distance = (gap[..., 0] * direction[..., 1] - gap[..., 1] * direction[..., 0]) / np.where(
            parallel, 1.0, cross
        )
        moved = before + distance[..., None] * before_dir
        corners = np.where(good[:, None, None], moved, corners)
    shift = np.linalg.norm(corners - original, axis=2).max(axis=1)
    return corners, good & np.isfinite(corners).all(axis=(1, 2)) & (shift <= module.max(axis=1))
