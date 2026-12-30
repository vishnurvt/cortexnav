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
_SAMPLES: Final = 21
"""Grey values read across the edge at each place."""
_REACH_MODULES: Final = 0.8
"""Half-length of a profile in marker modules: inside the black border, inside the white gap."""
_ITERATIONS: Final = 3
_MIN_CONTRAST: Final = 12.0
"""Smallest dark-to-bright step, in grey levels, that is measured as an edge."""


def _edge_offsets(
    gray: NDArray[np.float32], start: Matrix, side: Matrix, normal: Matrix, reach: Matrix
) -> tuple[Matrix, Matrix]:
    """Locate the edge on every profile.

    Returns signed offsets along the outward normal in pixels, shape ``(M, 4, P)``, and
    weights that are zero where there is no dark-to-bright step.
    """
    along = np.linspace(*_SPAN, _PROFILES)
    across = np.linspace(-1.0, 1.0, _SAMPLES)
    points = (
        start[:, :, None, None, :]
        + along[None, None, :, None, None] * side[:, :, None, None, :]
        + (across[None, None, None, :] * reach[:, :, None, None])[..., None]
        * normal[:, :, None, None, :]
    )
    flat = points.astype(np.float32).reshape(-1, _PROFILES * _SAMPLES, 2)
    grey = cv2.remap(
        gray, flat[..., 0], flat[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).reshape(points.shape[:-1])
    tail = _SAMPLES // 6
    dark = grey[..., :tail].mean(axis=-1)
    bright = grey[..., -tail:].mean(axis=-1)
    step = (bright - dark).astype(np.float64)
    usable = step > _MIN_CONTRAST
    # The area under the normalised profile gives the edge position without searching for it.
    share = (grey - dark[..., None]).mean(axis=-1) / np.where(usable, step, 1.0)
    offsets = (1.0 - 2.0 * share) * reach[:, :, None]
    usable &= np.abs(offsets) < reach[:, :, None]
    return np.where(usable, offsets, 0.0), usable.astype(np.float64)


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
    gray: NDArray[np.uint8], quads: Matrix, modules_per_side: int
) -> tuple[Matrix, NDArray[np.bool_]]:
    """Refine marker outlines found by the ArUco detector.

    ``quads`` is ``(M, 4, 2)`` in pixels, corners clockwise in the image. Returns refined
    corners of the same shape and a flag per marker: ``False`` when a side could not be
    measured or the outline moved by more than a module, in which case the marker's corners
    should not be used.
    """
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
    for _ in range(_ITERATIONS):
        side = np.roll(corners, -1, axis=1) - corners
        length = np.maximum(np.linalg.norm(side, axis=2, keepdims=True), 1e-9)
        # Clockwise in an image whose y axis points down: outward is the side turned by -90.
        normal = np.stack([side[..., 1], -side[..., 0]], axis=-1) / length
        offsets, weights = _edge_offsets(image, corners, side, normal, _REACH_MODULES * module)
        a, b, measured = _fit_lines(offsets, weights)
        good &= measured.all(axis=1)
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
