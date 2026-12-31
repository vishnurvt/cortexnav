"""Synthetic camera: images of the marker board by projection and warping.

For every output pixel the renderer casts nine rays through the declared lens model,
intersects them with the board plane and looks up the printed board's texture there. The
average of the nine is the pixel's value, as on a sensor whose pixels integrate light over
their area. No detected or projected corner is ever drawn, so the marker edges in the image
are where the geometry puts them, to a small fraction of a pixel.

Image coordinates follow OpenCV: the centre of the top-left pixel is ``(0, 0)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, TypeAlias

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import Field, model_validator
from typing_extensions import Self

from mri_robot_core.coordinates import Matrix, require_rigid
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import CoreModel, NonNegativeFloat, PositiveFloat
from mri_robot_tracking.calibration import (
    TrackingCalibration,
    aruco_dictionary,
    board_object_points,
    board_size_m,
    undistort_pixels,
)

__all__ = ["BoardAppearance", "BoardRenderer", "ImageConditions", "OccluderRegion"]

FloatImage = NDArray[np.float32]

_SUPERSAMPLE: Final = 3
_TEXELS_PER_MODULE: Final = 20
_SEARCH_STEP_PX: Final = 8
_OCCLUDER_GREY: Final = 118.0


class BoardAppearance(CoreModel):
    """The printed plate: its white margin around the grid and its grey levels (0 to 255)."""

    margin_m: PositiveFloat
    white_level: float = Field(default=215.0, ge=0.0, le=255.0)
    black_level: float = Field(default=28.0, ge=0.0, le=255.0)


class OccluderRegion(CoreModel):
    """A matt grey sheet over part of the plate.

    ``u`` runs from 0 at the plate's left edge to 1 at its right edge, ``v`` from top to
    bottom, both including the white margin. ``0, 0, 1, 1`` hides the whole plate.
    """

    u_min: float = Field(ge=0.0, le=1.0)
    v_min: float = Field(ge=0.0, le=1.0)
    u_max: float = Field(ge=0.0, le=1.0)
    v_max: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.u_min >= self.u_max or self.v_min >= self.v_max:
            raise ValueError("an occluder needs u_min < u_max and v_min < v_max")
        return self


class ImageConditions(CoreModel):
    """Optical and sensor conditions of a sequence.

    * ``defocus_sigma_px``: Gaussian blur applied to the whole image.
    * ``exposure_s``: shutter time. The frame's timestamp is the middle of the exposure and
      motion during it is averaged into the image.
    * ``noise_sigma``: standard deviation of additive Gaussian noise in grey levels.
    * ``illumination_gradient``: relative brightness change from the image centre to its
      right edge; the same amount, halved, applies from the centre to the bottom.
    * ``brightness``: overall brightness factor.
    """

    defocus_sigma_px: NonNegativeFloat = 0.6
    exposure_s: NonNegativeFloat = 0.0
    noise_sigma: NonNegativeFloat = 2.0
    illumination_gradient: float = Field(default=0.15, ge=-0.6, le=0.6)
    brightness: float = Field(default=1.0, gt=0.0, le=2.0)


_SceneKey: TypeAlias = "tuple[tuple[bytes, ...], ImageConditions, OccluderRegion | None]"


class BoardRenderer:
    """Renders 8-bit grey images of the calibrated board for given camera-frame poses."""

    def __init__(
        self,
        calibration: TrackingCalibration,
        appearance: BoardAppearance,
        *,
        background_seed: int = 0,
    ) -> None:
        self.calibration = calibration
        self.appearance = appearance
        camera = calibration.camera
        self._width, self._height = camera.image_width_px, camera.image_height_px
        grid_w, grid_h = board_size_m(calibration.board)
        self._plate_m = (grid_w + 2 * appearance.margin_m, grid_h + 2 * appearance.margin_m)
        self._texel_m, self._texture = self._build_texture()
        self._rays = self._build_rays()
        self._background = self._build_background(background_seed)
        self._last_scene: tuple[_SceneKey, FloatImage] | None = None

    # ------------------------------------------------------------------ preparation

    def _build_texture(self) -> tuple[float, FloatImage]:
        """Return the texel size in metres and the plate as printed, in grey levels."""
        board = self.calibration.board
        dictionary = aruco_dictionary(board.dictionary)
        modules = int(dictionary.markerSize) + 2
        side = modules * _TEXELS_PER_MODULE
        texel = board.marker_length_m / side
        for name, length in (
            ("marker_separation_m", board.marker_separation_m),
            ("margin_m", self.appearance.margin_m),
        ):
            if abs(length / texel - round(length / texel)) > 1e-6:
                raise CortexNavError(
                    ErrorCode.INVALID_INPUT,
                    f"{name} = {length:g} m is not a whole number of {texel * 1e3:g} mm texels, "
                    "so the board cannot be drawn exactly.",
                    f"board_appearance.{name}",
                )
        width, height = (round(length / texel) for length in self._plate_m)
        ink = np.full((height, width), 255, dtype=np.uint8)
        for marker, corners in zip(board.marker_ids, board_object_points(board), strict=True):
            left, top = (round((c + self.appearance.margin_m) / texel) for c in corners[0, :2])
            ink[top : top + side, left : left + side] = cv2.aruco.generateImageMarker(
                dictionary, marker, side
            )
        look = self.appearance
        return texel, np.where(ink > 127, look.white_level, look.black_level).astype(np.float32)

    def _build_rays(self) -> FloatImage:
        """Return normalised ray coordinates for every sub-pixel, ``(H*s, W*s, 2)``."""
        s = _SUPERSAMPLE
        u = (np.arange(self._width * s) + 0.5) / s - 0.5
        v = (np.arange(self._height * s) + 0.5) / s - 0.5
        uu, vv = np.meshgrid(u, v)
        rays = undistort_pixels(self.calibration.camera, np.stack([uu, vv], axis=-1).reshape(-1, 2))
        return rays.astype(np.float32).reshape(self._height * s, self._width * s, 2)

    def _build_background(self, seed: int) -> FloatImage:
        """Return a bench-like backdrop: uneven grey tones with straight-edged objects."""
        rng = np.random.default_rng([seed, 0xBAC4])
        coarse = rng.uniform(85.0, 150.0, size=(7, 9)).astype(np.float32)
        image = cv2.resize(coarse, (self._width, self._height), interpolation=cv2.INTER_CUBIC)
        for _ in range(14):
            centre = (
                float(rng.uniform(0, self._width)),
                float(rng.uniform(0, self._height)),
            )
            size = (float(rng.uniform(20, 160)), float(rng.uniform(8, 90)))
            box = cv2.boxPoints((centre, size, float(rng.uniform(0, 180))))
            cv2.fillConvexPoly(
                image, np.round(box).astype(np.int32), float(rng.uniform(40, 200)), cv2.LINE_AA
            )
        return np.asarray(cv2.GaussianBlur(image, (0, 0), 1.2), dtype=np.float32)

    # -------------------------------------------------------------------- rendering

    def _plate_window(self, camera_to_plate: Matrix) -> tuple[slice, slice] | None:
        """Return the pixel rows and columns that can contain the plate, or ``None``."""
        s = _SUPERSAMPLE
        rows = np.unique(np.append(np.arange(0, self._height, _SEARCH_STEP_PX), self._height - 1))
        cols = np.unique(np.append(np.arange(0, self._width, _SEARCH_STEP_PX), self._width - 1))
        rays = self._rays[np.ix_(rows * s + s // 2, cols * s + s // 2)]
        x, y, inverse_depth = self._to_plate(rays, camera_to_plate)
        inside = (inverse_depth > 0) & (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1)
        if not inside.any():
            return None
        r, c = np.nonzero(inside)
        return (
            slice(
                max(int(rows[r.min()]) - _SEARCH_STEP_PX, 0),
                min(int(rows[r.max()]) + _SEARCH_STEP_PX + 1, self._height),
            ),
            slice(
                max(int(cols[c.min()]) - _SEARCH_STEP_PX, 0),
                min(int(cols[c.max()]) + _SEARCH_STEP_PX + 1, self._width),
            ),
        )

    def _to_plate(
        self, rays: FloatImage, camera_to_plate: Matrix
    ) -> tuple[FloatImage, FloatImage, FloatImage]:
        """Intersect rays with the board plane.

        Returns plate coordinates as fractions of its width and height, and the inverse of
        the camera-frame depth of the intersection (positive in front of the camera).
        """
        m = camera_to_plate.astype(np.float32)
        a, b = rays[..., 0], rays[..., 1]
        w = m[2, 0] * a + m[2, 1] * b + m[2, 2]
        safe = np.where(np.abs(w) < 1e-9, np.float32(1e-9), w)
        x = (m[0, 0] * a + m[0, 1] * b + m[0, 2]) / safe
        y = (m[1, 0] * a + m[1, 1] * b + m[1, 2]) / safe
        return x, y, w

    def _composite(
        self, canvas: FloatImage, T: Matrix, occluder: OccluderRegion | None
    ) -> FloatImage:
        """Return ``canvas`` with the plate drawn over it at ``T_camera_from_marker_board``."""
        plane = np.column_stack([T[:3, 0], T[:3, 1], T[:3, 3]])
        faces_camera = float(T[:3, 2] @ T[:3, 3]) > 0.0
        if abs(np.linalg.det(plane)) < 1e-9:
            return canvas  # seen exactly edge-on: the plate has no area in the image
        margin = self.appearance.margin_m
        plate_w, plate_h = self._plate_m
        to_fraction = np.array(
            [[1 / plate_w, 0, margin / plate_w], [0, 1 / plate_h, margin / plate_h], [0, 0, 1]]
        )
        camera_to_plate = to_fraction @ np.linalg.inv(plane)
        window = self._plate_window(camera_to_plate)
        if window is None:
            return canvas
        rows, cols = window
        s = _SUPERSAMPLE
        rays = self._rays[rows.start * s : rows.stop * s, cols.start * s : cols.stop * s]
        x, y, inverse_depth = self._to_plate(rays, camera_to_plate)
        inside = (inverse_depth > 0) & (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1)
        if faces_camera:
            height, width = self._texture.shape
            map_x = np.where(inside, x * width - 0.5, 0).astype(np.float32)
            map_y = np.where(inside, y * height - 0.5, 0).astype(np.float32)
            colour = cv2.remap(
                self._texture, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
        else:
            colour = np.full(x.shape, self.appearance.white_level, dtype=np.float32)
        if occluder is not None:
            covered = (
                (x >= occluder.u_min)
                & (x <= occluder.u_max)
                & (y >= occluder.v_min)
                & (y <= occluder.v_max)
            )
            colour = np.where(covered, np.float32(_OCCLUDER_GREY), colour)
        size = (cols.stop - cols.start, rows.stop - rows.start)
        alpha = inside.astype(np.float32)
        light = cv2.resize(colour * alpha, size, interpolation=cv2.INTER_AREA)
        cover = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
        out = canvas.copy()
        out[rows, cols] = light + (1.0 - cover) * canvas[rows, cols]
        return out

    def render(
        self,
        poses: Sequence[ArrayLike],
        conditions: ImageConditions,
        rng: np.random.Generator,
        *,
        occluder: OccluderRegion | None = None,
    ) -> NDArray[np.uint8]:
        """Render one frame as an ``(height, width)`` 8-bit image.

        ``poses`` holds one or more ``T_camera_from_marker_board`` (metres) spread evenly
        over the exposure; their images are averaged. ``rng`` supplies the pixel noise.
        """
        if not poses:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT, "Rendering a frame needs at least one pose.", "poses"
            )
        image = self._scene_image(
            [require_rigid(pose, name="T_camera_from_marker_board") for pose in poses],
            conditions,
            occluder,
        )
        if conditions.noise_sigma > 0.0:
            image = image + conditions.noise_sigma * rng.standard_normal(
                image.shape, dtype=np.float32
            )
        return np.clip(np.rint(image), 0, 255).astype(np.uint8)

    def _scene_image(
        self, poses: Sequence[Matrix], conditions: ImageConditions, occluder: OccluderRegion | None
    ) -> FloatImage:
        """Return what reaches the sensor before its noise; the caller must not change it.

        The newest scene is kept. A board that stands still is drawn once, and each further
        frame costs only its noise, so that a live camera has time to spare on a busy
        machine. The pixels are the same either way.
        """
        key = (tuple(T.tobytes() for T in poses), conditions, occluder)
        if self._last_scene is not None and self._last_scene[0] == key:
            return self._last_scene[1]
        image = self._draw_scene(poses, conditions, occluder)
        self._last_scene = (key, image)
        return image

    def _draw_scene(
        self, poses: Sequence[Matrix], conditions: ImageConditions, occluder: OccluderRegion | None
    ) -> FloatImage:
        total = np.zeros_like(self._background)
        for T in poses:
            total += self._composite(self._background, T, occluder)
        image: FloatImage = total / np.float32(len(poses))
        if conditions.defocus_sigma_px > 0.0:
            image = np.asarray(
                cv2.GaussianBlur(image, (0, 0), conditions.defocus_sigma_px), dtype=np.float32
            )
        across = np.linspace(-1.0, 1.0, self._width, dtype=np.float32)
        down = np.linspace(-0.5, 0.5, self._height, dtype=np.float32)
        light = conditions.brightness * (
            1.0 + conditions.illumination_gradient * (across[None, :] + down[:, None])
        )
        return np.asarray(image * light.astype(np.float32), dtype=np.float32)
