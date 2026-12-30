"""Fixtures for the registration tests: fiducial layouts and small synthetic volumes.

Everything here is analytic and seeded. The point fixtures are asymmetric and non-coplanar,
with distinct left and right sides. The volumes are an asymmetric object made of soft-edged
ellipsoids, rendered on oblique anisotropic grids, in two intensity modalities. The true
transform of every case is known here and is never passed to the code under test.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pytest
from numpy.typing import NDArray

from mri_robot_core.coordinates import (
    apply_to_points,
    invert_rigid,
    make_rigid,
    rotation_from_axis_angle,
    rotation_from_euler_xyz,
)
from mri_robot_core.models import (
    FRAME_IMAGE_REFERENCE,
    FRAME_PHANTOM,
    Fiducial,
    FiducialPair,
    Point,
    image_moving_frame,
)
from mri_robot_core.registration import (
    GridImage,
    PointRegistrationOutcome,
    evaluate_target_registration_error,
)

Array = NDArray[np.float64]

# --------------------------------------------------------------------------------------
# Point fixtures
# --------------------------------------------------------------------------------------

PHANTOM_FIDUCIALS_M: Array = np.array(
    [
        [0.061, 0.012, 0.031],
        [-0.055, 0.021, 0.036],
        [0.011, 0.079, 0.019],
        [0.004, -0.086, 0.012],
        [0.032, 0.041, 0.068],
        [-0.029, -0.043, 0.066],
        [0.052, -0.049, -0.021],
        [-0.046, 0.054, -0.032],
        [0.002, -0.003, 0.084],
        [-0.071, -0.012, -0.009],
    ]
)
"""Ten fiducials on an ellipsoid-like surface, in ``phantom`` metres. No three are collinear,
they are far from coplanar, and the left and right sides differ."""

PHANTOM_TARGETS_M: Array = np.array(
    [
        [0.021, 0.013, 0.008],
        [-0.018, 0.027, 0.015],
        [0.009, -0.031, 0.022],
        [-0.027, -0.014, -0.006],
        [0.034, -0.008, 0.029],
        [0.002, 0.044, -0.011],
        [-0.039, 0.006, 0.033],
        [0.016, -0.022, -0.017],
        [-0.007, 0.018, 0.047],
        [0.028, 0.031, -0.004],
        [-0.012, -0.047, 0.009],
        [0.041, 0.004, -0.013],
        [-0.031, 0.036, 0.004],
        [0.006, -0.009, 0.038],
        [-0.022, -0.026, 0.027],
        [0.013, 0.021, -0.024],
        [0.037, -0.027, 0.012],
        [-0.004, 0.006, -0.002],
        [-0.044, -0.019, 0.016],
        [0.019, 0.049, 0.026],
    ]
)
"""Twenty independent evaluation targets inside the phantom, in ``phantom`` metres. They are
never fitted."""

T_PHANTOM_FROM_IMAGE_TRUE: Array = make_rigid(
    rotation_from_euler_xyz(0.41, -0.73, 1.87), [0.312, -0.224, 0.455]
)
"""An oblique rotation (no axis preserved) with a large translation, in metres."""


@dataclass(frozen=True)
class PointScene:
    """Fiducials and targets with the true transform between image and phantom."""

    phantom_fiducials_m: Array
    phantom_targets_m: Array
    T_phantom_from_image: Array
    image_frame: str = FRAME_IMAGE_REFERENCE

    @property
    def T_image_from_phantom(self) -> Array:
        return invert_rigid(self.T_phantom_from_image)

    @property
    def image_fiducials_m(self) -> Array:
        """Noise-free image positions of the fiducials."""
        return apply_to_points(self.T_image_from_phantom, self.phantom_fiducials_m)

    def pairs(
        self,
        image_m: Array | None = None,
        phantom_m: Array | None = None,
        *,
        image_frame: str | None = None,
    ) -> list[FiducialPair]:
        """Build fiducial pairs ``F0..`` from image and phantom positions in metres."""
        image = self.image_fiducials_m if image_m is None else np.asarray(image_m)
        phantom = self.phantom_fiducials_m if phantom_m is None else np.asarray(phantom_m)
        frame = image_frame or self.image_frame
        return [
            FiducialPair(
                id=f"F{index}",
                label=f"Fiducial {index}",
                image_point=Fiducial(
                    id=f"image-F{index}",
                    label=f"Fiducial {index}",
                    frame=frame,
                    position_m=tuple(float(v) for v in image[index]),
                    provenance="synthetic_test",
                ),
                phantom_point=Fiducial(
                    id=f"phantom-F{index}",
                    label=f"Fiducial {index}",
                    frame=FRAME_PHANTOM,
                    position_m=tuple(float(v) for v in phantom[index]),
                    provenance="phantom_design",
                ),
            )
            for index in range(len(image))
        ]

    def evaluation_points(self) -> tuple[list[Point], list[Point]]:
        """Independent targets: positions in the image frame and their phantom references."""
        image_m = apply_to_points(self.T_image_from_phantom, self.phantom_targets_m)
        image_points = points_in(self.image_frame, image_m, prefix="T")
        references = points_in(FRAME_PHANTOM, self.phantom_targets_m, prefix="T")
        return image_points, references


def points_in(frame: str, positions_m: Array, *, prefix: str) -> list[Point]:
    """Wrap ``(N, 3)`` positions in metres as points ``<prefix>0..`` expressed in ``frame``."""
    return [
        Point(
            id=f"{prefix}{index}",
            label=f"{prefix}{index}",
            frame=frame,
            position_m=tuple(float(v) for v in position),
        )
        for index, position in enumerate(positions_m)
    ]


@pytest.fixture
def point_scene() -> PointScene:
    """Ten asymmetric fiducials, twenty targets and an oblique transform."""
    return PointScene(PHANTOM_FIDUCIALS_M, PHANTOM_TARGETS_M, T_PHANTOM_FROM_IMAGE_TRUE)


@pytest.fixture
def make_points() -> Callable[..., list[Point]]:
    """Return :func:`points_in`."""
    return points_in


@pytest.fixture
def held_out_error(point_scene: PointScene) -> Callable[[PointRegistrationOutcome], Array]:
    """Return a function giving the error at the twenty independent targets, in metres."""

    def measure(outcome: PointRegistrationOutcome) -> Array:
        image_points, references = point_scene.evaluation_points()
        summary = evaluate_target_registration_error(outcome, image_points, references)
        return np.array(summary.errors_m)

    return measure


# --------------------------------------------------------------------------------------
# Volume fixtures
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Blob:
    """A soft-edged ellipsoid in object coordinates (metres)."""

    centre_m: tuple[float, float, float]
    semi_axes_m: tuple[float, float, float]
    euler_xyz_rad: tuple[float, float, float]
    intensity: float


# The object: a body with five internal structures. Left and right differ in shape, size and
# intensity, and nothing is symmetric about any plane.
OBJECT_BLOBS: tuple[Blob, ...] = (
    Blob((0.004, -0.006, 0.010), (0.052, 0.066, 0.058), (0.0, 0.0, 0.0), 0.45),
    Blob((-0.024, 0.010, 0.022), (0.014, 0.022, 0.012), (0.3, -0.2, 0.5), 0.90),
    Blob((0.027, -0.022, 0.006), (0.011, 0.011, 0.011), (0.0, 0.0, 0.0), 0.70),
    Blob((0.008, 0.026, -0.016), (0.026, 0.007, 0.009), (-0.4, 0.3, 0.7), 0.20),
    Blob((-0.012, -0.034, 0.034), (0.008, 0.008, 0.008), (0.0, 0.0, 0.0), 1.00),
    Blob((0.016, 0.002, 0.036), (0.009, 0.016, 0.007), (0.2, 0.6, -0.3), 0.08),
)

EDGE_SCALE_M = 0.0012
"""Scale of the logistic edge of every structure; the 10 to 90 % rise spans about 5 mm, a
little more than one voxel, which stands in for partial-volume blur."""

# Modality B is a point-wise remapping of modality A through these knots. It is neither
# linear nor monotonic: the brightest structures of A are dark in B and the reverse.
REMAP_KNOTS_A: tuple[float, ...] = (0.0, 0.08, 0.20, 0.45, 0.70, 0.90, 1.00)
REMAP_KNOTS_B: tuple[float, ...] = (0.02, 1.00, 0.55, 0.75, 0.95, 0.30, 0.15)

LANDMARKS_REFERENCE_M: Array = np.array(
    [
        [-0.024, 0.010, 0.022],
        [0.027, -0.022, 0.006],
        [0.008, 0.026, -0.016],
        [-0.012, -0.034, 0.034],
        [0.016, 0.002, 0.036],
        [0.040, 0.020, 0.030],
        [-0.035, -0.030, -0.020],
        [0.010, -0.050, 0.000],
        [-0.020, 0.045, 0.040],
        [0.030, 0.035, -0.030],
        [0.000, 0.000, 0.060],
        [-0.040, 0.005, -0.005],
    ]
)
"""Twelve landmarks in ``image_reference`` metres, used only to measure error."""


def object_intensity(points_object_m: Array) -> Array:
    """Modality A intensity of the object at ``(N, 3)`` object coordinates in metres."""
    intensity = np.zeros(points_object_m.shape[0])
    for blob in OBJECT_BLOBS:
        rotation = rotation_from_euler_xyz(*blob.euler_xyz_rad)
        local = (points_object_m - np.array(blob.centre_m)) @ rotation
        semi = np.array(blob.semi_axes_m)
        signed_distance = (np.linalg.norm(local / semi, axis=1) - 1.0) * semi.min()
        membership = 1.0 / (1.0 + np.exp(np.clip(signed_distance / EDGE_SCALE_M, -50, 50)))
        intensity = intensity * (1.0 - membership) + membership * blob.intensity
    return intensity


def oblique_grid(
    shape: tuple[int, int, int],
    spacing_m: tuple[float, float, float],
    axis: Sequence[float],
    angle_rad: float,
    centre_m: Sequence[float],
    *,
    flip_first_axis: bool = False,
) -> Array:
    """Return ``affine_ras_m_from_voxel`` of an oblique anisotropic grid centred on a point.

    ``flip_first_axis`` reverses the direction of the ``i`` axis, giving a left-handed voxel
    grid such as a file stored right-to-left.
    """
    direction = rotation_from_axis_angle(axis, angle_rad)
    if flip_first_axis:
        direction = direction * np.array([-1.0, 1.0, 1.0])
    affine = np.eye(4)
    affine[:3, :3] = direction * np.array(spacing_m)
    middle = (np.array(shape, dtype=np.float64) - 1.0) / 2.0
    affine[:3, 3] = np.array(centre_m, dtype=np.float64) - affine[:3, :3] @ middle
    return affine


def voxel_centres(affine_ras_m_from_voxel: Array, shape: tuple[int, int, int]) -> Array:
    """Physical positions of every voxel centre, shape ``(N, 3)``, in ``[i, j, k]`` C order."""
    grid = np.meshgrid(*(np.arange(n, dtype=np.float64) for n in shape), indexing="ij")
    indices = np.stack([axis.ravel() for axis in grid], axis=1)
    return apply_to_points(affine_ras_m_from_voxel, indices)


def render(
    affine_ras_m_from_voxel: Array,
    shape: tuple[int, int, int],
    T_object_from_image: Array,
    *,
    modality: str = "A",
    noise_sigma: float = 0.0,
    bias: float = 0.0,
    seed: int = 0,
) -> Array:
    """Render the object on a grid as ``data_ijk``.

    ``T_object_from_image`` maps the grid's image frame into object coordinates. Modality
    ``"B"`` applies the non-monotonic remapping. ``bias`` is the amplitude of a smooth
    multiplicative field and ``noise_sigma`` the standard deviation of added Gaussian noise.
    """
    centres = voxel_centres(affine_ras_m_from_voxel, shape)
    intensity = object_intensity(apply_to_points(T_object_from_image, centres))
    if modality == "B":
        intensity = np.interp(intensity, REMAP_KNOTS_A, REMAP_KNOTS_B)
    if bias:
        scaled = centres / 0.08
        field = 1.0 + bias * (0.6 * scaled[:, 0] - 0.4 * scaled[:, 1] + 0.5 * scaled[:, 2] ** 2)
        intensity = intensity * field
    if noise_sigma:
        intensity = intensity + np.random.default_rng(seed).normal(
            scale=noise_sigma, size=intensity.shape
        )
    return intensity.reshape(shape).astype(np.float32)


def render_markers(
    affine_ras_m_from_voxel: Array,
    shape: tuple[int, int, int],
    centres_m: Array,
    *,
    radius_m: float,
    marker_intensity: float = 1.0,
    background: float = 0.2,
    noise_sigma: float = 0.0,
    seed: int = 0,
    supersample: int = 4,
) -> Array:
    """Render spherical markers on a uniform background as ``data_ijk``.

    Every voxel is the mean of ``supersample**3`` samples spread over its volume, so a voxel
    cut by a marker's surface holds the partial volume it would have in a real scan.
    ``centres_m`` are in the grid's image frame.
    """
    offsets = (np.arange(supersample) + 0.5) / supersample - 0.5
    grid = np.meshgrid(*(np.arange(n, dtype=np.float64) for n in shape), indexing="ij")
    indices = np.stack([axis.ravel() for axis in grid], axis=1)
    fraction = np.zeros(indices.shape[0])
    for di in offsets:
        for dj in offsets:
            for dk in offsets:
                samples = apply_to_points(affine_ras_m_from_voxel, indices + np.array([di, dj, dk]))
                inside = np.zeros(indices.shape[0], dtype=bool)
                for centre in np.atleast_2d(centres_m):
                    inside |= np.linalg.norm(samples - centre, axis=1) <= radius_m
                fraction += inside
    fraction /= supersample**3
    intensity = background + (marker_intensity - background) * fraction
    if noise_sigma:
        intensity = intensity + np.random.default_rng(seed).normal(
            scale=noise_sigma, size=intensity.shape
        )
    return intensity.reshape(shape).astype(np.float32)


@dataclass(frozen=True)
class VolumeTools:
    """The volume builders of this module, for tests that need their own volumes."""

    oblique_grid: Callable[..., Array]
    voxel_centres: Callable[..., Array]
    render: Callable[..., Array]
    render_markers: Callable[..., Array]
    object_centre_m: Array


@pytest.fixture(scope="session")
def volume_tools() -> VolumeTools:
    """Return the grid and rendering helpers."""
    return VolumeTools(
        oblique_grid=oblique_grid,
        voxel_centres=voxel_centres,
        render=render,
        render_markers=render_markers,
        object_centre_m=np.array(OBJECT_BLOBS[0].centre_m),
    )


FIXED_SHAPE = (44, 52, 40)
FIXED_AFFINE: Array = oblique_grid(
    FIXED_SHAPE, (0.0036, 0.0032, 0.0040), (0.3, -0.5, 0.8), 0.14, (0.004, -0.006, 0.010)
)
MOVING_SHAPE = (40, 46, 44)
MOVING_VOLUME_ID = "vol_moving"
MOVING_GRID_OFFSET_M: Array = np.array([0.003, -0.004, 0.002])
"""Offset of the moving grid's centre from the object centre. It is the same for every case,
so the grid position carries no information about the perturbation."""


@dataclass(frozen=True)
class ImageCase:
    """A fixed and a moving volume with the true transform between their frames."""

    name: str
    fixed: GridImage
    moving: GridImage
    T_image_moving_from_image_reference: Array
    modality: str

    @property
    def moving_frame(self) -> str:
        return image_moving_frame(self.moving.volume_id)

    def landmarks(self) -> tuple[list[Point], list[Point]]:
        """Independent landmarks in ``image_reference`` and their true moving-frame positions."""
        moving_m = apply_to_points(self.T_image_moving_from_image_reference, LANDMARKS_REFERENCE_M)
        return (
            points_in(FRAME_IMAGE_REFERENCE, LANDMARKS_REFERENCE_M, prefix="L"),
            points_in(self.moving_frame, moving_m, prefix="L"),
        )


def make_image_case(
    name: str,
    *,
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    translation_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    modality: str = "A",
    noise_sigma: float = 0.0,
    bias: float = 0.0,
    seed: int = 0,
    flip_moving_first_axis: bool = False,
    moving_shape: tuple[int, int, int] = MOVING_SHAPE,
    fixed_grid_shift_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    moving_grid_shift_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> ImageCase:
    """Build a registration case with a known rigid perturbation.

    The fixed image shows the object in ``image_reference`` (object coordinates). The moving
    image shows the same object displaced by ``T_image_moving_from_image_reference``, a
    rotation of ``rotation_deg`` (Euler x, y, z) about the object centre followed by
    ``translation_mm``, on a different oblique anisotropic grid whose position does not
    depend on the perturbation.

    ``moving_shape`` changes the moving image's field of view (its voxel size stays the
    same). ``fixed_grid_shift_mm`` and ``moving_grid_shift_mm`` displace a grid from its
    default position, in the axes of its own image frame, so that it cuts the object.
    """
    rotation = rotation_from_euler_xyz(*np.radians(rotation_deg))
    centre = np.array(OBJECT_BLOBS[0].centre_m)
    translation = np.array(translation_mm) / 1000.0
    T_moving_from_reference = make_rigid(rotation, centre + translation - rotation @ centre)
    moving_affine = oblique_grid(
        moving_shape,
        (0.0040, 0.0035, 0.0036),
        (-0.6, 0.2, 0.4),
        -0.11,
        centre + MOVING_GRID_OFFSET_M + np.array(moving_grid_shift_mm) / 1000.0,
        flip_first_axis=flip_moving_first_axis,
    )
    fixed_affine = FIXED_AFFINE.copy()
    fixed_affine[:3, 3] += np.array(fixed_grid_shift_mm) / 1000.0
    fixed = GridImage(
        render(fixed_affine, FIXED_SHAPE, np.eye(4), noise_sigma=noise_sigma, seed=seed),
        fixed_affine,
        "vol_fixed",
    )
    moving = GridImage(
        render(
            moving_affine,
            moving_shape,
            invert_rigid(T_moving_from_reference),
            modality=modality,
            noise_sigma=noise_sigma,
            bias=bias,
            seed=seed + 1,
        ),
        moving_affine,
        MOVING_VOLUME_ID,
    )
    return ImageCase(name, fixed, moving, T_moving_from_reference, modality)


@pytest.fixture(scope="session")
def image_case_factory() -> Callable[..., ImageCase]:
    """Return :func:`make_image_case`."""
    return make_image_case
