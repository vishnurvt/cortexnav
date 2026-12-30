"""Shared fixtures for the unit tests.

The numerical fixtures are deliberately asymmetric: unequal voxel spacing, an oblique
orientation, a translation with three different components, and landmarks on distinct left
and right sides. Their expected values are written out as literals derived by hand, so a
test compares the code under test with an independent answer instead of with itself.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from hypothesis import settings
from hypothesis.configuration import set_hypothesis_home_dir
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from mri_robot_core.models import (
    FRAME_BASE_LINK,
    FRAME_CAMERA,
    FRAME_IMAGE_REFERENCE,
    FRAME_MARKER_BOARD,
    FRAME_PHANTOM,
    Transform,
    TransformKind,
    TransformLifetime,
    image_moving_frame,
    voxel_frame,
)

Array = NDArray[np.float64]

# Property tests are reproducible and leave nothing behind in the source tree: the examples
# are derived from each test's name, no example database is written, and the library's own
# cache goes to the system temporary directory.
set_hypothesis_home_dir(Path(tempfile.gettempdir()) / "cortexnav-hypothesis")
settings.register_profile("cortexnav", database=None, deadline=None, derandomize=True)
settings.load_profile("cortexnav")

UTC = "2026-03-01T12:00:00.250000Z"
FIXED_VOLUME_ID = "vol_fixed"
MOVING_VOLUME_ID = "vol_moving"


@dataclass(frozen=True)
class Landmark:
    """A voxel index with its hand-derived physical positions."""

    name: str
    index_ijk: tuple[float, float, float]
    lps_mm: tuple[float, float, float]
    ras_m: tuple[float, float, float]


@dataclass(frozen=True)
class ObliqueImage:
    """An oblique, anisotropic voxel grid with analytically known landmark positions.

    The direction cosines are the exact rational rotation ``R = [[1, -8, 4], [4, 4, 7],
    [-8, 1, 4]] / 9`` (a quarter turn about the axis ``(-1, 2, 2) / 3``), the spacing is
    ``(0.9, 1.8, 2.7)`` mm along ``i, j, k``, and the LPS origin is
    ``(-86.5, 112.25, -40.0)`` mm. Column ``n`` of the LPS-mm affine is therefore
    ``spacing[n] * R[:, n]``.
    """

    shape_ijk: tuple[int, int, int]
    spacing_mm: tuple[float, float, float]
    A_lps_mm_from_voxel: Array
    A_ras_mm_from_voxel: Array
    A_ras_m_from_voxel: Array
    landmarks: tuple[Landmark, ...]

    def landmark(self, name: str) -> Landmark:
        return next(item for item in self.landmarks if item.name == name)

    @property
    def indices(self) -> Array:
        return np.array([item.index_ijk for item in self.landmarks])

    @property
    def lps_mm(self) -> Array:
        return np.array([item.lps_mm for item in self.landmarks])

    @property
    def ras_m(self) -> Array:
        return np.array([item.ras_m for item in self.landmarks])


@pytest.fixture
def rng() -> np.random.Generator:
    """A seeded generator; every test that draws numbers is reproducible."""
    return np.random.default_rng(20261230)


@pytest.fixture
def exact_rotation() -> Array:
    """A proper rotation with rational entries: a quarter turn about ``(-1, 2, 2) / 3``."""
    return np.array([[1.0, -8.0, 4.0], [4.0, 4.0, 7.0], [-8.0, 1.0, 4.0]]) / 9.0


@pytest.fixture
def random_rigid(rng: np.random.Generator) -> Callable[..., Array]:
    """Return a factory for random rigid 4x4 transforms.

    The rotation comes from SciPy, not from the module under test. Translations are drawn
    uniformly from ``[-translation_scale_m, translation_scale_m]`` on each axis.
    """

    def factory(translation_scale_m: float = 0.75) -> Array:
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        matrix[:3, 3] = rng.uniform(-translation_scale_m, translation_scale_m, size=3)
        return matrix

    return factory


@pytest.fixture
def oblique_image() -> ObliqueImage:
    """The oblique anisotropic image described on :class:`ObliqueImage`."""
    lps_mm = np.array(
        [
            [0.1, -1.6, 1.2, -86.5],
            [0.4, 0.8, 2.1, 112.25],
            [-0.8, 0.2, 1.2, -40.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    ras_mm = np.array(
        [
            [-0.1, 1.6, -1.2, 86.5],
            [-0.4, -0.8, -2.1, -112.25],
            [-0.8, 0.2, 1.2, -40.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    ras_m = np.array(
        [
            [-0.0001, 0.0016, -0.0012, 0.0865],
            [-0.0004, -0.0008, -0.0021, -0.11225],
            [-0.0008, 0.0002, 0.0012, -0.04],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    landmarks = (
        Landmark("corner", (0.0, 0.0, 0.0), (-86.5, 112.25, -40.0), (0.0865, -0.11225, -0.04)),
        Landmark("deep", (10.0, 20.0, 30.0), (-81.5, 195.25, -8.0), (0.0815, -0.19525, -0.008)),
        Landmark("left_marker", (5.0, 0.0, 120.0), (58.0, 366.25, 100.0), (-0.058, -0.36625, 0.1)),
        Landmark("right_marker", (5.0, 100.0, 20.0), (-222.0, 236.25, 0.0), (0.222, -0.23625, 0.0)),
        Landmark(
            "between_voxels",
            (2.5, 7.25, 11.0),
            (-84.65, 142.15, -27.35),
            (0.08465, -0.14215, -0.02735),
        ),
    )
    return ObliqueImage(
        shape_ijk=(24, 128, 130),
        spacing_mm=(0.9, 1.8, 2.7),
        A_lps_mm_from_voxel=lps_mm,
        A_ras_mm_from_voxel=ras_mm,
        A_ras_m_from_voxel=ras_m,
        landmarks=landmarks,
    )


@pytest.fixture
def utc() -> str:
    """A fixed UTC display timestamp."""
    return UTC


@pytest.fixture
def make_transform(random_rigid: Callable[..., Array]) -> Callable[..., Transform]:
    """Return a factory for rigid :class:`Transform` records.

    ``matrix`` defaults to a random rigid transform. A transient transform gets the
    timestamps it needs unless they are passed in.
    """

    def factory(
        parent_frame: str,
        child_frame: str,
        matrix: Array | None = None,
        *,
        id: str | None = None,
        source: str = "test",
        lifetime: TransformLifetime = TransformLifetime.VERSIONED,
        **fields: object,
    ) -> Transform:
        if lifetime is TransformLifetime.TRANSIENT:
            fields.setdefault("timestamp_utc", UTC)
            fields.setdefault("acquisition_monotonic_ns", 5_000_000_000)
        return Transform(
            id=id or f"{parent_frame}-from-{child_frame}".replace(":", "."),
            parent_frame=parent_frame,
            child_frame=child_frame,
            matrix=random_rigid() if matrix is None else matrix,
            source=source,
            lifetime=lifetime,
            **fields,
        )

    return factory


@dataclass(frozen=True)
class ChainParts:
    """The named transforms of the standard chain, with their raw matrices."""

    A_image_reference_from_voxel: Transform
    A_image_moving_from_voxel: Transform
    T_image_reference_from_image_moving: Transform
    T_phantom_from_image_reference: Transform
    T_marker_board_from_phantom: Transform
    T_camera_from_marker_board: Transform
    T_base_link_from_camera: Transform

    def fixed_kwargs(self) -> dict[str, Transform]:
        return {
            "A_image_from_voxel": self.A_image_reference_from_voxel,
            "T_phantom_from_image_reference": self.T_phantom_from_image_reference,
            "T_marker_board_from_phantom": self.T_marker_board_from_phantom,
            "T_camera_from_marker_board": self.T_camera_from_marker_board,
            "T_base_link_from_camera": self.T_base_link_from_camera,
        }

    def moving_kwargs(self) -> dict[str, Transform]:
        return {
            **self.fixed_kwargs(),
            "A_image_from_voxel": self.A_image_moving_from_voxel,
            "T_image_reference_from_image_moving": self.T_image_reference_from_image_moving,
        }


@pytest.fixture
def chain_parts(
    oblique_image: ObliqueImage,
    make_transform: Callable[..., Transform],
    random_rigid: Callable[..., Array],
) -> ChainParts:
    """Every part of the standard chain for a fixed and a moving image.

    The fixed image uses the oblique affine. The moving image uses a different anisotropic
    affine, so a chain that skipped the image registration would give a different answer.
    """
    moving_affine = oblique_image.A_ras_m_from_voxel.copy()
    moving_affine[:3, :3] = random_rigid()[:3, :3] @ np.diag([0.0011, 0.0007, 0.0031])
    moving_affine[:3, 3] = (0.031, -0.118, 0.064)
    moving = image_moving_frame(MOVING_VOLUME_ID)
    return ChainParts(
        A_image_reference_from_voxel=Transform(
            id="affine-fixed",
            parent_frame=FRAME_IMAGE_REFERENCE,
            child_frame=voxel_frame(FIXED_VOLUME_ID),
            kind=TransformKind.AFFINE,
            matrix=oblique_image.A_ras_m_from_voxel,
            source="image_geometry",
        ),
        A_image_moving_from_voxel=Transform(
            id="affine-moving",
            parent_frame=moving,
            child_frame=voxel_frame(MOVING_VOLUME_ID),
            kind=TransformKind.AFFINE,
            matrix=moving_affine,
            source="image_geometry",
        ),
        T_image_reference_from_image_moving=make_transform(
            FRAME_IMAGE_REFERENCE, moving, id="image-registration", source="image_registration"
        ),
        T_phantom_from_image_reference=make_transform(
            FRAME_PHANTOM,
            FRAME_IMAGE_REFERENCE,
            id="point-registration",
            source="fiducial_registration",
            version=3,
        ),
        T_marker_board_from_phantom=make_transform(
            FRAME_MARKER_BOARD,
            FRAME_PHANTOM,
            id="board-calibration",
            source="board_calibration",
            calibration_id="board-cal-1",
            version=2,
        ),
        T_camera_from_marker_board=make_transform(
            FRAME_CAMERA,
            FRAME_MARKER_BOARD,
            id="tracking-41",
            source="tracking",
            lifetime=TransformLifetime.TRANSIENT,
        ),
        T_base_link_from_camera=make_transform(
            FRAME_BASE_LINK,
            FRAME_CAMERA,
            id="camera-calibration",
            source="camera_calibration",
            calibration_id="camera-cal-1",
        ),
    )
