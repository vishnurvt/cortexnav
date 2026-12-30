"""Fixtures for the image import and phantom tests.

Everything here is analytic and seeded, and every test writes below ``tmp_path``. The small
landmark volume is asymmetric, anisotropic, non-square and oblique, and every voxel has its
own value, so any swap, flip or permutation of axes moves a landmark by a visible amount.

The oracle reader lives here, outside ``src/``, because the application never reads ground
truth. Evaluation code under ``benchmarks/`` reads the same file the same way.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pydicom
import pytest
from numpy.typing import NDArray

from mri_robot_core.coordinates import rotation_from_euler_xyz
from mri_robot_core.image_io import SyntheticSeries, write_synthetic_mr_series
from mri_robot_core.phantom import (
    ORACLE_SCHEMA,
    GeneratedDataset,
    PhantomImageConfig,
    generate_phantom_dataset,
    load_image_config,
)
from mri_robot_core.phantom_spec import PhantomSpec, load_phantom_spec

Array = NDArray[np.float64]


@dataclass(frozen=True)
class LandmarkVolume:
    """A small volume whose geometry is defined analytically, independent of the importers.

    ``direction`` holds the unit vectors of the ``i``, ``j`` and ``k`` axes in RAS as
    columns, ``spacing_m`` the voxel spacing and ``origin_m`` the RAS position of voxel
    ``(0, 0, 0)``. ``data_ijk[i, j, k] = i + 20 j + 400 k - 1000``, so each value occurs once.
    """

    data_ijk: NDArray[np.int16]
    direction: Array
    spacing_m: Array
    origin_m: Array
    landmarks_ijk: NDArray[np.int64]

    @property
    def shape_ijk(self) -> tuple[int, int, int]:
        ni, nj, nk = self.data_ijk.shape
        return (ni, nj, nk)

    @property
    def affine_ras_m_from_voxel(self) -> Array:
        """The voxel affine assembled from the definition."""
        affine = np.eye(4)
        affine[:3, :3] = self.direction * self.spacing_m
        affine[:3, 3] = self.origin_m
        return affine

    def landmark_values(self) -> NDArray[np.int16]:
        """The voxel value that identifies each landmark."""
        i, j, k = self.landmarks_ijk.T
        return self.data_ijk[i, j, k]

    def landmark_positions_m(self) -> Array:
        """RAS position of each landmark in metres, computed axis by axis from the
        definition without any affine code."""
        positions = np.tile(self.origin_m, (len(self.landmarks_ijk), 1))
        for axis in range(3):
            step = self.direction[:, axis] * self.spacing_m[axis]
            positions = positions + np.outer(self.landmarks_ijk[:, axis], step)
        return positions


def _landmark_volume(
    shape: tuple[int, int, int] = (12, 17, 9),
    spacing_m: tuple[float, float, float] = (0.0011, 0.0019, 0.0027),
    euler_xyz_rad: tuple[float, float, float] = (0.21, -0.33, 0.58),
    base: Array | None = None,
) -> LandmarkVolume:
    i, j, k = np.meshgrid(*(np.arange(size) for size in shape), indexing="ij")
    data = (i + 20 * j + 400 * k - 1000).astype(np.int16)
    # i grows to the patient's left, j to posterior, k to superior, then the grid is tilted:
    # the usual axial DICOM arrangement, which is right-handed in both RAS and LPS.
    base = np.diag([-1.0, -1.0, 1.0]) if base is None else base
    direction = rotation_from_euler_xyz(*euler_xyz_rad) @ base
    ni, nj, nk = shape
    landmarks = np.array(
        [
            [0, 0, 0],
            [ni - 1, 0, 0],
            [0, nj - 1, 0],
            [0, 0, nk - 1],
            [ni - 1, nj - 1, nk - 1],
            [2, 11, 5],
            [9, 3, 7],
            [7, 14, 1],
        ]
    )
    return LandmarkVolume(
        data_ijk=data,
        direction=direction,
        spacing_m=np.array(spacing_m),
        origin_m=np.array([0.031, -0.118, 0.064]),
        landmarks_ijk=landmarks,
    )


@pytest.fixture
def landmark_volume() -> LandmarkVolume:
    """The default landmark volume: 12 x 17 x 9 voxels of 1.1 x 1.9 x 2.7 mm, oblique."""
    return _landmark_volume()


@pytest.fixture
def make_landmark_volume() -> Callable[..., LandmarkVolume]:
    """Build a landmark volume with another shape, spacing, tilt or base orientation."""
    return _landmark_volume


@pytest.fixture
def located_landmarks_m() -> Callable[[Any, LandmarkVolume], Array]:
    """Return a function giving where an imported volume places each landmark.

    A landmark is found by its voxel value in the imported array, and the index found is
    mapped to RAS metres with the imported affine. The result therefore depends on the
    array order and on the geometry together.
    """

    def locate(imported: Any, volume: LandmarkVolume) -> Array:
        indices = []
        for value in volume.landmark_values():
            found = np.argwhere(np.asarray(imported.data_ijk) == value)
            assert len(found) == 1, f"landmark value {value} occurs {len(found)} times"
            indices.append(found[0])
        located: Array = imported.voxel_to_physical(np.array(indices, dtype=np.float64))
        return located

    return locate


@pytest.fixture
def write_raw_nifti() -> Callable[..., Path]:
    """Return a function that writes a NIfTI file with full control of its header.

    ``sform`` and ``qform`` are RAS affines in the file's unit; a code of 0 leaves that form
    unset. ``units`` is a NIfTI unit name (``mm``, ``meter``, ``micron`` or ``unknown``).
    """

    def write(
        path: Path,
        data: NDArray[Any],
        *,
        sform: Array | None = None,
        sform_code: int = 1,
        qform: Array | None = None,
        qform_code: int = 1,
        units: str = "mm",
        slope: float | None = None,
        intercept: float | None = None,
    ) -> Path:
        # The header and the voxels are written directly, so that nothing recomputes the
        # scaling or the affines on the way out.
        header = nib.Nifti1Header()
        header.set_data_shape(data.shape)
        header.set_data_dtype(data.dtype)
        header.set_sform(sform, code=sform_code if sform is not None else 0)
        header.set_qform(qform, code=qform_code if qform is not None else 0)
        header.set_xyzt_units(xyz=units)
        header.set_slope_inter(slope, intercept)
        header["magic"] = b"n+1"
        header["vox_offset"] = 352
        with path.open("wb") as handle:
            header.write_to(handle)
            handle.write(b"\x00" * (352 - handle.tell()))
            handle.write(np.ascontiguousarray(data).tobytes(order="F"))
        return path

    return write


@pytest.fixture
def write_series(tmp_path: Path) -> Callable[..., SyntheticSeries]:
    """Return a function that writes a landmark volume as a DICOM series below ``tmp_path``."""

    def write(volume: LandmarkVolume, name: str = "series", **options: Any) -> SyntheticSeries:
        options.setdefault("uid_seed", f"test-{name}")
        return write_synthetic_mr_series(
            tmp_path / name, volume.data_ijk, volume.affine_ras_m_from_voxel, **options
        )

    return write


@pytest.fixture
def edit_series() -> Callable[..., None]:
    """Return a function that rewrites the files of a series after changing each data set.

    ``change(dataset, k)`` receives every file's data set with its slice index ``k`` (the
    order of ``SyntheticSeries.file_names``) and edits it in place.
    """

    def edit(series: SyntheticSeries, change: Callable[[pydicom.Dataset, int], None]) -> None:
        for k, name in enumerate(series.file_names):
            path = series.directory / name
            dataset = pydicom.dcmread(path)
            change(dataset, k)
            dataset.save_as(path, enforce_file_format=True)

    return edit


@pytest.fixture(scope="session")
def phantom_spec() -> PhantomSpec:
    """The default phantom design."""
    return load_phantom_spec()


@pytest.fixture(scope="session")
def image_config() -> PhantomImageConfig:
    """The default generation configuration (an oracle document; tests may read it)."""
    return load_image_config()


@pytest.fixture(scope="session")
def phantom_dataset(tmp_path_factory: pytest.TempPathFactory) -> GeneratedDataset:
    """The default phantom image set, generated once per test session."""
    return generate_phantom_dataset(tmp_path_factory.mktemp("phantom") / "default")


def _read_oracle(root: Path) -> dict[str, Any]:
    """Read ``<root>/oracle/truth.json``, the ground truth of a generated image set."""
    document: dict[str, Any] = json.loads((root / "oracle" / "truth.json").read_text("utf-8"))
    assert document["schema"] == ORACLE_SCHEMA
    return document


@pytest.fixture(scope="session")
def read_oracle() -> Callable[[Path], dict[str, Any]]:
    """The oracle reader used by tests."""
    return _read_oracle


@pytest.fixture(scope="session")
def oracle(phantom_dataset: GeneratedDataset) -> dict[str, Any]:
    """Ground truth of the default phantom image set."""
    return _read_oracle(phantom_dataset.root)
