"""Image import: where the importers put landmarks, against the grid's own definition.

Each grid of the manifest is defined by a centre, voxel spacings, the anatomical direction
of each index axis and a tilt. From that definition the position of any voxel follows axis
by axis, and it is computed here in extended precision. A small volume with single marked
voxels is written on the grid as a NIfTI file and, where the grid allows, as a DICOM
series. The importers then read both, and for every landmark three distances are taken:

* NIfTI import against the definition,
* DICOM import against the definition,
* NIfTI import against DICOM import.

A landmark is found in the imported array by its unique value, so the check holds whatever
the importer does to the array's orientation. The reference never passes through the
importer or through a writer and back.

The fixture files themselves are checked as well: SimpleITK, which shares no reader with
the importers, reads the same files and must put the landmarks at the defined positions.
Those rows carry the suite name ``import_fixture`` and say that the files mean what the
definition says; they are not a statement about the importers.

The default phantom data set is covered too: its NIfTI and DICOM forms are imported and
must place the true fiducial and target positions, read from the oracle, at the same
points.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import nibabel as nib
import numpy as np
import SimpleITK as sitk  # noqa: N813 - the library's conventional alias

from benchmarks import metrics
from benchmarks.context import SuiteContext, SuiteOutput
from benchmarks.manifest import ImportGrid
from benchmarks.metrics import Array, Extended
from benchmarks.shared import phantom_dataset
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io import import_volume, write_synthetic_mr_series
from mri_robot_core.reporting import NUMERICAL_FILE, NumericalRow

__all__ = [
    "FIXTURE_SUITE",
    "SUITE",
    "AnalyticGrid",
    "landmark_indices",
    "landmark_volume",
    "run",
    "write_nifti",
]

SUITE: Final = "import_equivalence"
FIXTURE_SUITE: Final = "import_fixture"

_DIRECTIONS: Final = {
    "R": (1.0, 0.0, 0.0),
    "L": (-1.0, 0.0, 0.0),
    "A": (0.0, 1.0, 0.0),
    "P": (0.0, -1.0, 0.0),
    "S": (0.0, 0.0, 1.0),
    "I": (0.0, 0.0, -1.0),
}
"""Unit vector in RAS of each anatomical direction letter."""

_LANDMARK_BASE: Final = 1000
"""Landmark ``n`` is the only voxel with value ``_LANDMARK_BASE + n``."""


class AnalyticGrid:
    """An analytic grid: unit axes, spacings and origin in RAS metres, extended precision."""

    def __init__(self, grid: ImportGrid) -> None:
        tilt = metrics.rodrigues_extended(grid.tilt_axis, grid.tilt_angle_rad)
        base = np.array([_DIRECTIONS[code] for code in grid.axis_codes], dtype=np.longdouble)
        self.axes: Extended = (tilt @ base.T).T
        self.spacing_m: Extended = np.array(grid.spacing_m, dtype=np.longdouble)
        half = (np.array(grid.shape_ijk, dtype=np.longdouble) - 1) / 2
        self.origin_m: Extended = np.array(grid.centre_m, dtype=np.longdouble) - (
            (half * self.spacing_m) @ self.axes
        )

    def positions_m(self, indices_ijk: np.ndarray) -> Extended:
        """RAS positions in metres of voxel centres: origin plus steps along each axis."""
        steps = np.asarray(indices_ijk, dtype=np.longdouble) * self.spacing_m
        result: Extended = self.origin_m + steps @ self.axes
        return result

    def affine_ras_m(self) -> Array:
        """The 4x4 affine from voxel indices to RAS metres, for writing the files."""
        affine = np.eye(4, dtype=np.longdouble)
        affine[:3, :3] = (self.axes * self.spacing_m[:, None]).T
        affine[:3, 3] = self.origin_m
        return np.asarray(affine, dtype=np.float64)


def landmark_indices(grid: ImportGrid, count: int, rng: np.random.Generator) -> np.ndarray:
    """The eight corners of the grid and seeded interior voxels, all distinct."""
    top = np.array(grid.shape_ijk) - 1
    corners = [[i, j, k] for i in (0, top[0]) for j in (0, top[1]) for k in (0, top[2])]
    chosen = {tuple(corner) for corner in corners}
    while len(chosen) < count:
        chosen.add(tuple(int(rng.integers(1, limit)) for limit in top))
    return np.array(sorted(chosen), dtype=np.int64)


def landmark_volume(grid: ImportGrid, indices: np.ndarray) -> np.ndarray:
    """An ``int16`` volume: an asymmetric low background with one marked voxel each."""
    i, j, k = np.meshgrid(*(np.arange(size) for size in grid.shape_ijk), indexing="ij")
    data = ((3 * i + 5 * j + 7 * k) % 200).astype(np.int16)
    for number, index in enumerate(indices):
        data[tuple(index)] = _LANDMARK_BASE + number
    return data


def _find(data: np.ndarray, count: int, what: str) -> np.ndarray:
    """Index of each landmark in an array, by its unique value."""
    found = np.empty((count, 3), dtype=np.float64)
    for number in range(count):
        hits = np.argwhere(np.asarray(data) == _LANDMARK_BASE + number)
        if len(hits) != 1:
            raise CortexNavError(
                ErrorCode.INTERNAL,
                f"Landmark {number} occurs {len(hits)} times in {what}; it must occur once.",
                f"benchmark:{what}",
            )
        found[number] = hits[0]
    return found


def write_nifti(
    path: Path,
    data: np.ndarray,
    affine_ras_m: Array,
    *,
    unit: str = "mm",
    sform_ras_m: Array | None = None,
) -> None:
    """Write the volume with nibabel, with the affine as both sform and qform.

    The affine is stored in RAS millimetres and the header says so. The two keyword
    arguments exist to make deliberately wrong files: ``unit`` is the spatial unit the
    header declares (``mm``, ``meter``, ``micron`` or ``unknown``) while the numbers stay
    millimetres, and ``sform_ras_m`` stores another affine as sform than as qform.
    """
    affine_mm = affine_ras_m.copy()
    affine_mm[:3, :] *= 1000.0
    image = nib.Nifti1Image(data, affine_mm)
    image.header.set_xyzt_units(unit, "sec")
    image.set_qform(affine_mm, code=1)
    if sform_ras_m is None:
        image.set_sform(affine_mm, code=1)
    else:
        other = sform_ras_m.copy()
        other[:3, :] *= 1000.0
        image.set_sform(other, code=1)
    nib.save(image, str(path))


def _imported_positions(path: Path, count: int) -> Array:
    """Import a file or folder and return where its affine puts each landmark, RAS metres."""
    volume = import_volume(path)
    indices = _find(volume.data_ijk, count, path.name)
    return metrics.apply(np.asarray(volume.affine_ras_m_from_voxel), indices)


def _sitk_positions(image: sitk.Image, count: int, what: str) -> Array:
    """Where SimpleITK puts each landmark: its LPS millimetres turned into RAS metres."""
    array = sitk.GetArrayViewFromImage(image)  # indexed [k, j, i]
    indices = _find(np.transpose(np.asarray(array), (2, 1, 0)), count, what)
    points = np.array(
        [image.TransformIndexToPhysicalPoint([int(value) for value in index]) for index in indices]
    )
    return points * np.array([-0.001, -0.001, 0.001])


def _read_series(directory: Path) -> sitk.Image:
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(directory)))
    return reader.Execute()


def _row(
    suite: str, check: str, case_id: str, measured: Any, reference: Any, detail: str = ""
) -> NumericalRow:
    errors = metrics.distances(measured, reference)
    return NumericalRow(
        suite=suite,
        check=check,
        case_id=case_id,
        sample_count=len(errors),
        max_error_m=float(errors.max()),
        scale_m=float(np.abs(np.asarray(reference, dtype=np.float64)).max()),
        detail=detail,
    )


def _grid_rows(grid: ImportGrid, count: int, seed: int, directory: Path) -> list[NumericalRow]:
    """Write one grid's files and compare every reading of them with the definition."""
    analytic = AnalyticGrid(grid)
    rng = np.random.default_rng([seed, sum(grid.id.encode())])
    indices = landmark_indices(grid, count, rng)
    data = landmark_volume(grid, indices)
    truth = analytic.positions_m(indices)
    affine = analytic.affine_ras_m()
    shape = "x".join(str(size) for size in grid.shape_ijk)
    detail = f"{shape} voxels, axes {grid.axis_codes} tilted {grid.tilt_angle_rad:g} rad"

    nifti_path = directory / f"{grid.id}.nii.gz"
    write_nifti(nifti_path, data, affine)
    nifti = _imported_positions(nifti_path, len(indices))
    rows = [
        _row(SUITE, "nifti_import_vs_definition", grid.id, nifti, truth, detail),
        _row(
            FIXTURE_SUITE,
            "nifti_file_read_by_simpleitk",
            grid.id,
            _sitk_positions(sitk.ReadImage(str(nifti_path)), len(indices), nifti_path.name),
            truth,
            detail,
        ),
    ]
    if grid.dicom:
        series = directory / f"{grid.id}-dicom"
        write_synthetic_mr_series(series, data, affine, uid_seed=f"benchmark-{grid.id}")
        dicom = _imported_positions(series, len(indices))
        rows += [
            _row(SUITE, "dicom_import_vs_definition", grid.id, dicom, truth, detail),
            _row(SUITE, "nifti_import_vs_dicom_import", grid.id, nifti, dicom, detail),
            _row(
                FIXTURE_SUITE,
                "dicom_files_read_by_simpleitk",
                grid.id,
                _sitk_positions(_read_series(series), len(indices), series.name),
                truth,
                detail,
            ),
        ]
    return rows


def _phantom_rows(context: SuiteContext) -> list[NumericalRow]:
    """Default phantom data set: NIfTI and DICOM imports must agree at the true landmarks.

    The true fiducial and target positions of each volume come from the oracle. Each is
    carried into voxel indices with the inverse of the NIfTI import's affine, a 4x4 solve in
    NumPy, and then out again through both imports' affines. The two results are compared.
    The voxel arrays of the two imports must also be equal.
    """
    dataset = phantom_dataset(context)
    oracle = json.loads((dataset / "oracle" / "truth.json").read_text(encoding="utf-8"))
    base = dataset / "observation"
    observed = json.loads((base / "image_manifest.json").read_text(encoding="utf-8"))
    rows: list[NumericalRow] = []
    for entry in observed["volumes"]:
        volume_id = entry["volume_id"]
        truth = oracle["volumes"][volume_id]
        points = np.array(
            [*truth["fiducial_positions_m"].values(), *truth["target_positions_m"].values()]
        )
        nifti = import_volume(base / entry["nifti"]["path"])
        dicom = import_volume(base / entry["dicom"]["directory"])
        if not np.array_equal(np.asarray(nifti.data_ijk), np.asarray(dicom.data_ijk)):
            raise CortexNavError(
                ErrorCode.INTERNAL,
                f"The NIfTI and DICOM forms of {volume_id} hold different voxels.",
                f"volume:{volume_id}",
            )
        nifti_affine = np.asarray(nifti.affine_ras_m_from_voxel, dtype=np.float64)
        homogeneous = np.c_[points, np.ones(len(points))]
        indices = np.linalg.solve(nifti_affine, homogeneous.T).T[:, :3]
        rows.append(
            _row(
                SUITE,
                "phantom_nifti_vs_dicom_import",
                volume_id,
                metrics.apply_extended(nifti_affine, indices),
                metrics.apply_extended(np.asarray(dicom.affine_ras_m_from_voxel), indices),
                f"{len(points)} true fiducial and target positions; voxel arrays equal",
            )
        )
    return rows


def _empty_directory(directory: Path) -> Path:
    """Make an empty directory for one grid's files; an earlier run's files are removed."""
    if directory.exists():
        for path in sorted(directory.rglob("*"), reverse=True):
            if path.is_dir():
                path.rmdir()
            else:
                path.unlink()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def run(context: SuiteContext) -> SuiteOutput:
    """Run the import checks and return their rows."""
    settings = context.manifest.image_import
    grids = [grid for grid in settings.grids if grid.quick or not context.quick]
    rows: list[NumericalRow] = []
    for grid in grids:
        directory = _empty_directory(context.work_dir / "import" / grid.id)
        rows.extend(_grid_rows(grid, settings.landmark_count, settings.seed, directory))
    phantom = _phantom_rows(context)
    rows.extend(phantom)
    largest = max(row.max_error_m for row in rows if row.suite == SUITE)
    context.log(f"import: {len(rows)} checks, largest importer error {largest:.3e} m")
    return SuiteOutput(
        {NUMERICAL_FILE: rows},
        {"analytic grids": len(grids), "phantom volumes": len(phantom)},
    )
