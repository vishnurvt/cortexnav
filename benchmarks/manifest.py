"""The benchmark manifest: every fixture, seed and case, frozen in one file.

``fixtures/manifests/benchmark_default.json`` is read here and nowhere else. It holds the
true transforms the fixtures are built from, so it is ground truth: the installed packages
never read it. Lengths are metres and angles radians.

Each part of the manifest carries a ``scale`` text that says over which sizes its checks
are made, which is what gives a threshold in metres its meaning.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import Field, ValidationError, model_validator
from typing_extensions import Self

from benchmarks.metrics import Array, axis_angle_matrix, rigid
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import CoreModel

__all__ = [
    "DEFAULT_MANIFEST_PATH",
    "MANIFEST_SCHEMA",
    "REPOSITORY_ROOT",
    "AcquisitionGrid",
    "BenchmarkManifest",
    "DegenerateCase",
    "ImageCase",
    "ImportGrid",
    "LoadedManifest",
    "Pose",
    "load_manifest",
]

MANIFEST_SCHEMA: Final = "cortexnav.benchmark_manifest"
REPOSITORY_ROOT: Final = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_PATH: Final = REPOSITORY_ROOT / "fixtures" / "manifests" / "benchmark_default.json"

Triple = tuple[float, float, float]
Mode = Literal["quick", "full"]


class Pose(CoreModel):
    """A rigid transform: a rotation by ``angle_rad`` about ``axis``, then a translation."""

    axis: Triple
    angle_rad: float
    translation_m: Triple

    def matrix(self) -> Array:
        """The 4x4 matrix, built with the benchmarks' own rotation formula."""
        return rigid(axis_angle_matrix(self.axis, self.angle_rad), self.translation_m)


class CoordinateAlgebra(CoreModel):
    """Random rigid transforms and points at the scale of the workcell."""

    seed: int
    transform_count: int = Field(ge=1)
    quick_transform_count: int = Field(ge=1)
    chain_count: int = Field(ge=1)
    quick_chain_count: int = Field(ge=1)
    points_per_transform: int = Field(ge=1)
    max_translation_m: float = Field(gt=0.0)
    max_point_m: float = Field(gt=0.0)
    scale: str


class ImportGrid(CoreModel):
    """An analytic voxel grid for the import check.

    ``axis_codes`` names the anatomical direction each index axis points to before the
    tilt, with the letters R, L, A, P, S, I. ``centre_m`` is the RAS position of the centre
    of the grid. ``dicom`` is false for a grid a classic DICOM series cannot hold.
    """

    id: str
    shape_ijk: tuple[int, int, int]
    spacing_m: Triple
    axis_codes: str = Field(pattern=r"^[RLAPSI]{3}$")
    tilt_axis: Triple
    tilt_angle_rad: float
    centre_m: Triple
    dicom: bool
    quick: bool


class ImageImport(CoreModel):
    """Landmark volumes on analytic grids, and the default phantom data set."""

    seed: int
    landmark_count: int = Field(ge=8)
    grids: tuple[ImportGrid, ...] = Field(min_length=1)
    scale: str


class OutlierCase(CoreModel):
    """Gross errors added to some fiducials: how many of how many, and how large."""

    fiducial_ids: tuple[str, ...]
    outlier_count: int = Field(ge=1)
    min_offset_m: float = Field(gt=0.0)
    max_offset_m: float = Field(gt=0.0)

    @property
    def fraction(self) -> float:
        """Share of the fiducials that carry a gross error."""
        return self.outlier_count / len(self.fiducial_ids)


class DegenerateCase(CoreModel):
    """A fiducial set that allows no trustworthy fit.

    ``shape`` is ``line``, ``plane``, ``three_points``, ``one_point`` or
    ``line_with_outliers``. ``noise_sigma_m`` is added to the image side per axis.
    """

    id: str
    shape: Literal["line", "plane", "three_points", "one_point", "line_with_outliers"]
    method: Literal["weighted_least_squares", "ransac_weighted_refinement"]
    point_count: int = Field(ge=1)
    noise_sigma_m: float = Field(ge=0.0)
    seed: int
    description: str


class PointRegistration(CoreModel):
    """Fiducial registration fixtures on the phantom's designed fiducials and targets."""

    T_phantom_from_image: Pose
    noise_sigma_m: float = Field(gt=0.0)
    seeds: tuple[int, ...] = Field(min_length=1)
    quick_seeds: tuple[int, ...] = Field(min_length=1)
    outliers: OutlierCase
    degenerate: tuple[DegenerateCase, ...] = Field(min_length=1)
    scale: str

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not set(self.quick_seeds) <= set(self.seeds):
            raise ValueError("quick_seeds must be taken from seeds")
        return self


class AcquisitionGrid(CoreModel):
    """The voxel grid of one rendered image; the fields of the phantom's acquisition."""

    shape_ijk: tuple[int, int, int]
    spacing_m: Triple
    axis_codes: str
    tilt_euler_xyz_rad: Triple
    fov_centre_m: Triple


class GridPair(CoreModel):
    """The fixed and the moving grid of one mode."""

    fixed: AcquisitionGrid
    moving: AcquisitionGrid


class CaptureRange(CoreModel):
    """The documented capture range the cases are held against, and where it is stated."""

    same_contrast_max_rotation_rad: float
    same_contrast_max_translation_m: float
    other_contrast_max_rotation_rad: float
    other_contrast_max_translation_m: float
    source: str


class ImageCase(CoreModel):
    """One image pair.

    The phantom is rendered in the fixed image at ``T_image_reference_from_phantom``. For
    the moving image it is turned by ``angle_rad`` about ``axis`` through its own centre
    and its centre is shifted by ``translation_m``, both in the reference frame. ``group``
    is ``capture_range`` or ``outside_capture_range``.
    """

    id: str
    group: Literal["capture_range", "outside_capture_range"]
    moving_modality: Literal["t1", "t2"]
    axis: Triple
    angle_rad: float
    translation_m: Triple
    fixed_noise_sigma: float = Field(ge=0.0)
    moving_noise_sigma: float = Field(ge=0.0)
    fixed_bias_amplitude: float = Field(ge=0.0)
    moving_bias_amplitude: float = Field(ge=0.0)
    seed: int
    quick: bool


class ImageRegistration(CoreModel):
    """Image pairs with a known rigid displacement."""

    T_image_reference_from_phantom: Pose
    grids: dict[Mode, GridPair]
    capture_range: CaptureRange
    cases: tuple[ImageCase, ...] = Field(min_length=1)
    scale: str

    @model_validator(mode="after")
    def _check(self) -> Self:
        limits = self.capture_range
        for case in self.cases:
            same = case.moving_modality == "t1"
            rotation = (
                limits.same_contrast_max_rotation_rad
                if same
                else limits.other_contrast_max_rotation_rad
            )
            shift = (
                limits.same_contrast_max_translation_m
                if same
                else limits.other_contrast_max_translation_m
            )
            length = sum(value**2 for value in case.translation_m) ** 0.5
            inside = abs(case.angle_rad) <= rotation and length <= shift
            if inside != (case.group == "capture_range"):
                raise ValueError(
                    f"image case {case.id} is declared {case.group} but its rotation of "
                    f"{case.angle_rad:g} rad and shift of {length:g} m say otherwise"
                )
        return self


class Tracking(CoreModel):
    """Which declared tracking sequences are run, offline and in real time."""

    sequences: tuple[str, ...] = Field(min_length=1)
    quick_sequences: tuple[str, ...] = Field(min_length=1)
    realtime_sequences: tuple[str, ...] = Field(min_length=1)
    quick_realtime_sequences: tuple[str, ...] = Field(min_length=1)
    poll_interval_s: float = Field(gt=0.0)
    scale: str


class Repetitions(CoreModel):
    """How often an operation is timed, after how many unmeasured warm-up runs."""

    repetitions: int = Field(ge=1)
    quick_repetitions: int = Field(ge=1)
    warmup: int = Field(ge=0)

    def count(self, mode: Mode) -> int:
        """Measured repetitions in the given mode."""
        return self.repetitions if mode == "full" else self.quick_repetitions


class Performance(CoreModel):
    """Repetition counts and warm-up policy of the timed operations."""

    image_import: Repetitions
    import_peak_memory: Repetitions
    point_registration: Repetitions
    image_registration: Repetitions
    image_registration_case: str
    tracking_realtime: Repetitions
    tracking_realtime_sequence: str
    project_save_reload: Repetitions
    warmup_policy: str


class BenchmarkManifest(CoreModel):
    """The contents of ``benchmark_default.json``."""

    schema_name: Literal["cortexnav.benchmark_manifest"] = Field(alias="schema")
    schema_version: Literal[1]
    id: str
    description: str
    coordinate_algebra: CoordinateAlgebra
    image_import: ImageImport
    point_registration: PointRegistration
    image_registration: ImageRegistration
    tracking: Tracking
    performance: Performance


class LoadedManifest(CoreModel):
    """A manifest with the raw document it was read from and that document's hash."""

    manifest: BenchmarkManifest
    document: dict[str, Any]
    sha256: str
    path: str


def load_manifest(path: str | Path | None = None) -> LoadedManifest:
    """Read and validate the benchmark manifest, by default the repository's own.

    Raises ``CortexNavError(NOT_FOUND)`` for a missing file and
    ``CortexNavError(INVALID_INPUT)`` naming the first field that does not validate.
    """
    source = Path(path) if path is not None else DEFAULT_MANIFEST_PATH
    try:
        raw = source.read_bytes()
    except OSError as exc:
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"The benchmark manifest {source.name} cannot be read: {exc}.",
            f"file:{source.name}",
        ) from exc
    try:
        document = json.loads(raw.decode("utf-8"))
        manifest = BenchmarkManifest.model_validate(document)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"]) or "manifest"
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The benchmark manifest {source.name} is not valid at {where}: {first['msg']}.",
            f"benchmark_manifest.{where}",
        ) from exc
    except ValueError as exc:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The benchmark manifest {source.name} is not JSON: {exc}.",
            f"file:{source.name}",
        ) from exc
    return LoadedManifest(
        manifest=manifest,
        document=document,
        sha256=hashlib.sha256(raw).hexdigest(),
        path=str(source),
    )
