"""Reproducible synthetic phantom images, with observation and oracle kept apart.

The generator renders the phantom design (:mod:`mri_robot_core.phantom_spec`) as two MR-like
volumes and writes them as matched NIfTI files and classic DICOM series. It works offline
and its output depends only on the configuration, the phantom design and the generation
version: the same inputs give byte-identical files.

What is simulated
-----------------
* **Two contrasts of the same object.** Every material has a signal in the T1-like image and
  another in the T2-like image (:class:`~mri_robot_core.phantom_spec.Signal`). The two
  volumes therefore show the same structures with different, partly inverted contrast.
* **A fixed and a moving acquisition.** The fixed volume is acquired with the phantom at
  ``T_image_reference_from_phantom``. Before the moving volume the phantom is displaced by
  ``T_image_moving_from_image_reference``, so it sits at
  ``T_image_moving_from_phantom = T_image_moving_from_image_reference @
  T_image_reference_from_phantom`` in the moving image's frame. Each volume also has its own
  voxel grid: its own spacing, slice direction and tilt.
* **Partial volume.** A voxel's signal is the volume-weighted mix of the materials inside
  it. Coverage is exact for voxels wholly inside or outside a shape and is computed by
  regular supersampling for voxels that a boundary crosses, so the intensity-weighted
  centroid of a marker lies on its designed centre to a small fraction of a voxel.
* **Bias and noise.** A smooth multiplicative bias field and Rician noise, both seeded.

Truth stays separate
--------------------
The output folder has two parts:

``observation/``
    What a user or an instrument would have: the images, the phantom design, an image
    manifest, and simulated annotations (fiducial and target positions marked in each image,
    with a declared, seeded localisation error).
``oracle/``
    Ground truth for evaluation only: the true transforms, the true image-space positions
    of every fiducial and target, the errors added to the annotations, and the full
    generation configuration.

This module writes the oracle folder and never reads it. Nothing else under ``src/`` or
``slicer/`` may open it; the evaluation code in ``benchmarks/`` and the tests load it with
their own readers. The generation configuration itself
(``fixtures/manifests/image_phantom_default.json``) contains the true poses and is
therefore read only by this generator and by evaluation code.

These images are synthetic. They are not patient images and say nothing about performance
on real scans.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Final, Literal

import nibabel
import numpy as np
import pydicom
from numpy.typing import NDArray
from pydantic import ConfigDict, Field, StringConstraints, ValidationError, model_validator
from typing_extensions import Self

from mri_robot_core.coordinates import (
    Matrix,
    apply_to_points,
    compose,
    invert_rigid,
    make_rigid,
    rotation_from_euler_xyz,
)
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io.dicom import MR_IMAGE_STORAGE
from mri_robot_core.image_io.dicom_writer import (
    SYNTHETIC_PATIENT_ID,
    SYNTHETIC_PATIENT_NAME,
    write_synthetic_mr_series,
)
from mri_robot_core.image_io.nifti import write_nifti
from mri_robot_core.image_io.volume import content_hash
from mri_robot_core.models import (
    FRAME_IMAGE_REFERENCE,
    FRAME_PHANTOM,
    CoreModel,
    Count,
    Fiducial,
    Identifier,
    Label,
    NonNegativeFloat,
    PositiveFloat,
    Target,
    TargetRole,
    Text,
    Transform,
    Vector3,
    image_moving_frame,
)
from mri_robot_core.phantom_spec import PhantomSpec, load_phantom_spec, shape_gauge

__all__ = [
    "ANNOTATION_SCHEMA",
    "GENERATION_VERSION",
    "IMAGE_CONFIG_SCHEMA",
    "IMAGE_MANIFEST_SCHEMA",
    "OBSERVATION_DIRNAME",
    "ORACLE_DIRNAME",
    "ORACLE_SCHEMA",
    "AcquisitionConfig",
    "AnnotationConfig",
    "GeneratedDataset",
    "PhantomImageConfig",
    "RigidPose",
    "default_image_config_path",
    "generate_phantom_dataset",
    "load_image_config",
    "render_acquisition",
    "render_signal",
    "shape_coverage",
]

GENERATION_VERSION: Final = 1
"""Version of the rendering, noise and file-writing rules. It changes whenever the same
configuration would produce different files."""

IMAGE_CONFIG_SCHEMA: Final = "cortexnav.phantom_images"
IMAGE_MANIFEST_SCHEMA: Final = "cortexnav.image_manifest"
ORACLE_SCHEMA: Final = "cortexnav.phantom_oracle"
ANNOTATION_SCHEMA: Final = "cortexnav.simulated_annotations"

OBSERVATION_DIRNAME: Final = "observation"
ORACLE_DIRNAME: Final = "oracle"

_SYNTHETIC_STATEMENT: Final = (
    "Synthetic phantom images produced by the CortexNav phantom generator. They are not "
    "patient images."
)
_AXIS_VECTORS: Final[dict[str, tuple[float, float, float]]] = {
    "R": (1.0, 0.0, 0.0),
    "L": (-1.0, 0.0, 0.0),
    "A": (0.0, 1.0, 0.0),
    "P": (0.0, -1.0, 0.0),
    "S": (0.0, 0.0, 1.0),
    "I": (0.0, 0.0, -1.0),
}
_FOV_MARGIN_VOXELS: Final = 1.0
"""The body must stay at least this many voxels inside the field of view on every side."""

_SUPERSAMPLE_CHUNK: Final = 8192
"""Boundary voxels supersampled at a time; bounds the memory of the rendering."""

_Size = Annotated[int, Field(ge=2, le=1024, strict=True)]
_PositiveTriple = tuple[PositiveFloat, PositiveFloat, PositiveFloat]


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


class RigidPose(CoreModel):
    """A rigid transform written as a rotation and a translation.

    The matrix is ``[Rz(rz) @ Ry(ry) @ Rx(rx) | translation_m]``: angles in radians about
    the fixed x, y and z axes of the parent frame, translation in metres.
    """

    rotation_euler_xyz_rad: Vector3
    translation_m: Vector3

    def matrix(self) -> Matrix:
        """The rigid 4x4 matrix of this pose."""
        return make_rigid(rotation_from_euler_xyz(*self.rotation_euler_xyz_rad), self.translation_m)


class AcquisitionConfig(CoreModel):
    """One simulated acquisition: its voxel grid, contrast, bias and noise.

    ``axis_codes`` names the anatomical direction in which ``i``, ``j`` and ``k`` grow
    before the tilt, as three letters out of R/L, A/P, S/I (for example ``LPS`` for an axial
    DICOM-style grid, ``PIR`` for a sagittal one). The index space must be right-handed, so
    that the DICOM form of the volume can be written. ``tilt_euler_xyz_rad`` then rotates
    the whole grid in the image frame, making it oblique. ``fov_centre_m`` is the image-frame
    position (RAS, metres) of the centre of the grid.

    ``noise_sigma`` is the Rician noise level and ``bias_amplitude`` the largest
    log-deviation of the multiplicative bias field, both relative to full signal (1.0).
    ``echo_time_ms`` and ``repetition_time_ms`` are nominal values written into the DICOM
    header; they do not drive the simulation.
    """

    volume_id: Identifier
    label: Label
    modality: Literal["t1", "t2"]
    shape_ijk: tuple[_Size, _Size, _Size]
    spacing_m: _PositiveTriple
    axis_codes: Annotated[str, StringConstraints(pattern=r"^[RLAPSI]{3}$")]
    tilt_euler_xyz_rad: Vector3
    fov_centre_m: Vector3
    noise_sigma: Annotated[float, Field(ge=0.0, le=0.5, strict=True)]
    bias_amplitude: Annotated[float, Field(ge=0.0, le=0.5, strict=True)]
    echo_time_ms: PositiveFloat
    repetition_time_ms: PositiveFloat

    @model_validator(mode="after")
    def _check(self) -> Self:
        base = self._base_axes()
        if abs(np.linalg.det(base) - 1.0) > 1e-12:
            raise ValueError(
                f"axis_codes {self.axis_codes!r} must name three different anatomical axes in "
                "right-handed order (for example LPS, RAS or PIR)"
            )
        return self

    def _base_axes(self) -> Matrix:
        return np.array([_AXIS_VECTORS[code] for code in self.axis_codes], dtype=np.float64).T

    def affine_ras_m_from_voxel(self) -> Matrix:
        """The voxel affine of this grid: ``(i, j, k)`` to RAS metres in the image frame.

        Its columns are the tilted axis directions times the spacing, and its origin places
        the centre of the grid, index ``(shape - 1) / 2``, at ``fov_centre_m``.
        """
        direction = rotation_from_euler_xyz(*self.tilt_euler_xyz_rad) @ self._base_axes()
        linear = direction * np.array(self.spacing_m)
        affine = np.eye(4)
        affine[:3, :3] = linear
        centre_index = (np.array(self.shape_ijk, dtype=np.float64) - 1.0) / 2.0
        affine[:3, 3] = np.array(self.fov_centre_m) - linear @ centre_index
        return affine


class AnnotationConfig(CoreModel):
    """How the simulated annotations are made.

    Each marked position is the true marker centre plus independent Gaussian error with
    standard deviation ``localisation_sigma_m`` on every axis, in metres.
    """

    localisation_sigma_m: NonNegativeFloat


class PhantomImageConfig(CoreModel):
    """Everything that defines one generated image set.

    ``T_image_reference_from_phantom`` and ``T_image_moving_from_image_reference`` are
    ground truth: a registration has to recover them. A configuration is therefore an
    oracle document and is read only by the generator and by evaluation code.
    ``intensity_scale`` is the stored integer value of full signal (1.0), and
    ``supersampling`` the number of sub-samples per voxel axis in boundary voxels.
    """

    model_config = ConfigDict(populate_by_name=True)

    schema_name: Annotated[Literal["cortexnav.phantom_images"], Field(alias="schema")] = (
        IMAGE_CONFIG_SCHEMA
    )
    schema_version: Literal[1] = 1
    id: Identifier
    description: Text
    generation_version: Literal[1] = GENERATION_VERSION
    seed: Count
    intensity_scale: Annotated[int, Field(ge=100, le=16000, strict=True)]
    supersampling: Annotated[int, Field(ge=1, le=10, strict=True)]
    T_image_reference_from_phantom: RigidPose
    T_image_moving_from_image_reference: RigidPose
    fixed: AcquisitionConfig
    moving: AcquisitionConfig
    annotation: AnnotationConfig
    write_dicom: bool = True

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.fixed.volume_id == self.moving.volume_id:
            raise ValueError("the fixed and the moving volume need different volume ids")
        return self

    def moving_frame(self) -> str:
        """Physical frame of the moving volume, ``image_moving:<volume_id>``."""
        return image_moving_frame(self.moving.volume_id)


def default_image_config_path() -> Path:
    """Path of ``fixtures/manifests/image_phantom_default.json`` in the source tree."""
    return (
        Path(__file__).resolve().parents[2]
        / "fixtures"
        / "manifests"
        / "image_phantom_default.json"
    )


def load_image_config(path: str | Path | None = None) -> PhantomImageConfig:
    """Load and validate a generation configuration; without a path, the default one.

    The file holds ground-truth poses. Only the generator and evaluation code read it.

    Raises ``CortexNavError(NOT_FOUND)`` when the file cannot be read and
    ``CortexNavError(INVALID_INPUT)`` naming the first problem when it does not validate.
    """
    source = default_image_config_path() if path is None else Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"The image generation manifest {source.name} cannot be read: {type(exc).__name__}.",
            "phantom_image_config",
            action="Check the path of the image generation manifest.",
        ) from exc
    try:
        return PhantomImageConfig.model_validate_json(text)
    except ValidationError as exc:
        first = exc.errors()[0]
        field = ".".join(str(part) for part in first["loc"]) or "document"
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The image generation manifest {source.name} is not valid: {field}: "
            f"{first['msg']} ({exc.error_count()} problem(s) in total).",
            f"phantom_image_config.{field}",
        ) from exc


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------


def _index_reach(kind: str, index_from_q: NDArray[np.floating[Any]]) -> Matrix:
    """Half-extent, along each index axis, of the unit gauge ball of a shape."""
    if kind == "ellipsoid":
        return np.asarray(np.sqrt(np.sum(index_from_q**2, axis=1)), dtype=np.float64)
    return np.asarray(np.sum(np.abs(index_from_q), axis=1), dtype=np.float64)


def _shape_frame(
    centre_image_m: Matrix,
    R_image_from_shape: Matrix,
    half_extents_m: Matrix,
    affine_ras_m_from_voxel: Matrix,
) -> tuple[Matrix, Matrix]:
    """Return ``(L, q0)`` with ``q = L @ index + q0``: voxel index to the shape's normalised
    local coordinates, in which the shape is the unit ball of its gauge."""
    scale = (R_image_from_shape / half_extents_m).T
    return (
        scale @ affine_ras_m_from_voxel[:3, :3],
        scale @ (affine_ras_m_from_voxel[:3, 3] - centre_image_m),
    )


def shape_coverage(
    kind: Literal["ellipsoid", "box", "cylinder"],
    centre_image_m: Matrix,
    R_image_from_shape: Matrix,
    half_extents_m: Matrix,
    affine_ras_m_from_voxel: Matrix,
    shape_ijk: tuple[int, int, int],
    supersampling: int,
) -> tuple[tuple[slice, slice, slice], NDArray[np.float64]] | None:
    """Fraction of each voxel's volume that lies inside one shape.

    The shape is centred at ``centre_image_m`` (image frame, metres), has half-sizes
    ``half_extents_m`` along its own axes, and ``R_image_from_shape`` turns those axes into
    the image frame. The grid is given by its affine and ``shape_ijk``.

    Returns the index block that can contain the shape, as three slices, and the coverage
    of the voxels in it, from 0 to 1; ``None`` when the shape lies outside the grid.

    A voxel is a parallelepiped centred on its index. Its coverage is exactly 1 or 0 when
    the gauge at its centre is further from 1 than the gauge can change across half the
    voxel's diagonal. Otherwise the voxel is sampled at ``supersampling**3`` regularly
    spaced interior points.
    """
    L, q0 = _shape_frame(
        centre_image_m, R_image_from_shape, half_extents_m, affine_ras_m_from_voxel
    )
    index_from_q = np.linalg.inv(L)
    centre_index = -index_from_q @ q0
    reach = _index_reach(kind, index_from_q)
    low = np.maximum(np.floor(centre_index - reach - 1.0), 0).astype(int)
    high = np.minimum(np.ceil(centre_index + reach + 1.0), np.array(shape_ijk) - 1).astype(int)
    if np.any(high < low):
        return None
    block = (slice(low[0], high[0] + 1), slice(low[1], high[1] + 1), slice(low[2], high[2] + 1))
    axes = [np.arange(low[n], high[n] + 1, dtype=np.float64) for n in range(3)]
    index = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    q = index @ L.T + q0
    gauge = shape_gauge(kind, q)
    half_diagonals = np.array(
        [[0.5, 0.5, 0.5], [0.5, 0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, 0.5, 0.5]]
    )
    delta = float(np.max(np.linalg.norm(half_diagonals @ L.T, axis=1)))
    coverage = (gauge <= 1.0 - delta).astype(np.float64)
    boundary = np.abs(gauge - 1.0) < delta
    if np.any(boundary):
        steps = (np.arange(supersampling) + 0.5) / supersampling - 0.5
        offsets = np.stack(np.meshgrid(steps, steps, steps, indexing="ij"), axis=-1).reshape(-1, 3)
        q_offsets = offsets @ L.T
        q_boundary = q[boundary]
        fractions = np.empty(len(q_boundary))
        for start in range(0, len(q_boundary), _SUPERSAMPLE_CHUNK):
            chunk = q_boundary[start : start + _SUPERSAMPLE_CHUNK]
            inside = shape_gauge(kind, chunk[:, None, :] + q_offsets[None, :, :]) <= 1.0
            fractions[start : start + _SUPERSAMPLE_CHUNK] = inside.mean(axis=1)
        coverage[boundary] = fractions
    return block, coverage


@dataclass(frozen=True)
class _Solid:
    """One shape to paint: its geometry in the phantom frame and its signal."""

    kind: Literal["ellipsoid", "box", "cylinder"]
    centre_phantom_m: Matrix
    R_phantom_from_shape: Matrix
    half_extents_m: Matrix
    signal: float


def _solids(spec: PhantomSpec, modality: Literal["t1", "t2"]) -> list[_Solid]:
    """The phantom's shapes in painting order: body, structures, target beads, markers."""
    identity = np.eye(3)
    solids = [
        _Solid(
            "ellipsoid",
            np.zeros(3),
            identity,
            np.array(spec.body.semi_axes_m),
            spec.body.signal.value(modality),
        )
    ]
    for structure in spec.structures:
        solids.append(
            _Solid(
                structure.shape,
                np.array(structure.center_m),
                structure.rotation_phantom_from_structure(),
                np.array(structure.half_extents_m),
                structure.signal.value(modality),
            )
        )
    for marker, positions in (
        (spec.target_marker, spec.target_positions_m()),
        (spec.fiducial_marker, spec.fiducial_positions_m()),
    ):
        for position in positions:
            solids.append(
                _Solid(
                    "ellipsoid",
                    position,
                    identity,
                    np.full(3, marker.radius_m),
                    marker.signal.value(modality),
                )
            )
    return solids


def _require_body_in_view(
    spec: PhantomSpec,
    affine_ras_m_from_voxel: Matrix,
    shape_ijk: tuple[int, int, int],
    T_image_from_phantom: Matrix,
    volume_id: str,
) -> None:
    L, q0 = _shape_frame(
        T_image_from_phantom[:3, 3],
        T_image_from_phantom[:3, :3],
        np.array(spec.body.semi_axes_m),
        affine_ras_m_from_voxel,
    )
    index_from_q = np.linalg.inv(L)
    centre = -index_from_q @ q0
    reach = _index_reach("ellipsoid", index_from_q)
    low, high = centre - reach, centre + reach
    limit = np.array(shape_ijk) - 1.0
    if np.any(low < _FOV_MARGIN_VOXELS) or np.any(high > limit - _FOV_MARGIN_VOXELS):
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The phantom body does not fit in the field of view of {volume_id!r}: along "
            f"(i, j, k) it spans voxel indices {np.round(low, 1).tolist()} to "
            f"{np.round(high, 1).tolist()} of a grid of {list(shape_ijk)} voxels, and must "
            f"stay {_FOV_MARGIN_VOXELS:g} voxel inside on every side.",
            f"phantom_image_config.{volume_id}",
            action="Enlarge shape_ijk, move fov_centre_m, or reduce the pose offset.",
        )


def render_signal(
    spec: PhantomSpec,
    modality: Literal["t1", "t2"],
    affine_ras_m_from_voxel: Matrix,
    shape_ijk: tuple[int, int, int],
    T_image_from_phantom: Matrix,
    supersampling: int,
) -> NDArray[np.float64]:
    """Render the noise-free relative signal of the phantom on a voxel grid.

    ``T_image_from_phantom`` places the phantom in the image frame (metres). The result is
    ``signal_ijk`` with values from 0 (air) to 1, each voxel holding the volume-weighted mix
    of the materials inside it. Shapes are painted in the order body, internal structures,
    target beads, fiducial markers; a later shape replaces what it covers.
    """
    signal = np.zeros(shape_ijk, dtype=np.float64)
    rotation, translation = T_image_from_phantom[:3, :3], T_image_from_phantom[:3, 3]
    for solid in _solids(spec, modality):
        rendered = shape_coverage(
            solid.kind,
            rotation @ solid.centre_phantom_m + translation,
            rotation @ solid.R_phantom_from_shape,
            solid.half_extents_m,
            affine_ras_m_from_voxel,
            shape_ijk,
            supersampling,
        )
        if rendered is None:
            continue
        block, coverage = rendered
        signal[block] = signal[block] * (1.0 - coverage) + solid.signal * coverage
    return signal


def _stream(seed: int, stream: int) -> np.random.Generator:
    """An independent, reproducible random stream for one purpose."""
    return np.random.default_rng(np.random.SeedSequence([seed, GENERATION_VERSION, stream]))


_BIAS_TERMS: Final[tuple[tuple[int, int, int], ...]] = (
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 1, 0),
    (1, 0, 1),
    (0, 1, 1),
    (2, 0, 0),
    (0, 2, 0),
    (0, 0, 2),
)
"""Exponents of the bias polynomial's terms in the normalised coordinates ``u, v, w``."""


def _bias_field(
    shape_ijk: tuple[int, int, int], amplitude: float, rng: np.random.Generator
) -> tuple[NDArray[np.float64], list[float]]:
    """A smooth multiplicative bias field and the coefficients that define it.

    With ``u, v, w`` the voxel indices scaled to ``[-1, 1]``, the field is
    ``exp(amplitude * P / max|P|)`` where ``P`` is a seeded polynomial of first- and
    second-order terms. Its values lie between ``exp(-amplitude)`` and ``exp(amplitude)``.
    """
    coefficients = rng.standard_normal(len(_BIAS_TERMS))
    axes = [np.linspace(-1.0, 1.0, size) for size in shape_ijk]
    u, v, w = np.meshgrid(*axes, indexing="ij", sparse=True)
    polynomial = np.zeros(shape_ijk)
    for coefficient, (a, b, c) in zip(coefficients, _BIAS_TERMS, strict=True):
        polynomial = polynomial + coefficient * (u**a) * (v**b) * (w**c)
    polynomial = polynomial / np.max(np.abs(polynomial))
    return np.exp(amplitude * polynomial), [float(value) for value in coefficients]


@dataclass(frozen=True)
class _Rendered:
    data_ijk: NDArray[np.int16]
    affine_ras_m_from_voxel: Matrix
    bias_coefficients: list[float]


def _render(
    spec: PhantomSpec,
    acquisition: AcquisitionConfig,
    T_image_from_phantom: Matrix,
    *,
    seed: int,
    stream: int,
    intensity_scale: int,
    supersampling: int,
) -> _Rendered:
    affine = acquisition.affine_ras_m_from_voxel()
    shape = acquisition.shape_ijk
    _require_body_in_view(spec, affine, shape, T_image_from_phantom, acquisition.volume_id)
    signal = render_signal(
        spec, acquisition.modality, affine, shape, T_image_from_phantom, supersampling
    )
    coefficients: list[float] = []
    if acquisition.bias_amplitude > 0.0:
        bias, coefficients = _bias_field(
            shape, acquisition.bias_amplitude, _stream(seed, 2 * stream)
        )
        signal = signal * bias
    if acquisition.noise_sigma > 0.0:
        rng = _stream(seed, 2 * stream + 1)
        real = signal + acquisition.noise_sigma * rng.standard_normal(shape)
        imaginary = acquisition.noise_sigma * rng.standard_normal(shape)
        signal = np.hypot(real, imaginary)
    stored = np.rint(np.clip(signal * intensity_scale, 0.0, 32767.0)).astype(np.int16)
    return _Rendered(stored, affine, coefficients)


def render_acquisition(
    spec: PhantomSpec,
    acquisition: AcquisitionConfig,
    T_image_from_phantom: Matrix,
    *,
    seed: int,
    stream: int = 1,
    intensity_scale: int = 1000,
    supersampling: int = 5,
) -> tuple[NDArray[np.int16], Matrix]:
    """Render one acquisition in memory: ``(data_ijk, affine_ras_m_from_voxel)``.

    The image is the phantom at ``T_image_from_phantom`` on the acquisition's grid, with its
    bias field and Rician noise drawn from ``seed`` and ``stream`` (use a different stream
    for each volume of a set), stored as ``int16`` with full signal at ``intensity_scale``.
    Evaluation code uses this to make image pairs without writing files.

    Raises ``CortexNavError(INVALID_INPUT)`` when the body does not fit in the field of view.
    """
    rendered = _render(
        spec,
        acquisition,
        T_image_from_phantom,
        seed=seed,
        stream=stream,
        intensity_scale=intensity_scale,
        supersampling=supersampling,
    )
    return rendered.data_ijk, rendered.affine_ras_m_from_voxel


# --------------------------------------------------------------------------------------
# Writing a data set
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GeneratedDataset:
    """Where a generated image set is, and its image manifest.

    ``image_manifest`` is the content of ``observation/image_manifest.json``. No ground
    truth is returned: evaluation code reads it from ``oracle_dir`` with its own reader.
    """

    root: Path
    observation_dir: Path
    oracle_dir: Path
    image_manifest_path: Path
    image_manifest: dict[str, Any]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_tree(directory: Path) -> str:
    """SHA-256 of the lines ``<file name>  <sha256>``, one per file, sorted by name."""
    digest = hashlib.sha256()
    for path in sorted(directory.iterdir()):
        digest.update(f"{path.name}  {_sha256_file(path)}\n".encode())
    return digest.hexdigest()


def _write_json(path: Path, document: dict[str, Any]) -> None:
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")


def _transform_record(matrix: Matrix, parent: str, child: str) -> dict[str, Any]:
    return Transform.from_array(
        matrix,
        id=f"oracle.T_{parent}_from_{child}".replace(":", "."),
        parent_frame=parent,
        child_frame=child,
        source="phantom_generator_oracle",
    ).model_dump(mode="json")


def _positions(ids: list[str], points_m: Matrix) -> dict[str, list[float]]:
    return {
        item: [float(value) for value in point] for item, point in zip(ids, points_m, strict=True)
    }


@dataclass(frozen=True)
class _Annotated:
    """One volume's simulated annotations and the truth behind them."""

    document: dict[str, Any]
    truth: dict[str, Any]


def _annotate(
    spec: PhantomSpec,
    acquisition: AcquisitionConfig,
    frame: str,
    T_image_from_phantom: Matrix,
    sigma_m: float,
    rng: np.random.Generator,
    seed: int,
) -> _Annotated:
    fiducial_ids = [item.id for item in spec.fiducials]
    target_ids = [item.id for item in spec.targets]
    true_fiducials = apply_to_points(T_image_from_phantom, spec.fiducial_positions_m())
    true_targets = apply_to_points(T_image_from_phantom, spec.target_positions_m())
    fiducial_errors = sigma_m * rng.standard_normal(true_fiducials.shape)
    target_errors = sigma_m * rng.standard_normal(true_targets.shape)
    covariance = None if sigma_m == 0.0 else (np.eye(3) * sigma_m**2).tolist()
    fiducials = [
        Fiducial(
            id=item.id,
            label=item.label,
            frame=frame,
            position_m=position,
            source_volume_id=acquisition.volume_id,
            covariance_m2=covariance,
            provenance="simulated_annotation",
        ).model_dump(mode="json")
        for item, position in zip(spec.fiducials, true_fiducials + fiducial_errors, strict=True)
    ]
    targets = [
        Target(
            id=item.id,
            label=item.label,
            frame=frame,
            position_m=position,
            source_volume_id=acquisition.volume_id,
            role=TargetRole.EVALUATION,
        ).model_dump(mode="json")
        for item, position in zip(spec.targets, true_targets + target_errors, strict=True)
    ]
    document = {
        "schema": ANNOTATION_SCHEMA,
        "schema_version": 1,
        "simulated": True,
        "statement": (
            "Simulated annotations. Each position is where a user would mark a marker in "
            "this image: the marker's centre plus seeded Gaussian localisation error. They "
            "were not placed by a person and were not measured from the image."
        ),
        "volume_id": acquisition.volume_id,
        "frame": frame,
        "units": "m",
        "localisation_sigma_m": sigma_m,
        "seed": seed,
        "generation_version": GENERATION_VERSION,
        "fiducials": fiducials,
        "targets": targets,
    }
    truth = {
        "frame": frame,
        "fiducial_positions_m": _positions(fiducial_ids, true_fiducials),
        "target_positions_m": _positions(target_ids, true_targets),
        "fiducial_annotation_errors_m": _positions(fiducial_ids, fiducial_errors),
        "target_annotation_errors_m": _positions(target_ids, target_errors),
    }
    return _Annotated(document, truth)


def _write_volume(
    observation: Path,
    acquisition: AcquisitionConfig,
    rendered: _Rendered,
    config: PhantomImageConfig,
    role: Literal["fixed", "moving"],
    frame: str,
    series_number: int,
) -> dict[str, Any]:
    """Write one volume's NIfTI file and DICOM series; return its manifest entry."""
    images = observation / "images"
    nifti_path = images / f"{acquisition.volume_id}.nii.gz"
    write_nifti(nifti_path, rendered.data_ijk, rendered.affine_ras_m_from_voxel)
    affine = rendered.affine_ras_m_from_voxel
    spacing_mm = [float(value) * 1000.0 for value in np.linalg.norm(affine[:3, :3], axis=0)]
    entry: dict[str, Any] = {
        "volume_id": acquisition.volume_id,
        "label": acquisition.label,
        "role": role,
        "frame": frame,
        "modality": acquisition.modality,
        "data_origin": "synthetic_phantom",
        "shape_ijk": list(acquisition.shape_ijk),
        "spacing_m": [float(value) for value in acquisition.spacing_m],
        "dtype": "int16",
        "affine_ras_m_from_voxel": affine.tolist(),
        "content_hash": content_hash(rendered.data_ijk),
        "intensity_scale": config.intensity_scale,
        "noise_sigma": acquisition.noise_sigma,
        "bias_amplitude": acquisition.bias_amplitude,
        "nifti": {
            "path": nifti_path.relative_to(observation).as_posix(),
            "sha256": _sha256_file(nifti_path),
            "size_bytes": nifti_path.stat().st_size,
            "expected_metadata": {
                "format": "NIfTI-1",
                "spatial_unit": "mm",
                "qform_code": 1,
                "sform_code": 1,
                "stored_dtype": "int16",
                "intensity_scaling": "none",
            },
        },
        "annotations": f"annotations/{acquisition.volume_id}.json",
    }
    if config.write_dicom:
        directory = images / "dicom" / acquisition.volume_id
        series = write_synthetic_mr_series(
            directory,
            rendered.data_ijk,
            affine,
            uid_seed=f"{config.id}|{config.seed}|{GENERATION_VERSION}|{acquisition.volume_id}",
            study_seed=f"{config.id}|{config.seed}|{GENERATION_VERSION}",
            series_number=series_number,
            series_description=f"Synthetic phantom {acquisition.modality.upper()}-like image",
            echo_time_ms=acquisition.echo_time_ms,
            repetition_time_ms=acquisition.repetition_time_ms,
        )
        entry["dicom"] = {
            "directory": directory.relative_to(observation).as_posix(),
            "file_count": len(series.file_names),
            "sha256_of_listing": _sha256_tree(directory),
            "series_key": series.series_key,
            "expected_metadata": {
                "modality": "MR",
                "sop_class_uid": MR_IMAGE_STORAGE,
                "transfer_syntax_uid": series.transfer_syntax_uid,
                "patient_name": SYNTHETIC_PATIENT_NAME,
                "patient_id": SYNTHETIC_PATIENT_ID,
                "rows": acquisition.shape_ijk[1],
                "columns": acquisition.shape_ijk[0],
                "number_of_slices": acquisition.shape_ijk[2],
                "pixel_spacing_between_rows_mm": spacing_mm[1],
                "pixel_spacing_between_columns_mm": spacing_mm[0],
                "slice_spacing_mm": spacing_mm[2],
                "bits_allocated": 16,
                "pixel_representation": 1,
            },
        }
    return entry


def _build(root: Path, config: PhantomImageConfig, spec: PhantomSpec) -> dict[str, Any]:
    """Write the whole data set under ``root`` and return the image manifest."""
    observation, oracle = root / OBSERVATION_DIRNAME, root / ORACLE_DIRNAME
    for directory in (observation / "images", observation / "annotations", oracle):
        directory.mkdir(parents=True)
    moving_frame = config.moving_frame()
    T_reference_from_phantom = config.T_image_reference_from_phantom.matrix()
    T_moving_from_reference = config.T_image_moving_from_image_reference.matrix()
    T_moving_from_phantom = compose(T_moving_from_reference, T_reference_from_phantom)
    acquisitions: tuple[tuple[Literal["fixed", "moving"], AcquisitionConfig, str, Matrix], ...] = (
        ("fixed", config.fixed, FRAME_IMAGE_REFERENCE, T_reference_from_phantom),
        ("moving", config.moving, moving_frame, T_moving_from_phantom),
    )
    volumes: list[dict[str, Any]] = []
    truth_volumes: dict[str, Any] = {}
    for number, (role, acquisition, frame, T_image_from_phantom) in enumerate(acquisitions, 1):
        rendered = _render(
            spec,
            acquisition,
            T_image_from_phantom,
            seed=config.seed,
            stream=number,
            intensity_scale=config.intensity_scale,
            supersampling=config.supersampling,
        )
        entry = _write_volume(observation, acquisition, rendered, config, role, frame, number)
        annotated = _annotate(
            spec,
            acquisition,
            frame,
            T_image_from_phantom,
            config.annotation.localisation_sigma_m,
            _stream(config.seed, 100 + number),
            config.seed,
        )
        annotation_path = observation / entry["annotations"]
        _write_json(annotation_path, annotated.document)
        entry["annotations_sha256"] = _sha256_file(annotation_path)
        volumes.append(entry)
        truth_volumes[acquisition.volume_id] = {
            **annotated.truth,
            "bias_polynomial_coefficients": rendered.bias_coefficients,
        }
    design_path = observation / "phantom_design.json"
    _write_json(design_path, spec.model_dump(mode="json", by_alias=True))
    manifest: dict[str, Any] = {
        "schema": IMAGE_MANIFEST_SCHEMA,
        "schema_version": 1,
        "id": config.id,
        "data_origin": "synthetic_phantom",
        "statement": _SYNTHETIC_STATEMENT,
        "generator": {
            "generation_version": GENERATION_VERSION,
            "seed": config.seed,
            "supersampling": config.supersampling,
            "numpy": np.__version__,
            "nibabel": nibabel.__version__,
            "pydicom": pydicom.__version__,
        },
        "units": {"length": "m", "angle": "rad", "nifti_header": "mm", "dicom": "mm"},
        "conventions": {
            "world": "RAS, metres",
            "array": "data_ijk[i, j, k], i first",
            "transform": "column_vector_T_parent_from_child",
            "nifti": "RAS millimetres in the header; sform and qform carry the same matrix",
            "dicom": (
                "LPS millimetres; i = column, j = row, k = slice in order of position along "
                "the slice normal"
            ),
        },
        "phantom_design": {
            "path": design_path.name,
            "sha256": _sha256_file(design_path),
            "phantom_id": spec.id,
            "phantom_revision": spec.revision,
        },
        "annotation": {
            "kind": "simulated",
            "localisation_sigma_m": config.annotation.localisation_sigma_m,
        },
        "volumes": volumes,
    }
    _write_json(observation / "image_manifest.json", manifest)
    _write_json(
        oracle / "truth.json",
        {
            "schema": ORACLE_SCHEMA,
            "schema_version": 1,
            "statement": (
                "Ground truth of a generated phantom image set. For evaluation only: "
                "registration, tracking, planning and interface code must not read this file."
            ),
            "id": config.id,
            "generation_version": GENERATION_VERSION,
            "seed": config.seed,
            "units": "m",
            "transforms": {
                "T_image_reference_from_phantom": _transform_record(
                    T_reference_from_phantom, FRAME_IMAGE_REFERENCE, FRAME_PHANTOM
                ),
                "T_phantom_from_image_reference": _transform_record(
                    invert_rigid(T_reference_from_phantom), FRAME_PHANTOM, FRAME_IMAGE_REFERENCE
                ),
                "T_image_moving_from_phantom": _transform_record(
                    T_moving_from_phantom, moving_frame, FRAME_PHANTOM
                ),
                "T_image_moving_from_image_reference": _transform_record(
                    T_moving_from_reference, moving_frame, FRAME_IMAGE_REFERENCE
                ),
                "T_image_reference_from_image_moving": _transform_record(
                    invert_rigid(T_moving_from_reference), FRAME_IMAGE_REFERENCE, moving_frame
                ),
            },
            "volumes": truth_volumes,
            "generation_config": config.model_dump(mode="json", by_alias=True),
        },
    )
    return manifest


def _is_generated_dataset(root: Path) -> bool:
    """True when ``root`` holds an image manifest written by this generator."""
    manifest = root / OBSERVATION_DIRNAME / "image_manifest.json"
    try:
        return bool(
            json.loads(manifest.read_text(encoding="utf-8"))["schema"] == IMAGE_MANIFEST_SCHEMA
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def generate_phantom_dataset(
    output_dir: str | Path,
    config: PhantomImageConfig | None = None,
    *,
    spec: PhantomSpec | None = None,
    overwrite: bool = False,
) -> GeneratedDataset:
    """Generate a phantom image set under ``output_dir``.

    Without ``config`` the default generation manifest is used, and without ``spec`` the
    default phantom design. The layout is::

        <output_dir>/
          observation/
            image_manifest.json        seed, version, units, conventions, hashes
            phantom_design.json        the phantom design that was rendered
            images/<volume_id>.nii.gz  one NIfTI file per volume
            images/dicom/<volume_id>/  the matched classic MR series, one file per slice
            annotations/<volume_id>.json   simulated annotations
          oracle/
            truth.json                 true transforms, true positions, configuration

    The set is built in a temporary sibling folder and moved into place only when complete,
    so ``output_dir`` never holds a partial set. An existing ``output_dir`` is replaced only
    with ``overwrite=True`` and only when it is itself a generated image set.

    Raises ``CortexNavError(INVALID_INPUT)`` when ``output_dir`` exists and may not be
    replaced, or when the phantom does not fit in a field of view.
    """
    config = load_image_config() if config is None else config
    spec = load_phantom_spec() if spec is None else spec
    root = Path(output_dir)
    if root.exists():
        if not root.is_dir() or (any(root.iterdir()) and not _is_generated_dataset(root)):
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                "The output path exists and is not a generated phantom image set; it will not "
                "be overwritten.",
                "output_dir",
                action="Choose an empty or new folder for the generated images.",
            )
        if any(root.iterdir()) and not overwrite:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                "The output folder already holds a generated phantom image set.",
                "output_dir",
                action="Pass overwrite=True to replace it, or choose another folder.",
            )
    root.parent.mkdir(parents=True, exist_ok=True)
    partial = root.with_name(f".{root.name}.partial-{os.getpid()}")
    if partial.exists():
        shutil.rmtree(partial)
    try:
        manifest = _build(partial, config, spec)
        if root.exists():
            shutil.rmtree(root)
        partial.rename(root)
    finally:
        if partial.exists():
            shutil.rmtree(partial)
    observation = root / OBSERVATION_DIRNAME
    return GeneratedDataset(
        root=root,
        observation_dir=observation,
        oracle_dir=root / ORACLE_DIRNAME,
        image_manifest_path=observation / "image_manifest.json",
        image_manifest=manifest,
    )
