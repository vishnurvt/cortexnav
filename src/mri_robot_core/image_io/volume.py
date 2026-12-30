"""Volume arrays in the core's canonical form, and the result of an import.

Canonical form
--------------
* The voxel array is ``data_ijk``: three dimensions, ``i`` first, so a voxel is
  ``data_ijk[i, j, k]``. It is C-contiguous, in the machine's byte order, read-only, and its
  dtype is one of :data:`SUPPORTED_DTYPES`. Floating-point arrays hold finite values only.
* ``affine_ras_m_from_voxel`` maps an index vector ``(i, j, k)`` to RAS coordinates in
  metres. It carries the voxel spacing and is never a rigid transform.
* The array order is the file's own order. An import never flips or permutes axes to make
  an image "look right"; the affine alone says where a voxel is.

Content hash
------------
:func:`content_hash` is the SHA-256 of

1. the ASCII line ``cortexnav.volume.v1|<dtype name>|<ni>,<nj>,<nk>`` followed by a newline;
2. the voxel values of ``data_ijk`` as little-endian bytes in C order (``k`` varies fastest).

It covers the decoded voxel values in core index order and nothing else: no file bytes, no
header and no geometry. Two imports of the same image through different formats (a NIfTI
file and a DICOM series) therefore have the same content hash when they decode to the same
values in the same index order with the same dtype. Geometry is compared numerically, with
:func:`max_corner_distance_m`, because the two formats store it with different precision.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, get_args

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import JsonValue

from mri_robot_core.coordinates import Matrix, apply_to_points, invert_affine, require_affine
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import (
    AnatomicalConvention,
    ArtifactRef,
    DataOrigin,
    ImportDecision,
    ImportPolicy,
    SpatialUnit,
    Volume,
    VolumeFormat,
    VoxelDtype,
)

__all__ = [
    "CONTENT_HASH_VERSION",
    "SUPPORTED_DTYPES",
    "ImportedVolume",
    "VolumeData",
    "canonical_voxels",
    "content_hash",
    "load_data_ijk",
    "max_corner_distance_m",
    "save_data_ijk",
]

CONTENT_HASH_VERSION: Final = "cortexnav.volume.v1"
"""First field of the line that starts every content hash."""

SUPPORTED_DTYPES: Final[tuple[str, ...]] = get_args(VoxelDtype)
"""NumPy dtype names a canonical voxel array may have."""


def _native_dtype(dtype: np.dtype[Any]) -> np.dtype[Any]:
    return dtype.newbyteorder("=")


def canonical_voxels(data: ArrayLike, *, affected: str = "volume") -> NDArray[Any]:
    """Return ``data`` as a canonical voxel array: 3D, supported dtype, finite, read-only.

    The result is always a new C-contiguous array in the machine's byte order; the values
    are unchanged and the axis order is kept.

    Raises ``CortexNavError``:

    * ``UNSUPPORTED_IMAGE`` when the array does not have exactly three dimensions or its
      dtype is not one of :data:`SUPPORTED_DTYPES` (complex, structured and extended-precision
      types are refused, never cast);
    * ``NON_FINITE_VALUE`` when a floating-point array contains NaN or infinity. The message
      gives the count and the index of the first one. Such values are never replaced.
    """
    array = np.asarray(data)
    if array.ndim != 3:
        raise CortexNavError(
            ErrorCode.UNSUPPORTED_IMAGE,
            f"The voxel array has {array.ndim} dimension(s) with shape {array.shape}; a "
            "scalar volume has exactly three.",
            affected,
            details={"shape": list(array.shape)},
        )
    name = _native_dtype(array.dtype).name
    if name not in SUPPORTED_DTYPES:
        raise CortexNavError(
            ErrorCode.UNSUPPORTED_IMAGE,
            f"Voxel type {array.dtype} is not supported. Supported types are "
            f"{', '.join(SUPPORTED_DTYPES)}.",
            affected,
            action="Convert the image to a real-valued scalar type such as int16 or float32.",
            details={"dtype": str(array.dtype)},
        )
    if array.dtype.kind == "f":
        bad = ~np.isfinite(array)
        count = int(np.count_nonzero(bad))
        if count:
            first = tuple(int(index) for index in np.argwhere(bad)[0])
            raise CortexNavError(
                ErrorCode.NON_FINITE_VALUE,
                f"The image has {count} non-finite voxel value(s) out of {array.size}; the "
                f"first is {float(array[first])} at index (i, j, k) = {first}. Non-finite "
                "voxels are never replaced or cast away during import.",
                affected,
                action="Replace NaN and infinite voxels in the source image (for example with "
                "zero, or by masking) and import it again.",
                details={"count": count, "first_index_ijk": list(first), "size": array.size},
            )
    canonical = np.array(array, dtype=_native_dtype(array.dtype), order="C", copy=True)
    canonical.setflags(write=False)
    return canonical


def content_hash(data_ijk: ArrayLike) -> str:
    """Return the content hash of a voxel array, as lower-case hexadecimal SHA-256.

    The definition is in the module docstring: a header line naming the dtype and the shape,
    then the values as little-endian bytes in C order of ``data_ijk``.
    """
    array = np.asarray(data_ijk)
    if array.ndim != 3:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"A content hash is defined for 3D voxel arrays; got shape {array.shape}.",
            "data_ijk",
            details={"shape": list(array.shape)},
        )
    name = _native_dtype(array.dtype).name
    ni, nj, nk = array.shape
    digest = hashlib.sha256(f"{CONTENT_HASH_VERSION}|{name}|{ni},{nj},{nk}\n".encode("ascii"))
    little_endian = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
    digest.update(little_endian.tobytes(order="C"))
    return digest.hexdigest()


def max_corner_distance_m(
    A_ras_m_from_voxel: ArrayLike, B_ras_m_from_voxel: ArrayLike, shape_ijk: tuple[int, int, int]
) -> float:
    """Largest distance in metres between two affines over the eight corner voxels.

    Both affines map ``(i, j, k)`` indices of a grid of ``shape_ijk`` voxels to RAS metres.
    Because an affine is linear, the largest disagreement anywhere in the volume occurs at a
    corner, so this is the largest disagreement over the whole volume.
    """
    A = require_affine(A_ras_m_from_voxel, name="A_ras_m_from_voxel")
    B = require_affine(B_ras_m_from_voxel, name="B_ras_m_from_voxel")
    corners = np.array(
        [
            [i, j, k]
            for i in (0.0, shape_ijk[0] - 1.0)
            for j in (0.0, shape_ijk[1] - 1.0)
            for k in (0.0, shape_ijk[2] - 1.0)
        ]
    )
    difference = apply_to_points(A, corners) - apply_to_points(B, corners)
    return float(np.max(np.linalg.norm(difference, axis=1)))


def _read_only(matrix: Matrix) -> Matrix:
    matrix.setflags(write=False)
    return matrix


def _spacing_m(affine: Matrix) -> tuple[float, float, float]:
    norms = np.linalg.norm(affine[:3, :3], axis=0)
    return (float(norms[0]), float(norms[1]), float(norms[2]))


# --------------------------------------------------------------------------------------
# Import result
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ImportedVolume:
    """What an import returns: canonical voxels and geometry, the original geometry, and
    how the import was decided.

    Attributes
    ----------
    data_ijk:
        Canonical voxel array (see the module docstring), ``data_ijk[i, j, k]``.
    affine_ras_m_from_voxel:
        Canonical geometry: maps ``(i, j, k)`` to RAS metres.
    source_format:
        ``nifti`` or ``dicom``.
    original_convention, original_units, original_affine_from_voxel:
        The geometry as the file states it: the affine maps ``(i, j, k)`` to
        ``original_convention`` axes in ``original_units``. For NIfTI that is RAS in the
        header's unit; for DICOM it is LPS in millimetres.
    import_policy:
        The policy that was applied, with every numeric setting made explicit, so the import
        can be repeated exactly.
    import_decisions:
        Each decision taken, with its reason and whether it was automatic.
    metadata:
        Technical source attributes from a fixed allow-list. Keys state their unit where one
        applies. It never holds names, dates, identifiers or free text from the file.
    content_hash:
        :func:`content_hash` of ``data_ijk``; computed on construction.
    """

    data_ijk: NDArray[Any]
    affine_ras_m_from_voxel: Matrix
    source_format: VolumeFormat
    original_convention: AnatomicalConvention
    original_units: SpatialUnit
    original_affine_from_voxel: Matrix
    import_policy: ImportPolicy
    import_decisions: tuple[ImportDecision, ...] = ()
    metadata: dict[str, JsonValue] = field(default_factory=dict)
    content_hash: str = field(init=False)

    def __post_init__(self) -> None:
        data = canonical_voxels(self.data_ijk, affected="imported_volume")
        object.__setattr__(self, "data_ijk", data)
        object.__setattr__(
            self,
            "affine_ras_m_from_voxel",
            _read_only(
                require_affine(self.affine_ras_m_from_voxel, name="affine_ras_m_from_voxel")
            ),
        )
        object.__setattr__(
            self,
            "original_affine_from_voxel",
            _read_only(
                require_affine(self.original_affine_from_voxel, name="original_affine_from_voxel")
            ),
        )
        object.__setattr__(self, "content_hash", content_hash(data))

    @property
    def shape_ijk(self) -> tuple[int, int, int]:
        """Number of voxels along i, j and k."""
        ni, nj, nk = self.data_ijk.shape
        return (int(ni), int(nj), int(nk))

    @property
    def dtype(self) -> str:
        """NumPy dtype name of the voxel array."""
        return str(self.data_ijk.dtype.name)

    @property
    def spacing_m(self) -> tuple[float, float, float]:
        """Voxel spacing along i, j and k in metres."""
        return _spacing_m(self.affine_ras_m_from_voxel)

    def voxel_to_physical(self, indices_ijk: ArrayLike) -> Matrix:
        """Map ``(i, j, k)`` indices, shape ``(3,)`` or ``(N, 3)``, to RAS metres."""
        return apply_to_points(self.affine_ras_m_from_voxel, indices_ijk, name="affine")

    def physical_to_voxel(self, points_ras_m: ArrayLike) -> Matrix:
        """Map RAS-metre points, shape ``(3,)`` or ``(N, 3)``, to continuous indices."""
        return apply_to_points(invert_affine(self.affine_ras_m_from_voxel), points_ras_m)

    def to_volume(
        self,
        *,
        id: str,
        label: str,
        frame: str,
        data_origin: DataOrigin,
        artifact: ArtifactRef,
        created_utc: str,
        revision: int = 1,
    ) -> Volume:
        """Build the :class:`~mri_robot_core.models.Volume` record of this import.

        ``frame`` is ``image_reference`` for the fixed image and ``image_moving:<id>`` for
        an additional sequence. ``artifact`` refers to the stored voxel data. Raises
        ``pydantic.ValidationError`` when a field is not valid.
        """
        return Volume(
            id=id,
            revision=revision,
            label=label,
            frame=frame,
            data_origin=data_origin,
            source_format=self.source_format,
            shape_ijk=self.shape_ijk,
            dtype=self.dtype,
            affine_ras_m_from_voxel=self.affine_ras_m_from_voxel,
            original_convention=self.original_convention,
            original_units=self.original_units,
            original_affine_from_voxel=self.original_affine_from_voxel,
            import_policy=self.import_policy,
            import_decisions=self.import_decisions,
            content_hash=self.content_hash,
            artifact=artifact,
            metadata=self.metadata,
            created_utc=created_utc,
        )

    def to_volume_data(
        self,
        *,
        id: str,
        label: str,
        frame: str,
        data_origin: DataOrigin,
        artifact: ArtifactRef,
        created_utc: str,
        revision: int = 1,
    ) -> VolumeData:
        """Build the volume record and pair it with the voxel array."""
        volume = self.to_volume(
            id=id,
            label=label,
            frame=frame,
            data_origin=data_origin,
            artifact=artifact,
            created_utc=created_utc,
            revision=revision,
        )
        return VolumeData(volume=volume, data_ijk=self.data_ijk)


# --------------------------------------------------------------------------------------
# A volume record with its voxels
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class VolumeData:
    """A :class:`~mri_robot_core.models.Volume` record paired with its voxel array.

    ``data_ijk`` is in core order (``i`` first). On construction the array is brought to
    canonical form and checked against the record: shape, dtype and content hash must all
    match.

    Raises ``CortexNavError(ARTIFACT_CORRUPTED)`` when the array is not the one the record
    describes, and as :func:`canonical_voxels` for an array that cannot be canonical.
    """

    volume: Volume
    data_ijk: NDArray[Any]

    def __post_init__(self) -> None:
        affected = f"volume:{self.volume.id}"
        data = canonical_voxels(self.data_ijk, affected=affected)
        shape = tuple(int(n) for n in data.shape)
        if shape != tuple(self.volume.shape_ijk) or data.dtype.name != self.volume.dtype:
            raise CortexNavError(
                ErrorCode.ARTIFACT_CORRUPTED,
                f"The voxel array has shape {shape} and type {data.dtype.name}, but volume "
                f"{self.volume.id!r} records shape {tuple(self.volume.shape_ijk)} and type "
                f"{self.volume.dtype}.",
                affected,
                details={"array_shape": list(shape), "array_dtype": data.dtype.name},
            )
        actual = content_hash(data)
        if actual != self.volume.content_hash:
            raise CortexNavError(
                ErrorCode.ARTIFACT_CORRUPTED,
                f"The voxel array's content hash {actual[:12]}... differs from the hash "
                f"{self.volume.content_hash[:12]}... recorded for volume {self.volume.id!r}.",
                affected,
                details={"expected": self.volume.content_hash, "actual": actual},
            )
        object.__setattr__(self, "data_ijk", data)

    @property
    def id(self) -> str:
        """The volume's identifier."""
        return self.volume.id

    @property
    def frame(self) -> str:
        """Physical frame of the volume: ``image_reference`` or ``image_moving:<id>``."""
        return self.volume.frame

    @property
    def affine_ras_m_from_voxel(self) -> Matrix:
        """Canonical geometry as a new ``(4, 4)`` array: ``(i, j, k)`` to RAS metres."""
        return self.volume.affine_array()

    @property
    def shape_ijk(self) -> tuple[int, int, int]:
        """Number of voxels along i, j and k."""
        return self.volume.shape_ijk

    @property
    def spacing_m(self) -> tuple[float, float, float]:
        """Voxel spacing along i, j and k in metres."""
        return self.volume.spacing_m

    def voxel_to_physical(self, indices_ijk: ArrayLike) -> Matrix:
        """Map ``(i, j, k)`` indices, shape ``(3,)`` or ``(N, 3)``, to RAS metres in ``frame``."""
        return apply_to_points(self.affine_ras_m_from_voxel, indices_ijk, name="affine")

    def physical_to_voxel(self, points_ras_m: ArrayLike) -> Matrix:
        """Map RAS-metre points in ``frame`` to continuous ``(i, j, k)`` indices."""
        return apply_to_points(invert_affine(self.affine_ras_m_from_voxel), points_ras_m)


# --------------------------------------------------------------------------------------
# Lossless storage of the voxel array
# --------------------------------------------------------------------------------------


def save_data_ijk(path: str | Path, data_ijk: ArrayLike) -> None:
    """Write a canonical voxel array to ``path`` in NumPy's ``.npy`` format, without pickle.

    The file holds the exact values, dtype and shape in core order. Its bytes depend only on
    the array, so equal arrays give equal files. Geometry is not stored here; it lives in
    the :class:`~mri_robot_core.models.Volume` record.
    """
    data = canonical_voxels(data_ijk, affected="data_ijk")
    with Path(path).open("wb") as handle:
        np.save(handle, data, allow_pickle=False)


def load_data_ijk(path: str | Path) -> NDArray[Any]:
    """Read a voxel array written by :func:`save_data_ijk` and return it in canonical form.

    Raises ``CortexNavError(ARTIFACT_MISSING)`` when the file does not exist and
    ``CortexNavError(ARTIFACT_CORRUPTED)`` when it is not a readable array file.
    """
    source = Path(path)
    if not source.is_file():
        raise CortexNavError(
            ErrorCode.ARTIFACT_MISSING,
            "The stored voxel array file does not exist.",
            "data_ijk",
        )
    try:
        with source.open("rb") as handle:
            array = np.load(handle, allow_pickle=False)
    except (OSError, ValueError, EOFError) as exc:
        raise CortexNavError(
            ErrorCode.ARTIFACT_CORRUPTED,
            f"The stored voxel array file cannot be read: {exc}.",
            "data_ijk",
        ) from exc
    return canonical_voxels(array, affected="data_ijk")
