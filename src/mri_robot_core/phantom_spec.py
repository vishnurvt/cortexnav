"""The demonstration phantom's known design, as validated data.

The phantom is a physical object whose geometry is known by construction: a solid ellipsoid
on a base plate, MR-visible fiducial markers just under its surface, small target beads
inside it, and internal structures that differ between its left and right halves. This
module loads that design from ``fixtures/manifests/phantom_default.json`` and checks it.

Everything here is expressed in the ``phantom`` frame: right-handed, metres, origin at the
centre of the ellipsoid, +x the phantom's right, +y its front, +z its top. The frame belongs
to the object. It is not an anatomical frame and no anatomical axis change ever applies to
it.

The design is knowledge about the object, the same knowledge a user of a real phantom has
from its drawing, so application code may read it. It says nothing about where the phantom
appears in any image; that is ground truth and lives only in the oracle files written by
the fixture generator.

This module contains no image code and depends only on the core's models and coordinate
algebra, so that the tracking renderer, the navigation geometry and the robot scene can all
import it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Final, Literal

import numpy as np
from numpy.typing import ArrayLike
from pydantic import ConfigDict, Field, ValidationError, model_validator
from typing_extensions import Self

from mri_robot_core.coordinates import Matrix, require_finite, rotation_from_euler_xyz
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import (
    FRAME_PHANTOM,
    CoreModel,
    Fiducial,
    Identifier,
    Label,
    Point,
    PositiveFloat,
    Revision,
    Text,
    UnitInterval,
    Vector3,
)

__all__ = [
    "MAX_FIDUCIAL_DEPTH_M",
    "MIN_FIDUCIALS",
    "MIN_FIDUCIALS_PER_SIDE",
    "MIN_FIDUCIAL_SPREAD_M",
    "MIN_MARKER_COVER_M",
    "MIN_MIRROR_DISTANCE_M",
    "MIN_TARGETS",
    "PHANTOM_SCHEMA",
    "InternalStructure",
    "MarkerDesign",
    "PhantomBasePlate",
    "PhantomBody",
    "PhantomFiducial",
    "PhantomSpec",
    "PhantomTarget",
    "Signal",
    "default_phantom_spec_path",
    "load_phantom_spec",
    "shape_gauge",
]

PHANTOM_SCHEMA: Final = "cortexnav.phantom"
"""Value of the manifest's ``schema`` field."""

MIN_FIDUCIALS: Final = 8
"""Fewest registration fiducials a phantom design may have."""

MIN_TARGETS: Final = 20
"""Fewest independent evaluation targets a phantom design may have."""

MIN_MARKER_COVER_M: Final = 0.001
"""Least thickness of body material that must cover every marker and bead (1 mm)."""

MAX_FIDUCIAL_DEPTH_M: Final = 0.02
"""A fiducial marker's centre must lie within this distance of the surface (20 mm)."""

MIN_FIDUCIAL_SPREAD_M: Final = 0.015
"""Least RMS extent of the fiducials along their thinnest direction (15 mm). It is the
smallest singular value of the centred fiducial positions divided by the square root of
their number; a coplanar set has zero."""

MIN_MIRROR_DISTANCE_M: Final = 0.008
"""Least distance between any fiducial and the left/right mirror image of any fiducial
(8 mm). With it, a mirrored image cannot be mistaken for the phantom."""

MIN_FIDUCIALS_PER_SIDE: Final = 3
"""Fewest fiducials on each of the left (x < 0) and right (x > 0) halves."""

_PositiveTriple = tuple[PositiveFloat, PositiveFloat, PositiveFloat]


def _points(points_m: ArrayLike) -> Matrix:
    """Return points as a finite ``(N, 3)`` array (a single point becomes one row)."""
    array = np.atleast_2d(require_finite(points_m, name="points_m"))
    if array.ndim != 2 or array.shape[1] != 3:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"points_m has shape {array.shape}; expected (3,) or (N, 3).",
            "points_m",
        )
    return array


class Signal(CoreModel):
    """Relative MR signal of a material in the two simulated contrasts, each from 0 to 1.

    ``t1`` is the signal in the T1-like image and ``t2`` in the T2-like image. The same
    material has both, which is the known relationship between the two modalities.
    """

    t1: UnitInterval
    t2: UnitInterval

    def value(self, modality: Literal["t1", "t2"]) -> float:
        """The signal in one modality."""
        return self.t1 if modality == "t1" else self.t2


class PhantomBody(CoreModel):
    """The solid ellipsoid body, centred on the phantom origin with axes along x, y, z."""

    id: Identifier
    kind: Literal["ellipsoid"]
    semi_axes_m: _PositiveTriple
    signal: Signal

    def gauge(self, points_m: ArrayLike) -> Matrix:
        """Return ``sqrt((x/a)^2 + (y/b)^2 + (z/c)^2)`` for each point: 0 at the centre,
        1 on the surface, above 1 outside. Dimensionless; one value per point."""
        scaled = _points(points_m) / np.array(self.semi_axes_m)
        gauge: Matrix = np.linalg.norm(scaled, axis=1)
        return gauge

    def contains(self, points_m: ArrayLike) -> np.ndarray:
        """True for each point inside or on the surface."""
        inside: np.ndarray = self.gauge(points_m) <= 1.0
        return inside

    def depth_bounds_m(self, points_m: ArrayLike) -> tuple[Matrix, Matrix]:
        """Return a lower and an upper bound on each point's depth below the surface, metres.

        The depth is the distance from an interior point to the nearest surface point. The
        gauge changes by at most ``1 / min(semi_axes)`` and at least ``1 / max(semi_axes)``
        per metre, so the depth lies between ``(1 - gauge) * min(semi_axes)`` and
        ``(1 - gauge) * max(semi_axes)``. Both are negative for a point outside. The exact
        distance belongs to the navigation geometry; these bounds are enough to check a
        design.
        """
        margin = 1.0 - self.gauge(points_m)
        return margin * min(self.semi_axes_m), margin * max(self.semi_axes_m)


class PhantomBasePlate(CoreModel):
    """The flat base plate under the body: a box with sides along x, y, z.

    ``size_m`` holds the full side lengths. The plate is centred under the origin and its
    top face is at ``top_z_m`` (negative: below the origin). It gives no MR signal.
    """

    id: Identifier
    kind: Literal["box"]
    size_m: _PositiveTriple
    top_z_m: Annotated[float, Field(allow_inf_nan=False, strict=True)]

    @property
    def center_m(self) -> tuple[float, float, float]:
        """Centre of the box in the phantom frame, metres."""
        return (0.0, 0.0, self.top_z_m - self.size_m[2] / 2.0)


class MarkerDesign(CoreModel):
    """A kind of spherical inclusion: its radius in metres and its MR signal."""

    radius_m: PositiveFloat
    signal: Signal


class PhantomFiducial(CoreModel):
    """A registration fiducial: the centre of an MR-visible marker, in the phantom frame."""

    id: Identifier
    label: Label
    position_m: Vector3

    @property
    def side(self) -> Literal["left", "right"]:
        """Which half of the phantom the marker is in: ``right`` for x > 0."""
        return "right" if self.position_m[0] > 0.0 else "left"


class PhantomTarget(CoreModel):
    """An independent evaluation target: the centre of a target bead, in the phantom frame.

    Targets measure error. They are never used to fit a registration.
    """

    id: Identifier
    label: Label
    position_m: Vector3


class InternalStructure(CoreModel):
    """An internal structure of the body.

    ``shape`` is ``ellipsoid``, ``box`` or ``cylinder`` (axis along the structure's own z).
    ``half_extents_m`` are the half-sizes along the structure's own x, y and z; for a
    cylinder the first two are its radius and must be equal. ``rotation_euler_xyz_rad``
    turns the structure's axes into the phantom's:
    ``R_phantom_from_structure = Rz(rz) @ Ry(ry) @ Rx(rx)``.
    """

    id: Identifier
    label: Label
    shape: Literal["ellipsoid", "box", "cylinder"]
    center_m: Vector3
    half_extents_m: _PositiveTriple
    rotation_euler_xyz_rad: Vector3
    signal: Signal

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.shape == "cylinder" and self.half_extents_m[0] != self.half_extents_m[1]:
            raise ValueError("a cylinder's first two half extents are its radius and must be equal")
        return self

    def rotation_phantom_from_structure(self) -> Matrix:
        """The 3x3 rotation that maps the structure's own axes into the phantom frame."""
        return rotation_from_euler_xyz(*self.rotation_euler_xyz_rad)

    @property
    def bounding_radius_m(self) -> float:
        """Radius of a sphere about ``center_m`` that contains the whole structure."""
        half = np.array(self.half_extents_m)
        if self.shape == "ellipsoid":
            return float(half.max())
        if self.shape == "cylinder":
            return float(np.hypot(half[0], half[2]))
        return float(np.linalg.norm(half))

    def gauge(self, points_m: ArrayLike) -> Matrix:
        """Return the structure's gauge at each phantom-frame point: at most 1 inside.

        With ``q`` the point in the structure's own axes divided by ``half_extents_m``, the
        gauge is ``|q|`` for an ellipsoid, ``max(|q_x|, |q_y|, |q_z|)`` for a box and
        ``max(sqrt(q_x^2 + q_y^2), |q_z|)`` for a cylinder. Dimensionless.
        """
        local = (
            _points(points_m) - np.array(self.center_m)
        ) @ self.rotation_phantom_from_structure()
        return shape_gauge(self.shape, local / np.array(self.half_extents_m))


def shape_gauge(shape: Literal["ellipsoid", "box", "cylinder"], q: Matrix) -> Matrix:
    """Gauge of normalised local coordinates ``q`` (``(..., 3)``): at most 1 inside the shape.

    Each gauge is a norm, and none exceeds the Euclidean norm of ``q``, so a gauge changes
    by at most the Euclidean distance moved in ``q``.
    """
    if shape == "ellipsoid":
        result: Matrix = np.linalg.norm(q, axis=-1)
    elif shape == "box":
        result = np.max(np.abs(q), axis=-1)
    else:
        result = np.maximum(np.hypot(q[..., 0], q[..., 1]), np.abs(q[..., 2]))
    return result


def _pairwise_min(a: Matrix, b: Matrix | None = None) -> float:
    """Smallest distance between two different points of ``a``, or between ``a`` and ``b``."""
    other = a if b is None else b
    distances = np.linalg.norm(a[:, None, :] - other[None, :, :], axis=2)
    if b is None:
        distances = distances + np.diag(np.full(len(a), np.inf))
    return float(distances.min())


class PhantomSpec(CoreModel):
    """The phantom design. Loading it validates it.

    Checks, each with its limit as a module constant:

    * at least :data:`MIN_FIDUCIALS` fiducials and :data:`MIN_TARGETS` targets, with ids
      unique across fiducials, targets and structures;
    * every fiducial marker is wholly inside the body under at least
      :data:`MIN_MARKER_COVER_M` of material, and within :data:`MAX_FIDUCIAL_DEPTH_M` of the
      surface;
    * the fiducials are not coplanar (:data:`MIN_FIDUCIAL_SPREAD_M`), have at least three
      markers on each side, and are not left/right symmetric
      (:data:`MIN_MIRROR_DISTANCE_M`);
    * every target bead and every structure is wholly inside the body, and no marker, bead
      or structure overlaps a fiducial marker.
    """

    model_config = ConfigDict(populate_by_name=True)

    schema_name: Annotated[Literal["cortexnav.phantom"], Field(alias="schema")] = PHANTOM_SCHEMA
    schema_version: Literal[1] = 1
    id: Identifier
    revision: Revision
    description: Text
    frame: Literal["phantom"] = FRAME_PHANTOM
    body: PhantomBody
    base_plate: PhantomBasePlate
    fiducial_marker: MarkerDesign
    fiducials: tuple[PhantomFiducial, ...]
    target_marker: MarkerDesign
    targets: tuple[PhantomTarget, ...]
    structures: tuple[InternalStructure, ...]

    @model_validator(mode="after")
    def _check(self) -> Self:
        if len(self.fiducials) < MIN_FIDUCIALS:
            raise ValueError(f"a phantom needs at least {MIN_FIDUCIALS} fiducials")
        if len(self.targets) < MIN_TARGETS:
            raise ValueError(f"a phantom needs at least {MIN_TARGETS} evaluation targets")
        ids = [
            *(item.id for item in self.fiducials),
            *(item.id for item in self.targets),
            *(item.id for item in self.structures),
        ]
        duplicates = sorted({item for item in ids if ids.count(item) > 1})
        if duplicates:
            raise ValueError(f"ids must be unique; repeated: {', '.join(duplicates)}")
        self._check_fiducials()
        self._check_inclusions()
        return self

    def _check_fiducials(self) -> None:
        positions = self.fiducial_positions_m()
        radius = self.fiducial_marker.radius_m
        lower, upper = self.body.depth_bounds_m(positions)
        for fiducial, low, high in zip(self.fiducials, lower, upper, strict=True):
            if low < radius + MIN_MARKER_COVER_M:
                raise ValueError(
                    f"fiducial {fiducial.id} is too close to the surface: its marker needs "
                    f"{(radius + MIN_MARKER_COVER_M) * 1000:.1f} mm of depth and has at least "
                    f"{low * 1000:.2f} mm"
                )
            if high > MAX_FIDUCIAL_DEPTH_M:
                raise ValueError(
                    f"fiducial {fiducial.id} may be {high * 1000:.1f} mm below the surface; "
                    f"fiducials lie within {MAX_FIDUCIAL_DEPTH_M * 1000:.0f} mm of it"
                )
        if _pairwise_min(positions) < 2.0 * radius:
            raise ValueError("two fiducial markers overlap")
        centred = positions - positions.mean(axis=0)
        spread = float(np.linalg.svd(centred, compute_uv=False)[-1] / np.sqrt(len(positions)))
        if spread < MIN_FIDUCIAL_SPREAD_M:
            raise ValueError(
                f"the fiducials are too close to one plane: their thinnest RMS extent is "
                f"{spread * 1000:.1f} mm, below {MIN_FIDUCIAL_SPREAD_M * 1000:.0f} mm"
            )
        right = int(np.count_nonzero(positions[:, 0] > 0.0))
        if min(right, len(positions) - right) < MIN_FIDUCIALS_PER_SIDE:
            raise ValueError(
                f"each side needs at least {MIN_FIDUCIALS_PER_SIDE} fiducials; there are "
                f"{right} on the right and {len(positions) - right} on the left"
            )
        mirrored = positions * np.array([-1.0, 1.0, 1.0])
        if _pairwise_min(mirrored, positions) < MIN_MIRROR_DISTANCE_M:
            raise ValueError(
                "the fiducials are too close to left/right symmetric: a mirrored marker "
                f"would lie within {MIN_MIRROR_DISTANCE_M * 1000:.0f} mm of a real one"
            )

    def _check_inclusions(self) -> None:
        fiducials = self.fiducial_positions_m()
        targets = self.target_positions_m()
        bead = self.target_marker.radius_m
        lower, _ = self.body.depth_bounds_m(targets)
        for target, low in zip(self.targets, lower, strict=True):
            if low < bead + MIN_MARKER_COVER_M:
                raise ValueError(f"target {target.id} is not wholly inside the body")
        if _pairwise_min(targets) < 2.0 * bead:
            raise ValueError("two target beads overlap")
        if _pairwise_min(targets, fiducials) < bead + self.fiducial_marker.radius_m:
            raise ValueError("a target bead overlaps a fiducial marker")
        smallest = min(self.body.semi_axes_m)
        for structure in self.structures:
            centre = np.array(structure.center_m)
            reach = float(self.body.gauge(centre)[0]) + structure.bounding_radius_m / smallest
            if reach > 1.0:
                raise ValueError(f"structure {structure.id} is not wholly inside the body")
            clearance = np.linalg.norm(fiducials - centre, axis=1).min()
            if clearance < structure.bounding_radius_m + self.fiducial_marker.radius_m:
                raise ValueError(f"structure {structure.id} overlaps a fiducial marker")

    # ------------------------------------------------------------------------------
    # Access
    # ------------------------------------------------------------------------------

    def fiducial_positions_m(self) -> Matrix:
        """Fiducial marker centres as an ``(N, 3)`` array in the phantom frame, metres."""
        return np.array([item.position_m for item in self.fiducials], dtype=np.float64)

    def target_positions_m(self) -> Matrix:
        """Target bead centres as an ``(N, 3)`` array in the phantom frame, metres."""
        return np.array([item.position_m for item in self.targets], dtype=np.float64)

    def fiducial(self, fiducial_id: str) -> PhantomFiducial:
        """Return the fiducial with this id; ``CortexNavError(NOT_FOUND)`` when absent."""
        for item in self.fiducials:
            if item.id == fiducial_id:
                return item
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"The phantom design has no fiducial {fiducial_id!r}.",
            f"phantom_fiducial:{fiducial_id}",
        )

    def target(self, target_id: str) -> PhantomTarget:
        """Return the target with this id; ``CortexNavError(NOT_FOUND)`` when absent."""
        for item in self.targets:
            if item.id == target_id:
                return item
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"The phantom design has no target {target_id!r}.",
            f"phantom_target:{target_id}",
        )

    def fiducial_points(self) -> tuple[Fiducial, ...]:
        """The fiducials as core :class:`~mri_robot_core.models.Fiducial` records in the
        ``phantom`` frame, with provenance ``phantom_design``: the phantom side of a
        fiducial pair."""
        return tuple(
            Fiducial(
                id=item.id,
                label=item.label,
                frame=FRAME_PHANTOM,
                position_m=item.position_m,
                provenance="phantom_design",
            )
            for item in self.fiducials
        )

    def target_points(self) -> tuple[Point, ...]:
        """The evaluation targets as core :class:`~mri_robot_core.models.Point` records in
        the ``phantom`` frame."""
        return tuple(
            Point(id=item.id, label=item.label, frame=FRAME_PHANTOM, position_m=item.position_m)
            for item in self.targets
        )


def default_phantom_spec_path() -> Path:
    """Path of ``fixtures/manifests/phantom_default.json`` in the source tree."""
    return Path(__file__).resolve().parents[2] / "fixtures" / "manifests" / "phantom_default.json"


def load_phantom_spec(path: str | Path | None = None) -> PhantomSpec:
    """Load and validate a phantom design manifest; without a path, the default one.

    Raises ``CortexNavError(NOT_FOUND)`` when the file cannot be read and
    ``CortexNavError(INVALID_INPUT)`` naming the first problem when it does not validate.
    """
    source = default_phantom_spec_path() if path is None else Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"The phantom design manifest {source.name} cannot be read: {type(exc).__name__}.",
            "phantom_spec",
            action="Check the path of the phantom design manifest.",
        ) from exc
    try:
        return PhantomSpec.model_validate_json(text)
    except ValidationError as exc:
        first = exc.errors()[0]
        field = ".".join(str(part) for part in first["loc"]) or "document"
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The phantom design manifest {source.name} is not valid: {field}: {first['msg']} "
            f"({exc.error_count()} problem(s) in total).",
            f"phantom_spec.{field}",
        ) from exc
