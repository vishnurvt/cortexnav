"""Navigation geometry: from an internal target to an external standoff pose.

The robot never goes to the target. It goes to a pose outside the phantom from which the
pointer points at the target. This module computes that pose from the known phantom surface,
and holds the surface models and the independent error measures used to check the result.
The procedure and its rules are described in ``docs/navigation.md``.

Conventions: metres and radians, right-handed frames, ``T_A_from_B`` for column vectors.
Every point, direction, ray and surface names its frame; mixing frames raises
``CortexNavError(FRAME_MISMATCH)``.

This is navigation and coordinate transfer. It is not surgical trajectory generation.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Annotated, Final, Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import AfterValidator, Field, model_validator
from typing_extensions import Self

from mri_robot_core.coordinates import (
    Matrix,
    apply_to_points,
    apply_to_vectors,
    invert_rigid,
    make_rigid,
    orthonormalize_rotation,
    require_rotation,
    transform_delta,
)
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import (
    DEFAULT_STANDOFF_M,
    FRAME_BASE_LINK,
    FRAME_PHANTOM,
    FRAME_POINTER_TIP,
    FRAME_TOOL0,
    ApproachPose,
    CoreModel,
    Count,
    FiniteFloat,
    Identifier,
    Matrix3x3,
    NonNegativeFloat,
    PhysicalFrameId,
    Point,
    PositiveFloat,
    Ray,
    Transform,
    UnitVector3,
    Vector3,
)

__all__ = [
    "DEFAULT_MESH_MAX_DEVIATION_M",
    "DEFAULT_MIN_ELEVATION_RAD",
    "DIRECTION_NORM_ATOL",
    "GEOMETRY_ID_BASE_PLATE",
    "GEOMETRY_ID_MARKER_BOARD",
    "GEOMETRY_ID_PHANTOM_BODY",
    "GEOMETRY_ID_TABLE",
    "ROLL_DEGENERATE_SINE",
    "SURFACE_ATOL_M",
    "ApproachComputation",
    "ApproachDirection",
    "BoxSurface",
    "CompositeSurface",
    "ConvexSurface",
    "EllipsoidSurface",
    "EndpointError",
    "PhantomSurfaces",
    "ReachEnvelope",
    "SurfaceHit",
    "SurfaceModel",
    "SurfacePoint",
    "TriangleMesh",
    "WorkspaceReport",
    "check_workspace",
    "compute_approach",
    "default_approach_direction",
    "distance_to_ray_m",
    "pointer_orientation",
    "pointer_ray",
    "pointing_error_m",
    "tcp_endpoint_error",
    "transform_approach",
]

GEOMETRY_ID_TABLE: Final = "table"
GEOMETRY_ID_PHANTOM_BODY: Final = "phantom_body"
GEOMETRY_ID_BASE_PLATE: Final = "phantom_base_plate"
GEOMETRY_ID_MARKER_BOARD: Final = "phantom_marker_board"
"""Geometry ids shared by the frame system, the planning scene and the display."""

SURFACE_ATOL_M: Final = 1e-9
"""A point within one nanometre of a surface counts as lying on it."""

DIRECTION_NORM_ATOL: Final = 1e-6
"""Allowed deviation of a user-supplied direction's length from 1 before it is refused."""

DEFAULT_MIN_ELEVATION_RAD: Final = math.radians(45.0)
"""Lowest elevation of an automatically chosen approach above the phantom's x-y plane."""

ROLL_DEGENERATE_SINE: Final = 0.1
"""Below this sine of the angle between the pointing axis and phantom +x (about 5.7
degrees), the roll reference changes from phantom +x to phantom +y."""

DEFAULT_MESH_MAX_DEVIATION_M: Final = 0.0005
"""Default bound on how far a collision mesh may lie outside the true surface."""

_MAX_SUBDIVISIONS: Final = 6


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------


def _require_frame(actual: str, expected: str, affected: str) -> None:
    if actual != expected:
        raise CortexNavError(
            ErrorCode.FRAME_MISMATCH,
            f"{affected} is expressed in {actual!r}, but {expected!r} is required here.",
            affected,
            details={"expected": expected, "got": actual},
        )


def _unit(vector: Matrix) -> Matrix:
    result: Matrix = vector / float(np.linalg.norm(vector)) + 0.0
    return result


def _rows(array: Matrix) -> tuple[tuple[float, float, float], ...]:
    return tuple((float(a), float(b), float(c)) for a, b, c in array + 0.0)


# --------------------------------------------------------------------------------------
# Surface records
# --------------------------------------------------------------------------------------


class SurfacePoint(CoreModel):
    """A point on a surface with the outward unit normal there, both in ``frame``."""

    frame: PhysicalFrameId
    surface_id: Identifier
    position_m: Vector3
    outward_normal: UnitVector3


class SurfaceHit(SurfacePoint):
    """Where a ray leaves a solid. ``distance_m`` is measured from the ray's origin."""

    distance_m: NonNegativeFloat


class TriangleMesh(CoreModel):
    """A closed triangle mesh in ``frame``, metres, triangles counter-clockwise from outside.

    The mesh encloses the true surface: no point of the solid lies outside it.
    ``max_deviation_m`` bounds how far any point of the mesh lies outside the true surface.
    A collision check against the mesh is therefore conservative by at most that amount.
    """

    frame: PhysicalFrameId
    vertices_m: tuple[Vector3, ...]
    triangles: tuple[tuple[Count, Count, Count], ...]
    max_deviation_m: NonNegativeFloat

    @model_validator(mode="after")
    def _check(self) -> Self:
        count = len(self.vertices_m)
        if count < 4 or len(self.triangles) < 4:
            raise ValueError("a closed mesh needs at least four vertices and four triangles")
        if any(max(t) >= count or len(set(t)) != 3 for t in self.triangles):
            raise ValueError("every triangle needs three different, existing vertices")
        return self

    def vertex_array(self) -> Matrix:
        """Vertices as an ``(N, 3)`` ``float64`` array in metres."""
        return np.array(self.vertices_m, dtype=np.float64)

    def triangle_array(self) -> NDArray[np.int64]:
        """Vertex indices as an ``(M, 3)`` integer array."""
        return np.array(self.triangles, dtype=np.int64)


class SurfaceModel(Protocol):
    """What every surface model offers. Points and rays must be in the model's frame."""

    @property
    def id(self) -> str:
        """Geometry id."""
        ...

    @property
    def frame(self) -> str:
        """Frame in which the solid is described."""
        ...

    def signed_distance_m(self, point: Point) -> float:
        """Distance to the surface in metres, negative inside."""
        ...

    def contains(self, point: Point) -> bool:
        """True inside or on the surface (within :data:`SURFACE_ATOL_M`)."""
        ...

    def ray_exit(self, ray: Ray) -> SurfaceHit | None:
        """Where the ray leaves the solid, or ``None`` when it never meets it."""
        ...

    def mesh(self, max_deviation_m: float = DEFAULT_MESH_MAX_DEVIATION_M) -> TriangleMesh:
        """An enclosing triangle mesh within ``max_deviation_m`` of the true surface."""
        ...


class _ConvexSolid(CoreModel, ABC):
    """Shared behaviour of the convex solids. A line meets one in at most one interval."""

    id: Identifier
    frame: PhysicalFrameId = FRAME_PHANTOM

    @abstractmethod
    def _nearest(self, xyz: Matrix) -> tuple[Matrix, Matrix, float]:
        """Nearest surface point, outward unit normal there, and signed distance."""

    @abstractmethod
    def _interval(self, origin: Matrix, direction: Matrix) -> tuple[float, float] | None:
        """Parameters ``(enter, exit)`` where the infinite line is inside the solid."""

    @abstractmethod
    def _normal_at_exit(self, origin: Matrix, direction: Matrix, distance: float) -> Matrix:
        """Outward unit normal where the line leaves the solid."""

    @abstractmethod
    def mesh(self, max_deviation_m: float = DEFAULT_MESH_MAX_DEVIATION_M) -> TriangleMesh:
        """Enclosing triangle mesh; see :class:`SurfaceModel`."""

    def signed_distance_m(self, point: Point) -> float:
        """Exact Euclidean distance to the surface in metres, negative inside."""
        _require_frame(point.frame, self.frame, f"point:{point.id}")
        return self._nearest(point.as_array())[2]

    def contains(self, point: Point) -> bool:
        """True inside or on the surface (within :data:`SURFACE_ATOL_M`)."""
        return self.signed_distance_m(point) <= SURFACE_ATOL_M

    def nearest_surface_point(self, point: Point) -> SurfacePoint:
        """The surface point closest to ``point``. Ties are resolved deterministically."""
        _require_frame(point.frame, self.frame, f"point:{point.id}")
        position, normal, _ = self._nearest(point.as_array())
        return SurfacePoint(
            frame=self.frame, surface_id=self.id, position_m=position, outward_normal=normal
        )

    def line_interval_m(self, ray: Ray) -> tuple[float, float] | None:
        """Signed distances along the ray's line where it enters and leaves the solid.

        Negative values lie behind the ray's origin. A tangent line gives two equal values
        for a curved surface. ``None`` means the line misses.
        """
        _require_frame(ray.frame, self.frame, "ray")
        return self._interval(np.array(ray.origin_m), np.array(ray.direction))

    def ray_exit(self, ray: Ray) -> SurfaceHit | None:
        """Where the ray leaves the solid.

        From an origin on the boundary, a direction pointing outward leaves at distance 0
        and one pointing inward leaves on the far side. A ray that starts outside and hits
        the solid reports where it comes out again, not where it goes in.
        """
        interval = self.line_interval_m(ray)
        if interval is None or interval[1] < -SURFACE_ATOL_M:
            return None
        return self._hit(ray, max(interval[1], 0.0))

    def _hit(self, ray: Ray, distance: float) -> SurfaceHit:
        origin, direction = np.array(ray.origin_m), np.array(ray.direction)
        return SurfaceHit(
            frame=self.frame,
            surface_id=self.id,
            position_m=origin + distance * direction,
            outward_normal=self._normal_at_exit(origin, direction, distance),
            distance_m=distance,
        )


class EllipsoidSurface(_ConvexSolid):
    """A solid ellipsoid with axes along its frame's axes.

    ``semi_axes_m`` are the half-lengths along x, y and z, and may all differ.
    """

    kind: Literal["ellipsoid"] = "ellipsoid"
    semi_axes_m: tuple[PositiveFloat, PositiveFloat, PositiveFloat]
    center_m: Vector3 = (0.0, 0.0, 0.0)

    def _nearest(self, xyz: Matrix) -> tuple[Matrix, Matrix, float]:
        axes = np.array(self.semi_axes_m)
        local = xyz - np.array(self.center_m)
        nearest = np.copysign(_nearest_on_ellipsoid(axes, np.abs(local)), local + 0.0)
        normal = _unit(nearest / axes**2)
        distance = float(np.linalg.norm(local - nearest))
        inside = float(np.sum((local / axes) ** 2)) <= 1.0
        return nearest + np.array(self.center_m), normal, -distance if inside else distance

    def _interval(self, origin: Matrix, direction: Matrix) -> tuple[float, float] | None:
        # In coordinates divided by the semi-axes the ellipsoid is the unit sphere. Working
        # from the point of closest approach avoids the cancellation of the textbook formula.
        axes = np.array(self.semi_axes_m)
        w = (origin - np.array(self.center_m)) / axes
        u = direction / axes
        uu = float(u @ u)
        middle = -float(w @ u) / uu
        closest = w + middle * u
        margin = 1.0 - float(closest @ closest)
        if margin < -1e-12:
            return None
        half = math.sqrt(max(margin, 0.0) / uu)
        return middle - half, middle + half

    def _normal_at_exit(self, origin: Matrix, direction: Matrix, distance: float) -> Matrix:
        local = origin + distance * direction - np.array(self.center_m)
        return _unit(local / np.array(self.semi_axes_m) ** 2)

    def mesh(self, max_deviation_m: float = DEFAULT_MESH_MAX_DEVIATION_M) -> TriangleMesh:
        """Circumscribed icosphere mesh.

        A subdivided icosahedron is scaled until every face plane is at least 1 from the
        origin, so it encloses the unit sphere, then stretched by the semi-axes, which keeps
        it enclosing. A vertex sits at radius ``r >= 1`` in unit-sphere coordinates, so no
        mesh point is further than ``(r - 1) * max(semi_axes)`` from the true surface. The
        coarsest subdivision within ``max_deviation_m`` is used.
        """
        limit = _require_deviation(max_deviation_m)
        axes = np.array(self.semi_axes_m)
        for level in range(_MAX_SUBDIVISIONS + 1):
            vertices, triangles, radius = _circumscribed_icosphere(level)
            bound = (radius - 1.0) * float(axes.max())
            if bound <= limit:
                return TriangleMesh(
                    frame=self.frame,
                    vertices_m=_rows(vertices * axes + np.array(self.center_m)),
                    triangles=triangles,
                    max_deviation_m=bound,
                )
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The finest mesh deviates by {bound:.3g} m, more than the requested {limit:.3g} m.",
            "max_deviation_m",
            action="Ask for a larger maximum deviation.",
        )


def _check_rotation(value: Matrix3x3) -> Matrix3x3:
    try:
        require_rotation(value, name="rotation")
    except CortexNavError as exc:
        raise ValueError(exc.message) from exc
    return value


class BoxSurface(_ConvexSolid):
    """A solid box.

    ``size_m`` holds the full side lengths along the box's own axes and ``center_m`` its
    centre in ``frame``. ``rotation`` maps box axes into ``frame`` (its columns are the box
    axes); the default is aligned with the frame.
    """

    kind: Literal["box"] = "box"
    size_m: tuple[PositiveFloat, PositiveFloat, PositiveFloat]
    center_m: Vector3 = (0.0, 0.0, 0.0)
    rotation: Annotated[Matrix3x3, AfterValidator(_check_rotation)] = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )

    def _local(self, xyz: Matrix) -> Matrix:
        result: Matrix = np.array(self.rotation).T @ (xyz - np.array(self.center_m))
        return result

    def _nearest(self, xyz: Matrix) -> tuple[Matrix, Matrix, float]:
        half = np.array(self.size_m) / 2.0
        local = self._local(xyz)
        excess = np.abs(local) - half
        # Ties go to the last axis, and a zero coordinate to the positive side.
        axis = 2 - int(np.argmax(excess[::-1]))
        normal = np.zeros(3)
        normal[axis] = math.copysign(1.0, local[axis] + 0.0)
        if excess[axis] <= 0.0:
            nearest = local.copy()
            nearest[axis] = normal[axis] * half[axis]
            distance = float(excess[axis])
        else:
            nearest = np.clip(local, -half, half)
            distance = float(np.linalg.norm(local - nearest))
        R = np.array(self.rotation)
        return R @ nearest + np.array(self.center_m), _unit(R @ normal), distance

    def _slabs(self, origin: Matrix, direction: Matrix) -> tuple[Matrix, Matrix] | None:
        """Entry and exit parameters for each of the three pairs of faces."""
        half = np.array(self.size_m) / 2.0
        local = self._local(origin)
        along = np.array(self.rotation).T @ direction
        enter, leave = np.full(3, -np.inf), np.full(3, np.inf)
        for axis in range(3):
            if abs(along[axis]) < 1e-15:
                if abs(local[axis]) > half[axis] + SURFACE_ATOL_M:
                    return None
                continue
            first = (-half[axis] - local[axis]) / along[axis]
            second = (half[axis] - local[axis]) / along[axis]
            enter[axis], leave[axis] = min(first, second), max(first, second)
        return enter, leave

    def _interval(self, origin: Matrix, direction: Matrix) -> tuple[float, float] | None:
        slabs = self._slabs(origin, direction)
        if slabs is None:
            return None
        enter, leave = float(slabs[0].max()), float(slabs[1].min())
        if enter > leave + SURFACE_ATOL_M:
            return None
        return min(enter, leave), leave

    def _normal_at_exit(self, origin: Matrix, direction: Matrix, distance: float) -> Matrix:
        slabs = self._slabs(origin, direction)
        assert slabs is not None, "the normal is only asked for where the line meets the box"
        axis = int(np.argmin(slabs[1]))
        R = np.array(self.rotation)
        along = float(R[:, axis] @ direction)
        return _unit(R[:, axis] * math.copysign(1.0, along))

    def mesh(self, max_deviation_m: float = DEFAULT_MESH_MAX_DEVIATION_M) -> TriangleMesh:
        """The exact surface as twelve triangles; the deviation is zero."""
        _require_deviation(max_deviation_m)
        half = np.array(self.size_m) / 2.0
        corners = np.array(
            [[(i & 1) * 2 - 1, (i >> 1 & 1) * 2 - 1, (i >> 2 & 1) * 2 - 1] for i in range(8)]
        )
        vertices = (corners * half) @ np.array(self.rotation).T + np.array(self.center_m)
        quads = (
            (0, 4, 6, 2),
            (1, 3, 7, 5),
            (0, 1, 5, 4),
            (2, 6, 7, 3),
            (0, 2, 3, 1),
            (4, 5, 7, 6),
        )
        triangles = tuple(t for a, b, c, d in quads for t in ((a, b, c), (a, c, d)))
        return TriangleMesh(
            frame=self.frame, vertices_m=_rows(vertices), triangles=triangles, max_deviation_m=0.0
        )


ConvexSurface = Annotated[EllipsoidSurface | BoxSurface, Field(discriminator="kind")]
"""An ellipsoid or a box; the ``kind`` field tells them apart in JSON."""


class CompositeSurface(CoreModel):
    """The union of several convex solids in one frame."""

    kind: Literal["composite"] = "composite"
    id: Identifier
    parts: tuple[ConvexSurface, ...]

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not self.parts:
            raise ValueError("a composite surface needs at least one part")
        if len({part.frame for part in self.parts}) != 1:
            raise ValueError("every part of a composite must be expressed in the same frame")
        if len({part.id for part in self.parts}) != len(self.parts):
            raise ValueError("the parts of a composite need different ids")
        return self

    @property
    def frame(self) -> str:
        """Frame shared by all parts."""
        return self.parts[0].frame

    def signed_distance_m(self, point: Point) -> float:
        """Smallest signed distance over the parts, in metres.

        The sign is exact and so is the distance outside. Inside overlapping parts the
        magnitude can be smaller than the true depth, never larger.
        """
        return min(part.signed_distance_m(point) for part in self.parts)

    def contains(self, point: Point) -> bool:
        """True inside or on any part."""
        return any(part.contains(point) for part in self.parts)

    def ray_exit(self, ray: Ray) -> SurfaceHit | None:
        """Where the ray first leaves the union.

        Parts that touch or overlap along the ray count as one solid. The ray may meet
        another, separate part later; use the parts' ``line_interval_m`` to find out.
        """
        intervals = []
        for part in self.parts:
            interval = part.line_interval_m(ray)
            if interval is not None and interval[1] >= -SURFACE_ATOL_M:
                intervals.append((max(interval[0], 0.0), max(interval[1], 0.0), part))
        if not intervals:
            return None
        intervals.sort(key=lambda item: (item[0], item[1]))
        _, leave, last = intervals[0]
        for enter, candidate, part in intervals[1:]:
            if enter > leave + SURFACE_ATOL_M:
                break
            if candidate > leave:
                leave, last = candidate, part
        return last._hit(ray, leave)

    def mesh(self, max_deviation_m: float = DEFAULT_MESH_MAX_DEVIATION_M) -> TriangleMesh:
        """The parts' closed meshes side by side in one record; shells are not merged."""
        vertices: list[Vector3] = []
        triangles: list[tuple[int, int, int]] = []
        deviation = 0.0
        for part in self.parts:
            mesh = part.mesh(max_deviation_m)
            offset = len(vertices)
            vertices.extend(mesh.vertices_m)
            triangles.extend((a + offset, b + offset, c + offset) for a, b, c in mesh.triangles)
            deviation = max(deviation, mesh.max_deviation_m)
        return TriangleMesh(
            frame=self.frame,
            vertices_m=tuple(vertices),
            triangles=tuple(triangles),
            max_deviation_m=deviation,
        )


class PhantomSurfaces(CoreModel):
    """The phantom's surfaces in the ``phantom`` frame, by role.

    ``body`` is the solid that contains targets. ``attachments`` are the rigid parts around
    it (base plate, marker board): no target lies in them and the pointer must not pass
    through them.
    """

    body: ConvexSurface
    attachments: tuple[ConvexSurface, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> Self:
        for part in self.parts:
            if part.frame != FRAME_PHANTOM:
                raise ValueError(f"phantom surface {part.id!r} is expressed in {part.frame!r}")
        self.composite()
        return self

    @property
    def parts(self) -> tuple[EllipsoidSurface | BoxSurface, ...]:
        """The body followed by its attachments."""
        return (self.body, *self.attachments)

    def composite(self) -> CompositeSurface:
        """The whole phantom as one solid."""
        return CompositeSurface(id="phantom", parts=self.parts)

    @classmethod
    def ellipsoid_on_plate(
        cls,
        *,
        semi_axes_m: tuple[float, float, float],
        plate_size_m: tuple[float, float, float],
        plate_top_z_m: float,
        extra_attachments: tuple[EllipsoidSurface | BoxSurface, ...] = (),
    ) -> PhantomSurfaces:
        """Build the standard phantom: an ellipsoid at the origin above a flat base plate.

        ``plate_size_m`` holds full side lengths and ``plate_top_z_m`` the height of the
        plate's top face in the phantom frame (negative: below the origin).
        """
        plate = BoxSurface(
            id=GEOMETRY_ID_BASE_PLATE,
            size_m=plate_size_m,
            center_m=(0.0, 0.0, plate_top_z_m - plate_size_m[2] / 2.0),
        )
        body = EllipsoidSurface(id=GEOMETRY_ID_PHANTOM_BODY, semi_axes_m=semi_axes_m)
        return cls(body=body, attachments=(plate, *extra_attachments))


# --------------------------------------------------------------------------------------
# Numerical kernels
# --------------------------------------------------------------------------------------


def _require_deviation(value: float) -> float:
    if not (math.isfinite(value) and value > 0.0):
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The maximum mesh deviation must be a positive length in metres; got {value!r}.",
            "max_deviation_m",
        )
    return float(value)


def _nearest_on_ellipsoid(axes: Matrix, point: Matrix) -> Matrix:
    """Nearest point of an origin-centred ellipsoid to ``point``, all coordinates >= 0.

    The nearest point is ``x_i = e_i^2 y_i / (s + e_i^2 - e_min^2)`` where ``s >= 0`` solves
    ``sum((x_i / e_i)^2) = 1``. The sum decreases with ``s``, so bisection always converges.
    If the sum is below 1 even at ``s = 0``, the point lies deep inside on the symmetry plane
    of the shortest axis; two nearest points mirror each other there, and the positive one
    is returned.
    """
    shortest = 2 - int(np.argmin(axes[::-1]))  # the last of equally short axes
    smallest = float(axes[shortest])
    gaps = (axes - smallest) * (axes + smallest)
    weighted = axes * point
    active = point > 0.0

    def excess(s: float) -> float:
        total = 0.0
        for i in range(3):
            if active[i]:
                denominator = s + float(gaps[i])
                if denominator == 0.0:
                    return math.inf
                total += (float(weighted[i]) / denominator) ** 2
        return total - 1.0

    nearest = np.zeros(3)
    if excess(0.0) < 0.0:
        nearest[active] = axes[active] ** 2 * point[active] / gaps[active]
        used = float(np.sum((nearest / axes) ** 2))
        nearest[shortest] = smallest * math.sqrt(max(1.0 - used, 0.0))
        return nearest
    low, high = 0.0, float(np.linalg.norm(weighted))
    while True:
        middle = 0.5 * (low + high)
        if middle in (low, high):
            break
        if excess(middle) > 0.0:
            low = middle
        else:
            high = middle
    nearest[active] = axes[active] ** 2 * point[active] / (high + gaps[active])
    result: Matrix = nearest / math.sqrt(float(np.sum((nearest / axes) ** 2)))
    return result


@lru_cache(maxsize=_MAX_SUBDIVISIONS + 1)
def _circumscribed_icosphere(
    level: int,
) -> tuple[Matrix, tuple[tuple[int, int, int], ...], float]:
    """Icosahedron subdivided ``level`` times, scaled so that it encloses the unit sphere.

    Returns the vertices, the outward triangles and the vertex radius.
    """
    g = (1.0 + math.sqrt(5.0)) / 2.0
    vertices = [
        _unit(np.array(v))
        for v in (
            *((-1.0, g, 0.0), (1.0, g, 0.0), (-1.0, -g, 0.0), (1.0, -g, 0.0)),
            *((0.0, -1.0, g), (0.0, 1.0, g), (0.0, -1.0, -g), (0.0, 1.0, -g)),
            *((g, 0.0, -1.0), (g, 0.0, 1.0), (-g, 0.0, -1.0), (-g, 0.0, 1.0)),
        )
    ]
    faces = [
        *((0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11)),
        *((1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8)),
        *((3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9)),
        *((4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)),
    ]
    for _ in range(level):
        midpoints: dict[tuple[int, int], int] = {}

        def midpoint(a: int, b: int, known: dict[tuple[int, int], int] = midpoints) -> int:
            key = (min(a, b), max(a, b))
            if key not in known:
                known[key] = len(vertices)
                vertices.append(_unit(vertices[a] + vertices[b]))
            return known[key]

        refined = []
        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            refined += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = refined
    points = np.array(vertices)
    corners = points[np.array(faces)]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    inscribed = float(np.min(np.sum(normals * corners[:, 0], axis=1)))
    radius = (1.0 + 1e-12) / inscribed
    scaled = points * radius
    scaled.setflags(write=False)
    return scaled, tuple(faces), radius


# --------------------------------------------------------------------------------------
# Approach
# --------------------------------------------------------------------------------------


class ApproachDirection(CoreModel):
    """A user-chosen approach direction: from the target outward, expressed in ``frame``.

    The length is checked when the approach is computed, not here, so that a direction that
    is not a unit vector is reported as a structured error.
    """

    frame: PhysicalFrameId = FRAME_PHANTOM
    vector: Vector3


class ApproachComputation(CoreModel):
    """The approach with every step that led to it, in the ``phantom`` frame, metres.

    1. ``target`` is inside the body, ``target_depth_m`` below its surface.
    2. ``approach_direction`` was chosen by ``direction_source``. ``nearest_surface_point``
       is what the default rule starts from. ``elevation_raised`` is true when the default
       direction was lifted to the minimum elevation.
    3. ``surface_intersection`` is where the ray from the target leaves the body.
    4. ``approach.tcp_pose`` puts the pointer tip ``approach.standoff_m`` beyond it.
    5. The tip's +z axis points at the target. ``roll_reference`` names the phantom axis
       that fixed the roll; ``roll_degenerate`` is true when that was the fallback.
    """

    target: Point
    target_depth_m: NonNegativeFloat
    nearest_surface_point: SurfacePoint
    direction_source: Literal["default", "user"]
    approach_direction: UnitVector3
    elevation_rad: FiniteFloat
    elevation_raised: bool
    surface_intersection: SurfaceHit
    roll_reference: Literal["phantom_+x", "phantom_+y"]
    roll_degenerate: bool
    approach: ApproachPose


def default_approach_direction(
    nearest: SurfacePoint, min_elevation_rad: float = DEFAULT_MIN_ELEVATION_RAD
) -> tuple[Matrix, bool]:
    """Default direction from the outward normal at the surface point nearest the target.

    That normal is the direction from the target to its nearest surface point. If it rises
    less than ``min_elevation_rad`` above the phantom's x-y plane it is lifted to exactly
    that elevation, keeping its heading; a normal with no heading (straight down) becomes
    ``+z``. The result always leaves through the upper surface, away from the base plate.
    Returns the unit direction in the phantom frame and whether it was lifted.
    """
    if not 0.0 <= min_elevation_rad <= math.pi / 2.0:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The minimum elevation must be from 0 to pi/2 radians; got {min_elevation_rad!r}.",
            "min_elevation_rad",
        )
    normal = np.array(nearest.outward_normal)
    if normal[2] >= math.sin(min_elevation_rad):
        return normal, False
    heading = math.hypot(normal[0], normal[1])
    if heading < 1e-9:
        return np.array([0.0, 0.0, 1.0]), True
    flat = math.cos(min_elevation_rad) / heading
    return _unit(np.array([normal[0] * flat, normal[1] * flat, math.sin(min_elevation_rad)])), True


def _user_direction(direction: ApproachDirection) -> Matrix:
    _require_frame(direction.frame, FRAME_PHANTOM, "approach_direction")
    vector = np.array(direction.vector)
    length = float(np.linalg.norm(vector))
    if abs(length - 1.0) > DIRECTION_NORM_ATOL:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The approach direction must be a unit vector; its length is {length:.6g}.",
            "approach_direction",
            action="Divide the direction by its length and try again.",
            details={"length": length},
        )
    vector = _unit(vector)
    if vector[2] < -SURFACE_ATOL_M:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The approach direction points downward ({math.degrees(math.asin(-vector[2])):.1f} "
            "degrees below the phantom's x-y plane), towards the base plate.",
            "approach_direction",
            action="Choose a direction that leaves through the upper surface (z of 0 or more).",
            details={"direction": vector},
        )
    return vector


def pointer_orientation(
    approach_direction: ArrayLike,
) -> tuple[Matrix, Literal["phantom_+x", "phantom_+y"], bool]:
    """Orientation ``R_phantom_from_pointer_tip`` for a unit direction in ``phantom``.

    The tip's +z axis is opposite to ``approach_direction``, so it points at the target. The
    roll about it is fixed by making the tip's +x axis the projection of phantom +x onto the
    plane perpendicular to the pointing axis. When the pointing axis is within about 5.7
    degrees of phantom +x or -x (:data:`ROLL_DEGENERATE_SINE`) that projection is too short
    to be stable, and phantom +y is used instead. Returns the rotation, the reference used
    and whether it was the fallback.
    """
    z = -_unit(np.asarray(approach_direction, dtype=np.float64))
    reference = np.array([1.0, 0.0, 0.0])
    x = reference - float(reference @ z) * z
    degenerate = float(np.linalg.norm(x)) < ROLL_DEGENERATE_SINE
    if degenerate:
        reference = np.array([0.0, 1.0, 0.0])
        x = reference - float(reference @ z) * z
    x = _unit(x)
    x = _unit(x - float(x @ z) * z)
    rotation: Matrix = np.column_stack([x, np.cross(z, x), z]) + 0.0
    return rotation, "phantom_+y" if degenerate else "phantom_+x", degenerate


def _require_clear_path(
    phantom: PhantomSurfaces, ray: Ray, surface_distance: float, standoff_m: float
) -> None:
    for part in phantom.attachments:
        interval = part.line_interval_m(ray)
        if interval is None:
            continue
        end = surface_distance + standoff_m
        if interval[0] < end + SURFACE_ATOL_M and interval[1] > surface_distance + SURFACE_ATOL_M:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"The line from the target to the standoff position passes through {part.id!r}.",
                "approach_direction",
                action="Choose an approach direction that clears this part of the phantom.",
                details={"geometry_id": part.id, "interval_m": list(interval)},
            )


def compute_approach(
    target: Point,
    phantom: PhantomSurfaces,
    *,
    standoff_m: float = DEFAULT_STANDOFF_M,
    direction: ApproachDirection | None = None,
    min_elevation_rad: float = DEFAULT_MIN_ELEVATION_RAD,
) -> ApproachComputation:
    """Compute the external standoff pose that points at ``target``.

    ``target`` is expressed in ``phantom``. ``direction`` is the user's choice; without one
    the default rule of :func:`default_approach_direction` applies (``min_elevation_rad``
    affects only that rule). ``standoff_m`` is the distance beyond the surface in metres.

    Raises ``CortexNavError``:

    * ``FRAME_MISMATCH`` when the target or the direction is not in ``phantom``;
    * ``TARGET_OUTSIDE_PHANTOM`` when the target is not inside the body;
    * ``INVALID_INPUT`` for a standoff that is not positive, a direction that is not a unit
      vector or points downward, or a line of sight blocked by an attachment.
    """
    _require_frame(target.frame, FRAME_PHANTOM, f"target:{target.id}")
    if not (math.isfinite(standoff_m) and standoff_m > 0.0):
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The standoff must be a positive distance in metres; got {standoff_m!r}.",
            "standoff_m",
            action=f"Use a positive standoff, for example {DEFAULT_STANDOFF_M:g} m.",
        )
    signed = phantom.body.signed_distance_m(target)
    if signed > SURFACE_ATOL_M:
        raise CortexNavError(
            ErrorCode.TARGET_OUTSIDE_PHANTOM,
            f"Target {target.label!r} lies {signed * 1000:.2f} mm outside the phantom body.",
            f"target:{target.id}",
            details={"distance_outside_m": signed, "position_phantom_m": target.position_m},
        )
    nearest = phantom.body.nearest_surface_point(target)
    raised = False
    if direction is None:
        outward, raised = default_approach_direction(nearest, min_elevation_rad)
    else:
        outward = _user_direction(direction)
    ray = Ray(frame=FRAME_PHANTOM, origin_m=target.position_m, direction=outward)
    hit = phantom.body.ray_exit(ray)
    if hit is None:  # only for a target within a nanometre outside, looking away
        hit = SurfaceHit(**nearest.model_dump(), distance_m=0.0).updated(
            position_m=target.position_m
        )
    _require_clear_path(phantom, ray, hit.distance_m, standoff_m)
    rotation, reference, degenerate = pointer_orientation(outward)
    tip = np.array(hit.position_m) + standoff_m * outward
    approach = ApproachPose(
        frame=FRAME_PHANTOM,
        target_id=target.id,
        target_revision=target.revision,
        target_position_m=target.position_m,
        approach_direction=outward,
        surface_point_m=hit.position_m,
        standoff_m=float(standoff_m),
        tcp_pose=Transform.from_array(
            make_rigid(rotation, tip),
            id=f"T_{FRAME_PHANTOM}_from_{FRAME_POINTER_TIP}",
            parent_frame=FRAME_PHANTOM,
            child_frame=FRAME_POINTER_TIP,
            source="approach_geometry",
        ),
        pointing_ray=Ray(frame=FRAME_PHANTOM, origin_m=tip, direction=rotation[:, 2]),
    )
    return ApproachComputation(
        target=target,
        target_depth_m=max(-signed, 0.0),
        nearest_surface_point=nearest,
        direction_source="default" if direction is None else "user",
        approach_direction=outward,
        elevation_rad=math.asin(max(-1.0, min(1.0, float(outward[2])))),
        elevation_raised=raised,
        surface_intersection=hit,
        roll_reference=reference,
        roll_degenerate=degenerate,
        approach=approach,
    )


def transform_approach(
    approach: ApproachPose, T_parent_from_frame: Transform, *, allow_invalid: bool = False
) -> ApproachPose:
    """Re-express an approach in another frame, normally ``base_link``.

    ``T_parent_from_frame`` must map the approach's frame into the new one, for example
    ``T_base_link_from_phantom``. The new ``tcp_pose`` inherits that transform's acquisition
    time and validity, so it never looks fresher than the tracking behind it.

    An invalid transform raises ``CortexNavError(INVALID_TRANSFORM)`` unless
    ``allow_invalid`` is true, which is meant for display only: the result's ``tcp_pose``
    is then marked invalid too.
    """
    T = T_parent_from_frame
    _require_frame(T.child_frame, approach.frame, f"transform:{T.id}")
    if not T.valid and not allow_invalid:
        raise CortexNavError(
            ErrorCode.INVALID_TRANSFORM,
            f"{T.name} cannot place the approach: {T.invalid_reason}.",
            f"transform:{T.id}",
        )
    frame = T.parent_frame
    raw = T.as_array()
    # Removes round-off left by single-precision sources, at most 1e-6 rad.
    matrix = make_rigid(orthonormalize_rotation(raw[:3, :3], name=T.name), raw[:3, 3])
    pose = matrix @ approach.tcp_pose.as_array()
    return ApproachPose(
        frame=frame,
        target_id=approach.target_id,
        target_revision=approach.target_revision,
        target_position_m=apply_to_points(matrix, approach.target_position_m),
        approach_direction=_unit(apply_to_vectors(matrix, approach.approach_direction)),
        surface_point_m=apply_to_points(matrix, approach.surface_point_m),
        standoff_m=approach.standoff_m,
        tcp_pose=approach.tcp_pose.updated(
            id=f"T_{frame}_from_{FRAME_POINTER_TIP}",
            parent_frame=frame,
            matrix=tuple(tuple(float(v) for v in row) for row in pose),
            lifetime=T.lifetime,
            timestamp_utc=T.timestamp_utc,
            acquisition_monotonic_ns=T.acquisition_monotonic_ns,
            valid=T.valid,
            invalid_reason=T.invalid_reason,
        ),
        pointing_ray=Ray(
            frame=frame,
            origin_m=pose[:3, 3],
            direction=_unit(apply_to_vectors(matrix, approach.pointing_ray.direction)),
        ),
    )


# --------------------------------------------------------------------------------------
# Evaluation helpers
# --------------------------------------------------------------------------------------


class EndpointError(CoreModel):
    """Difference between an achieved and a commanded pose of the pointer tip."""

    translation_m: NonNegativeFloat
    rotation_rad: NonNegativeFloat


def tcp_endpoint_error(achieved: Transform, commanded: Transform) -> EndpointError:
    """Translation (metres) and rotation (radians, 0 to pi) between two tip poses.

    Both must be ``T_<frame>_from_pointer_tip`` in the same frame. The achieved pose should
    come from an independent source, such as forward kinematics of the reported joints.
    """
    _require_frame(achieved.child_frame, FRAME_POINTER_TIP, f"transform:{achieved.id}")
    _require_frame(commanded.child_frame, FRAME_POINTER_TIP, f"transform:{commanded.id}")
    _require_frame(achieved.parent_frame, commanded.parent_frame, f"transform:{achieved.id}")
    translation, rotation = transform_delta(achieved.as_array(), commanded.as_array())
    return EndpointError(translation_m=translation, rotation_rad=rotation)


def pointer_ray(tcp_pose: Transform) -> Ray:
    """The ray from the pointer tip along ``pointer_tip +z``, in the pose's parent frame."""
    _require_frame(tcp_pose.child_frame, FRAME_POINTER_TIP, f"transform:{tcp_pose.id}")
    pose = tcp_pose.as_array()
    return Ray(frame=tcp_pose.parent_frame, origin_m=pose[:3, 3], direction=_unit(pose[:3, 2]))


def distance_to_ray_m(point: Point, ray: Ray) -> float:
    """Distance in metres from a point to a ray.

    A ray has a start: for a point behind it this is the distance to the origin, so a
    pointer facing away from the target cannot score well.
    """
    _require_frame(point.frame, ray.frame, f"point:{point.id}")
    direction = np.array(ray.direction)
    offset = point.as_array() - np.array(ray.origin_m)
    along = max(float(offset @ direction), 0.0)
    return float(np.linalg.norm(offset - along * direction))


def pointing_error_m(achieved_tcp_pose: Transform, target: Point) -> float:
    """Pointing error: distance in metres from ``target`` to the achieved pointer ray."""
    return distance_to_ray_m(target, pointer_ray(achieved_tcp_pose))


# --------------------------------------------------------------------------------------
# Workspace pre-check
# --------------------------------------------------------------------------------------


class ReachEnvelope(CoreModel):
    """Bounds that every pose of a UR-type arm satisfies, in ``base_link``, metres.

    They constrain the *wrist centre*, the point ``wrist_to_flange_m`` behind ``tool0`` on
    its z axis. ``max_wrist_distance_m`` bounds its distance from ``shoulder_position_m``
    (upper arm and forearm stretched, plus the wrist offsets). ``min_wrist_axis_distance_m``
    bounds its distance from the vertical base axis (the lateral wrist offset).

    Both are necessary conditions derived from the link lengths, so a pose outside them has
    no joint solution. A pose inside them may still be unreachable.
    """

    shoulder_position_m: Vector3
    max_wrist_distance_m: PositiveFloat
    min_wrist_axis_distance_m: NonNegativeFloat
    wrist_to_flange_m: NonNegativeFloat


class WorkspaceReport(CoreModel):
    """Outcome of the geometric workspace pre-check.

    A diagnostic only. The planner decides whether a pose is reachable; this report explains
    likely failures early and never changes the target or the pose.
    """

    within_reach: bool
    above_table: bool
    wrist_distance_m: NonNegativeFloat
    wrist_axis_distance_m: NonNegativeFloat
    lowest_tool_height_m: FiniteFloat
    findings: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        """True when nothing speaks against the pose. This is not proof of reachability."""
        return self.within_reach and self.above_table


def check_workspace(
    tcp_pose: Transform,
    T_tool0_from_pointer_tip: Transform,
    envelope: ReachEnvelope,
    *,
    table_top_z_m: float,
) -> WorkspaceReport:
    """Check a ``T_base_link_from_pointer_tip`` against the reach envelope and the table.

    ``lowest_tool_height_m`` is the height above the table plane of the lowest of tip,
    flange and wrist centre.
    """
    _require_frame(tcp_pose.parent_frame, FRAME_BASE_LINK, f"transform:{tcp_pose.id}")
    _require_frame(tcp_pose.child_frame, FRAME_POINTER_TIP, f"transform:{tcp_pose.id}")
    tool = T_tool0_from_pointer_tip
    _require_frame(tool.parent_frame, FRAME_TOOL0, f"transform:{tool.id}")
    _require_frame(tool.child_frame, FRAME_POINTER_TIP, f"transform:{tool.id}")
    tip = tcp_pose.as_array()
    flange = tip @ invert_rigid(tool.as_array())
    wrist = flange[:3, 3] - envelope.wrist_to_flange_m * flange[:3, 2]
    shoulder = np.array(envelope.shoulder_position_m)
    distance = float(np.linalg.norm(wrist - shoulder))
    axis_distance = float(np.hypot(*(wrist - shoulder)[:2]))
    height = float(min(tip[2, 3], flange[2, 3], wrist[2]) - table_top_z_m)
    findings = []
    if distance > envelope.max_wrist_distance_m:
        findings.append(
            f"The wrist would be {distance:.3f} m from the shoulder; the arm reaches "
            f"{envelope.max_wrist_distance_m:.3f} m."
        )
    if axis_distance < envelope.min_wrist_axis_distance_m:
        findings.append(
            f"The wrist would be {axis_distance:.3f} m from the base axis; it cannot come "
            f"closer than {envelope.min_wrist_axis_distance_m:.3f} m."
        )
    within_reach = not findings
    if height <= 0.0:
        findings.append(f"The tool would be {-height:.3f} m below the table surface.")
    return WorkspaceReport(
        within_reach=within_reach,
        above_table=height > 0.0,
        wrist_distance_m=distance,
        wrist_axis_distance_m=axis_distance,
        lowest_tool_height_m=height,
        findings=tuple(findings),
    )
