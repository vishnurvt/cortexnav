"""The typed frame graph: named transforms, unambiguous chains, checked redundancy.

A :class:`FrameGraph` holds :class:`~mri_robot_core.models.Transform` records and answers
one question: what is ``T_<a>_from_<b>``, and which stored transforms made it up.

Rules it enforces:

* Frames are named explicitly and validated; nothing is inferred from position in a list.
* Between any two frames there is at most one path of primary transforms. Adding a
  transform that would create a second path is refused with ``AMBIGUOUS_FRAME_PATH``.
* A transform can be registered as a *redundant* calibration path instead. It is never used
  to resolve a chain. It closes a cycle, and the cycle must agree with the primary path
  within a stated tolerance, reported in metres and degrees; otherwise
  ``FRAME_CYCLE_INCONSISTENT`` is raised.
* Versioned transforms (calibration, registration, image geometry) and transient samples
  (tracking, robot state) are kept apart: one cannot replace the other.
* A resolved chain lists every link with its source, version, timestamp and validity, and
  is invalid if any link is invalid.
* A missing link raises ``FRAME_CHAIN_INCOMPLETE`` naming the frames that are disconnected.

All matrices are ``T_parent_from_child`` for homogeneous column vectors, in metres.
A graph is not thread-safe; build one per evaluation or guard it with a lock.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Final

import numpy as np
from pydantic import model_validator
from typing_extensions import Self

from mri_robot_core.coordinates import (
    Matrix,
    apply_to_points,
    invert_affine,
    invert_rigid,
    transform_delta,
)
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import (
    FRAME_BASE_LINK,
    FRAME_CAMERA,
    FRAME_IMAGE_REFERENCE,
    FRAME_MARKER_BOARD,
    FRAME_PHANTOM,
    CoreModel,
    FiniteFloat,
    FrameId,
    Identifier,
    Matrix4x4,
    Point,
    Transform,
    TransformKind,
    TransformLifetime,
    is_physical_frame,
    is_voxel_frame,
    transform_name,
    validate_frame_id,
)

__all__ = [
    "DEFAULT_CYCLE_ROTATION_TOLERANCE_RAD",
    "DEFAULT_CYCLE_TRANSLATION_TOLERANCE_M",
    "ChainLink",
    "CycleReport",
    "FrameGraph",
    "ResolvedTransform",
    "StandardChain",
    "build_standard_chain",
    "standard_chain_frames",
]

DEFAULT_CYCLE_TRANSLATION_TOLERANCE_M: Final = 1e-6
"""Default allowed translation disagreement around a closed cycle: one micrometre.

Round-off in a chain of float64 transforms at metre scale is near 1e-15 m, and a transform
that passed through text with seven significant digits is within 1e-7 m, so consistent data
stays below this. It is three orders of magnitude below the 1 mm robot gate, so an accepted
cycle cannot hide an error that matters. Redundant paths that come from separate physical
measurements need a looser tolerance, stated when they are added.
"""

DEFAULT_CYCLE_ROTATION_TOLERANCE_RAD: Final = 1e-6
"""Default allowed rotation disagreement around a closed cycle: one microradian.

At a 1 m lever arm this corresponds to the same one micrometre as the translation
tolerance.
"""


class ChainLink(CoreModel):
    """One step of a resolved chain.

    ``matrix`` is ``T_<parent_frame>_from_<child_frame>`` as used in the chain, in metres.
    ``transform`` is the stored record it came from, with its id, source, version,
    timestamps and validity. ``inverted`` is true when the chain uses the stored
    transform's inverse, so the frames here are the stored ones swapped.
    """

    parent_frame: FrameId
    child_frame: FrameId
    inverted: bool
    matrix: Matrix4x4
    transform: Transform

    @model_validator(mode="after")
    def _check(self) -> Self:
        stored = (self.transform.parent_frame, self.transform.child_frame)
        expected = stored[::-1] if self.inverted else stored
        if (self.parent_frame, self.child_frame) != expected:
            raise ValueError(
                f"link frames {self.parent_frame!r} <- {self.child_frame!r} do not match "
                f"{self.transform.name} with inverted={self.inverted}"
            )
        return self

    @property
    def name(self) -> str:
        """Name of the step as used, ``T_<parent_frame>_from_<child_frame>``."""
        return transform_name(self.parent_frame, self.child_frame)


class ResolvedTransform(CoreModel):
    """``T_<parent_frame>_from_<child_frame>`` resolved across the graph.

    ``matrix`` is the product of the links' matrices in order: the first link starts at
    ``parent_frame`` and the last ends at ``child_frame``. ``kind`` is rigid when every
    link is rigid and affine when the chain passes through a voxel affine.

    ``valid`` is false when any link is invalid; ``invalid_reasons`` then names each such
    link and its reason. The matrix is still reported so it can be inspected, but it must
    not be used for navigation; :meth:`require_valid` enforces that.
    """

    parent_frame: FrameId
    child_frame: FrameId
    kind: TransformKind
    matrix: Matrix4x4
    links: tuple[ChainLink, ...]
    valid: bool
    invalid_reasons: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        """Canonical name, ``T_<parent_frame>_from_<child_frame>``."""
        return transform_name(self.parent_frame, self.child_frame)

    @property
    def transform_ids(self) -> tuple[str, ...]:
        """Ids of the stored transforms used, in chain order."""
        return tuple(link.transform.id for link in self.links)

    @property
    def oldest_acquisition_monotonic_ns(self) -> int | None:
        """Acquisition time of the oldest transient link, or ``None`` without one."""
        times = [
            link.transform.acquisition_monotonic_ns
            for link in self.links
            if link.transform.acquisition_monotonic_ns is not None
        ]
        return min(times) if times else None

    def as_array(self) -> Matrix:
        """Return the matrix as a new ``(4, 4)`` ``float64`` array (translation in metres)."""
        return np.array(self.matrix, dtype=np.float64)

    def age_s(self, now_monotonic_ns: int) -> float | None:
        """Age in seconds of the oldest transient link, or ``None`` when all are versioned."""
        oldest = self.oldest_acquisition_monotonic_ns
        return None if oldest is None else (now_monotonic_ns - oldest) / 1e9

    def require_valid(self) -> ResolvedTransform:
        """Return ``self`` when every link is valid.

        Raises ``CortexNavError(INVALID_TRANSFORM)`` naming the invalid links otherwise.
        """
        if self.valid:
            return self
        invalid = [link.transform for link in self.links if not link.transform.valid]
        raise CortexNavError(
            ErrorCode.INVALID_TRANSFORM,
            f"{self.name} cannot be used because {len(invalid)} of its {len(self.links)} "
            f"link(s) is invalid: {'; '.join(self.invalid_reasons)}.",
            f"transform:{invalid[0].id}",
            details={
                "chain": self.name,
                "invalid_links": [
                    {"id": t.id, "name": t.name, "reason": t.invalid_reason} for t in invalid
                ],
            },
        )

    def to_transform(self, *, id: str, source: str = "frame_graph", version: int = 1) -> Transform:
        """Return the resolved chain as one rigid :class:`Transform` record.

        The result is transient when any link is transient; it then carries the oldest
        link's acquisition time, so composing never makes old data look fresh. Validity
        carries over. Raises ``CortexNavError(INVALID_TRANSFORM)`` for a chain that passes
        through a voxel affine, which is not a rigid transform between physical frames.
        """
        if self.kind is not TransformKind.RIGID or not self.links:
            raise CortexNavError(
                ErrorCode.INVALID_TRANSFORM,
                f"{self.name} is not a rigid transform between two different physical "
                "frames, so it cannot be stored as one transform record.",
                f"transform:{id}",
            )
        transient = [
            link.transform
            for link in self.links
            if link.transform.lifetime is TransformLifetime.TRANSIENT
        ]
        oldest = min(transient, key=lambda t: t.acquisition_monotonic_ns or 0, default=None)
        return Transform(
            id=id,
            parent_frame=self.parent_frame,
            child_frame=self.child_frame,
            matrix=self.matrix,
            version=version,
            source=source,
            lifetime=TransformLifetime.VERSIONED if oldest is None else TransformLifetime.TRANSIENT,
            timestamp_utc=None if oldest is None else oldest.timestamp_utc,
            acquisition_monotonic_ns=None if oldest is None else oldest.acquisition_monotonic_ns,
            valid=self.valid,
            invalid_reason=None if self.valid else "; ".join(self.invalid_reasons),
        )


class CycleReport(CoreModel):
    """Agreement between a redundant transform and the primary path it duplicates.

    ``translation_error_m`` and ``rotation_error_rad`` (also given in degrees) are the
    difference between the redundant ``T_<parent_frame>_from_<child_frame>`` and the same
    transform resolved through ``path_transform_ids``. ``consistent`` is true when both are
    within the tolerances.
    """

    transform_id: Identifier
    parent_frame: FrameId
    child_frame: FrameId
    path_transform_ids: tuple[Identifier, ...]
    translation_error_m: FiniteFloat
    rotation_error_rad: FiniteFloat
    rotation_error_deg: FiniteFloat
    translation_tolerance_m: FiniteFloat
    rotation_tolerance_rad: FiniteFloat
    consistent: bool


@dataclass(frozen=True)
class _Redundant:
    transform: Transform
    translation_tolerance_m: float
    rotation_tolerance_rad: float


def _require_frame(frame: str, role: str) -> str:
    try:
        return validate_frame_id(frame)
    except ValueError as exc:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"{role} is not a frame name: {exc}.",
            role,
        ) from exc


def _require_tolerance(value: float, name: str) -> float:
    if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0.0):
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"{name} must be a positive finite number; got {value!r}.",
            name,
        )
    return float(value)


def _require_transform(transform: object) -> Transform:
    if not isinstance(transform, Transform):
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The frame graph holds Transform records; got {type(transform).__name__}. A bare "
            "matrix has no frames and cannot be added.",
            "transform",
        )
    return transform


class FrameGraph:
    """A set of named transforms with exactly one primary path between connected frames.

    Parameters
    ----------
    transforms:
        Primary transforms to add, in order.
    cycle_translation_tolerance_m, cycle_rotation_tolerance_rad:
        Default tolerances for redundant paths added to this graph, in metres and radians.
    """

    def __init__(
        self,
        transforms: Iterable[Transform] = (),
        *,
        cycle_translation_tolerance_m: float = DEFAULT_CYCLE_TRANSLATION_TOLERANCE_M,
        cycle_rotation_tolerance_rad: float = DEFAULT_CYCLE_ROTATION_TOLERANCE_RAD,
    ) -> None:
        self._cycle_translation_tolerance_m = _require_tolerance(
            cycle_translation_tolerance_m, "cycle_translation_tolerance_m"
        )
        self._cycle_rotation_tolerance_rad = _require_tolerance(
            cycle_rotation_tolerance_rad, "cycle_rotation_tolerance_rad"
        )
        self._neighbours: dict[str, dict[str, Transform]] = {}
        self._primary: dict[str, Transform] = {}
        self._redundant: dict[str, _Redundant] = {}
        for transform in transforms:
            self.add(transform)

    # ---------------------------------------------------------------- inspection

    def __len__(self) -> int:
        return len(self._primary) + len(self._redundant)

    def __contains__(self, transform_id: object) -> bool:
        return transform_id in self._primary or transform_id in self._redundant

    @property
    def frames(self) -> tuple[str, ...]:
        """Every frame that has at least one primary transform, in insertion order."""
        return tuple(self._neighbours)

    def transforms(self, lifetime: TransformLifetime | None = None) -> tuple[Transform, ...]:
        """Primary transforms in insertion order, optionally only one lifetime."""
        return tuple(
            transform
            for transform in self._primary.values()
            if lifetime is None or transform.lifetime is lifetime
        )

    def redundant_transforms(self) -> tuple[Transform, ...]:
        """Transforms registered as redundant calibration paths, in insertion order."""
        return tuple(entry.transform for entry in self._redundant.values())

    def calibrations(self) -> tuple[Transform, ...]:
        """Versioned transforms that carry a ``calibration_id``, primary then redundant."""
        return tuple(
            transform
            for transform in (*self._primary.values(), *self.redundant_transforms())
            if transform.calibration_id is not None
        )

    def samples(self) -> tuple[Transform, ...]:
        """Transient transforms (tracking samples, robot state), in insertion order."""
        return self.transforms(TransformLifetime.TRANSIENT)

    def get(self, transform_id: str) -> Transform:
        """Return the stored transform with this id.

        Raises ``CortexNavError(NOT_FOUND)`` when there is none.
        """
        if transform_id in self._primary:
            return self._primary[transform_id]
        if transform_id in self._redundant:
            return self._redundant[transform_id].transform
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"The frame graph holds no transform with id {transform_id!r}.",
            f"transform:{transform_id}",
        )

    def has_frame(self, frame: str) -> bool:
        """True when ``frame`` has at least one primary transform."""
        return frame in self._neighbours

    def connected_frames(self, frame: str) -> frozenset[str]:
        """Every frame reachable from ``frame`` through primary transforms, itself included."""
        seen = {frame}
        queue = deque([frame])
        while queue:
            for neighbour in self._neighbours.get(queue.popleft(), {}):
                if neighbour not in seen:
                    seen.add(neighbour)
                    queue.append(neighbour)
        return frozenset(seen)

    def is_connected(self, frame_a: str, frame_b: str) -> bool:
        """True when a primary path joins the two frames."""
        return frame_b in self.connected_frames(frame_a)

    def missing_links(self, frames: Sequence[str]) -> tuple[str, ...]:
        """Name the consecutive pairs of ``frames`` that have no direct primary transform.

        For ``("base_link", "camera", "marker_board")`` the result could be
        ``("T_camera_from_marker_board",)``. Use it with :func:`standard_chain_frames` to
        tell the user exactly which registration, calibration or tracking step is missing.
        """
        return tuple(
            transform_name(parent, child)
            for parent, child in pairwise(frames)
            if child not in self._neighbours.get(parent, {})
        )

    # ---------------------------------------------------------------- mutation

    def add(
        self,
        transform: Transform,
        *,
        redundant: bool = False,
        translation_tolerance_m: float | None = None,
        rotation_tolerance_rad: float | None = None,
    ) -> CycleReport | None:
        """Add a transform.

        With ``redundant=False`` the transform becomes part of the primary graph and
        ``None`` is returned. If its two frames are already connected, it would create a
        second path and ``CortexNavError(AMBIGUOUS_FRAME_PATH)`` is raised.

        With ``redundant=True`` the transform is registered as a redundant calibration
        path between two frames that are already connected. It is compared with the primary
        path; the :class:`CycleReport` is returned when they agree within the tolerances
        (this call's, else the graph's defaults), and
        ``CortexNavError(FRAME_CYCLE_INCONSISTENT)`` is raised, stating the disagreement in
        metres and degrees, when they do not. A redundant transform is never used by
        :meth:`resolve`.
        """
        transform = _require_transform(transform)
        if transform.id in self:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"The frame graph already holds a transform with id {transform.id!r} "
                f"({self.get(transform.id).name}). Use replace() to supersede it.",
                f"transform:{transform.id}",
            )
        parent, child = transform.parent_frame, transform.child_frame
        if is_voxel_frame(child) and child in self._neighbours:
            existing = next(iter(self._neighbours[child].values()))
            raise CortexNavError(
                ErrorCode.AMBIGUOUS_FRAME_PATH,
                f"{child!r} already has its voxel affine {existing.name} (id {existing.id!r}); "
                f"a voxel grid has exactly one, so {transform.name} cannot be added.",
                f"transform:{transform.id}",
                details={"existing_transform_id": existing.id},
            )
        path = self._path(parent, child)
        if not redundant:
            if path is not None:
                existing_names = [link.name for link in self._links(path)[1]]
                raise CortexNavError(
                    ErrorCode.AMBIGUOUS_FRAME_PATH,
                    f"{transform.name} (id {transform.id!r}) would create a second path "
                    f"between {parent!r} and {child!r}, which are already connected by "
                    f"{' @ '.join(existing_names)}.",
                    f"transform:{transform.id}",
                    details={
                        "existing_path": existing_names,
                        "existing_transform_ids": [t.id for t in self._stored(path)],
                    },
                )
            self._insert(transform)
            return None
        if path is None:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"{transform.name} was registered as a redundant path, but {parent!r} and "
                f"{child!r} are not connected yet. Add the primary transforms first.",
                f"transform:{transform.id}",
            )
        entry = _Redundant(
            transform,
            self._cycle_translation_tolerance_m
            if translation_tolerance_m is None
            else _require_tolerance(translation_tolerance_m, "translation_tolerance_m"),
            self._cycle_rotation_tolerance_rad
            if rotation_tolerance_rad is None
            else _require_tolerance(rotation_tolerance_rad, "rotation_tolerance_rad"),
        )
        report = self._cycle_report(entry)
        if not report.consistent:
            raise self._cycle_error(report)
        self._redundant[transform.id] = entry
        return report

    def replace(self, transform: Transform) -> Transform:
        """Supersede the primary transform between the same two frames; return the old one.

        This is how a new tracking sample or a new calibration version enters the graph.
        The new transform must have the same parent and child frames and the same lifetime
        as the one it replaces: a calibration is never replaced by a tracking sample or the
        reverse. A transient sample must not be older than the one it replaces.

        Raises ``CortexNavError`` with ``NOT_FOUND`` when no transform joins the two
        frames, ``FRAME_MISMATCH`` when the direction is reversed, and ``INVALID_INPUT``
        for a lifetime change, an older sample, or an id used by another transform.
        Redundant paths are not rechecked here; call :meth:`check_cycles`.
        """
        transform = _require_transform(transform)
        parent, child = transform.parent_frame, transform.child_frame
        old = self._neighbours.get(parent, {}).get(child)
        if old is None:
            raise CortexNavError(
                ErrorCode.NOT_FOUND,
                f"There is no transform between {parent!r} and {child!r} to replace. Use "
                "add() for a new link.",
                f"transform:{transform.id}",
            )
        if old.parent_frame != parent:
            raise CortexNavError(
                ErrorCode.FRAME_MISMATCH,
                f"The graph stores {old.name}; {transform.name} has the opposite direction. "
                "Replace it with a transform of the same direction.",
                f"transform:{transform.id}",
            )
        if transform.lifetime is not old.lifetime:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"{old.name} is {old.lifetime.value} and cannot be replaced by a "
                f"{transform.lifetime.value} transform. Calibration and tracking samples are "
                "kept separate.",
                f"transform:{transform.id}",
            )
        if transform.id != old.id and transform.id in self:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"The id {transform.id!r} already belongs to {self.get(transform.id).name}.",
                f"transform:{transform.id}",
            )
        new_time, old_time = transform.acquisition_monotonic_ns, old.acquisition_monotonic_ns
        if new_time is not None and old_time is not None and new_time < old_time:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"The new {transform.name} sample was acquired {(old_time - new_time) / 1e6:.3f} "
                "ms before the one in the graph. An older sample never replaces a newer one.",
                f"transform:{transform.id}",
            )
        del self._primary[old.id]
        self._insert(transform)
        return old

    def remove(self, transform_id: str) -> Transform:
        """Remove a transform by id and return it.

        Raises ``CortexNavError(NOT_FOUND)`` for an unknown id, and
        ``CortexNavError(INVALID_INPUT)`` when a redundant path still depends on the
        primary transform; remove the redundant one first.
        """
        if transform_id in self._redundant:
            return self._redundant.pop(transform_id).transform
        transform = self.get(transform_id)
        dependants = [
            entry.transform.id
            for entry in self._redundant.values()
            if transform_id
            in {stored.id for stored in self._stored(self._cycle_path(entry.transform))}
        ]
        if dependants:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"{transform.name} is part of the path checked by the redundant transform(s) "
                f"{', '.join(dependants)}. Remove those first.",
                f"transform:{transform_id}",
                details={"redundant_transform_ids": dependants},
            )
        del self._primary[transform_id]
        parent, child = transform.parent_frame, transform.child_frame
        del self._neighbours[parent][child]
        del self._neighbours[child][parent]
        for frame in (parent, child):
            if not self._neighbours[frame]:
                del self._neighbours[frame]
        return transform

    # ---------------------------------------------------------------- resolution

    def resolve(self, parent_frame: str, child_frame: str) -> ResolvedTransform:
        """Return ``T_<parent_frame>_from_<child_frame>`` with the chain that produced it.

        The result maps a point expressed in ``child_frame`` into ``parent_frame``. Stored
        transforms are used directly or inverted as the path requires. Resolving a frame
        to itself gives the identity with no links.

        Raises ``CortexNavError(FRAME_CHAIN_INCOMPLETE)`` naming the two disconnected
        groups of frames when no path exists, and ``CortexNavError(INVALID_INPUT)`` for a
        string that is not a frame name. An invalid link does not raise; it makes the
        result ``valid=False``.
        """
        parent = _require_frame(parent_frame, "parent_frame")
        child = _require_frame(child_frame, "child_frame")
        path = self._path(parent, child)
        if path is None:
            raise self._incomplete_error(parent, child)
        matrix, links = self._links(path)
        reasons = tuple(
            f"{link.transform.name} (id {link.transform.id}): {link.transform.invalid_reason}"
            for link in links
            if not link.transform.valid
        )
        all_rigid = all(link.transform.kind is TransformKind.RIGID for link in links)
        return ResolvedTransform(
            parent_frame=parent,
            child_frame=child,
            kind=TransformKind.RIGID if all_rigid else TransformKind.AFFINE,
            matrix=matrix,
            links=links,
            valid=not reasons,
            invalid_reasons=reasons,
        )

    def transform_point(self, point: Point, frame: str, *, allow_invalid: bool = False) -> Point:
        """Re-express a point in another physical frame.

        Returns a :class:`~mri_robot_core.models.Point` with the same id, label, provenance
        and revision, with ``position_m`` expressed in ``frame``. Unless ``allow_invalid``
        is true, a chain with an invalid link raises as
        :meth:`ResolvedTransform.require_valid`.
        """
        if not is_physical_frame(frame):
            raise CortexNavError(
                ErrorCode.FRAME_MISMATCH,
                f"A point is expressed in a physical frame; {frame!r} is not one.",
                f"point:{point.id}",
            )
        resolved = self.resolve(frame, point.frame)
        if not allow_invalid:
            resolved.require_valid()
        position = apply_to_points(resolved.as_array(), point.as_array(), name=resolved.name)
        return Point(
            id=point.id,
            label=point.label,
            frame=frame,
            position_m=position,
            source_volume_id=point.source_volume_id,
            source_markup_id=point.source_markup_id,
            revision=point.revision,
        )

    def check_cycles(self) -> tuple[CycleReport, ...]:
        """Compare every redundant transform with the current primary path.

        Returns one report per redundant transform and does not raise for a disagreement.
        Call it after :meth:`replace`, which can change a primary link of a cycle.
        """
        return tuple(self._cycle_report(entry) for entry in self._redundant.values())

    def require_consistent_cycles(self) -> tuple[CycleReport, ...]:
        """Return the cycle reports, or raise for the first inconsistent cycle.

        Raises ``CortexNavError(FRAME_CYCLE_INCONSISTENT)`` with the disagreement in metres
        and degrees.
        """
        reports = self.check_cycles()
        for report in reports:
            if not report.consistent:
                raise self._cycle_error(report)
        return reports

    # ---------------------------------------------------------------- internals

    def _insert(self, transform: Transform) -> None:
        self._primary[transform.id] = transform
        self._neighbours.setdefault(transform.parent_frame, {})[transform.child_frame] = transform
        self._neighbours.setdefault(transform.child_frame, {})[transform.parent_frame] = transform

    def _path(self, start: str, goal: str) -> list[str] | None:
        """Frames from ``start`` to ``goal`` along primary transforms, or ``None``."""
        if start == goal:
            return [start]
        previous: dict[str, str] = {}
        queue = deque([start])
        while queue:
            frame = queue.popleft()
            for neighbour in self._neighbours.get(frame, {}):
                if neighbour == start or neighbour in previous:
                    continue
                previous[neighbour] = frame
                if neighbour == goal:
                    path = [goal]
                    while path[-1] != start:
                        path.append(previous[path[-1]])
                    return path[::-1]
                queue.append(neighbour)
        return None

    def _cycle_path(self, redundant: Transform) -> list[str]:
        """The primary path a redundant transform duplicates.

        It always exists: a redundant transform is only accepted between connected frames,
        and a primary link of its path cannot be removed while it is registered.
        """
        path = self._path(redundant.parent_frame, redundant.child_frame)
        assert path is not None, f"{redundant.name} lost its primary path"
        return path

    def _stored(self, path: list[str]) -> list[Transform]:
        return [self._neighbours[a][b] for a, b in pairwise(path)]

    def _links(self, path: list[str]) -> tuple[Matrix, tuple[ChainLink, ...]]:
        """Compose the stored transforms along ``path`` and describe each step."""
        matrix = np.eye(4)
        links: list[ChainLink] = []
        for a, b in pairwise(path):
            stored = self._neighbours[a][b]
            step = stored.as_array()
            inverted = stored.parent_frame != a
            if inverted:
                invert = invert_rigid if stored.kind is TransformKind.RIGID else invert_affine
                step = invert(step, name=stored.name)
            matrix = matrix @ step
            links.append(
                ChainLink(
                    parent_frame=a, child_frame=b, inverted=inverted, matrix=step, transform=stored
                )
            )
        matrix[3] = (0.0, 0.0, 0.0, 1.0)
        return matrix, tuple(links)

    def _incomplete_error(self, parent: str, child: str) -> CortexNavError:
        groups = []
        for frame in (parent, child):
            reachable = sorted(self.connected_frames(frame))
            if len(reachable) == 1:
                groups.append(f"{frame!r} has no transform in the graph")
            else:
                others = ", ".join(repr(f) for f in reachable if f != frame)
                groups.append(f"{frame!r} is connected only to {others}")
        return CortexNavError(
            ErrorCode.FRAME_CHAIN_INCOMPLETE,
            f"{transform_name(parent, child)} cannot be resolved: no chain of transforms "
            f"joins {parent!r} and {child!r}: {groups[0]}; {groups[1]}. A "
            "transform between the two groups is missing.",
            transform_name(parent, child),
            details={
                "parent_frame": parent,
                "child_frame": child,
                "parent_group": sorted(self.connected_frames(parent)),
                "child_group": sorted(self.connected_frames(child)),
            },
        )

    def _cycle_report(self, entry: _Redundant) -> CycleReport:
        transform = entry.transform
        primary, links = self._links(self._cycle_path(transform))
        translation_m, rotation_rad = transform_delta(primary, transform.as_array())
        return CycleReport(
            transform_id=transform.id,
            parent_frame=transform.parent_frame,
            child_frame=transform.child_frame,
            path_transform_ids=tuple(link.transform.id for link in links),
            translation_error_m=translation_m,
            rotation_error_rad=rotation_rad,
            rotation_error_deg=math.degrees(rotation_rad),
            translation_tolerance_m=entry.translation_tolerance_m,
            rotation_tolerance_rad=entry.rotation_tolerance_rad,
            consistent=(
                translation_m <= entry.translation_tolerance_m
                and rotation_rad <= entry.rotation_tolerance_rad
            ),
        )

    @staticmethod
    def _cycle_error(report: CycleReport) -> CortexNavError:
        name = transform_name(report.parent_frame, report.child_frame)
        return CortexNavError(
            ErrorCode.FRAME_CYCLE_INCONSISTENT,
            f"The redundant transform {name} (id {report.transform_id!r}) disagrees with the "
            f"path through {', '.join(report.path_transform_ids)} by "
            f"{report.translation_error_m:.6g} m and {report.rotation_error_deg:.6g} degrees "
            f"(tolerances {report.translation_tolerance_m:.3g} m and "
            f"{math.degrees(report.rotation_tolerance_rad):.3g} degrees).",
            f"transform:{report.transform_id}",
            details=report.model_dump(mode="json"),
        )


# --------------------------------------------------------------------------------------
# The standard navigation chain
# --------------------------------------------------------------------------------------


def standard_chain_frames(image_frame: str, voxel_frame: str) -> tuple[str, ...]:
    """Return the frames of the standard chain from ``base_link`` down to a voxel grid.

    For the fixed image: ``base_link, camera, marker_board, phantom, image_reference,
    voxel:<id>``. For a moving image, ``image_moving:<id>`` is inserted between
    ``image_reference`` and the voxel grid, because a moving-image point reaches the
    phantom only through the image registration.
    """
    frames = [
        FRAME_BASE_LINK,
        FRAME_CAMERA,
        FRAME_MARKER_BOARD,
        FRAME_PHANTOM,
        FRAME_IMAGE_REFERENCE,
    ]
    if image_frame != FRAME_IMAGE_REFERENCE:
        frames.append(image_frame)
    frames.append(voxel_frame)
    return tuple(frames)


@dataclass(frozen=True)
class StandardChain:
    """The complete chain from a volume's voxel grid to ``base_link``.

    ``image_frame`` is ``image_reference`` for the fixed image or ``image_moving:<id>``;
    ``voxel_frame`` is the volume's index space. Each method returns the resolved transform
    with every link listed.
    """

    graph: FrameGraph
    image_frame: str
    voxel_frame: str

    @property
    def frames(self) -> tuple[str, ...]:
        """The chain's frames from ``base_link`` down to the voxel grid."""
        return standard_chain_frames(self.image_frame, self.voxel_frame)

    def base_link_from_voxel(self) -> ResolvedTransform:
        """``T_base_link_from_voxel:<id>``: voxel indices to robot base coordinates."""
        return self.graph.resolve(FRAME_BASE_LINK, self.voxel_frame)

    def base_link_from_image(self) -> ResolvedTransform:
        """``T_base_link_from_<image_frame>``: image coordinates to robot base coordinates."""
        return self.graph.resolve(FRAME_BASE_LINK, self.image_frame)

    def base_link_from_phantom(self) -> ResolvedTransform:
        """``T_base_link_from_phantom``: the tracked phantom pose in the robot base frame."""
        return self.graph.resolve(FRAME_BASE_LINK, FRAME_PHANTOM)

    def phantom_from_image(self) -> ResolvedTransform:
        """``T_phantom_from_<image_frame>``, through the image registration if moving."""
        return self.graph.resolve(FRAME_PHANTOM, self.image_frame)

    def phantom_from_voxel(self) -> ResolvedTransform:
        """``T_phantom_from_voxel:<id>``: voxel indices to phantom coordinates."""
        return self.graph.resolve(FRAME_PHANTOM, self.voxel_frame)


def _require_part(part: Transform | None, role: str, parent: str, child: str) -> Transform:
    """Check that a named part of the standard chain has exactly the frames its name says."""
    transform = _require_transform(part)
    if (transform.parent_frame, transform.child_frame) == (parent, child):
        return transform
    hint = ""
    if (transform.parent_frame, transform.child_frame) == (child, parent):
        hint = " It has the opposite direction; pass its inverse()."
    raise CortexNavError(
        ErrorCode.FRAME_MISMATCH,
        f"{role} must be {transform_name(parent, child)}, but the transform supplied is "
        f"{transform.name} (id {transform.id!r}).{hint}",
        f"transform:{transform.id}",
        details={"expected": transform_name(parent, child), "got": transform.name},
    )


def build_standard_chain(
    *,
    A_image_from_voxel: Transform,
    T_phantom_from_image_reference: Transform | None,
    T_marker_board_from_phantom: Transform | None,
    T_camera_from_marker_board: Transform | None,
    T_base_link_from_camera: Transform | None,
    T_image_reference_from_image_moving: Transform | None = None,
) -> StandardChain:
    """Build the chain from a voxel grid to ``base_link`` out of its named parts.

    ``p_base = T_base_link_from_camera @ T_camera_from_marker_board @
    T_marker_board_from_phantom @ T_phantom_from_image_reference @
    [T_image_reference_from_image_moving @] A_image_from_voxel @ p_voxel``

    ``A_image_from_voxel`` is the volume's voxel affine and decides which case applies:

    * its parent is ``image_reference``: the fixed image. Supplying
      ``T_image_reference_from_image_moving`` is then an error, because nothing would use
      it.
    * its parent is ``image_moving:<id>``: a moving image.
      ``T_image_reference_from_image_moving`` for the same ``<id>`` is then required. The
      moving frame is a different frame from ``image_reference``, so the image registration
      cannot be skipped.

    Every part must have exactly the frames its parameter name states. Pass ``None`` for a
    part that does not exist yet: the function then raises
    ``CortexNavError(FRAME_CHAIN_INCOMPLETE)`` listing every missing part by name. A part
    with other frames raises ``CortexNavError(FRAME_MISMATCH)``.
    """
    affine = _require_transform(A_image_from_voxel)
    if affine.kind is not TransformKind.AFFINE:
        raise CortexNavError(
            ErrorCode.FRAME_MISMATCH,
            f"A_image_from_voxel must be a volume's voxel affine; got the rigid {affine.name}.",
            f"transform:{affine.id}",
        )
    image_frame, voxel = affine.parent_frame, affine.child_frame
    moving = image_frame != FRAME_IMAGE_REFERENCE
    if not moving and T_image_reference_from_image_moving is not None:
        raise CortexNavError(
            ErrorCode.FRAME_MISMATCH,
            f"{affine.name} belongs to the fixed image, so the chain does not pass through "
            f"{T_image_reference_from_image_moving.name}. Leave "
            "T_image_reference_from_image_moving out, or pass the moving volume's affine.",
            f"transform:{T_image_reference_from_image_moving.id}",
        )
    named: list[tuple[str, Transform | None, str, str]] = [
        ("T_base_link_from_camera", T_base_link_from_camera, FRAME_BASE_LINK, FRAME_CAMERA),
        (
            "T_camera_from_marker_board",
            T_camera_from_marker_board,
            FRAME_CAMERA,
            FRAME_MARKER_BOARD,
        ),
        (
            "T_marker_board_from_phantom",
            T_marker_board_from_phantom,
            FRAME_MARKER_BOARD,
            FRAME_PHANTOM,
        ),
        (
            "T_phantom_from_image_reference",
            T_phantom_from_image_reference,
            FRAME_PHANTOM,
            FRAME_IMAGE_REFERENCE,
        ),
    ]
    if moving:
        named.append(
            (
                "T_image_reference_from_image_moving",
                T_image_reference_from_image_moving,
                FRAME_IMAGE_REFERENCE,
                image_frame,
            )
        )
    missing = [transform_name(parent, child) for _, part, parent, child in named if part is None]
    if missing:
        raise CortexNavError(
            ErrorCode.FRAME_CHAIN_INCOMPLETE,
            f"The chain from {voxel!r} to 'base_link' is missing {len(missing)} transform(s): "
            f"{', '.join(missing)}.",
            transform_name(FRAME_BASE_LINK, voxel),
            details={"missing": missing},
        )
    graph = FrameGraph()
    for role, part, parent, child in named:
        graph.add(_require_part(part, role, parent, child))
    graph.add(affine)
    return StandardChain(graph=graph, image_frame=image_frame, voxel_frame=voxel)
