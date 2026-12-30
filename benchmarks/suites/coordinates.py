"""Coordinate algebra: the library's transforms against an extended-precision reference.

Random rigid transforms and points at the scale of the workcell are pushed through the
coordinate library: inversion, composition, application to points, unit and axis
conversions, quaternions, and chains resolved by the frame graph. Each result is compared
with the same quantity computed here in extended precision from the axis, angle and
translation the transform was made of. The reference shares no code with the library.

On platforms where NumPy's ``longdouble`` is no wider than ``float64`` the reference is
only as precise as the library; the row detail states the precision that was available.
"""

from __future__ import annotations

from typing import Final

import numpy as np

from benchmarks import metrics
from benchmarks.context import SuiteContext, SuiteOutput
from benchmarks.metrics import Extended
from mri_robot_core import coordinates as lib
from mri_robot_core.frames import FrameGraph
from mri_robot_core.models import (
    FRAME_BASE_LINK,
    FRAME_CAMERA,
    FRAME_IMAGE_REFERENCE,
    FRAME_MARKER_BOARD,
    FRAME_PHANTOM,
    Transform,
    TransformKind,
    image_moving_frame,
    voxel_frame,
)
from mri_robot_core.reporting import NUMERICAL_FILE, NumericalRow

__all__ = ["SUITE", "run"]

SUITE: Final = "coordinate_algebra"
_BATCH: Final = 10
"""Transforms per reported row, so the table shows where an error sits without being long."""

_PRECISION: Final = f"reference in {np.finfo(np.longdouble).nmant + 1}-bit significand arithmetic"
_FLIP_SCALE: Final = np.array([-0.001, -0.001, 0.001], dtype=np.longdouble)
"""LPS millimetres to RAS metres, per axis."""


class _Draw:
    """Seeded random transforms and points, each kept in extended precision."""

    def __init__(self, seed: int, max_translation_m: float, max_point_m: float) -> None:
        self._rng = np.random.default_rng(seed)
        self._max_translation_m = max_translation_m
        self._max_point_m = max_point_m

    def transform(self) -> Extended:
        """A rigid transform with a random axis, any angle and a bounded translation."""
        axis = self._rng.standard_normal(3)
        angle = float(self._rng.uniform(-np.pi, np.pi))
        result = np.eye(4, dtype=np.longdouble)
        result[:3, :3] = metrics.rodrigues_extended(axis.tolist(), angle)
        result[:3, 3] = self._rng.uniform(-self._max_translation_m, self._max_translation_m, 3)
        return result

    def points(self, count: int) -> np.ndarray:
        """``(count, 3)`` points with coordinates up to the declared size."""
        return self._rng.uniform(-self._max_point_m, self._max_point_m, (count, 3))

    def affine(self) -> Extended:
        """A voxel affine: a rigid transform times anisotropic spacings of 0.5 to 5 mm."""
        result = self.transform()
        spacing = self._rng.uniform(0.0005, 0.005, 3).astype(np.longdouble)
        result[:3, :3] = result[:3, :3] * spacing
        return result

    def indices(self, count: int) -> np.ndarray:
        """``(count, 3)`` voxel indices from 0 to 400."""
        return self._rng.uniform(0.0, 400.0, (count, 3))


def _f64(matrix: Extended) -> np.ndarray:
    return np.asarray(matrix, dtype=np.float64)


class _Worst:
    """Collects the largest error and the largest coordinate of one check."""

    def __init__(self) -> None:
        self.error = 0.0
        self.scale = 0.0
        self.count = 0

    def add(self, measured: np.ndarray, reference: np.ndarray) -> None:
        self.error = max(self.error, float(metrics.distances(measured, reference).max()))
        self.scale = max(self.scale, float(np.abs(np.asarray(reference, dtype=float)).max()))
        self.count += len(np.asarray(measured).reshape(-1, 3))


def _transform_checks(draw: _Draw, count: int, points: int) -> dict[str, _Worst]:
    """Run every single-transform check on ``count`` random transforms."""
    worst = {
        name: _Worst()
        for name in (
            "apply_to_points",
            "inverse",
            "inverse_round_trip",
            "composition",
            "lps_mm_to_ras_m",
            "lps_mm_round_trip",
            "quaternion_round_trip",
            "affine_lps_mm_to_ras_m",
        )
    }
    for _ in range(count):
        T, U, V = draw.transform(), draw.transform(), draw.transform()
        p = draw.points(points)
        worst["apply_to_points"].add(lib.apply_to_points(_f64(T), p), metrics.apply_extended(T, p))
        worst["inverse"].add(
            lib.apply_to_points(lib.invert_rigid(_f64(T)), p),
            metrics.apply_extended(metrics.invert_extended(T), p),
        )
        there = lib.apply_to_points(_f64(T), p)
        worst["inverse_round_trip"].add(lib.apply_to_points(lib.invert_rigid(_f64(T)), there), p)
        worst["composition"].add(
            lib.apply_to_points(lib.compose(_f64(T), _f64(U), _f64(V)), p),
            metrics.apply_extended(T, metrics.apply_extended(U, metrics.apply_extended(V, p))),
        )
        # The same transform stated in LPS millimetres: q_lps_mm = L q_ras_m with
        # L = diag(-1000, -1000, 1000), so T_lps_mm = L T L^-1.
        T_lps_mm = T.copy()
        sign = np.array([-1, -1, 1], dtype=np.longdouble)
        T_lps_mm[:3, :3] = T[:3, :3] * sign[:, None] * sign[None, :]
        T_lps_mm[:3, 3] = T[:3, 3] * sign * 1000
        reference = metrics.apply_extended(T, p)
        worst["lps_mm_to_ras_m"].add(
            lib.apply_to_points(lib.rigid_lps_mm_to_ras_m(_f64(T_lps_mm)), p), reference
        )
        worst["lps_mm_round_trip"].add(
            lib.apply_to_points(lib.rigid_lps_mm_to_ras_m(lib.rigid_ras_m_to_lps_mm(_f64(T))), p),
            reference,
        )
        quaternion = lib.quaternion_xyzw_from_rotation(_f64(T)[:3, :3])
        turned = p @ lib.rotation_from_quaternion_xyzw(quaternion).T
        worst["quaternion_round_trip"].add(turned, np.asarray(p, dtype=np.longdouble) @ T[:3, :3].T)
        A_ras_m = draw.affine()
        A_lps_mm = A_ras_m.copy()
        A_lps_mm[:3, :] = A_ras_m[:3, :] / _FLIP_SCALE[:, None]
        ijk = draw.indices(points)
        worst["affine_lps_mm_to_ras_m"].add(
            lib.apply_to_points(lib.affine_lps_mm_to_ras_m(_f64(A_lps_mm)), ijk),
            metrics.apply_extended(A_ras_m, ijk),
        )
    return worst


def _rigid(identifier: str, parent: str, child: str, matrix: Extended) -> Transform:
    return Transform(
        id=identifier,
        parent_frame=parent,
        child_frame=child,
        matrix=_f64(matrix).tolist(),
        source="benchmark fixture",
    )


def _chain_checks(draw: _Draw, count: int, points: int) -> dict[str, _Worst]:
    """Resolve the navigation chain through the frame graph, in both directions."""
    worst = {name: _Worst() for name in ("chain_base_from_voxel", "chain_voxel_from_base")}
    moving = image_moving_frame("moving")
    voxels = voxel_frame("moving")
    for _ in range(count):
        parts = [draw.transform() for _ in range(5)]
        affine = draw.affine()
        frames = (
            FRAME_BASE_LINK,
            FRAME_CAMERA,
            FRAME_MARKER_BOARD,
            FRAME_PHANTOM,
            FRAME_IMAGE_REFERENCE,
            moving,
        )
        graph = FrameGraph(
            _rigid(f"link-{index}", parent, child, matrix)
            for index, (parent, child, matrix) in enumerate(
                zip(frames[:-1], frames[1:], parts, strict=True)
            )
        )
        graph.add(
            Transform(
                id="voxel-affine",
                parent_frame=moving,
                child_frame=voxels,
                kind=TransformKind.AFFINE,
                matrix=_f64(affine).tolist(),
                source="benchmark fixture",
            )
        )
        ijk = draw.indices(points)
        reference = metrics.apply_extended(affine, ijk)
        for part in reversed(parts):
            reference = metrics.apply_extended(part, reference)
        resolved = graph.resolve(FRAME_BASE_LINK, voxels).as_array()
        worst["chain_base_from_voxel"].add(lib.apply_to_points(resolved, ijk), reference)
        # Back again: the graph inverts every link. The voxel result is scaled to metres
        # with the grid's own spacing so the error has a length.
        back = graph.resolve(voxels, FRAME_BASE_LINK).as_array()
        spacing = np.sqrt(np.sum(_f64(affine)[:3, :3] ** 2, axis=0))
        recovered = lib.apply_to_points(back, _f64(reference))
        worst["chain_voxel_from_base"].add(recovered * spacing, ijk * spacing)
    return worst


def run(context: SuiteContext) -> SuiteOutput:
    """Run the coordinate algebra checks and return their rows."""
    settings = context.manifest.coordinate_algebra
    transforms = settings.quick_transform_count if context.quick else settings.transform_count
    chains = settings.quick_chain_count if context.quick else settings.chain_count
    draw = _Draw(settings.seed, settings.max_translation_m, settings.max_point_m)
    rows: list[NumericalRow] = []
    for batch in range(0, transforms, _BATCH):
        size = min(_BATCH, transforms - batch)
        for check, worst in _transform_checks(draw, size, settings.points_per_transform).items():
            rows.append(_row(check, f"transforms-{batch + 1}-{batch + size}", worst))
    for batch in range(0, chains, _BATCH):
        size = min(_BATCH, chains - batch)
        for check, worst in _chain_checks(draw, size, settings.points_per_transform).items():
            rows.append(_row(check, f"chains-{batch + 1}-{batch + size}", worst))
    context.log(
        f"coordinates: {len(rows)} checks, largest error "
        f"{max(row.max_error_m for row in rows):.3e} m"
    )
    return SuiteOutput(
        {NUMERICAL_FILE: rows},
        {"transforms": transforms, "chains": chains},
        (f"Coordinate algebra: {_PRECISION}.",),
    )


def _row(check: str, case_id: str, worst: _Worst) -> NumericalRow:
    return NumericalRow(
        suite=SUITE,
        check=check,
        case_id=case_id,
        sample_count=worst.count,
        max_error_m=worst.error,
        scale_m=worst.scale,
        detail=_PRECISION,
    )
