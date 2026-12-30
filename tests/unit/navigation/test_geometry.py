"""Surfaces, approach poses, error measures and the workspace pre-check."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from mri_robot_core import geometry as g
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import Point, Ray, TransformLifetime
from mri_robot_core.workcell import Workcell

AXES = np.array([0.075, 0.095, 0.085])
BODY = g.EllipsoidSurface(id="body", semi_axes_m=(0.075, 0.095, 0.085))


def pt(xyz: Any, frame: str = "phantom") -> Point:
    return Point(id="p1", label="p", frame=frame, position_m=np.asarray(xyz, dtype=float))


def ray(origin: Any, direction: Any, frame: str = "phantom") -> Ray:
    d = np.asarray(direction, dtype=float)
    return Ray(
        frame=frame, origin_m=np.asarray(origin, dtype=float), direction=d / np.linalg.norm(d)
    )


def tilted_box() -> g.BoxSurface:
    R = Rotation.from_rotvec([0.3, -0.5, 0.9]).as_matrix()
    return g.BoxSurface(id="b", size_m=(0.2, 0.1, 0.06), center_m=(0.03, -0.02, 0.05), rotation=R)


def interior_points(rng: np.random.Generator, count: int, scale: float = 0.98) -> np.ndarray:
    directions = rng.normal(size=(count, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return directions * rng.uniform(0, 1, (count, 1)) ** (1 / 3) * scale * AXES


class TestEllipsoid:
    def test_exits_along_axes(self) -> None:
        for axis, length in enumerate(AXES):
            for sign in (1.0, -1.0):
                direction = np.zeros(3)
                direction[axis] = sign
                origin = np.zeros(3)
                origin[axis] = 0.01
                hit = BODY.ray_exit(ray(origin, direction))
                assert hit is not None
                assert hit.distance_m == pytest.approx(length - sign * 0.01, abs=1e-15)
                np.testing.assert_allclose(hit.outward_normal, direction, atol=1e-15)

    def test_exit_matches_the_quadratic_formula(self, rng: np.random.Generator) -> None:
        for origin in interior_points(rng, 60):
            r = ray(origin, rng.normal(size=3))
            d = np.array(r.direction)
            a, b, c = (np.sum(d * d / AXES**2), 2 * np.sum(origin * d / AXES**2), 0.0)
            c = np.sum(origin**2 / AXES**2) - 1.0
            hit = BODY.ray_exit(r)
            assert hit is not None
            assert hit.distance_m == pytest.approx(max(np.roots([a, b, c]).real), abs=1e-12)
            assert np.sum((np.array(hit.position_m) / AXES) ** 2) == pytest.approx(1.0, abs=1e-12)
            gradient = np.array(hit.position_m) / AXES**2
            np.testing.assert_allclose(
                hit.outward_normal, gradient / np.linalg.norm(gradient), atol=1e-12
            )

    def test_from_outside_reports_the_far_side(self) -> None:
        hit = BODY.ray_exit(ray([-0.2, 0, 0], [1, 0, 0]))
        assert hit is not None
        assert hit.distance_m == pytest.approx(0.275, abs=1e-15)
        assert BODY.ray_exit(ray([-0.2, 0, 0], [-1, 0, 0])) is None

    def test_from_the_boundary(self) -> None:
        start = AXES * np.array([0.36, 0.48, 0.8])  # on the surface by construction
        normal = start / AXES**2
        outward = BODY.ray_exit(ray(start, normal))
        inward = BODY.ray_exit(ray(start, -start))
        assert outward is not None
        assert inward is not None
        assert outward.distance_m == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_allclose(inward.position_m, -start, atol=1e-12)

    def test_tangent_touches_and_a_nudge_misses(self) -> None:
        touch = BODY.ray_exit(ray([-0.2, 0.0, 0.085], [1, 0, 0]))
        assert touch is not None
        np.testing.assert_allclose(touch.position_m, [0, 0, 0.085], atol=1e-7)
        np.testing.assert_allclose(touch.outward_normal, [0, 0, 1], atol=1e-5)
        assert BODY.ray_exit(ray([-0.2, 0.0, 0.0850001], [1, 0, 0])) is None

    def test_signed_distance_against_an_independent_minimiser(
        self, rng: np.random.Generator
    ) -> None:
        points = [*interior_points(rng, 12), *(interior_points(rng, 12) * 2.5)]
        for p in points:

            def squared(angles: np.ndarray, p: np.ndarray = p) -> float:
                u, v = angles
                s = AXES * [np.cos(u) * np.cos(v), np.sin(u) * np.cos(v), np.sin(v)]
                return float(np.sum((s - p) ** 2)) * 1e4

            best = min(
                minimize(squared, [u, v], method="Nelder-Mead", options={"xatol": 1e-9}).fun
                for u in np.linspace(-3, 3, 6)
                for v in (-1.0, 0.0, 1.0)
            )
            value = BODY.signed_distance_m(pt(p))
            assert abs(value) == pytest.approx(math.sqrt(best / 1e4), abs=1e-7)
            assert (value < 0) == (np.sum((p / AXES) ** 2) < 1)

    @pytest.mark.parametrize(
        ("point", "expected"),
        [
            ((0, 0, 0), (0.075, 0, 0)),
            ((0, 0, 0.085), (0, 0, 0.085)),
            ((0, 0.2, 0), (0, 0.095, 0)),
            ((-0.074, 0, 0), (-0.075, 0, 0)),
        ],
    )
    def test_nearest_point_on_symmetry_planes(self, point: Any, expected: Any) -> None:
        near = BODY.nearest_surface_point(pt(point))
        np.testing.assert_allclose(near.position_m, expected, atol=1e-12)

    def test_sphere(self) -> None:
        sphere = g.EllipsoidSurface(id="s", semi_axes_m=(0.05, 0.05, 0.05), center_m=(0.1, 0, 0))
        assert sphere.signed_distance_m(pt([0.1, 0, 0])) == pytest.approx(-0.05)
        assert sphere.signed_distance_m(pt([0.1, 0.03, 0.04])) == pytest.approx(0, abs=1e-15)
        assert sphere.signed_distance_m(pt([0.1, 0.06, 0.08])) == pytest.approx(0.05)

    def test_contains_the_boundary(self) -> None:
        assert BODY.contains(pt([0.075, 0, 0]))
        assert not BODY.contains(pt([0.07501, 0, 0]))


class TestBox:
    def test_aligned_exit(self) -> None:
        box = g.BoxSurface(id="b", size_m=(0.24, 0.30, 0.02), center_m=(0, 0, -0.095))
        hit = box.ray_exit(ray([0.02, 0.01, -0.09], [0, 0, 1]))
        assert hit is not None
        assert hit.distance_m == pytest.approx(0.005, abs=1e-15)
        assert hit.outward_normal == (0.0, 0.0, 1.0)
        side = box.ray_exit(ray([0.02, 0.01, -0.095], [-1, 0, 0]))
        assert side is not None
        assert side.distance_m == pytest.approx(0.14, abs=1e-15)
        assert side.outward_normal == (-1.0, 0.0, 0.0)

    def test_tilted_exit_in_box_coordinates(self, rng: np.random.Generator) -> None:
        box = tilted_box()
        R, c, half = np.array(box.rotation), np.array(box.center_m), np.array(box.size_m) / 2
        for _ in range(60):
            local = rng.uniform(-0.99, 0.99, 3) * half
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            times = (np.sign(d) * half - local) / d
            axis = int(np.argmin(times))
            hit = box.ray_exit(ray(R @ local + c, R @ d))
            assert hit is not None
            assert hit.distance_m == pytest.approx(times[axis], abs=1e-12)
            np.testing.assert_allclose(
                hit.outward_normal, R[:, axis] * np.sign(d[axis]), atol=1e-12
            )

    def test_ray_in_a_face_and_past_it(self) -> None:
        box = g.BoxSurface(id="b", size_m=(0.2, 0.1, 0.06))
        along = box.ray_exit(ray([-0.3, 0, 0.03], [1, 0, 0]))
        assert along is not None
        assert along.distance_m == pytest.approx(0.4)
        assert box.ray_exit(ray([-0.3, 0, 0.0301], [1, 0, 0])) is None
        assert box.ray_exit(ray([-0.3, 0, 0], [-1, 0, 0])) is None
        assert box.ray_exit(ray([-0.3, 0.2, 0], [1, 0.01, 0])) is None

    def test_from_the_boundary(self) -> None:
        box = g.BoxSurface(id="b", size_m=(0.2, 0.1, 0.06))
        out = box.ray_exit(ray([0.1, 0, 0], [1, 0, 0]))
        back = box.ray_exit(ray([0.1, 0, 0], [-1, 0, 0]))
        assert out is not None
        assert back is not None
        assert out.distance_m == pytest.approx(0.0, abs=1e-15)
        assert back.distance_m == pytest.approx(0.2)

    def test_signed_distance(self) -> None:
        box = g.BoxSurface(id="b", size_m=(0.2, 0.1, 0.06))
        assert box.signed_distance_m(pt([0, 0, 0.02])) == pytest.approx(-0.01)
        assert box.signed_distance_m(pt([0.13, 0.09, 0.0])) == pytest.approx(0.05)
        np.testing.assert_allclose(
            box.nearest_surface_point(pt([0.13, 0.09, 0.0])).position_m, [0.1, 0.05, 0]
        )

    def test_rotation_must_be_proper(self) -> None:
        with pytest.raises(ValidationError, match="reflection"):
            g.BoxSurface(id="b", size_m=(1, 1, 1), rotation=np.diag([1.0, 1.0, -1.0]))


class TestComposite:
    def test_touching_parts_count_as_one(self) -> None:
        low = g.BoxSurface(id="low", size_m=(1, 1, 1))
        high = g.BoxSurface(id="high", size_m=(1, 1, 1), center_m=(0, 0, 1))
        far = g.BoxSurface(id="far", size_m=(1, 1, 1), center_m=(0, 0, 3))
        both = g.CompositeSurface(id="c", parts=(far, high, low))
        hit = both.ray_exit(ray([0.1, 0.2, 0], [0, 0, 1]))
        assert hit is not None
        assert hit.surface_id == "high"
        assert hit.distance_m == pytest.approx(1.5)
        assert both.ray_exit(ray([0, 0, 5], [0, 0, 1])) is None

    def test_inside_and_distance(self, phantom: g.PhantomSurfaces) -> None:
        whole = phantom.composite()
        assert whole.contains(pt([0.1, 0.1, -0.09]))
        assert whole.contains(pt([0, 0, 0]))
        assert not whole.contains(pt([0.1, 0.1, -0.05]))
        assert whole.signed_distance_m(pt([0.1, 0.12, -0.075])) == pytest.approx(0.01)

    def test_parts_must_agree(self) -> None:
        a = g.BoxSurface(id="a", size_m=(1, 1, 1))
        with pytest.raises(ValidationError, match="same frame"):
            g.CompositeSurface(id="c", parts=(a, a.updated(id="b", frame="base_link")))
        with pytest.raises(ValidationError, match="different ids"):
            g.CompositeSurface(id="c", parts=(a, a))
        with pytest.raises(ValidationError, match="base_link"):
            g.PhantomSurfaces(body=BODY, attachments=(a.updated(frame="base_link"),))


def assert_closed_outward(mesh: g.TriangleMesh) -> float:
    """Each directed edge occurs once and its reverse once; returns the enclosed volume."""
    edges = Counter(
        (int(t[i]), int(t[(i + 1) % 3])) for t in mesh.triangle_array() for i in range(3)
    )
    assert set(edges.values()) == {1}
    assert all((b, a) in edges for a, b in edges)
    corners = mesh.vertex_array()[mesh.triangle_array()]
    return float(np.sum(np.cross(corners[:, 0], corners[:, 1]) * corners[:, 2]) / 6.0)


class TestMesh:
    @pytest.mark.parametrize("limit", [0.01, 0.002, 0.0005])
    def test_ellipsoid_encloses_within_the_bound(
        self, limit: float, rng: np.random.Generator
    ) -> None:
        body = BODY.updated(center_m=(0.01, -0.02, 0.03))
        mesh = body.mesh(limit)
        assert 0 < mesh.max_deviation_m <= limit
        assert assert_closed_outward(mesh) > 4 / 3 * math.pi * float(np.prod(AXES))
        corners = mesh.vertex_array()[mesh.triangle_array()]
        picks = rng.integers(0, len(corners), 200)
        weights = rng.dirichlet([1, 1, 1], 200)
        samples = np.concatenate(
            [mesh.vertex_array()[:100], np.einsum("ij,ijk->ik", weights, corners[picks])]
        )
        distances = [body.signed_distance_m(pt(s)) for s in samples]
        assert min(distances) >= 0.0
        assert max(distances) <= mesh.max_deviation_m
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        outward = corners.mean(axis=1) - np.array(body.center_m)
        assert np.all(np.sum(normals * outward, axis=1) > 0)
        # Every face plane clears the solid: its support function is below the plane offset.
        unit = normals / np.linalg.norm(normals, axis=1, keepdims=True)
        offsets = np.sum(unit * (corners[:, 0] - np.array(body.center_m)), axis=1)
        assert np.all(offsets >= np.linalg.norm(unit * AXES, axis=1))

    def test_box_is_exact(self) -> None:
        box = tilted_box()
        mesh = box.mesh()
        assert mesh.max_deviation_m == 0.0
        assert assert_closed_outward(mesh) == pytest.approx(0.2 * 0.1 * 0.06)
        for vertex in mesh.vertices_m:
            assert box.signed_distance_m(pt(vertex)) == pytest.approx(0, abs=1e-15)

    def test_composite_keeps_closed_shells(self, phantom: g.PhantomSurfaces) -> None:
        mesh = phantom.composite().mesh(0.002)
        plate = 0.24 * 0.30 * 0.02
        body = assert_closed_outward(phantom.body.mesh(0.002))
        assert assert_closed_outward(mesh) == pytest.approx(plate + body)

    @pytest.mark.parametrize("limit", [0.0, -1.0, math.nan, 1e-9])
    def test_bad_accuracy(self, limit: float) -> None:
        with pytest.raises(CortexNavError) as info:
            BODY.mesh(limit)
        assert info.value.code is ErrorCode.INVALID_INPUT

    def test_mesh_indices_are_checked(self) -> None:
        with pytest.raises(ValidationError, match="existing vertices"):
            g.TriangleMesh(
                frame="phantom",
                vertices_m=((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)),
                triangles=((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 4)),
                max_deviation_m=0.0,
            )


class TestApproach:
    @pytest.mark.gate
    def test_pointing_gate(
        self, phantom: g.PhantomSurfaces, kit: Any, rng: np.random.Generator
    ) -> None:
        """Gate: ray-to-target distance below 1 mm. Without noise only round-off is left, so
        1e-12 m is required, nine orders of magnitude tighter than the gate."""
        T_base = kit.transform(kit.T_base_from_phantom, "base_link", "phantom", "live")
        for position in interior_points(rng, 40):
            up = rng.normal(size=3)
            up[2] = abs(up[2]) + 0.3
            for choice in (None, g.ApproachDirection(vector=up / np.linalg.norm(up))):
                standoff = float(rng.uniform(0.01, 0.12))
                done = g.compute_approach(
                    pt(position), phantom, standoff_m=standoff, direction=choice
                )
                base = g.transform_approach(done.approach, T_base)
                expected = kit.T_base_from_phantom @ [*position, 1.0]
                assert g.pointing_error_m(base.tcp_pose, pt(expected[:3], "base_link")) < 1e-12
                tip = done.approach.tcp_pose.as_array()[:3, 3]
                surface = np.array(done.approach.surface_point_m)
                assert np.linalg.norm(tip - surface) == pytest.approx(standoff, abs=1e-14)
                assert np.sum((surface / AXES) ** 2) == pytest.approx(1.0, abs=1e-12)
                # The commanded position is outside; the target is not where the robot goes.
                assert not phantom.composite().contains(pt(tip))
                assert np.linalg.norm(tip - position) >= standoff

    def test_pose_is_rigid_and_points_at_the_target(self, phantom: g.PhantomSurfaces) -> None:
        target = np.array([0.021, -0.034, 0.027])
        done = g.compute_approach(pt(target), phantom)
        pose = done.approach.tcp_pose.as_array()
        np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-15)
        assert np.linalg.det(pose[:3, :3]) == pytest.approx(1.0, abs=1e-15)
        to_target = target - pose[:3, 3]
        np.testing.assert_allclose(pose[:3, 2], to_target / np.linalg.norm(to_target), atol=1e-14)
        assert done.approach.standoff_m == 0.05
        assert done.target_depth_m == pytest.approx(-BODY.signed_distance_m(pt(target)))

    def test_default_direction_is_the_nearest_surface_normal(
        self, phantom: g.PhantomSurfaces
    ) -> None:
        target = np.array([0.01, 0.015, 0.06])
        done = g.compute_approach(pt(target), phantom)
        assert not done.elevation_raised
        assert done.direction_source == "default"
        np.testing.assert_allclose(
            done.surface_intersection.position_m, done.nearest_surface_point.position_m, atol=1e-12
        )
        assert done.surface_intersection.distance_m == pytest.approx(done.target_depth_m)

    @pytest.mark.parametrize("target", [(0.06, 0.02, -0.01), (-0.03, 0.05, -0.05)])
    def test_low_default_direction_is_lifted(self, phantom: g.PhantomSurfaces, target: Any) -> None:
        done = g.compute_approach(pt(target), phantom)
        assert done.elevation_raised
        assert done.elevation_rad == pytest.approx(math.radians(45))
        normal, chosen = done.nearest_surface_point.outward_normal, done.approach_direction
        assert math.atan2(normal[1], normal[0]) == pytest.approx(math.atan2(chosen[1], chosen[0]))

    def test_straight_down_default_becomes_up(self, phantom: g.PhantomSurfaces) -> None:
        done = g.compute_approach(pt([0, 0, -0.084]), phantom)
        assert done.approach_direction == (0.0, 0.0, 1.0)

    def test_minimum_elevation_is_checked(self, phantom: g.PhantomSurfaces) -> None:
        with pytest.raises(CortexNavError) as info:
            g.compute_approach(pt([0, 0, 0]), phantom, min_elevation_rad=2.0)
        assert info.value.affected == "min_elevation_rad"

    def test_roll_rule(self) -> None:
        R, reference, degenerate = g.pointer_orientation([0.0, 0.0, 1.0])
        np.testing.assert_array_equal(R, np.diag([1.0, -1.0, -1.0]))
        assert (reference, degenerate) == ("phantom_+x", False)
        R, _, _ = g.pointer_orientation([0.48, -0.36, 0.8])
        assert R[:, 0] @ [1, 0, 0] == pytest.approx(math.sqrt(1 - 0.48**2))

    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_roll_when_parallel_to_the_reference(self, sign: float) -> None:
        R, reference, degenerate = g.pointer_orientation([sign, 0.0, 0.0])
        assert (reference, degenerate) == ("phantom_+y", True)
        np.testing.assert_allclose(R[:, 0], [0, 1, 0], atol=1e-15)
        np.testing.assert_allclose(R[:, 2], [-sign, 0, 0], atol=1e-15)
        assert np.linalg.det(R) == pytest.approx(1.0)

    def test_roll_is_deterministic_and_stable(self, rng: np.random.Generator) -> None:
        for direction in ([0.3, -0.5, 0.8], [0.9, 0.3, 0.3], [1.0, 1e-5, 0.0]):
            d = np.array(direction) / np.linalg.norm(direction)
            R = g.pointer_orientation(d)[0]
            np.testing.assert_array_equal(R, g.pointer_orientation(d)[0])
            for _ in range(20):
                nudged = d + rng.normal(size=3) * 1e-9
                other = g.pointer_orientation(nudged / np.linalg.norm(nudged))[0]
                assert np.max(np.abs(other - R)) < 1e-7

    @pytest.mark.parametrize(
        ("change", "code", "affected"),
        [
            ({"target": (0.09, 0, 0)}, ErrorCode.TARGET_OUTSIDE_PHANTOM, "target:p1"),
            ({"target": (0.05, 0.05, -0.095)}, ErrorCode.TARGET_OUTSIDE_PHANTOM, "target:p1"),
            ({"standoff_m": 0.0}, ErrorCode.INVALID_INPUT, "standoff_m"),
            ({"standoff_m": -0.05}, ErrorCode.INVALID_INPUT, "standoff_m"),
            ({"standoff_m": math.nan}, ErrorCode.INVALID_INPUT, "standoff_m"),
            ({"direction": (0, 0, 2)}, ErrorCode.INVALID_INPUT, "approach_direction"),
            ({"direction": (0, 0, 0)}, ErrorCode.INVALID_INPUT, "approach_direction"),
            ({"direction": (0, 0, -1)}, ErrorCode.INVALID_INPUT, "approach_direction"),
            ({"direction": (0.6, 0, -0.8)}, ErrorCode.INVALID_INPUT, "approach_direction"),
        ],
    )
    def test_refusals(
        self, phantom: g.PhantomSurfaces, change: dict[str, Any], code: ErrorCode, affected: str
    ) -> None:
        target = pt(change.pop("target", (0.01, 0.02, 0.03)))
        if "direction" in change:
            change["direction"] = g.ApproachDirection(vector=change["direction"])
        with pytest.raises(CortexNavError) as info:
            g.compute_approach(target, phantom, **change)
        assert info.value.code is code
        assert info.value.affected == affected

    def test_wrong_frames(self, phantom: g.PhantomSurfaces, kit: Any) -> None:
        with pytest.raises(CortexNavError) as info:
            g.compute_approach(pt([0, 0, 0], "base_link"), phantom)
        assert info.value.code is ErrorCode.FRAME_MISMATCH
        with pytest.raises(CortexNavError) as info:
            g.compute_approach(
                pt([0, 0, 0]),
                phantom,
                direction=g.ApproachDirection(frame="base_link", vector=(0, 0, 1)),
            )
        assert info.value.code is ErrorCode.FRAME_MISMATCH
        approach = g.compute_approach(pt([0, 0, 0]), phantom).approach
        wrong = kit.transform(np.eye(4), "base_link", "camera", "wrong")
        with pytest.raises(CortexNavError) as info:
            g.transform_approach(approach, wrong)
        assert info.value.code is ErrorCode.FRAME_MISMATCH

    def test_attachment_in_the_way(self) -> None:
        board = g.BoxSurface(id="marker", size_m=(0.02, 0.2, 0.2), center_m=(0.1, 0, 0))
        phantom = g.PhantomSurfaces(body=BODY, attachments=(board,))
        with pytest.raises(CortexNavError, match="marker") as info:
            g.compute_approach(
                pt([0, 0, 0]), phantom, direction=g.ApproachDirection(vector=(1, 0, 0))
            )
        assert info.value.details["geometry_id"] == "marker"
        g.compute_approach(pt([0, 0, 0]), phantom, direction=g.ApproachDirection(vector=(-1, 0, 0)))

    def test_target_on_the_surface(self, phantom: g.PhantomSurfaces) -> None:
        done = g.compute_approach(pt([0, 0, 0.085]), phantom)
        assert done.target_depth_m == pytest.approx(0, abs=1e-12)
        np.testing.assert_allclose(done.approach.tcp_pose.as_array()[:3, 3], [0, 0, 0.135])

    def test_transform_keeps_time_and_validity(self, phantom: g.PhantomSurfaces, kit: Any) -> None:
        approach = g.compute_approach(pt([0.01, 0.02, 0.03]), phantom).approach
        live = kit.transform(
            kit.T_base_from_phantom,
            "base_link",
            "phantom",
            "live",
            lifetime=TransformLifetime.TRANSIENT,
            timestamp_utc=kit.utc,
            acquisition_monotonic_ns=77,
        )
        assert g.transform_approach(approach, live).tcp_pose.acquisition_monotonic_ns == 77
        lost = live.invalidated("too old")
        with pytest.raises(CortexNavError, match="too old"):
            g.transform_approach(approach, lost)
        shown = g.transform_approach(approach, lost, allow_invalid=True)
        assert not shown.tcp_pose.valid


class TestErrorMeasures:
    def test_endpoint_error(self, kit: Any) -> None:
        a = kit.rigid((10, 20, 30), (0.4, 0.1, 0.3))
        b = a.copy()
        b[:3, 3] += [0.0003, -0.0004, 0.0012]
        b[:3, :3] = b[:3, :3] @ Rotation.from_rotvec([0, 0.01, 0]).as_matrix()
        make = kit.transform
        error = g.tcp_endpoint_error(
            make(b, "base_link", "pointer_tip", "b"), make(a, "base_link", "pointer_tip", "a")
        )
        assert error.translation_m == pytest.approx(0.0013)
        assert error.rotation_rad == pytest.approx(0.01)
        with pytest.raises(CortexNavError) as info:
            g.tcp_endpoint_error(
                make(b, "base_link", "tool0", "b"), make(a, "base_link", "pointer_tip", "a")
            )
        assert info.value.code is ErrorCode.FRAME_MISMATCH
        with pytest.raises(CortexNavError):
            g.tcp_endpoint_error(
                make(b, "phantom", "pointer_tip", "b"), make(a, "base_link", "pointer_tip", "a")
            )

    def test_pointing_error(self, kit: Any) -> None:
        pose = kit.transform(np.eye(4), "base_link", "pointer_tip", "tip")
        assert g.pointing_error_m(pose, pt([0.003, 0.004, 0.2], "base_link")) == pytest.approx(
            0.005
        )
        behind = pt([0.0, 0.0, -0.2], "base_link")
        assert g.pointing_error_m(pose, behind) == pytest.approx(0.2)
        with pytest.raises(CortexNavError):
            g.pointing_error_m(pose, pt([0, 0, 0.2]))


def ur5e_flange(q: np.ndarray) -> np.ndarray:
    """Forward kinematics from the published UR5e Denavit-Hartenberg parameters."""
    pose = np.eye(4)
    rows = (
        (0.1625, 0.0, math.pi / 2),
        (0.0, -0.425, 0.0),
        (0.0, -0.3922, 0.0),
        (0.1333, 0.0, math.pi / 2),
        (0.0997, 0.0, -math.pi / 2),
        (0.0996, 0.0, 0.0),
    )
    for angle, (d, a, alpha) in zip(q, rows, strict=True):
        c, s, ca, sa = math.cos(angle), math.sin(angle), math.cos(alpha), math.sin(alpha)
        pose = pose @ np.array(
            [
                [c, -s * ca, s * sa, a * c],
                [s, c * ca, -c * sa, a * s],
                [0, sa, ca, d],
                [0, 0, 0, 1],
            ]
        )
    return pose


class TestWorkspace:
    def test_never_refuses_a_pose_the_arm_can_take(
        self, workcell: Workcell, kit: Any, rng: np.random.Generator
    ) -> None:
        """The reach bounds are necessary conditions, checked on real forward kinematics."""
        tool = np.array(workcell.pointer_tool.T_tool0_from_pointer_tip)
        joints = list(rng.uniform(-math.pi, math.pi, (3000, 6)))
        joints += [
            np.array([0.3, a, 0.0, b, 1.0, 0]) for a in (0, -1, -2) for b in (0, 1.57, -1.57)
        ]
        farthest, nearest = 0.0, 1.0
        for q in joints:
            tcp = kit.transform(ur5e_flange(q) @ tool, "base_link", "pointer_tip", "tip")
            report = workcell.check_workspace(tcp)
            assert report.within_reach, report.findings
            farthest = max(farthest, report.wrist_distance_m)
            nearest = min(nearest, report.wrist_axis_distance_m)
        # The bounds are also tight: configurations come close to both.
        assert farthest > 0.92
        assert nearest < 0.14

    def test_findings(self, workcell: Workcell, kit: Any) -> None:
        def report(x: float, z: float) -> g.WorkspaceReport:
            down = np.diag([1.0, -1.0, -1.0, 1.0])
            down[:3, 3] = (x, 0.0, z)
            return workcell.check_workspace(kit.transform(down, "base_link", "pointer_tip", "tip"))

        assert report(0.45, 0.24).passed
        assert not report(1.2, 0.24).within_reach
        assert not report(0.05, 0.24).within_reach
        low = report(0.45, -0.01)
        assert low.within_reach
        assert not low.above_table
        assert low.lowest_tool_height_m == pytest.approx(-0.01)
        assert "below the table" in low.findings[0]
