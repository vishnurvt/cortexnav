"""The phantom design: the default manifest and the rules a design must satisfy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import FRAME_PHANTOM
from mri_robot_core.phantom_spec import (
    MAX_FIDUCIAL_DEPTH_M,
    MIN_FIDUCIAL_SPREAD_M,
    MIN_MARKER_COVER_M,
    MIN_MIRROR_DISTANCE_M,
    PhantomSpec,
    default_phantom_spec_path,
    load_phantom_spec,
    shape_gauge,
)


def _document() -> dict[str, Any]:
    document: dict[str, Any] = json.loads(default_phantom_spec_path().read_text("utf-8"))
    return document


def _load_changed(tmp_path: Path, document: dict[str, Any]) -> PhantomSpec:
    path = tmp_path / "phantom.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return load_phantom_spec(path)


def _kabsch_rms_m(moving: np.ndarray, fixed: np.ndarray) -> float:
    """RMS residual of the best rigid fit of ``moving`` onto ``fixed`` (paired points)."""
    a, b = moving - moving.mean(axis=0), fixed - fixed.mean(axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
    return float(np.sqrt(np.mean(np.sum((a @ rotation.T - b) ** 2, axis=1))))


def test_default_design_has_the_documented_body_and_plate(phantom_spec: PhantomSpec) -> None:
    assert phantom_spec.frame == FRAME_PHANTOM
    assert phantom_spec.body.id == "phantom_body"
    assert phantom_spec.body.semi_axes_m == (0.075, 0.095, 0.085)
    assert phantom_spec.base_plate.id == "phantom_base_plate"
    assert phantom_spec.base_plate.size_m == (0.24, 0.30, 0.02)
    assert phantom_spec.base_plate.top_z_m == -0.085
    # The plate's top face touches the lowest point of the body.
    assert phantom_spec.base_plate.top_z_m == -phantom_spec.body.semi_axes_m[2]
    assert phantom_spec.base_plate.center_m == pytest.approx((0.0, 0.0, -0.095))


def test_default_design_has_enough_fiducials_and_targets(phantom_spec: PhantomSpec) -> None:
    assert len(phantom_spec.fiducials) == 12
    assert len(phantom_spec.targets) == 24
    assert len(phantom_spec.structures) == 5
    ids = [item.id for item in (*phantom_spec.fiducials, *phantom_spec.targets)]
    assert len(set(ids)) == 36
    assert all(item.label for item in phantom_spec.fiducials)
    sides = [item.side for item in phantom_spec.fiducials]
    assert sides.count("left") == sides.count("right") == 6
    for item in phantom_spec.fiducials:
        if "Right" in item.label:
            assert item.side == "right"
        if "Left" in item.label:
            assert item.side == "left"


def test_fiducial_markers_sit_just_under_the_surface(phantom_spec: PhantomSpec) -> None:
    positions = phantom_spec.fiducial_positions_m()
    radius = phantom_spec.fiducial_marker.radius_m
    lower, upper = phantom_spec.body.depth_bounds_m(positions)
    assert np.all(phantom_spec.body.contains(positions))
    assert lower.min() >= radius + MIN_MARKER_COVER_M
    assert upper.max() <= MAX_FIDUCIAL_DEPTH_M
    # Exact depth by a fine search over the surface: every marker centre is 8 mm deep.
    u = np.linspace(0.0, np.pi, 721)
    v = np.linspace(0.0, 2.0 * np.pi, 1441)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    a, b, c = phantom_spec.body.semi_axes_m
    surface = np.stack(
        [a * np.sin(uu) * np.cos(vv), b * np.sin(uu) * np.sin(vv), c * np.cos(uu)], axis=-1
    ).reshape(-1, 3)
    for position in positions:
        depth = np.linalg.norm(surface - position, axis=1).min()
        assert depth == pytest.approx(0.008, abs=1e-4)


def test_fiducials_are_spread_non_coplanar_and_asymmetric(phantom_spec: PhantomSpec) -> None:
    positions = phantom_spec.fiducial_positions_m()
    centred = positions - positions.mean(axis=0)
    spread = np.linalg.svd(centred, compute_uv=False) / np.sqrt(len(positions))
    assert spread[-1] > MIN_FIDUCIAL_SPREAD_M  # far from any plane
    assert spread[0] / spread[-1] < 3.0  # and spread in all three directions
    pairwise = np.linalg.norm(positions[:, None] - positions[None], axis=2)
    assert pairwise[np.triu_indices(len(positions), 1)].min() > 0.02
    mirrored = positions * [-1.0, 1.0, 1.0]
    nearest = np.linalg.norm(mirrored[:, None] - positions[None], axis=2).min()
    assert nearest > MIN_MIRROR_DISTANCE_M


@pytest.mark.failure_scenario
def test_a_left_right_mirrored_phantom_cannot_be_fitted_rigidly(phantom_spec: PhantomSpec) -> None:
    """The guard against a left/right flip: no rotation and translation brings the mirrored
    fiducials back onto the design, so a flipped image shows up as a large fit residual."""
    positions = phantom_spec.fiducial_positions_m()
    mirrored = positions * [-1.0, 1.0, 1.0]
    assert _kabsch_rms_m(positions, positions) < 1e-12
    assert _kabsch_rms_m(mirrored, positions) > 0.005  # more than 5 mm RMS
    # A rigid motion of the true phantom, by contrast, fits exactly.
    angle = 0.7
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )
    assert _kabsch_rms_m(positions @ rotation.T + [0.01, -0.02, 0.03], positions) < 1e-12


def test_targets_and_structures_are_inside_the_body(phantom_spec: PhantomSpec) -> None:
    targets = phantom_spec.target_positions_m()
    lower, _ = phantom_spec.body.depth_bounds_m(targets)
    assert lower.min() > phantom_spec.target_marker.radius_m + MIN_MARKER_COVER_M
    # Targets are independent of the fiducials and of each other.
    fiducials = phantom_spec.fiducial_positions_m()
    assert np.linalg.norm(targets[:, None] - fiducials[None], axis=2).min() > 0.01
    pairwise = np.linalg.norm(targets[:, None] - targets[None], axis=2)
    assert pairwise[np.triu_indices(len(targets), 1)].min() > 0.02
    assert np.count_nonzero(targets[:, 0] > 0) == 12
    for structure in phantom_spec.structures:
        centre = np.array(structure.center_m)
        assert float(structure.gauge(centre)[0]) == pytest.approx(0.0, abs=1e-12)
        assert phantom_spec.body.contains(centre)[0]


def test_internal_structures_differ_between_left_and_right(phantom_spec: PhantomSpec) -> None:
    """Sample the structures on a grid and on its mirror image: the two differ widely."""
    axes = [np.linspace(-s, s, 41) for s in phantom_spec.body.semi_axes_m]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    def occupied(points: np.ndarray) -> np.ndarray:
        inside = np.zeros(len(points), dtype=bool)
        for structure in phantom_spec.structures:
            inside |= structure.gauge(points) <= 1.0
        return inside

    here, mirrored = occupied(grid), occupied(grid * [-1.0, 1.0, 1.0])
    assert here.sum() > 500
    assert np.count_nonzero(here != mirrored) > 0.8 * here.sum()
    shapes = {structure.shape for structure in phantom_spec.structures}
    assert shapes == {"ellipsoid", "box", "cylinder"}
    # The two contrasts are not copies of each other: some structures are brighter than the
    # body in one and darker in the other.
    body = phantom_spec.body.signal
    inverted = [
        s.id
        for s in phantom_spec.structures
        if (s.signal.t1 - body.t1) * (s.signal.t2 - body.t2) < 0
    ]
    assert len(inverted) >= 3


def test_structure_gauges_match_their_shapes(phantom_spec: PhantomSpec) -> None:
    q = np.array([[0.6, 0.6, 0.6], [0.9, 0.0, 0.0], [0.8, 0.8, 0.0], [0.0, 0.0, 1.2]])
    assert shape_gauge("ellipsoid", q) == pytest.approx([np.sqrt(1.08), 0.9, np.sqrt(1.28), 1.2])
    assert shape_gauge("box", q) == pytest.approx([0.6, 0.9, 0.8, 1.2])
    assert shape_gauge("cylinder", q) == pytest.approx([np.sqrt(0.72), 0.9, np.sqrt(1.28), 1.2])
    rod = next(s for s in phantom_spec.structures if s.shape == "cylinder")
    axis = rod.rotation_phantom_from_structure()[:, 2]
    centre = np.array(rod.center_m)
    assert rod.gauge(centre + 0.99 * rod.half_extents_m[2] * axis)[0] < 1.0
    assert rod.gauge(centre + 1.01 * rod.half_extents_m[2] * axis)[0] > 1.0
    assert rod.bounding_radius_m == pytest.approx(np.hypot(0.007, 0.028))


def test_design_points_are_core_models_in_the_phantom_frame(phantom_spec: PhantomSpec) -> None:
    fiducials = phantom_spec.fiducial_points()
    targets = phantom_spec.target_points()
    assert len(fiducials) == 12
    assert len(targets) == 24
    assert {point.frame for point in (*fiducials, *targets)} == {"phantom"}
    assert fiducials[0].provenance == "phantom_design"
    assert fiducials[0].position_m == phantom_spec.fiducial("F01").position_m
    assert targets[3].position_m == phantom_spec.target("T04").position_m
    with pytest.raises(CortexNavError) as caught:
        phantom_spec.fiducial("F99")
    assert caught.value.code is ErrorCode.NOT_FOUND
    with pytest.raises(CortexNavError) as caught:
        phantom_spec.target("T99")
    assert caught.value.code is ErrorCode.NOT_FOUND


def test_design_holds_no_image_or_pose_information() -> None:
    """The design is knowledge about the object only: nothing about where it is in an image."""
    text = default_phantom_spec_path().read_text("utf-8")
    for word in ("image_reference", "image_moving", "T_image", "seed", "voxel", "oracle"):
        assert word not in text
    assert _document()["schema"] == "cortexnav.phantom"


@pytest.mark.failure_scenario
@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda d: d["fiducials"].__setitem__(slice(7, None), []), "at least 8 fiducials"),
        (lambda d: d["targets"].__setitem__(slice(10, None), []), "at least 20 evaluation targets"),
        (lambda d: d["fiducials"][1].update(id="F01"), "ids must be unique"),
        (
            lambda d: d["fiducials"][0].update(position_m=[0.0, 0.0, 0.0845]),
            "too close to the surface",
        ),
        (lambda d: d["fiducials"][0].update(position_m=[0.0, 0.0, 0.03]), "below the surface"),
        (
            lambda d: d["fiducials"][0].update(position_m=[0.2, 0.0, 0.0]),
            "too close to the surface",
        ),
        (lambda d: d["targets"][0].update(position_m=[0.0, 0.0, 0.084]), "not wholly inside"),
        (lambda d: d["structures"][0].update(center_m=[0.06, 0.0, 0.0]), "not wholly inside"),
        (lambda d: d["structures"][1].update(half_extents_m=[0.007, 0.008, 0.028]), "radius"),
        (lambda d: d["body"].update(semi_axes_m=[0.075, -0.095, 0.085]), "greater than 0"),
        (lambda d: d.update(frame="image_reference"), "phantom"),
        (lambda d: d.update(unknown_field=1), "Extra inputs"),
    ],
    ids=[
        "few-fiducials",
        "few-targets",
        "duplicate-id",
        "marker-at-surface",
        "marker-too-deep",
        "marker-outside",
        "target-at-surface",
        "structure-outside",
        "cylinder-radii",
        "negative-axis",
        "wrong-frame",
        "unknown-field",
    ],
)
def test_invalid_designs_are_rejected(tmp_path: Path, change: Any, expected: str) -> None:
    document = _document()
    change(document)
    with pytest.raises(CortexNavError) as caught:
        _load_changed(tmp_path, document)
    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert expected in caught.value.message


@pytest.mark.failure_scenario
def test_symmetric_or_flat_fiducial_layouts_are_rejected(tmp_path: Path) -> None:
    symmetric = _document()
    half = symmetric["fiducials"][:6]
    mirrored = [
        {**item, "id": f"M{n}", "position_m": [-item["position_m"][0], *item["position_m"][1:]]}
        for n, item in enumerate(half)
    ]
    symmetric["fiducials"] = [*half, *mirrored]
    with pytest.raises(CortexNavError) as caught:
        _load_changed(tmp_path, symmetric)
    assert "left/right symmetric" in caught.value.message

    one_sided = _document()
    one_sided["fiducials"] = [f for f in one_sided["fiducials"] if f["position_m"][0] > 0][:6] + [
        f for f in one_sided["fiducials"] if f["position_m"][0] < 0
    ][:2]
    with pytest.raises(CortexNavError) as caught:
        _load_changed(tmp_path, one_sided)
    assert "each side needs at least 3" in caught.value.message

    flat = _document()
    a, b, _ = flat["body"]["semi_axes_m"]
    ring = []
    for n in range(10):
        angle = 2.0 * np.pi * (n + 0.3 * np.sin(n)) / 10.0
        scale = 1.0 - 0.0095 / 0.075
        ring.append(
            {
                "id": f"R{n}",
                "label": f"Ring {n}",
                "position_m": [scale * a * np.cos(angle), scale * b * np.sin(angle), 0.0],
            }
        )
    flat["fiducials"] = ring
    with pytest.raises(CortexNavError) as caught:
        _load_changed(tmp_path, flat)
    assert "too close to one plane" in caught.value.message


@pytest.mark.failure_scenario
def test_missing_or_unreadable_manifest_is_reported(tmp_path: Path) -> None:
    with pytest.raises(CortexNavError) as caught:
        load_phantom_spec(tmp_path / "absent.json")
    assert caught.value.code is ErrorCode.NOT_FOUND
    broken = tmp_path / "broken.json"
    broken.write_text("{ not json", encoding="utf-8")
    with pytest.raises(CortexNavError) as caught:
        load_phantom_spec(broken)
    assert caught.value.code is ErrorCode.INVALID_INPUT


def test_default_manifest_is_the_one_in_the_fixtures_folder() -> None:
    path = default_phantom_spec_path()
    assert path.name == "phantom_default.json"
    assert path.parent.name == "manifests"
    assert path.parent.parent.name == "fixtures"
    assert load_phantom_spec() == load_phantom_spec(path)
