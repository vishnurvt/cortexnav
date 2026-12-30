"""The navigation core's collision scene is a valid ``PUT /v1/scene`` body.

``CollisionScene.to_bridge()`` and the robot bridge were written against the same interface
document, ``interfaces/robot_bridge_v1.yaml``. Here the core's output is held against that
document's request schema and against the adapter's own validator, without ROS. The same
body is sent to the running stack in ``tests/robot``.
"""

from __future__ import annotations

import json
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mri_robot_core import workcell as w
from mri_robot_core.geometry import BoxSurface, PhantomSurfaces
from mri_robot_core.models import Transform
from mri_robot_core.phantom_spec import load_phantom_spec
from mri_robot_tracking.manifest import load_tracking_manifest


def phantom_pose(
    rotation_vector_deg: tuple[float, float, float], xyz: tuple[float, ...]
) -> Transform:
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_rotvec(np.radians(rotation_vector_deg)).as_matrix()
    matrix[:3, 3] = xyz
    return Transform.from_array(
        matrix, id="pose", parent_frame="base_link", child_frame="phantom", source="test"
    )


@pytest.fixture(scope="module")
def cell() -> tuple[w.Workcell, PhantomSurfaces]:
    """The shipped workcell and phantom with the tracking hardware installed."""
    workcell = w.load_workcell()
    spec = load_phantom_spec()
    phantom = PhantomSurfaces.ellipsoid_on_plate(
        semi_axes_m=spec.body.semi_axes_m,
        plate_size_m=spec.base_plate.size_m,
        plate_top_z_m=spec.base_plate.top_z_m,
    )
    return w.tracking_geometry(workcell, load_tracking_manifest()).install(workcell, phantom)


def scenes(cell: tuple[w.Workcell, PhantomSurfaces]) -> dict[str, w.CollisionScene]:
    workcell, phantom = cell
    oblique = phantom_pose((4.0, -7.0, 23.0), (0.46, 0.05, 0.13))
    shelf = BoxSurface(
        id="shelf.upper-1",
        frame="base_link",
        size_m=(0.5, 0.25, 0.03),
        center_m=(0.1, -0.45, 0.33),
        rotation=Rotation.from_rotvec([0.4, -0.3, 1.1]).as_matrix(),
    )
    found = {
        "nominal": w.build_collision_scene(workcell, workcell.nominal_phantom_pose(), phantom),
        "oblique with an extra obstacle": w.build_collision_scene(
            workcell, oblique, phantom, extra_obstacles=(shelf,)
        ),
        "coarse mesh": w.build_collision_scene(
            workcell, oblique, phantom, mesh_max_deviation_m=0.01
        ),
        "fine mesh": w.build_collision_scene(workcell, oblique, phantom, mesh_max_deviation_m=5e-5),
    }
    for scenario in workcell.scenarios:
        found[f"scenario {scenario.id}"] = w.build_scenario(workcell, scenario, phantom).scene
    return found


SCENE_NAMES = (
    "nominal",
    "oblique with an extra obstacle",
    "coarse mesh",
    "fine mesh",
    "scenario target-beyond-reach",
    "scenario phantom-outside-workspace",
    "scenario approach-blocked",
    "scenario standoff-inside-table",
    "scenario target-outside-phantom",
    "scenario direction-through-plate",
)


@pytest.fixture(scope="module")
def built(cell: tuple[w.Workcell, PhantomSurfaces]) -> dict[str, w.CollisionScene]:
    found = scenes(cell)
    assert tuple(found) == SCENE_NAMES
    return found


@pytest.mark.parametrize("name", SCENE_NAMES)
def test_body_conforms_to_the_request_schema(
    built: dict[str, w.CollisionScene], interface: Any, name: str
) -> None:
    body = json.loads(json.dumps(built[name].to_bridge(), allow_nan=False))
    assert interface.errors(interface.request_schema("PUT", "/v1/scene"), body) == []


@pytest.mark.parametrize("name", SCENE_NAMES)
def test_adapter_reads_the_body_as_the_core_wrote_it(
    built: dict[str, w.CollisionScene], validation: ModuleType, name: str
) -> None:
    scene = built[name]
    raw = json.dumps(scene.to_bridge(), allow_nan=False).encode("utf-8")
    request = validation.scene_request(validation.parse_json_object(raw))

    assert request.scene_revision == scene.label == str(scene.revision)
    assert [item.id for item in request.objects] == [item.id for item in scene.objects]
    for read, written in zip(request.objects, scene.objects, strict=True):
        assert read.type == written.type
        assert read.allowed_base_contact is written.allowed_base_contact
        np.testing.assert_array_equal(read.pose, written.T_base_link_from_object)
        if written.size_m is not None:
            assert written.type == "box"
            assert read.dimensions == list(written.size_m)
        else:
            np.testing.assert_array_equal(read.vertices, written.vertices_m)
            np.testing.assert_array_equal(read.triangles, written.triangles)


def test_only_the_table_may_touch_the_robot_base(built: dict[str, w.CollisionScene]) -> None:
    for scene in built.values():
        allowed = [
            item["id"] for item in scene.to_bridge()["objects"] if item["allowed_base_contact"]
        ]
        assert allowed == ["table"]


def test_revision_label_follows_the_content_on_both_sides(
    built: dict[str, w.CollisionScene], validation: ModuleType
) -> None:
    """Different content never shares a label, which the bridge would refuse."""
    labels = {name: scene.label for name, scene in built.items()}
    hashes = {
        name: validation.scene_request(json.loads(json.dumps(scene.to_bridge()))).content_sha256()
        for name, scene in built.items()
    }
    same_content: dict[str, set[str]] = {}
    for name, digest in hashes.items():
        same_content.setdefault(digest, set()).add(labels[name])
    assert all(len(found) == 1 for found in same_content.values())
    assert len(set(labels.values())) == len(set(hashes.values()))
    for label in labels.values():
        assert validation.REVISION.match(label)
        assert label.isdigit()


def test_scene_stays_within_the_bridge_limits(
    built: dict[str, w.CollisionScene], validation: ModuleType
) -> None:
    for scene in built.values():
        body = scene.to_bridge()
        assert len(body["objects"]) <= validation.MAX_OBJECTS
        assert len(json.dumps(body).encode("utf-8")) < validation.MAX_BODY_BYTES
        for item in body["objects"]:
            assert validation.IDENTIFIER.match(item["id"])
            if item["type"] == "mesh":
                assert 4 <= len(item["vertices_m"]) <= validation.MAX_MESH_VERTICES
                assert 4 <= len(item["triangles"]) <= validation.MAX_MESH_TRIANGLES


def test_object_id_longer_than_the_bridge_allows_is_refused_by_the_core() -> None:
    with pytest.raises(ValueError, match="at most 64"):
        w.CollisionObject(
            id="x" * 65, type="box", T_base_link_from_object=np.eye(4), size_m=(0.1, 0.1, 0.1)
        )


def test_approach_pose_gives_a_valid_plan_request(
    cell: tuple[w.Workcell, PhantomSurfaces], validation: ModuleType, interface: Any
) -> None:
    """The members of ``tcp_pose`` that the bridge accepts, and no others."""
    workcell, phantom = cell
    case = w.build_scenario(workcell, workcell.scenario("approach-blocked"), phantom)
    assert case.approach_in_base_link is not None
    pose = case.approach_in_base_link.tcp_pose
    target = {
        "parent_frame": pose.parent_frame,
        "child_frame": pose.child_frame,
        "convention": pose.convention,
        "translation_unit": pose.translation_unit,
        "matrix": [list(row) for row in pose.matrix],
    }
    body = json.loads(json.dumps({"target": target, "scene_revision": case.scene.label}))
    assert interface.errors(interface.request_schema("POST", "/v1/plans"), body) == []
    request = validation.plan_request(body)
    np.testing.assert_array_equal(request.target, pose.matrix)
    assert request.scene_revision == case.scene.label
    # The stored transform carries more than the bridge takes; sent whole, it is refused.
    whole = {"target": json.loads(pose.model_dump_json())}
    assert interface.errors(interface.request_schema("POST", "/v1/plans"), whole)
    with pytest.raises(validation.ApiError, match="unknown field"):
        validation.plan_request(whole)
