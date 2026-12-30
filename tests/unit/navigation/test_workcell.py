"""The workcell manifest, the collision scene and the scenario definitions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mri_robot_core import workcell as w
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.geometry import BoxSurface, PhantomSurfaces
from mri_robot_core.models import Ray


def manifest() -> dict[str, Any]:
    return json.loads(w.default_workcell_path().read_text(encoding="utf-8"))


class TestManifest:
    def test_nominal_values(self, workcell: w.Workcell) -> None:
        assert workcell.table_top_z_m == pytest.approx(0.0)
        np.testing.assert_allclose(
            workcell.nominal_phantom_pose().as_array()[:3, 3], [0.45, 0.0, 0.105]
        )
        tool = workcell.pointer_tool.transform()
        assert tool.name == "T_tool0_from_pointer_tip"
        assert tool.calibration_id == workcell.pointer_tool.id
        np.testing.assert_allclose(tool.as_array()[:3, 3], [0, 0, 0.12])
        assert workcell.default_standoff_m == 0.05
        policy = workcell.thresholds.policy
        assert policy.max_phantom_translation_m == 0.002
        assert np.degrees(policy.max_phantom_rotation_rad) == pytest.approx(1.0)
        assert policy.max_tracking_age_s == 0.25
        assert "not device safety" in workcell.thresholds.status

    def test_round_trip(self, workcell: w.Workcell) -> None:
        assert w.Workcell.model_validate_json(workcell.model_dump_json()) == workcell
        assert workcell.updated(revision=2).revision == 2

    @pytest.mark.parametrize(
        ("edit", "fragment"),
        [
            (
                lambda d: d["pointer_tool"]["T_tool0_from_pointer_tip"][0].__setitem__(0, 2.0),
                "scale",
            ),
            (lambda d: d["table"].update(frame="phantom"), "base_link"),
            (lambda d: d["table"].update(id="desk"), "table"),
            (lambda d: d.update(default_standoff_m=0.0), "default_standoff_m"),
            (lambda d: d.update(unknown=1), "unknown"),
            (lambda d: d["scenarios"].append(d["scenarios"][0]), "unique"),
            (
                lambda d: d["nominal_T_base_link_from_phantom"][0].__setitem__(0, -1.0),
                "reflection",
            ),
        ],
    )
    def test_invalid_manifest(self, tmp_path: Path, edit: Any, fragment: str) -> None:
        data = manifest()
        edit(data)
        path = tmp_path / "cell.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(CortexNavError, match=fragment) as info:
            w.load_workcell(path)
        assert info.value.code is ErrorCode.INVALID_INPUT

    def test_missing_manifest(self, tmp_path: Path) -> None:
        with pytest.raises(CortexNavError) as info:
            w.load_workcell(tmp_path / "none.json")
        assert info.value.code is ErrorCode.NOT_FOUND


class TestScene:
    @pytest.fixture
    def pose(self, kit: Any) -> Any:
        return kit.transform(kit.T_base_from_phantom, "base_link", "phantom", "pose")

    def test_objects(self, workcell: w.Workcell, phantom: PhantomSurfaces, pose: Any) -> None:
        scene = w.build_collision_scene(workcell, pose, phantom)
        by_id = {item.id: item for item in scene.objects}
        assert set(by_id) == {"table", "phantom_body", "phantom_base_plate"}
        assert by_id["table"].allowed_base_contact
        assert not by_id["phantom_body"].allowed_base_contact
        plate = np.array(by_id["phantom_base_plate"].T_base_link_from_object)
        np.testing.assert_allclose(plate[:, 3], pose.as_array() @ [0, 0, -0.095, 1], atol=1e-15)
        body = by_id["phantom_body"]
        assert body.type == "mesh"
        assert 0 < body.max_deviation_m <= 0.0005
        assert scene.revision < 2**53

    def test_bridge_body(self, workcell: w.Workcell, phantom: PhantomSurfaces, pose: Any) -> None:
        body = w.build_collision_scene(workcell, pose, phantom).to_bridge()
        assert set(body) == {"scene_revision", "frame_id", "objects"}
        assert isinstance(body["scene_revision"], str)
        json.dumps(body, allow_nan=False)
        common = {"id", "type", "pose", "allowed_base_contact"}
        for item in body["objects"]:
            shape = {"size_m"} if item["type"] == "box" else {"vertices_m", "triangles"}
            assert set(item) == common | shape
            assert item["pose"]["parent_frame"] == "base_link"
            assert item["pose"]["child_frame"] == item["id"]

    def test_revision_follows_geometry_only(
        self, workcell: w.Workcell, phantom: PhantomSurfaces, pose: Any
    ) -> None:
        base = w.build_collision_scene(workcell, pose, phantom)
        again = w.build_collision_scene(
            workcell.updated(revision=9, description="Other words."),
            pose.updated(id="other", source="elsewhere"),
            phantom,
        )
        assert again.revision == base.revision
        assert w.scene_is_current(base, workcell, phantom)

        nudged = pose.as_array()
        nudged[0, 3] += 1e-6
        box = BoxSurface(id="post", frame="base_link", size_m=(0.1, 0.1, 0.3), center_m=(0, 0.5, 0))
        table = workcell.table.updated(size_m=(1.6, 1.2, 0.051))
        plate = phantom.attachments[0]
        variants = [
            w.build_collision_scene(workcell, pose.updated(matrix=nudged), phantom),
            w.build_collision_scene(workcell, pose, phantom, extra_obstacles=(box,)),
            w.build_collision_scene(
                workcell, pose, phantom, extra_obstacles=(box.updated(id="pole"),)
            ),
            w.build_collision_scene(workcell.updated(table=table), pose, phantom),
            w.build_collision_scene(
                workcell,
                pose,
                phantom.updated(body=phantom.body.updated(semi_axes_m=(0.075, 0.095, 0.0851))),
            ),
            w.build_collision_scene(
                workcell,
                pose,
                phantom.updated(attachments=(plate.updated(center_m=(0, 0, -0.0951)),)),
            ),
            w.build_collision_scene(workcell, pose, phantom, mesh_max_deviation_m=0.005),
        ]
        revisions = {base.revision, *(item.revision for item in variants)}
        assert len(revisions) == len(variants) + 1
        assert not w.scene_is_current(base, workcell.updated(table=table), phantom)

    def test_refusals(self, workcell: w.Workcell, phantom: PhantomSurfaces, pose: Any) -> None:
        cases = [
            (pose.inverse(), (), ErrorCode.FRAME_MISMATCH),
            (pose.invalidated("stale"), (), ErrorCode.INVALID_TRANSFORM),
            (pose, (BoxSurface(id="x", size_m=(1, 1, 1)),), ErrorCode.FRAME_MISMATCH),
            (pose, (workcell.table,), ErrorCode.INVALID_INPUT),
        ]
        for T, extra, code in cases:
            with pytest.raises(CortexNavError) as info:
                w.build_collision_scene(workcell, T, phantom, extra_obstacles=extra)
            assert info.value.code is code

    def test_object_shape_is_checked(self) -> None:
        with pytest.raises(ValueError, match="size_m only"):
            w.CollisionObject(id="x", type="box", T_base_link_from_object=np.eye(4))


class TestScenarios:
    def test_every_kind_is_present(self, workcell: w.Workcell) -> None:
        kinds = {item.kind for item in workcell.scenarios}
        assert kinds >= {
            "target_beyond_reach",
            "phantom_outside_workspace",
            "approach_blocked",
            "standoff_inside_table",
            "target_outside_phantom",
        }
        with pytest.raises(CortexNavError) as info:
            workcell.scenario("nothing")
        assert info.value.code is ErrorCode.NOT_FOUND

    @pytest.mark.failure_scenario
    def test_geometry_refuses_its_own(self, workcell: w.Workcell, phantom: PhantomSurfaces) -> None:
        for item in workcell.scenarios:
            case = w.build_scenario(workcell, item, phantom)
            if item.decided_by == "geometry":
                assert case.error is not None
                assert case.error.code is item.expected_code
                assert case.approach_in_base_link is None
            else:
                assert case.error is None
                assert case.approach_in_base_link is not None

    @pytest.mark.parametrize("name", ["target-beyond-reach", "phantom-outside-workspace"])
    def test_out_of_reach_has_no_joint_solution(
        self, workcell: w.Workcell, phantom: PhantomSurfaces, name: str
    ) -> None:
        """The reach bound is a necessary condition, so failing it proves the case."""
        case = w.build_scenario(workcell, workcell.scenario(name), phantom)
        assert case.workspace is not None
        assert not case.workspace.within_reach

    def test_blocked_goal_is_inside_the_obstacle(
        self, workcell: w.Workcell, phantom: PhantomSurfaces
    ) -> None:
        scenario = workcell.scenario("approach-blocked")
        case = w.build_scenario(workcell, scenario, phantom)
        approach = case.approach_in_base_link
        assert approach is not None
        slab = scenario.obstacles[0]
        assert slab.id in {item.id for item in case.scene.objects}
        tip = approach.pointing_ray
        backwards = Ray(
            frame="base_link", origin_m=tip.origin_m, direction=-np.array(tip.direction)
        )
        interval = slab.line_interval_m(backwards)
        assert interval is not None
        assert interval[0] < 0 < interval[1]
        # The obstacle does not touch the phantom, so only the approach is at fault.
        assert slab.center_m[2] - slab.size_m[2] / 2 > 0.105 + 0.085
        assert case.workspace is not None
        assert case.workspace.passed

    def test_standoff_is_inside_the_table(
        self, workcell: w.Workcell, phantom: PhantomSurfaces
    ) -> None:
        case = w.build_scenario(workcell, workcell.scenario("standoff-inside-table"), phantom)
        assert case.approach_in_base_link is not None
        tip = case.approach_in_base_link.pointing_ray.origin_m
        assert -0.05 < tip[2] < 0.0
        assert case.workspace is not None
        assert not case.workspace.above_table
