"""The workcell manifest, the collision scene and the scenario definitions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mri_robot_core import workcell as w
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.geometry import BoxSurface, PhantomSurfaces
from mri_robot_core.models import BoardCalibration, Ray, Transform
from mri_robot_tracking.calibration import board_object_points, board_size_m, project_points
from mri_robot_tracking.manifest import TrackingManifest, load_tracking_manifest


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
            (lambda d: d.pop("tracking_hardware"), "tracking_hardware"),
            (lambda d: d["tracking_hardware"]["marker_board"].update(thickness_m=0.0), "thickness"),
            (lambda d: d["tracking_hardware"]["camera_mount"].update(id="camera_body"), "ids of"),
            (lambda d: d["tracking_hardware"]["camera_body"].update(id="table"), "ids of"),
            (lambda d: d["tracking_hardware"]["camera_body"].pop("reason"), "reason"),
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


@dataclass(frozen=True)
class Appearance:
    margin_m: float


@dataclass(frozen=True)
class Calibration:
    board: BoardCalibration
    T_base_link_from_camera: Transform
    T_marker_board_from_phantom: Transform


@dataclass(frozen=True)
class Setup:
    """A tracking setup of the tests' own, shaped like the tracking manifest."""

    calibration: Calibration
    appearance: Appearance


def box_local(box: BoxSurface, points: Any) -> Any:
    """Points of the box's frame in the box's own axes, origin at its centre."""
    return (np.atleast_2d(points) - np.array(box.center_m)) @ np.array(box.rotation)


def box_corners(box: BoxSurface) -> Any:
    """The eight corners of a box in its frame."""
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    return np.array(box.center_m) + (signs * np.array(box.size_m) / 2.0) @ np.array(box.rotation).T


class TestTrackingHardware:
    @pytest.fixture
    def tracking(self) -> TrackingManifest:
        return load_tracking_manifest()

    @pytest.fixture
    def oblique(self, kit: Any) -> Setup:
        """A 3 x 2 board and a camera, both at poses unlike the shipped ones."""
        board = BoardCalibration(
            id="board-test",
            dictionary="DICT_4X4_50",
            markers_x=3,
            markers_y=2,
            marker_length_m=0.041,
            marker_separation_m=0.007,
            marker_ids=(4, 9, 2, 7, 5, 1),
            source="test",
            created_utc=kit.utc,
        )
        return Setup(
            Calibration(
                board,
                kit.transform(kit.T_base_from_camera, "base_link", "camera", "extrinsic"),
                kit.transform(kit.T_board_from_phantom, "marker_board", "phantom", "mount"),
            ),
            Appearance(margin_m=0.009),
        )

    def test_plate_matches_the_documented_pose(
        self, workcell: w.Workcell, tracking: TrackingManifest
    ) -> None:
        """Against docs/tracking.md: plate size, centre of the printed face, board origin."""
        plate = w.tracking_geometry(workcell, tracking).marker_board
        assert (plate.id, plate.frame) == ("phantom_marker_board", "phantom")
        np.testing.assert_allclose(plate.size_m, [0.206, 0.168, 0.02], atol=1e-12)
        grid = np.array(board_size_m(tracking.calibration.board))
        np.testing.assert_allclose(plate.size_m[:2], grid + 2 * 0.012, atol=1e-12)
        rotation = np.array(plate.rotation)
        face_centre = np.array(plate.center_m) - 0.01 * rotation[:, 2]
        np.testing.assert_allclose(face_centre, [0.012, 0.247, -0.082], atol=5e-6)
        origin = face_centre - rotation[:, :2] @ (grid / 2.0)
        np.testing.assert_allclose(origin, [-0.08380, 0.31247, -0.08188], atol=5e-6)
        documented = Rotation.from_quat([0.99937, 0.03492, 0.00331, -0.00536]).as_matrix()
        np.testing.assert_allclose(rotation, documented, atol=2e-5)

    def test_plate_lies_beside_the_base_plate_above_the_table(
        self, workcell: w.Workcell, phantom: PhantomSurfaces, tracking: TrackingManifest
    ) -> None:
        plate = w.tracking_geometry(workcell, tracking).marker_board
        corners = box_corners(plate)
        base_plate = phantom.attachments[0]
        assert isinstance(base_plate, BoxSurface)
        assert corners[:, 1].min() > base_plate.center_m[1] + base_plate.size_m[1] / 2.0
        nominal = workcell.nominal_phantom_pose().as_array()
        heights = (corners @ nominal[:3, :3].T + nominal[:3, 3])[:, 2]
        assert workcell.table_top_z_m < heights.min() < 0.002
        assert heights.max() < 0.105 - 0.075

    def test_every_marker_is_on_the_printed_face(
        self, workcell: w.Workcell, oblique: Setup
    ) -> None:
        plate = w.tracking_geometry(workcell, oblique).marker_board
        thickness = workcell.tracking_hardware.marker_board.thickness_m
        np.testing.assert_allclose(
            plate.size_m, [3 * 0.048 - 0.007 + 0.018, 2 * 0.048 - 0.007 + 0.018, thickness]
        )
        T_phantom_from_board = np.linalg.inv(oblique.calibration.T_marker_board_from_phantom.matrix)
        corners = board_object_points(oblique.calibration.board).reshape(-1, 3)
        in_phantom = corners @ T_phantom_from_board[:3, :3].T + T_phantom_from_board[:3, 3]
        local = box_local(plate, in_phantom)
        np.testing.assert_allclose(local[:, 2], -thickness / 2.0, atol=1e-12)
        half = np.array(plate.size_m[:2]) / 2.0
        np.testing.assert_allclose(np.abs(local[:, :2]).max(axis=0), half - 0.009, atol=1e-12)
        # The thickness extends along marker_board +z, away from the viewer.
        np.testing.assert_allclose(np.array(plate.rotation)[:, 2], T_phantom_from_board[:3, 2])

    def test_camera_body_surrounds_the_optical_centre(
        self, workcell: w.Workcell, oblique: Setup
    ) -> None:
        body, _ = w.tracking_geometry(workcell, oblique).obstacles
        T = np.array(oblique.calibration.T_base_link_from_camera.matrix)
        assert (body.id, body.frame, body.size_m) == ("camera_body", "base_link", (0.06, 0.06, 0.1))
        np.testing.assert_allclose(body.rotation, T[:3, :3], atol=1e-12)
        # From the lens front, 20 mm ahead of the optical centre, to 80 mm behind it.
        on_axis = T[:3, 3] + np.outer([0.02, -0.08], T[:3, 2])
        np.testing.assert_allclose(
            box_local(body, on_axis), [[0, 0, 0.05], [0, 0, -0.05]], atol=1e-12
        )

    def test_camera_mount_stands_behind_the_camera(
        self, workcell: w.Workcell, oblique: Setup
    ) -> None:
        _, mount = w.tracking_geometry(workcell, oblique).obstacles
        T = np.array(oblique.calibration.T_base_link_from_camera.matrix)
        assert (mount.id, mount.frame) == ("camera_mount", "base_link")
        np.testing.assert_array_equal(mount.rotation, np.eye(3))
        np.testing.assert_allclose(mount.size_m, [0.04, 0.04, T[2, 3] + 0.05 + 0.05])
        assert mount.center_m[2] - mount.size_m[2] / 2 == pytest.approx(-0.05)
        offset = np.array(mount.center_m[:2]) - T[:2, 3]
        assert np.linalg.norm(offset) == pytest.approx(0.05)
        # Exactly against the horizontal part of the viewing direction.
        assert offset @ T[:2, 2] == pytest.approx(-0.05 * np.linalg.norm(T[:2, 2]))

    def test_shipped_mount_is_not_in_the_image(
        self, workcell: w.Workcell, tracking: TrackingManifest
    ) -> None:
        _, mount = w.tracking_geometry(workcell, tracking).obstacles
        camera = tracking.calibration.camera
        T_camera_from_base = np.linalg.inv(tracking.calibration.T_base_link_from_camera.matrix)
        heights = np.linspace(-0.5, 0.5, 200)[:, None] * np.array([0.0, 0.0, mount.size_m[2]])
        edges = (box_corners(mount)[::2, :] * [1, 1, 0] + [0, 0, mount.center_m[2]])[:, None, :]
        points = (edges + heights).reshape(-1, 3)
        in_camera = points @ T_camera_from_base[:3, :3].T + T_camera_from_base[:3, 3]
        ahead = in_camera[in_camera[:, 2] > 0.01]
        assert len(ahead) > 400
        pixels = project_points(camera, ahead)
        inside = (
            (pixels[:, 0] > -0.5)
            & (pixels[:, 0] < camera.image_width_px - 0.5)
            & (pixels[:, 1] > -0.5)
            & (pixels[:, 1] < camera.image_height_px - 0.5)
        )
        assert not inside.any()

    def test_install(
        self, workcell: w.Workcell, phantom: PhantomSurfaces, tracking: TrackingManifest
    ) -> None:
        hardware = w.tracking_geometry(workcell, tracking)
        cell, equipped = hardware.install(workcell, phantom)
        assert [box.id for box in cell.obstacles] == ["camera_body", "camera_mount"]
        assert [part.id for part in equipped.attachments] == [
            "phantom_base_plate",
            "phantom_marker_board",
        ]
        pose = workcell.nominal_phantom_pose()
        scene = w.build_collision_scene(cell, pose, equipped)
        by_id = {item.id: item for item in scene.objects}
        assert set(by_id) == {
            "table",
            "phantom_body",
            "phantom_base_plate",
            "phantom_marker_board",
            "camera_body",
            "camera_mount",
        }
        board = np.array(by_id["phantom_marker_board"].T_base_link_from_object)
        np.testing.assert_allclose(
            board[:3, 3], np.add(hardware.marker_board.center_m, (0.45, 0.0, 0.105)), atol=1e-15
        )
        assert w.scene_is_current(scene, cell, equipped)
        assert not w.scene_is_current(scene, workcell, phantom)
        bare = w.build_collision_scene(workcell, pose, phantom)
        declared = workcell.tracking_hardware
        thicker = workcell.updated(
            tracking_hardware=declared.updated(
                marker_board=declared.marker_board.updated(thickness_m=0.021)
            )
        )
        thick_cell, thick_phantom = w.tracking_geometry(thicker, tracking).install(thicker, phantom)
        other = w.build_collision_scene(thick_cell, pose, thick_phantom)
        assert len({scene.revision, bare.revision, other.revision}) == 3
        with pytest.raises(CortexNavError) as info:
            hardware.install(cell, phantom)
        assert info.value.code is ErrorCode.INVALID_INPUT
        with pytest.raises(CortexNavError) as info:
            hardware.install(workcell, equipped)
        assert info.value.affected == "geometry:phantom_marker_board"

    def test_refusals(self, workcell: w.Workcell, oblique: Setup, kit: Any) -> None:
        calibration = oblique.calibration
        extrinsic, mount = (
            calibration.T_base_link_from_camera,
            calibration.T_marker_board_from_phantom,
        )
        down = kit.transform(
            kit.rigid((180.0, 0.0, 0.0), (0.5, 0.3, 0.9)), "base_link", "camera", "c"
        )
        low = workcell.tracking_hardware.updated(
            camera_mount=workcell.tracking_hardware.camera_mount.updated(base_z_m=1.2)
        )
        cases = [
            (
                workcell,
                Calibration(calibration.board, extrinsic.inverse(), mount),
                "FRAME_MISMATCH",
            ),
            (
                workcell,
                Calibration(calibration.board, extrinsic, mount.inverse()),
                "FRAME_MISMATCH",
            ),
            (
                workcell,
                Calibration(calibration.board, extrinsic.invalidated("lost"), mount),
                "INVALID_TRANSFORM",
            ),
            (workcell, Calibration(calibration.board, down, mount), "INVALID_INPUT"),
            (
                workcell.updated(tracking_hardware=low),
                Calibration(calibration.board, extrinsic, mount),
                "INVALID_INPUT",
            ),
        ]
        for cell, changed, code in cases:
            with pytest.raises(CortexNavError) as info:
                w.tracking_geometry(cell, Setup(changed, oblique.appearance))
            assert info.value.code.value == code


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
