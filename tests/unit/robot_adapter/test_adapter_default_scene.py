"""The start-up scene of the robot bridge comes from the workcell manifest and nowhere else."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mri_robot_core.geometry import PhantomSurfaces
from mri_robot_core.workcell import build_collision_scene, default_workcell_path, load_workcell

REPO_ROOT = Path(__file__).resolve().parents[3]
DESCRIPTION_PACKAGE = REPO_ROOT / "ros2_ws" / "src" / "mri_robot_description"


@pytest.fixture
def manifest() -> dict[str, Any]:
    return json.loads(default_workcell_path().read_text(encoding="utf-8"))


def test_start_up_scene_is_the_table_of_the_core_scene(
    default_scene: ModuleType, manifest: dict[str, Any]
) -> None:
    """The bridge starts with the same table the navigation core sends later."""
    scene = default_scene.default_scene_parameters(manifest)["default_scene"]
    workcell = load_workcell()
    phantom = PhantomSurfaces.ellipsoid_on_plate(
        semi_axes_m=(0.075, 0.095, 0.085), plate_size_m=(0.24, 0.30, 0.02), plate_top_z_m=-0.085
    )
    core = build_collision_scene(workcell, workcell.nominal_phantom_pose(), phantom)
    table = next(item for item in core.objects if item.id == "table")
    pose = np.array(table.T_base_link_from_object)

    assert scene["object_ids"] == ["table"]
    assert scene["revision"] == f"builtin-{workcell.id}-r{workcell.revision}"
    assert set(scene) == {"revision", "object_ids", "table"}
    assert scene["table"]["type"] == table.type == "box"
    assert table.size_m is not None
    assert scene["table"]["dimensions"] == list(table.size_m)
    np.testing.assert_array_equal(scene["table"]["position"], pose[:3, 3])
    np.testing.assert_array_equal(scene["table"]["orientation_xyzw"], [0.0, 0.0, 0.0, 1.0])
    assert scene["table"]["allowed_base_contact"] is table.allowed_base_contact is True
    # The table top is the plane z = 0 of base_link.
    assert scene["table"]["position"][2] + scene["table"]["dimensions"][2] / 2.0 == 0.0


def test_revision_label_is_a_valid_scene_revision(
    default_scene: ModuleType, validation: ModuleType, manifest: dict[str, Any]
) -> None:
    label = default_scene.default_scene_revision(manifest)
    assert label == "builtin-workcell-default-r2"
    assert validation.REVISION.match(label)
    manifest["revision"] = 3
    assert default_scene.default_scene_revision(manifest) == "builtin-workcell-default-r3"


def test_obstacles_keep_their_pose(default_scene: ModuleType, manifest: dict[str, Any]) -> None:
    rotation = Rotation.from_rotvec([0.4, -0.3, 1.1])
    manifest["obstacles"] = [
        {
            "id": "shelf",
            "frame": "base_link",
            "kind": "box",
            "size_m": [0.5, 0.25, 0.03],
            "center_m": [0.1, -0.45, 0.33],
            "rotation": rotation.as_matrix().tolist(),
        },
        {"id": "stop_block", "frame": "base_link", "kind": "box", "size_m": [0.04, 0.05, 0.06]},
    ]
    scene = default_scene.default_scene_parameters(manifest)["default_scene"]
    assert scene["object_ids"] == ["table", "shelf", "stop_block"]
    shelf = scene["shelf"]
    assert shelf["dimensions"] == [0.5, 0.25, 0.03]
    assert shelf["position"] == [0.1, -0.45, 0.33]
    np.testing.assert_allclose(
        Rotation.from_quat(shelf["orientation_xyzw"]).as_matrix(), rotation.as_matrix(), atol=1e-12
    )
    assert shelf["allowed_base_contact"] is False
    assert scene["stop_block"]["position"] == [0.0, 0.0, 0.0]
    assert scene["stop_block"]["orientation_xyzw"] == [0.0, 0.0, 0.0, 1.0]
    for value in (*shelf["dimensions"], *shelf["position"], *shelf["orientation_xyzw"]):
        assert type(value) is float


@pytest.mark.parametrize(
    ("edit", "fragment"),
    [
        (lambda d: d.update(schema="cortexnav.workcell_scene"), "schema"),
        (lambda d: d.update(schema_version=2), "version 1"),
        (lambda d: d.pop("table"), "needs a table"),
        (lambda d: d["table"].update(id="desk"), "needs a table"),
        (lambda d: d["table"].update(frame="phantom"), "expressed in base_link"),
        (lambda d: d["table"].update(kind="ellipsoid"), "must be a box"),
        (lambda d: d["table"].update(size_m=[1.6, 1.2]), "3 numbers"),
        (lambda d: d["table"].update(size_m=[1.6, 0.0, 0.05]), "lengths in metres"),
        (lambda d: d["table"].update(size_m=[1600.0, 1200.0, 50.0]), "at most 10"),
        (lambda d: d["table"].update(size_m=[1.6, True, 0.05]), "3 numbers"),
        (lambda d: d["table"].update(center_m=[400.0, 0.0, -25.0]), "more than 10 m away"),
        (lambda d: d["table"].update(rotation=[[1, 0, 0], [0, 1, 0]]), "three rows"),
        (lambda d: d["table"].update(rotation=[[2, 0, 0], [0, 1, 0], [0, 0, 1]]), "not a rotation"),
        (
            lambda d: d["table"].update(rotation=[[1, 0, 0], [0, -1, 0], [0, 0, 1]]),
            "not a rotation",
        ),
        (lambda d: d.update(obstacles={"a": 1}), "list of boxes"),
        (lambda d: d.update(obstacles=["shelf"]), "list of boxes"),
        (lambda d: d["obstacles"].append(copy.deepcopy(d["table"])), "more than once"),
        (lambda d: d["obstacles"].append({**d["table"], "id": "a.b"}), "cannot name"),
        (lambda d: d["obstacles"].append({**d["table"], "id": "a b"}), "cannot name"),
        (lambda d: d["obstacles"].append({**d["table"], "id": None}), "cannot name"),
    ],
)
def test_unusable_manifest_is_refused(
    default_scene: ModuleType, manifest: dict[str, Any], edit: Any, fragment: str
) -> None:
    edit(manifest)
    with pytest.raises(ValueError, match=fragment):
        default_scene.default_scene_parameters(manifest)


def test_description_package_installs_the_manifest_and_keeps_no_copy() -> None:
    """One description of the table: the build installs the manifest itself."""
    cmake = (DESCRIPTION_PACKAGE / "CMakeLists.txt").read_text(encoding="utf-8")
    match = re.search(r'"\$\{CMAKE_CURRENT_SOURCE_DIR\}/([^"]*workcell_default\.json)"', cmake)
    assert match is not None
    # The same file, however the checkout is reached: it may be mounted at a second path.
    assert (DESCRIPTION_PACKAGE / match.group(1)).samefile(default_workcell_path())
    assert "RENAME workcell_default.json" in cmake
    copies = [
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / "ros2_ws" / "src").rglob("*workcell*")
        if path.is_file()
    ]
    assert copies == []
    launch = (REPO_ROOT / "ros2_ws/src/mri_robot_bringup/launch/robot.launch.py").read_text(
        encoding="utf-8"
    )
    assert '"config", "workcell_default.json"' in launch
    assert "from mri_robot_bridge.default_scene import default_scene_parameters" in launch
