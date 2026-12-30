"""The navigation state and the display document of the running service.

Each test builds a project with the project library, opens it in a real service process
and reads the navigation state over HTTP. The reference positions are the phantom design
and the pose the simulated phantom was placed at, both known to the test independently of
the service.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest


def _load_support() -> Any:
    name = "cortexnav_live_support"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).with_name("live_support.py")
        )
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


live = _load_support()

STANDOFF_M = 0.05
"""The default standoff of the workcell."""


@pytest.fixture(scope="module")
def service(shared_services):
    """The service as ``python -m mri_robot_service`` starts it, shared by this module."""
    return shared_services.start(plain=True)


@pytest.fixture
def make_project(service, shared_services, request):
    """Build and open navigation projects; their tracking is stopped when the test ends."""
    made: list[str] = []

    def make(**options: Any) -> str:
        seed = f"{request.node.name}/{len(made)}".encode()
        project_id = "prj_" + hashlib.sha256(seed).hexdigest()[:10]
        live.navigation_project(service, shared_services.data_root, project_id, **options)
        made.append(project_id)
        return project_id

    yield make
    for project_id in made:
        service.ok("POST", f"/projects/{project_id}/tracking/stop")


def _tracked(service, material, project_id, **start):
    live.start_synthetic(service, project_id, **start)

    def usable():
        status = live.tracking(service, project_id)
        return status if status["usable"] else None

    return material.wait_until(usable, timeout_s=20.0, what="tracking to become usable")


def _valid_state(service, material, project_id, target_id, **parameters):
    """The navigation state once it is valid; tracking can flicker for a frame."""

    def valid():
        state = live.navigation(service, project_id, target_id, **parameters)
        return state if state["valid"] else None

    return material.wait_until(valid, timeout_s=10.0, what="navigation to be valid")


def _rows(state):
    return {row["name"]: row for row in state["chain"]}


def _in_base(pose: np.ndarray, position_phantom_m) -> np.ndarray:
    return pose[:3, :3] @ np.asarray(position_phantom_m) + pose[:3, 3]


# --------------------------------------------------------------------------------------
# A valid state
# --------------------------------------------------------------------------------------


def test_a_valid_state_lists_the_frame_chain_and_the_target_in_every_frame(
    service, make_project, material
):
    project = make_project()
    stored = live.add_target(service, project, "T03")
    pose = live.moved_pose((0.012, -0.02, 0.0), yaw_rad=0.35)
    _tracked(service, material, project, phantom_pose=live.pose_body(pose))

    state = _valid_state(service, material, project, "T03")

    assert (state["valid"], state["reasons"], state["chain_complete"]) == (True, [], True)
    assert state["target_id"] == "T03"
    rows = _rows(state)
    assert list(rows) == [
        "T_base_link_from_camera",
        "T_camera_from_marker_board",
        "T_marker_board_from_phantom",
        "T_phantom_from_image_reference",
        "T_image_reference_from_voxel:vol_t1",
    ]
    for name, row in rows.items():
        assert (row["valid"], row["reason"]) == (True, None), name
        assert row["transform"]["parent_frame"] == row["parent_frame"]
        assert row["transform"]["child_frame"] == row["child_frame"]
        assert row["source"], name
    # Calibrations and the registration are versioned; the tracked pose has an age instead.
    assert rows["T_base_link_from_camera"]["version"] == 1
    assert rows["T_marker_board_from_phantom"]["version"] == 1
    assert rows["T_phantom_from_image_reference"]["version"] == 1
    assert rows["T_base_link_from_camera"]["age_s"] is None
    tracked = rows["T_camera_from_marker_board"]
    assert tracked["version"] is None
    assert 0.0 <= tracked["age_s"] <= 0.25
    assert state["tracking"]["usable"] is True
    # The target: as stored in the image, at its design position in the phantom, and where
    # the simulated phantom puts it in base_link.
    design = np.array(live.design_target_m("T03"))
    target = state["target"]
    assert target["image"] == stored
    assert (target["phantom"]["frame"], target["base_link"]["frame"]) == ("phantom", "base_link")
    assert np.linalg.norm(np.array(target["phantom"]["position_m"]) - design) < 0.0005
    expected_base = _in_base(pose, design)
    assert np.linalg.norm(np.array(target["base_link"]["position_m"]) - expected_base) < 0.002
    tracked_pose = np.array(state["T_base_link_from_phantom"]["matrix"])
    assert np.linalg.norm(tracked_pose[:3, 3] - pose[:3, 3]) < 0.002
    assert state["plan"] is None


def test_the_approach_stands_off_the_surface_and_points_at_the_target(
    service, make_project, material
):
    project = make_project()
    live.add_target(service, project, "T03")
    _tracked(service, material, project)

    state = _valid_state(service, material, project, "T03")
    longer = _valid_state(service, material, project, "T03", standoff_m=0.08)
    chosen = _valid_state(service, material, project, "T03", approach_direction=[0.6, 0.0, 0.8])

    approach = state["approach"]
    assert approach["standoff_m"] == STANDOFF_M
    assert approach["direction_source"] == "default"
    direction = np.array(approach["approach_direction_phantom"])
    assert np.linalg.norm(direction) == pytest.approx(1.0, abs=1e-9)
    pose = approach["pose"]
    assert pose["frame"] == "base_link"
    assert pose["tcp_pose"]["parent_frame"] == "base_link"
    assert pose["tcp_pose"]["child_frame"] == "pointer_tip"
    tip = np.array(pose["tcp_pose"]["matrix"])[:3, 3]
    target = np.array(state["target"]["base_link"]["position_m"])
    surface = np.array(pose["surface_point_m"])
    # The tip is one standoff outside the surface, on the line from the target through it.
    assert np.linalg.norm(tip - surface) == pytest.approx(STANDOFF_M, abs=1e-6)
    outward = (tip - target) / np.linalg.norm(tip - target)
    assert np.linalg.norm(np.cross(outward, surface - target)) < 1e-6
    # The pointer ray starts at the tip, runs along the tip's +z axis and hits the target.
    ray = approach["pointer_ray"]
    assert ray["frame"] == "base_link"
    assert np.allclose(ray["origin_m"], tip, atol=1e-9)
    ray_direction = np.array(ray["direction"])
    assert np.allclose(ray_direction, np.array(pose["tcp_pose"]["matrix"])[:3, 2], atol=1e-9)
    assert np.allclose(ray_direction, -outward, atol=1e-6)
    assert np.linalg.norm(np.cross(ray_direction, target - tip)) < 1e-6
    assert approach["workspace"] is not None
    # A longer standoff moves the tip out along the same line.
    longer_tip = np.array(longer["approach"]["pose"]["tcp_pose"]["matrix"])[:3, 3]
    assert longer["approach"]["standoff_m"] == 0.08
    assert np.linalg.norm(longer_tip - tip) == pytest.approx(0.03, abs=1e-4)
    # A requested direction is used as given.
    assert chosen["approach"]["direction_source"] == "user"
    assert np.allclose(chosen["approach"]["approach_direction_phantom"], [0.6, 0.0, 0.8])


# --------------------------------------------------------------------------------------
# Reasons a state is not valid
# --------------------------------------------------------------------------------------


def test_a_project_without_a_setup_is_reported_not_raised(service, make_project):
    project = make_project()
    live.add_target(service, project, "T03")

    state = live.navigation(service, project, "T03")

    assert state["valid"] is False
    assert live.reason_codes(state) == {"CALIBRATION_MISSING"}
    assert state["reasons"][0]["affected"] == "navigation_setup"
    assert state["chain"] == []
    assert state["chain_complete"] is False
    assert state["target"]["image"]["id"] == "T03"
    assert state["approach"] is None


def test_without_a_target_the_chain_is_shown_and_the_missing_target_is_a_reason(
    service, make_project, material
):
    project = make_project()
    _tracked(service, material, project)

    nothing = live.navigation(service, project)
    unknown = live.navigation(service, project, "T99")

    for state in (nothing, unknown):
        assert state["valid"] is False
        messages = [reason["message"] for reason in state["reasons"]]
        assert "No navigation target is selected." in messages
        assert {reason["code"] for reason in state["reasons"]} >= {"NOT_FOUND"}
        rows = _rows(state)
        assert rows["T_camera_from_marker_board"]["valid"] is True
        assert rows["T_phantom_from_image_reference"]["valid"] is True
        assert state["target"] == {"image": None, "phantom": None, "base_link": None}
        assert state["approach"] is None
    assert unknown["target_id"] == "T99"


def test_tracking_that_was_never_started_breaks_the_chain(service, make_project):
    project = make_project()
    live.add_target(service, project, "T03")
    service.ok("PUT", f"/projects/{project}/navigation/setup", json={})

    state = live.navigation(service, project, "T03")

    assert state["valid"] is False
    assert live.reason_codes(state) == {"TRACKING_UNAVAILABLE", "FRAME_CHAIN_INCOMPLETE"}
    rows = _rows(state)
    assert rows["T_camera_from_marker_board"]["valid"] is False
    assert rows["T_camera_from_marker_board"]["transform"] is None
    assert rows["T_base_link_from_camera"]["valid"] is True
    assert state["chain_complete"] is False
    assert state["T_base_link_from_phantom"] is None
    # What does not need the phantom's pose is still shown.
    assert state["target"]["phantom"] is not None
    assert state["target"]["base_link"] is None
    assert state["approach"]["pose"] is None


def test_a_stale_pose_invalidates_navigation_and_keeps_the_last_values(
    service, make_project, material
):
    project = make_project()
    live.add_target(service, project, "T03")
    _tracked(service, material, project)
    _valid_state(service, material, project, "T03")
    service.ok("POST", f"/projects/{project}/tracking/stop")

    def stale():
        state = live.navigation(service, project, "T03")
        return state if "TRACKING_STALE" in live.reason_codes(state) else None

    state = material.wait_until(stale, timeout_s=5.0, what="the pose to go stale")

    assert state["valid"] is False
    assert live.reason_codes(state) == {"TRACKING_STALE"}
    row = _rows(state)["T_camera_from_marker_board"]
    assert row["valid"] is False
    assert row["age_s"] > 0.25
    assert "old" in row["reason"] or "stale" in row["reason"]
    assert state["tracking"]["usable"] is False
    assert state["tracking"]["age_s"] > 0.25
    # The last known values are shown for orientation; they are marked by the reasons.
    assert state["target"]["base_link"] is not None


def test_a_missing_registration_breaks_the_chain(service, make_project, material):
    project = make_project(register=False)
    live.add_target(service, project, "T03")
    _tracked(service, material, project)

    state = live.navigation(service, project, "T03")

    assert state["valid"] is False
    assert live.reason_codes(state) == {"FRAME_CHAIN_INCOMPLETE"}
    assert "T_phantom_from_image_reference" in state["reasons"][0]["details"]["missing"]
    row = _rows(state)["T_phantom_from_image_reference"]
    assert (row["valid"], row["transform"]) == (False, None)
    assert state["target"]["phantom"] is None
    assert state["approach"] is None


def test_a_registration_whose_fiducials_changed_is_out_of_date(service, make_project, material):
    project = make_project()
    live.add_target(service, project, "T03")
    _tracked(service, material, project)
    _valid_state(service, material, project, "T03")
    fiducials = service.ok("GET", f"/projects/{project}/fiducials")
    pairs = [
        {
            "id": pair["id"],
            "label": pair["label"],
            "image_point": {
                name: pair["image_point"][name]
                for name in ("frame", "position_m", "provenance", "source_volume_id")
            },
            "phantom_point": {
                name: pair["phantom_point"][name] for name in ("frame", "position_m", "provenance")
            },
            "included": pair["id"] != "F04",
        }
        for pair in fiducials["pairs"]
    ]

    service.ok(
        "PUT",
        f"/projects/{project}/fiducials",
        json={"expected_revision": fiducials["collection_revision"], "pairs": pairs},
    )
    state = live.navigation(service, project, "T03")

    assert state["valid"] is False
    assert "REGISTRATION_QUALITY_FAILED" in live.reason_codes(state)
    reason = next(
        item for item in state["reasons"] if item["code"] == "REGISTRATION_QUALITY_FAILED"
    )
    assert reason["affected"] == "point_registration:preg_live"
    assert "out of date" in reason["message"]
    assert "fiducials" in reason["message"]
    row = _rows(state)["T_phantom_from_image_reference"]
    assert row["valid"] is False
    assert "out of date" in row["reason"]


def test_a_registration_that_failed_its_quality_checks_is_not_used(service, make_project, material):
    project = make_project(annotation_noise_m=0.006)
    live.add_target(service, project, "T03")
    _tracked(service, material, project)

    state = live.navigation(service, project, "T03")

    assert state["valid"] is False
    codes = live.reason_codes(state)
    assert "REGISTRATION_QUALITY_FAILED" in codes
    reason = next(
        item for item in state["reasons"] if item["code"] == "REGISTRATION_QUALITY_FAILED"
    )
    assert reason["affected"] == "point_registration:preg_live"
    assert _rows(state)["T_phantom_from_image_reference"]["valid"] is False


def test_a_target_outside_the_phantom_is_refused(service, make_project, material):
    project = make_project()
    live.add_target(service, project, "T_out", position_phantom_m=(0.09, 0.0, 0.0))
    _tracked(service, material, project)

    def evaluated():
        state = live.navigation(service, project, "T_out")
        return state if state["tracking"]["usable"] else None

    state = material.wait_until(evaluated, timeout_s=10.0, what="a state with usable tracking")

    assert state["valid"] is False
    assert live.reason_codes(state) == {"TARGET_OUTSIDE_PHANTOM"}
    assert all(row["valid"] for row in state["chain"])
    assert state["target"]["phantom"] is not None
    assert state["approach"] is None


def test_a_target_outside_its_image_is_refused(service, make_project, material):
    project = make_project()
    live.add_target(service, project, "T_far", position_phantom_m=(0.0, 0.0, 0.4))
    _tracked(service, material, project)

    state = live.navigation(service, project, "T_far")

    assert state["valid"] is False
    outside = [reason for reason in state["reasons"] if "outside the image" in reason["message"]]
    assert len(outside) == 1
    assert outside[0]["code"] == "INVALID_INPUT"
    assert outside[0]["affected"] == "target:T_far"


def test_an_approach_direction_through_the_base_plate_is_a_reason(
    service, make_project, material, expect_error
):
    project = make_project()
    live.add_target(service, project, "T_low", position_phantom_m=(0.01, 0.02, -0.03))
    _tracked(service, material, project)

    def evaluated():
        state = live.navigation(service, project, "T_low", approach_direction=[0.0, 0.6, -0.8])
        return state if state["tracking"]["usable"] else None

    state = material.wait_until(evaluated, timeout_s=10.0, what="a state with usable tracking")
    not_unit = service.get(
        f"/projects/{project}/navigation",
        params={"target_id": "T_low", "approach_direction": [0.0, 3.0, 4.0]},
    )
    two_numbers = service.get(
        f"/projects/{project}/navigation",
        params={"target_id": "T_low", "approach_direction": [0.0, 1.0]},
    )

    assert state["valid"] is False
    assert live.reason_codes(state) == {"INVALID_INPUT"}
    assert "plate" in state["reasons"][0]["message"]
    assert state["approach"] is None
    # A vector that is not a direction at all is a malformed request.
    expect_error(not_unit, 422, "INVALID_INPUT")
    expect_error(two_numbers, 422, "INVALID_INPUT")


def test_a_target_in_an_unregistered_second_image_breaks_the_chain(service, make_project, material):
    project = make_project(moving_volume=True)
    live.add_target(service, project, "T03", volume_id=live.MOVING_VOLUME_ID)
    _tracked(service, material, project)

    state = live.navigation(service, project, "T03")

    assert state["valid"] is False
    assert live.reason_codes(state) == {"FRAME_CHAIN_INCOMPLETE"}
    missing = state["reasons"][0]["details"]["missing"]
    assert missing == ["T_image_reference_from_image_moving:vol_t2"]
    rows = _rows(state)
    assert rows["T_image_reference_from_image_moving:vol_t2"]["valid"] is False
    assert rows["T_phantom_from_image_reference"]["valid"] is True
    assert state["target"]["phantom"] is None


def test_a_workcell_file_changed_on_disk_is_reported_as_corrupted(service, make_project):
    project = make_project()
    live.add_target(service, project, "T03")
    setup = service.ok("PUT", f"/projects/{project}/navigation/setup", json={})
    artifact_id = setup["workcell"]["artifact_id"]
    stored = Path(service.ok("GET", f"/projects/{project}/artifacts/{artifact_id}")["path"])
    document = json.loads(stored.read_text(encoding="utf-8"))
    document["default_standoff_m"] = 0.01
    os.chmod(stored, stat.S_IRUSR | stat.S_IWUSR)
    stored.write_text(json.dumps(document), encoding="utf-8")

    state = live.navigation(service, project, "T03")

    assert state["valid"] is False
    assert live.reason_codes(state) == {"ARTIFACT_CORRUPTED"}
    assert state["reasons"][0]["affected"] == "navigation_setup.workcell"
    assert state["chain"] == []


# --------------------------------------------------------------------------------------
# The display document
# --------------------------------------------------------------------------------------


def test_the_display_document_holds_the_objects_in_their_frames(service, make_project, material):
    project = make_project()
    pose = live.moved_pose((0.01, 0.015, 0.0), yaw_rad=-0.2)
    _tracked(service, material, project, phantom_pose=live.pose_body(pose))

    coarse = service.ok(
        "GET", f"/projects/{project}/navigation/display", params={"mesh_max_deviation_m": 0.002}
    )
    fine = service.ok(
        "GET", f"/projects/{project}/navigation/display", params={"mesh_max_deviation_m": 0.0002}
    )

    by_role: dict[str, list[dict[str, Any]]] = {}
    for item in coarse["objects"]:
        by_role.setdefault(item["role"], []).append(item)
    assert {
        "phantom_surface",
        "phantom_base_plate",
        "marker_plate",
        "camera",
        "table",
        "pointer_tool",
    } <= set(by_role)
    # The phantom surface is a mesh in the phantom frame that encloses the ellipsoid within
    # the declared tolerance.
    semi_axes = np.array(live.phantom_spec().body.semi_axes_m)
    for document, tolerance in ((coarse, 0.002), (fine, 0.0002)):
        assert document["mesh_max_deviation_m"] == tolerance
        surface = next(item for item in document["objects"] if item["role"] == "phantom_surface")
        assert (surface["kind"], surface["frame"]) == ("mesh", "phantom")
        assert surface["max_deviation_m"] <= tolerance
        vertices = np.array(surface["vertices_m"])
        triangles = np.array(surface["triangles"])
        assert triangles.min() == 0
        assert triangles.max() == len(vertices) - 1
        level = np.sqrt(np.sum((vertices / semi_axes) ** 2, axis=1))
        assert np.all(level >= 1.0 - 1e-9)
        outside = np.linalg.norm(vertices, axis=1) * (1.0 - 1.0 / level)
        assert np.all(outside <= tolerance + 1e-9)
    coarse_surface = by_role["phantom_surface"][0]
    fine_surface = next(item for item in fine["objects"] if item["role"] == "phantom_surface")
    assert len(fine_surface["triangles"]) > len(coarse_surface["triangles"])
    # Boxes carry their size and the pose that places them in the frame they move with.
    plate = by_role["phantom_base_plate"][0]
    assert (plate["kind"], plate["frame"]) == ("box", "phantom")
    assert plate["size_m"] == [0.24, 0.3, 0.02]
    assert np.array(plate["pose"]["matrix"])[2, 3] == pytest.approx(-0.095)
    assert (by_role["marker_plate"][0]["kind"], by_role["marker_plate"][0]["frame"]) == (
        "box",
        "phantom",
    )
    for role in ("camera", "table"):
        assert (by_role[role][0]["kind"], by_role[role][0]["frame"]) == ("box", "base_link")
        assert by_role[role][0]["pose"]["parent_frame"] == "base_link"
    # The pointer is the segment from the flange to the tip, in the tip's frame.
    pointer = by_role["pointer_tool"][0]
    assert (pointer["kind"], pointer["frame"]) == ("segment", "pointer_tip")
    assert pointer["end_m"] == [0.0, 0.0, 0.0]
    assert np.linalg.norm(pointer["start_m"]) == pytest.approx(0.12)
    # The transforms that place the frames now.
    frames = {frame["name"]: frame for frame in coarse["frames"]}
    assert set(frames) == {
        "T_base_link_from_phantom",
        "T_base_link_from_camera",
        "T_base_link_from_pointer_tip",
    }
    tracked = np.array(frames["T_base_link_from_phantom"]["transform"]["matrix"])
    assert np.linalg.norm(tracked[:3, 3] - pose[:3, 3]) < 0.002
    camera = live.tracking_manifest().calibration.T_base_link_from_camera
    assert frames["T_base_link_from_camera"]["valid"] is True
    assert np.allclose(frames["T_base_link_from_camera"]["transform"]["matrix"], camera.matrix)
    # No robot bridge runs in this test: the pointer's pose is unknown, with the reason.
    assert frames["T_base_link_from_pointer_tip"]["valid"] is False
    assert frames["T_base_link_from_pointer_tip"]["transform"] is None
    assert frames["T_base_link_from_pointer_tip"]["reason"]


def test_the_display_document_needs_a_setup_and_a_sensible_tolerance(
    service, make_project, expect_error
):
    project = make_project()

    no_setup = service.get(f"/projects/{project}/navigation/display")
    service.ok("PUT", f"/projects/{project}/navigation/setup", json={})
    too_coarse = service.get(
        f"/projects/{project}/navigation/display", params={"mesh_max_deviation_m": 0.5}
    )
    document = service.ok("GET", f"/projects/{project}/navigation/display")

    expect_error(no_setup, 409, "CALIBRATION_MISSING", affected="navigation_setup")
    expect_error(too_coarse, 422, "INVALID_INPUT")
    assert document["mesh_max_deviation_m"] == 0.0005
    phantom = next(frame for frame in document["frames"] if frame["child_frame"] == "phantom")
    assert (phantom["valid"], phantom["transform"]) == (False, None)
    assert phantom["reason"] == "Tracking has not been started."
