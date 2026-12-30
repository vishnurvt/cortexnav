"""Calibration loading, plausibility checks, board geometry and the frame chain."""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import TrackingSample, TrackingValidity
from mri_robot_tracking.calibration import (
    aruco_dictionary,
    base_link_from_phantom,
    board_object_points,
    board_size_m,
    calibration_fingerprint,
    calibration_from_dict,
)
from mri_robot_tracking.manifest import (
    DEFAULT_MANIFEST_PATH,
    TrackingManifest,
    load_sequence_specs,
    load_tracking_manifest,
)


@pytest.fixture
def raw() -> dict[str, Any]:
    return json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))


def _set(data: dict[str, Any], path: str, value: Any) -> None:
    *parents, last = path.split(".")
    node: Any = data
    for key in parents:
        node = node[int(key)] if isinstance(node, list) else node[key]
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


def test_object_points_match_opencv_board(manifest: TrackingManifest) -> None:
    board = manifest.calibration.board
    reference = cv2.aruco.GridBoard(
        (board.markers_x, board.markers_y),
        board.marker_length_m,
        board.marker_separation_m,
        aruco_dictionary(board.dictionary),
    )
    np.testing.assert_allclose(board_object_points(board), reference.getObjPoints(), atol=1e-7)
    assert board.marker_ids == tuple(int(i) for i in np.ravel(reference.getIds()))
    assert board_size_m(board) == pytest.approx((0.182, 0.144))


def test_corner_order_and_axes_are_as_documented(manifest: TrackingManifest) -> None:
    corners = board_object_points(manifest.calibration.board)
    np.testing.assert_allclose(
        corners[6], [[0.038, 0.038, 0], [0.068, 0.038, 0], [0.068, 0.068, 0], [0.038, 0.068, 0]]
    )


def test_default_mounting_matches_the_documented_workcell(manifest: TrackingManifest) -> None:
    calibration = manifest.calibration
    T_phantom_from_board = np.linalg.inv(calibration.T_marker_board_from_phantom.as_array())
    width, height = board_size_m(calibration.board)
    centre = T_phantom_from_board @ [width / 2, height / 2, 0, 1]
    half_plate = height / 2 + manifest.appearance.margin_m
    # Beside the body (semi-axis 0.095 m) and clear of the base plate's edge at y = 0.15 m.
    assert centre[1] - half_plate > 0.15
    # The printed face looks up: the board's +z axis points into the board, so down.
    assert T_phantom_from_board[2, 2] < -0.99
    camera = calibration.T_base_link_from_camera.as_array()
    distance = np.linalg.norm(camera[:3, 3] - (np.array([0.45, 0, 0.105]) + centre[:3]))
    assert 0.6 <= distance <= 0.8
    assert camera[2, 2] < 0  # looking down


@pytest.mark.failure_scenario
@pytest.mark.parametrize(
    ("path", "value", "expected"),
    [
        ("T_base_link_from_camera.matrix.0.0", 1.5, "scale"),
        ("T_base_link_from_camera.matrix.0.3", 604.0, "metres"),
        ("T_marker_board_from_phantom.matrix.1.3", 247.0, "metres"),
        ("T_marker_board_from_phantom.child_frame", "camera", "T_marker_board_from_phantom"),
        ("T_marker_board_from_phantom.id", "board-mount-2", "refers to"),
        ("camera.camera_matrix.0.0", -902.4, "focal"),
        ("camera.camera_matrix.0.0", 9.0, "field of view"),
        ("camera.camera_matrix.1.1", 90000.0, "field of view"),
        ("camera.camera_matrix.0.0", 1300.0, "fx / fy"),
        ("camera.camera_matrix.0.2", 2000.0, "principal point"),
        ("camera.camera_matrix.0.2", 5.0, "principal point"),
        ("camera.distortion_coefficients", [-3.0, 0.0, 0.0, 0.0], "distortion"),
        ("camera.distortion_coefficients", [0.1, 0.1, 0.0], "distortion"),
        ("camera.camera_matrix.0.0", float("nan"), "finite"),
        ("board.marker_length_m", 30.0, "metres"),
        ("board.marker_separation_m", 0.8, "separation"),
        ("board.markers_x", 6, "24 markers"),
        ("board.marker_ids.19", 50, "no id 50"),
        ("board.dictionary", "DICT_9X9_1", "DICT_9X9_1"),
    ],
)
def test_corrupted_calibration_is_refused(
    raw: dict[str, Any], tmp_path: Path, path: str, value: Any, expected: str
) -> None:
    _set(raw["calibration"], path, value)
    with pytest.raises(CortexNavError) as caught:
        calibration_from_dict(raw["calibration"])
    assert caught.value.code is ErrorCode.CALIBRATION_INVALID
    assert expected in caught.value.message
    file = tmp_path / "tracking.json"
    file.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CortexNavError) as caught:
        load_tracking_manifest(file)
    assert caught.value.code is ErrorCode.CALIBRATION_INVALID


@pytest.mark.failure_scenario
def test_plausible_but_altered_board_size_is_caught_by_the_checksum(raw: dict[str, Any]) -> None:
    altered = copy.deepcopy(raw["calibration"])
    altered["board"]["marker_length_m"] = 0.033
    calibration_from_dict(altered)  # nothing about the values themselves looks wrong
    with pytest.raises(CortexNavError, match="checksum") as caught:
        calibration_from_dict(altered, expected_sha256=raw["calibration_sha256"])
    assert caught.value.code is ErrorCode.CALIBRATION_INVALID


def test_missing_and_unreadable_manifests(raw: dict[str, Any], tmp_path: Path) -> None:
    with pytest.raises(CortexNavError) as caught:
        load_tracking_manifest(tmp_path / "absent.json")
    assert caught.value.code is ErrorCode.CALIBRATION_MISSING
    file = tmp_path / "manifest.json"
    del raw["calibration"]
    for text in (json.dumps(raw), "[1, 2]", "{broken"):
        file.write_text(text, encoding="utf-8")
        with pytest.raises(CortexNavError) as caught:
            load_tracking_manifest(file)
        assert caught.value.code is ErrorCode.CALIBRATION_MISSING


def test_other_bad_fields_are_reported_with_their_location(
    raw: dict[str, Any], tmp_path: Path
) -> None:
    raw["frame_rate_hz"] = 5.0  # one lost frame would already exceed 250 ms
    file = tmp_path / "manifest.json"
    file.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CortexNavError, match="lost frame") as caught:
        load_tracking_manifest(file)
    assert caught.value.code is ErrorCode.INVALID_INPUT
    file.write_text('{"schema_version": 1, "id": "x", "description": "", "sequences": []}')
    with pytest.raises(CortexNavError, match="sequences") as caught:
        load_sequence_specs(file)
    assert caught.value.code is ErrorCode.INVALID_INPUT


def test_fingerprint_survives_a_json_round_trip(manifest: TrackingManifest) -> None:
    again = type(manifest).model_validate_json(manifest.model_dump_json())
    assert calibration_fingerprint(again.calibration) == manifest.calibration_sha256


def test_phantom_pose_names_every_link(
    manifest: TrackingManifest, make_sample: Callable[..., TrackingSample]
) -> None:
    calibration = manifest.calibration
    pose = np.eye(4)
    angle = 0.4
    pose[:2, :2] = [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    pose[:3, 3] = (0.05, -0.03, 0.72)
    sample = make_sample(5_000, pose=pose)
    resolved = base_link_from_phantom(sample, calibration)
    expected = (
        calibration.T_base_link_from_camera.as_array()
        @ pose
        @ calibration.T_marker_board_from_phantom.as_array()
    )
    np.testing.assert_allclose(resolved.as_array(), expected, atol=1e-12)
    assert [link.name for link in resolved.links] == [
        "T_base_link_from_camera",
        "T_camera_from_marker_board",
        "T_marker_board_from_phantom",
    ]
    assert resolved.oldest_acquisition_monotonic_ns == 5_000


def test_phantom_pose_refuses_invalid_samples_and_foreign_calibrations(
    manifest: TrackingManifest, make_sample: Callable[..., TrackingSample]
) -> None:
    rejected = make_sample(1, TrackingValidity.AMBIGUOUS_POSE, pose=np.eye(4))
    with pytest.raises(CortexNavError) as caught:
        base_link_from_phantom(rejected, manifest.calibration)
    assert caught.value.code is ErrorCode.INVALID_TRANSFORM
    foreign = make_sample(1).updated(camera_calibration_id="camera-other")
    with pytest.raises(CortexNavError) as caught:
        base_link_from_phantom(foreign, manifest.calibration)
    assert caught.value.code is ErrorCode.FRAME_MISMATCH
