"""A whole session in the real Slicer against the service with its own job handlers.

The image is the generated phantom. Its true positions are used here, outside the module,
to decide where to click and to check what came out; the module never sees them. No robot
stack runs, so planning and stopping are refused and the module must say why.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.slicer

FIT_IDS = ("F01", "F02", "F03", "F05", "F06", "F08", "F10")
EVALUATION_IDS = ("F07", "F11")
# How far each click misses its marker, to the right and upwards in the view, millimetres.
MISSES_MM = ((0.9, -0.7), (-0.8, 0.6), (0.7, 0.9))
# How far the simulated phantom is moved, x, y, z along base_link, in millimetres.
PHANTOM_SHIFT_MM = (12.5, -8.0, 4.0)
# An approach direction as a user would enter it, not of unit length, frame phantom.
DIRECTION = (0.3, -0.2, 0.9)
ACCENT_ON_DARK = (0x16 / 255, 0xB8 / 255, 0xD4 / 255)


@pytest.fixture
def imaging_service(service_process: Any, tmp_path: Path) -> Iterator[tuple[Any, Path]]:
    """The service as it is installed, and a phantom image set under its data root."""
    running = service_process.RunningService(tmp_path / "service", test_handlers=False)
    observation = service_process.generate_phantom(running.data_root / "phantom_set")
    running.start()
    yield running, observation
    running.stop()


def _mm(position_m: Any) -> list[float]:
    return [float(value) * 1000.0 for value in position_m]


# One session from import to report in the real application. It takes about two minutes on
# a quiet machine and several times that on a busy one, where the camera simulation, the
# tracker and the software renderer compete for the processor; the limits allow for that.
@pytest.mark.timeout(420)
def test_import_register_track_and_report_through_the_panel(
    run_module: Any, imaging_service: tuple[Any, Path], tmp_path: Path
) -> None:
    service, observation = imaging_service
    truth = json.loads((observation.parent / "oracle" / "truth.json").read_text(encoding="utf-8"))
    true_points = truth["volumes"]["phantom_t1"]
    true_target_m = true_points["target_positions_m"]["T03"]
    session = {
        "image": str(observation / "images" / "phantom_t1.nii.gz"),
        "fiducials": [
            {
                "id": fiducial_id,
                "ras_mm": _mm(true_points["fiducial_positions_m"][fiducial_id]),
                "miss_mm": MISSES_MM[index % len(MISSES_MM)],
            }
            for index, fiducial_id in enumerate((*FIT_IDS, *EVALUATION_IDS))
        ],
        "evaluation": list(EVALUATION_IDS),
        "target_ras_mm": _mm(true_target_m),
        "panel_width": 460,
        "shift_mm": list(PHANTOM_SHIFT_MM),
        "direction": list(DIRECTION),
    }
    session_file = tmp_path / "session.json"
    session_file.write_text(json.dumps(session), encoding="utf-8")

    run, result, out = run_module(
        "module_workflow.py", service.url, str(session_file), timeout_s=360
    )
    assert run.status == 0, run.output + run.log[-4000:]
    project_id = result["project_id"]

    # Import: the image the service stored is the one shown.
    assert result["import_state_before"].startswith("This project has no image yet")
    volumes = service.call("GET", f"/projects/{project_id}/volumes")["volumes"]
    assert [item["volume"]["id"] for item in volumes] == [result["volume_id"]]
    assert result["volumes_table"][0][2] == "marking"

    # Fiducials: every click missed by more than a millimetre and was refined to the marker.
    assert result["refine_checked"] is True
    pairs = service.call("GET", f"/projects/{project_id}/fiducials")["pairs"]
    stored = {pair["phantom_fiducial_id"]: pair for pair in pairs}
    assert set(stored) == {*FIT_IDS, *EVALUATION_IDS}
    for click, fiducial in zip(result["clicks"], session["fiducials"], strict=True):
        true_mm = np.array(fiducial["ras_mm"])
        click_miss_mm = float(np.linalg.norm(np.array(click["ras_mm"]) - true_mm))
        assert click_miss_mm > 0.5, (fiducial["id"], click_miss_mm)
        pair = stored[fiducial["id"]]
        stored_mm = np.array(_mm(pair["image_point"]["position_m"]))
        assert float(np.linalg.norm(stored_mm - true_mm)) < 0.3, fiducial["id"]
        assert pair["evaluation_only"] is (fiducial["id"] in EVALUATION_IDS)
    uses = sorted(row[1] for row in result["fiducial_table"])
    assert uses == ["evaluation"] * len(EVALUATION_IDS) + ["fit"] * len(FIT_IDS)

    # Registration: the strip, the section and the scene show the stored result.
    assert result["register_disabled_reason"] == ""
    assert result["words_registered"]["registration"] == "valid"
    assert result["registration_word"].endswith("valid")
    registrations = service.call("GET", f"/projects/{project_id}/registrations")
    row = registrations["point_registrations"][0]
    assert row["fitted_pair_count"] == len(FIT_IDS)
    assert f"{row['fre_rms_m'] * 1000:.2f} mm" in result["registration_facts"]
    assert "base" not in result["registration_matrix"]
    assert len(result["registration_matrix"].splitlines()) >= 4
    # Tubes of 12 sides with caps: more than two points per fitted pair.
    assert result["residual_points"] >= 2 * len(FIT_IDS)
    residuals = [text for _label, use, text in result["fiducial_table"] if use == "fit"]
    assert all(0.0 < float(text) < 0.5 for text in residuals)

    # Track: empty state, setup, then current tracking with every link of the chain valid.
    assert result["track_state_before"].startswith("Tracking has not been started")
    assert result["simulation_visible_before"] is False
    assert result["words_tracking"] == {
        "registration": "valid",
        "tracking": "current",
        "robot": "not connected",
        "plan": "none yet",
    }
    assert result["layout"]["tracking_light"]["panel_width"] >= 440
    chain = result["chain_table"]
    assert [line[0] for line in chain][:4] == [
        "T_base_link_from_camera",
        "T_camera_from_marker_board",
        "T_marker_board_from_phantom",
        "T_phantom_from_image_reference",
    ]
    assert all(line[3] == "valid" for line in chain)
    assert chain[1][1] == "tracking"
    assert chain[1][2].endswith("ms")
    readouts = {name: (value.strip(), unit) for name, value, unit in result["tracking_readouts"]}
    assert readouts["Reprojection error"][1] == "px"
    assert 0.0 <= float(readouts["Frame age"][0]) < 500.0
    assert int(readouts["Markers seen"][0]) >= 4
    width, height = result["camera_size"]
    assert width > 200
    assert abs(width / height - 960 / 720) < 0.02
    assert width <= result["camera_width_available"]
    assert result["alignment_note_tracking"] == ""

    # The workcell is drawn where the image says the phantom is: compare the phantom frame
    # in the scene (millimetres) with the true pose (metres), which the module never saw.
    true_pose = np.array(truth["transforms"]["T_image_reference_from_phantom"]["matrix"])
    shown = np.array(result["frames_mm"]["phantom"])
    assert np.allclose(shown[:3, :3], true_pose[:3, :3], atol=5e-3)
    assert float(np.linalg.norm(shown[:3, 3] - true_pose[:3, 3] * 1000.0)) < 0.5
    assert not np.allclose(np.array(result["frames_mm"]["base_link"]), np.eye(4))
    assert {
        "model:cell:phantom_body",
        "model:cell:phantom_marker_board",
        "model:cell:table",
        "model:cell:camera_body",
        "model:cell:pointer_tool",
    } <= set(result["workcell_models"])
    bounds = np.array(result["phantom_bounds_mm"]).reshape(3, 2)
    target_mm = np.array(_mm(true_target_m))
    assert np.all(bounds[:, 0] < target_mm)
    assert np.all(target_mm < bounds[:, 1])
    # The pointer ray is the accent colour and ends at the target.
    assert result["ray_color"] == pytest.approx(ACCENT_ON_DARK, abs=0.01)
    ray = np.array(result["ray_bounds_mm"]).reshape(3, 2)
    shown_target = np.array(result["target_world_mm"])
    assert np.all(ray[:, 0] - 1.0 < shown_target)
    assert np.all(shown_target < ray[:, 1] + 1.0)

    # The 3D view: the phantom and the ray lie inside it, and the phantom is not lost in it. A
    # camera the user has turned stays where it is until the button is pressed. No robot is
    # connected here, so nothing is known about the tool and it is not drawn.
    assert result["tool_shown_without_robot"] is False
    views = [*result["scene_in_view"].items(), *result["framed_scene_in_view"].items()]
    for key, (left, right, bottom, top) in views:
        assert -0.02 <= left < right <= 1.02, (key, left, right)
        assert -0.02 <= bottom < top <= 1.02, (key, bottom, top)
    left, right, bottom, top = result["scene_in_view"]["model:cell:phantom_body"]
    assert max(right - left, top - bottom) > 0.25
    assert result["camera_turned_after"] == result["camera_turned"]
    moved = np.subtract(
        result["camera_framed_again"]["position"], result["camera_turned"]["position"]
    )
    assert float(np.linalg.norm(moved)) > 20.0
    # The view settings the module changes are given back when its scene is closed.
    assert result["view_with_module"] != result["view_before"]
    assert result["view_after"] == result["view_before"]

    # Covered markers: tracking is no longer current, the chain row says why, and the
    # workcell is no longer drawn as aligned. Uncovered, tracking is current again.
    assert result["words_covered"]["tracking"] in ("stale", "pose rejected")
    assert result["cover_button_covered"] == "Uncover markers"
    assert result["chain_covered"][1][3] != "valid"
    assert result["alignment_note_covered"].startswith(
        "The chain from the robot base to the image is not valid"
    )
    assert result["words_after_move"]["tracking"] == "current"
    assert result["chain_row_written_out"].startswith("T_camera_from_marker_board\nValid: source")
    assert len(result["chain_row_matrix"].splitlines()) >= 4
    # The moved phantom moved by the commanded shift in the robot frame and stayed where
    # it is in the image, which is fixed to it.
    before = np.array(result["phantom_in_base_before_mm"])
    after = np.array(result["phantom_in_base_after_mm"])
    assert np.allclose(after[:3, 3] - before[:3, 3], PHANTOM_SHIFT_MM, atol=0.3)
    in_image = np.array(result["phantom_in_image_after_mm"])
    assert float(np.linalg.norm(in_image[:3, 3] - true_pose[:3, 3] * 1000.0)) < 0.5

    # Plan and Execute without a robot stack.
    assert result["plan_target_text"].startswith("Target:")
    assert all(text.strip() for text in result["plan_base_readout"])
    assert result["plan_standoff"].startswith(
        "The pointer stops 50.00 mm before the surface, on the line through the nearest point"
    )
    assert result["standoff_limit_mm"] == 500.0
    entered = result["approach_entered"]
    assert entered["standoff_m"] == pytest.approx(0.0725)
    unit = np.array(DIRECTION) / np.linalg.norm(DIRECTION)
    assert entered["direction_phantom"] == pytest.approx(unit.tolist(), abs=1e-9)
    assert "72.50 mm before the surface, on the line as entered" in result["plan_standoff_entered"]
    assert "robot bridge" in result["plan_error"]["message"]
    assert result["plan_error"]["action"].startswith("Start the robot stack")
    assert "ROBOT_NOT_READY" in result["plan_error"]["support"]
    assert result["plan_word"] == "No motion plan yet"
    assert result["robot_label"] == "Kinematic simulation (mock hardware)"
    assert result["robot_word"].endswith("not connected")
    assert "does not accept connections" in result["robot_detail"]
    assert result["execute_enabled"] is False
    assert result["execute_reason"].startswith("No motion plan yet.")
    assert "does not accept connections" in result["stop_error"]

    # Stopping tracking ends the alignment, and the panel says so.
    assert result["words_stopped"]["tracking"] == "stopped"
    assert result["alignment_note_stopped"].startswith(
        "The chain from the robot base to the image is not valid"
    )
    assert result["camera_visible_stopped"] is False
    assert np.allclose(np.array(result["base_link_stopped_mm"]), np.eye(4))

    # Results: the comparison row and the report agree with the service.
    comparison = result["comparison_table"]
    assert len(comparison) == 1
    assert comparison[0][1] == "valid"
    assert comparison[0][2] == f"{row['fre_rms_m'] * 1000:.2f}"
    assert comparison[0][3] == f"{row['independent_error']['rms_m'] * 1000:.2f}"
    reports = service.call("GET", f"/projects/{project_id}/reports")["reports"]
    assert len(reports) == 1
    assert result["reports_table"] == [
        [reports[0]["report"]["title"], result["reports_table"][0][1], "current"]
    ]
    assert result["export_enabled"] is True
    kinds = [line[0] for line in result["jobs_table"]]
    assert len(kinds) == 3
    assert all(line[1] == "succeeded" for line in result["jobs_table"]), result["jobs_table"]

    for name, layout in result["layout"].items():
        assert layout["problems"] == [], (name, layout)
        assert layout["horizontal_scroll"] == 0, name
    assert (
        result["layout"]["live_dark_narrow"]["panel_width"]
        < (result["layout"]["import_light"]["panel_width"])
    )
    for shot in (
        "workflow_imported",
        "workflow_registered",
        "workflow_tracking_light",
        "workflow_tracking_3d",
        "workflow_markers_covered",
        "workflow_approach_entered",
        "workflow_plan_execute_light",
        "workflow_live_dark",
        "workflow_live_dark_narrow",
        "workflow_live_light_narrow",
        "workflow_tracking_stopped",
        "workflow_results_light",
        "workflow_results_dark",
    ):
        assert (out / f"{shot}.png").stat().st_size > 10_000, shot
    assert result["application_errors"] == []
    assert result["shutdown"] == {"stream_ended": True, "workers_ended": True}
