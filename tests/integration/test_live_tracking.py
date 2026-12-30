"""Camera tracking through the running service: start, stop, status, image and failures.

The service is a real process. The camera is the synthetic source, which renders the
calibrated marker board, or a replay of an image sequence recorded for the test. Ages are
compared with the tracking age limit of the workcell policy, never with tighter margins.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import stat
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import psutil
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

MAX_TRACKING_AGE_S = 0.25
"""The age limit of the default workcell policy."""


@pytest.fixture(scope="module")
def service(shared_services):
    """The service as ``python -m mri_robot_service`` starts it, shared by this module."""
    return shared_services.start(plain=True)


@pytest.fixture
def project(service, shared_services, request):
    """A fresh navigation project; tracking is stopped when the test ends."""
    project_id = "prj_" + hashlib.sha256(request.node.name.encode()).hexdigest()[:10]
    live.navigation_project(service, shared_services.data_root, project_id)
    yield project_id
    service.ok("POST", f"/projects/{project_id}/tracking/stop")


def _usable(service, project_id):
    status = live.tracking(service, project_id)
    return status if status["usable"] else None


def _reason(service, project_id, code):
    status = live.tracking(service, project_id)
    reason = status["reason"]
    return status if reason is not None and reason["code"] == code else None


def _state(service, project_id, state):
    status = live.tracking(service, project_id)
    return status if status["state"] == state else None


# --------------------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------------------


def test_the_packaged_default_manifests_are_the_fixtures():
    packaged = live.REPO_ROOT / "src" / "mri_robot_service" / "live" / "defaults"

    for name in ("workcell_default.json", "phantom_default.json", "tracking_default.json"):
        assert (packaged / name).read_bytes() == (live.MANIFESTS / name).read_bytes(), name


def test_starting_tracking_records_the_default_setup_with_hashes(service, project):
    before = service.ok("GET", f"/projects/{project}/navigation/setup")

    live.start_synthetic(service, project)
    setup = service.ok("GET", f"/projects/{project}/navigation/setup")
    listed = service.ok("GET", f"/projects/{project}/artifacts")["artifacts"]
    artifacts = {item["artifact"]["id"]: item["artifact"] for item in listed}

    assert (before["installed"], before["usable"]) == (False, False)
    assert before["problem"]["code"] == "CALIBRATION_MISSING"
    assert (setup["installed"], setup["usable"], setup["problem"]) == (True, True, None)
    for role, file_name in (
        ("workcell", "workcell_default.json"),
        ("phantom", "phantom_default.json"),
        ("tracking_manifest", "tracking_default.json"),
    ):
        entry = setup[role]
        expected = hashlib.sha256((live.MANIFESTS / file_name).read_bytes()).hexdigest()
        assert (entry["sha256"], entry["origin"], entry["file_name"]) == (
            expected,
            "default",
            file_name,
        )
        assert artifacts[entry["artifact_id"]]["sha256"] == expected
    assert setup["workcell"]["id"] == "workcell-default"
    assert setup["phantom"]["id"] == "phantom-default"
    assert setup["tracking_manifest"]["calibration_sha256"] == (
        live.tracking_manifest().calibration_sha256
    )
    assert (setup["camera_calibration_id"], setup["board_calibration_id"]) == (
        "camera-synthetic-1",
        "board-grid-5x4-1",
    )
    assert setup["tracking_revision"] >= 1


def test_storing_the_same_setup_again_changes_nothing(service, project):
    first = service.ok("PUT", f"/projects/{project}/navigation/setup", json={})
    generation = service.ok("GET", f"/projects/{project}")["generation"]

    second = service.ok("PUT", f"/projects/{project}/navigation/setup", json={})

    assert (first["changed"], second["changed"]) == (True, False)
    assert service.ok("GET", f"/projects/{project}")["generation"] == generation
    assert second["tracking_revision"] == first["tracking_revision"]


# --------------------------------------------------------------------------------------
# Start, status, stop
# --------------------------------------------------------------------------------------


def test_tracking_starts_reports_its_status_and_stops(
    service, project, material, shared_services, expect_error
):
    stream = shared_services.track(service.stream(project))

    started = live.start_synthetic(service, project, seed=4, sample_event_rate_hz=5.0)
    status = material.wait_until(
        lambda: _usable(service, project), timeout_s=20.0, what="tracking to become usable"
    )
    again = live.start_synthetic(service, project, seed=4, sample_event_rate_hz=5.0)
    other = service.post(
        f"/projects/{project}/tracking/start", json={"source": "synthetic", "seed": 5}
    )
    material.wait_until(
        lambda: live.tracking(service, project)["statistics"]["processed"] >= 30,
        timeout_s=30.0,
        what="thirty processed frames",
    )
    running = live.tracking(service, project)
    stopped = service.ok("POST", f"/projects/{project}/tracking/stop")
    stopped_again = service.ok("POST", f"/projects/{project}/tracking/stop")
    stale = material.wait_until(
        lambda: _reason(service, project, "TRACKING_STALE"),
        timeout_s=5.0,
        what="the last pose to go stale after the stop",
    )

    assert started["state"] == "running"
    assert started["source"]["source"] == "synthetic"
    assert again["session_id"] == started["session_id"]
    expect_error(other, 409, "INVALID_STATE", affected="tracking")
    # The status of a usable pose.
    assert status["reason"] is None
    assert 0.0 <= status["age_s"] <= status["max_age_s"] == MAX_TRACKING_AGE_S
    accepted = status["accepted"]
    assert accepted["valid"] is True
    assert accepted["validity_reason"] == "valid"
    assert 0.0 < accepted["quality"] <= 1.0
    assert 0.0 <= accepted["reprojection_error_px"] < 2.0
    assert 0.0 < accepted["phantom_position_std_m"] < 0.002
    assert accepted["visible_marker_count"] >= 6
    assert accepted["processing_latency_s"] > 0.0
    assert status["calibration"] == {
        "camera_calibration_id": "camera-synthetic-1",
        "board_calibration_id": "board-grid-5x4-1",
        "calibration_sha256": live.tracking_manifest().calibration_sha256,
        "setup_revision": status["calibration"]["setup_revision"],
    }
    # The tracked pose is the pose the simulated phantom stands at.
    tracked = np.array(status["T_base_link_from_phantom"]["matrix"])
    assert status["T_base_link_from_phantom"]["parent_frame"] == "base_link"
    assert status["T_base_link_from_phantom"]["child_frame"] == "phantom"
    assert np.linalg.norm(tracked[:3, 3] - live.nominal_pose()[:3, 3]) < 0.002
    # Rates and latency of the run.
    statistics = running["statistics"]
    assert statistics["processed"] >= 30
    assert statistics["accepted"] >= 20
    assert 5.0 < statistics["processed_rate_hz"] <= 21.0
    assert statistics["latency_samples"] > 0
    assert 0.0 < statistics["latency_p50_ms"] <= statistics["latency_p95_ms"]
    assert statistics["latency_p95_ms"] <= statistics["latency_max_ms"]
    # Stopping is clean and can be repeated.
    assert (stopped["state"], stopped["stop_reason"], stopped["error"]) == (
        "stopped",
        "requested",
        None,
    )
    assert stopped_again["state"] == "stopped"
    assert stopped_again["statistics"] == stopped["statistics"]
    assert stale["usable"] is False
    assert stale["age_s"] > MAX_TRACKING_AGE_S
    assert stale["accepted"]["sequence"] == stopped["accepted"]["sequence"]
    # What happened is on the event stream, samples at no more than the requested rate.
    stream.wait_for(lambda event: event.type == "tracking.stopped", what="tracking.stopped")
    events = stream.of_type_any()
    types = [event.type for event in events]
    assert types.index("tracking.started") < types.index("tracking.sample")
    assert "tracking.state_changed" in types
    samples = stream.of_type("tracking.sample")
    span_s = (samples[-1].emitted_ns - samples[0].emitted_ns) / 1e9
    assert len(samples) - 1 <= 5.0 * span_s + 1
    assert samples[-1].payload["T_base_link_from_phantom"]["child_frame"] == "phantom"
    final = stream.of_type("tracking.stopped")[-1].payload
    assert (final["state"], final["reason"], final["error"]) == ("stopped", "requested", None)


def test_the_status_before_tracking_was_started_is_a_state(service, project, expect_error):
    status = live.tracking(service, project)
    samples = service.ok("GET", f"/projects/{project}/tracking/samples")
    frame = service.get(f"/projects/{project}/tracking/frame")
    unknown = service.get("/projects/prj_missing/tracking")

    assert (status["state"], status["usable"], status["session_id"]) == ("idle", False, None)
    assert status["reason"]["code"] == "TRACKING_UNAVAILABLE"
    assert (samples["latest"], samples["accepted"], samples["rejected"]) == (None, None, None)
    expect_error(frame, 409, "INVALID_STATE", affected="tracking")
    expect_error(unknown, 404, "NOT_FOUND")


def test_the_camera_image_is_a_png_and_its_marker_corners_are_data(service, project, material):
    live.start_synthetic(service, project)
    material.wait_until(
        lambda: _usable(service, project), timeout_s=20.0, what="tracking to become usable"
    )

    response = service.get(f"/projects/{project}/tracking/frame")
    markers = service.ok("GET", f"/projects/{project}/tracking/frame/markers")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert int(response.headers["x-acquisition-monotonic-ns"]) > 0
    image = cv2.imdecode(np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert image.shape[:2] == (720, 960)
    assert image.dtype == np.uint8
    assert (markers["image_width_px"], markers["image_height_px"]) == (960, 720)
    assert len(markers["markers"]) >= 6
    assert len({marker["id"] for marker in markers["markers"]}) == len(markers["markers"])
    for marker in markers["markers"]:
        corners = np.array(marker["corners_px"])
        assert corners.shape == (4, 2)
        assert np.all(corners >= 0.0)
        assert np.all(corners[:, 0] <= 960.0)
        assert np.all(corners[:, 1] <= 720.0)
        # A marker is a quadrilateral of visible size, not a point.
        assert np.linalg.norm(corners[0] - corners[2]) > 8.0


# --------------------------------------------------------------------------------------
# Simulation controls
# --------------------------------------------------------------------------------------


def test_moving_the_simulated_phantom_moves_the_tracked_pose(service, project, material):
    live.start_synthetic(service, project)
    material.wait_until(
        lambda: _usable(service, project), timeout_s=20.0, what="tracking to become usable"
    )
    target_pose = live.moved_pose((0.004, -0.003, 0.0), yaw_rad=0.02)

    changed = service.ok(
        "POST",
        f"/projects/{project}/tracking/simulation",
        json={"phantom_pose": live.pose_body(target_pose), "duration_s": 1.0},
    )

    def arrived():
        status = live.tracking(service, project)
        if not status["usable"]:
            return None
        tracked = np.array(status["T_base_link_from_phantom"]["matrix"])
        return status if np.linalg.norm(tracked[:3, 3] - target_pose[:3, 3]) < 0.0015 else None

    status = material.wait_until(arrived, timeout_s=20.0, what="the tracked pose to follow")
    tracked = np.array(status["T_base_link_from_phantom"]["matrix"])
    assert changed["simulation"]["commanded_phantom_pose"]["matrix"][0][3] == pytest.approx(
        target_pose[0, 3]
    )
    relative = tracked[:3, :3].T @ target_pose[:3, :3]
    assert np.arccos(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)) < np.radians(0.5)


def test_a_pose_in_other_frames_is_refused_by_the_simulation(service, project, expect_error):
    live.start_synthetic(service, project)
    body = live.pose_body(live.nominal_pose())
    body["child_frame"] = "camera"

    refused = service.post(f"/projects/{project}/tracking/simulation", json={"phantom_pose": body})

    expect_error(refused, 422, "FRAME_MISMATCH", affected="phantom_pose")


def test_a_hidden_board_makes_tracking_unusable_until_it_is_uncovered(service, project, material):
    live.start_synthetic(service, project)
    material.wait_until(
        lambda: _usable(service, project), timeout_s=20.0, what="tracking to become usable"
    )
    whole_plate = {"u_min": 0.0, "v_min": 0.0, "u_max": 1.0, "v_max": 1.0}

    service.ok("POST", f"/projects/{project}/tracking/simulation", json={"cover": whole_plate})
    hidden = material.wait_until(
        lambda: _reason(service, project, "TRACKING_STALE"),
        timeout_s=10.0,
        what="tracking to go stale behind the cover",
    )
    markers = service.ok("GET", f"/projects/{project}/tracking/frame/markers")
    service.ok("POST", f"/projects/{project}/tracking/simulation", json={"clear_cover": True})
    recovered = material.wait_until(
        lambda: _usable(service, project), timeout_s=20.0, what="tracking to recover"
    )

    # The camera still runs and delivers frames; they show no board.
    assert hidden["state"] == "running"
    assert hidden["usable"] is False
    assert hidden["latest"]["valid"] is False
    assert hidden["latest"]["validity_reason"] in ("no_detection", "insufficient_markers")
    assert hidden["latest"]["sequence"] > hidden["accepted"]["sequence"]
    assert hidden["age_s"] > MAX_TRACKING_AGE_S
    assert markers["markers"] == []
    assert recovered["accepted"]["sequence"] > hidden["latest"]["sequence"]


def test_late_frames_are_stale_although_the_camera_runs(service, project, material):
    live.start_synthetic(service, project, delivery_delay_s=0.4)

    def processed():
        status = live.tracking(service, project)
        return status if status["accepted"] is not None else None

    late = material.wait_until(processed, timeout_s=20.0, what="a delayed frame to be processed")
    service.ok("POST", f"/projects/{project}/tracking/simulation", json={"delivery_delay_s": 0.0})
    timely = material.wait_until(
        lambda: _usable(service, project), timeout_s=20.0, what="timely frames to be usable"
    )

    # The frame was valid when it was taken, but it arrived older than the limit.
    assert late["state"] == "running"
    assert late["accepted"]["valid"] is True
    assert late["accepted"]["age_s"] >= 0.4
    assert late["usable"] is False
    assert late["reason"]["code"] == "TRACKING_STALE"
    assert late["simulation"]["delivery_delay_s"] == 0.4
    assert timely["age_s"] <= MAX_TRACKING_AGE_S


# --------------------------------------------------------------------------------------
# Replay
# --------------------------------------------------------------------------------------


def test_a_replay_that_ends_leaves_a_stale_pose(service, project, shared_services, material):
    directory = live.record_sequence(
        shared_services.data_root / "sequences", "steady", duration_s=1.0
    )

    started = service.ok(
        "POST",
        f"/projects/{project}/tracking/start",
        json={"source": "replay", "sequence_directory": str(directory)},
    )
    ended = material.wait_until(
        lambda: _state(service, project, "ended"), timeout_s=20.0, what="the replay to end"
    )
    stale = material.wait_until(
        lambda: _reason(service, project, "TRACKING_STALE"),
        timeout_s=5.0,
        what="the last replayed pose to go stale",
    )

    assert started["source"] == {
        "source": "replay",
        "sequence_directory": str(directory),
        "loop": False,
        "sample_event_rate_hz": 2.0,
    }
    assert started["simulation"] is None
    assert (ended["stop_reason"], ended["error"]) == ("source_ended", None)
    assert ended["statistics"]["processed"] >= 10
    assert stale["usable"] is False
    assert stale["accepted"]["valid"] is True
    assert stale["age_s"] > MAX_TRACKING_AGE_S


def test_simulation_controls_are_refused_for_a_replay(
    service, project, shared_services, expect_error
):
    directory = live.record_sequence(
        shared_services.data_root / "sequences", "looped", duration_s=0.5
    )
    service.ok(
        "POST",
        f"/projects/{project}/tracking/start",
        json={"source": "replay", "sequence_directory": str(directory), "loop": True},
    )

    refused = service.post(
        f"/projects/{project}/tracking/simulation",
        json={"phantom_pose": live.pose_body(live.moved_pose((0.01, 0.0, 0.0)))},
    )

    error = expect_error(refused, 409, "INVALID_STATE", affected="tracking.simulation")
    assert error["details"] == {"source": "replay"}
    assert live.tracking(service, project)["state"] == "running"


def test_a_rejected_pose_stays_rejected_after_the_source_ends(
    service, project, shared_services, material
):
    # The phantom jumps 30 mm between two frames and the plate is covered right after, so
    # the tracker sees the jumped pose too few times to accept it as a new position.
    directory = live.record_sequence(
        shared_services.data_root / "sequences",
        "jump",
        duration_s=2.0,
        step_at_s=1.0,
        cover_from_s=1.08,
    )

    service.ok(
        "POST",
        f"/projects/{project}/tracking/start",
        json={"source": "replay", "sequence_directory": str(directory)},
    )
    ended = material.wait_until(
        lambda: _state(service, project, "ended"), timeout_s=30.0, what="the replay to end"
    )
    samples = service.ok("GET", f"/projects/{project}/tracking/samples")
    later = live.tracking(service, project)

    assert ended["usable"] is False
    # The reason is the rejection, not the age of the pose from before the jump.
    for status in (ended, later):
        assert status["reason"]["code"] == "TRACKING_UNAVAILABLE"
        assert status["reason"]["details"]["validity_reason"] == "inconsistent_motion"
    rejected = samples["rejected"]
    assert rejected["valid"] is False
    assert rejected["validity_reason"] == "inconsistent_motion"
    assert rejected["sequence"] > samples["accepted"]["sequence"]
    assert samples["latest"]["validity_reason"] in ("no_detection", "insufficient_markers")
    assert ended["statistics"]["rejected_by_reason"]["inconsistent_motion"] >= 1


def test_a_source_that_fails_becomes_a_failed_state_with_its_error(
    service, project, shared_services, material
):
    directory = live.record_sequence(
        shared_services.data_root / "sequences", "broken", duration_s=1.5
    )
    frames = json.loads((directory / "sequence.json").read_text(encoding="utf-8"))["frames"]
    (directory / frames[12]["file"]).unlink()
    stream = shared_services.track(service.stream(project))

    service.ok(
        "POST",
        f"/projects/{project}/tracking/start",
        json={"source": "replay", "sequence_directory": str(directory)},
    )
    failed = material.wait_until(
        lambda: _state(service, project, "failed"), timeout_s=20.0, what="the source to fail"
    )
    stopped = stream.wait_for(
        lambda event: event.type == "tracking.stopped", what="tracking.stopped"
    )

    assert failed["stop_reason"] == "source_error"
    assert failed["error"]["code"] == "ARTIFACT_MISSING"
    assert frames[12]["file"] in failed["error"]["message"]
    assert failed["latest"]["validity_reason"] == "source_error"
    assert failed["statistics"]["processed"] >= 5
    assert (stopped.payload["state"], stopped.payload["reason"]) == ("failed", "source_error")
    assert stopped.payload["error"]["code"] == "ARTIFACT_MISSING"
    # A failed session can be replaced by a new one.
    assert live.start_synthetic(service, project)["state"] == "running"


def test_replay_directories_are_checked(service, project, shared_services, tmp_path, expect_error):
    empty = shared_services.data_root / "sequences" / "empty"
    empty.mkdir(parents=True)
    outside = live.record_sequence(tmp_path / "elsewhere", "outside", duration_s=0.3)

    def start(directory):
        return service.post(
            f"/projects/{project}/tracking/start",
            json={"source": "replay", "sequence_directory": str(directory)},
        )

    expect_error(start(outside), 403, "PATH_NOT_ALLOWED")
    expect_error(start(empty), 500, "ARTIFACT_CORRUPTED")
    expect_error(start(empty / "absent"), 404, "NOT_FOUND")
    missing = service.post(f"/projects/{project}/tracking/start", json={"source": "replay"})
    expect_error(missing, 422, "INVALID_INPUT", affected="sequence_directory")
    assert live.tracking(service, project)["state"] == "idle"


# --------------------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------------------


def test_a_sequence_recorded_with_another_calibration_is_refused(
    service, project, shared_services, tmp_path, expect_error
):
    other = live.altered_tracking_manifest(
        tmp_path / "other_tracking.json", camera_shift_m=0.02, refresh_hash=True
    )
    from mri_robot_tracking.manifest import load_tracking_manifest

    directory = live.record_sequence(
        shared_services.data_root / "sequences",
        "other_calibration",
        duration_s=0.3,
        manifest=load_tracking_manifest(other),
    )

    refused = service.post(
        f"/projects/{project}/tracking/start",
        json={"source": "replay", "sequence_directory": str(directory)},
    )

    error = expect_error(refused, 422, "CALIBRATION_INVALID")
    assert "another calibration" in error["message"]
    assert live.tracking(service, project)["state"] == "idle"


def test_a_setup_with_a_calibration_that_fails_its_checksum_is_refused_and_not_stored(
    service, project, shared_services, expect_error
):
    corrupted = live.altered_tracking_manifest(
        shared_services.data_root / "corrupted_tracking.json",
        camera_shift_m=0.003,
        refresh_hash=False,
    )
    generation = service.ok("GET", f"/projects/{project}")["generation"]

    refused = service.put(
        f"/projects/{project}/navigation/setup", json={"tracking_manifest_path": str(corrupted)}
    )

    error = expect_error(refused, 422, "CALIBRATION_INVALID")
    assert "checksum" in error["message"]
    assert service.ok("GET", f"/projects/{project}")["generation"] == generation
    assert service.ok("GET", f"/projects/{project}/navigation/setup")["installed"] is False


def test_a_stored_calibration_that_was_changed_on_disk_is_refused(
    service, project, material, expect_error
):
    live.start_synthetic(service, project)
    material.wait_until(
        lambda: _usable(service, project), timeout_s=20.0, what="tracking to become usable"
    )
    service.ok("POST", f"/projects/{project}/tracking/stop")
    setup = service.ok("GET", f"/projects/{project}/navigation/setup")
    artifact_id = setup["tracking_manifest"]["artifact_id"]
    stored = Path(service.ok("GET", f"/projects/{project}/artifacts/{artifact_id}")["path"])
    # A marker 3 mm longer: every number stays plausible, only the hash reveals the edit.
    document = json.loads(stored.read_text(encoding="utf-8"))
    document["calibration"]["board"]["marker_length_m"] += 0.003
    os.chmod(stored, stat.S_IRUSR | stat.S_IWUSR)
    stored.write_text(json.dumps(document), encoding="utf-8")

    refused = service.post(f"/projects/{project}/tracking/start", json={"source": "synthetic"})
    after = service.ok("GET", f"/projects/{project}/navigation/setup")
    state = live.navigation(service, project)

    error = expect_error(refused, 422, "CALIBRATION_INVALID")
    assert error["affected"] == "navigation_setup.tracking_manifest"
    assert error["details"]["artifact_id"] == artifact_id
    assert error["details"]["recorded_sha256"] == setup["tracking_manifest"]["sha256"]
    assert live.tracking(service, project)["state"] == "stopped"
    assert (after["installed"], after["usable"]) == (True, False)
    assert after["problem"]["code"] == "CALIBRATION_INVALID"
    # Navigation reports the same cause and does not fail.
    assert state["valid"] is False
    assert live.reason_codes(state) == {"CALIBRATION_INVALID"}


def test_changing_the_setup_stops_tracking_that_used_the_earlier_calibration(
    service, project, shared_services, material
):
    live.start_synthetic(service, project)
    material.wait_until(
        lambda: _usable(service, project), timeout_s=20.0, what="tracking to become usable"
    )
    before = service.ok("GET", f"/projects/{project}/navigation/setup")
    stream = shared_services.track(service.stream(project))
    recalibrated = live.altered_tracking_manifest(
        shared_services.data_root / f"recalibrated_{project}.json",
        camera_shift_m=0.004,
        refresh_hash=True,
    )

    changed = service.ok(
        "PUT",
        f"/projects/{project}/navigation/setup",
        json={"tracking_manifest_path": str(recalibrated)},
    )
    status = live.tracking(service, project)
    announced = stream.wait_for(
        lambda event: (
            event.type == "navigation.setup_changed"
            and event.payload["tracking_revision"] == changed["tracking_revision"]
        ),
        what="navigation.setup_changed for the new revision",
    )
    stopped = stream.wait_for(
        lambda event: event.type == "tracking.stopped", what="tracking.stopped"
    )

    assert changed["changed"] is True
    assert changed["tracking_manifest"]["origin"] == "file"
    assert changed["tracking_manifest"]["sha256"] != before["tracking_manifest"]["sha256"]
    assert changed["tracking_revision"] == before["tracking_revision"] + 1
    assert changed["camera_calibration_version"] == before["camera_calibration_version"] + 1
    assert changed["board_calibration_version"] == before["board_calibration_version"]
    assert (status["state"], status["stop_reason"]) == ("stopped", "setup_changed")
    assert status["error"]["code"] == "CALIBRATION_INVALID"
    assert (
        announced.payload["setup"]["tracking_manifest"]["sha256"]
        == (changed["tracking_manifest"]["sha256"])
    )
    assert stopped.payload["reason"] == "setup_changed"
    # Tracking starts again with the new calibration.
    restarted = live.start_synthetic(service, project)
    assert (
        restarted["calibration"]["calibration_sha256"]
        == (changed["tracking_manifest"]["calibration_sha256"])
    )


# --------------------------------------------------------------------------------------
# The tracking process
# --------------------------------------------------------------------------------------


def test_tracking_runs_in_a_process_of_its_own_that_ends_with_the_session(
    service, project, material
):
    idle = live.tracking(service, project)
    live.start_synthetic(service, project)
    running = material.wait_until(
        lambda: _usable(service, project), timeout_s=20.0, what="tracking to become usable"
    )
    worker = running["worker_pid"]

    stopped = service.ok("POST", f"/projects/{project}/tracking/stop")

    assert idle["worker_pid"] is None
    assert worker not in (None, service.pid)
    assert psutil.Process(service.pid).is_running()
    # The stop waits for the process: when the route answers, it is gone.
    assert stopped["state"] == "stopped"
    assert not material.process_exists(worker)


def test_a_killed_service_leaves_no_tracking_process(services, material):
    own = services.start(plain=True)
    live.navigation_project(own, services.data_root, "prj_orphan")
    live.start_synthetic(own, "prj_orphan")
    worker = material.wait_until(
        lambda: _usable(own, "prj_orphan"), timeout_s=20.0, what="tracking to become usable"
    )["worker_pid"]
    assert material.process_exists(worker)

    own.kill()

    material.wait_until(
        lambda: not material.process_exists(worker),
        timeout_s=10.0,
        what="the tracking process to end after its service was killed",
    )


def test_a_tracking_process_that_dies_becomes_a_failed_state(service, project, material):
    live.start_synthetic(service, project)
    worker = material.wait_until(
        lambda: _usable(service, project), timeout_s=20.0, what="tracking to become usable"
    )["worker_pid"]

    psutil.Process(worker).kill()
    failed = material.wait_until(
        lambda: _state(service, project, "failed"), timeout_s=10.0, what="the session to fail"
    )
    stale = material.wait_until(
        lambda: _reason(service, project, "TRACKING_STALE"),
        timeout_s=5.0,
        what="the last pose to become stale",
    )
    restarted = live.start_synthetic(service, project)

    assert failed["stop_reason"] == "source_error"
    assert failed["error"]["code"] == "TRACKING_UNAVAILABLE"
    assert "ended unexpectedly" in failed["error"]["message"]
    assert stale["usable"] is False
    # The service itself is unharmed and tracking can be started again.
    assert restarted["state"] == "running"
    assert restarted["worker_pid"] not in (None, worker)
    material.wait_until(
        lambda: _usable(service, project), timeout_s=20.0, what="tracking to become usable again"
    )


def test_busy_request_handlers_do_not_make_tracking_stale(
    service, project, shared_services, material
):
    live.use_bench_workcell(service, shared_services.data_root, project)
    live.add_target(service, project, "T03")
    live.start_synthetic(service, project)
    material.wait_until(
        lambda: _usable(service, project), timeout_s=20.0, what="tracking to become usable"
    )
    stop = threading.Event()
    answered = []

    def hammer():
        # A client that asks for the navigation state as fast as the service answers.
        with httpx.Client(base_url=service.url, timeout=30.0) as client:
            while not stop.is_set():
                answered.append(
                    client.get(f"/projects/{project}/navigation", params={"target_id": "T03"})
                )

    clients = [threading.Thread(target=hammer, daemon=True) for _ in range(3)]
    for client in clients:
        client.start()
    try:
        deadline = time.monotonic() + 4.0
        ages = []
        while time.monotonic() < deadline:
            status = live.tracking(service, project)
            ages.append((status["usable"], status["age_s"]))
            time.sleep(0.05)
    finally:
        stop.set()
        for client in clients:
            client.join(timeout=30.0)
    statistics = live.tracking(service, project)["statistics"]

    assert len(answered) > 30
    assert all(response.status_code == 200 for response in answered)
    assert all(response.json()["tracking"]["usable"] for response in answered)
    # The camera loop kept going: no pose was older than the declared limit.
    assert all(usable for usable, _ in ages), ages
    assert max(age for _, age in ages) < live.BENCH_MAX_TRACKING_AGE_S
    assert statistics["overload_dropped"] == 0
