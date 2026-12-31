"""The view-model: the four statuses and their staleness, what each control may do and why
not, what the service offers, and the views the sections show.

The view-model is plain Python over the documents the service sends, so these tests hand
it documents of the shape the service publishes in ``interfaces/service_v1.json`` and move
the clock by hand. The same functions are exercised against the real service in
``test_slicer_lib_controller.py``.

Times are readings of the raw monotonic clock in nanoseconds; lengths are metres unless a
name says millimetres.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from MRIRobotWorkbenchLib import view_model as vm
from MRIRobotWorkbenchLib.api_client import ApiError

NOW = 7_000_000_000_000
SECOND = 1_000_000_000
BRIDGE_DOWN = "The robot bridge at http://127.0.0.1:9 does not accept connections."
SESSION = "trk_5c1d"


def after(seconds: float) -> int:
    """The clock reading ``seconds`` after ``NOW``."""
    return NOW + round(seconds * SECOND)


def health(pid: int = 4242, robot: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "status": "ok",
        "version": "0.1.0",
        "pid": pid,
        "database": {"ok": True, "journal": "wal"},
        "jobs": {"running": 0, "queued": 0, "max_workers": 2},
        "robot": robot or {"bridge_reachable": False, "ready": None, "problem": BRIDGE_DOWN},
    }


def openapi(without: tuple[str, ...] = ()) -> dict[str, Any]:
    """An OpenAPI description with the route of every feature except those named."""
    paths: dict[str, dict[str, Any]] = {}
    for feature in vm.FEATURES.values():
        if feature.key not in without:
            paths.setdefault(feature.path, {})[feature.method.lower()] = {}
    return {"paths": paths}


def capabilities(unavailable: tuple[str, ...] = ()) -> dict[str, Any]:
    kinds = ("volume_import", "point_registration", "image_registration", "robot_plan", "report")
    return {
        "job_kinds": [{"kind": kind, "available": kind not in unavailable} for kind in kinds],
        "data_roots": ["/data"],
    }


def connected() -> vm.AppState:
    state = vm.AppState(base_url="http://127.0.0.1:8765")
    state.health_ok(health(), NOW)
    state.set_capabilities(capabilities())
    state.set_openapi(openapi())
    return state


def project(manifest: dict[str, Any] | None = None, **fields: Any) -> dict[str, Any]:
    return {
        "id": "prj_bench",
        "name": "Bench study",
        "manifest": manifest or {},
        "invalidations": {},
        "status": {"unavailable_objects": []},
        **fields,
    }


def with_project(manifest: dict[str, Any] | None = None, **fields: Any) -> vm.AppState:
    state = connected()
    state.set_project(project(manifest, **fields))
    state.set_stream("open", 0, None, NOW)
    return state


def registration(status: str = "valid", **fields: Any) -> dict[str, Any]:
    return {
        "id": "preg_1",
        "status": status,
        "created_utc": "2026-03-04T10:15:02.118000Z",
        "fre_rms_m": 0.00042,
        "residuals": [
            {"pair_id": "F01", "used_in_fit": True, "inlier": True, "residual_m": 0.0003},
            {"pair_id": "F02", "used_in_fit": True, "inlier": True, "residual_m": 0.0005},
            {"pair_id": "F03", "used_in_fit": True, "inlier": False, "residual_m": 0.0041},
            {"pair_id": "F07", "used_in_fit": False, "inlier": False, "residual_m": 0.0006},
        ],
        **fields,
    }


def registered(outcome: str = "valid", **fields: Any) -> vm.AppState:
    manifest = {"point_registrations": {"preg_1": registration(outcome)}}
    return with_project(manifest, **fields)


def tracking_document(**fields: Any) -> dict[str, Any]:
    document = {
        "project_id": "prj_bench",
        "session_id": SESSION,
        "state": "running",
        "usable": True,
        "reason": None,
        "error": None,
        "max_age_s": 0.25,
        "accepted": {
            "sequence": 40,
            "acquisition_monotonic_ns": NOW,
            "reprojection_error_px": 0.0384,
            "visible_marker_count": 20,
            "quality": 0.8312,
            "phantom_position_std_m": 0.0000844,
        },
        "simulation": {
            "commanded_phantom_pose": {
                "parent_frame": "base_link",
                "child_frame": "phantom",
                "matrix": [
                    [1.0, 0.0, 0.0, 0.45],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.105],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            },
            "cover": None,
        },
    }
    document.update(fields)
    return document


def tracking(**fields: Any) -> vm.AppState:
    state = registered()
    state.set_tracking(tracking_document(**fields))
    return state


def robot_document(**fields: Any) -> dict[str, Any]:
    document = {
        "available": True,
        "ready": True,
        "not_ready_reasons": [],
        "backend": {
            "verified": True,
            "violation": False,
            "simulation": "Kinematic simulation on ros2_control mock hardware",
        },
        "problem": None,
        "action": {"state": None},
        "joints": {
            "joint_names": ["shoulder_pan", "elbow"],
            "positions_rad": [0.5, -1.25],
            "velocities_rad_s": [0.0, 0.0],
        },
        "tcp": {
            "parent_frame": "base_link",
            "child_frame": "pointer_tip",
            "matrix": [
                [1.0, 0.0, 0.0, 0.4125],
                [0.0, 1.0, 0.0, -0.0731],
                [0.0, 0.0, 1.0, 0.2504],
                [0.0, 0.0, 0.0, 1.0],
            ],
        },
    }
    document.update(fields)
    return document


def plan_record(state: str = "READY", **fields: Any) -> dict[str, Any]:
    return {
        "id": "plan_7",
        "state": state,
        "created_utc": "2026-03-04T10:20:00.000000Z",
        "updated_utc": "2026-03-04T10:20:03.000000Z",
        "planning_time_s": 0.418,
        "planning_outcome": "planned",
        "approach_pose": {"target_id": "tgt_a"},
        "snapshot": {"target_id": "tgt_a"},
        **fields,
    }


def planned(state: str = "READY", **fields: Any) -> vm.AppState:
    manifest = {
        "point_registrations": {"preg_1": registration()},
        "robot_plans": {"plan_7": plan_record(state, **fields)},
    }
    return with_project(manifest)


def words(state: vm.AppState, now_ns: int = NOW) -> dict[str, str]:
    return {status.key: status.word for status in vm.status_strip(state, now_ns)}


def rigid(axis: tuple[float, float, float], angle_rad: float, offset_m: Any) -> np.ndarray:
    """A rigid transform from a rotation about ``axis`` and a translation in metres."""
    unit = np.array(axis, dtype=float) / np.linalg.norm(axis)
    skew = np.array([[0.0, -unit[2], unit[1]], [unit[2], 0.0, -unit[0]], [-unit[1], unit[0], 0.0]])
    rotation = np.eye(3) + np.sin(angle_rad) * skew + (1.0 - np.cos(angle_rad)) * skew @ skew
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = offset_m
    return matrix


# An oblique chain from the robot base to the image; no two axes are aligned.
T_BASE_FROM_CAMERA = rigid((0.3, -0.8, 0.5), 2.1, (0.62, -0.31, 0.74))
T_CAMERA_FROM_BOARD = rigid((-0.6, 0.2, 0.75), 0.9, (0.04, -0.07, 0.58))
T_BOARD_FROM_PHANTOM = rigid((0.1, 0.9, -0.4), 0.35, (0.012, 0.094, -0.021))
T_PHANTOM_FROM_IMAGE = rigid((0.7, 0.1, 0.7), -0.26, (-0.0097, 0.0178, -0.0250))
CHAIN = (
    ("T_base_link_from_camera", "base_link", "camera", "camera_calibration", T_BASE_FROM_CAMERA),
    ("T_camera_from_marker_board", "camera", "marker_board", "tracking", T_CAMERA_FROM_BOARD),
    (
        "T_marker_board_from_phantom",
        "marker_board",
        "phantom",
        "board_calibration",
        T_BOARD_FROM_PHANTOM,
    ),
    (
        "T_phantom_from_image_reference",
        "phantom",
        "image_reference",
        "fiducial_registration",
        T_PHANTOM_FROM_IMAGE,
    ),
)


def navigation(**fields: Any) -> dict[str, Any]:
    rows = [
        {
            "name": name,
            "parent_frame": parent,
            "child_frame": child,
            "source": source,
            "version": 1,
            "age_s": 0.031 if source == "tracking" else None,
            "valid": True,
            "reason": None,
            "transform": {
                "parent_frame": parent,
                "child_frame": child,
                "kind": "rigid",
                "matrix": matrix.tolist(),
            },
        }
        for name, parent, child, source, matrix in CHAIN
    ]
    base_from_phantom = T_BASE_FROM_CAMERA @ T_CAMERA_FROM_BOARD @ T_BOARD_FROM_PHANTOM
    document = {
        "valid": True,
        "chain_complete": True,
        "chain": rows,
        "reasons": [],
        "T_base_link_from_phantom": {
            "parent_frame": "base_link",
            "child_frame": "phantom",
            "matrix": base_from_phantom.tolist(),
        },
    }
    document.update(fields)
    return document


# --------------------------------------------------------------------------------------
# Connection: liveness of the service apart from readiness of the robot
# --------------------------------------------------------------------------------------


def test_before_connecting_everything_is_unavailable_and_reconnect_is_offered() -> None:
    state = vm.AppState(base_url="http://127.0.0.1:8765")
    assert set(words(state).values()) == {"unavailable"}
    view = vm.connection_view(state, NOW)
    assert (view.word, view.can_reconnect) == ("not connected", True)


def test_a_live_service_with_an_unreachable_robot_is_connected_and_not_ready() -> None:
    state = connected()
    assert vm.connection_view(state, NOW).word == "connected"
    robot = vm.robot_status(state, NOW)
    assert (robot.level, robot.word) == (vm.LEVEL_UNAVAILABLE, "not connected")
    assert BRIDGE_DOWN in robot.detail
    rows = {row.name: row.word for row in vm.dependency_rows(state, NOW)}
    assert rows == {
        "Service": "connected",
        "State database": "ok",
        "Job workers": "ok",
        "Robot simulation": "not connected",
    }


def test_a_ready_robot_does_not_make_an_unreachable_service_look_alive() -> None:
    state = connected()
    state.set_robot(robot_document(), NOW)
    error = ApiError("SERVICE_UNREACHABLE", "Nothing listens there.", action="Start it.")
    assert state.health_failed(error) is True
    assert vm.connection_view(state, NOW).word == "unavailable"
    assert vm.robot_status(state, NOW).word == "unavailable"
    assert vm.controls(state, NOW)["create_project"].reason == "The service is not reachable."


def test_a_service_whose_database_fails_is_degraded_not_connected() -> None:
    state = vm.AppState(base_url="http://127.0.0.1:8765")
    document = health()
    document["database"] = {"ok": False}
    state.health_ok(document, NOW)
    view = vm.connection_view(state, NOW)
    assert (view.level, view.word) == (vm.LEVEL_FAILED, "degraded")


def test_without_a_project_the_project_statuses_say_so() -> None:
    assert words(connected()) == {
        "registration": "no project",
        "tracking": "no project",
        "robot": "not connected",
        "plan": "no project",
    }


def test_live_updates_are_reported_with_the_connection() -> None:
    state = with_project()
    assert vm.connection_view(state, NOW).live_updates == "Live updates on"
    state.set_stream("connecting", 3, None, after(1.0))
    assert vm.connection_view(state, after(2.0)).live_updates == "Live updates connecting"
    interrupted = vm.connection_view(state, after(1.0 + vm.STREAM_GRACE_S + 0.1))
    assert interrupted.live_updates == "Live updates interrupted, reconnecting (attempt 3)"


# --------------------------------------------------------------------------------------
# Registration status
# --------------------------------------------------------------------------------------


def test_registration_none_then_registering_then_valid() -> None:
    state = with_project()
    assert vm.registration_status(state, NOW).word == "not registered"
    state.upsert_job(
        {
            "id": "job_1",
            "project_id": "prj_bench",
            "kind": "point_registration",
            "state": "RUNNING",
            "progress_message": "Fitting 7 pairs",
        }
    )
    running = vm.registration_status(state, NOW)
    assert (running.level, running.word, running.detail) == (
        vm.LEVEL_WORKING,
        "registering",
        "Fitting 7 pairs",
    )
    state.upsert_job({"id": "job_1", "project_id": "prj_bench", "state": "SUCCEEDED"})
    state.set_project(project({"point_registrations": {"preg_1": registration()}}))
    valid = vm.registration_status(state, NOW)
    assert (valid.level, valid.word) == (vm.LEVEL_VALID, "valid")
    assert valid.detail.startswith("Fiducial registration error 0.42 mm RMS over 3 fiducials")
    assert "not the error at a target" in valid.detail


@pytest.mark.parametrize(
    ("status", "word"),
    [
        ("insufficient_data", "too few points"),
        ("degenerate_geometry", "points unsuitable"),
        ("excessive_residual", "residual too high"),
        ("failed_computation", "failed"),
    ],
)
def test_a_registration_that_did_not_pass_its_checks_is_failed(status: str, word: str) -> None:
    found = vm.registration_status(registered(status), NOW)
    assert (found.level, found.word) == (vm.LEVEL_FAILED, word)


def test_a_marked_registration_is_invalidated_with_the_reason() -> None:
    mark = {"reason": "fiducials changed after point_registration:preg_1 was computed."}
    state = registered(invalidations={"point_registration:preg_1": mark})
    found = vm.registration_status(state, NOW)
    assert (found.level, found.word) == (vm.LEVEL_STALE, "no longer valid")
    assert found.detail == (
        "Fiducials changed after the fiducial registration was computed. "
        "Register the fiducials again."
    )


def test_a_registration_the_service_reports_stale_is_invalidated() -> None:
    state = registered()
    state.point_registration = {
        "registration": {"id": "preg_1"},
        "stale": True,
        "invalidation": {"reason": "The volume was replaced."},
    }
    found = vm.registration_status(state, NOW)
    assert (found.word, found.detail) == (
        "no longer valid",
        "The volume was replaced. Register the fiducials again.",
    )


def test_a_registration_navigation_refuses_is_invalidated_with_navigations_reason() -> None:
    state = registered()
    refused = navigation(valid=False)
    refused["chain"][3]["valid"] = False
    refused["chain"][3]["reason"] = "The point registration is out of date; its inputs changed."
    state.navigation = refused
    found = vm.registration_status(state, NOW)
    assert found.level == vm.LEVEL_STALE
    assert found.detail.startswith("The point registration is out of date")


def test_a_registration_whose_file_is_missing_says_where_to_look() -> None:
    state = registered(status={"unavailable_objects": ["point_registration:preg_1"]})
    found = vm.registration_status(state, NOW)
    assert (found.level, found.word) == (vm.LEVEL_FAILED, "file missing")
    assert "Project section" in found.detail


def test_event_driven_statuses_become_unconfirmed_while_live_updates_are_down() -> None:
    state = planned("READY")
    assert words(state)["registration"] == "valid"
    assert words(state)["plan"] == "ready"
    state.set_stream("connecting", 1, None, after(10.0))
    # Within the grace nothing changes; after it the last known state is not vouched for.
    assert words(state, after(10.0 + vm.STREAM_GRACE_S - 0.1))["registration"] == "valid"
    late = after(10.0 + vm.STREAM_GRACE_S + 0.1)
    unconfirmed = vm.registration_status(state, late)
    assert (unconfirmed.level, unconfirmed.word) == (vm.LEVEL_STALE, "not confirmed")
    assert "Last known: Fiducial registration valid." in unconfirmed.detail
    assert vm.plan_status(state, late).word == "not confirmed"
    state.set_stream("open", 0, None, after(20.0))
    assert words(state, after(20.0))["registration"] == "valid"


# --------------------------------------------------------------------------------------
# Tracking status and its staleness
# --------------------------------------------------------------------------------------


def test_tracking_not_offered_is_said_from_the_services_own_routes() -> None:
    state = with_project()
    state.set_openapi(openapi(without=("tracking",)))
    found = vm.tracking_status(state, NOW)
    assert (found.level, found.word) == (vm.LEVEL_UNAVAILABLE, "not offered")
    assert found.detail == (
        "The installed service (version 0.1.0) does not offer tracking yet: it has no route "
        "POST /projects/{project_id}/tracking/start."
    )


def test_tracking_not_started_then_waiting_for_its_first_frame() -> None:
    state = registered()
    assert vm.tracking_status(state, NOW).word == "not started"
    state.set_tracking(tracking_document(state="idle", usable=False, accepted=None))
    assert vm.tracking_status(state, NOW).word == "not started"
    reason = {
        "code": "TRACKING_UNAVAILABLE",
        "message": "No tracking sample has been received.",
        "action": "Start tracking with a camera source and calibration.",
    }
    state.set_tracking(tracking_document(usable=False, accepted=None, reason=reason))
    waiting = vm.tracking_status(state, NOW)
    assert (waiting.level, waiting.word) == (vm.LEVEL_UNAVAILABLE, "waiting")
    assert waiting.detail == (
        "No tracking sample has been received. Start tracking with a camera source and calibration."
    )
    # The service calls the pose usable, but no accepted frame has been reported yet.
    state.set_tracking(tracking_document(accepted=None))
    assert vm.tracking_status(state, NOW).detail == "No camera frame has been accepted yet."


@pytest.mark.parametrize("limit_s", [0.25, 1.0, 1.27, 0.0333])
def test_a_frame_goes_stale_exactly_at_the_services_limit(limit_s: float) -> None:
    state = tracking(max_age_s=limit_s)
    at_limit = NOW + round(limit_s * SECOND)
    assert vm.tracking_turns_stale_ns(state) == at_limit + 1
    for now_ns, level, word in (
        (NOW + 1_000_000, vm.LEVEL_VALID, "current"),
        (at_limit - 1, vm.LEVEL_VALID, "current"),
        (at_limit, vm.LEVEL_VALID, "current"),
        (at_limit + 1, vm.LEVEL_STALE, "stale"),
        (at_limit + 1_000_000, vm.LEVEL_STALE, "stale"),
    ):
        found = vm.tracking_status(state, now_ns)
        assert (found.level, found.word) == (level, word), now_ns - at_limit


@pytest.mark.parametrize("limit_s", [0.25, 1.0, 1.27, 0.0333])
def test_the_status_never_contradicts_the_age_beside_it(limit_s: float) -> None:
    state = tracking(max_age_s=limit_s)
    at_limit = NOW + round(limit_s * SECOND)
    # Around the limit in steps of 0.1 ms, where rounding could turn the comparison round.
    for step in range(-25, 26):
        now_ns = at_limit + step * 100_000
        found = vm.tracking_status(state, now_ns)
        rows = {name: float(value) for name, value, _ in vm.tracking_readouts(state, now_ns)}
        assert (rows["Frame age"] > rows["Age limit"]) == (found.word == "stale"), step
        assert f"{rows['Frame age']:g} ms old" in found.detail


def test_the_age_is_written_with_its_limit() -> None:
    state = tracking()
    current = vm.tracking_status(state, after(0.120))
    assert current.detail == "The last accepted frame is 120 ms old; the limit is 250 ms."
    stale = vm.tracking_status(state, after(0.2504))
    assert stale.detail == "The last accepted frame is 251 ms old; the limit is 250 ms."


def test_the_services_stale_verdict_counts_at_once() -> None:
    reason = {"code": "TRACKING_STALE", "message": "The newest accepted frame is 300 ms old."}
    found = vm.tracking_status(tracking(usable=False, reason=reason), after(0.05))
    assert (found.word, found.detail) == ("stale", "The newest accepted frame is 300 ms old.")


def test_a_stale_verdict_about_an_older_frame_does_not_outlive_a_newer_one() -> None:
    state = tracking()
    state.apply_event("tracking.sample", sample(52, after(0.95)))
    reason = {"code": "TRACKING_STALE", "message": "The newest accepted frame is 900 ms old."}
    state.set_tracking(tracking_document(usable=False, reason=reason))  # still about frame 40
    assert vm.tracking_status(state, after(1.0)).word == "current"
    assert vm.tracking_status(state, after(1.21)).word == "stale"


def test_a_pose_the_service_refuses_is_invalid_with_its_reason() -> None:
    reason = {
        "code": "TRACKING_AMBIGUOUS",
        "message": "Two poses explain the image equally well.",
        "action": "Show more markers to the camera.",
    }
    found = vm.tracking_status(tracking(usable=False, reason=reason), after(0.05))
    assert (found.level, found.word) == (vm.LEVEL_FAILED, "pose rejected")
    assert found.detail == (
        "Two poses explain the image equally well. Show more markers to the camera."
    )


def test_a_failed_source_and_a_stopped_session_are_told_apart() -> None:
    failure = {"code": "TRACKING_UNAVAILABLE", "message": "The recording ended unexpectedly."}
    failed = vm.tracking_status(tracking(state="failed", usable=False, error=failure), NOW)
    assert (failed.level, failed.word) == (vm.LEVEL_FAILED, "failed")
    assert failed.detail == "The recording ended unexpectedly. Start tracking again."
    for ended in ("stopped", "ended"):
        found = vm.tracking_status(tracking(state=ended, usable=False), NOW)
        assert (found.level, found.word) == (vm.LEVEL_UNAVAILABLE, "stopped")


def sample(sequence: int, at_ns: int, **fields: Any) -> dict[str, Any]:
    payload = {
        "session_id": SESSION,
        "sequence": sequence,
        "valid": True,
        "acquisition_monotonic_ns": at_ns,
        "reprojection_error_px": 0.0512,
        "visible_marker_count": 18,
        "quality": 0.79,
        "phantom_position_std_m": 0.0000911,
        "T_base_link_from_phantom": {
            "parent_frame": "base_link",
            "child_frame": "phantom",
            "matrix": rigid((0.0, 0.0, 1.0), 0.02, (0.4625, -0.008, 0.109)).tolist(),
        },
    }
    payload.update(fields)
    return {"payload": payload}


def test_a_sample_event_keeps_tracking_current_and_moves_the_phantom() -> None:
    state = tracking()
    late = after(1.0)
    assert vm.tracking_status(state, late).word == "stale"
    hints = state.apply_event("tracking.sample", sample(52, after(0.95)))
    assert hints == frozenset({"frames"})
    assert vm.tracking_status(state, late).word == "current"
    assert state.tracked_pose["matrix"][0][3] == 0.4625
    readouts = {name: value.strip() for name, value, _unit in vm.tracking_readouts(state, late)}
    assert readouts == {
        "Frame age": "50",
        "Age limit": "250",
        "Reprojection error": "0.05",
        "Markers seen": "18",
        "Quality": "0.79",
        "Position spread": "0.09",
    }
    assert len(state.log) == 0  # samples are too frequent for the log


def test_rejected_samples_and_samples_of_another_session_change_nothing() -> None:
    state = tracking()
    rejected = sample(52, after(0.95), valid=False, T_base_link_from_phantom=None)
    assert state.apply_event("tracking.sample", rejected) == frozenset()
    other = sample(52, after(0.95), session_id="trk_other")
    assert state.apply_event("tracking.sample", other) == frozenset()
    assert state.tracked_pose is None
    assert vm.tracking_status(state, after(1.0)).word == "stale"


def test_an_older_status_answer_does_not_undo_a_newer_sample() -> None:
    state = tracking()
    state.apply_event("tracking.sample", sample(52, after(0.95)))
    state.set_tracking(tracking_document())  # read before the sample, answered after it
    assert state.tracking.acquisition_ns == after(0.95)
    assert vm.tracking_status(state, after(1.0)).word == "current"


def test_stopping_tracking_forgets_the_camera_image_and_the_tracked_pose() -> None:
    state = tracking()
    state.apply_event("tracking.sample", sample(52, after(0.95)))
    state.camera = {"png": b"", "markers": {"markers": []}}
    state.set_tracking(tracking_document(state="stopped", usable=False))
    assert state.camera is None
    assert state.tracked_pose is None


# --------------------------------------------------------------------------------------
# Robot status
# --------------------------------------------------------------------------------------


def test_robot_ready_then_stale_when_it_is_no_longer_read() -> None:
    state = with_project()
    state.set_robot(robot_document(), NOW)
    ready = vm.robot_status(state, after(1.0))
    assert (ready.level, ready.word) == (vm.LEVEL_VALID, "ready")
    assert ready.detail == "Kinematic simulation on ros2_control mock hardware"
    assert vm.robot_status(state, after(vm.HEALTH_STALE_S - 0.1)).word == "ready"
    stale = vm.robot_status(state, after(vm.HEALTH_STALE_S + 0.5))
    assert (stale.level, stale.word) == (vm.LEVEL_STALE, "stale")
    assert stale.detail == "The robot state was last read 6.5 s ago."


def test_robot_not_ready_lists_the_reasons() -> None:
    state = with_project()
    document = robot_document(ready=False, not_ready_reasons=["move_group is not running"])
    state.set_robot(document, NOW)
    found = vm.robot_status(state, NOW)
    assert (found.level, found.word) == (vm.LEVEL_FAILED, "not ready")
    assert found.detail == "The robot is not ready: move_group is not running."


def test_a_backend_other_than_mock_hardware_is_refused() -> None:
    state = with_project()
    backend = {"verified": False, "violation": True, "simulation": ""}
    state.set_robot(robot_document(backend=backend), NOW)
    found = vm.robot_status(state, NOW)
    assert (found.level, found.word) == (vm.LEVEL_FAILED, "wrong backend")
    assert "Nothing is sent to it" in found.detail


@pytest.mark.parametrize(
    ("action", "level", "word"),
    [
        ("PLANNING", vm.LEVEL_WORKING, "planning"),
        ("EXECUTING", vm.LEVEL_WORKING, "moving"),
        ("STOPPING", vm.LEVEL_WORKING, "stopping"),
        ("ABORTED", vm.LEVEL_FAILED, "motion failed"),
        ("UNKNOWN", vm.LEVEL_FAILED, "outcome unknown"),
        ("STOPPED", vm.LEVEL_VALID, "ready"),
        ("SUCCEEDED", vm.LEVEL_VALID, "ready"),
    ],
)
def test_the_robot_status_follows_the_action_state(action: str, level: str, word: str) -> None:
    state = with_project()
    state.set_robot(robot_document(action={"state": action}), NOW)
    found = vm.robot_status(state, NOW)
    assert (found.level, found.word) == (level, word)


def test_an_unreachable_bridge_is_a_state_with_the_services_words() -> None:
    state = with_project()
    problem = {"code": "BRIDGE_UNAVAILABLE", "message": BRIDGE_DOWN}
    state.set_robot(robot_document(available=False, ready=None, problem=problem), NOW)
    found = vm.robot_status(state, NOW)
    assert (found.level, found.word) == (vm.LEVEL_UNAVAILABLE, "not connected")
    assert found.detail == (
        f"{BRIDGE_DOWN} Start the robot simulation; the service itself is running."
    )


def test_robot_readouts_are_degrees_and_millimetres() -> None:
    state = with_project()
    state.set_robot(robot_document(), NOW)
    assert vm.robot_readouts(state) == (
        ("shoulder_pan", "28.65", "deg"),
        ("elbow", "-71.62", "deg"),
        ("Tool x", "412.50", "mm"),
        ("Tool y", "-73.10", "mm"),
        ("Tool z", "250.40", "mm"),
    )
    assert vm.robot_readouts(with_project()) == ()


# --------------------------------------------------------------------------------------
# Plan status
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("plan_state", "level", "word"),
    [
        ("PLANNING", vm.LEVEL_WORKING, "planning"),
        ("READY", vm.LEVEL_VALID, "ready"),
        ("EXECUTING", vm.LEVEL_WORKING, "running"),
        ("STOPPING", vm.LEVEL_WORKING, "stopping"),
        ("STOPPED", vm.LEVEL_STALE, "stopped"),
        ("SUCCEEDED", vm.LEVEL_VALID, "completed"),
        ("ABORTED", vm.LEVEL_FAILED, "motion failed"),
        ("UNKNOWN", vm.LEVEL_FAILED, "outcome unknown"),
    ],
)
def test_the_plan_status_follows_the_stored_plan(plan_state: str, level: str, word: str) -> None:
    found = vm.plan_status(planned(plan_state), NOW)
    assert (found.level, found.word) == (level, word)


def test_no_plan_then_planning_while_the_job_runs() -> None:
    state = registered()
    assert vm.plan_status(state, NOW).word == "none yet"
    job = {"id": "job_p", "project_id": "prj_bench", "kind": "robot_plan", "state": "QUEUED"}
    state.upsert_job(job)
    assert vm.plan_status(state, NOW).word == "planning"
    assert vm.controls(state, NOW)["plan"].reason == "Select a navigation target first."


def test_an_invalidated_plan_says_why_from_the_plan_or_from_the_mark() -> None:
    by_plan = planned("READY", invalidated_reason="The phantom moved 3.1 mm.")
    found = vm.plan_status(by_plan, NOW)
    assert (found.level, found.word) == (vm.LEVEL_STALE, "no longer valid")
    assert found.detail == "The phantom moved 3.1 mm. Plan again before executing."
    by_mark = planned("READY")
    mark = {"reason": "robot_plan:plan_7 is out of date because targets changed."}
    manifest = by_mark.manifest
    by_mark.set_project(project(manifest, invalidations={"robot_plan:plan_7": mark}))
    assert vm.plan_status(by_mark, NOW).detail.startswith("The motion plan is out of date")


def test_the_newest_plan_is_the_one_shown() -> None:
    older = plan_record("ABORTED", id="plan_3", updated_utc="2026-03-04T10:05:00.000000Z")
    state = with_project({"robot_plans": {"plan_3": older, "plan_7": plan_record("READY")}})
    assert state.plan.plan_id == "plan_7"
    assert vm.plan_status(state, NOW).word == "ready"


def test_plan_facts_tell_the_planning_the_refusals_and_the_execution() -> None:
    state = planned("READY")
    refusal = {"code": "PLAN_INVALIDATED", "message": "The target was edited."}
    state.navigation = navigation(
        plan={
            "plan_id": "plan_7",
            "invalidations": [refusal],
            "blocks": [],
            "phantom_translation_m": 0.0031,
        }
    )
    outcome = '{"success": true, "goal_strategy": "seeded_ik_joint_goal"}'
    state.manifest["robot_plans"]["plan_7"]["planning_outcome"] = outcome
    state.set_targets({"targets": [{"id": "tgt_a", "label": "Target 1"}]})
    execution = {
        "state": "STOPPED",
        "confirmed": True,
        "explanation": "Stopped because tracking was lost.",
        "execution_duration_s": 1.284,
        "stop": {
            "cause": {"kind": "tracking_lost", "reason": {"message": "No marker was seen."}},
            "request_to_acknowledge_s": 0.0123,
            "request_to_rest_s": 0.0871,
        },
    }
    state.plan_list = {"plans": [{"plan": {"id": "plan_7"}, "execution": execution}]}
    assert vm.plan_facts(state) == (
        "Plan for Target 1, made 2026-03-04 10:20:00 UTC",
        "Planned in 0.42 s, seeded ik joint goal",
        "The target was edited.",
        "Phantom moved 3.10 mm since planning",
    )
    # A motion that followed its plan has left the start state; that is no refusal.
    for started in ("EXECUTING", "STOPPING", "STOPPED", "SUCCEEDED", "ABORTED", "UNKNOWN"):
        state.manifest["robot_plans"]["plan_7"]["state"] = started
        assert vm.plan_facts(state) == (
            "Plan for Target 1, made 2026-03-04 10:20:00 UTC",
            "Planned in 0.42 s, seeded ik joint goal",
        )
    state.manifest["robot_plans"]["plan_7"]["state"] = "STOPPED"
    assert vm.execution_facts(state) == (
        "Motion stopped before its goal",
        "Motion took 1.28 s",
        "Reason: tracking was lost",
        "Acknowledged 12 ms after the request",
        "At rest 87 ms after the request",
        "Stopped because tracking was lost.",
    )
    assert vm.execution_facts(registered()) == ()
    assert vm.plan_facts(registered()) == ()


def test_an_unconfirmed_end_of_a_motion_is_not_shown_as_a_result() -> None:
    state = planned("UNKNOWN")
    execution = {"state": "UNKNOWN", "confirmed": False, "explanation": "The bridge was lost."}
    state.plan_list = {"plans": [{"plan": {"id": "plan_7"}, "execution": execution}]}
    assert vm.execution_facts(state) == (
        "End of the motion not known, not confirmed by the robot",
        "The bridge was lost.",
    )
    execution["state"] = "EXECUTING"
    assert vm.execution_facts(state)[0] == "Motion running"


def test_a_change_navigation_finds_ends_a_waiting_plan_before_the_service_marks_it() -> None:
    state = planned("READY")
    change = {"code": "PLAN_INVALIDATED", "message": "The target was moved after planning."}
    found = navigation(plan={"plan_id": "plan_7", "invalidations": [change], "blocks": []})
    state.navigation = found
    status = vm.plan_status(state, NOW)
    assert (status.level, status.word) == (vm.LEVEL_STALE, "no longer valid")
    notice = vm.invalidation_notice(state, NOW)
    assert notice.headline == "The plan is no longer valid"
    assert notice.detail == ("The target was moved after planning. Plan again before executing.")
    # The finding is about another plan: this one is untouched.
    found["plan"]["plan_id"] = "plan_3"
    assert vm.plan_status(state, NOW).word == "ready"
    assert vm.invalidation_notice(state, NOW) is None


def failed_job(kind: str, created: str) -> dict[str, Any]:
    return {
        "id": f"job_{kind}",
        "project_id": "prj_bench",
        "kind": kind,
        "state": "FAILED",
        "created_utc": created,
        "error": {"message": "The goal is out of reach.", "action": "Move the target."},
    }


def test_a_failed_planning_job_is_told_in_the_plan_status_until_a_newer_plan() -> None:
    state = registered()
    state.upsert_job(failed_job("robot_plan", "2026-03-04T10:21:00.000000Z"))
    found = vm.plan_status(state, NOW)
    assert (found.level, found.word) == (vm.LEVEL_FAILED, "planning failed")
    assert found.detail == "The goal is out of reach. Move the target."
    newer = plan_record("READY", created_utc="2026-03-04T10:22:00.000000Z")
    state.set_project(project({"robot_plans": {"plan_7": newer}}))
    assert vm.plan_status(state, NOW).word == "ready"


def test_a_failed_registration_job_is_told_in_the_registration_status() -> None:
    state = with_project()
    state.upsert_job(failed_job("point_registration", "2026-03-04T10:21:00.000000Z"))
    found = vm.registration_status(state, NOW)
    assert (found.word, found.headline) == ("failed", "Fiducial registration failed")
    assert found.detail == "The goal is out of reach. Move the target."


# --------------------------------------------------------------------------------------
# Wording: every status can stand on its own
# --------------------------------------------------------------------------------------


def test_every_status_word_has_a_sentence_of_its_own() -> None:
    """No status falls back to its title and word, whatever state the documents describe."""
    states = [vm.AppState(), connected(), with_project(), registered(), tracking()]
    states += [
        registered(status)
        for status in (
            "insufficient_data",
            "degenerate_geometry",
            "excessive_residual",
            "failed_computation",
        )
    ]
    states += [registered(invalidations={"point_registration:preg_1": {"reason": "Edited."}})]
    states += [registered(status={"unavailable_objects": ["point_registration:preg_1"]})]
    states += [tracking(state=name, usable=False) for name in ("failed", "stopped", "ended")]
    states += [tracking(accepted=None), tracking(usable=False, reason={"code": "X"})]
    states += [
        planned(name)
        for name in (
            "PLANNING",
            "READY",
            "EXECUTING",
            "STOPPING",
            "STOPPED",
            "SUCCEEDED",
            "ABORTED",
            "UNKNOWN",
        )
    ]
    states += [planned("READY", invalidated_reason="The phantom moved.")]
    for action in ("PLANNING", "EXECUTING", "STOPPING", "ABORTED", "UNKNOWN", "SUCCEEDED"):
        states.append(with_project())
        states[-1].set_robot(robot_document(action={"state": action}), NOW)
    for fields in ({"ready": False}, {"backend": {"violation": True}}, {"available": False}):
        states.append(with_project())
        states[-1].set_robot(robot_document(**fields), NOW)
    not_offered = with_project()
    not_offered.set_openapi(openapi(without=("tracking",)))
    interrupted = planned("READY")
    interrupted.set_stream("connecting", 1, None, NOW)
    seen = set()
    for state in [*states, not_offered, interrupted]:
        for now_ns in (NOW, after(100.0)):
            for status in vm.status_strip(state, now_ns):
                seen.add((status.key, status.word))
                assert status.headline != f"{status.title}: {status.word}", status
                assert status.headline[0].isupper()
                assert not status.headline.endswith(".")
                assert status.detail.endswith((".", "hardware")), status
    assert len(seen) >= 35


# --------------------------------------------------------------------------------------
# What the installed service offers
# --------------------------------------------------------------------------------------


def test_availability_is_unknown_until_the_service_has_described_itself() -> None:
    state = vm.AppState(base_url="http://127.0.0.1:8765")
    state.health_ok(health(), NOW)
    assert vm.availability(state, "tracking").offered is None
    assert vm.availability(state, "volume_import").offered is None
    state.set_capabilities(capabilities())
    state.set_openapi(openapi())
    assert vm.availability(state, "tracking").offered is True
    assert vm.availability(state, "volume_import").offered is True


def test_a_job_kind_without_a_handler_is_not_offered() -> None:
    state = connected()
    state.set_capabilities(capabilities(unavailable=("volume_import",)))
    found = vm.availability(state, "volume_import")
    assert found.offered is False
    assert found.statement == (
        "The installed service (version 0.1.0) does not offer volume import yet: it has no "
        "handler for the job kind volume_import."
    )


def test_a_route_answered_as_missing_is_remembered_until_the_service_restarts() -> None:
    state = connected()
    missing = ApiError("NOT_FOUND", "No route GET /phantom/design.", affected="route")
    state.note_route_missing("phantom_design", missing)
    found = vm.availability(state, "phantom_design")
    assert found.offered is False
    assert found.statement.endswith("the phantom design yet: No route GET /phantom/design.")
    # Another process id is another installation: ask it again.
    assert state.health_ok(health(pid=5151), after(5.0)) is True
    assert state.missing_routes == {}
    assert vm.availability(state, "phantom_design").offered is None


# --------------------------------------------------------------------------------------
# Controls
# --------------------------------------------------------------------------------------


def test_without_a_project_every_project_control_says_to_open_one() -> None:
    allowed = vm.controls(connected(), NOW)
    assert allowed["create_project"].allowed
    for name in ("save_project", "import_volume", "place_target", "register_points", "plan"):
        assert not allowed[name].allowed
        assert allowed[name].reason == "Open or create a project first.", name


def test_placing_needs_a_volume_that_is_shown() -> None:
    state = with_project()
    assert vm.controls(state, NOW)["place_target"].reason == (
        "Import a volume first: a point is marked in an image."
    )
    volume = {"id": "vol_t1", "frame": "image_reference"}
    state.set_project(project({"volumes": {"vol_t1": volume}}))
    assert vm.controls(state, NOW)["place_fiducial"].reason == (
        "Show the image in the views first, then mark points on it."
    )
    state.shown_volume_ids = ("vol_t1",)
    assert vm.controls(state, NOW)["place_target"].allowed


def pair(pair_id: str, **fields: Any) -> dict[str, Any]:
    return {
        "id": pair_id,
        "label": f"Fiducial {pair_id}",
        "image_point": {
            "frame": "image_reference",
            "position_m": [0.0312, -0.0127, 0.0405],
            "provenance": "slicer_markup",
            "source_volume_id": "vol_t1",
            "included": True,
        },
        "phantom_point": {"frame": "phantom", "position_m": [0.0311, 0.0289, 0.0632]},
        "included": True,
        "evaluation_only": False,
        "weight": 1.0,
        "measurement": {},
        **fields,
    }


def test_registering_needs_a_pair_in_the_fit_and_no_running_registration() -> None:
    state = with_project()
    nothing = "Mark fiducial pairs first; none is included in the fit."
    assert vm.controls(state, NOW)["register_points"].reason == nothing
    state.fiducials = [pair("F07", evaluation_only=True), pair("F04", included=False)]
    assert vm.controls(state, NOW)["register_points"].reason == nothing
    state.fiducials.append(pair("F01"))
    assert vm.controls(state, NOW)["register_points"].allowed
    job = {"id": "job_r", "project_id": "prj_bench", "kind": "point_registration"}
    state.upsert_job({**job, "state": "RUNNING"})
    assert vm.controls(state, NOW)["register_points"].reason == (
        "A fiducial registration is already running."
    )


def test_tracking_controls_follow_the_session() -> None:
    state = registered()
    before = vm.controls(state, NOW)
    assert before["start_tracking"].allowed
    assert before["stop_tracking"].reason == "Tracking is not running."
    assert before["simulate"].reason == "Start tracking with the simulated camera first."
    problem = {"message": "The stored workcell no longer matches its hash."}
    state.setup = {"installed": True, "usable": False, "problem": problem}
    assert vm.controls(state, NOW)["start_tracking"].reason == (
        "The stored navigation setup cannot be used. The stored workcell no longer matches "
        "its hash."
    )
    state.setup = {"installed": True, "usable": True}
    state.set_tracking(tracking_document())
    running = vm.controls(state, NOW)
    assert running["start_tracking"].reason == "Tracking is already running."
    assert running["stop_tracking"].allowed
    assert running["simulate"].allowed
    state.set_tracking(tracking_document(simulation=None))
    assert vm.controls(state, NOW)["simulate"].reason == "A recorded sequence cannot be changed."


def test_executing_needs_a_ready_plan_a_ready_robot_and_current_tracking() -> None:
    state = registered()
    state.set_tracking(tracking_document())
    assert vm.controls(state, NOW)["execute"].reason == (
        "No motion plan yet. Select a target and plan an approach."
    )
    state.set_project(
        project(
            {
                "point_registrations": {"preg_1": registration()},
                "robot_plans": {"plan_7": plan_record("READY")},
            }
        )
    )
    assert vm.controls(state, NOW)["execute"].reason.startswith("Robot simulation not connected.")
    state.set_robot(robot_document(), NOW)
    assert vm.controls(state, after(0.1))["execute"].allowed
    assert vm.controls(state, after(1.0))["execute"].reason.startswith(
        "Tracking is stale. The last accepted frame is"
    )
    block = {"code": "ROBOT_NOT_READY", "message": "The collision scene is not loaded."}
    state.navigation = navigation(
        plan={"plan_id": "plan_7", "executable": False, "invalidations": [], "blocks": [block]}
    )
    assert vm.controls(state, after(0.1))["execute"].reason == (
        "The collision scene is not loaded."
    )
    assert vm.controls(state, after(0.1))["stop_robot"].allowed


@pytest.mark.parametrize(
    ("job_state", "cancel", "rerun"),
    [
        ("QUEUED", "", "The job has not finished yet."),
        ("RUNNING", "", "The job has not finished yet."),
        (
            "CANCEL_REQUESTED",
            "Cancellation was already requested; the job is stopping.",
            "The job has not finished yet.",
        ),
        ("SUCCEEDED", "The job has already finished (succeeded).", ""),
        ("INTERRUPTED", "The job has already finished (interrupted).", ""),
    ],
)
def test_job_controls_follow_the_job_state(job_state: str, cancel: str, rerun: str) -> None:
    state = with_project()
    state.upsert_job(
        {"id": "job_1", "project_id": "prj_bench", "kind": "report", "state": job_state}
    )
    allowed = vm.controls(state, NOW, "job_1")
    assert (allowed["cancel_job"].reason, allowed["rerun_job"].reason) == (cancel, rerun)
    assert vm.controls(state, NOW)["cancel_job"].reason == "Select a job first."


# --------------------------------------------------------------------------------------
# Events
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("event", "hints"),
    [
        ("target.created", {"targets", "project"}),
        ("fiducials.replaced", {"fiducials", "project"}),
        ("results.invalidated", {"project"}),
        ("tracking.state_changed", {"tracking"}),
        ("navigation.setup_changed", {"setup", "project"}),
        ("robot.execution_finished", {"robot", "project"}),
        ("tracking.frame", set()),
        ("something.new", set()),
    ],
)
def test_an_event_names_the_documents_to_read_again(event: str, hints: set[str]) -> None:
    state = with_project()
    assert state.apply_event(event, {"payload": {}}) == frozenset(hints)


def test_job_events_update_progress_and_ask_for_the_result() -> None:
    state = with_project()
    assert state.apply_event("job.created", {"job_id": "job_1", "payload": {}}) == frozenset(
        {"job:job_1"}
    )
    state.upsert_job(
        {"id": "job_1", "project_id": "prj_bench", "kind": "report", "state": "RUNNING"}
    )
    progress = {"job_id": "job_1", "payload": {"progress": 0.4, "message": "Rendering tables"}}
    assert state.apply_event("job.progress", progress) == frozenset()
    assert state.jobs["job_1"]["progress_message"] == "Rendering tables"
    done = {"job_id": "job_1", "payload": {"to_state": "SUCCEEDED"}}
    assert state.apply_event("job.state_changed", done) == frozenset({"job:job_1", "project"})
    assert state.active_jobs() == []


def test_a_job_of_another_project_is_not_taken_in() -> None:
    state = with_project()
    state.upsert_job({"id": "job_x", "project_id": "prj_other", "state": "RUNNING"})
    assert state.jobs == {}


# --------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------


def test_a_revision_conflict_gets_a_message_of_its_own() -> None:
    error = ApiError(
        "REVISION_CONFLICT",
        "Stale revision.",
        affected="target:tgt_a",
        details={"expected_revision": 2, "current_revision": 3},
        trace_id="9f1c",
        http_status=409,
    )
    state = with_project()
    view = state.set_error("points", error)
    assert view.conflict is True
    assert view.message == (
        "The service refused the edit because the object changed in the meantime (edited "
        "against revision 2, now at revision 3). Nothing was written."
    )
    assert view.action.startswith("The current state has been loaded again")
    assert view.support_line == "REVISION_CONFLICT \u00b7 trace 9f1c"
    assert state.log[-1].code == "REVISION_CONFLICT"
    state.clear_error("points")
    assert state.errors == {}


def test_another_error_keeps_the_services_message_and_action() -> None:
    error = ApiError("ROBOT_NOT_READY", "The robot cannot plan now.", action="Start the stack.")
    view = vm.ErrorView.from_error(error)
    assert (view.message, view.action, view.conflict) == (
        "The robot cannot plan now.",
        "Start the stack.",
        False,
    )
    assert view.support_line == "ROBOT_NOT_READY"


# --------------------------------------------------------------------------------------
# Fiducial pairs
# --------------------------------------------------------------------------------------


def test_the_use_of_a_pair_is_read_from_its_marks() -> None:
    assert vm.fiducial_use(pair("F01")) == vm.USE_FIT
    assert vm.fiducial_use(pair("F07", evaluation_only=True)) == vm.USE_EVALUATION
    assert vm.fiducial_use(pair("F04", included=False)) == vm.USE_EXCLUDED
    assert vm.fiducial_use(pair("F04", included=False, evaluation_only=True)) == vm.USE_EXCLUDED


def test_a_pair_is_sent_back_the_way_it_was_stored() -> None:
    named = pair("F02", phantom_fiducial_id="F02")
    body = vm.fiducial_pair_body(named, use=vm.USE_EVALUATION)
    assert body["phantom_fiducial_id"] == "F02"
    assert "phantom_point" not in body
    assert (body["included"], body["evaluation_only"]) == (True, True)
    explicit = vm.fiducial_pair_body(pair("F09"), use=vm.USE_EXCLUDED)
    assert explicit["phantom_point"]["position_m"] == [0.0311, 0.0289, 0.0632]
    assert (explicit["included"], explicit["evaluation_only"]) == (False, False)
    unchanged = vm.fiducial_pair_body(pair("F09", evaluation_only=True))
    assert (unchanged["included"], unchanged["evaluation_only"]) == (True, True)


def test_only_a_fitted_pair_can_be_an_outlier() -> None:
    state = registered()
    state.fiducials = [pair("F01"), pair("F03"), pair("F07", evaluation_only=True)]
    rows = {row.pair_id: row for row in vm.fiducial_rows(state)}
    assert (rows["F01"].residual_mm, rows["F01"].outlier) == ("0.30", False)
    assert (rows["F03"].residual_mm, rows["F03"].outlier) == ("4.10", True)
    assert (rows["F07"].use, rows["F07"].residual_mm, rows["F07"].outlier) == (
        "evaluation",
        "0.60",
        False,
    )


# --------------------------------------------------------------------------------------
# The frame chain and what is drawn from it
# --------------------------------------------------------------------------------------


def test_the_image_is_placed_through_the_whole_chain() -> None:
    expected = np.linalg.inv(
        T_BASE_FROM_CAMERA @ T_CAMERA_FROM_BOARD @ T_BOARD_FROM_PHANTOM @ T_PHANTOM_FROM_IMAGE
    )
    found = np.array(vm.image_from_base_link(navigation()))
    assert np.allclose(found, expected, atol=1e-12)
    # A point of the robot frame lands where the chain says, not at a mirrored place.
    point = np.array([0.4125, -0.0731, 0.2504, 1.0])
    assert np.allclose(found @ point, expected @ point, atol=1e-12)


def test_a_newer_tracked_pose_keeps_the_phantom_where_it_is_in_the_image() -> None:
    moved = rigid((0.2, 0.3, 0.93), 0.4, (0.4625, -0.008, 0.109))
    pose = {"parent_frame": "base_link", "child_frame": "phantom", "matrix": moved.tolist()}
    found = np.array(vm.image_from_base_link(navigation(), pose))
    assert np.allclose(found @ moved, np.linalg.inv(T_PHANTOM_FROM_IMAGE), atol=1e-12)


@pytest.mark.parametrize("broken", [0, 1, 2, 3])
def test_nothing_is_aligned_while_a_link_is_missing_or_refused(broken: int) -> None:
    refused = navigation()
    refused["chain"][broken]["valid"] = False
    assert vm.image_from_base_link(refused) is None
    missing = navigation()
    missing["chain"][broken]["transform"] = None
    assert vm.image_from_base_link(missing) is None
    assert vm.image_from_base_link(navigation(chain_complete=False)) is None
    assert vm.image_from_base_link(None) is None


def test_chain_rows_show_source_age_and_validity_of_every_link() -> None:
    document = navigation()
    document["chain"][1].update(valid=False, reason="The newest accepted frame is 1.2 s old.")
    document["chain"][3].update(valid=False, transform=None, reason="No registration yet.")
    rows = vm.chain_rows(document)
    assert [(row.name, row.source, row.age, row.word) for row in rows] == [
        ("T_base_link_from_camera", "camera calibration", "", "valid"),
        ("T_camera_from_marker_board", "tracking", "31 ms", "invalid"),
        ("T_marker_board_from_phantom", "board calibration", "", "valid"),
        ("T_phantom_from_image_reference", "fiducial registration", "", "missing"),
    ]
    assert rows[1].reason == "The newest accepted frame is 1.2 s old."
    assert rows[3].matrix_lines == ()
    assert len(rows[0].matrix_lines) == 4
    assert rows[1].description == (
        "T_camera_from_marker_board\nInvalid: source tracking, version 1, age 31 ms\n"
        "The newest accepted frame is 1.2 s old."
    )
    assert rows[0].description.splitlines()[0] == "T_base_link_from_camera"
    assert vm.chain_rows(None) == ()


def test_the_approach_is_drawn_from_the_standoff_pose_to_the_target() -> None:
    pose = {
        "tcp_pose": {"matrix": rigid((0.0, 1.0, 0.0), 3.0, (0.4712, 0.0128, 0.2931)).tolist()},
        "surface_point_m": [0.4756, 0.0101, 0.2433],
        "target_position_m": [0.4834, 0.0078, 0.1489],
        "pointing_ray": {"origin_m": [0.4712, 0.0128, 0.2931], "direction": [0.08, -0.03, -1.0]},
    }
    found = vm.approach_geometry(navigation(approach={"pose": pose}))
    assert found == vm.ApproachGeometry(
        standoff_m=(0.4712, 0.0128, 0.2931),
        surface_m=(0.4756, 0.0101, 0.2433),
        ray_start_m=(0.4712, 0.0128, 0.2931),
        ray_end_m=(0.4834, 0.0078, 0.1489),
    )
    assert vm.approach_geometry(navigation(approach={"pose": None})) is None
    assert vm.approach_geometry(None) is None


def test_navigation_facts_give_the_target_in_both_frames_and_every_reason() -> None:
    state = registered()
    reason = {"message": "The target lies outside the phantom.", "action": "Move the target."}
    state.navigation = navigation(
        valid=False,
        reasons=[reason],
        target={
            "phantom": {"position_m": [0.0331, 0.0074, 0.0441]},
            "base_link": {"position_m": [0.4834, 0.0078, 0.1489]},
        },
        approach={
            "standoff_m": 0.05,
            "direction_source": "default",
            "approach_direction_phantom": [0.6, 0.0, 0.8],
            "workspace": {"findings": ["The wrist is 12 mm above the table."]},
        },
    )
    facts = vm.navigation_facts(state)
    assert facts.valid is False
    assert facts.reasons == ("The target lies outside the phantom. Move the target.",)
    assert facts.target_phantom_mm == ("33.10", " 7.40", "44.10")
    assert facts.target_base_mm == ("483.40", "  7.80", "148.90")
    assert (facts.standoff_mm, facts.standoff_m) == ("50.00", 0.05)
    assert facts.direction == "through the nearest point of the surface"
    assert facts.direction_phantom == (0.6, 0.0, 0.8)
    assert facts.workspace == "The wrist is 12 mm above the table."
    assert vm.navigation_facts(registered()) is None


# --------------------------------------------------------------------------------------
# The user's choices for the approach
# --------------------------------------------------------------------------------------


def plan_request_schema() -> dict[str, Any]:
    """The planning request as the service's OpenAPI description states it."""

    def optional(**bounds: Any) -> dict[str, Any]:
        return {"anyOf": [{"type": "number", **bounds}, {"type": "null"}]}

    fields = {
        "standoff_m": optional(exclusiveMinimum=0.0, maximum=0.4),
        "velocity_scaling": optional(minimum=0.002, maximum=0.9),
    }
    return {"schemas": {"PlanRequestBody": {"properties": fields}}}


def test_the_limits_of_an_approach_come_from_the_service() -> None:
    state = connected()
    assert state.plan_limits == vm.PlanLimits()
    state.set_openapi({**openapi(), "components": plan_request_schema()})
    assert state.plan_limits == vm.PlanLimits(standoff_max_m=0.4, speed_min=0.002, speed_max=0.9)


def test_what_the_user_chose_is_asked_of_navigation_and_of_the_planner() -> None:
    state = registered()
    assert vm.approach_query(state) == {}
    state.selected_target_id = "tgt_a"
    assert vm.plan_body(state) == {"target_id": "tgt_a"}
    state.plan_options = vm.PlanOptions(0.075, (0.6, 0.0, 0.8), 0.05)
    expected = {"target_id": "tgt_a", "standoff_m": 0.075, "approach_direction": [0.6, 0.0, 0.8]}
    assert vm.approach_query(state) == expected
    assert vm.plan_body(state) == {**expected, "velocity_scaling": 0.05}
    state.clear_project()
    assert state.plan_options == vm.PlanOptions()


def test_an_approach_the_service_refuses_is_not_planned() -> None:
    state = registered()
    state.set_targets({"targets": [{"id": "tgt_a", "label": "Target 1"}]})
    state.selected_target_id = "tgt_a"
    assert vm.controls(state, NOW)["plan"].allowed
    state.set_error("approach", ApiError("INVALID_INPUT", "The direction is not a unit vector."))
    assert vm.controls(state, NOW)["plan"].reason == (
        "The service refuses this approach. The direction is not a unit vector."
    )


# --------------------------------------------------------------------------------------
# The simulated camera
# --------------------------------------------------------------------------------------


def test_moving_the_simulated_phantom_shifts_the_commanded_pose_in_metres() -> None:
    state = tracking()
    body = vm.simulated_pose_body(state, (12.5, -8.0, 4.0), 0.5)
    assert body["duration_s"] == 0.5
    pose = body["phantom_pose"]
    assert (pose["parent_frame"], pose["child_frame"]) == ("base_link", "phantom")
    assert [row[3] for row in pose["matrix"][:3]] == pytest.approx([0.4625, -0.008, 0.109])
    assert [row[:3] for row in pose["matrix"][:3]] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert vm.simulated_pose_body(tracking(simulation=None), (1.0, 0.0, 0.0), 0.5) is None


def test_the_cover_of_the_marker_plate_is_read_from_the_session() -> None:
    assert vm.markers_covered(tracking()) is False
    simulation = tracking_document()["simulation"]
    simulation["cover"] = {"u_min": 0.0, "v_min": 0.0, "u_max": 1.0, "v_max": 1.0}
    assert vm.markers_covered(tracking(simulation=simulation)) is True
    assert vm.markers_covered(registered()) is False


# --------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------


def report(report_id: str, created: str, revision: int = 1) -> dict[str, Any]:
    return {
        "id": report_id,
        "revision": revision,
        "title": f"Project report {report_id}",
        "created_utc": created,
        "artifact_ids": {"markdown": f"art_md_{report_id}", "html": f"art_html_{report_id}"},
    }


def test_reports_are_listed_newest_first_with_whether_their_inputs_changed() -> None:
    first = report("rep_a", "2026-03-04T10:30:00.000000Z")
    second = report("rep_b", "2026-03-04T11:45:00.000000Z", revision=2)
    state = with_project({"reports": {"rep_a": first, "rep_b": second}})
    rows = vm.report_rows(state)
    assert [(row.report_id, row.state) for row in rows] == [("rep_b", ""), ("rep_a", "")]
    assert rows[0].export_artifact_id == "art_html_rep_b"
    assert rows[0].export_extension == "html"
    state.report_list = {
        "reports": [
            {"report": {"id": "rep_a", "revision": 1}, "current": False},
            {"report": {"id": "rep_b", "revision": 1}, "current": True},
        ]
    }
    states = {row.report_id: row.state for row in vm.report_rows(state)}
    # The listing still describes revision 1 of rep_b; nothing is claimed about revision 2.
    assert states == {"rep_a": "inputs changed", "rep_b": ""}


def test_registrations_are_compared_side_by_side() -> None:
    state = registered()
    state.registrations = {
        "point_registrations": [
            {
                "id": "preg_1",
                "version": 2,
                "method": "weighted_least_squares",
                "usable": True,
                "stale": False,
                "status": "valid",
                "fitted_pair_count": 7,
                "outlier_count": 1,
                "fre_rms_m": 0.00042,
                "independent_error": {"rms_m": 0.00061},
                "elapsed_s": 0.0312,
                "created_utc": "2026-03-04T10:15:02.118000Z",
            }
        ],
        "image_registrations": [
            {
                "id": "ireg_1",
                "version": 1,
                "moving_volume_id": "vol_t2",
                "usable": False,
                "stale": True,
                "status": "valid",
                "iterations": 148,
                "quality_flags": [],
                "elapsed_s": 6.42,
                "created_utc": "2026-03-04T10:40:00.000000Z",
            }
        ],
    }
    rows = vm.comparison_rows(state)
    assert [(row.kind, row.name, row.word) for row in rows] == [
        ("Images", "vol_t2 v1", "no longer valid"),
        ("Fiducials", "weighted least squares v2", "valid"),
    ]
    assert (rows[1].fre_mm, rows[1].independent_rms_mm) == ("0.42", "0.61")
    assert rows[1].detail == "7 pairs, 1 outlier"
    assert (rows[0].fre_mm, rows[0].detail) == ("\u2014", "148 iterations, no quality flag")
    assert vm.comparison_rows(with_project()) == ()
