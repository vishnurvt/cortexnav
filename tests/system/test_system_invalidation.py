"""Plans that no longer hold are refused before the robot moves; the real planner refuses
what it cannot reach.

Each test plans with the real robot stack, changes one thing the plan depends on, and
asks for the execution. The refusal must name the change, and the robot's joints, read
from the bridge itself, must not have changed.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.failure_scenario


def _refused(bench, expect_error, plan_id, start_joints):
    """Ask for the execution and require the refusal; returns the reasons."""
    stream = bench.stream()
    executions_before = _execution_events(bench)
    refused = bench.execute(plan_id)
    error = expect_error(refused, 409, "PLAN_INVALIDATED", affected=f"robot_plan:{plan_id}")
    reasons = error["details"]["reasons"]
    assert reasons
    assert all(reason["code"] == "PLAN_INVALIDATED" for reason in reasons)
    assert error["details"]["reason_count"] >= len(reasons)
    assert "Request a new plan" in error["action"]
    # Nothing was sent to the robot.
    assert _execution_events(bench) == executions_before
    assert float(np.abs(bench.joints() - start_joints).max()) < 1e-6
    # The plan is marked, stays unexecuted and is refused the same way again.
    view = bench.plan_view(plan_id)
    assert view["plan"]["state"] == "READY"
    assert view["invalidated_reason"]
    assert view["execution"] is None
    again = bench.execute(plan_id)
    assert again.json()["error"]["code"] == "PLAN_INVALIDATED"
    event = stream.wait_for(
        lambda event: event.type == "robot.plan_invalidated", what="robot.plan_invalidated"
    )
    assert event.payload["plan_id"] == plan_id
    return reasons


def _execution_events(bench) -> int:
    """How many executions the bridge has started, from its own event log."""
    events = bench.robot.events(0)["events"]
    return sum(1 for event in events if event["type"] == "EXECUTION_STARTED")


def _mentions(reasons, *words: str) -> bool:
    text = " ".join(f"{reason['message']} {reason['affected']}" for reason in reasons).lower()
    return any(word in text for word in words)


def test_a_target_edited_after_planning_invalidates_the_plan(bench, live, expect_error):
    bench.project("target-edited")
    plan_id = bench.plan()["plan"]["id"]
    start = bench.joints()

    # The target moves by one millimetre in the image.
    path = f"/projects/{bench.project_id}/targets/{bench.target_id}"
    target = bench.service.ok("GET", path)["target"]
    position = list(target["position_m"])
    position[1] += 0.001
    bench.service.ok(
        "PUT",
        path,
        json={
            "expected_revision": target["revision"],
            "label": target["label"],
            "frame": target["frame"],
            "position_m": position,
            "source_volume_id": target["source_volume_id"],
        },
    )
    validity = bench.navigation()["plan"]

    reasons = _refused(bench, expect_error, plan_id, start)
    assert _mentions(reasons, "target")
    assert (validity["valid"], validity["executable"]) == (False, False)
    assert validity["invalidations"]
    # A new plan for the edited target can be made and run.
    replanned = bench.plan()
    assert replanned["plan"]["id"] != plan_id
    assert bench.execute(replanned["plan"]["id"]).status_code == 202
    assert bench.wait_plan(replanned["plan"]["id"], "SUCCEEDED", "STOPPED", "ABORTED")["plan"][
        "state"
    ] == ("SUCCEEDED")


def test_a_calibration_changed_after_planning_invalidates_the_plan(
    bench, live, expect_error, tmp_path
):
    bench.project("calibration-changed")
    plan_id = bench.plan()["plan"]["id"]
    start = bench.joints()

    # The camera is declared 4 mm from where it was: a new, consistent calibration.
    altered = live.altered_tracking_manifest(
        bench.services.data_root / "tracking_moved_camera.json",
        camera_shift_m=0.004,
        refresh_hash=True,
    )
    bench.service.ok(
        "PUT",
        f"/projects/{bench.project_id}/navigation/setup",
        json={
            "tracking_manifest_path": str(altered),
            "workcell_path": str(bench.services.data_root / f"{bench.project_id}_workcell.json"),
        },
    )
    bench.start_tracking()

    reasons = _refused(bench, expect_error, plan_id, start)
    assert _mentions(reasons, "calibration", "camera", "transform")


def test_a_registration_changed_after_planning_invalidates_the_plan(bench, expect_error):
    bench.project("registration-changed")
    plan_id = bench.plan()["plan"]["id"]
    start = bench.joints()

    # One annotated fiducial is corrected, so the stored registration is out of date.
    stored = bench.service.ok("GET", f"/projects/{bench.project_id}/fiducials")
    pairs = []
    for pair in stored["pairs"]:
        image, phantom = pair["image_point"], pair["phantom_point"]
        pairs.append(
            {
                "id": pair["id"],
                "label": pair["label"],
                "image_point": {
                    "frame": image["frame"],
                    "position_m": list(image["position_m"]),
                    "provenance": image["provenance"],
                    "source_volume_id": image["source_volume_id"],
                },
                "phantom_point": {
                    "frame": phantom["frame"],
                    "position_m": list(phantom["position_m"]),
                    "provenance": phantom["provenance"],
                },
            }
        )
    pairs[2]["image_point"]["position_m"][0] += 0.0005
    bench.service.ok(
        "PUT",
        f"/projects/{bench.project_id}/fiducials",
        json={"expected_revision": stored["collection_revision"], "pairs": pairs},
    )

    reasons = _refused(bench, expect_error, plan_id, start)
    assert _mentions(reasons, "registration", "fiducial")


def test_an_unreachable_target_fails_planning_with_the_planner_s_verdict(bench, live):
    # The phantom stays where the camera sees it. The pointer is asked to stand half a
    # metre off, on the side that faces away from the robot: the direction of the
    # workcell's own beyond-reach scenario. That puts the wrist outside the arm's reach.
    scenario = next(
        item
        for item in live.workcell_document()["scenarios"]
        if item["id"] == "target-beyond-reach"
    )
    request = {"approach_direction": scenario["approach_direction_phantom"], "standoff_m": 0.5}
    bench.project("unreachable")
    stream = bench.stream()
    start = bench.joints()
    navigation = bench.navigation(**request)

    job, plan_id = bench.plan_job(**request)

    # Navigation itself is valid: it is the planner that finds no motion.
    assert navigation["valid"] is True
    assert navigation["approach"]["standoff_m"] == 0.5
    tip = np.array(navigation["approach"]["pose"]["tcp_pose"]["matrix"])
    reach = live.workcell_document()["reach"]
    flange = tip[:3, 3] - tip[:3, 2] * 0.12
    assert float(np.linalg.norm(flange - np.array(reach["shoulder_position_m"]))) > (
        reach["max_wrist_distance_m"] + reach["wrist_to_flange_m"]
    )
    assert job["state"] == "FAILED"
    assert job["error"]["code"] == scenario["expected_code"] == "TARGET_UNREACHABLE"
    assert job["error"]["message"]
    # No plan was stored and nothing moved.
    assert bench.service.ok("GET", f"/projects/{bench.project_id}/robot/plans")["plans"] == []
    missing = bench.service.get(f"/projects/{bench.project_id}/robot/plans/{plan_id}")
    assert missing.status_code == 404
    assert float(np.abs(bench.joints() - start).max()) < 1e-6
    failed = stream.wait_for(lambda event: event.type == "robot.plan_failed", what="plan_failed")
    assert failed.payload["plan_id"] == plan_id
    assert failed.payload["error"]["code"] == "TARGET_UNREACHABLE"
