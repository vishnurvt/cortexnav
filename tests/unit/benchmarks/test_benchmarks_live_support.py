"""What the suites on real processes compute themselves, checked without any process."""

from __future__ import annotations

import http.server
import json
import threading
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from benchmarks import metrics
from benchmarks.live.events import EventReader
from benchmarks.live.kinematics import PointerChain, endpoint_error, ray_distance
from benchmarks.live.project import (
    MotionEndedError,
    altered_tracking_manifest,
    altered_workcell,
    attempt,
    nominal_pose,
    placed,
)
from benchmarks.manifest import LoadedManifest, Placement
from benchmarks.suites.robot import FAR_OBSTACLE, unmet

from mri_robot_cli.demo.kinematics import UrdfChain
from mri_robot_core.clock import monotonic_ns
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.reporting import RobotRow
from mri_robot_core.workcell import load_workcell
from mri_robot_tracking.manifest import load_tracking_manifest

URDF = """<robot name="arm">
  <link name="base_link"/><link name="a"/><link name="b"/><link name="c"/><link name="tip"/>
  <joint name="fixed_mount" type="fixed">
    <parent link="base_link"/><child link="a"/>
    <origin xyz="0.11 -0.23 0.37" rpy="0.3 -0.5 0.9"/>
  </joint>
  <joint name="turn_1" type="revolute">
    <parent link="a"/><child link="b"/>
    <origin xyz="0.02 0.05 0.31" rpy="-0.4 0.2 0.1"/><axis xyz="0 0 1"/>
    <limit lower="-3" upper="3" effort="1" velocity="1"/>
  </joint>
  <joint name="turn_2" type="continuous">
    <parent link="b"/><child link="c"/>
    <origin xyz="0.4 0 -0.03" rpy="1.2 0 -0.7"/><axis xyz="0 1 0"/>
  </joint>
  <joint name="pointer" type="fixed">
    <parent link="c"/><child link="tip"/><origin xyz="0 0.01 0.12"/>
  </joint>
</robot>"""


# --------------------------------------------------------------------------------------
# Forward kinematics
# --------------------------------------------------------------------------------------


def test_the_pointer_chain_agrees_with_the_products_own_kinematics() -> None:
    ours, theirs = (
        PointerChain(URDF, "base_link", "tip"),
        UrdfChain(URDF, "base_link", "tip"),
    )
    assert ours.joint_names == ("turn_1", "turn_2")

    for angles in ((0.0, 0.0), (0.7, -1.9), (-2.4, 0.33)):
        joints = dict(zip(ours.joint_names, angles, strict=True))
        assert ours.tip(joints) == pytest.approx(theirs.tip_pose(joints), abs=1e-12)


def test_a_turn_about_z_moves_a_point_as_worked_out_by_hand() -> None:
    urdf = """<robot name="r"><link name="base_link"/><link name="tip"/><link name="m"/>
      <joint name="j" type="revolute"><parent link="base_link"/><child link="m"/>
        <origin xyz="1 0 0"/><axis xyz="0 0 1"/></joint>
      <joint name="f" type="fixed"><parent link="m"/><child link="tip"/>
        <origin xyz="0.5 0 0"/></joint></robot>"""

    tip = PointerChain(urdf, "base_link", "tip").tip({"j": np.pi / 2})

    assert tip[:3, 3] == pytest.approx([1.0, 0.5, 0.0], abs=1e-12)


def test_a_chain_that_cannot_be_computed_is_refused() -> None:
    with pytest.raises(ValueError, match="no chain from tip to a"):
        PointerChain(URDF, "tip", "a")
    with pytest.raises(ValueError, match="prismatic"):
        PointerChain(URDF.replace('"continuous"', '"prismatic"'), "base_link", "tip")


def test_endpoint_error_and_ray_distance() -> None:
    commanded = metrics.rigid(metrics.axis_angle_matrix((1.0, 2.0, 0.5), 0.8), (0.4, -0.1, 0.3))
    turn = metrics.rigid(metrics.axis_angle_matrix((0.0, 1.0, 0.0), 0.02), (0.003, 0.0, 0.004))

    distance, angle = endpoint_error(commanded @ turn, commanded)

    assert distance == pytest.approx(0.005, abs=1e-12)
    assert angle == pytest.approx(0.02, abs=1e-9)

    tip, axis = commanded[:3, 3], commanded[:3, 2]
    beside = commanded[:3, 0]
    assert ray_distance(commanded, tip + 0.2 * axis) == pytest.approx(0.0, abs=1e-12)
    assert ray_distance(commanded, tip + 0.2 * axis + 0.007 * beside) == pytest.approx(0.007)
    # A pointer that faces away from the target is as far from it as the tip is.
    assert ray_distance(commanded, tip - 0.2 * axis) == pytest.approx(0.2)


def test_a_declared_placement_shifts_in_the_base_and_turns_about_the_phantoms_own_axis() -> None:
    pose = placed(Placement(translation_m=(0.018, -0.027, 0.0), yaw_rad=0.31))

    assert pose[:3, 3] - nominal_pose()[:3, 3] == pytest.approx([0.018, -0.027, 0.0])
    assert metrics.rotation_difference(pose, nominal_pose()) == pytest.approx(0.31, abs=1e-9)
    assert pose[:3, 2] == pytest.approx(nominal_pose()[:3, 2])


# --------------------------------------------------------------------------------------
# Attempts
# --------------------------------------------------------------------------------------


def failing(*codes: ErrorCode):
    """A call that ends with the given errors in turn and then succeeds."""
    left = list(codes)

    def run() -> str:
        if left:
            raise CortexNavError(left.pop(0), "it did not work", "tracking")
        return "done"

    return run


def test_only_old_tracking_data_is_tried_again_and_every_attempt_is_reported() -> None:
    waits: list[None] = []

    tried = attempt(
        failing(ErrorCode.TRACKING_STALE, ErrorCode.TRACKING_UNAVAILABLE),
        limit=3,
        between=lambda: waits.append(None),
    )

    assert (tried.result, tried.error, tried.attempts, len(waits)) == ("done", None, 3, 2)
    assert "TRACKING_STALE" in tried.note()
    assert "TRACKING_UNAVAILABLE" in tried.note()


@pytest.mark.parametrize(
    ("codes", "expected", "attempts"),
    [
        ((ErrorCode.TARGET_UNREACHABLE,), "", 1),
        ((ErrorCode.TRACKING_STALE,) * 5, "", 3),
        ((ErrorCode.TRACKING_STALE,), "TRACKING_STALE", 1),
    ],
)
def test_other_errors_the_expected_one_and_the_limit_end_the_attempts(
    codes: tuple[ErrorCode, ...], expected: str, attempts: int
) -> None:
    tried = attempt(failing(*codes), limit=3, between=lambda: None, expected=expected)

    assert tried.result is None
    assert tried.error is not None
    assert tried.error.code is codes[0]
    assert tried.attempts == attempts


def test_a_motion_that_ended_early_carries_the_reason_of_its_stop() -> None:
    reason = {"code": "TRACKING_STALE", "message": "The pose is 0.31 s old.", "affected": "x"}
    view = {
        "plan": {"id": "p", "state": "STOPPED"},
        "execution": {"stop": {"cause": {"kind": "tracking_lost", "reason": reason}}},
    }

    assert MotionEndedError(view).code is ErrorCode.TRACKING_STALE
    aborted = MotionEndedError({"plan": {"id": "p", "state": "ABORTED"}, "execution": None})
    assert aborted.code is ErrorCode.INVALID_STATE
    assert "ABORTED" in aborted.message


# --------------------------------------------------------------------------------------
# Altered inputs
# --------------------------------------------------------------------------------------


def test_an_altered_workcell_is_valid_and_keeps_the_policy(tmp_path: Path) -> None:
    default = load_workcell()

    altered = load_workcell(altered_workcell(tmp_path / "workcell.json", FAR_OBSTACLE))

    assert len(altered.obstacles) == len(default.obstacles) + 1
    own = {"id", "obstacles"}
    assert altered.model_dump(exclude=own) == default.model_dump(exclude=own)


def test_an_altered_calibration_loads_only_with_a_new_checksum(tmp_path: Path) -> None:
    def longer(calibration: dict) -> None:
        calibration["board"]["marker_length_m"] += 0.003

    good = altered_tracking_manifest(tmp_path / "good.json", longer, refresh_checksum=True)
    bad = altered_tracking_manifest(tmp_path / "bad.json", longer, refresh_checksum=False)

    assert load_tracking_manifest(good).calibration.board.marker_length_m == pytest.approx(0.033)
    with pytest.raises(CortexNavError) as raised:
        load_tracking_manifest(bad)
    assert raised.value.code is ErrorCode.CALIBRATION_INVALID


# --------------------------------------------------------------------------------------
# Rows that are not as declared
# --------------------------------------------------------------------------------------


def row(**values: object) -> RobotRow:
    given = {
        "scenario_id": "s",
        "category": "invalid",
        "expected_outcome": "refused",
        "expected_error_code": "INVALID_INPUT",
        "observed_outcome": "refused",
        "error_code": "INVALID_INPUT",
        "joint_change_rad": 0.0,
        "motions_started": 0,
    }
    return RobotRow(**(given | values))


@pytest.mark.parametrize(
    ("change", "words"),
    [
        ({"observed_outcome": "planned", "error_code": ""}, "observed planned"),
        ({"error_code": "INTERNAL"}, "observed INTERNAL"),
        ({"joint_change_rad": 0.01}, "had to stand still"),
        ({"motions_started": 1}, "1 motions were started"),
    ],
)
def test_every_way_to_miss_a_declared_outcome_is_named(change: dict, words: str) -> None:
    assert unmet([row()]) == ()
    (line,) = unmet([row(**change)])
    assert words in line


def test_the_declared_robot_scenarios_have_known_error_codes(
    loaded: LoadedManifest,
) -> None:
    robot = loaded.manifest.robot

    assert (len(robot.reachable), len(robot.refused)) == (5, 6)
    assert {case.change for case in robot.invalidation} == {
        "target",
        "registration",
        "calibration",
        "scene",
        "phantom_pose",
        "tracking_timeout",
    }
    for case in (*robot.refused, *robot.invalidation):
        assert ErrorCode(case.expected_code)


# --------------------------------------------------------------------------------------
# The event stream
# --------------------------------------------------------------------------------------


@pytest.fixture
def stream() -> Iterator[str]:
    """An HTTP server that sends one stored and one live event and ends the stream."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            assert self.headers["Last-Event-ID"] == "4"
            for number, emitted in ((5, ""), (6, f"emitted-ns: {monotonic_ns()}\n")):
                data = json.dumps({"job_id": "job_1", "payload": {"number": number}})
                self.wfile.write(
                    f": note\nid: {number}\nevent: job.progress\n{emitted}data: {data}\n\n".encode()
                )

        def log_message(self, *_arguments: object) -> None:
            """The test does not need the access log."""

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    thread.join()
    server.server_close()


def test_the_event_reader_times_live_events_and_not_stored_ones(stream: str) -> None:
    with EventReader(stream, "prj_1", after=4) as reader:
        live = reader.wait_for(lambda event: event.sequence == 6, what="event 6", timeout_s=10)
        with pytest.raises(CortexNavError, match="did not deliver event 7"):
            reader.wait_for(lambda event: event.sequence == 7, what="event 7", timeout_s=5)

    stored = reader.events[0]
    assert (stored.sequence, stored.latency_s, stored.payload) == (5, None, {"number": 5})
    assert live.job_id == "job_1"
    assert live.latency_s is not None
    assert 0.0 <= live.latency_s < 5.0
