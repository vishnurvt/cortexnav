"""The module's controller against the real service, without Slicer.

One session is driven the way the panel drives it: connect, create a project, import the
generated phantom image, mark fiducials near their markers and let the service refine
them, register, store the navigation setup, track with the simulated camera, plan, stop
and report. The service is the process ``python -m mri_robot_service`` starts, with its
own job handlers. No robot stack runs here, so the robot is reported as not reachable and
planning is refused; that is the state these tests expect.

The scene is a recorder: it implements the calls the controller makes and keeps their
arguments. Positions are metres unless a name says otherwise.
"""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from MRIRobotWorkbenchLib import view_model as vm
from MRIRobotWorkbenchLib.clock import monotonic_ns
from MRIRobotWorkbenchLib.controller import Controller

FIT_IDS = ("F01", "F02", "F03", "F05", "F06", "F08", "F10")
EVALUATION_IDS = ("F07", "F11")
# Each click misses its marker by this much, along a different direction for every marker.
CLICK_OFFSETS_M = (
    (0.0011, -0.0006, 0.0004),
    (-0.0007, 0.0009, -0.0008),
    (0.0005, 0.0012, 0.0003),
)
# How far the simulated phantom is moved, x, y, z along base_link, in millimetres.
PHANTOM_SHIFT_MM = (12.5, -8.0, 4.0)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class RecordingScene:
    """Keeps what the controller asks the scene to show."""

    def __init__(self) -> None:
        self.points: list[Any] = []
        self.volumes: dict[str, tuple[int, ...]] = {}
        self.world_from_frame: dict[str, Any] = {}
        self.residuals: list[Any] = []
        self.display: dict[str, Any] | None = None
        self.T_image_from_base_m: Any = None
        self.frames: dict[str, Any] = {}
        self.approach: vm.ApproachGeometry | None = None
        self.cleared = 0
        self.framed: list[bool] = []

    def sync_points(self, targets: Any, fiducials: Any, selected_target_id: Any, held: Any) -> None:
        self.points = [*targets, *fiducials]

    def show_volume(self, volume: dict[str, Any], array_kji: Any) -> None:
        self.volumes[str(volume["id"])] = tuple(array_kji.shape)

    def set_world_from_frame(self, frame: str, T_world_from_frame_m: Any | None) -> None:
        self.world_from_frame[frame] = T_world_from_frame_m

    def show_residuals(self, segments_m: list[tuple[Any, Any, bool]]) -> None:
        self.residuals = list(segments_m)

    def show_display(self, document: dict[str, Any]) -> None:
        self.display = document

    def place_frames(self, T_image_from_base_m: Any | None, transforms: list[Any]) -> None:
        self.T_image_from_base_m = T_image_from_base_m
        self.frames = {item["child_frame"]: item for item in transforms}

    def show_approach(self, geometry: vm.ApproachGeometry | None) -> None:
        self.approach = geometry

    def frame_scene(self, *, asked: bool) -> bool:
        self.framed.append(asked)
        return True

    def last_redraw_s(self) -> float | None:
        return 0.0

    def clear(self) -> None:
        self.cleared += 1


class Session:
    """A controller with its recording scene and the loop a Qt timer would run."""

    def __init__(self, url: str) -> None:
        self.scene = RecordingScene()
        self.controller = Controller(url, scene=self.scene, health_interval_s=0.5)
        self.state = self.controller.state

    def pump(self, condition: Callable[[], Any], what: str, timeout_s: float = 30.0) -> Any:
        """Run the main-thread loop until ``condition`` holds."""
        deadline = time.monotonic() + timeout_s
        while True:
            self.controller.tick()
            value = condition()
            if value:
                return value
            if time.monotonic() >= deadline:
                reasons = [
                    (item["code"], item["message"])
                    for item in (self.state.navigation or {}).get("reasons", [])
                ]
                raise AssertionError(
                    f"timed out waiting for {what}; errors: {self.errors()}; navigation: {reasons}"
                )
            time.sleep(0.01)

    def settle(self, seconds: float = 0.3) -> None:
        """Run the loop for a while."""
        end = time.monotonic() + seconds
        self.pump(lambda: time.monotonic() >= end, "time to pass", seconds + 5.0)

    def idle(self) -> None:
        """Wait until no request of the user's actions is in flight."""
        self.pump(lambda: not self.state.busy, "requests to finish")
        self.settle(0.2)

    def job_done(self, kind: str, timeout_s: float = 120.0) -> dict[str, Any]:
        """Wait for the newest job of ``kind`` to end and return it."""

        def ended() -> Any:
            jobs = self.jobs(kind)
            done = [job for job in jobs if job.get("state") not in vm.ACTIVE_JOB_STATES]
            return done[-1] if jobs and len(done) == len(jobs) else None

        return self.pump(ended, f"the {kind} job", timeout_s)

    def jobs(self, kind: str) -> list[dict[str, Any]]:
        return [job for job in self.state.jobs.values() if job.get("kind") == kind]

    def errors(self) -> dict[str, dict[str, Any]]:
        """The errors the sections show, by section."""
        return {key: dataclasses.asdict(view) for key, view in self.state.errors.items()}

    def error(self, section: str) -> dict[str, Any] | None:
        return self.errors().get(section)


@pytest.fixture(scope="module")
def real_service(
    service_process: Any, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[Any, Path]]:
    """The service with its own job handlers, and a phantom image set under its data root."""
    running = service_process.RunningService(
        tmp_path_factory.mktemp("real_service"), test_handlers=False
    )
    observation = service_process.generate_phantom(running.data_root / "phantom_set")
    running.start()
    yield running, observation
    running.stop()


def _truth(observation: Path) -> dict[str, Any]:
    """The true positions of the generated set, for checking results only."""
    found: dict[str, Any] = json.loads(
        (observation.parent / "oracle" / "truth.json").read_text(encoding="utf-8")
    )
    return found


def choose_approach(session: Session) -> dict[str, Any]:
    """Enter a standoff and a direction, one the service accepts and one it refuses."""
    state, controller = session.state, session.controller
    seen: dict[str, Any] = {"default": vm.navigation_facts(state)}
    entered = vm.PlanOptions(standoff_m=0.081, direction=(0.48, 0.36, 0.8))
    controller.set_plan_options(entered)

    def taken() -> bool:
        facts = vm.navigation_facts(state)
        return facts is not None and facts.standoff_m == 0.081

    session.pump(taken, "navigation with the entered approach")
    session.settle(0.5)  # the scene follows a moment later
    seen["entered"] = vm.navigation_facts(state)
    seen["entered_geometry"] = session.scene.approach
    controller.set_plan_options(vm.PlanOptions(standoff_m=0.081, direction=(0.5, 0.5, 0.5)))
    session.pump(lambda: session.error("approach") is not None, "the refusal of the direction")
    session.settle(1.2)  # the refusal is met again at every read
    seen["refusal"] = session.error("approach")
    seen["refusal_log_lines"] = sum(
        1 for entry in state.log if entry.text == seen["refusal"]["message"]
    )
    session.settle(0.5)
    seen["refused_geometry"] = session.scene.approach
    seen["refused_plan"] = vm.controls(state, monotonic_ns())["plan"]
    controller.set_plan_options(vm.PlanOptions())
    session.pump(lambda: session.scene.approach is not None, "the default approach again")
    seen["refusal_after"] = session.error("approach")
    seen["default_again"] = vm.navigation_facts(state)
    session.pump(lambda: (state.navigation or {}).get("valid"), "valid navigation")
    return seen


@pytest.fixture(scope="module")
def workflow(real_service: tuple[Any, Path], tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Drive one whole session and keep what was seen at each step."""
    service, observation = real_service
    truth = _truth(observation)
    true_fiducials = truth["volumes"]["phantom_t1"]["fiducial_positions_m"]
    seen: dict[str, Any] = {"truth": truth, "service": service}
    session = Session(service.url)
    state, controller = session.state, session.controller
    controller.connect()
    session.pump(lambda: state.connected and state.routes is not None, "the connection")
    session.pump(lambda: state.capabilities is not None, "the capabilities")
    seen["import_offered"] = vm.availability(state, "volume_import")
    controller.load_phantom_design()
    session.pump(lambda: state.phantom_design is not None, "the phantom design")
    seen["design_choices"] = vm.design_choices(state)

    controller.create_project("Controller study")
    session.pump(lambda: state.project is not None, "the project")
    session.pump(lambda: state.stream_phase == "open", "the event stream")
    project_id = state.project_id
    seen["project_id"] = project_id
    seen["controls_before_import"] = vm.controls(state, monotonic_ns())

    controller.import_volume(str(observation / "images" / "phantom_t1.nii.gz"), "fixed")
    seen["import_job"] = session.job_done("volume_import")
    session.pump(lambda: state.shown_volume_ids, "the imported volume to be shown", 60.0)
    volume_id = state.shown_volume_ids[0]
    seen["volume_id"] = volume_id
    seen["volume_rows"] = vm.volume_rows(state)

    for index, fiducial_id in enumerate((*FIT_IDS, *EVALUATION_IDS)):
        offset = CLICK_OFFSETS_M[index % len(CLICK_OFFSETS_M)]
        click = [a + b for a, b in zip(true_fiducials[fiducial_id], offset, strict=True)]
        controller.add_fiducial(click, phantom_fiducial_id=fiducial_id, refine=True)
        session.pump(lambda wanted=index + 1: len(state.fiducials) == wanted, f"pair {fiducial_id}")
        session.idle()
    by_design = {pair["phantom_fiducial_id"]: pair for pair in state.fiducials}
    for fiducial_id in EVALUATION_IDS:
        controller.set_fiducial_use(by_design[fiducial_id]["id"], "evaluation")
        session.idle()
    seen["pairs"] = service.call("GET", f"/projects/{project_id}/fiducials")["pairs"]
    seen["fiducial_rows"] = vm.fiducial_rows(state)
    seen["status_before_registration"] = vm.registration_status(state, monotonic_ns())

    # The target is placed before registering: the service marks a registration as out of
    # date when the targets change afterwards (checked at the end of this session).
    true_target = truth["volumes"]["phantom_t1"]["target_positions_m"]["T03"]
    controller.add_target(true_target)
    session.pump(lambda: len(state.targets) == 1, "the target")
    session.idle()
    controller.select_target(state.targets[0]["id"])
    seen["target_id"] = state.targets[0]["id"]

    controller.register_points()
    seen["registration_job"] = session.job_done("point_registration")
    session.pump(lambda: state.point_registration is not None, "the registration view")
    session.idle()
    seen["registration_status"] = vm.registration_status(state, monotonic_ns())
    seen["independent_error"] = vm.independent_error_view(state)
    seen["comparison_rows"] = vm.comparison_rows(state)
    seen["residuals"] = list(session.scene.residuals)

    session.pump(lambda: state.setup is not None, "the navigation setup to be read")
    seen["setup_before"] = dict(state.setup)
    seen["track_controls_before"] = vm.controls(state, monotonic_ns())
    controller.install_default_setup()
    session.pump(lambda: (state.setup or {}).get("usable"), "the navigation setup")
    controller.camera_wanted = True
    controller.start_tracking("synthetic")
    session.pump(
        lambda: vm.tracking_status(state, monotonic_ns()).level == vm.LEVEL_VALID, "tracking"
    )
    session.pump(lambda: (state.navigation or {}).get("valid"), "valid navigation")
    session.pump(lambda: session.scene.display is not None, "the workcell geometry", 60.0)
    session.pump(lambda: session.scene.approach is not None, "the approach geometry")
    session.pump(lambda: state.camera is not None, "a camera image")
    session.pump(lambda: session.scene.T_image_from_base_m is not None, "the placed frames")
    seen["navigation"] = state.navigation
    seen["chain_rows"] = vm.chain_rows(state.navigation)
    seen["T_image_from_base_m"] = np.array(session.scene.T_image_from_base_m)
    seen["frames"] = dict(session.scene.frames)
    seen["display"] = session.scene.display
    seen["approach"] = session.scene.approach
    seen["camera"] = state.camera
    seen["tracking_readouts"] = vm.tracking_readouts(state, monotonic_ns())
    seen["navigation_facts"] = vm.navigation_facts(state)
    seen["framed_on_first_navigation"] = list(session.scene.framed)
    controller.frame_scene()
    seen["framed_on_request"] = list(session.scene.framed)
    seen["approach_choices"] = choose_approach(session)

    def tracked() -> bool:
        # Status and permissions of one moment: on a busy machine a frame can be late.
        now_ns = monotonic_ns()
        seen["statuses_tracking"] = vm.status_strip(state, now_ns)
        seen["controls_tracking"] = vm.controls(state, now_ns)
        return vm.tracking_status(state, now_ns).level == vm.LEVEL_VALID

    session.pump(tracked, "current tracking after the choices")

    # The simulated camera: hide the markers, show them again, move the phantom.
    controller.cover_markers(True)
    session.pump(lambda: vm.markers_covered(state), "the markers to be covered")
    session.pump(
        lambda: vm.tracking_status(state, monotonic_ns()).level != vm.LEVEL_VALID,
        "tracking to lose the covered markers",
    )
    session.settle(1.0)
    seen["tracking_covered"] = vm.tracking_status(state, monotonic_ns())
    seen["covered"] = vm.markers_covered(state)
    session.pump(lambda: not (state.navigation or {}).get("valid", True), "navigation to notice")
    seen["chain_covered"] = vm.chain_rows(state.navigation)
    seen["T_image_from_base_covered"] = session.scene.T_image_from_base_m
    controller.cover_markers(False)
    session.pump(
        lambda: vm.tracking_status(state, monotonic_ns()).level == vm.LEVEL_VALID,
        "tracking to recover",
    )
    session.pump(lambda: (state.navigation or {}).get("valid"), "valid navigation again")
    before_move = np.array(session.scene.frames["phantom"]["matrix"])
    controller.move_phantom(PHANTOM_SHIFT_MM, duration_s=0.5)

    def moved() -> bool:
        now = np.array(session.scene.frames["phantom"]["matrix"])
        return bool(np.linalg.norm(now[:3, 3] - before_move[:3, 3]) > 0.014)

    session.pump(moved, "the phantom to move")
    session.settle(1.5)
    session.pump(lambda: (state.navigation or {}).get("valid"), "valid navigation after the move")
    seen["phantom_before_move"] = before_move
    seen["phantom_after_move"] = np.array(session.scene.frames["phantom"]["matrix"])
    seen["T_image_from_base_after_move"] = np.array(session.scene.T_image_from_base_m)

    controller.plan_approach()
    session.pump(
        lambda: session.error("plan") is not None or session.jobs("robot_plan"),
        "an answer to the plan request",
    )
    if session.error("plan") is None:
        session.job_done("robot_plan")
        session.idle()
    seen["plan_error"] = session.error("plan")
    seen["plan_jobs"] = session.jobs("robot_plan")
    seen["plan_status"] = vm.plan_status(state, monotonic_ns())
    controller.stop_robot()
    session.pump(lambda: session.error("execute") is not None, "the stop request to be refused")
    seen["stop_error"] = session.error("execute")
    seen["robot_status"] = vm.robot_status(state, monotonic_ns())

    controller.stop_tracking()
    session.pump(lambda: state.tracking is not None and not state.tracking.running, "the stop")
    session.pump(lambda: session.scene.T_image_from_base_m is None, "the alignment to end")
    seen["tracking_after_stop"] = vm.tracking_status(state, monotonic_ns())
    seen["camera_after_stop"] = state.camera
    seen["T_image_from_base_after_stop"] = session.scene.T_image_from_base_m

    controller.generate_report()
    seen["report_job"] = session.job_done("report")
    session.pump(lambda: state.manifest.get("reports"), "the report")
    session.idle()
    seen["report_rows"] = vm.report_rows(state)
    exported = tmp_path_factory.mktemp("export") / "report.html"
    report = seen["report_rows"][0]
    seen["report"] = service.call("GET", f"/projects/{project_id}/reports/{report.report_id}")
    controller.export_artifact(report.export_artifact_id, str(exported))
    session.pump(exported.exists, "the exported report")
    seen["exported"] = exported
    controller.load_job_log(seen["import_job"]["id"])
    session.pump(lambda: state.job_log is not None, "the job log")
    seen["job_log"] = state.job_log
    seen["errors_at_end"] = session.errors()

    other_target = truth["volumes"]["phantom_t1"]["target_positions_m"]["T07"]
    controller.add_target(other_target)
    session.pump(lambda: len(state.targets) == 2, "the second target")
    session.idle()
    session.settle(2.5)  # long enough for the navigation state to be read again
    seen["registration_after_target_change"] = vm.registration_status(state, monotonic_ns())
    excluded = next(pair["id"] for pair in state.fiducials if vm.fiducial_use(pair) == vm.USE_FIT)
    controller.set_fiducial_use(excluded, vm.USE_EXCLUDED)
    session.pump(
        lambda: vm.registration_status(state, monotonic_ns()).level == vm.LEVEL_STALE,
        "the registration to be marked as out of date",
    )
    seen["registration_after_fiducial_change"] = vm.registration_status(state, monotonic_ns())
    session.idle()
    seen["shutdown"] = controller.shutdown()
    return seen


def test_the_real_service_offers_the_imaging_work(workflow: Any) -> None:
    assert workflow["import_offered"].offered is True
    choices = workflow["design_choices"]
    assert [choice.fiducial_id for choice in choices][:3] == ["F01", "F02", "F03"]
    assert len(choices) == 12


def test_an_imported_volume_is_shown_with_its_voxels_in_slicer_order(workflow: Any) -> None:
    job = workflow["import_job"]
    assert job["state"] == "SUCCEEDED"
    rows = workflow["volume_rows"]
    assert [row.volume_id for row in rows] == [workflow["volume_id"]]
    volume = workflow["service"].call(
        "GET", f"/projects/{workflow['project_id']}/volumes/{workflow['volume_id']}"
    )["volume"]
    assert volume["frame"] == "image_reference"
    # (i, j, k) = (108, 116, 88) in the service is (k, j, i) for a Slicer array.
    assert tuple(volume["shape_ijk"]) == (108, 116, 88)


def test_clicks_near_markers_are_refined_to_the_marker_centres(workflow: Any) -> None:
    truth = workflow["truth"]["volumes"]["phantom_t1"]["fiducial_positions_m"]
    pairs = {pair["phantom_fiducial_id"]: pair for pair in workflow["pairs"]}
    assert set(pairs) == {*FIT_IDS, *EVALUATION_IDS}
    for fiducial_id, pair in pairs.items():
        stored = np.array(pair["image_point"]["position_m"])
        miss_m = float(np.linalg.norm(stored - np.array(truth[fiducial_id])))
        # The clicks missed by 1.3 to 1.5 mm; the refined points are within 0.3 mm.
        assert miss_m < 0.0003, (fiducial_id, miss_m)
        assert pair["image_point"]["frame"] == "image_reference"
        assert pair["evaluation_only"] is (fiducial_id in EVALUATION_IDS)
    uses = {row.label: row.use for row in workflow["fiducial_rows"]}
    assert sorted(uses.values()).count("evaluation") == len(EVALUATION_IDS)
    assert workflow["status_before_registration"].word == "not registered"


def test_registration_results_reach_the_status_the_table_and_the_scene(workflow: Any) -> None:
    assert workflow["registration_job"]["state"] == "SUCCEEDED"
    status = workflow["registration_status"]
    assert (status.level, status.word) == (vm.LEVEL_VALID, "valid")
    independent = workflow["independent_error"]
    assert independent is not None
    assert independent.count == len(EVALUATION_IDS)
    rows = workflow["comparison_rows"]
    assert len(rows) == 1
    assert rows[0].detail == f"{len(FIT_IDS)} pairs, 0 outliers"
    assert 0.0 < float(rows[0].fre_mm) < 0.5
    assert 0.0 < float(rows[0].independent_rms_mm) < 0.5
    # One residual segment per fitted pair, each shorter than half a millimetre, all inliers.
    residuals = workflow["residuals"]
    assert len(residuals) == len(FIT_IDS)
    for start, end, inlier in residuals:
        assert inlier is True
        assert 0.0 < np.linalg.norm(np.array(start) - np.array(end)) < 0.0005


def test_tracking_fills_the_frame_chain_and_places_the_workcell_in_the_image(
    workflow: Any,
) -> None:
    rows = workflow["chain_rows"]
    assert [row.name for row in rows][:4] == [
        "T_base_link_from_camera",
        "T_camera_from_marker_board",
        "T_marker_board_from_phantom",
        "T_phantom_from_image_reference",
    ]
    assert all(row.level == vm.LEVEL_VALID for row in rows)
    assert rows[1].source == "tracking"
    assert rows[1].age != "\u2014"
    # base_link is placed in the image so that the tracked phantom lands where the phantom
    # really is in the image: compare with the true pose, which the module never saw.
    T_image_from_base = workflow["T_image_from_base_m"]
    T_base_from_phantom = np.array(workflow["frames"]["phantom"]["matrix"])
    T_image_from_phantom = T_image_from_base @ T_base_from_phantom
    true = np.array(workflow["truth"]["transforms"]["T_image_reference_from_phantom"]["matrix"])
    corner = np.array([0.06, -0.07, 0.07, 1.0])
    assert np.linalg.norm((T_image_from_phantom @ corner - true @ corner)[:3]) < 0.0005
    assert np.allclose(T_image_from_phantom[:3, :3], true[:3, :3], atol=5e-3)
    roles = {item["role"] for item in workflow["display"]["objects"]}
    assert {"phantom_surface", "marker_plate", "camera", "table", "pointer_tool"} <= roles


def test_the_approach_points_from_the_standoff_pose_to_the_target(workflow: Any) -> None:
    approach = workflow["approach"]
    navigation = workflow["navigation"]
    target_base = np.array(navigation["target"]["base_link"]["position_m"])
    assert np.allclose(approach.ray_end_m, target_base, atol=1e-9)
    standoff = np.array(approach.standoff_m)
    surface = np.array(approach.surface_m)
    # Standoff, surface point and target lie on one line, in that order.
    to_target = (target_base - standoff) / np.linalg.norm(target_base - standoff)
    to_surface = (surface - standoff) / np.linalg.norm(surface - standoff)
    assert np.allclose(to_target, to_surface, atol=1e-6)
    assert np.linalg.norm(surface - standoff) < np.linalg.norm(target_base - standoff)
    facts = workflow["navigation_facts"]
    assert facts.valid is True
    shown = tuple(text.strip() for text in facts.target_base_mm)
    assert shown == tuple(f"{value * 1000:.2f}" for value in target_base)


def test_the_camera_image_arrives_with_its_marker_outlines(workflow: Any) -> None:
    camera = workflow["camera"]
    assert camera["png"].startswith(PNG_SIGNATURE)
    assert len(camera["markers"]["markers"]) >= 4
    assert all(len(marker["corners_px"]) == 4 for marker in camera["markers"]["markers"])
    readouts = {name: (value, unit) for name, value, unit in workflow["tracking_readouts"]}
    assert readouts["Reprojection error"][1] == "px"
    assert float(readouts["Frame age"][0]) < 250.0
    assert int(readouts["Markers seen"][0]) >= 4
    words = {status.key: status.word for status in workflow["statuses_tracking"]}
    assert words["tracking"] == "current"
    assert words["registration"] == "valid"
    assert words["robot"] == "not connected"


def test_setup_and_tracking_controls_say_what_is_missing(workflow: Any) -> None:
    assert workflow["setup_before"]["installed"] is False
    before = workflow["track_controls_before"]
    assert before["install_setup"].allowed
    # Starting needs no stored setup: the service stores the defaults when tracking starts.
    assert before["start_tracking"].allowed
    assert before["simulate"].reason == "Start tracking with the simulated camera first."
    assert before["stop_tracking"].reason == "Tracking is not running."
    running = workflow["controls_tracking"]
    assert running["start_tracking"].reason == "Tracking is already running."
    assert running["stop_tracking"].allowed
    assert running["simulate"].allowed
    assert running["execute"].allowed is False
    assert running["execute"].reason.startswith("No motion plan yet.")


def test_without_a_robot_stack_planning_and_stopping_are_refused_with_the_reason(
    workflow: Any,
) -> None:
    refusal = workflow["plan_error"]
    if refusal is None:
        job = workflow["plan_jobs"][-1]
        assert job["state"] == "FAILED"
        refusal = job["error"]
    assert refusal["code"] in ("BRIDGE_UNAVAILABLE", "ROBOT_NOT_READY")
    assert refusal["action"]
    assert workflow["plan_status"].level != vm.LEVEL_VALID
    assert workflow["stop_error"]["code"] == "BRIDGE_UNAVAILABLE"
    robot = workflow["robot_status"]
    assert (robot.level, robot.word) == (vm.LEVEL_UNAVAILABLE, "not connected")
    assert "does not accept connections" in robot.detail


def test_stopping_tracking_ends_the_alignment_and_the_camera_image(workflow: Any) -> None:
    status = workflow["tracking_after_stop"]
    assert (status.level, status.word) == (vm.LEVEL_UNAVAILABLE, "stopped")
    assert workflow["camera_after_stop"] is None
    assert workflow["T_image_from_base_after_stop"] is None


def test_a_report_is_rendered_listed_and_exported(workflow: Any) -> None:
    assert workflow["report_job"]["state"] == "SUCCEEDED"
    rows = workflow["report_rows"]
    assert len(rows) == 1
    exported = workflow["exported"].read_text(encoding="utf-8")
    assert "<html" in exported.lower()
    stored = Path(workflow["report"]["artifacts"]["html"]["path"])
    assert exported == stored.read_text(encoding="utf-8")


def test_the_job_log_is_read_and_the_session_ends_cleanly(workflow: Any) -> None:
    log = workflow["job_log"]
    assert log["job_id"] == workflow["import_job"]["id"]
    assert log["exists"] is True
    assert set(workflow["errors_at_end"]) <= {"plan", "execute"}
    assert workflow["shutdown"] == {"stream_ended": True, "workers_ended": True}


def test_a_later_target_keeps_the_registration_and_a_changed_fiducial_does_not(
    workflow: Any,
) -> None:
    # The fitted transform does not depend on the targets, so a new target leaves it valid.
    kept = workflow["registration_after_target_change"]
    assert (kept.level, kept.word) == (vm.LEVEL_VALID, "valid")
    marked = workflow["registration_after_fiducial_change"]
    assert (marked.level, marked.word) == (vm.LEVEL_STALE, "no longer valid")
    assert "fiducials" in marked.detail
    assert marked.detail.endswith("Register the fiducials again.")


def test_covered_markers_break_the_chain_and_uncovering_restores_it(workflow: Any) -> None:
    status = workflow["tracking_covered"]
    assert status.level in (vm.LEVEL_STALE, vm.LEVEL_FAILED)
    assert workflow["covered"] is True
    tracking_row = workflow["chain_covered"][1]
    assert tracking_row.name == "T_camera_from_marker_board"
    assert tracking_row.level != vm.LEVEL_VALID
    assert tracking_row.reason
    assert workflow["T_image_from_base_covered"] is None


def test_a_moved_phantom_moves_in_the_robot_frame_and_stays_put_in_the_image(
    workflow: Any,
) -> None:
    before, after = workflow["phantom_before_move"], workflow["phantom_after_move"]
    shift_mm = (after[:3, 3] - before[:3, 3]) * 1000.0
    assert np.allclose(shift_mm, PHANTOM_SHIFT_MM, atol=0.3)
    # The image is fixed to the phantom: in the image the phantom is where it was.
    T_image_from_phantom = workflow["T_image_from_base_after_move"] @ after
    true = np.array(workflow["truth"]["transforms"]["T_image_reference_from_phantom"]["matrix"])
    corner = np.array([0.06, -0.07, 0.07, 1.0])
    assert np.linalg.norm((T_image_from_phantom @ corner - true @ corner)[:3]) < 0.0005


def test_the_camera_is_pointed_once_per_step_and_again_on_request(workflow: Any) -> None:
    framed = workflow["framed_on_first_navigation"]
    # The workcell, its place in the image and the approach become known in at most three
    # steps; tracking then runs on for many frames without another call.
    assert 1 <= len(framed) <= 3
    assert not any(framed)
    assert workflow["framed_on_request"] == [*framed, True]


def test_an_entered_approach_is_taken_over_or_refused_in_place(workflow: Any) -> None:
    seen = workflow["approach_choices"]
    assert seen["default"].standoff_m == 0.05
    entered = seen["entered"]
    assert entered.standoff_m == 0.081
    assert entered.direction_phantom == pytest.approx((0.48, 0.36, 0.8))
    assert entered.direction == "as entered"
    geometry = seen["entered_geometry"]
    gap = np.linalg.norm(np.subtract(geometry.standoff_m, geometry.surface_m))
    assert gap == pytest.approx(0.081, abs=1e-9)
    assert "unit" in seen["refusal"]["message"]
    assert seen["refusal"]["action"]
    assert seen["refusal_log_lines"] == 1
    assert seen["refused_geometry"] is None
    assert not seen["refused_plan"].allowed
    assert seen["refusal_after"] is None
    assert seen["default_again"].direction_phantom == pytest.approx(
        seen["default"].direction_phantom, abs=1e-6
    )
