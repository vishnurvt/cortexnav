"""Does the user's part of the demonstration in Slicer, with the module's own controls.

``scripts/slicer_demo.sh`` starts Slicer with this file. It looks for requests in the
directory ``CORTEXNAV_DEMO_EXCHANGE``, presses the buttons and fills the fields of the
CortexNav module, waits for what the module then shows, and answers. It never calls the
service. On a private screen (``CORTEXNAV_DEMO_WINDOW`` holds a size) buttons and images
are clicked with the X server's mouse; on a user's own display the same clicks are given to
the widgets, so that the user's pointer is left alone.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import traceback
from pathlib import Path

import qt

import slicer

EXCHANGE = Path(os.environ["CORTEXNAV_DEMO_EXCHANGE"])
SIZE = os.environ.get("CORTEXNAV_DEMO_WINDOW", "")
MODULE = "MRIRobotWorkbench"
PANEL_WIDTH = 430
PAUSE_S = 0.35
CONTROL_WAIT_S = 20.0


class RefusedError(Exception):
    """An action that could not be done, with the structured reason."""

    def __init__(self, message, code="INVALID_STATE", affected="slicer", action=""):
        super().__init__(message)
        self.document = {
            "code": code,
            "message": message,
            "affected": affected or "slicer",
            "action": action,
        }


# Waiting and clicking -------------------------------------------------------------------------


def pause(seconds):
    """Let the application run for a while."""
    loop = qt.QEventLoop()
    qt.QTimer.singleShot(max(1, round(seconds * 1000)), loop.quit)
    loop.exec_()


def wait(condition, what, timeout_s=CONTROL_WAIT_S):
    """Let the application run until ``condition()`` is true, and return its value."""
    end = time.monotonic() + timeout_s
    while True:
        found = condition()
        if found:
            return found
        if time.monotonic() >= end:
            raise RefusedError(f"Waited {timeout_s:g} s in the Slicer window for {what}.")
        pause(0.02)


def mouse(position, *more):
    """Move the pointer of the private screen, and click when asked."""
    timing.skip = True
    subprocess.run(
        ["xdotool", "mousemove", str(position.x()), str(position.y()), *more],
        check=True,
        env=slicer.util.startupEnvironment(),
    )


def press(button, what):
    """Click a button of the panel as soon as it may be used."""
    widget.scroll.ensureWidgetVisible(button)
    pause(PAUSE_S)
    end = time.monotonic() + CONTROL_WAIT_S
    while not button.enabled:
        if time.monotonic() >= end:
            stale = widget.strip.cells["tracking"].word in ("stale", "waiting")
            raise RefusedError(
                f"'{what}' cannot be used: {button.property('reason')}",
                "TRACKING_STALE" if stale else "INVALID_STATE",
            )
        pause(0.02)
    if not SIZE:
        button.animateClick(120)
        pause(0.2)
        return
    pressed = []
    button.connect("clicked()", lambda: pressed.append(True))
    for _ in range(4):
        mouse(resting_place(button), "click", "1")
        end = time.monotonic() + 3.0
        while not pressed and time.monotonic() < end:
            pause(0.02)
        if pressed:
            return
    raise RefusedError(f"The button '{what}' did not take the click.")


def resting_place(button):
    """Point at the middle of a button and return the place once the panel stopped moving."""
    before = None
    for _ in range(40):
        widget.scroll.ensureWidgetVisible(button)
        pause(0.12)
        middle = button.mapToGlobal(qt.QPoint(button.width // 2, button.height // 2))
        place = (middle.x(), middle.y())
        if place == before:
            break
        mouse(middle)
        before = place
    return middle


def choose(combo, key):
    """Choose the item of a combo box that carries ``key``."""
    for index in range(combo.count):
        if combo.itemData(index) == key:
            combo.setCurrentIndex(index)
            combo.activated(index)
            return
    raise RefusedError(f"The choice {key!r} is not offered.")


def select_row(table, key):
    """Select the row of a table that carries ``key``, once the panel shows it."""

    def shown():
        keys = [table.item(row, 0).data(qt.Qt.UserRole) for row in range(table.rowCount)]
        return key in keys and [keys.index(key)]

    table.selectRow(wait(shown, f"the row of {key}")[0])


def expand(*titles):
    """Open these sections of the panel and close the others."""
    for title, section in widget.sections.items():
        section.button.collapsed = title not in titles
    pause(PAUSE_S)


def layout(name):
    """Choose how the views are arranged."""
    node = slicer.vtkMRMLLayoutNode
    wanted = {
        "marking": node.SlicerLayoutFourUpView,
        "scene": node.SlicerLayoutConventionalWidescreenView,
    }
    slicer.app.layoutManager().setLayout(wanted[name])
    pause(PAUSE_S)


def click_image(volume_id, position_m):
    """Bring a point of an image to the middle of the axial view and click on it there."""
    frame = state.manifest["volumes"][volume_id]["frame"]
    world_mm = adapter._to_world_mm(frame, position_m)
    view_widget = slicer.app.layoutManager().sliceWidget("Red")
    node = view_widget.mrmlSliceNode()
    node.JumpSliceByCentering(*[float(value) for value in world_mm])
    pause(0.15)
    view = view_widget.sliceView()
    view.forceRender()
    to_view = node.GetXYToRAS()
    inverse = type(to_view)()
    inverse.DeepCopy(to_view)
    inverse.Invert()
    x, y = (round(value) for value in inverse.MultiplyPoint((*world_mm, 1.0))[:2])
    if SIZE:
        corner = view.mapToGlobal(qt.QPoint(x, view.height - 1 - y))
        mouse(qt.QPoint(corner.x() - 12, corner.y() - 12))
        pause(0.12)
        mouse(corner, "click", "1")
        return
    interactor = view.interactor()
    for name in ("MouseMoveEvent", "LeftButtonPressEvent", "LeftButtonReleaseEvent"):
        interactor.SetEventInformation(x, y)
        interactor.InvokeEvent(name)
        pause(0.05)


# Measuring how the interface keeps up -----------------------------------------------------------


class Timing:
    """Delay from the service's event to the panel, and how long the interface was blocked.

    Times are readings of the raw monotonic clock, which the service stamps its events with.
    A timer of 10 ms runs all the time; what one of its intervals is longer than that, the
    interface thread was busy. Intervals in which this driver itself called a program are
    left out.
    """

    PHASES = ("image_registration", "tracking_live")

    def __init__(self):
        self.delays_ns = {"event_to_panel": [], "other_event_to_panel": []}
        self.waiting = []
        self.blocked_ns = {phase: [] for phase in self.PHASES}
        self.phase = None
        self.skip = False
        self.last_ns = None
        self.timer = qt.QTimer()
        self.timer.setInterval(10)
        self.timer.connect("timeout()", self.beat)

    def start(self):
        apply, show = controller._on_event, controller._on_change

        def on_event(project_id, event):
            apply(project_id, event)
            tracked = event.type == "tracking.sample"
            name = "event_to_panel" if tracked else "other_event_to_panel"
            self.waiting.append((name, event.emitted_ns))

        def on_change():
            show()
            now = monotonic_ns()
            for name, emitted_ns in self.waiting:
                if emitted_ns:
                    self.delays_ns[name].append(now - emitted_ns)
            self.waiting.clear()

        controller._on_event, controller._on_change = on_event, on_change
        self.timer.start()

    def beat(self):
        now = monotonic_ns()
        if self.last_ns is not None and self.phase is not None and not self.skip:
            interval_ns = self.timer.interval * 1_000_000
            self.blocked_ns[self.phase].append(max(0, now - self.last_ns - interval_ns))
        self.skip = False
        self.last_ns = now

    @staticmethod
    def summary(values_ns):
        ordered = sorted(value / 1e9 for value in values_ns)
        count = len(ordered)
        if not count:
            return {"count": 0, "median_s": None, "p95_s": None, "max_s": None}
        return {
            "count": count,
            "median_s": ordered[(count - 1) // 2],
            "p95_s": ordered[min(count - 1, -(-95 * count // 100) - 1)],
            "max_s": ordered[-1],
        }

    def document(self):
        found = {name: self.summary(values) for name, values in self.delays_ns.items()}
        found |= {
            f"blocked_{phase}": self.summary(values) for phase, values in self.blocked_ns.items()
        }
        return {
            "schema": "cortexnav.interface_timing",
            "schema_version": 1,
            "clock": "CLOCK_MONOTONIC_RAW",
            "private_screen": bool(SIZE),
            "measurements": found,
        }


# The actions --------------------------------------------------------------------------------------


def shown_error(section):
    error = state.errors.get(section)
    if error is not None:
        raise RefusedError(error.message, error.code, error.affected, error.action)


def failed_job(kind, known):
    for job in state.jobs.values():
        if job["kind"] == kind and job["id"] not in known and job["state"] == "FAILED":
            error = job["error"]
            raise RefusedError(
                error["message"], error["code"], error.get("affected"), error.get("action") or ""
            )


def result_of_job(kind, section, find, what, timeout_s):
    """Wait for the result of a job started now; its failure is raised as shown."""
    known = known_jobs.pop(kind)

    def found():
        shown_error(section)
        failed_job(kind, known)
        return find()

    value = wait(found, what, timeout_s)
    pause(PAUSE_S)
    return value


known_jobs = {}


def press_job(kind, button, what):
    known_jobs[kind] = set(state.jobs)
    press(button, what)


def connect(timeout_s):
    main = slicer.util.mainWindow()
    if SIZE:
        width, height = (int(part) for part in SIZE.split("x"))
        main.showNormal()
        main.setGeometry(0, 0, width, height)
        arrange_rviz(width, height)
    dock = main.findChild(qt.QDockWidget, "PanelDockWidget")
    main.resizeDocks([dock], [PANEL_WIDTH], qt.Qt.Horizontal)
    probe = slicer.util.findChildren(main, "DataProbeCollapsibleWidget")
    if SIZE and probe:
        probe[0].hide()
    wait(lambda: state.connected, "the service", min(timeout_s, 60.0))
    layout("marking")


def arrange_rviz(left, height):
    """Put the RViz window beside Slicer; the private screen has no window manager."""
    screen_width = qt.QApplication.desktop().width
    environment = slicer.util.startupEnvironment()
    found = subprocess.run(
        ["xdotool", "search", "--onlyvisible", "--name", "RViz"],
        capture_output=True,
        text=True,
        env=environment,
    )
    for window in found.stdout.split():
        place = ["windowmove", window, str(left), "0"]
        size = ["windowsize", window, str(screen_width - left), str(height)]
        subprocess.run(["xdotool", *place, *size], env=environment)
    # The handle that folds the list of displays away, so that the robot fills the window.
    pause(1.0)
    mouse(qt.QPoint(left + 356, height // 2 + 16), "click", "1")


def caption(timeout_s, text):
    if not hasattr(caption, "label"):
        label = qt.QLabel()
        label.setWindowFlags(qt.Qt.FramelessWindowHint | qt.Qt.X11BypassWindowManagerHint)
        label.setStyleSheet("background: #1E2126; color: #F2F4F6; font-size: 20px; padding: 8px;")
        top = int(SIZE.split("x")[1])
        desktop = qt.QApplication.desktop()
        label.setGeometry(0, top, desktop.width, desktop.height - top)
        label.show()
        caption.label = label
    note = "Synthetic phantom and camera, kinematic robot simulation. Real time."
    caption.label.setText(f"{text}     {note}")


def create_project(timeout_s, name):
    section = widget.sections["Project"]
    expand("Project")
    section.name.setText(name)
    before = state.project_id
    press(section.create, "Create project")
    wait(lambda: state.project_id not in (None, before), "the new project")
    wait(lambda: state.stream_phase == "open", "the event stream")
    return state.project_id


def import_image(timeout_s, path, role):
    section = widget.sections["Import"]
    expand("Import")
    known = set(state.manifest.get("volumes", {}))
    section.path.setText(path)
    choose(section.role, role)
    press_job("volume_import", section.import_button, "Import image")
    volume_id = result_of_job(
        "volume_import",
        "import",
        lambda: next((v for v in state.shown_volume_ids if v not in known), None),
        "the imported image to be shown",
        timeout_s,
    )
    jobs = [job for job in state.jobs.values() if job["kind"] == "volume_import"]
    return {"volume_id": volume_id, "job_id": max(jobs, key=lambda job: job["created_utc"])["id"]}


def mark_in(volume_id):
    """Have new points marked in this image."""
    if state.active_volume_id != volume_id:
        section = widget.sections["Import"]
        expand("Import")
        select_row(section.volumes, volume_id)
        pause(PAUSE_S)
        press(section.mark_button, "Mark points here")
        wait(lambda: state.active_volume_id == volume_id, "the image to be marked")
    if widget.sections["Register"].button.collapsed:
        expand("Register")


def idle():
    wait(
        lambda: not controller._in_flight and not any(controller._pending.values()),
        "the edits to be stored",
    )


def mark_fiducial(timeout_s, volume_id, fiducial_id, position_m, held_out):
    section = widget.sections["Register"]
    mark_in(volume_id)
    choose(section.landmark, fiducial_id)
    press(section.place_fiducial, "Place fiducial")
    click_image(volume_id, position_m)

    def stored():
        shown_error("points")
        return next(
            (p for p in state.fiducials if p.get("phantom_fiducial_id") == fiducial_id), None
        )

    pair = wait(stored, f"fiducial {fiducial_id} to be stored")
    if held_out:
        wait(lambda: section.fiducials.rowCount == len(state.fiducials), "the table")
        select_row(section.fiducials, pair["id"])
        pause(PAUSE_S)
        choose(section.use, "evaluation")
        wait(lambda: stored() and stored()["evaluation_only"], f"{fiducial_id} to be held out")
    idle()


def register_points(timeout_s):
    section = widget.sections["Register"]
    press_job("point_registration", section.register_points, "Register fiducials")
    view = result_of_job(
        "point_registration",
        "register",
        lambda: state.point_registration,
        "the fiducial registration",
        timeout_s,
    )
    widget.scroll.ensureWidgetVisible(section.registration_facts)
    pause(1.5)
    return view["registration"]["id"]


def register_images(timeout_s, volume_id):
    section = widget.sections["Register"]
    expand("Register")
    choose(section.moving, volume_id)
    timing.phase = "image_registration"
    try:
        press_job("image_registration", section.register_images, "Register images")
        view = result_of_job(
            "image_registration",
            "register",
            lambda: state.image_registration,
            "the image registration",
            timeout_s,
        )
    finally:
        timing.phase = None
    widget.scroll.ensureWidgetVisible(section.blend_row)
    for value in (100, 0, 50):  # compare the two images
        section.blend.setValue(value)
        pause(1.0)
    return view["registration"]["id"]


def place_target(timeout_s, volume_id, position_m, label):
    section = widget.sections["Register"]
    mark_in(volume_id)
    known = {target["id"] for target in state.targets}
    press(section.place_target, "Place target")
    click_image(volume_id, position_m)

    def stored():
        shown_error("points")
        return next((t for t in state.targets if t["id"] not in known), None)

    target_id = wait(stored, "the target to be stored")["id"]
    select_row(section.targets, target_id)
    pause(PAUSE_S)
    section.label_edit.setText(label)
    section.label_edit.editingFinished()
    wait(lambda: state.target(target_id)["label"] == label, "the label")
    idle()
    return target_id


def start_tracking(timeout_s):
    section = widget.sections["Track"]
    layout("scene")
    expand("Track")
    press(section.start, "Start tracking")

    def current():
        shown_error("track")
        return widget.strip.cells["tracking"].word == "current"

    wait(current, "current tracking", timeout_s)
    timing.phase = "tracking_live"
    wait(lambda: state.display is not None, "the workcell", timeout_s)


def move_phantom(timeout_s, shift_mm):
    section = widget.sections["Track"]
    expand("Track")
    section.simulation_box.set_open(True)
    for spin, value in zip(section.shift_mm, shift_mm, strict=True):
        spin.setValue(value)
    press(section.move, "Move phantom")
    pause(1.5)
    shown_error("track")


def plan(timeout_s, target_id, speed_percent):
    section = widget.sections["Plan"]
    select_row(widget.sections["Register"].targets, target_id)
    expand("Plan", "Execute")
    section.speed.setValue(speed_percent)
    before = None if state.plan is None else state.plan.plan_id
    press_job("robot_plan", section.plan, "Plan approach")

    def ready():
        found = state.plan
        fresh = found is not None and found.plan_id != before and found.state == "READY"
        return found.plan_id if fresh else None

    return result_of_job("robot_plan", "plan", ready, "the plan", timeout_s)


def execute(timeout_s, plan_id):
    section = widget.sections["Execute"]
    press(section.execute, "Execute plan")

    def started():
        shown_error("execute")
        return state.plan.plan_id == plan_id and state.plan.state != "READY"

    wait(started, "the motion to start")


def stop(timeout_s):
    press(widget.sections["Execute"].stop, "Stop robot")


def stale_plan(timeout_s):
    expand("Plan", "Execute")
    section = widget.sections["Execute"]
    wait(lambda: widget.strip.cells["plan"].word == "no longer valid", "the plan to end")
    pause(2.0)
    return {
        "plan_word": widget.strip.cells["plan"].word,
        "notice": widget.strip.notice_text.text,
        "execute_enabled": bool(section.execute.enabled),
        "reason": str(section.execute.property("reason") or ""),
    }


def restarted(timeout_s):
    timing.phase = None
    wait(lambda: state.connected and state.stream_phase == "open", "the service", timeout_s)
    pause(1.5)
    return {
        "connected": state.connected,
        "project_id": state.project_id,
        "connection": widget.strip.connection.word,
        "tracking_word": widget.strip.cells["tracking"].word,
    }


def report(timeout_s):
    section = widget.sections["Results"]
    expand("Results")
    known = set(state.manifest.get("reports", {}))
    press_job("report", section.generate, "Generate report")
    report_id = result_of_job(
        "report",
        "results",
        lambda: next((r for r in state.manifest.get("reports", {}) if r not in known), None),
        "the report",
        timeout_s,
    )
    pause(1.5)
    return report_id


def capture(timeout_s, path):
    expand("Track", "Plan", "Execute")
    press(widget.sections["Track"].frame, "Frame scene in 3D")
    expand("Plan", "Execute")
    pause(1.0)
    manager = slicer.app.layoutManager()
    manager.threeDWidget(0).threeDView().forceRender()
    # The picture shows whatever is true at that moment; it waits for a moment with a fresh pose.
    wait(lambda: widget.strip.cells["tracking"].word == "current", "current tracking")
    if not slicer.util.mainWindow().grab().save(path, "PNG"):
        raise RefusedError(f"The picture {Path(path).name} could not be written.")


def leave():
    """Close Slicer, once the answer to this request has been written."""
    if SIZE:
        private_loop.quit()
    else:
        slicer.app.exit(0)


ACTIONS = {
    "connect": connect,
    "caption": caption,
    "create_project": create_project,
    "import": import_image,
    "mark_fiducial": mark_fiducial,
    "register_points": register_points,
    "register_images": register_images,
    "place_target": place_target,
    "start_tracking": start_tracking,
    "move_phantom": move_phantom,
    "plan": plan,
    "execute": execute,
    "stop": stop,
    "stale_plan": stale_plan,
    "restarted": restarted,
    "report": report,
    "capture": capture,
    "timing": lambda timeout_s: timing.document(),
    "quit": lambda timeout_s: qt.QTimer.singleShot(200, leave),
}


def answer(request_file):
    request = json.loads(request_file.read_text(encoding="utf-8"))
    request_file.unlink()
    try:
        value = ACTIONS[request["action"]](request["timeout_s"], **request["arguments"])
        document = {"ok": True, "value": value if request["action"] != "quit" else None}
    except RefusedError as refusal:
        document = {"ok": False, "error": refusal.document}
    except Exception as error:
        traceback.print_exc()
        text = f"The Slicer window could not do '{request['action']}': {error!r}"
        document = {"ok": False, "error": RefusedError(text).document}
    target = request_file.with_name(request_file.name.replace(".request.", ".answer."))
    partial = target.with_suffix(".partial")
    partial.write_text(json.dumps(document), encoding="utf-8")
    partial.replace(target)


working = False


def look():
    """Carry out the next request, one at a time; the actions run the application meanwhile."""
    global working
    if working:
        return
    waiting = sorted(EXCHANGE.glob("*.request.json")) if EXCHANGE.is_dir() else []
    if waiting:
        working = True
        try:
            answer(waiting[0])
        finally:
            working = False


slicer.util.selectModule(MODULE)
from MRIRobotWorkbenchLib.clock import monotonic_ns  # noqa: E402  (found through the module)

widget = slicer.util.getModuleWidget(MODULE)
controller, adapter = widget.logic.controller, widget.logic.adapter
state = controller.state
timing = Timing()
timing.start()
poll = qt.QTimer()
poll.setInterval(30)
poll.connect("timeout()", look)
poll.start()
if SIZE:
    # On the private screen Slicer runs with --testing, which leaves the user's settings alone
    # and closes Slicer when this file has been read. So it is not finished before "quit".
    private_loop = qt.QEventLoop()
    private_loop.exec_()
