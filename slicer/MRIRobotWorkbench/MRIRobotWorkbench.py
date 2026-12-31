"""CortexNav: the 3D Slicer module of the MRI-to-robot navigation workbench.

The module is a thin client of the local CortexNav service. It shows the service's state
in the slice and 3D views and in one panel ordered as the work is done: Project, Import,
Register, Track, Plan, Execute, Results. It computes nothing itself. Slicer works in RAS
millimetres and the service in RAS metres; the conversion happens once, in the library's
``units`` and ``scene`` modules.

The interface never waits for the service. Requests and the event stream run on worker
threads; their answers reach the main thread through a queue that a Qt timer drains, and
only the main thread touches widgets and the scene.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import qt
from MRIRobotWorkbenchLib import panels, scene
from MRIRobotWorkbenchLib import view_model as vm
from MRIRobotWorkbenchLib.api_client import DEFAULT_SERVICE_URL
from MRIRobotWorkbenchLib.clock import monotonic_ns
from MRIRobotWorkbenchLib.controller import Controller
from MRIRobotWorkbenchLib.widgets import StatusStrip, current_theme
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleWidget,
)

import slicer

SERVICE_URL_VARIABLE = "CORTEXNAV_SERVICE_URL"
SERVICE_URL_SETTING = "CortexNav/ServiceUrl"
TICK_MS = 20


class MRIRobotWorkbench(ScriptedLoadableModule):
    """Module description shown by Slicer."""

    def __init__(self, parent: Any) -> None:
        ScriptedLoadableModule.__init__(self, parent)
        parent.title = "CortexNav"
        parent.categories = ["CortexNav"]
        parent.dependencies = ["Markups", "Models", "Volumes"]
        parent.contributors = ["CortexNav project"]
        parent.helpText = (
            "Navigation workbench for an MRI phantom, an optical tracker and a simulated "
            "robot. Research and education software; not a medical device."
        )
        parent.acknowledgementText = (
            "Built on 3D Slicer. The robot is a kinematic simulation with mock hardware."
        )


class MRIRobotWorkbenchLogic(ScriptedLoadableModuleLogic):
    """Owns the controller, the scene adapter and the timer that joins them.

    ``fiducial_arguments`` says how the next placed fiducial names its phantom landmark;
    the panel provides it from its controls.
    """

    def __init__(
        self,
        on_change: Callable[[], None],
        fiducial_arguments: Callable[[], dict[str, Any]],
        base_url: str,
    ) -> None:
        ScriptedLoadableModuleLogic.__init__(self)
        self._fiducial_arguments = fiducial_arguments
        self.adapter = scene.SceneAdapter(self)
        self.controller = Controller(base_url, scene=self.adapter, on_change=on_change)
        self.ticks = 0
        self._running = False
        self._timer = qt.QTimer()
        self._timer.setInterval(TICK_MS)
        # Started again at the end of each turn: a turn that took long is followed by the same
        # pause as any other, in which the application handles input and draws.
        self._timer.setSingleShot(True)
        self._timer.connect("timeout()", self.tick)
        self._scene_observer = slicer.mrmlScene.AddObserver(
            slicer.mrmlScene.EndCloseEvent, self._scene_closed
        )

    def start(self) -> None:
        """Connect to the service and start the timer."""
        self.controller.connect()
        self._running = True
        self._timer.start()

    def tick(self) -> None:
        """One turn of the main-thread loop: read the point lists, apply queued answers."""
        self.ticks += 1
        try:
            self.adapter.flush()
            self.controller.tick()
        finally:
            if self._running:
                self._timer.start()

    def shutdown(self) -> dict[str, bool]:
        """Stop the timer, the event stream and the worker threads, and clear the scene."""
        self._running = False
        self._timer.stop()
        slicer.mrmlScene.RemoveObserver(self._scene_observer)
        ended = self.controller.shutdown()
        self.adapter.clear()
        return ended

    def _scene_closed(self, _caller: Any, _event: Any) -> None:
        self.adapter.forget()
        self.controller.scene_reset()

    # ---------------------------------------------------------- reports of the point lists

    def point_placed(self, list_name: str, position_m: tuple[float, float, float]) -> None:
        """A click placed a new point; store it as what its list means."""
        if list_name == scene.LIST_TARGETS:
            self.controller.add_target(position_m, "navigation")
        elif list_name == scene.LIST_EVALUATION_TARGETS:
            self.controller.add_target(position_m, "evaluation")
        else:
            self.controller.add_fiducial(position_m, **self._fiducial_arguments())

    def point_moved(self, key: str, position_m: tuple[float, float, float]) -> None:
        """A stored point was moved in a view."""
        kind, identifier = key.split(":", 1)
        if kind == "target":
            self.controller.move_target(identifier, position_m)
        else:
            self.controller.move_fiducial(identifier, position_m)

    def point_renamed(self, key: str, label: str) -> None:
        """A stored point was given another label in Slicer."""
        kind, identifier = key.split(":", 1)
        if kind == "target":
            self.controller.rename_target(identifier, label)
        else:
            self.controller.rename_fiducial(identifier, label)

    def point_removed(self, key: str) -> None:
        """A stored point was removed from its list in Slicer."""
        kind, identifier = key.split(":", 1)
        if kind == "target":
            self.controller.delete_target(identifier)
        else:
            self.controller.delete_fiducial(identifier)

    def point_picked(self, key: str) -> None:
        """The user took hold of a stored point in a view."""
        kind, identifier = key.split(":", 1)
        if kind == "target":
            self.controller.select_target(identifier)
        else:
            self.controller.select_fiducial(identifier)


class MRIRobotWorkbenchWidget(ScriptedLoadableModuleWidget):
    """The module panel: a status strip that stays visible, then the seven sections."""

    def setup(self) -> None:
        ScriptedLoadableModuleWidget.setup(self)
        settings = qt.QSettings()
        base_url = os.environ.get(SERVICE_URL_VARIABLE) or str(
            settings.value(SERVICE_URL_SETTING) or DEFAULT_SERVICE_URL
        )
        self.logic = MRIRobotWorkbenchLogic(self.refresh, self._fiducial_arguments, base_url)
        controller, adapter = self.logic.controller, self.logic.adapter
        self.strip = StatusStrip(self._reconnect, controller.cancel_job)
        self.layout.insertWidget(0, self.strip)
        self.sections = {
            section.title: section
            for section in (
                panels.ProjectSection(controller, adapter),
                panels.ImportSection(controller, adapter),
                panels.RegisterSection(controller, adapter),
                panels.TrackSection(controller, adapter),
                panels.PlanSection(controller, adapter),
                panels.ExecuteSection(controller, adapter),
                panels.ResultsSection(controller, adapter),
            )
        }
        content = qt.QWidget()
        column = qt.QVBoxLayout(content)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(4)
        for title, section in self.sections.items():
            section.button.collapsed = title != "Project"
            column.addWidget(section.button)
        column.addStretch(1)
        self.scroll = qt.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(qt.QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(qt.Qt.ScrollBarAlwaysOff)
        self.scroll.setWidget(content)
        self.layout.addWidget(self.scroll, 1)
        self.refresh()
        self.logic.start()

    def _fiducial_arguments(self) -> dict[str, Any]:
        return self.sections["Register"].new_fiducial_arguments()

    def _reconnect(self) -> None:
        address = self.sections["Project"].address.text
        qt.QSettings().setValue(SERVICE_URL_SETTING, address)
        self.logic.controller.connect(address)

    def refresh(self) -> None:
        """Redraw the strip and the sections from the current state."""
        controller = self.logic.controller
        state, now = controller.state, monotonic_ns()
        volume = state.manifest.get("volumes", {}).get(state.active_volume_id or "")
        if volume is not None:
            self.logic.adapter.set_active_frame(str(volume["frame"]))
        view = panels.PanelView(state, vm.controls(state, now), current_theme(), now)
        job = next((row for row in vm.job_rows(state) if row.active), None)
        cancel = vm.controls(state, now, None if job is None else job.job_id)["cancel_job"]
        self.strip.show_state(
            vm.status_strip(state, now),
            vm.connection_view(state, now),
            job,
            cancel,
            view.theme,
            vm.invalidation_notice(state, now),
        )
        for section in self.sections.values():
            section.refresh(view)

    def cleanup(self) -> None:
        """Called by Slicer when the module is reloaded or the application closes."""
        self.logic.shutdown()
