"""A minimal scripted module used to test how Slicer loads, shows and unloads one.

It has a status area that stays visible above scrolling, collapsible sections, and two background
readers: one plain HTTP request and one event stream. Threads only put results on a queue; a Qt
timer on the main thread takes them off and is the only code that touches MRML or widgets.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import queue
import socket
import threading
import time

import ctk
import numpy as np
import qt
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleWidget,
)

import slicer

DRAIN_INTERVAL_MS = 20


class CortexNavProbe(ScriptedLoadableModule):
    def __init__(self, parent):
        super().__init__(parent)
        parent.title = "CortexNav probe"
        parent.categories = ["CortexNav"]
        parent.dependencies = []
        parent.contributors = ["CortexNav contributors"]
        parent.helpText = "Loads only in the runtime tests."


class CortexNavProbeWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        super().setup()
        self.logic = CortexNavProbeLogic(self.on_message)
        self.messages = []
        self.message_threads = set()
        self.transform_node = None

        # The panel's own scroll area must have nothing to scroll, so the sections get an inner
        # one and the status area sits above it.
        self.status = qt.QFrame()
        self.status.objectName = "StatusArea"
        self.status.setFrameShape(qt.QFrame.StyledPanel)
        status_layout = qt.QHBoxLayout(self.status)
        self.status_label = qt.QLabel("Idle")
        self.count_label = qt.QLabel("0")
        self.count_label.setFont(qt.QFontDatabase.systemFont(qt.QFontDatabase.FixedFont))
        status_layout.addWidget(self.status_label, 1)
        status_layout.addWidget(self.count_label)
        self.layout.addWidget(self.status)

        self.scroll = qt.QScrollArea()
        self.scroll.objectName = "SectionScroll"
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(qt.QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(qt.Qt.ScrollBarAlwaysOff)
        sections = qt.QWidget()
        sections_layout = qt.QVBoxLayout(sections)
        self.sections = []
        for title in ("Import", "Register", "Track"):
            section = ctk.ctkCollapsibleButton()
            section.text = title
            section.collapsed = title != "Import"
            form = qt.QFormLayout(section)
            for row in range(12):
                form.addRow(f"{title} value {row + 1}", qt.QLineEdit())
            sections_layout.addWidget(section)
            self.sections.append(section)
        self.count_button = qt.QPushButton("Count")
        self.count_button.connect("clicked()", self.on_count)
        self.sections[0].layout().insertRow(0, self.count_button)
        sections_layout.addStretch(1)
        self.scroll.setWidget(sections)
        self.layout.addWidget(self.scroll, 1)

    def on_count(self):
        self.count_label.text = str(int(self.count_label.text) + 1)
        self.status_label.text = "Counted"

    def on_message(self, kind, payload):
        """Main thread only: apply one queued result."""
        self.message_threads.add(threading.get_ident())
        self.messages.append((kind, payload, time.monotonic()))
        if kind == "response":
            if self.transform_node is None:
                self.transform_node = slicer.mrmlScene.AddNewNodeByClass(
                    "vtkMRMLLinearTransformNode", "Probe transform"
                )
            matrix = np.eye(4)
            matrix[:3, 3] = payload["translation_mm"]
            slicer.util.updateTransformMatrixFromArray(self.transform_node, matrix)
        self.status_label.text = f"Last message: {kind}"

    def cleanup(self):
        """Called by Slicer when the module is reloaded and when the application exits."""
        stopped = self.logic.stop()
        report = os.environ.get("CORTEXNAV_PROBE_CLEANUP_FILE")
        if report:
            with open(report, "w", encoding="utf-8") as stream:
                json.dump(stopped, stream)


class CortexNavProbeLogic(ScriptedLoadableModuleLogic):
    def __init__(self, on_message):
        super().__init__()
        self._queue = queue.Queue()
        self._on_message = on_message
        self._threads = []
        self._stream_socket = None
        self._stopping = threading.Event()
        self.worker_threads = set()
        self._timer = qt.QTimer()
        self._timer.setInterval(DRAIN_INTERVAL_MS)
        self._timer.connect("timeout()", self._drain)
        self._timer.start()

    def _drain(self):
        while True:
            try:
                kind, payload = self._queue.get_nowait()
            except queue.Empty:
                return
            self._on_message(kind, payload)

    def _start(self, target, port):
        thread = threading.Thread(target=target, args=(port,), name=target.__name__, daemon=True)
        self._threads.append(thread)
        thread.start()

    def request(self, port):
        self._start(self._read_response, port)

    def stream(self, port):
        self._start(self._read_stream, port)

    def _read_response(self, port):
        self.worker_threads.add(threading.get_ident())
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            connection.request("GET", "/slow")
            self._queue.put(("response", json.loads(connection.getresponse().read())))
        finally:
            connection.close()

    def _read_stream(self, port):
        self.worker_threads.add(threading.get_ident())
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            connection.connect()
            # Keep the socket: for a stream without a length, getresponse() clears connection.sock.
            self._stream_socket = connection.sock
            self._stream_socket.settimeout(None)
            connection.request("GET", "/events", headers={"Accept": "text/event-stream"})
            for line in connection.getresponse():
                if line.startswith(b"data:"):
                    self._queue.put(("event", json.loads(line[5:])))
        except OSError:
            if not self._stopping.is_set():
                raise
        finally:
            connection.close()

    def stop(self):
        """Stop the timer, unblock the stream and join the threads. Returns what was measured."""
        begin = time.monotonic()
        self._timer.stop()
        self._stopping.set()
        running = [thread.name for thread in self._threads if thread.is_alive()]
        if self._stream_socket is not None:
            # shutdown() wakes a recv() that is blocked on another thread. It raises when the server
            # had already closed the connection.
            with contextlib.suppress(OSError):
                self._stream_socket.shutdown(socket.SHUT_RDWR)
        for thread in self._threads:
            thread.join(timeout=5)
        return {
            "running_before": running,
            "running_after": [thread.name for thread in self._threads if thread.is_alive()],
            "seconds": time.monotonic() - begin,
        }
