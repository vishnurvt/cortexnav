"""Helpers for scripts that run inside 3D Slicer under ``scripts/slicer_run_script.sh``.

Everything here uses only what Slicer ships. Call it from Slicer's main thread; the one exception
is :func:`fail`, which any thread may call.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

import qt

import slicer

if TYPE_CHECKING:
    from collections.abc import Callable

_finished = False
_failure: str | None = None


class HarnessTimeoutError(AssertionError):
    """A condition did not become true in time."""


# Ending a run ------------------------------------------------------------------------------------


def finish(status: int = 0) -> None:
    """End the run with ``status`` and close Slicer. Only the first call counts."""
    global _finished
    if _finished:
        return
    _finished = True
    if _failure is not None and status == 0:
        status = 1
    run_dir = os.environ.get("CORTEXNAV_SLICER_RUN_DIR")
    if run_dir:
        Path(run_dir, "status").write_text(str(int(status)), encoding="ascii")
    sys.stdout.flush()
    sys.stderr.flush()
    slicer.app.exit(int(status))


def fail(message: str) -> None:
    """Record a failure and end the run with status 1. Safe to call from any thread."""
    global _failure
    _failure = _failure or message
    # Slicer re-emits stderr line by line and mixes its own output in, so the text goes to a file
    # that the runner appends to the log in one piece, even if Slicer goes down straight afterwards.
    run_dir = os.environ.get("CORTEXNAV_SLICER_RUN_DIR")
    if run_dir:
        with open(os.path.join(run_dir, "failure"), "a", encoding="utf-8") as stream:
            stream.write(f"FAILED: {message.rstrip()}\n")
    else:
        print(f"FAILED: {message.rstrip()}", file=sys.stderr)
    if threading.current_thread() is threading.main_thread():
        finish(1)


def check(condition: object, message: str) -> None:
    """Raise ``AssertionError`` with ``message`` unless ``condition`` is true."""
    if not condition:
        raise AssertionError(message)


def _format(kind: Any, value: Any, trace: Any) -> str:
    return "".join(traceback.format_exception(kind, value, trace))


def _install_exception_hooks() -> None:
    """Make exceptions in Qt callbacks, VTK observers and threads end the run."""

    def on_main(kind: Any, value: Any, trace: Any) -> None:
        fail("uncaught exception\n" + _format(kind, value, trace))

    def on_thread(args: threading.ExceptHookArgs) -> None:
        name = args.thread.name if args.thread else "unknown"
        text = _format(args.exc_type, args.exc_value, args.exc_traceback)
        fail(f"uncaught exception on thread {name}\n{text}")

    sys.excepthook = on_main
    threading.excepthook = on_thread
    # A thread cannot close Slicer itself, so the main thread looks for its failures.
    timer = qt.QTimer(slicer.app)
    timer.setInterval(100)
    timer.connect("timeout()", lambda: finish(1) if _failure is not None else None)
    timer.start()


def run_script(path: str) -> None:
    """Run ``path`` as ``__main__`` with the runner's arguments. Used by the bootstrap only."""
    raw = Path(os.environ["CORTEXNAV_SLICER_RUN_DIR"], "args").read_bytes()
    sys.argv = [path] + [part.decode() for part in raw.split(b"\0")[:-1]]
    sys.path.insert(0, os.path.dirname(path))
    _install_exception_hooks()
    try:
        width, height = os.environ["CORTEXNAV_SLICER_WINDOW_SIZE"].split("x")
        set_window_size(int(width), int(height))
        code = compile(Path(path).read_text(encoding="utf-8"), path, "exec")
        # Slicer's own __main__ namespace is left alone; callbacks keep this one alive.
        namespace = {"__name__": "__main__", "__file__": path, "__builtins__": __builtins__}
        exec(code, namespace)
    except SystemExit as request:
        if request.code is None or isinstance(request.code, int):
            finish(request.code or 0)
        else:
            fail(str(request.code))
    except BaseException as error:
        fail("uncaught exception\n" + _format(type(error), error, error.__traceback__))


# Waiting -----------------------------------------------------------------------------------------


def process_events(seconds: float = 0.0) -> None:
    """Run the Qt event loop for ``seconds`` (at least one pass)."""
    slicer.app.processEvents()
    if seconds > 0 and not _finished:
        loop = qt.QEventLoop()
        qt.QTimer.singleShot(max(1, round(seconds * 1000)), loop.quit)
        loop.exec_()
    if _finished:
        raise SystemExit(1)


def wait_until(predicate: Callable[[], Any], timeout_s: float, what: str) -> Any:
    """Keep the event loop running until ``predicate()`` is true and return its value.

    Raises :class:`HarnessTimeoutError` naming ``what`` after ``timeout_s`` seconds.
    """
    end = time.monotonic() + timeout_s
    while True:
        value = predicate()
        if value:
            return value
        if time.monotonic() >= end:
            raise HarnessTimeoutError(f"timed out after {timeout_s:g} s waiting for {what}")
        process_events(0.02)


def wait_for_render() -> None:
    """Draw every visible 3D and slice view now, with all pending layout changes applied."""
    process_events(0.05)
    manager = slicer.app.layoutManager()
    for index in range(manager.threeDViewCount):
        manager.threeDWidget(index).threeDView().forceRender()
    for name in manager.sliceViewNames():
        manager.sliceWidget(name).sliceView().forceRender()
    process_events(0.05)


# Window and screenshots --------------------------------------------------------------------------


def set_window_size(width: int, height: int) -> None:
    """Place the main window at the screen origin with a client area of exactly this size."""
    window = slicer.util.mainWindow()
    check(window is not None, "Slicer has no main window")
    window.showNormal()
    window.setGeometry(0, 0, width, height)
    process_events(0.1)


def set_panel_width(width: int) -> None:
    """Give the module panel a fixed width in pixels; the views take the rest."""
    window = slicer.util.mainWindow()
    dock = window.findChild(qt.QDockWidget, "PanelDockWidget")
    window.resizeDocks([dock], [width], qt.Qt.Horizontal)
    process_events(0.1)


def select_module(name: str) -> Any:
    """Open the module called ``name`` and return its widget; fail if Slicer did not switch."""
    slicer.util.selectModule(name)
    process_events(0.1)
    # Slicer only logs a miss, and never opens a module in the "Testing" category this way.
    current = slicer.util.selectedModule()
    check(current == name, f"module {name} did not open; {current} is showing")
    return slicer.util.getModuleWidget(name)


def _save(pixmap: Any, path: str | os.PathLike[str]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    check(not pixmap.isNull(), f"nothing was captured for {target}")
    check(pixmap.save(str(target), "PNG"), f"could not write {target}")
    return target


def screenshot_window(path: str | os.PathLike[str]) -> Path:
    """Save the whole main window (menus, module panel, views) as a PNG."""
    wait_for_render()
    return _save(slicer.util.mainWindow().grab(), path)


def screenshot_3d(path: str | os.PathLike[str], index: int = 0) -> Path:
    """Save only 3D view ``index`` as a PNG."""
    wait_for_render()
    return _save(slicer.app.layoutManager().threeDWidget(index).threeDView().grab(), path)


def screenshot_slice(path: str | os.PathLike[str], name: str = "Red") -> Path:
    """Save only the slice view called ``name`` (``Red``, ``Yellow`` or ``Green``) as a PNG."""
    wait_for_render()
    return _save(slicer.app.layoutManager().sliceWidget(name).sliceView().grab(), path)


# Results and recording ---------------------------------------------------------------------------


def write_result(path: str | os.PathLike[str], result: dict[str, Any]) -> Path:
    """Write ``result`` as JSON in one step, so a reader never sees half a file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    partial.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(target)
    return target


def start_recording(timeout_s: float = 15.0) -> None:
    """Under ``slicer_capture_recording.sh --on-signal``, begin the video and wait until it runs."""
    signals = os.environ.get("CORTEXNAV_RECORDING_SIGNALS")
    if signals:
        Path(signals, "start").touch()
        wait_until(Path(signals, "started").exists, timeout_s, "the recorder to start")


def stop_recording(timeout_s: float = 15.0) -> None:
    """End the video begun by :func:`start_recording` before Slicer starts closing."""
    signals = os.environ.get("CORTEXNAV_RECORDING_SIGNALS")
    if signals:
        Path(signals, "stop").touch()
        wait_until(Path(signals, "stopped").exists, timeout_s, "the recorder to stop")
