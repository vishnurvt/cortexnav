"""The interactive form of the demonstration: the user's part done in the 3D Slicer module.

``scripts/slicer_demo.sh`` starts Slicer with the module and
``scripts/slicer_demo_driver.py`` in it. The two sides exchange small JSON files in
``CORTEXNAV_HOME/run/demo_window``: a request names an action, the driver works the
module's own buttons and fields, and answers once the module shows the result. What the
steps check afterwards is read from the service, as in the form without a window. With
``--record`` everything runs on a private virtual screen, which ffmpeg films.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from mri_robot_cli.demo.actions import IMPORT_TIMEOUT_S, PLAN_TIMEOUT_S, REGISTRATION_TIMEOUT_S
from mri_robot_cli.demo.client import wait_until
from mri_robot_cli.demo.interrupts import InterruptGuard
from mri_robot_cli.demo.results import StepRecorder, write_json
from mri_robot_core.errors import CortexNavError, ErrorCode

if TYPE_CHECKING:
    from mri_robot_cli.demo.context import DemoContext, Matrix
    from mri_robot_cli.demo.manifest import MotionSpeed

__all__ = [
    "RECORDING_FILE",
    "TIMING_FILE",
    "WINDOW_FILE",
    "DemoWindow",
    "WindowActions",
    "capture_window",
    "finish_recording",
    "open_window",
    "window_problem",
]

WINDOW_FILE: Final = "demo_slicer.png"
RECORDING_FILE: Final = "demo_recording.mp4"
TIMING_FILE: Final = "demo_interface_timing.json"
SCREEN: Final = (1920, 1080)
SLICER_SIZE: Final = (1240, 1030)
_START_TIMEOUT_S: Final = 180.0
_DRAWING_THREADS: Final = "3"
"""Processor threads a window on the private screen may draw with. Without a limit the software
renderer takes every core, and the service and the camera simulation fall behind."""
_ANSWER_TIMEOUT_S: Final = 90.0
_FRAMES_PER_S: Final = 12
_LARGEST_RECORDING_BYTES: Final = 25_000_000


def _display_answers(display: str) -> bool:
    """True when an X server listens at a local display such as ``:0``."""
    host, _, rest = display.partition(":")
    number = rest.split(".")[0]
    if not number.isdigit():
        return False
    try:
        if host not in ("", "unix"):
            with socket.create_connection((host, 6000 + int(number)), timeout=2.0):
                return True
        for address in (f"\0/tmp/.X11-unix/X{number}", f"/tmp/.X11-unix/X{number}"):
            with (
                contextlib.suppress(OSError),
                socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe,
            ):
                probe.connect(address)
                return True
    except OSError:
        return False
    return False


def window_problem(*, record: bool) -> str | None:
    """Why no window can be opened here, or ``None``."""
    if record:
        missing = [
            tool for tool in ("Xvfb", "ffmpeg", "ffprobe", "xdotool") if shutil.which(tool) is None
        ]
        return f"Recording needs {', '.join(missing)}; install it." if missing else None
    display = os.environ.get("DISPLAY", "")
    if _display_answers(display):
        return None
    found = f"DISPLAY is {display!r} and does not answer" if display else "DISPLAY is not set"
    return (
        f"Display: {found}; run in a desktop session, or use --record for a private screen or "
        "--headless for a run without windows."
    )


class DemoWindow:
    """The private screen, the Slicer window and the recording of one run."""

    def __init__(self, checkout: Path, home: Path, out: Path, guard: InterruptGuard) -> None:
        self.started_here = False
        self.pid: int | None = None
        self.display = os.environ.get("DISPLAY", "")
        self.private = False
        self._checkout, self._home, self._out = checkout, home, out
        self._guard = guard
        self._exchange = home / "run" / "demo_window"
        self._count = 0
        self._recorder: subprocess.Popen[bytes] | None = None

    # ------------------------------------------------------------------ processes

    def _script(self, name: str, *arguments: str) -> str:
        """Run one of the project's Slicer scripts to its end and return its output."""
        environment = {
            **os.environ,
            "CORTEXNAV_HOME": str(self._home),
            "DISPLAY": self.display,
        }
        with self._guard.deferred():
            done = subprocess.run(
                ["bash", str(self._checkout / "scripts" / name), *arguments],
                cwd=self._checkout,
                env=environment,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
                start_new_session=True,
                timeout=60.0,
            )
        if done.returncode != 0:
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"scripts/{name} {arguments[0]} ended with exit code {done.returncode}: "
                f"{(done.stderr or done.stdout).strip()[-400:]}",
                "slicer",
                action="Read the newest CORTEXNAV_HOME/logs/slicer-demo.log.",
            )
        return done.stdout.strip()

    def open_screen(self) -> dict[str, str]:
        """Start the private screen; returns the environment for programs that draw on it."""
        self.started_here = True
        self.display = self._script("slicer_demo.sh", "screen", "{}x{}".format(*SCREEN))
        self.private = True
        return {
            "DISPLAY": self.display,
            "LIBGL_ALWAYS_SOFTWARE": "1",
            "GALLIUM_DRIVER": "llvmpipe",
            "WAYLAND_DISPLAY": "",
            "LP_NUM_THREADS": _DRAWING_THREADS,
        }

    def open_slicer(self, service_url: str) -> None:
        """Start Slicer with the module and wait until the module has reached the service."""
        shutil.rmtree(self._exchange, ignore_errors=True)
        self._exchange.mkdir(parents=True)
        size = "{}x{}".format(*SLICER_SIZE) if self.private else ""
        self.started_here = True
        self.pid = int(
            self._script("slicer_demo.sh", "window", str(self._exchange), service_url, size)
        )
        self.ask("connect", timeout_s=_START_TIMEOUT_S)

    def alive(self) -> bool:
        """True while the Slicer process runs."""
        try:
            stat = Path(f"/proc/{self.pid}/stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return False
        return stat.rpartition(")")[2].split()[0] != "Z"

    def ask(self, action: str, timeout_s: float = _ANSWER_TIMEOUT_S, **arguments: Any) -> Any:
        """Have the driver do ``action`` and return its answer.

        A refusal the module showed is raised as the same error; a control that could not
        be used raises ``INVALID_STATE`` with what the module said about it.
        """
        self._count += 1
        name = f"{self._count:04d}"
        request = {"action": action, "timeout_s": timeout_s, "arguments": arguments}
        write_json(self._exchange / f"{name}.request.json", request)
        answer = self._exchange / f"{name}.answer.json"

        def answered() -> bool:
            if not self.alive():
                raise CortexNavError(
                    ErrorCode.INVALID_STATE,
                    "The Slicer window was closed.",
                    "slicer",
                    action="Run the demonstration again and leave the window open.",
                )
            return answer.is_file()

        # The driver has its own limit; this one ends a wait for a window that hangs.
        wait_until(
            answered,
            timeout_s=timeout_s + 30.0,
            what=f"the Slicer window to do '{action}'",
            affected="slicer",
        )
        document = json.loads(answer.read_text(encoding="utf-8"))
        if document["ok"]:
            return document["value"]
        error = document["error"]
        with contextlib.suppress(ValueError):
            raise CortexNavError(
                ErrorCode(error["code"]),
                error["message"],
                error["affected"],
                action=error.get("action") or None,
            )
        raise CortexNavError(ErrorCode.INVALID_STATE, error["message"], "slicer")

    def close(self) -> None:
        """Ask Slicer to end, then stop what is left of it and of the private screen."""
        self.stop_recording()
        if self.pid is not None and self.alive():
            with contextlib.suppress(CortexNavError):
                self.ask("quit", timeout_s=5.0)
                wait_until(
                    lambda: not self.alive(),
                    timeout_s=20.0,
                    what="Slicer to end",
                    affected="slicer",
                )
        self._script("slicer_up.sh", "--stop")
        self.started_here = False

    # ------------------------------------------------------------------ pictures

    def capture(self, path: Path) -> None:
        """Save the picture the window itself draws as a PNG file."""
        self.ask("capture", path=str(path))

    def start_recording(self) -> None:
        """Film the private screen until :meth:`stop_recording`."""
        size = "{}x{}".format(*SCREEN)
        # A step of the wall clock counts for 0.2 s at most, so it leaves no frozen picture.
        steady = "setpts='if(eq(N,0),0,PREV_OUTPTS+clip(PTS-PREV_INPTS,0,0.2/TB))'"
        command = [
            "nice",
            "-n",
            "10",
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-nostdin",
            "-y",
        ]
        command += ["-f", "x11grab", "-framerate", str(_FRAMES_PER_S), "-video_size", size]
        command += ["-i", self.display, "-vf", steady, "-r", str(_FRAMES_PER_S)]
        command += [
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "veryfast",
            "-crf",
            "27",
            "-pix_fmt",
            "yuv420p",
        ]
        command += ["-movflags", "+faststart", str(self._out / RECORDING_FILE)]
        log = self._home / "logs" / "demo_recording.log"
        with self._guard.deferred(), log.open("wb") as output:
            self._recorder = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                env={**os.environ, "CORTEXNAV_HOME": str(self._home)},
                start_new_session=True,
            )

    def stop_recording(self) -> None:
        """End the recording, so that the file can be played."""
        recorder, self._recorder = self._recorder, None
        if recorder is None:
            return
        recorder.send_signal(signal.SIGINT)
        try:
            recorder.wait(timeout=60.0)
        except subprocess.TimeoutExpired:
            recorder.kill()
            recorder.wait()


# --------------------------------------------------------------------------------------
# The user's part, in the window
# --------------------------------------------------------------------------------------


class WindowActions:
    """Every action through the module's controls; the service chooses ids and seeds.

    The module moves the simulated phantom without turning it, so the declared pose follows
    the translations of the manifest only.
    """

    def __init__(self, window: DemoWindow) -> None:
        self._window = window

    def create_project(self, ctx: DemoContext, name: str) -> dict[str, Any]:
        """See :class:`~mri_robot_cli.demo.actions.DemoActions`."""
        project_id = self._window.ask("create_project", name=name)
        project: dict[str, Any] = ctx.api.get(f"/projects/{project_id}")
        return project

    def import_volume(
        self, ctx: DemoContext, role: str, name: str, path: Path, entry: dict[str, Any]
    ) -> tuple[str, str]:
        """See :class:`~mri_robot_cli.demo.actions.DemoActions`."""
        done = self._window.ask("import", timeout_s=IMPORT_TIMEOUT_S, path=str(path), role=role)
        return done["volume_id"], done["job_id"]

    def mark_fiducials(
        self, ctx: DemoContext, volume_id: str, clicks: list[dict[str, Any]], held_out: list[str]
    ) -> None:
        """See :class:`~mri_robot_cli.demo.actions.DemoActions`."""
        for click in clicks:
            self._window.ask(
                "mark_fiducial",
                volume_id=volume_id,
                fiducial_id=click["id"],
                position_m=click["position_m"],
                held_out=click["id"] in held_out,
            )

    def register_points(self, ctx: DemoContext) -> str:
        """See :class:`~mri_robot_cli.demo.actions.DemoActions`."""
        return str(self._window.ask("register_points", timeout_s=REGISTRATION_TIMEOUT_S))

    def register_images(self, ctx: DemoContext, moving_volume_id: str) -> str:
        """See :class:`~mri_robot_cli.demo.actions.DemoActions`."""
        return str(
            self._window.ask(
                "register_images", timeout_s=REGISTRATION_TIMEOUT_S, volume_id=moving_volume_id
            )
        )

    def place_target(
        self, ctx: DemoContext, name: str, label: str, marked: dict[str, Any], volume_id: str
    ) -> str:
        """See :class:`~mri_robot_cli.demo.actions.DemoActions`."""
        return str(
            self._window.ask(
                "place_target", volume_id=volume_id, position_m=marked["position_m"], label=name
            )
        )

    def _shifted(self, pose: Matrix, shift_m: Sequence[float]) -> Matrix:
        self._window.ask("move_phantom", shift_mm=[value * 1000.0 for value in shift_m])
        moved = pose.copy()
        moved[:3, 3] += np.asarray(shift_m, dtype=np.float64)
        return moved

    def start_tracking(self, ctx: DemoContext, nominal: Matrix) -> Matrix:
        """See :class:`~mri_robot_cli.demo.actions.DemoActions`."""
        self._window.ask("start_tracking")
        return self._shifted(nominal, ctx.manifest.tracking.phantom_translation_m)

    def move_phantom(self, ctx: DemoContext) -> Matrix:
        """See :class:`~mri_robot_cli.demo.actions.DemoActions`."""
        return self._shifted(ctx.phantom_pose, ctx.manifest.phantom_move.translation_m)

    def plan(self, ctx: DemoContext, target_id: str, speed: MotionSpeed) -> str:
        """See :class:`~mri_robot_cli.demo.actions.DemoActions`."""
        return str(
            self._window.ask(
                "plan",
                timeout_s=PLAN_TIMEOUT_S,
                target_id=target_id,
                speed_percent=speed.velocity_scaling * 100.0,
            )
        )

    def execute(self, ctx: DemoContext, plan_id: str) -> None:
        """See :class:`~mri_robot_cli.demo.actions.DemoActions`."""
        self._window.ask("execute", plan_id=plan_id)

    def stop(self, ctx: DemoContext) -> None:
        """See :class:`~mri_robot_cli.demo.actions.DemoActions`."""
        self._window.ask("stop")

    def show_stale_plan(self, ctx: DemoContext, rec: StepRecorder) -> None:
        """See :class:`~mri_robot_cli.demo.actions.DemoActions`."""
        shown = self._window.ask("stale_plan")
        rec.reference("window_notice", shown["notice"])
        rec.reference("window_execute_reason", shown["reason"])
        rec.require(
            "the window says that the plan no longer holds",
            shown["plan_word"] == "no longer valid" and bool(shown["notice"]),
            shown["notice"] or shown["plan_word"],
        )
        rec.require(
            "the window does not offer to execute it",
            not shown["execute_enabled"],
            shown["reason"] or "Execute plan is enabled",
        )

    def show_restart(self, ctx: DemoContext, rec: StepRecorder) -> None:
        """See :class:`~mri_robot_cli.demo.actions.DemoActions`."""
        shown = self._window.ask("restarted")
        rec.require(
            "the window reached the restarted service",
            shown["project_id"] == ctx.project_id and shown["connected"],
            shown["connection"],
        )
        rec.require(
            "the window shows that tracking has ended",
            shown["tracking_word"] != "current",
            f"tracking {shown['tracking_word']}",
        )

    def make_report(self, ctx: DemoContext) -> str:
        """See :class:`~mri_robot_cli.demo.actions.DemoActions`."""
        return str(self._window.ask("report", timeout_s=REGISTRATION_TIMEOUT_S))


# --------------------------------------------------------------------------------------
# Steps of the interactive form
# --------------------------------------------------------------------------------------


def open_window(ctx: DemoContext, rec: StepRecorder) -> str:
    """Open Slicer with the module beside RViz, and begin the recording when asked for."""
    ctx.window.open_slicer(ctx.service.url)
    ctx.actions = WindowActions(ctx.window)
    rec.reference("display", ctx.window.display)
    rec.reference("private_screen", ctx.window.private)
    if ctx.options.record:
        ctx.window.start_recording()
    return f"Slicer with the module on display {ctx.window.display}"


def _png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()[:24]
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise CortexNavError(ErrorCode.INVALID_STATE, f"{path.name} is not a PNG.", "slicer")
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


def capture_window(ctx: DemoContext, rec: StepRecorder) -> str:
    """Take a picture of the Slicer window with the pointer at the target."""
    ctx.window.capture(ctx.options.out / WINDOW_FILE)
    width, height = _png_size(ctx.options.out / WINDOW_FILE)
    rec.number("width", width, "px")
    rec.number("height", height, "px")
    ctx.files[WINDOW_FILE] = WINDOW_FILE
    return f"{WINDOW_FILE}, {width} x {height} pixels"


def finish_recording(ctx: DemoContext, rec: StepRecorder) -> str:
    """Write how quickly the window followed, and close and check the recording."""
    timing = ctx.window.ask("timing")
    write_json(ctx.options.out / TIMING_FILE, timing)
    ctx.files[TIMING_FILE] = TIMING_FILE
    for name, values in timing["measurements"].items():
        rec.number(f"{name}_samples", values["count"], "count")
        for key in ("median_s", "p95_s", "max_s"):
            if values[key] is not None:
                rec.number(f"{name}_{key.removesuffix('_s')}", values[key], "s")
    delay = timing["measurements"]["event_to_panel"]
    text = f"event to panel {(delay['median_s'] or 0) * 1000:.0f} ms median"
    if not ctx.options.record:
        return text
    ctx.window.stop_recording()
    path = ctx.options.out / RECORDING_FILE
    fields = "format=duration,size:stream=codec_name,width,height"
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", fields, "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60.0,
    )
    found = json.loads(probe.stdout or "{}")
    streams = found.get("streams") or [{}]
    rec.require("the recording can be played", streams[0].get("codec_name") == "h264", path.name)
    ctx.files[RECORDING_FILE] = RECORDING_FILE
    duration = rec.number("recording_length", float(found["format"]["duration"]), "s")
    size = int(found["format"]["size"])
    rec.number("recording_size", size, "byte")
    rec.require(
        "the recording is small enough to share",
        size <= _LARGEST_RECORDING_BYTES,
        f"{size / 1e6:.1f} MB",
    )
    return f"{RECORDING_FILE}, {duration:.0f} s, {size / 1e6:.1f} MB, real time; {text}"
