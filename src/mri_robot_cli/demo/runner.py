"""Runs the demonstration's steps, one at a time or all together, and writes the summary.

:data:`STEPS` is the list of named steps in order. A front end makes a :class:`DemoSession`,
calls :meth:`DemoSession.run_step` for one step after the other, shows each
:class:`~mri_robot_cli.demo.results.StepResult`, and ends with :meth:`DemoSession.finish`.
:meth:`DemoSession.run_all` does the same without a pause. Between two steps the service
and the robot stack are running and ``session.context`` holds their addresses and the
project id, so a front end can show or drive the same project meanwhile.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

from mri_robot_cli.demo import steps_data, steps_live, window
from mri_robot_cli.demo.context import (
    DemoBlockedError,
    DemoContext,
    DemoOptions,
    StepSkippedError,
)
from mri_robot_cli.demo.interrupts import DemoInterruptedError, InterruptGuard
from mri_robot_cli.demo.manifest import load_demo_manifest
from mri_robot_cli.demo.processes import RobotStack, ServiceProcess
from mri_robot_cli.demo.results import (
    SUMMARY_FILE,
    DemoSummary,
    PathScrubber,
    ProcessRecord,
    ProjectRecord,
    StepRecorder,
    StepResult,
    StepStatus,
    write_json,
)
from mri_robot_core.clock import monotonic_ns, ns_to_s, utc_now_iso
from mri_robot_core.errors import CortexNavError, ErrorCode

__all__ = [
    "PROJECT_MANIFEST_FILE",
    "STEPS",
    "WINDOW_STEPS",
    "DemoSession",
    "DemoStep",
]

PROJECT_MANIFEST_FILE: Final = "demo_project/manifest.json"
_STATEMENT: Final = (
    "End-to-end run on generated phantom images, a synthetic camera and simulated robot "
    "hardware. Research software; not a medical device."
)
_ENDINGS: Final = {
    StepStatus.FAILED,
    StepStatus.BLOCKED,
    StepStatus.INTERRUPTED,
}


@dataclass(frozen=True)
class DemoStep:
    """One named step: ``run`` returns the line that says what was found."""

    id: str
    title: str
    run: Callable[[DemoContext, StepRecorder], str]


STEPS: Final[tuple[DemoStep, ...]] = (
    DemoStep("prerequisites", "Check the prerequisites", steps_data.check_prerequisites),
    DemoStep("service", "Start the service", steps_data.start_service),
    DemoStep("robot_stack", "Start the simulated robot", steps_data.start_robot_stack),
    DemoStep("fixtures", "Prepare the phantom images", steps_data.prepare_fixtures),
    DemoStep("import", "Import both volumes", steps_data.import_volumes),
    DemoStep("fiducials", "Refine and pair the fiducials", steps_data.refine_fiducials),
    DemoStep("point_registration", "Register image to phantom", steps_data.register_points),
    DemoStep("image_registration", "Register the second image", steps_data.register_images),
    DemoStep("targets", "Place the targets", steps_data.place_targets),
    DemoStep("tracking", "Track the phantom", steps_live.track_phantom),
    DemoStep("navigation", "Read the frame chain", steps_live.navigate),
    DemoStep("first_motion", "Plan and execute", steps_live.move_to_target),
    DemoStep("stale_plan", "Refuse a stale plan", steps_live.refuse_stale_plan),
    DemoStep("stop_motion", "Stop a motion", steps_live.stop_a_motion),
    DemoStep("final_motion", "Plan again and finish", steps_live.move_to_target_again),
    DemoStep("rviz_capture", "Capture RViz", steps_live.capture_rviz),
    DemoStep("persistence", "Restart and reopen", steps_live.reopen_project),
    DemoStep("report", "Render the report", steps_live.make_report),
)


def _with_window(steps: tuple[DemoStep, ...]) -> tuple[DemoStep, ...]:
    """The same steps with those that open the Slicer window, picture it and end it."""
    following = {
        "fixtures": DemoStep("window", "Open the Slicer window", window.open_window),
        "rviz_capture": DemoStep("window_capture", "Capture Slicer", window.capture_window),
        "report": DemoStep("recording", "Measure and end the recording", window.finish_recording),
    }
    found: list[DemoStep] = []
    for step in steps:
        found.append(step)
        if step.id in following:
            found.append(following[step.id])
    return tuple(found)


WINDOW_STEPS: Final = _with_window(STEPS)
"""The steps of the interactive form."""


class DemoSession:
    """One run of the demonstration."""

    def __init__(
        self,
        options: DemoOptions,
        guard: InterruptGuard,
        *,
        steps: tuple[DemoStep, ...] | None = None,
        note: Callable[[str], None] = lambda _message: None,
    ) -> None:
        """Read the manifest and clear the previous run's files from the output directory.

        ``steps`` are those of the form in ``options`` unless others are given.

        Raises ``CortexNavError`` when the manifest cannot be used.
        """
        manifest, self._manifest_sha256 = load_demo_manifest(options.manifest_path)
        options = replace(options, home=options.home.absolute(), out=options.out.absolute())
        interactive = options.form == "interactive"
        self.steps = steps or (WINDOW_STEPS if interactive else STEPS)
        self.context = DemoContext(
            options=options,
            manifest=manifest,
            guard=guard,
            service=ServiceProcess(options.home, guard),
            stack=RobotStack(options.checkout, options.home, guard),
            note=note,
            files={steps_live.CAPTURE_FILE: None, PROJECT_MANIFEST_FILE: None},
        )
        if interactive:
            self.context.slicer = window.DemoWindow(
                options.checkout, options.home, options.out, guard
            )
            for name in (window.WINDOW_FILE, window.TIMING_FILE, window.RECORDING_FILE):
                self.context.files[name] = None
        self.results: dict[str, StepResult] = {}
        self._guard = guard
        self._started_utc = utc_now_iso()
        self._started_ns = monotonic_ns()
        self._processes: dict[str, ProcessRecord] = {}
        options.out.mkdir(parents=True, exist_ok=True)
        for name in (SUMMARY_FILE, *self.context.files):
            (options.out / name).unlink(missing_ok=True)

    # ------------------------------------------------------------------ steps

    @property
    def ending(self) -> StepResult | None:
        """The step that ended the run early, if one did."""
        return next((r for r in self.results.values() if r.status in _ENDINGS), None)

    def next_step(self) -> DemoStep | None:
        """The step that comes next, or ``None`` after the last one or an early end."""
        if self.ending is not None:
            return None
        return next((step for step in self.steps if step.id not in self.results), None)

    def run_step(self) -> StepResult:
        """Run the next step and return its result. A failure is a result, not an exception."""
        step = self.next_step()
        if step is None:
            raise CortexNavError(
                ErrorCode.INVALID_STATE, "The demonstration has no step left to run.", "demo"
            )
        recorder = StepRecorder(step.id, step.title, self.context.manifest.repeat_tolerances)
        error: CortexNavError | None = None
        self._announce(step)
        try:
            message = step.run(self.context, recorder)
            status = StepStatus.SUCCEEDED
        except StepSkippedError as exc:
            status, message = StepStatus.SKIPPED, str(exc)
        except DemoBlockedError as exc:
            status, message = StepStatus.BLOCKED, str(exc)
        except (DemoInterruptedError, KeyboardInterrupt) as exc:
            status, message = StepStatus.INTERRUPTED, str(exc) or "interrupted"
        except CortexNavError as exc:
            status, message, error = StepStatus.FAILED, exc.message, exc
        except Exception as exc:
            if os.environ.get("CORTEXNAV_TRACEBACK") == "1":
                raise
            message = f"Unexpected {type(exc).__name__}: {exc}"
            status = StepStatus.FAILED
            error = CortexNavError(ErrorCode.INTERNAL, message, f"demo:{step.id}")
        result = recorder.finish(status, message, error)
        self.results[step.id] = result
        return result

    def _announce(self, step: DemoStep) -> None:
        """Name the step on the private screen, so that a viewer can follow the recording."""
        slicer = self.context.slicer
        if slicer is not None and slicer.private and slicer.pid is not None:
            number = self.steps.index(step) + 1
            with contextlib.suppress(CortexNavError):
                slicer.ask("caption", text=f"{number}/{len(self.steps)}  {step.title}")

    def run_all(self, show: Callable[[StepResult], None] = lambda _result: None) -> None:
        """Run every step that is left, until one fails; ``show`` gets each result."""
        while (step := self.next_step()) is not None:
            try:
                show(self.run_step())
            except DemoInterruptedError as exc:
                # The signal came between two steps, or while a result was shown.
                following = self.next_step()
                interrupted = step if following is None else following
                recorder = StepRecorder(
                    interrupted.id, interrupted.title, self.context.manifest.repeat_tolerances
                )
                self.results[interrupted.id] = recorder.finish(StepStatus.INTERRUPTED, str(exc))

    # ------------------------------------------------------------------ the end

    def finish(self) -> DemoSummary:
        """Stop what this run started, export the project manifest and write the summary.

        With ``keep_running`` the processes of a run that succeeded are left running.
        Signals are only noted from here on.
        """
        self._guard.ignore()
        complete = self.ending is None and self.next_step() is None
        problems: list[str] = []
        keep = complete and self.context.options.keep_running
        for what, action in (
            ("stopping the motion", self.context.stop_motion),
            ("the service", lambda: self._end_service(keep)),
            ("the robot stack", lambda: self._end_stack(keep)),
            ("the Slicer window", lambda: self._end_window(keep)),
            ("closing the connections", self._close_clients),
        ):
            try:
                action()
            except Exception as exc:
                problems.append(f"{what}: {exc}")
        project = None
        try:
            project = self._export_project()
        except Exception as exc:
            problems.append(f"exporting the project manifest: {exc}")
        summary = self._summary(complete, project, problems)
        write_json(self.context.options.out / SUMMARY_FILE, summary.to_json())
        return summary

    def _close_clients(self) -> None:
        if self.context.client is not None:
            self.context.client.close()
        if self.context.bridge is not None:
            self.context.bridge.close()

    def _end_service(self, keep: bool) -> None:
        service = self.context.service
        ours = service.started_here
        if not ours and service.pid is None:
            return
        record = ProcessRecord(
            name="service",
            started_by_demo=ours,
            pid=service.pid,
            port=service.port,
            stopped=False,
            note="" if ours else "It was running before and was left running.",
        )
        self._processes["service"] = record
        if ours and not keep:
            code = service.stop()
            record.stopped = True
            record.note = f"Stopped with exit code {code}."
        elif ours:
            record.note = "Left running on request."

    def _end_stack(self, keep: bool) -> None:
        stack, options = self.context.stack, self.context.options
        if options.bridge_url is not None:
            return
        ours, seen = stack.started_here, stack.record
        if not ours and seen is None:
            return
        port = seen.port if seen is not None else 0
        record = ProcessRecord(
            name="robot_stack",
            started_by_demo=ours,
            pid=None if seen is None else seen.pgid,
            port=port,
            ros_domain_id=None if seen is None else seen.domain,
            display=None if seen is None or not seen.rviz else seen.display,
            stopped=False,
            note="" if ours else "It was running before and was left running.",
        )
        self._processes["robot_stack"] = record
        if ours and not keep:
            stack.stop()
            record.stopped = True
            record.note = "Stopped with scripts/robot_down.sh."
        elif ours:
            record.note = "Left running on request."

    def _end_window(self, keep: bool) -> None:
        slicer = self.context.slicer
        if slicer is None or not slicer.started_here:
            return
        record = ProcessRecord(
            name="slicer",
            started_by_demo=True,
            pid=slicer.pid,
            port=None,
            display=slicer.display,
            stopped=False,
            note="Left running on request.",
        )
        self._processes["slicer"] = record
        if keep:
            slicer.stop_recording()
            return
        slicer.close()
        record.stopped = True
        record.note = "Closed."

    def _scrubber(self) -> PathScrubber:
        options = self.context.options
        return PathScrubber(
            [
                ("$CORTEXNAV_HOME", options.home),
                ("<output>", options.out),
                ("<fixtures>", options.data_dir),
                ("<repository>", options.checkout),
                ("<repository>", Path(__file__).parents[3]),
                ("~", Path.home()),
            ]
        )

    def _export_project(self) -> ProjectRecord | None:
        """Copy the project's manifest, and nothing else of the project, to the output."""
        ctx = self.context
        if ctx.project_dir is None:
            return None
        data = (ctx.project_dir / "manifest.json").read_bytes()
        document, shortened = self._scrubber().document(json.loads(data))
        write_json(ctx.options.out / PROJECT_MANIFEST_FILE, document)
        ctx.files[PROJECT_MANIFEST_FILE] = PROJECT_MANIFEST_FILE
        return ProjectRecord(
            id=ctx.project_id,
            location=str(ctx.project_dir),
            manifest_file=PROJECT_MANIFEST_FILE,
            manifest_sha256=hashlib.sha256(data).hexdigest(),
            shortened_paths=shortened,
        )

    def _overall(self, complete: bool, problems: list[str]) -> tuple[StepStatus, str]:
        ending = self.ending
        if ending is not None:
            return ending.status, f"{ending.title}: {ending.message}"
        if not complete:
            return StepStatus.INTERRUPTED, "The run was ended before its last step."
        if problems:
            return StepStatus.FAILED, "Every step succeeded, but the clean-up did not."
        skipped = [r.title for r in self.results.values() if r.status is StepStatus.SKIPPED]
        done = len(self.results) - len(skipped)
        note = f"; skipped: {', '.join(skipped)}" if skipped else ""
        return StepStatus.SUCCEEDED, f"{done} of {len(self.steps)} steps succeeded{note}."

    def _summary(
        self, complete: bool, project: ProjectRecord | None, problems: list[str]
    ) -> DemoSummary:
        ctx = self.context
        status, message = self._overall(complete, problems)
        results = [
            self.results.get(step.id)
            or StepResult(id=step.id, title=step.title, status=StepStatus.NOT_RUN)
            for step in self.steps
        ]
        ports = {name: record.port for name, record in self._processes.items() if record.port}
        if ctx.bridge is not None:
            ports["robot_stack"] = int(ctx.bridge.base_url.rsplit(":", 1)[1])
        summary = DemoSummary(
            statement=_STATEMENT,
            form=ctx.options.form,
            status=status,
            failed_step=None if self.ending is None else self.ending.id,
            message=message,
            started_utc=self._started_utc,
            finished_utc=utc_now_iso(),
            duration_s=ns_to_s(monotonic_ns() - self._started_ns),
            demo_manifest={
                "id": ctx.manifest.id,
                "revision": ctx.manifest.revision,
                "file": ctx.options.manifest_path.name,
                "sha256": self._manifest_sha256,
            },
            # In the window the service chooses the seeds and stores them with each result.
            seeds={} if ctx.options.form == "interactive" else ctx.manifest.seeds(),
            input_sha256=ctx.input_sha256,
            versions=ctx.versions,
            ports=ports,
            processes=list(self._processes.values()),
            project=project,
            files=ctx.files,
            steps=results,
            cleanup_problems=problems,
        )
        document, _shortened = self._scrubber().document(summary.to_json())
        return DemoSummary.model_validate(document)
