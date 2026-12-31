"""``cortexnav demo``: the whole workflow end to end, through the real processes."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Final

import typer

from mri_robot_cli.checkout import find_checkout, installed_checkout, location
from mri_robot_cli.console import EXIT_ERROR, JsonOption, emit, error_lines, handled, note
from mri_robot_core.errors import CortexNavError, ErrorCode

__all__ = ["EXIT_BLOCKED", "demo_command"]

EXIT_BLOCKED: Final = 69
"""A prerequisite is missing, so the demonstration did not start (``EX_UNAVAILABLE``)."""


def _checkout() -> Path:
    root = find_checkout() or installed_checkout()
    if root is None:
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            "The demonstration uses the manifests and the robot scripts of a CortexNav source "
            "checkout, and neither the working directory nor the installed package belongs to "
            "one.",
            "checkout",
            recoverable=True,
            action="Run the command inside the CortexNav repository.",
        )
    return root


def demo_command(
    interactive: Annotated[
        bool,
        typer.Option(
            "--interactive/--headless",
            help="Work through the 3D Slicer module, with RViz beside it, or run without any "
            "window (the default).",
        ),
    ] = False,
    record: Annotated[
        bool,
        typer.Option(
            "--record",
            help="Run the windows on a private screen and film them (implies --interactive).",
        ),
    ] = False,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Folder for the summary; artifacts/evidence by default."),
    ] = None,
    home: Annotated[
        Path | None,
        typer.Option("--home", help="State directory (CORTEXNAV_HOME) for this run."),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Folder of the phantom images; fixtures/generated."),
    ] = None,
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", help="Inputs, poses, seeds and limits of the run."),
    ] = None,
    service_port: Annotated[
        int | None,
        typer.Option("--service-port", min=1, max=65535, help="Port of the service."),
    ] = None,
    bridge_port: Annotated[
        int | None,
        typer.Option("--bridge-port", min=1, max=65535, help="Port of the robot bridge."),
    ] = None,
    domain: Annotated[
        int | None,
        typer.Option("--domain", min=0, max=101, help="ROS domain of the robot stack."),
    ] = None,
    bridge_url: Annotated[
        str | None,
        typer.Option(
            "--bridge-url",
            help="Use the robot bridge that runs at this loopback address; no robot stack is "
            "started or stopped.",
        ),
    ] = None,
    keep_running: Annotated[
        bool,
        typer.Option("--keep-running", help="Leave everything running at the end."),
    ] = False,
    json_mode: JsonOption = False,
) -> None:
    """Run the whole workflow end to end and write a summary of what was measured.

    Starts the service and the simulated robot when they are not running, imports two
    phantom images, registers them, tracks the phantom, plans and executes real motions,
    refuses a stale plan, stops a motion, restarts the service and renders the report.
    With --interactive the user's part is done with the controls of the Slicer module.
    What the command started is stopped at the end. Exit codes: 0 when every step
    succeeded, 1 when a step failed or the run was interrupted, 69 when a prerequisite is
    missing.
    """
    with handled(json_mode):
        # The service's packages are loaded only here, so other commands start without them.
        from mri_robot_cli.demo.context import DemoOptions
        from mri_robot_cli.demo.interrupts import InterruptGuard
        from mri_robot_cli.demo.manifest import DEMO_MANIFEST_NAME
        from mri_robot_cli.demo.results import SUMMARY_FILE, StepResult, StepStatus
        from mri_robot_cli.demo.runner import DemoSession

        checkout = _checkout()
        state = home if home is not None else location("CORTEXNAV_HOME", root=checkout).path
        if state is None:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                "No state directory is configured.",
                "CORTEXNAV_HOME",
                action="Set CORTEXNAV_HOME or name a folder with --home.",
            )
        manifests = checkout / "fixtures" / "manifests"
        options = DemoOptions(
            checkout=checkout,
            home=state,
            out=out or checkout / "artifacts" / "evidence",
            data_dir=(data_dir or checkout / "fixtures" / "generated").absolute(),
            manifests_dir=manifests,
            manifest_path=manifest or manifests / DEMO_MANIFEST_NAME,
            service_port=service_port,
            bridge_port=bridge_port,
            ros_domain=domain,
            bridge_url=bridge_url,
            keep_running=keep_running,
            form="interactive" if interactive or record else "headless",
            record=record,
        )

        def show(result: StepResult) -> None:
            if not json_mode:
                number = len(session.results)
                typer.echo(
                    f"[{number:2}/{len(session.steps)}] {result.title}: {result.status.value} "
                    f"({result.duration_s or 0:.1f} s) - {result.message}"
                )

        with InterruptGuard(lambda message: note(json_mode, message)) as guard:
            session = DemoSession(options, guard, note=lambda message: note(json_mode, message))
            try:
                session.run_all(show)
            finally:
                summary = session.finish()
        blocked = summary.status is StepStatus.BLOCKED
        if blocked:
            for reason in summary.step("prerequisites").message.splitlines():
                typer.echo(f"blocked: {reason}", err=True)
        lines = [f"{summary.status.value}: {summary.message}"]
        if summary.failed_step is not None and not blocked:
            error = summary.step(summary.failed_step).error
            if error is not None:
                lines += error_lines(CortexNavError.from_dict(error))
        lines += [f"clean-up problem: {problem}" for problem in summary.cleanup_problems]
        if keep_running:
            lines += [
                f"left running: {process.name} on "
                + (f"display {process.display}" if process.port is None else f"port {process.port}")
                for process in summary.processes
                if process.started_by_demo and not process.stopped
            ]
        lines.append(f"summary: {options.out / SUMMARY_FILE}")
        emit(json_mode, summary.to_json(), lines)
        if blocked:
            raise typer.Exit(EXIT_BLOCKED)
        if summary.status is not StepStatus.SUCCEEDED:
            raise typer.Exit(EXIT_ERROR)
