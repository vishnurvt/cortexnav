"""``cortexnav serve``: run the local service.

The service reads its settings from ``CORTEXNAV_*`` environment variables (see
``docs/service.md``). The options of this command set the most common ones for this run;
everything else is taken from the environment unchanged.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

from mri_robot_cli.checkout import location
from mri_robot_cli.console import JsonOption, emit, handled

if TYPE_CHECKING:
    from mri_robot_service.config import Settings

__all__ = ["serve_command", "service_environment", "settings_document"]


def service_environment(
    *,
    home: Path | None = None,
    host: str | None = None,
    port: int | None = None,
    data_roots: list[Path] | None = None,
    bridge_url: str | None = None,
    log_level: str | None = None,
) -> dict[str, str]:
    """Return the environment the service settings are read from.

    It is the process environment with the given options written over the matching
    ``CORTEXNAV_*`` variables. Without ``CORTEXNAV_HOME`` in the environment, the home
    directory comes from ``.env.local`` or the documented default.
    """
    environment = dict(os.environ)
    if home is not None:
        environment["CORTEXNAV_HOME"] = str(home.expanduser().absolute())
    elif not environment.get("CORTEXNAV_HOME"):
        resolved = location("CORTEXNAV_HOME").path
        if resolved is not None:
            environment["CORTEXNAV_HOME"] = str(resolved.absolute())
    if host is not None:
        environment["CORTEXNAV_HOST"] = host
    if port is not None:
        environment["CORTEXNAV_PORT"] = str(port)
    if data_roots:
        environment["CORTEXNAV_DATA_ROOTS"] = os.pathsep.join(
            str(root.expanduser().absolute()) for root in data_roots
        )
    if bridge_url is not None:
        environment["CORTEXNAV_BRIDGE_URL"] = bridge_url
    if log_level is not None:
        environment["CORTEXNAV_LOG_LEVEL"] = log_level.upper()
    return environment


def settings_document(settings: Settings) -> dict[str, Any]:
    """Return the settings a service would start with, as a JSON-ready mapping."""
    document: dict[str, Any] = settings.model_dump(mode="json")
    document["runtime_file"] = str(settings.runtime_path)
    document["logs_dir"] = str(settings.logs_dir)
    return document


def serve_command(
    home: Annotated[
        Path | None,
        typer.Option("--home", help="State directory (CORTEXNAV_HOME) for this run."),
    ] = None,
    host: Annotated[
        str | None,
        typer.Option("--host", help="Address to listen on; loopback unless allowed otherwise."),
    ] = None,
    port: Annotated[
        int | None,
        typer.Option("--port", help="Port to listen on; 0 lets the system choose a free one."),
    ] = None,
    data_root: Annotated[
        list[Path] | None,
        typer.Option(
            "--data-root",
            help="Folder that files may be imported from; may be repeated.",
        ),
    ] = None,
    bridge_url: Annotated[
        str | None,
        typer.Option("--bridge-url", help="Address of the robot bridge, on loopback."),
    ] = None,
    log_level: Annotated[
        str | None,
        typer.Option("--log-level", help="DEBUG, INFO, WARNING, ERROR or CRITICAL."),
    ] = None,
    check: Annotated[
        bool,
        typer.Option(
            "--check",
            help="Validate the settings, print them and stop without starting the service.",
        ),
    ] = False,
    json_mode: JsonOption = False,
) -> None:
    """Run the CortexNav service until it is stopped with Ctrl+C or SIGTERM.

    The service listens on 127.0.0.1:8765 by default and writes its address to
    service.json in the state directory once it is ready. Exit codes: 0 after a clean stop,
    1 when the settings cannot be used or another service holds the state directory, 3 when
    the server could not start (for example because the port is taken).
    """
    with handled(json_mode):
        # The service is loaded only here, so the other commands start without it.
        from mri_robot_service.app import create_app
        from mri_robot_service.config import Settings
        from mri_robot_service.logging_setup import configure_logging
        from mri_robot_service.server import serve
        from mri_robot_service.services import HomeLock

        settings = Settings.from_env(
            service_environment(
                home=home,
                host=host,
                port=port,
                data_roots=data_root,
                bridge_url=bridge_url,
                log_level=log_level,
            )
        )
        if check:
            document = settings_document(settings)
            lines = [f"{key}: {value}" for key, value in document.items()]
            emit(json_mode, document, lines)
            return
        # Fail early and plainly when the state directory is in use.
        probe = HomeLock(settings.lock_path)
        probe.acquire()
        probe.release()
        configure_logging(settings.log_level, settings.logs_dir)
        code = serve(create_app(settings), settings)
    raise typer.Exit(code)
