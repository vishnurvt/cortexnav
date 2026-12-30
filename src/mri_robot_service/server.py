"""Running the application: the web server, its runtime file and a clean shutdown.

Shutdown order, on ``SIGINT`` or ``SIGTERM``:

1. the server stops accepting connections,
2. the job engine stops every job (queued and running jobs become ``INTERRUPTED``; a job
   being cancelled finishes its cancellation) and waits until no worker process is left,
3. open event streams deliver what is stored and end, so their connections can close,
4. requests in flight finish,
5. the state database is closed and the home directory released.

While it runs, the service describes itself in ``CORTEXNAV_HOME/service.json`` (process id,
host, the port actually bound, start time). The file is removed on a clean shutdown.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import threading
from collections.abc import Generator
from pathlib import Path
from typing import Any, Final

import uvicorn
from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool

from mri_robot_core.clock import utc_now_iso
from mri_robot_service.config import Settings
from mri_robot_service.logging_setup import get_logger
from mri_robot_service.services import Services

__all__ = ["EXIT_STARTUP_FAILED", "ServiceServer", "serve"]

EXIT_STARTUP_FAILED: Final = 3

_log = get_logger("service")


def _write_runtime_file(path: Path, content: dict[str, Any]) -> None:
    """Write the runtime file in one step, so a reader never sees half of it."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class ServiceServer(uvicorn.Server):
    """The web server, with the service's runtime file and stream-aware shutdown."""

    def __init__(self, config: uvicorn.Config, app: FastAPI, settings: Settings) -> None:
        super().__init__(config)
        self._application = app
        self._settings = settings
        self.bound_port: int | None = None

    def _services(self) -> Services | None:
        services: Services | None = getattr(self._application.state, "services", None)
        return services

    @contextlib.contextmanager
    def capture_signals(self) -> Generator[None, None, None]:
        """Turn ``SIGINT`` and ``SIGTERM`` into a clean shutdown while the server runs.

        The previous handlers are restored afterwards. The signal is not raised again: a
        shutdown that was asked for and completed is a normal exit with code 0.
        """
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        previous = {
            number: signal.signal(number, self.handle_exit)
            for number in (signal.SIGINT, signal.SIGTERM)
        }
        try:
            yield
        finally:
            for number, handler in previous.items():
                signal.signal(number, handler)

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        """Start the application and the listener, then publish the runtime file."""
        await super().startup(sockets=sockets)
        if self.should_exit or not self.started:
            return
        listeners = [item for server in self.servers for item in server.sockets]
        self.bound_port = listeners[0].getsockname()[1] if listeners else self._settings.port
        _write_runtime_file(
            self._settings.runtime_path,
            {
                "pid": os.getpid(),
                "host": self._settings.host,
                "port": self.bound_port,
                "url": f"http://{self._settings.host}:{self.bound_port}",
                "started_utc": utc_now_iso(),
            },
        )
        _log.info("listening", extra={"host": self._settings.host, "port": self.bound_port})

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        """Stop accepting, stop the jobs, end the event streams, then let the server finish.

        The jobs are stopped while the event streams are still open, so connected clients
        see every job reach its final state before their stream ends.
        """
        for server in self.servers:
            server.close()
        services = self._services()
        if services is not None:
            await run_in_threadpool(services.engine.shutdown)
            services.broker.close()
        try:
            await super().shutdown(sockets=sockets)
        finally:
            with contextlib.suppress(OSError):
                self._settings.runtime_path.unlink()


def serve(app: FastAPI, settings: Settings) -> int:
    """Run ``app`` until the process is asked to stop. Returns the process exit code.

    The exit code is 0 after a clean shutdown and 3 when the application could not start.
    """
    config = uvicorn.Config(
        app,
        host=settings.host,
        port=settings.port,
        log_config=None,
        access_log=False,
        lifespan="on",
        loop="asyncio",
        http="h11",
        ws="none",
        server_header=False,
        timeout_graceful_shutdown=5,
    )
    server = ServiceServer(config, app, settings)
    server.run()
    return 0 if server.started else EXIT_STARTUP_FAILED
