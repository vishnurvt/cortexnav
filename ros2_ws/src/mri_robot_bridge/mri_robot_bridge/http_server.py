# Copyright 2026 CortexNav contributors
# SPDX-License-Identifier: Apache-2.0
"""Loopback HTTP server of the robot bridge adapter (API v1).

Standard-library ``http.server`` with one thread per connection. The server binds to
127.0.0.1 only; the address is a constant, not a setting.

Routes:
    GET  /v1/health
    GET  /v1/state
    GET  /v1/robot_model
    PUT  /v1/scene
    POST /v1/plans
    POST /v1/plans/{plan_id}/execute
    POST /v1/stop
    GET  /v1/events?after=<seq>&timeout_s=<s>
"""

from __future__ import annotations

import json
import math
import re
import sys
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

import rclpy
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor

from . import errors, validation
from .adapter import BridgeAdapter
from .errors import ApiError

BIND_ADDRESS = "127.0.0.1"

_EXECUTE_PATH = re.compile(r"^/v1/plans/([^/]+)/execute$")

Response = tuple[int, dict[str, Any]]


def finite_json(value: Any) -> Any:
    """Copy of a JSON-like value with every non-finite number replaced by ``None``.

    JSON has no NaN or infinity. A response never carries one; a value that cannot be
    expressed is reported as null.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    return value


class _Handler(BaseHTTPRequestHandler):
    """Routes one request to the adapter and writes a JSON response."""

    protocol_version = "HTTP/1.1"
    server_version = "CortexNavRobotBridge/1"
    adapter: BridgeAdapter

    # -- plumbing

    def log_message(self, format: str, *args: Any) -> None:
        self.adapter.get_logger().debug("http " + (format % args))

    def _send(
        self, status: int, body: dict[str, Any], extra_headers: dict[str, str] | None = None
    ) -> None:
        try:
            text = json.dumps(body, allow_nan=False, separators=(",", ":"))
        except ValueError:
            self.adapter.get_logger().warning(
                f"non-finite number in the response to {self.command} {self.path}; sent as null"
            )
            text = json.dumps(finite_json(body), allow_nan=False, separators=(",", ":"))
        payload = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        for name, value in (extra_headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    def _read_body(self) -> bytes:
        length_text = self.headers.get("Content-Length")
        if length_text is None:
            return b""
        try:
            length = int(length_text)
        except ValueError as error:
            raise ApiError(
                errors.INVALID_INPUT, "Content-Length is not a number", "body"
            ) from error
        if length < 0:
            raise ApiError(errors.INVALID_INPUT, "Content-Length is negative", "body")
        if length > validation.MAX_BODY_BYTES:
            # The body is not read, so the connection cannot be reused.
            self.close_connection = True
            raise ApiError(
                errors.PAYLOAD_TOO_LARGE,
                f"the request body is {length} bytes; the limit is {validation.MAX_BODY_BYTES}",
                "body",
            )
        return self.rfile.read(length)

    def _json_body(self, required: bool) -> dict[str, Any]:
        raw = self._read_body()
        if not raw.strip():
            if required:
                raise ApiError(errors.INVALID_INPUT, "a JSON request body is required", "body")
            return {}
        return validation.parse_json_object(raw)

    # -- routing

    def _routes(self, path: str) -> dict[str, Callable[[], Response]]:
        """Handlers by HTTP method for a path; empty when the path is unknown."""
        adapter = self.adapter
        query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
        if path == "/v1/health":
            return {"GET": lambda: (200, adapter.health())}
        if path == "/v1/state":
            return {"GET": lambda: (200, adapter.state())}
        if path == "/v1/robot_model":
            return {"GET": lambda: (200, adapter.robot_model())}
        if path == "/v1/events":
            return {"GET": lambda: (200, adapter.events(*validation.events_query(query)))}
        if path == "/v1/scene":
            return {
                "PUT": lambda: (
                    200,
                    adapter.set_scene(validation.scene_request(self._json_body(True))),
                )
            }
        if path == "/v1/plans":
            return {
                "POST": lambda: (200, adapter.plan(validation.plan_request(self._json_body(True))))
            }
        if path == "/v1/stop":
            return {"POST": self._stop}
        match = _EXECUTE_PATH.match(path)
        if match:
            plan_id = match.group(1)
            return {"POST": lambda: self._execute(plan_id)}
        return {}

    def _stop(self) -> Response:
        result = self.adapter.stop(validation.stop_request(self._json_body(False)))
        return (202 if result["accepted"] else 200, result)

    def _execute(self, plan_id: str) -> Response:
        body = self._json_body(False)
        if body:
            raise ApiError(errors.INVALID_INPUT, "this request takes no body", "body")
        if not validation.IDENTIFIER.match(plan_id):
            raise ApiError(
                errors.INVALID_INPUT, "the plan id in the path is not a valid identifier", "plan_id"
            )
        return (202, self.adapter.execute(plan_id))

    def _dispatch(self) -> None:
        try:
            path = urlsplit(self.path).path
            routes = self._routes(path)
            if not routes:
                self._read_body()
                raise ApiError(errors.NOT_FOUND, f"there is no resource at {path}", "path")
            handler = routes.get(self.command)
            if handler is None:
                self._read_body()
                error = ApiError(
                    errors.METHOD_NOT_ALLOWED,
                    f"{self.command} is not supported for {path}; use {', '.join(sorted(routes))}",
                    "method",
                )
                self._send(error.status, error.body(), {"Allow": ", ".join(sorted(routes))})
                return
            status, body = handler()
            self._send(status, body)
        except ApiError as error:
            self._send(error.status, error.body())
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as error:
            self.adapter.get_logger().error(
                f"unhandled error for {self.command} {self.path}: {error!r}"
            )
            failure = ApiError(
                errors.INTERNAL_ERROR,
                f"the adapter failed to handle the request: {error}",
                "adapter",
            )
            try:
                self._send(failure.status, failure.body())
            except OSError:
                self.close_connection = True

    do_GET = _dispatch
    do_PUT = _dispatch
    do_POST = _dispatch
    do_DELETE = _dispatch
    do_PATCH = _dispatch
    do_HEAD = _dispatch
    do_OPTIONS = _dispatch


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> int:
    """Run the adapter node and its HTTP server until the process is told to stop."""
    rclpy.init()
    adapter = BridgeAdapter()
    handler = type("BoundHandler", (_Handler,), {"adapter": adapter})
    try:
        server = _Server((BIND_ADDRESS, adapter.port), handler)
    except OSError as error:
        adapter.get_logger().fatal(
            f"cannot listen on {BIND_ADDRESS}:{adapter.port}: {error}. Another robot stack may "
            "be running; stop it with scripts/robot_down.sh."
        )
        adapter.destroy_node()
        rclpy.shutdown()
        return 1

    http_thread = threading.Thread(target=server.serve_forever, name="http", daemon=True)
    http_thread.start()
    adapter.get_logger().info(
        f"robot bridge adapter listening on http://{BIND_ADDRESS}:{adapter.port}/v1"
    )

    executor = MultiThreadedExecutor(num_threads=8)
    executor.add_node(adapter)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        server.shutdown()
        server.server_close()
        executor.shutdown()
        adapter.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
