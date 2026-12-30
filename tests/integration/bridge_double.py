"""A local stand-in for the robot bridge's HTTP adapter, used to test the bridge client.

It is a real HTTP server on a loopback port. Its answers are the documents recorded in the
interface file ``interfaces/robot_bridge_v1.yaml``, and it follows that interface's rules for
scene revisions, stored plans, executing and stopping. It plans and moves nothing: a "plan"
is the recorded plan document under the requested id, and a target more than
``REACH_LIMIT_M`` from the base is refused with the recorded "beyond reach" document.

Tests can make the next answer of an operation misbehave with :meth:`BridgeDouble.fault`.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import socket
import threading
from collections import defaultdict, deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import yaml

CONTRACT_PATH = Path(__file__).resolve().parents[2] / "interfaces" / "robot_bridge_v1.yaml"
REACH_LIMIT_M = 1.3
_EXECUTE_PATH = re.compile(r"^/v1/plans/([^/]+)/execute$")
_ROUTES = {
    ("GET", "/v1/health"): "getHealth",
    ("GET", "/v1/state"): "getState",
    ("GET", "/v1/robot_model"): "getRobotModel",
    ("PUT", "/v1/scene"): "putScene",
    ("POST", "/v1/plans"): "createPlan",
    ("POST", "/v1/stop"): "stopMotion",
    ("GET", "/v1/events"): "getEvents",
}


def load_contract() -> dict[str, Any]:
    """Return the interface file as a document."""
    return yaml.safe_load(CONTRACT_PATH.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Received:
    """One request as the double received it."""

    operation: str
    method: str
    path: str
    query: dict[str, str]
    body: Any
    headers: dict[str, str]


class BridgeDouble:
    """The stand-in server. Start it, point a client at :attr:`url`, close it."""

    def __init__(self) -> None:
        self.contract = load_contract()
        self._examples = self.contract["components"]["examples"]
        self._lock = threading.Condition()
        self._closing = threading.Event()
        self._faults: dict[str, deque[tuple[Any, ...]]] = defaultdict(deque)
        self.received: list[Received] = []
        self.health_document = self.example("HealthReady")
        self.scene_revision: str | None = None
        self._scene_content: str | None = None
        self.plans: dict[str, dict[str, Any]] = {}
        self.execution_state = "READY"
        self.active_plan_id: str | None = None
        self.events: list[dict[str, Any]] = []
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.02},
            name="bridge-double",
            daemon=True,
        )

    # ------------------------------------------------------------------ control

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def start(self) -> BridgeDouble:
        self._thread.start()
        return self

    def close(self) -> None:
        self._closing.set()
        with self._lock:
            self._lock.notify_all()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=10)

    def example(self, name: str) -> Any:
        """A copy of a recorded document of the interface file."""
        return copy.deepcopy(self._examples[name]["value"])

    def fault(self, operation: str, kind: str, *arguments: Any) -> None:
        """Make the next answer of ``operation`` misbehave, once.

        ``("hang", seconds)`` answers late, ``("drop",)`` closes the connection without an
        answer, ``("raw", status, bytes)`` sends those bytes, ``("document", status, object)``
        sends that JSON.
        """
        self._faults[operation].append((kind, *arguments))

    def count(self, operation: str) -> int:
        """How many requests of ``operation`` arrived."""
        return sum(1 for item in self.received if item.operation == operation)

    def finish_execution(self, state: str = "SUCCEEDED") -> None:
        """End the running execution as the robot reaching the end of its trajectory would."""
        with self._lock:
            self._emit("EXECUTION_FINISHED", state, self.active_plan_id, "execution finished")
            self.execution_state = state
            self.active_plan_id = None

    def emit(self, event_type: str, message: str) -> int:
        """Add an event, waking any long-poll. Returns its sequence number."""
        with self._lock:
            return self._emit(event_type, self.execution_state, self.active_plan_id, message)

    def _emit(self, event_type: str, state: str, plan_id: str | None, message: str) -> int:
        event = self.example("EventsOfAStoppedExecution")["events"][0]
        event.update(
            seq=len(self.events) + 1,
            type=event_type,
            state=state,
            previous_state=self.execution_state,
            plan_id=plan_id,
            scene_revision=self.scene_revision,
            message=message,
            bridge_seq=len(self.events) + 1,
        )
        self.events.append(event)
        self._lock.notify_all()
        return event["seq"]

    # ------------------------------------------------------------------ operations

    def answer(self, operation: str, received: Received) -> tuple[int, Any]:
        """Return the status and document for one request, following the interface."""
        with self._lock:
            return getattr(self, f"_{operation}")(received)

    def _getHealth(self, _received: Received) -> tuple[int, Any]:
        return 200, self.health_document

    def _getState(self, _received: Received) -> tuple[int, Any]:
        state = self.example("StateStopped")
        state["scene_loaded"] = self.scene_revision is not None
        state["scene_revision"] = self.scene_revision
        state["stored_plan_ids"] = list(self.plans)
        state["execution"]["state"] = self.execution_state
        state["execution"]["active_plan_id"] = self.active_plan_id
        state["latest_event_seq"] = len(self.events)
        return 200, state

    def _getRobotModel(self, _received: Received) -> tuple[int, Any]:
        return 200, self.example("RobotModel")

    def _putScene(self, received: Received) -> tuple[int, Any]:
        if self.execution_state == "EXECUTING":
            return 409, self.example("SceneBusy")
        revision = received.body["scene_revision"]
        content = json.dumps(received.body["objects"], sort_keys=True)
        if revision == self.scene_revision and content != self._scene_content:
            refusal = self.example("SceneRevisionReused")
            refusal["scene_revision"] = self.scene_revision
            return 400, refusal
        changed = revision != self.scene_revision
        invalidated = list(self.plans) if changed else []
        if changed:
            self.plans.clear()
            self.scene_revision, self._scene_content = revision, content
            self._emit("SCENE_APPLIED", self.execution_state, None, f"scene {revision} applied")
        return 200, {
            "scene_revision": revision,
            "applied": True,
            "changed": changed,
            "object_ids": [item["id"] for item in received.body["objects"]],
            "invalidated_plan_ids": invalidated,
            "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
        }

    def _createPlan(self, received: Received) -> tuple[int, Any]:
        body = received.body
        if self.execution_state == "EXECUTING":
            return 409, self.example("PlanBusy")
        wanted = body.get("scene_revision")
        if wanted is not None and wanted != self.scene_revision:
            return 409, self.example("PlanSceneMismatch")
        plan_id = body.get("plan_id") or f"plan-{len(self.plans) + 1:06d}"
        if plan_id in self.plans:
            return 400, _error("INVALID_INPUT", f"the plan id '{plan_id}' is in use", "plan_id")
        translation = [row[3] for row in body["target"]["matrix"][:3]]
        if math.dist(translation, (0.0, 0.0, 0.0)) > REACH_LIMIT_M:
            return 422, self.example("PlanBeyondReach")
        plan = self.example("Planned")
        plan["plan_id"] = plan_id
        plan["scene_revision"] = self.scene_revision or plan["scene_revision"]
        plan["target"]["matrix"] = body["target"]["matrix"]
        for name in plan["parameters"]:
            plan["parameters"][name] = body.get(name, plan["parameters"][name])
        self.plans[plan_id] = plan
        self._emit("PLAN_CREATED", self.execution_state, plan_id, "plan stored")
        return 200, plan

    def _executePlan(self, received: Received) -> tuple[int, Any]:
        plan_id = _EXECUTE_PATH.match(received.path).group(1)
        if self.execution_state == "EXECUTING":
            return 409, self.example("ExecuteBusy")
        if plan_id not in self.plans:
            refusal = self.example("ExecuteUnknownPlan")
            refusal["plan_id"] = plan_id
            refusal["state"] = self.execution_state
            return 404, refusal
        self._emit("EXECUTION_STARTED", "EXECUTING", plan_id, "trajectory handed to MoveIt")
        self.execution_state, self.active_plan_id = "EXECUTING", plan_id
        started = self.example("ExecuteStarted")
        started["plan_id"] = plan_id
        return 202, started

    def _stopMotion(self, received: Received) -> tuple[int, Any]:
        if isinstance(received.body, dict) and not isinstance(received.body.get("reason", ""), str):
            return 400, self.example("StopInvalid")
        if self.execution_state != "EXECUTING":
            idle = self.example("StopIdle")
            idle["state"] = self.execution_state
            return 200, idle
        accepted = self.example("StopAccepted")
        accepted["active_plan_id"] = self.active_plan_id
        reason = (received.body or {}).get("reason", "stop requested")
        self._emit("STOP_REQUESTED", "STOPPING", self.active_plan_id, reason)
        self._emit("EXECUTION_FINISHED", "STOPPED", self.active_plan_id, "stopped on request")
        self.execution_state, self.active_plan_id = "STOPPED", None
        return 202, accepted

    def _getEvents(self, received: Received) -> tuple[int, Any]:
        try:
            after = int(received.query.get("after", "0"))
            timeout_s = float(received.query.get("timeout_s", "0"))
        except ValueError:
            return 400, self.example("EventsBadCursor")
        self._lock.wait_for(
            lambda: len(self.events) > after or self._closing.is_set(), timeout=timeout_s
        )
        page = self.example("EventsTimedOut")
        page["events"] = [event for event in self.events if event["seq"] > after][:500]
        page["latest_seq"] = len(self.events)
        page["timed_out"] = not page["events"] and timeout_s > 0
        return 200, page

    # ------------------------------------------------------------------ HTTP

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        double = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_arguments: Any) -> None:
                """Keep the test output free of access lines."""

            def do_GET(self) -> None:
                self._serve()

            def do_PUT(self) -> None:
                self._serve()

            def do_POST(self) -> None:
                self._serve()

            def do_DELETE(self) -> None:
                self._serve()

            def _serve(self) -> None:
                parts = urlsplit(self.path)
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                operation = _ROUTES.get((self.command, parts.path))
                if operation is None and self.command == "POST" and _EXECUTE_PATH.match(parts.path):
                    operation = "executePlan"
                received = Received(
                    operation=operation or "unknown",
                    method=self.command,
                    path=parts.path,
                    query={name: values[0] for name, values in parse_qs(parts.query).items()},
                    body=json.loads(raw) if raw else None,
                    headers={name.lower(): value for name, value in self.headers.items()},
                )
                double.received.append(received)
                if operation is None:
                    self._send(404, double.example("NotFound"))
                    return
                fault = double._faults[operation].popleft() if double._faults[operation] else None
                if fault is not None and self._misbehave(fault):
                    return
                status, document = double.answer(operation, received)
                self._send(status, document)

            def _misbehave(self, fault: tuple[Any, ...]) -> bool:
                """Apply a fault. Returns true when the request has been dealt with."""
                kind = fault[0]
                if kind == "hang":
                    double._closing.wait(fault[1])
                    return False
                if kind == "drop":
                    self.connection.shutdown(socket.SHUT_RDWR)
                    self.close_connection = True
                    return True
                if kind == "raw":
                    self._send_bytes(fault[1], fault[2])
                    return True
                self._send(fault[1], fault[2])
                return True

            def _send(self, status: int, document: Any) -> None:
                self._send_bytes(status, json.dumps(document).encode())

            def _send_bytes(self, status: int, body: bytes) -> None:
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    # The client gave up waiting; nothing is left to tell it.
                    self.close_connection = True

        return Handler


def _error(code: str, message: str, affected: str) -> dict[str, Any]:
    return {
        "error": {
            "code": code,
            "message": message,
            "affected": affected,
            "recoverable": True,
            "action": "Correct the request body and send it again.",
        }
    }
