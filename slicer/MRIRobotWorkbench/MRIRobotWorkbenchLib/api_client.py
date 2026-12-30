"""HTTP client of the local CortexNav service, on the standard library only.

Every length that crosses this client is in metres and every angle in radians, exactly as
the service sends and expects them. Conversion to millimetres and degrees happens in
``units`` and ``formatting``, never here.

A request either returns the decoded JSON answer or raises :class:`ApiError`. The error has
the shape of the service's error envelope (code, message, affected object, recoverable
flag, suggested action, details, trace id). Failures that never produced an answer of the
service (nothing listening, no answer in time, an answer that is not the service's) use the
same shape with ``origin == "client"`` and one of the codes below, so the interface shows
every failure the same way.

Requests block the calling thread; call them from a worker thread (see ``tasks``).
"""

from __future__ import annotations

import contextlib
import http.client
import ipaddress
import json
import socket
import threading
import uuid
from typing import Any
from urllib.parse import quote, urlencode, urlsplit

__all__ = [
    "CODE_INVALID_SERVICE_URL",
    "CODE_REQUEST_ABORTED",
    "CODE_SERVICE_BAD_ANSWER",
    "CODE_SERVICE_NO_ANSWER",
    "CODE_SERVICE_UNREACHABLE",
    "DEFAULT_SERVICE_URL",
    "ApiClient",
    "ApiError",
    "error_from_response",
]

DEFAULT_SERVICE_URL = "http://127.0.0.1:8765"

CODE_SERVICE_UNREACHABLE = "SERVICE_UNREACHABLE"
CODE_SERVICE_NO_ANSWER = "SERVICE_NO_ANSWER"
CODE_SERVICE_BAD_ANSWER = "SERVICE_BAD_ANSWER"
CODE_INVALID_SERVICE_URL = "INVALID_SERVICE_URL"
CODE_REQUEST_ABORTED = "REQUEST_ABORTED"

_TRANSPORT_CODES = (CODE_SERVICE_UNREACHABLE, CODE_SERVICE_NO_ANSWER, CODE_SERVICE_BAD_ANSWER)
_START_HINT = (
    "Start the service (python -m mri_robot_service in the project environment) or correct "
    "the address, then choose Reconnect."
)
_MAX_ANSWER_BYTES = 64 * 1024 * 1024


class ApiError(Exception):
    """A failed request, in the shape of the service's structured error.

    ``origin`` is ``"service"`` when the service answered with its error envelope and
    ``"client"`` when the failure was found here. ``http_status`` is the status of the
    answer, or ``None`` without one. ``request_sent`` is false only when it is certain that
    the service never received the request.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        affected: str = "",
        recoverable: bool = False,
        action: str = "",
        details: dict[str, Any] | None = None,
        trace_id: str | None = None,
        http_status: int | None = None,
        origin: str = "service",
        request_sent: bool = True,
    ) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.affected = affected
        self.recoverable = recoverable
        self.action = action
        self.details = dict(details or {})
        self.trace_id = trace_id
        self.http_status = http_status
        self.origin = origin
        self.request_sent = request_sent

    @property
    def is_transport(self) -> bool:
        """True when no usable answer of the service arrived."""
        return self.origin == "client" and self.code in _TRANSPORT_CODES

    @property
    def is_route_missing(self) -> bool:
        """True when the installed service has no such route (its own 404 or 405 answer)."""
        if self.origin != "service":
            return False
        if self.http_status == 405:
            return True
        return self.http_status == 404 and self.code == "NOT_FOUND" and self.affected == "route"

    @property
    def is_conflict(self) -> bool:
        """True when the service refused an edit made against a stale revision."""
        return self.origin == "service" and self.code == "REVISION_CONFLICT"

    def to_dict(self) -> dict[str, Any]:
        """Return the error as a plain dictionary."""
        return {
            "code": self.code,
            "message": self.message,
            "affected": self.affected,
            "recoverable": self.recoverable,
            "action": self.action,
            "details": dict(self.details),
            "trace_id": self.trace_id,
            "http_status": self.http_status,
            "origin": self.origin,
            "request_sent": self.request_sent,
        }


def error_from_response(status: int, body: bytes, trace_id: str | None = None) -> ApiError:
    """Build the error for a non-success answer.

    An answer that carries the service's envelope ``{"error": {...}}`` becomes a service
    error with every field kept. Anything else becomes ``SERVICE_BAD_ANSWER``: something
    answered on the port, but not as the CortexNav service does.
    """
    envelope: Any = None
    with contextlib.suppress(ValueError, UnicodeDecodeError):
        envelope = json.loads(body.decode("utf-8"))
    error = envelope.get("error") if isinstance(envelope, dict) else None
    if isinstance(error, dict) and isinstance(error.get("code"), str):
        details = error.get("details")
        return ApiError(
            error["code"],
            str(error.get("message") or f"The service answered with status {status}."),
            affected=str(error.get("affected") or ""),
            recoverable=bool(error.get("recoverable", False)),
            action=str(error.get("action") or ""),
            details=details if isinstance(details, dict) else {},
            trace_id=error.get("trace_id") or trace_id,
            http_status=status,
            origin="service",
        )
    return ApiError(
        CODE_SERVICE_BAD_ANSWER,
        f"The address answered with status {status}, but not in the form of the CortexNav service.",
        affected="service",
        recoverable=True,
        action="Check that the address is the CortexNav service and not another program.",
        details={"http_status": status, "body_start": body[:200].decode("utf-8", "replace")},
        trace_id=trace_id,
        http_status=status,
        origin="client",
    )


def _segment(value: str) -> str:
    return quote(str(value), safe="")


class ApiClient:
    """Client of one service address.

    ``connect_timeout_s`` bounds the connection attempt and ``timeout_s`` every later wait
    for the answer, both in seconds. A ``GET`` is repeated up to ``get_retries`` times after
    a transport failure, because it changes nothing. A request that changes something is
    never repeated: when it gets no answer, the error says the service may have received it.

    The client is safe to use from several threads. :meth:`abort` ends every request that
    is in flight, for shutdown.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_SERVICE_URL,
        *,
        connect_timeout_s: float = 1.0,
        timeout_s: float = 5.0,
        get_retries: int = 1,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.connect_timeout_s = connect_timeout_s
        self.timeout_s = timeout_s
        self.get_retries = get_retries
        self._host, self._port = self._parse(self.base_url)
        self._lock = threading.Lock()
        self._open_sockets: set[socket.socket] = set()
        self._aborted = False

    # ------------------------------------------------------------------ transport

    @staticmethod
    def _parse(base_url: str) -> tuple[str, int]:
        """Return host and port of a loopback http address, or raise ``INVALID_SERVICE_URL``."""
        problem = ""
        host, port = "", 0
        try:
            parts = urlsplit(base_url)
            host = parts.hostname or ""
            port = parts.port or 80
            if parts.scheme != "http":
                problem = "it must start with http://"
            elif not host:
                problem = "it names no host"
            elif parts.path not in ("", "/") or parts.query or parts.fragment:
                problem = "it must be only a host and a port"
            elif host != "localhost" and not ipaddress.ip_address(host).is_loopback:
                problem = "the service is reached on this machine only (127.0.0.1)"
        except ValueError:
            problem = "it is not an address of this machine"
        if problem:
            raise ApiError(
                CODE_INVALID_SERVICE_URL,
                f"The service address {base_url!r} cannot be used: {problem}.",
                affected="service address",
                recoverable=True,
                action=f"Enter an address such as {DEFAULT_SERVICE_URL}.",
                origin="client",
                request_sent=False,
            )
        return host, port

    def abort(self) -> None:
        """End every request in flight and refuse new ones. Used when the module closes."""
        with self._lock:
            self._aborted = True
            sockets = list(self._open_sockets)
        for item in sockets:
            with contextlib.suppress(OSError):
                item.shutdown(socket.SHUT_RDWR)

    def _transport_error(self, code: str, reason: str, sent: bool, changes: bool) -> ApiError:
        if self._aborted:
            return ApiError(
                CODE_REQUEST_ABORTED,
                "The request was ended because the module is closing.",
                affected="request",
                origin="client",
                request_sent=sent,
            )
        if code == CODE_SERVICE_UNREACHABLE:
            message = f"The CortexNav service is not reachable at {self.base_url} ({reason})."
            action = _START_HINT
        else:
            message = f"The service at {self.base_url} sent no complete answer ({reason})."
            action = "Check that the service is running and responsive, then choose Reconnect."
            if changes:
                message += " The request may still have been received."
                action = (
                    "Reload the current state before repeating the action, so that it is not "
                    "applied twice."
                )
        return ApiError(
            code,
            message,
            affected="service",
            recoverable=True,
            action=action,
            details={"reason": reason, "base_url": self.base_url},
            origin="client",
            request_sent=sent,
        )

    def _exchange(
        self,
        method: str,
        target: str,
        payload: bytes | None,
        headers: dict[str, str],
        connect_timeout_s: float,
        timeout_s: float,
    ) -> tuple[int, bytes, dict[str, str]]:
        """Send one request and read its whole answer. Raises :class:`ApiError`."""
        changes = method != "GET"
        connection = http.client.HTTPConnection(self._host, self._port, timeout=connect_timeout_s)
        sent = False
        try:
            if self._aborted:
                raise self._transport_error(CODE_SERVICE_UNREACHABLE, "aborted", False, changes)
            try:
                connection.connect()
            except socket.timeout as exc:
                reason = f"no connection within {connect_timeout_s:g} s"
                raise self._transport_error(
                    CODE_SERVICE_UNREACHABLE, reason, False, changes
                ) from exc
            except OSError as exc:
                reason = (
                    "connection refused" if isinstance(exc, ConnectionRefusedError) else str(exc)
                )
                raise self._transport_error(
                    CODE_SERVICE_UNREACHABLE, reason, False, changes
                ) from exc
            with self._lock:
                self._open_sockets.add(connection.sock)
            tracked = connection.sock
            try:
                connection.sock.settimeout(timeout_s)
                sent = True
                connection.request(method, target, body=payload, headers=headers)
                response = connection.getresponse()
                body = response.read(_MAX_ANSWER_BYTES + 1)
                if len(body) > _MAX_ANSWER_BYTES:
                    raise self._transport_error(
                        CODE_SERVICE_BAD_ANSWER, "the answer is too large", sent, changes
                    )
                found = {name.lower(): value for name, value in response.getheaders()}
                return response.status, body, found
            except socket.timeout as exc:
                reason = f"no answer within {timeout_s:g} s"
                raise self._transport_error(CODE_SERVICE_NO_ANSWER, reason, sent, changes) from exc
            except (http.client.HTTPException, OSError) as exc:
                reason = f"the connection was lost: {type(exc).__name__}"
                raise self._transport_error(CODE_SERVICE_NO_ANSWER, reason, sent, changes) from exc
            finally:
                with self._lock:
                    self._open_sockets.discard(tracked)
        finally:
            connection.close()

    def request_raw(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, Any] | None = None,
        body: Any = None,
        connect_timeout_s: float | None = None,
        timeout_s: float | None = None,
        retries: int | None = None,
        accept: str = "application/json",
    ) -> tuple[bytes, dict[str, str]]:
        """Send a request and return the bytes and headers of a success answer.

        ``path`` starts with ``/``. ``query`` values of ``None`` are left out. ``body`` is
        sent as JSON when given. Raises :class:`ApiError` for every failure.
        """
        method = method.upper()
        target = path
        if query:
            kept = {name: value for name, value in query.items() if value is not None}
            if kept:
                target += "?" + urlencode(kept, doseq=True)
        trace_id = uuid.uuid4().hex
        headers = {"Accept": accept, "Connection": "close", "X-Trace-Id": trace_id}
        payload: bytes | None = None
        if body is not None:
            payload = json.dumps(body, allow_nan=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        attempts = 1 + (self.get_retries if retries is None else retries) if method == "GET" else 1
        failure: ApiError | None = None
        for _ in range(max(1, attempts)):
            try:
                status, answer, found = self._exchange(
                    method,
                    target,
                    payload,
                    headers,
                    self.connect_timeout_s if connect_timeout_s is None else connect_timeout_s,
                    self.timeout_s if timeout_s is None else timeout_s,
                )
            except ApiError as error:
                error.trace_id = error.trace_id or trace_id
                failure = error
                if error.code == CODE_REQUEST_ABORTED:
                    break
                continue
            if 200 <= status < 300:
                return answer, found
            raise error_from_response(status, answer, found.get("x-trace-id", trace_id))
        assert failure is not None
        raise failure

    def request(self, method: str, path: str, **options: Any) -> Any:
        """Send a request and return the decoded JSON answer (see :meth:`request_raw`)."""
        answer, headers = self.request_raw(method, path, **options)
        try:
            return json.loads(answer.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise ApiError(
                CODE_SERVICE_BAD_ANSWER,
                "The service answered with something that is not JSON.",
                affected="service",
                recoverable=True,
                action="Check that the address is the CortexNav service and not another program.",
                details={"content_type": headers.get("content-type", "")},
                trace_id=headers.get("x-trace-id"),
                origin="client",
            ) from exc

    # ------------------------------------------------------------------ service

    def health(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """``GET /health``: liveness of the service; robot readiness is in its own field."""
        return self.request("GET", "/health", timeout_s=timeout_s, retries=0)

    def capabilities(self) -> dict[str, Any]:
        """``GET /capabilities``: formats, job kinds, backends, versions, limits."""
        return self.request("GET", "/capabilities")

    def openapi(self) -> dict[str, Any]:
        """``GET /openapi.json``: the routes this installation offers."""
        return self.request("GET", "/openapi.json")

    # ------------------------------------------------------------------ projects

    def list_projects(self) -> dict[str, Any]:
        """``GET /projects``: known projects, most recently opened first."""
        return self.request("GET", "/projects")

    def create_project(self, name: str, project_id: str | None = None) -> dict[str, Any]:
        """``POST /projects``: create an empty project and return its detail."""
        body: dict[str, Any] = {"name": name}
        if project_id:
            body["project_id"] = project_id
        return self.request("POST", "/projects", body=body)

    def open_project(self, path: str, verify: str | None = None) -> dict[str, Any]:
        """``POST /projects/open``: open a project directory and return its detail."""
        body: dict[str, Any] = {"path": path}
        if verify:
            body["verify"] = verify
        return self.request("POST", "/projects/open", body=body, timeout_s=60.0)

    def get_project(self, project_id: str, *, include_manifest: bool = True) -> dict[str, Any]:
        """``GET /projects/{id}``: revisions, status and, unless left out, the manifest."""
        query = None if include_manifest else {"include_manifest": "false"}
        return self.request("GET", f"/projects/{_segment(project_id)}", query=query)

    def save_project(self, project_id: str) -> dict[str, Any]:
        """``POST /projects/{id}/save``: write a checkpoint and return the save report."""
        return self.request("POST", f"/projects/{_segment(project_id)}/save")

    def check_integrity(self, project_id: str, mode: str = "hash") -> dict[str, Any]:
        """``GET /projects/{id}/integrity``: check every artifact by ``hash`` or ``presence``."""
        return self.request(
            "GET",
            f"/projects/{_segment(project_id)}/integrity",
            query={"mode": mode},
            timeout_s=120.0,
            retries=0,
        )

    def lineage(self, project_id: str, key: str) -> dict[str, Any]:
        """``GET /projects/{id}/lineage``: what a stored object was made from."""
        return self.request("GET", f"/projects/{_segment(project_id)}/lineage", query={"key": key})

    # ------------------------------------------------------------------ targets

    def list_targets(self, project_id: str) -> dict[str, Any]:
        """``GET /projects/{id}/targets``: targets (positions in metres) and collection revision."""
        return self.request("GET", f"/projects/{_segment(project_id)}/targets")

    def create_target(self, project_id: str, target: dict[str, Any]) -> dict[str, Any]:
        """``POST /projects/{id}/targets``: store a new target; ``position_m`` in metres."""
        return self.request("POST", f"/projects/{_segment(project_id)}/targets", body=target)

    def update_target(
        self, project_id: str, target_id: str, target: dict[str, Any], expected_revision: int
    ) -> dict[str, Any]:
        """``PUT /projects/{id}/targets/{target_id}``: replace a target at a known revision."""
        body = {**target, "expected_revision": expected_revision}
        body.pop("id", None)
        return self.request(
            "PUT", f"/projects/{_segment(project_id)}/targets/{_segment(target_id)}", body=body
        )

    def delete_target(
        self, project_id: str, target_id: str, expected_revision: int
    ) -> dict[str, Any]:
        """``DELETE /projects/{id}/targets/{target_id}``: delete a target at a known revision."""
        return self.request(
            "DELETE",
            f"/projects/{_segment(project_id)}/targets/{_segment(target_id)}",
            query={"expected_revision": expected_revision},
        )

    # ------------------------------------------------------------------ fiducials

    def get_fiducials(self, project_id: str) -> dict[str, Any]:
        """``GET /projects/{id}/fiducials``: the pairs (metres) and the collection revision."""
        return self.request("GET", f"/projects/{_segment(project_id)}/fiducials")

    def replace_fiducials(
        self, project_id: str, pairs: list[dict[str, Any]], expected_revision: int
    ) -> dict[str, Any]:
        """``PUT /projects/{id}/fiducials``: replace the whole set at a known revision."""
        body = {"expected_revision": expected_revision, "pairs": pairs}
        return self.request("PUT", f"/projects/{_segment(project_id)}/fiducials", body=body)

    # ------------------------------------------------------------------ jobs

    def list_jobs(
        self, project_id: str, *, states: list[str] | None = None, limit: int = 100
    ) -> dict[str, Any]:
        """``GET /projects/{id}/jobs``: jobs of the project, newest first."""
        return self.request(
            "GET",
            f"/projects/{_segment(project_id)}/jobs",
            query={"state": states or None, "limit": limit},
        )

    def get_job(self, job_id: str) -> dict[str, Any]:
        """``GET /jobs/{id}``: one job."""
        return self.request("GET", f"/jobs/{_segment(job_id)}")

    def job_transitions(self, job_id: str) -> dict[str, Any]:
        """``GET /jobs/{id}/transitions``: the state history of a job."""
        return self.request("GET", f"/jobs/{_segment(job_id)}/transitions")

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        """``POST /jobs/{id}/cancel``: request cancellation; returns the job as it is then."""
        return self.request("POST", f"/jobs/{_segment(job_id)}/cancel")

    def rerun_job(self, job_id: str, *, use_current_inputs: bool = False) -> dict[str, Any]:
        """``POST /jobs/{id}/rerun``: queue a new job from the stored inputs of a finished one."""
        return self.request(
            "POST",
            f"/jobs/{_segment(job_id)}/rerun",
            body={"use_current_inputs": use_current_inputs},
        )

    # ------------------------------------------------------------------ artifacts

    def list_artifacts(self, project_id: str) -> dict[str, Any]:
        """``GET /projects/{id}/artifacts``: metadata of every artifact."""
        return self.request("GET", f"/projects/{_segment(project_id)}/artifacts")

    def get_artifact(self, project_id: str, artifact_id: str) -> dict[str, Any]:
        """``GET /projects/{id}/artifacts/{artifact_id}``: metadata, with the local file path."""
        return self.request(
            "GET", f"/projects/{_segment(project_id)}/artifacts/{_segment(artifact_id)}"
        )

    def download_artifact(self, project_id: str, artifact_id: str) -> bytes:
        """``GET .../artifacts/{artifact_id}/content``: the verified bytes of a small artifact."""
        answer, _ = self.request_raw(
            "GET",
            f"/projects/{_segment(project_id)}/artifacts/{_segment(artifact_id)}/content",
            accept="*/*",
            timeout_s=60.0,
        )
        return answer
