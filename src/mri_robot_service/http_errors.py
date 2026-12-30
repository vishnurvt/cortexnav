"""How failures leave the API, and the trace identifier of each request.

Every error response has the same body::

    {"error": {"code": "...", "message": "...", "affected": "...", "recoverable": true,
               "action": "...", "details": {...}, "trace_id": "..."}}

The HTTP status comes from the code (:data:`mri_robot_core.errors.ERROR_SPECS`). Request
validation failures become ``INVALID_INPUT``, unknown routes ``NOT_FOUND``, and anything
unexpected ``INTERNAL``: the response then carries only the trace identifier, and the
traceback goes to the service log under that identifier.

Each request gets a trace identifier, taken from the ``X-Trace-Id`` request header when the
client sent a usable one and created otherwise. It is returned in the ``X-Trace-Id``
response header, written to every log record of the request, and stored with the jobs and
events the request creates.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TypeVar

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, ValidationError
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse
from starlette.routing import Match
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from mri_robot_core.errors import ERROR_SPECS, CortexNavError, ErrorCode
from mri_robot_core.models import ErrorInfo
from mri_robot_service.logging_setup import (
    TRACE_HEADER,
    accept_trace_id,
    current_trace_id,
    error_fields,
    get_logger,
    trace_id_var,
)

__all__ = [
    "ErrorBody",
    "TraceMiddleware",
    "build_model",
    "error_response",
    "error_responses",
    "install_error_handlers",
    "validation_problem",
]

_log = get_logger("api")

M = TypeVar("M", bound=BaseModel)

_PROBLEMS_LISTED = 20
_METHODS = ("DELETE", "GET", "HEAD", "PATCH", "POST", "PUT")


class ErrorBody(BaseModel):
    """The body of every error response."""

    model_config = ConfigDict(extra="forbid")

    error: ErrorInfo


def error_response(error: CortexNavError, *, status_code: int | None = None) -> JSONResponse:
    """Build the JSON response of an error, stamped with the request's trace identifier."""
    body = error.to_dict()
    body["trace_id"] = current_trace_id() or error.trace_id
    return JSONResponse({"error": body}, status_code=status_code or error.http_status)


def _location(root: str, parts: Sequence[Any]) -> str:
    """Name a failing field: ``body.position_m.2`` for root ``body`` and ``("position_m", 2)``."""
    return ".".join(str(part) for part in (*((root,) if root else ()), *parts)) or "request"


def validation_problem(
    problems: Sequence[Mapping[str, Any]], *, what: str, root: str = ""
) -> CortexNavError:
    """Turn Pydantic's list of problems into one ``INVALID_INPUT`` error.

    ``root`` is where the validated data sits in the request (for example ``body`` or
    ``body.pairs.0``); each problem's field is named below it. The message states the first
    problem and how many there are; ``details.problems`` lists up to twenty with their
    field and message. Input values are not echoed.
    """
    listed = [
        {
            "field": _location(root, problem.get("loc", ())),
            "problem": str(problem.get("msg", "")).removeprefix("Value error, "),
            "type": str(problem.get("type", "")),
        }
        for problem in problems[:_PROBLEMS_LISTED]
    ]
    first = listed[0] if listed else {"field": root or "request", "problem": "it is not valid"}
    more = (
        f" ({len(problems) - 1} more problem(s) are listed in details.)"
        if len(problems) > 1
        else ""
    )
    return CortexNavError(
        ErrorCode.INVALID_INPUT,
        f"{what} is not valid: {first['field']}: {first['problem']}.{more}",
        first["field"],
        details={"problems": listed, "problem_count": len(problems)},
    )


def build_model(model: type[M], what: str, root: str, /, **fields: Any) -> M:
    """Build a domain model from request data found at ``root`` in the request.

    Raises ``CortexNavError(INVALID_INPUT)`` naming the failing field when the data breaks
    one of the model's rules, so that a rule of the domain model reads as a client error.
    """
    try:
        return model(**fields)
    except ValidationError as exc:
        raise validation_problem(
            exc.errors(include_url=False, include_input=False), what=what, root=root
        ) from exc


def error_responses(*codes: ErrorCode) -> dict[int | str, dict[str, Any]]:
    """Declare a route's error responses for the OpenAPI description.

    ``codes`` are the specific failures of the route. ``INVALID_INPUT`` and ``INTERNAL``
    are always added, because any request can be malformed and any handler can fail.
    Returns the mapping for FastAPI's ``responses=`` argument: one entry per HTTP status,
    each listing its codes, with :class:`ErrorBody` as the schema and an example.
    """
    by_status: dict[int, list[ErrorCode]] = {}
    for code in dict.fromkeys((*codes, ErrorCode.INVALID_INPUT, ErrorCode.INTERNAL)):
        by_status.setdefault(ERROR_SPECS[code].http_status, []).append(code)
    responses: dict[int | str, dict[str, Any]] = {}
    for status, members in sorted(by_status.items()):
        examples: dict[str, dict[str, Any]] = {
            code.value: {
                "summary": code.value,
                "value": {
                    "error": {
                        "code": code.value,
                        "message": "A plain explanation of what happened.",
                        "affected": "the object or field concerned",
                        "recoverable": ERROR_SPECS[code].recoverable,
                        "action": ERROR_SPECS[code].action,
                        "details": {},
                        "trace_id": "5f0c2a9d8e7b4c1da2b3c4d5e6f70812",
                    }
                },
            }
            for code in members
        }
        responses[status] = {
            "model": ErrorBody,
            "description": "Error: " + ", ".join(f"`{code.value}`" for code in members),
            "content": {"application/json": {"examples": examples}},
        }
    return responses


def _allowed_methods(request: Request) -> list[str]:
    """The methods some route accepts on the request's path."""
    allowed = []
    for method in _METHODS:
        scope = {**request.scope, "method": method}
        if any(route.matches(scope)[0] is Match.FULL for route in request.app.routes):
            allowed.append(method)
    return allowed


def _from_http_exception(exc: StarletteHTTPException, request: Request) -> JSONResponse:
    route = f"{request.method} {request.url.path}"
    if exc.status_code == 404:
        error = CortexNavError(
            ErrorCode.NOT_FOUND,
            f"There is no route {route}.",
            "route",
            action="Check the path against the API description at /openapi.json.",
        )
        return error_response(error)
    if exc.status_code == 405:
        error = CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The method {request.method} is not allowed on {request.url.path}.",
            "method",
            recoverable=False,
            action="Use one of the methods the API description lists for this path.",
        )
        response = error_response(error, status_code=405)
        response.headers["Allow"] = ", ".join(_allowed_methods(request))
        return response
    code = ErrorCode.INVALID_INPUT if exc.status_code < 500 else ErrorCode.INTERNAL
    error = CortexNavError(code, f"The request {route} was refused: {exc.detail}.", "request")
    return error_response(error, status_code=exc.status_code)


def install_error_handlers(app: FastAPI) -> None:
    """Register the handlers that turn every failure into the structured error body."""

    async def on_cortexnav_error(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, CortexNavError)
        level = "error" if exc.http_status >= 500 else "info"
        getattr(_log, level)(
            "request refused",
            extra={
                "method": request.method,
                "route": request.url.path,
                "status": exc.http_status,
                **error_fields(exc),
            },
        )
        return error_response(exc)

    async def on_request_validation(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, RequestValidationError)
        error = validation_problem(exc.errors(), what="The request")
        _log.info(
            "request invalid",
            extra={"method": request.method, "route": request.url.path, **error_fields(error)},
        )
        return error_response(error)

    async def on_http_exception(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, StarletteHTTPException)
        return _from_http_exception(exc, request)

    app.add_exception_handler(CortexNavError, on_cortexnav_error)
    app.add_exception_handler(RequestValidationError, on_request_validation)
    app.add_exception_handler(StarletteHTTPException, on_http_exception)


class TraceMiddleware:
    """Assigns the trace identifier and answers unexpected failures with ``INTERNAL``."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        supplied = next(
            (value for name, value in scope["headers"] if name == TRACE_HEADER.lower().encode()),
            None,
        )
        trace_id = accept_trace_id(None if supplied is None else supplied.decode("latin-1"))
        token = trace_id_var.set(trace_id)
        started = False

        async def send_with_trace(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                MutableHeaders(scope=message)[TRACE_HEADER] = trace_id
            await send(message)

        try:
            await self._app(scope, receive, send_with_trace)
        except Exception:
            _log.exception(
                "unexpected failure",
                extra={"method": scope.get("method"), "route": scope.get("path")},
            )
            if started:
                # Part of the response is already with the client; it cannot be replaced.
                raise
            error = CortexNavError(
                ErrorCode.INTERNAL,
                "The service met an unexpected problem while handling the request. The "
                "details are in the service log under this trace identifier.",
                "service",
            )
            await error_response(error)(scope, receive, send_with_trace)
        finally:
            trace_id_var.reset(token)
