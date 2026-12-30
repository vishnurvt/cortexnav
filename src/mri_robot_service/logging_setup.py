"""Structured logging and the request trace identifier.

Every log record is one JSON object per line with a UTC timestamp, the level, the logger,
the message, the trace identifier of the request or job it belongs to, and any extra fields
passed with ``extra=``. Records go to standard error and to ``logs/service.log``.

What is logged: identifiers, states, error codes, counts and durations. The service never
logs image metadata, and an error is logged by its code and affected object rather than its
message, because messages may quote file paths chosen by the user.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import re
import uuid
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Final

from mri_robot_core.clock import utc_now_iso
from mri_robot_core.errors import CortexNavError

__all__ = [
    "LOGGER_NAME",
    "TRACE_HEADER",
    "JsonFormatter",
    "accept_trace_id",
    "configure_logging",
    "current_trace_id",
    "error_fields",
    "get_logger",
    "new_trace_id",
    "trace_id_var",
]

LOGGER_NAME: Final = "cortexnav"
TRACE_HEADER: Final = "X-Trace-Id"
"""Request and response header that carries the trace identifier."""

trace_id_var: ContextVar[str | None] = ContextVar("cortexnav_trace_id", default=None)

_TRACE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_STANDARD_ATTRIBUTES: Final = frozenset(
    logging.LogRecord("", 0, "", 0, "", None, None).__dict__
) | {"message", "asctime", "taskName", "color_message"}


def new_trace_id() -> str:
    """Return a new trace identifier (32 hexadecimal characters)."""
    return uuid.uuid4().hex


def accept_trace_id(candidate: str | None) -> str:
    """Return ``candidate`` when it is a usable trace identifier, otherwise a new one.

    A usable identifier is 1 to 64 letters, digits, ``_``, ``.`` or ``-``. Anything else
    from a client is replaced, so that a header can never inject text into the logs.
    """
    if candidate is not None and _TRACE_RE.fullmatch(candidate):
        return candidate
    return new_trace_id()


def current_trace_id() -> str | None:
    """The trace identifier of the request being handled, if any."""
    return trace_id_var.get()


def get_logger(name: str) -> logging.Logger:
    """Return a logger below the service's root logger."""
    return logging.getLogger(f"{LOGGER_NAME}.{name}")


def error_fields(error: CortexNavError) -> dict[str, Any]:
    """The fields of an error that are safe to log: its code and the affected object."""
    return {"code": error.code.value, "affected": error.affected}


class JsonFormatter(logging.Formatter):
    """Formats a record as one JSON object on one line."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": utc_now_iso(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        trace_id = getattr(record, "trace_id", None) or trace_id_var.get()
        if trace_id is not None:
            entry["trace_id"] = trace_id
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRIBUTES and key != "trace_id":
                entry[key] = value
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str, ensure_ascii=False)


def configure_logging(level: str, logs_dir: Path | None) -> None:
    """Send the service's and the web server's logs through :class:`JsonFormatter`.

    With ``logs_dir`` the records are also written to ``service.log`` there, rotated at
    5 MB with three old files kept. Calling this again replaces the handlers.
    """
    formatter = JsonFormatter()
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if logs_dir is not None:
        logs_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(
            logging.handlers.RotatingFileHandler(
                logs_dir / "service.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8"
            )
        )
    for handler in handlers:
        handler.setFormatter(formatter)
    for name in (LOGGER_NAME, "uvicorn", "uvicorn.error"):
        logger = logging.getLogger(name)
        for old in list(logger.handlers):
            logger.removeHandler(old)
            old.close()
        for handler in handlers:
            logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    logging.getLogger("uvicorn.access").disabled = True
