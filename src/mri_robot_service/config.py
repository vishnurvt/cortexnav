"""Typed service settings.

Settings are read from the environment once, at start-up, by :meth:`Settings.from_env`. No
other module of the service reads environment variables; they receive a :class:`Settings`.

Durations are seconds and sizes are bytes; the field names say so.
"""

from __future__ import annotations

import ipaddress
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, ValidationInfo, field_validator

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.project import VerifyMode

__all__ = [
    "DEFAULT_BRIDGE_URL",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "ENVIRONMENT_VARIABLES",
    "Settings",
    "is_loopback_host",
]

DEFAULT_HOST: Final = "127.0.0.1"
DEFAULT_PORT: Final = 8765
DEFAULT_BRIDGE_URL: Final = "http://127.0.0.1:8766"

ENVIRONMENT_VARIABLES: Final[Mapping[str, str]] = {
    "CORTEXNAV_HOME": "home",
    "CORTEXNAV_DATA_ROOTS": "data_roots",
    "CORTEXNAV_HOST": "host",
    "CORTEXNAV_PORT": "port",
    "CORTEXNAV_ALLOW_NON_LOOPBACK": "allow_non_loopback",
    "CORTEXNAV_BRIDGE_URL": "bridge_url",
    "CORTEXNAV_BRIDGE_CONNECT_TIMEOUT_S": "bridge_connect_timeout_s",
    "CORTEXNAV_BRIDGE_TIMEOUT_S": "bridge_timeout_s",
    "CORTEXNAV_MAX_WORKERS": "max_workers",
    "CORTEXNAV_CANCEL_GRACE_S": "cancel_grace_s",
    "CORTEXNAV_TERMINATE_GRACE_S": "terminate_grace_s",
    "CORTEXNAV_SHUTDOWN_GRACE_S": "shutdown_grace_s",
    "CORTEXNAV_SSE_KEEPALIVE_S": "sse_keepalive_s",
    "CORTEXNAV_ARTIFACT_INLINE_MAX_BYTES": "artifact_inline_max_bytes",
    "CORTEXNAV_VERIFY_ON_OPEN": "verify_on_open",
    "CORTEXNAV_LOG_LEVEL": "log_level",
}
"""Every environment variable the service reads, with the setting it fills."""

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off", ""}


def is_loopback_host(host: str) -> bool:
    """True when ``host`` is ``localhost`` or a loopback IP address."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def _default_workers() -> int:
    return max(1, min(4, (os.cpu_count() or 2) - 1))


class Settings(BaseModel):
    """Everything the service can be configured with.

    ``home`` holds the state database, the logs and, by default, the projects. Imports are
    accepted only from ``data_roots``. The service binds to loopback; any other ``host`` is
    refused unless ``allow_non_loopback`` is set, and then a warning is logged.

    Cancelling a job first asks the worker to stop; after ``cancel_grace_s`` the process is
    terminated and after a further ``terminate_grace_s`` it is killed. At shutdown the
    cooperative phase lasts ``shutdown_grace_s``.

    A connection to the robot bridge is given ``bridge_connect_timeout_s`` and an answer
    ``bridge_timeout_s``; planning adds its planning budget to the latter.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    home: Path
    data_roots: tuple[Path, ...] = ()
    allow_non_loopback: bool = False
    host: str = DEFAULT_HOST
    port: int = Field(default=DEFAULT_PORT, ge=0, le=65535)
    bridge_url: str = DEFAULT_BRIDGE_URL
    bridge_connect_timeout_s: float = Field(default=0.5, gt=0.0, le=60.0)
    bridge_timeout_s: float = Field(default=5.0, gt=0.0, le=600.0)
    max_workers: int = Field(default_factory=_default_workers, ge=1, le=64)
    cancel_grace_s: float = Field(default=5.0, ge=0.0, le=600.0)
    terminate_grace_s: float = Field(default=3.0, ge=0.0, le=600.0)
    shutdown_grace_s: float = Field(default=2.0, ge=0.0, le=600.0)
    progress_min_interval_s: float = Field(default=0.1, ge=0.0, le=60.0)
    sse_keepalive_s: float = Field(default=15.0, gt=0.0, le=300.0)
    sse_batch_size: int = Field(default=256, ge=1, le=10000)
    artifact_inline_max_bytes: int = Field(default=16 * 1024 * 1024, ge=0)
    verify_on_open: VerifyMode = VerifyMode.HASH
    log_level: str = Field(default="INFO", pattern=r"^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$")

    @field_validator("home")
    @classmethod
    def _check_home(cls, home: Path) -> Path:
        if not home.is_absolute():
            raise ValueError(f"home must be an absolute path; got {str(home)!r}")
        return home

    @field_validator("data_roots")
    @classmethod
    def _check_data_roots(cls, roots: tuple[Path, ...]) -> tuple[Path, ...]:
        for root in roots:
            if not root.is_absolute():
                raise ValueError(f"every data root must be an absolute path; got {str(root)!r}")
        return roots

    @field_validator("host")
    @classmethod
    def _check_host(cls, host: str, info: ValidationInfo) -> str:
        # ``allow_non_loopback`` is declared before ``host``, so it is already validated here.
        if not is_loopback_host(host) and not info.data.get("allow_non_loopback", False):
            raise ValueError(
                f"host {host!r} is not a loopback address. The service listens on loopback "
                "only; binding elsewhere needs CORTEXNAV_ALLOW_NON_LOOPBACK=1"
            )
        return host

    @field_validator("bridge_url")
    @classmethod
    def _check_bridge_url(cls, url: str) -> str:
        parts = urlsplit(url)
        if parts.scheme != "http" or parts.hostname is None or not is_loopback_host(parts.hostname):
            raise ValueError(f"bridge_url must be an http URL on a loopback address; got {url!r}")
        return url

    # ------------------------------------------------------------------ derived paths

    @property
    def state_database_path(self) -> Path:
        """SQLite file with jobs, job transitions, events and the project index."""
        return self.home / "state.sqlite"

    @property
    def projects_dir(self) -> Path:
        """Where new projects are created, one directory per project id."""
        return self.home / "projects"

    @property
    def logs_dir(self) -> Path:
        """Service log and, under ``jobs/``, one log per job."""
        return self.home / "logs"

    @property
    def job_logs_dir(self) -> Path:
        """Directory of the per-job logs."""
        return self.logs_dir / "jobs"

    @property
    def lock_path(self) -> Path:
        """Lock file that keeps a second service off the same home."""
        return self.home / "service.lock"

    @property
    def runtime_path(self) -> Path:
        """File describing the running service (process id, host, port)."""
        return self.home / "service.json"

    @property
    def bind_warning(self) -> str | None:
        """The warning to log when the service is not bound to loopback, else ``None``."""
        if is_loopback_host(self.host):
            return None
        return (
            f"The service is bound to {self.host}, which is reachable from other machines. "
            "It has no authentication; use loopback unless you know why you need this."
        )

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> Settings:
        """Build the settings from environment variables (see :data:`ENVIRONMENT_VARIABLES`).

        Unset variables keep their defaults. Raises ``CortexNavError(INVALID_INPUT)`` naming
        the variable when a value cannot be used.
        """
        values: dict[str, Any] = {}
        for variable, field in ENVIRONMENT_VARIABLES.items():
            raw = environ.get(variable)
            if raw is None or (raw.strip() == "" and field != "data_roots"):
                continue
            values[field] = _parse(variable, field, raw)
        if "home" not in values:
            values["home"] = Path.home() / ".local" / "share" / "cortexnav"
        return cls.build(**values)

    @classmethod
    def build(cls, **values: Any) -> Settings:
        """Validate ``values`` into settings; raises ``CortexNavError(INVALID_INPUT)``."""
        try:
            return cls(**values)
        except ValidationError as exc:
            first = exc.errors(include_url=False, include_input=False)[0]
            field = ".".join(str(part) for part in first["loc"]) or "settings"
            variable = next(
                (name for name, target in ENVIRONMENT_VARIABLES.items() if target == field), None
            )
            message = str(first["msg"]).removeprefix("Value error, ")
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"The service configuration is not usable: {message}.",
                f"settings.{field}",
                action=f"Correct {variable or field} and start the service again.",
            ) from exc


def _parse(variable: str, field: str, raw: str) -> Any:
    """Turn the text of one environment variable into the value of its setting."""
    text = raw.strip()
    if field == "home":
        return Path(text).expanduser()
    if field == "data_roots":
        return tuple(Path(part).expanduser() for part in text.split(os.pathsep) if part.strip())
    if field == "allow_non_loopback":
        lowered = text.lower()
        if lowered in _TRUE:
            return True
        if lowered in _FALSE:
            return False
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"{variable} must be 1 or 0; got {raw!r}.",
            f"settings.{field}",
            action=f"Set {variable} to 1 or 0 and start the service again.",
        )
    return text
