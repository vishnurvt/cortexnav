"""A small HTTP client for the CortexNav service, as any other client would use it.

Every answer that is not a success becomes the structured error the service sent. Lengths
in the documents are metres, angles radians.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any, Final, TypeVar

import httpx

from mri_robot_core.clock import monotonic_ns, s_to_ns
from mri_robot_core.errors import CortexNavError, ErrorCode

__all__ = ["ServiceClient", "wait_until"]

T = TypeVar("T")

_POLL_INTERVAL_S: Final = 0.05
_REQUEST_TIMEOUT_S: Final = 60.0


def wait_until(
    condition: Callable[[], T | None],
    *,
    timeout_s: float,
    what: str,
    affected: str,
    interval_s: float = _POLL_INTERVAL_S,
) -> T:
    """Ask ``condition`` until it returns something true, and return that.

    Raises ``CortexNavError(INVALID_STATE)`` naming ``what`` after ``timeout_s`` seconds on
    the raw monotonic clock.
    """
    deadline = monotonic_ns() + s_to_ns(timeout_s)
    while True:
        value = condition()
        if value:
            return value
        if monotonic_ns() >= deadline:
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"Waited {timeout_s:g} s for {what}, and it did not happen.",
                affected,
                recoverable=True,
                action="Read the service log under CORTEXNAV_HOME/logs, then run the "
                "demonstration again.",
            )
        time.sleep(interval_s)


class ServiceClient:
    """Calls the service at ``base_url``."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        # ``trust_env=False`` keeps proxy settings of the environment away from loopback.
        self._http = httpx.Client(base_url=base_url, trust_env=False, timeout=_REQUEST_TIMEOUT_S)

    def close(self) -> None:
        """Close the connections."""
        self._http.close()

    def request(
        self,
        method: str,
        path: str,
        *,
        body: Any = None,
        query: Mapping[str, str | int | float] | None = None,
    ) -> Any:
        """Send a request and return the JSON document of its answer.

        Raises the service's own error for a refusal, and ``INVALID_STATE`` when the
        service does not answer.
        """
        try:
            response = self._http.request(method, path, json=body, params=query)
        except httpx.TransportError as exc:
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"The service at {self.base_url} did not answer {method} {path} "
                f"({type(exc).__name__}).",
                "service",
                recoverable=True,
                action="Read CORTEXNAV_HOME/logs/service.log for why it stopped.",
            ) from exc
        if response.is_success:
            return response.json()
        try:
            error = response.json()["error"]
        except (ValueError, KeyError, TypeError):
            raise CortexNavError(
                ErrorCode.INTERNAL,
                f"The service answered {method} {path} with status {response.status_code} and "
                "no structured error.",
                "service",
            ) from None
        raise CortexNavError.from_dict(error)

    def get(self, path: str, **query: str | int | float) -> Any:
        """``GET`` a document."""
        return self.request("GET", path, query=query or None)

    def post(self, path: str, body: Any = None) -> Any:
        """``POST`` a document."""
        return self.request("POST", path, body=body)

    def put(self, path: str, body: Any) -> Any:
        """``PUT`` a document."""
        return self.request("PUT", path, body=body)

    def wait_for_job(self, job: Mapping[str, Any], *, timeout_s: float) -> dict[str, Any]:
        """Wait until a job has succeeded and return it.

        A failed job raises the error it ended with; a job that was cancelled or
        interrupted raises ``JOB_CANCELLED`` or ``INVALID_STATE``.
        """
        job_id = str(job["id"])

        def finished() -> dict[str, Any] | None:
            current: dict[str, Any] = self.get(f"/jobs/{job_id}")
            done = current["state"] in ("SUCCEEDED", "FAILED", "CANCELLED", "INTERRUPTED")
            return current if done else None

        done = wait_until(
            finished,
            timeout_s=timeout_s,
            what=f"the {job['kind']} job to finish",
            affected=f"job:{job_id}",
        )
        if done["state"] == "SUCCEEDED":
            return done
        if done["error"] is not None:
            raise CortexNavError.from_dict(done["error"])
        code = ErrorCode.JOB_CANCELLED if done["state"] == "CANCELLED" else ErrorCode.INVALID_STATE
        raise CortexNavError(
            code, f"The {job['kind']} job ended as {done['state']}.", f"job:{job_id}"
        )
