# Copyright 2026 CortexNav contributors
# SPDX-License-Identifier: Apache-2.0
"""Structured errors of the robot bridge HTTP adapter.

Every failure that leaves the adapter has the same shape as the rest of the system: a
code, a plain explanation, the affected object or field, whether trying again can help,
and what the caller can do.
"""

from __future__ import annotations

from typing import Any

INVALID_INPUT = "INVALID_INPUT"
NOT_FOUND = "NOT_FOUND"
METHOD_NOT_ALLOWED = "METHOD_NOT_ALLOWED"
PAYLOAD_TOO_LARGE = "PAYLOAD_TOO_LARGE"
ROBOT_NOT_READY = "ROBOT_NOT_READY"
ROBOT_BUSY = "ROBOT_BUSY"
BRIDGE_UNAVAILABLE = "BRIDGE_UNAVAILABLE"
SCENE_REVISION_MISMATCH = "SCENE_REVISION_MISMATCH"
SCENE_REJECTED = "SCENE_REJECTED"
TARGET_UNREACHABLE = "TARGET_UNREACHABLE"
PLAN_NOT_FOUND = "PLAN_NOT_FOUND"
PLAN_INVALIDATED = "PLAN_INVALIDATED"
EXECUTION_FAILED = "EXECUTION_FAILED"
INTERNAL_ERROR = "INTERNAL_ERROR"

#: HTTP status, whether a retry or a corrected request can succeed, and the default advice.
_CATALOGUE: dict[str, tuple] = {
    INVALID_INPUT: (400, True, "Correct the request body and send it again."),
    NOT_FOUND: (404, False, "Use one of the documented v1 paths."),
    METHOD_NOT_ALLOWED: (405, False, "Use the HTTP method documented for this path."),
    PAYLOAD_TOO_LARGE: (413, True, "Send a smaller body; simplify the mesh if there is one."),
    ROBOT_NOT_READY: (
        503,
        True,
        "Wait for GET /v1/health to report ready, or restart the robot stack.",
    ),
    ROBOT_BUSY: (409, True, "Wait for the current action to finish, or stop it, then try again."),
    BRIDGE_UNAVAILABLE: (
        503,
        True,
        "Check that the robot stack is running (scripts/robot_up.sh) and try again.",
    ),
    SCENE_REVISION_MISMATCH: (
        409,
        True,
        "Send the current scene with PUT /v1/scene, then plan again.",
    ),
    SCENE_REJECTED: (
        502,
        True,
        "Send the scene again; planning stays refused until a scene is applied.",
    ),
    TARGET_UNREACHABLE: (
        422,
        True,
        "Choose a pose inside the workspace and clear of the workcell, or change the scene.",
    ),
    PLAN_NOT_FOUND: (404, True, "Create a plan with POST /v1/plans and execute that plan id."),
    PLAN_INVALIDATED: (409, True, "Plan again from the current robot state and scene."),
    EXECUTION_FAILED: (500, True, "Read GET /v1/state, then plan again from the current state."),
    INTERNAL_ERROR: (500, False, "Read the adapter log and report the failure."),
}


def http_status(code: str) -> int:
    """HTTP status that goes with an error code."""
    return int(_CATALOGUE.get(code, _CATALOGUE[INTERNAL_ERROR])[0])


class ApiError(Exception):
    """A structured failure returned to the HTTP client.

    ``extra`` holds further top-level members of the response body, next to ``error``.
    """

    def __init__(
        self,
        code: str,
        message: str,
        affected: str,
        *,
        recoverable: bool | None = None,
        action: str | None = None,
        status: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        default_status, default_recoverable, default_action = _CATALOGUE.get(
            code, _CATALOGUE[INTERNAL_ERROR]
        )
        self.code = code
        self.message = message
        self.affected = affected
        self.recoverable = default_recoverable if recoverable is None else recoverable
        self.action = default_action if action is None else action
        self.status = default_status if status is None else status
        self.extra = dict(extra or {})

    def body(self) -> dict[str, Any]:
        """The JSON response body."""
        payload: dict[str, Any] = {
            "error": {
                "code": self.code,
                "message": self.message,
                "affected": self.affected,
                "recoverable": self.recoverable,
                "action": self.action,
            }
        }
        payload.update(self.extra)
        return payload
