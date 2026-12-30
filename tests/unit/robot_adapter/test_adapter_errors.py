"""The error envelope of the robot bridge adapter and the status that goes with each code."""

from __future__ import annotations

from types import ModuleType
from typing import Any

import pytest

#: Error code to HTTP status, as docs/robot.md lists them.
STATUS = {
    "INVALID_INPUT": 400,
    "NOT_FOUND": 404,
    "METHOD_NOT_ALLOWED": 405,
    "PAYLOAD_TOO_LARGE": 413,
    "ROBOT_NOT_READY": 503,
    "ROBOT_BUSY": 409,
    "BRIDGE_UNAVAILABLE": 503,
    "SCENE_REVISION_MISMATCH": 409,
    "SCENE_REJECTED": 502,
    "TARGET_UNREACHABLE": 422,
    "PLAN_NOT_FOUND": 404,
    "PLAN_INVALIDATED": 409,
    "EXECUTION_FAILED": 500,
    "INTERNAL_ERROR": 500,
}
NOT_RECOVERABLE = {"NOT_FOUND", "METHOD_NOT_ALLOWED", "INTERNAL_ERROR"}


def test_codes_are_the_documented_ones(errors: ModuleType, interface: Any) -> None:
    documented = interface.document["components"]["schemas"]["Error"]["properties"]["code"]["enum"]
    assert sorted(documented) == sorted(STATUS)
    constants = {
        name: value
        for name, value in vars(errors).items()
        if name.isupper() and isinstance(value, str)
    }
    assert constants == {code: code for code in STATUS}


@pytest.mark.parametrize("code", sorted(STATUS))
def test_envelope(errors: ModuleType, interface: Any, code: str) -> None:
    error = errors.ApiError(code, "The pose is 0.93 m from the shoulder.", "target.matrix")
    assert error.status == STATUS[code]
    assert errors.http_status(code) == STATUS[code]
    assert str(error) == "The pose is 0.93 m from the shoulder."
    body = error.body()
    assert set(body) == {"error"}
    assert body["error"]["code"] == code
    assert body["error"]["message"] == "The pose is 0.93 m from the shoulder."
    assert body["error"]["affected"] == "target.matrix"
    assert body["error"]["recoverable"] is (code not in NOT_RECOVERABLE)
    assert len(body["error"]["action"]) > 20
    assert interface.errors(interface.component("ErrorResponse"), body) == []


def test_overrides_and_extra_members(errors: ModuleType, interface: Any) -> None:
    error = errors.ApiError(
        errors.TARGET_UNREACHABLE,
        "No collision-free configuration reaches the pose.",
        "target",
        recoverable=False,
        action="Move the phantom.",
        status=418,
        extra={"plan_id": "p-1", "outcome": {"success": False}},
    )
    body = error.body()
    assert error.status == 418
    assert body["error"]["recoverable"] is False
    assert body["error"]["action"] == "Move the phantom."
    assert body["plan_id"] == "p-1"
    assert body["outcome"] == {"success": False}
    assert interface.errors(interface.component("Error"), body["error"]) == []
    # The extra members are a copy: changing the caller's dictionary later changes nothing.
    extra = {"plan_id": "p-2"}
    kept = errors.ApiError(errors.PLAN_NOT_FOUND, "No such plan is stored.", "plan_id", extra=extra)
    extra["plan_id"] = "changed"
    assert kept.body()["plan_id"] == "p-2"


def test_unknown_code_is_an_internal_error(errors: ModuleType) -> None:
    error = errors.ApiError("SOMETHING_ELSE", "Unexpected.", "adapter")
    assert error.status == 500
    assert error.recoverable is False
    assert errors.http_status("SOMETHING_ELSE") == 500
    assert error.body()["error"]["code"] == "SOMETHING_ELSE"
