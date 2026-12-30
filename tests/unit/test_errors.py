"""Structured errors: the code table, defaults, the wire form and process boundaries."""

from __future__ import annotations

import json
import pickle
from enum import Enum
from http import HTTPStatus

import numpy as np
import pytest

from mri_robot_core.errors import ERROR_SPECS, CortexNavError, ErrorCode, ErrorSpec, error_spec

REQUIRED_CODES = {
    "AMBIGUOUS_AFFINE",
    "UNKNOWN_SPATIAL_UNITS",
    "UNSUPPORTED_IMAGE",
    "UNSUPPORTED_DICOM",
    "UNSUPPORTED_TRANSFER_SYNTAX",
    "INVALID_TRANSFORM",
    "NON_FINITE_VALUE",
    "UNIT_MISMATCH",
    "FRAME_MISMATCH",
    "FRAME_CHAIN_INCOMPLETE",
    "AMBIGUOUS_FRAME_PATH",
    "FRAME_CYCLE_INCONSISTENT",
    "INSUFFICIENT_FIDUCIALS",
    "DEGENERATE_FIDUCIALS",
    "REGISTRATION_QUALITY_FAILED",
    "REGISTRATION_FAILED",
    "CALIBRATION_MISSING",
    "CALIBRATION_INVALID",
    "TRACKING_STALE",
    "TRACKING_AMBIGUOUS",
    "TRACKING_UNAVAILABLE",
    "TARGET_OUTSIDE_PHANTOM",
    "TARGET_UNREACHABLE",
    "PLAN_INVALIDATED",
    "ROBOT_NOT_READY",
    "BRIDGE_UNAVAILABLE",
    "REVISION_CONFLICT",
    "NOT_FOUND",
    "PATH_NOT_ALLOWED",
    "ARTIFACT_MISSING",
    "ARTIFACT_CORRUPTED",
    "JOB_CANCELLED",
    "INVALID_INPUT",
    "INTERNAL",
}


class TestCodeTable:
    def test_every_required_code_exists(self) -> None:
        assert {code.name for code in ErrorCode} >= REQUIRED_CODES

    @pytest.mark.parametrize("code", list(ErrorCode))
    def test_name_equals_value_and_str(self, code: ErrorCode) -> None:
        assert code.value == code.name
        assert str(code) == code.name
        assert code == code.name
        assert json.dumps({"code": code}) == json.dumps({"code": code.name})

    def test_every_code_has_a_spec(self) -> None:
        assert set(ERROR_SPECS) == set(ErrorCode)

    @pytest.mark.parametrize("code", list(ErrorCode))
    def test_spec_is_usable(self, code: ErrorCode) -> None:
        spec = ERROR_SPECS[code]
        assert isinstance(spec, ErrorSpec)
        assert 400 <= spec.http_status <= 599
        assert spec.http_status in {status.value for status in HTTPStatus}
        assert isinstance(spec.recoverable, bool)
        assert len(spec.action) > 15
        assert spec.action.endswith(".")
        assert "!" not in spec.action

    def test_statuses_that_other_parts_rely_on(self) -> None:
        assert ERROR_SPECS[ErrorCode.REVISION_CONFLICT].http_status == 409
        assert ERROR_SPECS[ErrorCode.NOT_FOUND].http_status == 404
        assert ERROR_SPECS[ErrorCode.PATH_NOT_ALLOWED].http_status == 403
        assert ERROR_SPECS[ErrorCode.INVALID_INPUT].http_status == 422
        assert ERROR_SPECS[ErrorCode.INTERNAL].http_status == 500
        assert ERROR_SPECS[ErrorCode.BRIDGE_UNAVAILABLE].http_status == 503
        assert ERROR_SPECS[ErrorCode.INTERNAL].recoverable is False
        assert ERROR_SPECS[ErrorCode.TRACKING_STALE].recoverable is True

    def test_table_is_read_only(self) -> None:
        with pytest.raises(TypeError):
            ERROR_SPECS[ErrorCode.INTERNAL] = ErrorSpec(200, True, "nothing")  # type: ignore[index]

    def test_error_spec_accepts_code_or_string(self) -> None:
        assert error_spec("TRACKING_STALE") is ERROR_SPECS[ErrorCode.TRACKING_STALE]
        assert error_spec(ErrorCode.NOT_FOUND).http_status == 404
        with pytest.raises(ValueError, match="NO_SUCH_CODE"):
            error_spec("NO_SUCH_CODE")


class TestConstruction:
    def test_defaults_come_from_the_table(self) -> None:
        error = CortexNavError(
            ErrorCode.TRACKING_STALE,
            "The newest accepted camera frame is 412 ms old; the limit is 250 ms.",
            "transform:T_camera_from_marker_board",
        )
        spec = ERROR_SPECS[ErrorCode.TRACKING_STALE]
        assert error.code is ErrorCode.TRACKING_STALE
        assert error.message.startswith("The newest accepted camera frame")
        assert error.affected == "transform:T_camera_from_marker_board"
        assert error.recoverable is spec.recoverable
        assert error.action == spec.action
        assert error.http_status == spec.http_status == 409
        assert error.details == {}
        assert error.trace_id is None

    def test_overrides_win_over_the_table(self) -> None:
        error = CortexNavError(
            "INTERNAL",
            "The worker exited with status 3.",
            "job:j1",
            recoverable=True,
            action="Run the job again.",
            details={"exit_status": 3},
            trace_id="trace-9",
        )
        assert error.code is ErrorCode.INTERNAL
        assert error.recoverable is True
        assert error.action == "Run the job again."
        assert error.details == {"exit_status": 3}
        assert error.trace_id == "trace-9"

    def test_is_an_exception_with_a_readable_text(self) -> None:
        error = CortexNavError(ErrorCode.NOT_FOUND, "No target has the id T9.", "target:T9")
        assert isinstance(error, Exception)
        assert str(error) == "[NOT_FOUND] No target has the id T9. (affected: target:T9)"
        assert "NOT_FOUND" in repr(error)
        with pytest.raises(CortexNavError) as caught:
            raise error
        assert caught.value is error

    def test_unknown_code_is_refused(self) -> None:
        with pytest.raises(ValueError, match="NOT_A_CODE"):
            CortexNavError("NOT_A_CODE", "message", "object")

    @pytest.mark.parametrize(
        ("message", "affected"), [("", "x"), ("   ", "x"), ("m", ""), ("m", " ")]
    )
    def test_message_and_affected_are_required(self, message: str, affected: str) -> None:
        with pytest.raises(ValueError, match="needs"):
            CortexNavError(ErrorCode.INTERNAL, message, affected)


class Colour(Enum):
    CYAN = "cyan"


class TestWireForm:
    def test_to_dict_has_exactly_the_contract_keys(self) -> None:
        error = CortexNavError(ErrorCode.PLAN_INVALIDATED, "The target moved.", "plan:p1")
        assert error.to_dict() == {
            "code": "PLAN_INVALIDATED",
            "message": "The target moved.",
            "affected": "plan:p1",
            "recoverable": True,
            "action": ERROR_SPECS[ErrorCode.PLAN_INVALIDATED].action,
            "details": {},
            "trace_id": None,
        }

    def test_details_become_strict_json(self) -> None:
        error = CortexNavError(
            ErrorCode.NON_FINITE_VALUE,
            "The matrix holds a NaN.",
            "transform:t1",
            details={
                "matrix": np.array([[1.0, np.nan], [np.inf, -np.inf]]),
                "count": np.int64(3),
                "scale": np.float32(0.5),
                "flag": np.bool_(True),
                "enum": Colour.CYAN,
                "frames": {"b", "a"},
                "nested": {"tuple": (1, 2.5, None), 7: "integer key"},
                "object": object,
            },
        )
        text = json.dumps(error.to_dict(), allow_nan=False)
        details = json.loads(text)["details"]
        assert details["matrix"] == [[1.0, "nan"], ["inf", "-inf"]]
        assert details["count"] == 3
        assert details["scale"] == 0.5
        assert details["flag"] is True
        assert details["enum"] == "cyan"
        assert details["frames"] == ["a", "b"]
        assert details["nested"] == {"tuple": [1, 2.5, None], "7": "integer key"}
        assert details["object"] == "<class 'object'>"

    def test_to_dict_details_is_a_copy(self) -> None:
        error = CortexNavError(ErrorCode.INTERNAL, "m", "o", details={"a": 1})
        error.to_dict()["details"]["a"] = 2
        assert error.details == {"a": 1}

    def test_round_trip_through_json(self) -> None:
        original = CortexNavError(
            ErrorCode.FRAME_CYCLE_INCONSISTENT,
            "The cycle disagrees by 0.0005 m and 0.2 degrees.",
            "transform:redundant",
            recoverable=False,
            action="Recalibrate the camera.",
            details={"translation_error_m": 0.0005, "path": ["a", "b"]},
            trace_id="trace-1",
        )
        rebuilt = CortexNavError.from_dict(json.loads(json.dumps(original.to_dict())))
        assert rebuilt.to_dict() == original.to_dict()
        assert rebuilt.code is ErrorCode.FRAME_CYCLE_INCONSISTENT
        assert rebuilt.http_status == original.http_status

    def test_from_dict_fills_defaults_for_optional_keys(self) -> None:
        rebuilt = CortexNavError.from_dict(
            {"code": "ROBOT_NOT_READY", "message": "move_group is not up.", "affected": "robot"}
        )
        spec = ERROR_SPECS[ErrorCode.ROBOT_NOT_READY]
        assert (rebuilt.recoverable, rebuilt.action) == (spec.recoverable, spec.action)
        assert rebuilt.details == {}
        assert rebuilt.trace_id is None

    @pytest.mark.parametrize(
        ("payload", "fragment"),
        [
            ({"message": "m", "affected": "a"}, "code"),
            ({"code": "INTERNAL", "affected": "a"}, "message"),
            ({"code": "INTERNAL"}, "message, affected"),
            ({"code": "MADE_UP", "message": "m", "affected": "a"}, "MADE_UP"),
            ({"code": "INTERNAL", "message": "m", "affected": "a", "details": [1]}, "details"),
            (["not", "a", "mapping"], "mapping"),
        ],
    )
    def test_from_dict_rejects_malformed_records(self, payload: object, fragment: str) -> None:
        with pytest.raises(CortexNavError) as caught:
            CortexNavError.from_dict(payload)  # type: ignore[arg-type]
        assert caught.value.code is ErrorCode.INVALID_INPUT
        assert fragment in caught.value.message
        assert caught.value.affected.startswith("error_record")

    def test_survives_pickling_across_a_process_boundary(self) -> None:
        original = CortexNavError(
            ErrorCode.REGISTRATION_FAILED,
            "The optimiser diverged at level 2.",
            "registration:r4",
            recoverable=False,
            details={"level": 2},
            trace_id="trace-7",
        )
        rebuilt = pickle.loads(pickle.dumps(original))
        assert type(rebuilt) is CortexNavError
        assert rebuilt.to_dict() == original.to_dict()
        assert str(rebuilt) == str(original)
