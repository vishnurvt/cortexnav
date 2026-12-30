"""The robot bridge client against the interface file and a local stand-in for the bridge."""

from __future__ import annotations

import socket
import threading

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from mri_robot_core.clock import monotonic_ns, ns_to_s
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_service import bridge_client as bc

TARGET_MATRIX = (
    (0.0, -1.0, 0.0, 0.45),
    (-0.943858356, 0.0, -0.330350425, 0.1),
    (0.330350425, 0.0, -0.943858356, 0.3),
    (0.0, 0.0, 0.0, 1.0),
)

DOCUMENTS = {
    "Health": bc.BridgeHealth,
    "Health.ros": bc.BridgeRos,
    "Health.bridge": bc.BridgeNode,
    "Health.controllers[]": bc.BridgeController,
    "Backend": bc.BridgeBackend,
    "Backend.hardware_components[]": bc.BridgeHardwareComponent,
    "HardwareBlock": bc.BridgeHardwareBlock,
    "State": bc.BridgeState,
    "Execution": bc.BridgeExecution,
    "ExecutionTiming": bc.BridgeExecutionTiming,
    "RobotModel": bc.BridgeRobotModel,
    "RobotModel.links[]": bc.BridgeLink,
    "RobotModel.joints[]": bc.BridgeJoint,
    "RobotModel.joints[].limits": bc.BridgeJointLimits,
    "RobotModel.tool_calibration": bc.BridgeToolCalibration,
    "RobotModel.home": bc.BridgeJointConfiguration,
    "LinkMesh": bc.BridgeLinkMesh,
    "SceneResult": bc.SceneResult,
    "PlanParameters": bc.BridgePlanParameters,
    "PlanOutcome": bc.BridgePlanOutcome,
    "JointConfiguration": bc.BridgeJointConfiguration,
    "PlanTiming": bc.BridgePlanTiming,
    "Trajectory": bc.BridgeTrajectory,
    "Trajectory.points[]": bc.BridgeTrajectoryPoint,
    "Plan": bc.BridgePlan,
    "Plan.planned_tip": bc.BridgePlannedTip,
    "ExecuteAccepted": bc.ExecuteAccepted,
    "StopResult": bc.StopResult,
    "Event": bc.BridgeEvent,
    "EventPage": bc.BridgeEventPage,
    "Transform": bc.BridgeTransform,
    "Stamp": bc.BridgeStamp,
}
REQUESTS = {
    "TransformInput": bc.TransformInput,
    "BoxObject": bc.BoxObject,
    "CylinderObject": bc.CylinderObject,
    "SphereObject": bc.SphereObject,
    "MeshObject": bc.MeshObject,
    "SceneRequest": bc.SceneRequest,
    "PlanRequest": bc.PlanRequest,
}
RECORDED_ANSWERS = {
    "HealthReady": bc.BridgeHealth,
    "StateExecuting": bc.BridgeState,
    "StateStopped": bc.BridgeState,
    "RobotModel": bc.BridgeRobotModel,
    "SceneApplied": bc.SceneResult,
    "Planned": bc.BridgePlan,
    "ExecuteStarted": bc.ExecuteAccepted,
    "StopIdle": bc.StopResult,
    "StopAccepted": bc.StopResult,
    "EventsOfAStoppedExecution": bc.BridgeEventPage,
    "EventsTimedOut": bc.BridgeEventPage,
}


def schema_at(contract: dict, path: str) -> dict:
    """The schema of the interface file at a path such as ``RobotModel.joints[].limits``."""
    schemas = contract["components"]["schemas"]

    def resolved(schema: dict) -> dict:
        return schemas[schema["$ref"].rsplit("/", 1)[1]] if "$ref" in schema else schema

    name, *parts = path.split(".")
    schema = schemas[name]
    for part in parts:
        schema = resolved(schema["properties"][part.removesuffix("[]")])
        if part.endswith("[]"):
            schema = resolved(schema["items"])
    return schema


def validator(contract: dict, name: str) -> Draft202012Validator:
    """A validator for one named schema of the interface file."""
    return Draft202012Validator(
        {"$ref": f"#/components/schemas/{name}", "components": contract["components"]}
    )


def wire_names(model: type, *, required_only: bool = False) -> set[str]:
    return {
        field.alias or name
        for name, field in model.model_fields.items()
        if field.is_required() or not required_only
    }


def without_nulls(value):
    """The same JSON value without the members that are null."""
    if isinstance(value, dict):
        return {name: without_nulls(item) for name, item in value.items() if item is not None}
    if isinstance(value, list):
        return [without_nulls(item) for item in value]
    return value


def unused_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def plan_request(**members) -> bc.PlanRequest:
    target = bc.TransformInput(
        parent_frame="base_link", child_frame="pointer_tip", matrix=TARGET_MATRIX
    )
    return bc.PlanRequest(target=target, **members)


def far_plan_request() -> bc.PlanRequest:
    matrix = ((0.0, -1.0, 0.0, 1.4), (-1.0, 0.0, 0.0, 0.2), (0.0, 0.0, -1.0, 0.5), (0, 0, 0, 1))
    target = bc.TransformInput(parent_frame="base_link", child_frame="pointer_tip", matrix=matrix)
    return bc.PlanRequest(target=target)


@pytest.fixture
def client(bridge_double):
    with bc.BridgeClient(
        bridge_double.url, connect_timeout_s=0.5, timeout_s=0.4, retries=2, retry_backoff_s=0.01
    ) as opened:
        yield opened


@pytest.fixture
def scene(bridge_double) -> bc.SceneRequest:
    return bc.SceneRequest.model_validate(bridge_double.example("SceneRequest"))


def refused(call, *arguments, **named) -> CortexNavError:
    with pytest.raises(CortexNavError) as caught:
        call(*arguments, **named)
    return caught.value


# --------------------------------------------------------------------------------------
# The client and the interface file say the same thing
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", list(DOCUMENTS))
def test_each_document_model_has_exactly_the_members_of_the_interface(bridge_double, path):
    schema = schema_at(bridge_double.contract, path)
    model = DOCUMENTS[path]

    assert wire_names(model) == set(schema["properties"])
    assert wire_names(model, required_only=True) == set(schema["required"])


@pytest.mark.parametrize("name", list(REQUESTS))
def test_each_request_model_has_exactly_the_members_of_the_interface(bridge_double, name):
    schema = schema_at(bridge_double.contract, name)

    assert wire_names(REQUESTS[name]) == set(schema["properties"])
    assert REQUESTS[name].model_config["extra"] == "forbid"


def test_every_operation_of_the_interface_has_a_method(bridge_double):
    operations = {
        operation["operationId"]
        for item in bridge_double.contract["paths"].values()
        for operation in item.values()
    }

    assert operations == {
        "getHealth",
        "getState",
        "getRobotModel",
        "putScene",
        "createPlan",
        "executePlan",
        "stopMotion",
        "getEvents",
    }
    assert bridge_double.contract["info"]["version"].startswith("1.")
    assert bc.BRIDGE_API_VERSION == "v1"


def test_every_error_code_of_the_interface_is_mapped(bridge_double):
    codes = bridge_double.contract["components"]["schemas"]["Error"]["properties"]["code"]["enum"]

    assert set(bc.BRIDGE_CODE_MAP) == set(codes)
    assert bc.BRIDGE_CODE_MAP["ROBOT_BUSY"] is ErrorCode.INVALID_STATE
    assert bc.BRIDGE_CODE_MAP["PLAN_NOT_FOUND"] is ErrorCode.NOT_FOUND
    assert bc.BRIDGE_CODE_MAP["SCENE_REVISION_MISMATCH"] is ErrorCode.REVISION_CONFLICT
    assert bc.BRIDGE_CODE_MAP["SCENE_REJECTED"] is ErrorCode.SCENE_NOT_LOADED


@pytest.mark.parametrize("name", list(RECORDED_ANSWERS))
def test_every_recorded_answer_of_the_interface_is_read_without_loss(bridge_double, name):
    recorded = bridge_double.example(name)

    document = RECORDED_ANSWERS[name].model_validate(recorded)

    # Writing the document back gives the recorded answer, member for member.
    assert without_nulls(document.model_dump(mode="json", by_alias=True)) == without_nulls(recorded)


def test_requests_built_from_the_models_satisfy_the_interface(bridge_double):
    contract = bridge_double.contract
    scene = bc.SceneRequest.model_validate(bridge_double.example("SceneRequest"))
    full = bc.PlanRequest.model_validate(bridge_double.example("PlanRequest"))

    assert scene.to_body()["objects"][0]["allowed_base_contact"] is True
    assert [item.type for item in scene.objects] == ["box", "box", "cylinder", "sphere", "mesh"]
    assert list(validator(contract, "SceneRequest").iter_errors(scene.to_body())) == []
    assert list(validator(contract, "PlanRequest").iter_errors(full.to_body())) == []
    # Members left out are not sent, so the bridge's defaults apply.
    minimal = plan_request().to_body()
    assert set(minimal) == {"target"}
    assert minimal["target"]["matrix"][1] == [-0.943858356, 0.0, -0.330350425, 0.1]
    assert list(validator(contract, "PlanRequest").iter_errors(minimal)) == []


@pytest.mark.parametrize(
    "members",
    [
        {"planning_time_s": 0.01},
        {"planning_attempts": 33},
        {"velocity_scaling": 0.0},
        {"position_tolerance_m": 0.02},
        {"plan_id": "has space"},
        {"scene_revision": ""},
        {"unknown_member": 1},
    ],
)
def test_a_plan_request_outside_the_interface_limits_cannot_be_built(members):
    with pytest.raises(ValidationError):
        plan_request(**members)


def test_a_pose_or_object_with_the_wrong_shape_cannot_be_built():
    pose = {"parent_frame": "base_link", "child_frame": "block", "matrix": TARGET_MATRIX}
    with pytest.raises(ValidationError):
        bc.TransformInput(parent_frame="base_link", child_frame="x", matrix=TARGET_MATRIX[:3])
    with pytest.raises(ValidationError):
        bc.TransformInput(
            parent_frame="base_link",
            child_frame="x",
            matrix=(*TARGET_MATRIX[:3], (0.0, 0.0, float("nan"), 1.0)),
        )
    with pytest.raises(ValidationError):
        bc.BoxObject(id="block", pose=pose, size_m=(0.1, -0.2, 0.3))
    with pytest.raises(ValidationError):
        bc.SphereObject(id="block", pose=pose, radius_m=10.5)
    with pytest.raises(ValidationError):
        bc.MeshObject(id="block", pose=pose, vertices_m=[(0, 0, 0)] * 3, triangles=[(0, 1, 2)] * 4)
    with pytest.raises(ValidationError):
        bc.SceneRequest(
            scene_revision="r1", objects=[{"id": "block", "type": "cone", "pose": pose}]
        )


# --------------------------------------------------------------------------------------
# Reading the bridge
# --------------------------------------------------------------------------------------


def test_health_state_and_robot_model_come_back_typed(bridge_double, client):
    health = client.health()
    state = client.state()
    model = client.robot_model()

    assert health.ready is True
    assert health.backend.hardware_plugin == "mock_components/GenericSystem"
    assert health.backend.verified is True
    assert health.ros.distro == "humble"
    assert "RRTConnectkConfigDefault" in health.planner_ids
    assert state.tip.name == "T_base_link_from_pointer_tip"
    assert state.tip.matrix[3] == (0.0, 0.0, 0.0, 1.0)
    assert len(state.joint_positions) == len(state.joint_names) == 6
    assert state.execution.state is bc.BridgeExecutionState.READY
    assert state.scene_loaded is False
    assert all(name.startswith("T_base_link_from_") for name in state.link_transforms)
    assert (model.base_frame, model.tip_frame, model.flange_frame) == (
        "base_link",
        "pointer_tip",
        "tool0",
    )
    assert model.tool_calibration.transform.name == "T_tool0_from_pointer_tip"
    assert model.tool_calibration.pointing_axis_in_pointer_tip == (0.0, 0.0, 1.0)
    assert len(model.home.joint_positions) == len(model.movable_joint_names)
    assert [item.operation for item in bridge_double.received] == [
        "getHealth",
        "getState",
        "getRobotModel",
    ]
    assert {item.headers["accept"] for item in bridge_double.received} == {"application/json"}


def test_scene_plan_execute_stop_and_events_follow_the_interface(bridge_double, client, scene):
    contract = bridge_double.contract

    applied = client.put_scene(scene)
    again = client.put_scene(scene)
    plan = client.create_plan(plan_request(plan_id="approach-1", scene_revision="example-063307"))
    started = client.execute_plan("approach-1")
    executing = client.state()
    stopped = client.stop("operator pressed stop")
    idle = client.stop()
    page = client.events(after=1)

    assert (applied.changed, again.changed) == (True, False)
    assert applied.object_ids == (
        "table",
        "instrument_tray",
        "marker_post",
        "reference_sphere",
        "calibration_block",
    )
    assert applied.content_sha256 == again.content_sha256
    assert plan.plan_id == "approach-1"
    assert plan.outcome.success is True
    assert plan.target.matrix == TARGET_MATRIX
    assert plan.trajectory.duration_s == plan.trajectory.points[-1].time_from_start
    assert plan.planned_tip.position_error_m < 1e-6
    assert (started.plan_id, started.state) == ("approach-1", bc.BridgeExecutionState.EXECUTING)
    assert executing.execution.active_plan_id == "approach-1"
    assert executing.stored_plan_ids == ("approach-1",)
    assert executing.scene_revision == "example-063307"
    assert (stopped.accepted, stopped.active_plan_id) == (True, "approach-1")
    assert (idle.accepted, idle.state) == (False, bc.BridgeExecutionState.STOPPED)
    assert [event.type for event in page.events] == [
        "PLAN_CREATED",
        "EXECUTION_STARTED",
        "STOP_REQUESTED",
        "EXECUTION_FINISHED",
    ]
    assert [event.seq for event in page.events] == [2, 3, 4, 5]
    assert page.events[2].message == "operator pressed stop"
    assert (page.latest_seq, page.timed_out) == (5, False)

    # What went over the wire is what the interface file describes.
    by_operation = {item.operation: item for item in bridge_double.received}
    for operation, schema in (("putScene", "SceneRequest"), ("createPlan", "PlanRequest")):
        assert list(validator(contract, schema).iter_errors(by_operation[operation].body)) == []
    execute = by_operation["executePlan"]
    assert (execute.method, execute.path, execute.body) == (
        "POST",
        "/v1/plans/approach-1/execute",
        None,
    )
    stops = [item.body for item in bridge_double.received if item.operation == "stopMotion"]
    assert stops == [{"reason": "operator pressed stop"}, None]
    assert by_operation["getEvents"].query == {"after": "1", "timeout_s": "0.0"}


def test_an_event_poll_returns_when_an_event_arrives_and_times_out_otherwise(bridge_double, client):
    timer = threading.Timer(0.3, bridge_double.emit, args=("READINESS_CHANGED", "stack ready"))
    timer.start()
    started = monotonic_ns()
    page = client.events(after=0, timeout_s=5.0)
    waited_s = ns_to_s(monotonic_ns() - started)
    timer.join()

    assert [event.type for event in page.events] == ["READINESS_CHANGED"]
    assert 0.25 < waited_s < 3.0

    # The wait may be longer than the client's ordinary timeout of 0.4 s.
    started = monotonic_ns()
    empty = client.events(after=1, timeout_s=1.0)
    waited_s = ns_to_s(monotonic_ns() - started)
    assert (empty.events, empty.timed_out) == ((), True)
    assert 0.95 < waited_s < 3.0
    assert bridge_double.count("getEvents") == 2


# --------------------------------------------------------------------------------------
# Refusals of the bridge
# --------------------------------------------------------------------------------------


def test_an_unreachable_target_carries_the_plan_document_of_the_bridge(bridge_double, client):
    error = refused(client.create_plan, far_plan_request())

    assert error.code is ErrorCode.TARGET_UNREACHABLE
    assert error.affected == "target"
    assert "1.500 m from the base_link origin" in error.message
    assert error.recoverable is True
    assert error.action == (
        "Choose a pose inside the workspace and clear of the workcell, or change the scene."
    )
    assert error.details["bridge_code"] == "TARGET_UNREACHABLE"
    assert error.details["http_status"] == 422
    assert error.details["operation"] == "createPlan"
    outcome = error.details["bridge"]["outcome"]
    assert outcome["moveit_error_code"] == "GOAL_STATE_INVALID"
    assert outcome["failure_stage"] == "planning"
    assert len(outcome["diagnostics"]) == 4
    assert bridge_double.plans == {}


def test_refusals_keep_the_bridge_code_and_what_the_bridge_sent_with_it(
    bridge_double, client, scene
):
    client.put_scene(scene)
    stale = refused(client.create_plan, plan_request(scene_revision="another-scene"))
    unknown = refused(client.execute_plan, "no-such-plan")
    client.create_plan(plan_request(plan_id="approach-1"))
    taken = refused(client.create_plan, plan_request(plan_id="approach-1"))
    client.execute_plan("approach-1")
    busy = refused(client.execute_plan, "approach-1")
    scene_busy = refused(client.put_scene, scene)
    client.stop()
    changed = scene.model_copy(update={"objects": scene.objects[:2]})
    reused = refused(client.put_scene, changed)

    assert (stale.code, stale.details["bridge_code"]) == (
        ErrorCode.REVISION_CONFLICT,
        "SCENE_REVISION_MISMATCH",
    )
    assert stale.details["http_status"] == 409
    assert (unknown.code, unknown.details["bridge_code"]) == (ErrorCode.NOT_FOUND, "PLAN_NOT_FOUND")
    assert unknown.details["bridge"] == {"plan_id": "no-such-plan", "state": "READY"}
    assert (taken.code, taken.affected) == (ErrorCode.INVALID_INPUT, "plan_id")
    assert "bridge" not in taken.details
    assert (busy.code, busy.details["bridge_code"]) == (ErrorCode.INVALID_STATE, "ROBOT_BUSY")
    assert busy.details["bridge"]["state"] == "EXECUTING"
    assert busy.message.startswith("the bridge is EXECUTING")
    assert scene_busy.details["bridge_code"] == "ROBOT_BUSY"
    assert (reused.code, reused.affected) == (ErrorCode.INVALID_INPUT, "scene_revision")
    assert reused.details["bridge"]["scene_revision"] == "example-063307"
    # A refused execution was asked for once; nothing was sent twice.
    assert bridge_double.count("executePlan") == 3


@pytest.mark.parametrize(
    ("status", "example", "code", "recoverable"),
    [
        (503, "BackendNotMock", ErrorCode.ROBOT_NOT_READY, False),
        (503, "BridgeUnavailable", ErrorCode.BRIDGE_UNAVAILABLE, True),
        (503, "RobotModelNotRead", ErrorCode.ROBOT_NOT_READY, True),
        (502, "SceneRejected", ErrorCode.SCENE_NOT_LOADED, True),
        (405, "MethodNotAllowed", ErrorCode.INTERNAL, False),
        (413, "PayloadTooLarge", ErrorCode.INVALID_INPUT, True),
    ],
)
def test_each_refusal_of_the_interface_becomes_its_cortexnav_error(
    bridge_double, client, scene, status, example, code, recoverable
):
    document = bridge_double.example(example)
    bridge_double.fault("putScene", "document", status, document)

    error = refused(client.put_scene, scene)

    assert error.code is code
    assert error.recoverable is recoverable
    assert error.message == document["error"]["message"]
    assert error.affected == document["error"]["affected"]
    assert error.action == document["error"]["action"]
    assert error.details["bridge_code"] == document["error"]["code"]
    assert error.details["http_status"] == status
    extra = {name: value for name, value in document.items() if name != "error"}
    assert error.details.get("bridge", {}) == extra
    assert bridge_double.count("putScene") == 1


def test_a_code_the_interface_does_not_know_is_internal_and_keeps_the_code(bridge_double, client):
    document = bridge_double.example("BridgeUnavailable")
    document["error"]["code"] = "SOMETHING_NEW"
    bridge_double.fault("getState", "document", 500, document)

    error = refused(client.state)

    assert error.code is ErrorCode.INTERNAL
    assert error.details["bridge_code"] == "SOMETHING_NEW"


# --------------------------------------------------------------------------------------
# No answer, and what is repeated
# --------------------------------------------------------------------------------------


def test_nothing_listening_is_bridge_unavailable_and_only_safe_requests_are_repeated():
    url = f"http://127.0.0.1:{unused_port()}"
    with bc.BridgeClient(url, connect_timeout_s=0.5, retries=2, retry_backoff_s=0.01) as client:
        started = monotonic_ns()
        errors = {
            "getState": refused(client.state),
            "putScene": refused(client.put_scene, bc.SceneRequest(scene_revision="r1", objects=())),
            "stopMotion": refused(client.stop),
            "createPlan": refused(client.create_plan, plan_request()),
            "executePlan": refused(client.execute_plan, "approach-1"),
            "probe": refused(client.health, probe_timeout_s=0.2),
        }
        elapsed_s = ns_to_s(monotonic_ns() - started)

    for error in errors.values():
        assert error.code is ErrorCode.BRIDGE_UNAVAILABLE
        assert error.affected == "robot_bridge"
        assert error.recoverable is True
        assert error.message == f"The robot bridge at {url} does not accept connections."
        assert error.action == "Start the robot bridge, then try again."
        assert error.details["reason"] == "connection_failed"
        assert error.details["request_sent"] is False
    attempts = {name: error.details["attempts"] for name, error in errors.items()}
    assert attempts == {
        "getState": 3,
        "putScene": 3,
        "stopMotion": 3,
        "createPlan": 1,
        "executePlan": 1,
        "probe": 1,
    }
    assert elapsed_s < 3.0


def test_a_read_that_gets_no_answer_in_time_is_repeated(bridge_double, client):
    bridge_double.fault("getState", "hang", 1.2)
    bridge_double.fault("getRobotModel", "drop")

    state = client.state()
    model = client.robot_model()

    assert state.execution.state is bc.BridgeExecutionState.READY
    assert model.robot_name
    assert (bridge_double.count("getState"), bridge_double.count("getRobotModel")) == (2, 2)


def test_a_plan_or_execution_without_an_answer_is_never_sent_twice(bridge_double, client, material):
    bridge_double.fault("createPlan", "hang", 1.5)
    started = monotonic_ns()
    planning = refused(client.create_plan, plan_request(plan_id="slow-1", planning_time_s=0.05))
    waited_s = ns_to_s(monotonic_ns() - started)
    # The bridge did receive the request and finishes it after the client has given up.
    material.wait_until(lambda: "slow-1" in bridge_double.plans, timeout_s=5, what="the plan")
    bridge_double.fault("executePlan", "drop")
    executing = refused(client.execute_plan, "slow-1")

    for error in (planning, executing):
        assert error.code is ErrorCode.BRIDGE_UNAVAILABLE
        assert error.details["reason"] == "no_answer"
        assert error.details["request_sent"] is True
        assert error.details["attempts"] == 1
        assert "It may have received the request." in error.message
        assert error.action.startswith("Read the robot state")
    assert "did not answer within 0.45 s" in planning.message
    assert 0.4 < waited_s < 1.4
    assert "closed the connection without an answer" in executing.message
    assert (bridge_double.count("createPlan"), bridge_double.count("executePlan")) == (1, 1)


def test_a_scene_or_stop_that_was_sent_is_not_repeated(bridge_double, scene):
    with bc.BridgeClient(
        bridge_double.url, timeout_s=0.3, scene_timeout_s=0.3, retries=2, retry_backoff_s=0.01
    ) as client:
        bridge_double.fault("putScene", "hang", 1.0)
        bridge_double.fault("stopMotion", "drop")

        scene_error = refused(client.put_scene, scene)
        stop_error = refused(client.stop, "operator pressed stop")

    assert scene_error.details["request_sent"] is True
    assert stop_error.details["request_sent"] is True
    assert (bridge_double.count("putScene"), bridge_double.count("stopMotion")) == (1, 1)


def test_planning_waits_for_the_planning_budget_on_top_of_the_timeout(bridge_double, client):
    bridge_double.fault("createPlan", "hang", 0.9)

    # Timeout 0.4 s plus a budget of 2 attempts of 0.5 s: an answer after 0.9 s is in time.
    plan = client.create_plan(plan_request(planning_time_s=0.5, planning_attempts=2))

    assert plan.parameters.planning_attempts == 2
    assert bridge_double.count("createPlan") == 1


# --------------------------------------------------------------------------------------
# Answers that are not the interface
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fault", "problem"),
    [
        (("raw", 200, b"<html>It works</html>"), "the body is not JSON"),
        (("raw", 200, b"[1, 2, 3]"), "the body is not a JSON object"),
        (("document", 200, {"ready": True}), "status: Field required"),
        (("document", 201, {"ready": True}), "status 201 without an error body"),
        (("document", 500, {"error": "boom"}), "the error body is not in the common shape"),
        (("document", 500, {"error": {"code": "X"}}), "the error body is not in the common shape"),
    ],
)
def test_an_answer_that_is_not_the_interface_is_reported_as_such(
    bridge_double, client, fault, problem
):
    bridge_double.fault("getHealth", *fault)

    error = refused(client.health)

    assert error.code is ErrorCode.BRIDGE_UNAVAILABLE
    assert error.recoverable is False
    assert error.details["reason"] == "unexpected_response"
    assert error.details["http_status"] == fault[1]
    assert problem in error.message
    assert bridge_double.url in error.message
    # The bridge answered, so the request is not sent again.
    assert bridge_double.count("getHealth") == 1


def test_a_state_the_interface_does_not_define_is_refused(bridge_double, client):
    state = bridge_double.example("StateStopped")
    state["execution"]["state"] = "DRIFTING"
    bridge_double.fault("getState", "document", 200, state)

    error = refused(client.state)

    assert error.details["reason"] == "unexpected_response"
    assert "execution.state" in error.message


def test_an_execution_answered_with_200_instead_of_202_is_not_taken_as_started(
    bridge_double, client
):
    bridge_double.fault("executePlan", "document", 200, bridge_double.example("ExecuteStarted"))

    error = refused(client.execute_plan, "approach-063307")

    assert error.details["reason"] == "unexpected_response"
    assert "status 200" in error.message


# --------------------------------------------------------------------------------------
# What the client refuses to send
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("plan_id", ["", "has space", "a/b", "../state", "x" * 65, "p?after=1"])
def test_a_plan_id_that_is_not_an_identifier_is_not_sent(bridge_double, client, plan_id):
    error = refused(client.execute_plan, plan_id)

    assert (error.code, error.affected) == (ErrorCode.INVALID_INPUT, "plan_id")
    assert bridge_double.received == []


@pytest.mark.parametrize(
    ("after", "timeout_s", "affected"),
    [
        (-1, 0.0, "after"),
        (0, -0.5, "timeout_s"),
        (0, 30.5, "timeout_s"),
        (0, float("nan"), "timeout_s"),
    ],
)
def test_an_event_request_outside_the_interface_limits_is_not_sent(
    bridge_double, client, after, timeout_s, affected
):
    error = refused(client.events, after, timeout_s)

    assert (error.code, error.affected) == (ErrorCode.INVALID_INPUT, affected)
    assert bridge_double.received == []


@pytest.mark.parametrize(
    "url",
    ["http://192.168.1.20:8766", "http://example.org:8766", "https://127.0.0.1:8766", "127.0.0.1"],
)
def test_the_client_only_talks_to_an_http_loopback_address(url):
    error = refused(bc.BridgeClient, url)

    assert (error.code, error.affected) == (ErrorCode.INVALID_INPUT, "settings.bridge_url")


@pytest.mark.parametrize(
    "options",
    [{"timeout_s": 0}, {"connect_timeout_s": -1}, {"scene_timeout_s": 0}, {"retries": -1}],
)
def test_timeouts_must_be_positive(options):
    error = refused(bc.BridgeClient, "http://127.0.0.1:8766", **options)

    assert error.code is ErrorCode.INVALID_INPUT


def test_proxy_settings_of_the_environment_do_not_reach_loopback(bridge_double, monkeypatch):
    for variable in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(variable, f"http://127.0.0.1:{unused_port()}")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)

    with bc.BridgeClient(bridge_double.url) as client:
        assert client.base_url == bridge_double.url
        assert client.health().status == "ok"
