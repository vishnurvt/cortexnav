"""Request validation of the robot bridge adapter: what it accepts and how it refuses."""

from __future__ import annotations

import copy
import json
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

# An oblique pose: no axis of the tip is parallel to an axis of base_link.
ROTATION = Rotation.from_rotvec([0.31, -0.52, 0.77]).as_matrix()
TRANSLATION = (0.412, -0.137, 0.268)


def pose_matrix() -> list[list[float]]:
    matrix = np.eye(4)
    matrix[:3, :3] = ROTATION
    matrix[:3, 3] = TRANSLATION
    return matrix.tolist()


def transform(child: str, matrix: list[list[float]] | None = None) -> dict[str, Any]:
    return {
        "parent_frame": "base_link",
        "child_frame": child,
        "convention": "column_vector_T_parent_from_child",
        "translation_unit": "m",
        "matrix": pose_matrix() if matrix is None else matrix,
    }


def plan_body() -> dict[str, Any]:
    return {"target": transform("pointer_tip")}


def box(name: str = "crate") -> dict[str, Any]:
    return {"id": name, "type": "box", "pose": transform(name), "size_m": [0.3, 0.2, 0.1]}


def tetrahedron(name: str = "wedge") -> dict[str, Any]:
    return {
        "id": name,
        "type": "mesh",
        "pose": transform(name),
        "vertices_m": [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.3]],
        "triangles": [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
    }


def scene_body() -> dict[str, Any]:
    return {
        "scene_revision": "rev-7",
        "frame_id": "base_link",
        "objects": [
            box(),
            tetrahedron(),
            {
                "id": "post",
                "type": "cylinder",
                "pose": transform("post"),
                "radius_m": 0.02,
                "height_m": 0.6,
            },
            {"id": "ball", "type": "sphere", "pose": transform("ball"), "radius_m": 0.05},
        ],
    }


def refusal(validation: ModuleType, call: Any, *arguments: Any) -> Any:
    """The INVALID_INPUT error a validator raises."""
    with pytest.raises(validation.ApiError) as info:
        call(*arguments)
    error = info.value
    assert error.code == "INVALID_INPUT"
    assert error.status == 400
    assert error.message
    return error


class TestBodyDecoding:
    def test_object_is_returned(self, validation: ModuleType) -> None:
        raw = b' {"reason": "caf\xc3\xa9", "n": 1.5e0} '
        assert validation.parse_json_object(raw) == {"reason": "café", "n": 1.5}

    @pytest.mark.parametrize(
        ("raw", "fragment"),
        [
            (b"\xff\xfe{}", "UTF-8"),
            (b"{", "not valid JSON"),
            (b"", "not valid JSON"),
            (b"{'target': 1}", "not valid JSON"),
            (b'{"a": 1,}', "not valid JSON"),
            (b"[1, 2]", "JSON object"),
            (b'"text"', "JSON object"),
            (b"null", "JSON object"),
            (b"17", "JSON object"),
            (b'{"x": NaN}', "non-finite"),
            (b'{"x": Infinity}', "non-finite"),
            (b'{"x": [1, -Infinity]}', "non-finite"),
        ],
    )
    def test_malformed_body_is_refused(
        self, validation: ModuleType, raw: bytes, fragment: str
    ) -> None:
        error = refusal(validation, validation.parse_json_object, raw)
        assert error.affected == "body"
        assert fragment in error.message

    def test_overflowing_number_is_refused_by_the_field_check(self, validation: ModuleType) -> None:
        """1e999 is valid JSON text that decodes to infinity."""
        body = validation.parse_json_object(b'{"target": 1e999}')
        assert body["target"] == float("inf")
        error = refusal(validation, validation.finite_number, body["target"], "target")
        assert "finite" in error.message


class TestScalars:
    @pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
    def test_non_finite_number(self, validation: ModuleType, value: float) -> None:
        assert refusal(validation, validation.finite_number, value, "x").affected == "x"

    @pytest.mark.parametrize("value", [True, False, "1.0", None, [1.0], {"v": 1}])
    def test_not_a_number(self, validation: ModuleType, value: Any) -> None:
        assert (
            "expected a number" in refusal(validation, validation.finite_number, value, "x").message
        )

    def test_numbers_and_bounds(self, validation: ModuleType) -> None:
        assert validation.finite_number(3, "x") == 3.0
        assert validation.bounded_number(0.05, "x", 0.05, 60.0) == 0.05
        assert validation.bounded_number(60, "x", 0.05, 60.0) == 60.0
        assert (
            "between 0.05 and 60"
            in refusal(validation, validation.bounded_number, 0.049, "x", 0.05, 60.0).message
        )
        assert validation.bounded_integer(32, "n", 1, 32) == 32
        for value in (0, 33, 2.0, True, "3"):
            refusal(validation, validation.bounded_integer, value, "n", 1, 32)

    def test_number_list(self, validation: ModuleType) -> None:
        assert validation.number_list([1, 2.5, -3], "v", 3) == [1.0, 2.5, -3.0]
        for value in ([1, 2], [1, 2, 3, 4], (1, 2, 3), "123", None):
            assert refusal(validation, validation.number_list, value, "v", 3).affected == "v"
        error = refusal(validation, validation.number_list, [1, float("nan"), 3], "v", 3)
        assert error.affected == "v[1]"


class TestRigidTransform:
    def test_accepted_pose_is_returned_unchanged(self, validation: ModuleType) -> None:
        matrix = validation.rigid_transform(
            transform("pointer_tip"), "target", "base_link", "pointer_tip"
        )
        np.testing.assert_array_equal(matrix, pose_matrix())
        short = {
            k: v
            for k, v in transform("any").items()
            if k in ("parent_frame", "child_frame", "matrix")
        }
        np.testing.assert_array_equal(
            validation.rigid_transform(short, "pose", "base_link", None), pose_matrix()
        )

    @pytest.mark.parametrize(
        ("edit", "affected", "fragment"),
        [
            (lambda t: t.update(translation_unit="mm"), "target.translation_unit", "metres"),
            (lambda t: t.update(convention="row_vector"), "target.convention", "convention"),
            (lambda t: t.update(parent_frame="world"), "target.parent_frame", "base_link"),
            (lambda t: t.update(child_frame="tool0"), "target.child_frame", "pointer_tip"),
            (lambda t: t.update(unit="m"), "target.unit", "unknown field"),
            (lambda t: t.pop("matrix"), "target.matrix", "missing"),
            (lambda t: t.pop("parent_frame"), "target.parent_frame", "missing"),
            (lambda t: t.update(matrix=t["matrix"][:3]), "target.matrix", "four rows"),
            (lambda t: t["matrix"][1].pop(), "target.matrix[1]", "4 numbers"),
            (lambda t: t["matrix"][2].__setitem__(0, "0"), "target.matrix[2][0]", "number"),
            (
                lambda t: t["matrix"][0].__setitem__(3, float("nan")),
                "target.matrix[0][3]",
                "finite",
            ),
            (lambda t: t["matrix"][0].__setitem__(3, None), "target.matrix[0][3]", "number"),
            (lambda t: t["matrix"][3].__setitem__(3, 2.0), "target.matrix", "last row"),
            (lambda t: t["matrix"][3].__setitem__(0, 1e-3), "target.matrix", "last row"),
            # 412 mm written where metres are expected.
            (lambda t: t["matrix"][0].__setitem__(3, 412.0), "target.matrix", "exceeds 10 m"),
            (lambda t: t["matrix"][2].__setitem__(3, -10.001), "target.matrix", "exceeds 10 m"),
        ],
    )
    def test_refusals(
        self, validation: ModuleType, edit: Any, affected: str, fragment: str
    ) -> None:
        value = transform("pointer_tip")
        edit(value)
        error = refusal(
            validation, validation.rigid_transform, value, "target", "base_link", "pointer_tip"
        )
        assert error.affected == affected
        assert fragment in error.message

    @pytest.mark.parametrize(
        ("linear", "fragment"),
        [
            (ROTATION * 1.001, "orthonormal"),
            (ROTATION * 1000.0, "orthonormal"),
            (ROTATION @ np.array([[1, 0.01, 0], [0, 1, 0], [0, 0, 1]]), "orthonormal"),
            (ROTATION @ np.diag([1.0, 1.0, -1.0]), "reflections"),
            (np.zeros((3, 3)), "orthonormal"),
        ],
    )
    def test_matrix_that_is_not_rigid(
        self, validation: ModuleType, linear: Any, fragment: str
    ) -> None:
        matrix = np.eye(4)
        matrix[:3, :3] = linear
        matrix[:3, 3] = TRANSLATION
        error = refusal(
            validation,
            validation.rigid_transform,
            transform("pointer_tip", matrix.tolist()),
            "target",
            "base_link",
            "pointer_tip",
        )
        assert error.affected == "target.matrix"
        assert fragment in error.message

    @pytest.mark.parametrize("value", [None, [], "T", 4, pose_matrix()])
    def test_not_an_object(self, validation: ModuleType, value: Any) -> None:
        error = refusal(validation, validation.rigid_transform, value, "target", "base_link", None)
        assert error.affected == "target"

    def test_rotation_just_inside_the_tolerance_is_accepted(self, validation: ModuleType) -> None:
        matrix = np.array(pose_matrix())
        matrix[:3, :3] *= 1.0 + 2.0e-7
        validation.rigid_transform(transform("x", matrix.tolist()), "pose", "base_link", "x")


class TestPlanRequest:
    def test_defaults_are_left_to_the_bridge(self, validation: ModuleType) -> None:
        request = validation.plan_request(plan_body())
        np.testing.assert_array_equal(request.target, pose_matrix())
        for name in (
            "plan_id",
            "scene_revision",
            "planner_id",
            "planning_time_s",
            "planning_attempts",
            "velocity_scaling",
            "acceleration_scaling",
            "position_tolerance_m",
            "orientation_tolerance_rad",
        ):
            assert getattr(request, name) is None
        assert validation.plan_request({**plan_body(), "plan_id": None}).plan_id is None

    def test_explicit_values(self, validation: ModuleType) -> None:
        chosen = {
            "plan_id": "plan:2026-03.a_1",
            "scene_revision": "3763162175279532",
            "planner_id": "RRTkConfigDefault",
            "planning_time_s": 1.5,
            "planning_attempts": 2,
            "velocity_scaling": 0.07,
            "acceleration_scaling": 1,
            "position_tolerance_m": 2.0e-4,
            "orientation_tolerance_rad": 0.1,
        }
        request = validation.plan_request({**plan_body(), **chosen})
        assert {name: getattr(request, name) for name in chosen} == chosen

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("plan_id", ""),
            ("plan_id", "has space"),
            ("plan_id", "x" * 65),
            ("plan_id", 7),
            ("scene_revision", "r" * 129),
            ("scene_revision", "r/1"),
            ("planner_id", "RRT*"),
            ("planning_time_s", 0.0),
            ("planning_time_s", 60.5),
            ("planning_time_s", "2"),
            ("planning_time_s", float("inf")),
            ("planning_attempts", 0),
            ("planning_attempts", 1.0),
            ("planning_attempts", True),
            ("velocity_scaling", 0.0),
            ("velocity_scaling", 1.01),
            ("velocity_scaling", float("nan")),
            ("acceleration_scaling", -0.2),
            ("position_tolerance_m", 0.02),
            ("position_tolerance_m", 1.0e-6),
            ("orientation_tolerance_rad", 0.2),
            ("timeout_s", 2.0),
            ("Target", {}),
        ],
    )
    def test_bad_member(self, validation: ModuleType, field: str, value: Any) -> None:
        error = refusal(validation, validation.plan_request, {**plan_body(), field: value})
        assert error.affected == field

    def test_target_is_required(self, validation: ModuleType) -> None:
        error = refusal(validation, validation.plan_request, {"plan_id": "a"})
        assert error.affected == "target"
        assert "missing" in error.message
        other = plan_body()
        other["target"]["child_frame"] = "tool0"
        assert refusal(validation, validation.plan_request, other).affected == "target.child_frame"


class TestSceneRequest:
    def test_objects_are_read(self, validation: ModuleType) -> None:
        scene = validation.scene_request(scene_body())
        assert scene.scene_revision == "rev-7"
        by_id = {item.id: item for item in scene.objects}
        assert [item.id for item in scene.objects] == ["crate", "wedge", "post", "ball"]
        assert (by_id["crate"].type, by_id["crate"].dimensions) == ("box", [0.3, 0.2, 0.1])
        assert by_id["post"].dimensions == [0.02, 0.6]
        assert by_id["ball"].dimensions == [0.05]
        assert by_id["wedge"].vertices[3] == [0.0, 0.0, 0.3]
        assert by_id["wedge"].triangles[0] == [0, 2, 1]
        assert not by_id["crate"].allowed_base_contact
        np.testing.assert_array_equal(by_id["ball"].pose, pose_matrix())
        assert validation.scene_request({"scene_revision": "empty", "objects": []}).objects == []

    def test_content_hash_ignores_order_and_follows_content(self, validation: ModuleType) -> None:
        body = scene_body()
        base = validation.scene_request(body).content_sha256()
        shuffled = copy.deepcopy(body)
        shuffled["objects"].reverse()
        shuffled["scene_revision"] = "another-label"
        shuffled["objects"][0] = dict(reversed(list(shuffled["objects"][0].items())))
        assert validation.scene_request(shuffled).content_sha256() == base
        changed = []
        for edit in (
            lambda b: b["objects"][0]["size_m"].__setitem__(2, 0.1000001),
            lambda b: b["objects"][0].update(allowed_base_contact=True),
            lambda b: b["objects"][1]["vertices_m"][3].__setitem__(2, 0.31),
            lambda b: b["objects"][1]["triangles"].reverse(),
            lambda b: b["objects"][3]["pose"]["matrix"][0].__setitem__(3, 0.4121),
            lambda b: b["objects"].pop(),
        ):
            other = copy.deepcopy(body)
            edit(other)
            changed.append(validation.scene_request(other).content_sha256())
        assert len({base, *changed}) == len(changed) + 1
        assert len(base) == 64

    @pytest.mark.parametrize(
        ("edit", "affected", "fragment"),
        [
            (lambda b: b.pop("scene_revision"), "scene_revision", "missing"),
            (lambda b: b.pop("objects"), "objects", "missing"),
            (lambda b: b.update(scene_revision=7), "scene_revision", "characters"),
            (lambda b: b.update(scene_revision=""), "scene_revision", "characters"),
            (lambda b: b.update(frame_id="phantom"), "frame_id", "base_link"),
            (lambda b: b.update(units="mm"), "units", "unknown field"),
            (lambda b: b.update(objects={"crate": box()}), "objects", "list"),
            (
                lambda b: b.update(objects=[box(f"b{n}") for n in range(65)]),
                "objects",
                "at most 64",
            ),
            (lambda b: b["objects"].append(box()), "objects[4].id", "more than once"),
            (lambda b: b["objects"].__setitem__(1, "wedge"), "objects[1]", "expected an object"),
            (lambda b: b["objects"][0].update(type="capsule"), "objects[0].type", "one of"),
            (lambda b: b["objects"][0].pop("type"), "objects[0].type", "one of"),
            (lambda b: b["objects"][0].update(id="a b"), "objects[0].id", "characters"),
            (lambda b: b["objects"][0].update(id="i" * 65), "objects[0].id", "characters"),
            (lambda b: b["objects"][0].update(colour="red"), "objects[0].colour", "unknown field"),
            (
                lambda b: b["objects"][0].update(radius_m=0.1),
                "objects[0].radius_m",
                "unknown field",
            ),
            (lambda b: b["objects"][0].pop("size_m"), "objects[0].size_m", "missing"),
            (lambda b: b["objects"][0].pop("pose"), "objects[0].pose", "missing"),
            (lambda b: b["objects"][0].update(size_m=[0.3, 0.2]), "objects[0].size_m", "three"),
            (
                lambda b: b["objects"][0]["size_m"].__setitem__(1, 0.0),
                "objects[0].size_m[1]",
                "greater than 0",
            ),
            (
                lambda b: b["objects"][0]["size_m"].__setitem__(1, -0.2),
                "objects[0].size_m[1]",
                "greater than 0",
            ),
            # 300 mm written where metres are expected.
            (
                lambda b: b["objects"][0]["size_m"].__setitem__(0, 300.0),
                "objects[0].size_m[0]",
                "at most 10",
            ),
            (
                lambda b: b["objects"][0]["size_m"].__setitem__(2, float("inf")),
                "objects[0].size_m[2]",
                "finite",
            ),
            (
                lambda b: b["objects"][0].update(allowed_base_contact=1),
                "objects[0].allowed_base_contact",
                "true or false",
            ),
            (
                lambda b: b["objects"][0]["pose"].update(child_frame="box"),
                "objects[0].pose.child_frame",
                "crate",
            ),
            (
                lambda b: b["objects"][0]["pose"].update(translation_unit="mm"),
                "objects[0].pose.translation_unit",
                "metres",
            ),
            (lambda b: b["objects"][2].update(radius_m=True), "objects[2].radius_m", "number"),
            (lambda b: b["objects"][2].update(height_m=10.5), "objects[2].height_m", "at most 10"),
            (lambda b: b["objects"][3].update(radius_m=0), "objects[3].radius_m", "greater than 0"),
            (lambda b: b["objects"][1]["vertices_m"].pop(), "objects[1].vertices_m", "between 4"),
            (lambda b: b["objects"][1]["triangles"].pop(), "objects[1].triangles", "between 4"),
            (
                lambda b: b["objects"][1].update(vertices_m="none"),
                "objects[1].vertices_m",
                "between 4",
            ),
            (
                lambda b: b["objects"][1]["vertices_m"][2].pop(),
                "objects[1].vertices_m[2]",
                "3 numbers",
            ),
            (
                lambda b: b["objects"][1]["vertices_m"][0].__setitem__(1, float("nan")),
                "objects[1].vertices_m[0][1]",
                "finite",
            ),
            # A mesh in millimetres.
            (
                lambda b: b["objects"][1]["vertices_m"][3].__setitem__(2, 300.0),
                "objects[1].vertices_m[3]",
                "exceed 10 m",
            ),
            (
                lambda b: b["objects"][1]["triangles"][1].__setitem__(2, 4),
                "objects[1].triangles[1][2]",
                "between 0 and 3",
            ),
            (
                lambda b: b["objects"][1]["triangles"][1].__setitem__(0, -1),
                "objects[1].triangles[1][0]",
                "between 0 and 3",
            ),
            (
                lambda b: b["objects"][1]["triangles"][1].__setitem__(0, 1.0),
                "objects[1].triangles[1][0]",
                "integer",
            ),
            (
                lambda b: b["objects"][1]["triangles"][2].__setitem__(1, 1),
                "objects[1].triangles[2]",
                "three different",
            ),
            (
                lambda b: b["objects"][1]["triangles"].__setitem__(3, [0, 3]),
                "objects[1].triangles[3]",
                "three vertex indices",
            ),
        ],
    )
    def test_refusals(
        self, validation: ModuleType, edit: Any, affected: str, fragment: str
    ) -> None:
        body = scene_body()
        edit(body)
        error = refusal(validation, validation.scene_request, body)
        assert error.affected == affected
        assert fragment in error.message

    def test_limits_are_the_documented_ones(self, validation: ModuleType, interface: Any) -> None:
        schemas = interface.document["components"]["schemas"]
        assert (
            schemas["SceneRequest"]["properties"]["objects"]["maxItems"] == validation.MAX_OBJECTS
        )
        mesh = schemas["MeshObject"]["properties"]
        assert mesh["vertices_m"]["maxItems"] == validation.MAX_MESH_VERTICES
        assert mesh["triangles"]["maxItems"] == validation.MAX_MESH_TRIANGLES
        assert schemas["Length"]["maximum"] == validation.MAX_SIZE_M
        assert validation.IDENTIFIER.pattern == schemas["Identifier"]["pattern"]
        assert validation.REVISION.pattern == schemas["Revision"]["pattern"]
        assert validation.MAX_BODY_BYTES == 64 * 1024 * 1024

    def test_accepted_body_conforms_to_the_interface_document(
        self, validation: ModuleType, interface: Any
    ) -> None:
        body = json.loads(json.dumps(scene_body()))
        validation.scene_request(body)
        assert interface.errors(interface.request_schema("PUT", "/v1/scene"), body) == []
        assert interface.errors(interface.request_schema("POST", "/v1/plans"), plan_body()) == []


class TestStopAndEvents:
    def test_stop_reason(self, validation: ModuleType) -> None:
        assert validation.stop_request({}) == ""
        assert validation.stop_request({"reason": "operator"}) == "operator"
        assert validation.stop_request({"reason": "r" * 200}) == "r" * 200
        for body in ({"reason": "r" * 201}, {"reason": 3}, {"reason": None}):
            assert refusal(validation, validation.stop_request, body).affected == "reason"
        assert refusal(validation, validation.stop_request, {"why": "x"}).affected == "why"

    def test_events_query(self, validation: ModuleType) -> None:
        assert validation.events_query({}) == (0, 0.0)
        assert validation.events_query({"after": ["41"], "timeout_s": ["2.5"]}) == (41, 2.5)
        assert validation.events_query({"after": ["3", "9"]}) == (9, 0.0)
        assert validation.events_query({"timeout_s": ["30"]}) == (0, 30.0)

    @pytest.mark.parametrize(
        ("query", "affected"),
        [
            ({"after": ["-1"]}, "after"),
            ({"after": ["1.5"]}, "after"),
            ({"after": [""]}, "after"),
            ({"after": ["9" * 19]}, "after"),
            ({"timeout_s": ["soon"]}, "timeout_s"),
            ({"timeout_s": ["nan"]}, "timeout_s"),
            ({"timeout_s": ["inf"]}, "timeout_s"),
            ({"timeout_s": ["-0.1"]}, "timeout_s"),
            ({"timeout_s": ["30.5"]}, "timeout_s"),
            ({"since": ["3"]}, "since"),
        ],
    )
    def test_bad_events_query(
        self, validation: ModuleType, query: dict[str, list[str]], affected: str
    ) -> None:
        assert refusal(validation, validation.events_query, query).affected == affected
