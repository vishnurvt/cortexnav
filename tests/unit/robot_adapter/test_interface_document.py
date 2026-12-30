"""The robot bridge interface document is well-formed down to its last schema keyword."""

from __future__ import annotations

from typing import Any

import pytest
from openapi_spec_validator import validate

#: JSON Schema 2020-12 and OpenAPI 3.1 keywords the document uses.
SCHEMA_KEYWORDS = {
    "$ref",
    "additionalProperties",
    "allOf",
    "anyOf",
    "const",
    "default",
    "dependentRequired",
    "description",
    "discriminator",
    "enum",
    "examples",
    "exclusiveMaximum",
    "exclusiveMinimum",
    "format",
    "items",
    "maxItems",
    "maxLength",
    "maximum",
    "minItems",
    "minLength",
    "minimum",
    "oneOf",
    "pattern",
    "properties",
    "propertyNames",
    "required",
    "title",
    "type",
}
SUBSCHEMA_MAPS = {"properties"}
SUBSCHEMA_LISTS = {"allOf", "anyOf", "oneOf"}
SUBSCHEMAS = {"items", "additionalProperties", "propertyNames"}


def unknown_keywords(schema: Any, where: str) -> list[str]:
    """Paths of members that are not schema keywords, anywhere below ``schema``."""
    if not isinstance(schema, dict):
        return []
    found = [f"{where}/{key}" for key in schema if key not in SCHEMA_KEYWORDS]
    for key in SUBSCHEMA_MAPS & set(schema):
        for name, child in schema[key].items():
            found += unknown_keywords(child, f"{where}/{key}/{name}")
    for key in SUBSCHEMA_LISTS & set(schema):
        for index, child in enumerate(schema[key]):
            found += unknown_keywords(child, f"{where}/{key}/{index}")
    for key in SUBSCHEMAS & set(schema):
        found += unknown_keywords(schema[key], f"{where}/{key}")
    return found


def test_document_is_valid_openapi(interface: Any) -> None:
    validate(interface.document)
    assert interface.document["openapi"].startswith("3.1")


def test_every_schema_member_is_a_keyword(interface: Any) -> None:
    """A description with an unquoted comma in a flow mapping would add a stray member."""
    found: list[str] = []
    for name, schema in interface.document["components"]["schemas"].items():
        found += unknown_keywords(schema, f"#/components/schemas/{name}")
    assert found == []


def test_keyword_check_sees_a_stray_member() -> None:
    schema = {
        "type": "object",
        "properties": {
            "message": {"type": "string", "description": "What happened", "in words.": None}
        },
        "oneOf": [{"items": {"type": "number", "units": "m"}}],
    }
    assert unknown_keywords(schema, "#") == [
        "#/properties/message/in words.",
        "#/oneOf/0/items/units",
    ]


@pytest.mark.parametrize(
    "name", ["SceneRequest", "PlanRequest", "TransformInput", "BoxObject", "MeshObject"]
)
def test_request_schemas_reject_unknown_members(interface: Any, name: str) -> None:
    assert interface.document["components"]["schemas"][name]["additionalProperties"] is False
