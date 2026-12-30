"""Reading the robot bridge interface document and checking JSON against it.

The document is ``interfaces/robot_bridge_v1.yaml`` (OpenAPI 3.1, whose schemas are JSON
Schema 2020-12). Nothing here talks to the robot stack, and the module imports nothing else
from this folder, so tests elsewhere can load it by path.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

DOCUMENT_PATH = Path(__file__).resolve().parents[2] / "interfaces" / "robot_bridge_v1.yaml"
DOCUMENT_URI = "urn:cortexnav:robot-bridge-v1"
HTTP_METHODS = ("get", "put", "post", "delete", "patch", "head", "options")


@dataclass(frozen=True)
class DocumentedExample:
    """One example of the document with the schema it has to satisfy."""

    where: str
    schema: dict[str, Any]
    value: Any


class InterfaceDocument:
    """The parsed interface document with lookups by operation and status."""

    def __init__(self) -> None:
        with DOCUMENT_PATH.open(encoding="utf-8") as handle:
            self.document: dict[str, Any] = yaml.safe_load(handle)
        resource = Resource.from_contents(self.document, default_specification=DRAFT202012)
        self._registry = Registry().with_resource(DOCUMENT_URI, resource)

    def resolve(self, node: dict[str, Any]) -> dict[str, Any]:
        """Follow a local ``$ref`` (``#/a/b``) of a response, example or parameter object."""
        while "$ref" in node and set(node) == {"$ref"}:
            target: Any = self.document
            for part in node["$ref"].removeprefix("#/").split("/"):
                target = target[part]
            node = target
        return node

    def operations(self) -> dict[tuple[str, str], dict[str, Any]]:
        """Operation objects by ``(METHOD, path template)``."""
        found: dict[tuple[str, str], dict[str, Any]] = {}
        for path, item in self.document["paths"].items():
            for method in HTTP_METHODS:
                if method in item:
                    found[(method.upper(), path)] = item[method]
        return found

    def response_schema(self, method: str, path: str, status: int) -> dict[str, Any]:
        """Schema of the JSON body documented for an operation and status.

        Falls back to the operation's ``default`` response when the status is not listed.
        """
        responses = self.operations()[(method, path)]["responses"]
        response = self.resolve(responses.get(str(status), responses.get("default", {})))
        if "content" not in response:
            raise KeyError(f"{method} {path} documents no JSON body for status {status}")
        return response["content"]["application/json"]["schema"]

    def documented_statuses(self, method: str, path: str) -> set[int]:
        """Status codes an operation lists by number."""
        responses = self.operations()[(method, path)]["responses"]
        return {int(code) for code in responses if code != "default"}

    def request_schema(self, method: str, path: str) -> dict[str, Any]:
        """Schema of the JSON request body of an operation."""
        body = self.operations()[(method, path)]["requestBody"]
        return body["content"]["application/json"]["schema"]

    def component(self, name: str) -> dict[str, Any]:
        """A reference to ``#/components/schemas/<name>``, usable with :meth:`errors`."""
        if name not in self.document["components"]["schemas"]:
            raise KeyError(f"the interface document has no schema named {name}")
        return {"$ref": f"#/components/schemas/{name}"}

    def errors(self, schema: dict[str, Any], value: Any) -> list[str]:
        """Violations of ``schema`` by ``value``, as readable lines. Empty when it conforms."""
        validator = Draft202012Validator(_absolute(schema), registry=self._registry)
        return [
            f"{'/'.join(str(part) for part in error.absolute_path) or '<root>'}: {error.message}"
            for error in validator.iter_errors(value)
        ]

    def examples(self) -> Iterator[DocumentedExample]:
        """Every request and response example with the schema of the place that uses it."""
        for (method, path), operation in self.operations().items():
            contents = []
            if "requestBody" in operation:
                contents.append(("request", operation["requestBody"]["content"]))
            for code, response in operation["responses"].items():
                contents.append((f"response {code}", self.resolve(response).get("content", {})))
            for label, content in contents:
                media = content.get("application/json")
                if media is None:
                    continue
                for name, example in media.get("examples", {}).items():
                    yield DocumentedExample(
                        where=f"{method} {path} {label} example {name}",
                        schema=media["schema"],
                        value=self.resolve(example)["value"],
                    )


def _absolute(schema: Any) -> Any:
    """Copy of a schema whose local references point into the registered document."""
    schema = copy.deepcopy(schema)
    stack = [schema]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            reference = node.get("$ref")
            if isinstance(reference, str) and reference.startswith("#/"):
                node["$ref"] = DOCUMENT_URI + reference
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return schema
