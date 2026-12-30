# Copyright 2026 CortexNav contributors
# SPDX-License-Identifier: Apache-2.0
"""Display model of the robot, read from the loaded robot description.

``GET /v1/robot_model`` gives another program what it needs to draw the robot: the links,
the local mesh file of each link that has one, and the fixed transform from the link frame
to the mesh. The meshes are the collision meshes named in the URDF (binary STL files in
metres). Together with the per-link transforms of ``GET /v1/state`` this places every mesh
in ``base_link``.
"""

from __future__ import annotations

import hashlib
import os
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from typing import Any

from .transforms import Matrix4, identity, matrix_from_xyz_rpy, transform_json

PackageResolver = Callable[[str], str]


def _floats(text: str | None, default: Sequence[float]) -> list[float]:
    if text is None:
        return [float(v) for v in default]
    return [float(v) for v in text.split()]


def _origin(element: ET.Element | None) -> Matrix4:
    if element is None:
        return identity()
    return matrix_from_xyz_rpy(
        _floats(element.get("xyz"), (0, 0, 0)), _floats(element.get("rpy"), (0, 0, 0))
    )


def _multiply(a: Matrix4, b: Matrix4) -> Matrix4:
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def resolve_mesh_path(uri: str, resolve_package: PackageResolver) -> str:
    """Turn a URDF mesh URI into an absolute local path.

    ``package://<name>/<path>`` is resolved through the package share directory, and
    ``file://`` and plain paths are taken as they are.
    """
    if uri.startswith("package://"):
        package, _, relative = uri[len("package://") :].partition("/")
        return os.path.join(resolve_package(package), relative)
    if uri.startswith("file://"):
        return uri[len("file://") :]
    return uri


def fixed_transform(root: ET.Element, parent_link: str, child_link: str) -> Matrix4 | None:
    """``T_parent_link_from_child_link`` along fixed joints only, or ``None`` if not rigid."""
    by_child = {joint.find("child").get("link"): joint for joint in root.findall("joint")}
    chain: list[ET.Element] = []
    link = child_link
    while link != parent_link:
        joint = by_child.get(link)
        if joint is None or joint.get("type") != "fixed":
            return None
        chain.append(joint)
        link = joint.find("parent").get("link")
    transform = identity()
    for joint in reversed(chain):
        transform = _multiply(transform, _origin(joint.find("origin")))
    return transform


def build_robot_model(
    urdf_xml: str,
    resolve_package: PackageResolver,
    *,
    base_frame: str,
    tip_frame: str,
    flange_frame: str = "tool0",
) -> dict[str, Any]:
    """Build the ``GET /v1/robot_model`` document from URDF text."""
    root = ET.fromstring(urdf_xml)
    links: list[dict[str, Any]] = []
    for link in root.findall("link"):
        name = link.get("name", "")
        meshes: list[dict[str, Any]] = []
        for index, collision in enumerate(link.findall("collision")):
            mesh = collision.find("geometry/mesh")
            if mesh is None:
                continue
            path = resolve_mesh_path(mesh.get("filename", ""), resolve_package)
            meshes.append(
                {
                    "path": path,
                    "exists": os.path.isfile(path),
                    "format": os.path.splitext(path)[1].lstrip(".").lower(),
                    "source": "collision",
                    "unit": "m",
                    "scale": _floats(mesh.get("scale"), (1, 1, 1)),
                    "T_link_from_mesh": transform_json(
                        name, f"{name}/collision_mesh_{index}", _origin(collision.find("origin"))
                    ),
                }
            )
        links.append({"name": name, "meshes": meshes})

    joints: list[dict[str, Any]] = []
    for joint in root.findall("joint"):
        kind = joint.get("type", "")
        entry: dict[str, Any] = {
            "name": joint.get("name", ""),
            "type": kind,
            "parent_link": joint.find("parent").get("link"),
            "child_link": joint.find("child").get("link"),
        }
        limit = joint.find("limit")
        if kind in ("revolute", "prismatic") and limit is not None:
            entry["limits"] = {
                "lower": float(limit.get("lower", "0")),
                "upper": float(limit.get("upper", "0")),
                "velocity": float(limit.get("velocity", "0")),
            }
        joints.append(entry)

    tool = fixed_transform(root, flange_frame, tip_frame)
    hardware = [
        {
            "name": control.get("name", ""),
            "type": control.get("type", ""),
            "plugin": ",".join((p.text or "").strip() for p in control.findall("hardware/plugin")),
        }
        for control in root.findall("ros2_control")
    ]
    return {
        "robot_name": root.get("name", ""),
        "base_frame": base_frame,
        "tip_frame": tip_frame,
        "flange_frame": flange_frame,
        "urdf_sha256": hashlib.sha256(urdf_xml.encode("utf-8")).hexdigest(),
        "link_names": [link["name"] for link in links],
        "links": links,
        "joints": joints,
        "movable_joint_names": [
            j["name"] for j in joints if j["type"] in ("revolute", "continuous", "prismatic")
        ],
        "hardware": hardware,
        "T_tool0_from_pointer_tip": None
        if tool is None
        else transform_json(flange_frame, tip_frame, tool),
    }


def tool_calibration_json(
    calibration: dict[str, Any], urdf_tool: dict[str, Any] | None, source_path: str
) -> dict[str, Any]:
    """Describe the tool calibration file and whether the loaded URDF agrees with it."""
    matrix = [[float(v) for v in row] for row in calibration["T_tool0_from_pointer_tip"]]
    consistent = False
    if urdf_tool is not None:
        loaded = urdf_tool["matrix"]
        consistent = all(
            abs(matrix[i][j] - loaded[i][j]) <= 1.0e-9 for i in range(4) for j in range(4)
        )
    return {
        "calibration_id": str(calibration["calibration_id"]),
        "calibration_version": str(calibration["calibration_version"]),
        "kind": str(calibration.get("kind", "")),
        "source_file": source_path,
        "pointing_axis_in_pointer_tip": [
            float(v) for v in calibration["pointing_axis_in_pointer_tip"]
        ],
        "T_tool0_from_pointer_tip": transform_json(
            str(calibration["parent_frame"]), str(calibration["child_frame"]), matrix
        ),
        "consistent_with_loaded_urdf": consistent,
    }
