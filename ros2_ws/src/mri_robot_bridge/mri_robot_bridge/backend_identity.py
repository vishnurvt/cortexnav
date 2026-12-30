# Copyright 2026 CortexNav contributors
# SPDX-License-Identifier: Apache-2.0
"""Identity of the ros2_control hardware backend.

The robot side of CortexNav may only run on mock hardware. This module decides, from what
is actually loaded, whether that holds: the ``<ros2_control>`` blocks of the robot
description held by the controller manager, and the hardware components the controller
manager reports. It has no ROS dependency so that it can be tested on its own.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

#: The only hardware plugin this project may run on. A constant, not a setting.
MOCK_HARDWARE_PLUGIN = "mock_components/GenericSystem"


@dataclass(frozen=True)
class DescribedHardware:
    """One ``<ros2_control>`` block of a robot description."""

    name: str
    type: str
    plugin: str


@dataclass(frozen=True)
class LoadedHardware:
    """One hardware component reported by the controller manager."""

    name: str
    type: str
    plugin: str
    state: str


@dataclass(frozen=True)
class BackendVerdict:
    """Outcome of the check.

    ``verified`` is true only when both sources were read, each names at least one
    component, and every component is the mock plugin. ``violation`` is true when a
    different plugin was seen; the adapter never clears it.
    """

    complete: bool = False
    verified: bool = False
    violation: bool = False
    plugin: str = ""
    detail: str = "the hardware backend has not been checked yet"
    described: Sequence[DescribedHardware] = field(default_factory=tuple)
    loaded: Sequence[LoadedHardware] = field(default_factory=tuple)

    def to_json(self) -> dict[str, Any]:
        """Serialise for ``GET /v1/health``."""
        return {
            "expected_hardware_plugin": MOCK_HARDWARE_PLUGIN,
            "hardware_plugin": self.plugin or None,
            "verified": self.verified,
            "violation": self.violation,
            "check_complete": self.complete or self.violation,
            "detail": self.detail,
            "description_hardware": [
                {"name": item.name, "type": item.type, "plugin": item.plugin}
                for item in self.described
            ],
            "hardware_components": [
                {"name": item.name, "type": item.type, "plugin": item.plugin, "state": item.state}
                for item in self.loaded
            ],
        }


def parse_described_hardware(urdf_xml: str) -> list[DescribedHardware]:
    """Read the ``<ros2_control>`` hardware blocks of URDF text.

    Raises ``ValueError`` when the text is not a well-formed robot description.
    """
    try:
        root = ET.fromstring(urdf_xml)
    except ET.ParseError as error:
        raise ValueError(f"the robot description is not well-formed XML: {error}") from error
    if root.tag != "robot":
        raise ValueError("the robot description has no <robot> root element")
    hardware: list[DescribedHardware] = []
    for control in root.findall("ros2_control"):
        plugins = [(plugin.text or "").strip() for plugin in control.findall("hardware/plugin")]
        # Several <plugin> elements are joined so that an extra one is seen and rejected.
        hardware.append(
            DescribedHardware(
                name=control.get("name", ""),
                type=control.get("type", ""),
                plugin=",".join(plugins),
            )
        )
    return hardware


def evaluate_backend(
    described: Sequence[DescribedHardware], loaded: Sequence[LoadedHardware]
) -> BackendVerdict:
    """Compare the described and the loaded hardware with the mock plugin."""
    described = tuple(described)
    loaded = tuple(loaded)
    for item in described:
        if item.plugin != MOCK_HARDWARE_PLUGIN:
            return BackendVerdict(
                complete=True,
                violation=True,
                plugin=item.plugin,
                detail=(
                    f"the loaded robot description declares hardware plugin '{item.plugin}' for "
                    f"ros2_control block '{item.name}'; only '{MOCK_HARDWARE_PLUGIN}' is allowed"
                ),
                described=described,
                loaded=loaded,
            )
    for item in loaded:
        if item.plugin != MOCK_HARDWARE_PLUGIN:
            return BackendVerdict(
                complete=True,
                violation=True,
                plugin=item.plugin,
                detail=(
                    f"the controller manager has loaded hardware component '{item.name}' with "
                    f"plugin '{item.plugin}'; only '{MOCK_HARDWARE_PLUGIN}' is allowed"
                ),
                described=described,
                loaded=loaded,
            )
    if not described:
        return BackendVerdict(
            complete=True,
            detail="the loaded robot description has no ros2_control hardware block",
            described=described,
            loaded=loaded,
        )
    if not loaded:
        return BackendVerdict(
            complete=True,
            detail="the controller manager reports no hardware component",
            described=described,
            loaded=loaded,
        )
    return BackendVerdict(
        complete=True,
        verified=True,
        plugin=MOCK_HARDWARE_PLUGIN,
        detail=(
            f"{len(described)} described and {len(loaded)} loaded hardware component(s), "
            f"all '{MOCK_HARDWARE_PLUGIN}'"
        ),
        described=described,
        loaded=loaded,
    )
