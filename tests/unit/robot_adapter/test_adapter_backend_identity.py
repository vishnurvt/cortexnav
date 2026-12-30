"""The hardware identity check: only the mock hardware plugin is ever accepted."""

from __future__ import annotations

from types import ModuleType
from typing import Any

import pytest

MOCK = "mock_components/GenericSystem"
REAL = "ur_robot_driver/URPositionHardwareInterface"


def urdf(*blocks: str) -> str:
    return '<robot name="cell"><link name="base_link"/>' + "".join(blocks) + "</robot>"


def control(name: str, *plugins: str, kind: str = "system") -> str:
    inner = "".join(f"<plugin> {plugin} </plugin>" for plugin in plugins)
    return f'<ros2_control name="{name}" type="{kind}"><hardware>{inner}</hardware></ros2_control>'


def test_constant_is_the_mock_plugin(backend_identity: ModuleType) -> None:
    assert backend_identity.MOCK_HARDWARE_PLUGIN == MOCK


def test_described_hardware_is_read(backend_identity: ModuleType) -> None:
    described = backend_identity.parse_described_hardware(
        urdf(control("arm", MOCK), control("gripper", REAL, kind="actuator"))
    )
    assert [(item.name, item.type, item.plugin) for item in described] == [
        ("arm", "system", MOCK),
        ("gripper", "actuator", REAL),
    ]
    assert backend_identity.parse_described_hardware(urdf()) == []
    # A second plugin in one block is not hidden behind the first.
    joined = backend_identity.parse_described_hardware(urdf(control("arm", MOCK, REAL)))
    assert joined[0].plugin == f"{MOCK},{REAL}"
    assert backend_identity.parse_described_hardware(urdf(control("arm")))[0].plugin == ""


@pytest.mark.parametrize(
    ("text", "fragment"),
    [("<robot><link></robot>", "well-formed"), ("", "well-formed"), ("<sdf/>", "<robot> root")],
)
def test_text_that_is_not_a_robot_description(
    backend_identity: ModuleType, text: str, fragment: str
) -> None:
    with pytest.raises(ValueError, match=fragment):
        backend_identity.parse_described_hardware(text)


def verdict(backend_identity: ModuleType, described: list[str], loaded: list[str]) -> Any:
    return backend_identity.evaluate_backend(
        [backend_identity.DescribedHardware(f"d{n}", "system", p) for n, p in enumerate(described)],
        [
            backend_identity.LoadedHardware(f"l{n}", "system", p, "active")
            for n, p in enumerate(loaded)
        ],
    )


def test_mock_everywhere_is_verified(backend_identity: ModuleType) -> None:
    result = verdict(backend_identity, [MOCK], [MOCK, MOCK])
    assert (result.complete, result.verified, result.violation) == (True, True, False)
    assert result.plugin == MOCK
    assert "1 described and 2 loaded" in result.detail


@pytest.mark.parametrize(
    ("described", "loaded", "named"),
    [
        ([REAL], [MOCK], "d0"),
        ([MOCK, REAL], [MOCK], "d1"),
        ([MOCK], [REAL], "l0"),
        ([MOCK], [MOCK, REAL], "l1"),
        ([f"{MOCK},{REAL}"], [MOCK], "d0"),
        ([""], [MOCK], "d0"),
        ([MOCK.upper()], [MOCK], "d0"),
        ([REAL], [], "d0"),
        ([], [REAL], "l0"),
    ],
)
def test_any_other_plugin_is_a_violation(
    backend_identity: ModuleType, described: list[str], loaded: list[str], named: str
) -> None:
    result = verdict(backend_identity, described, loaded)
    assert (result.verified, result.violation, result.complete) == (False, True, True)
    assert result.plugin != MOCK
    assert f"'{named}'" in result.detail
    assert MOCK in result.detail
    document = result.to_json()
    assert document["verified"] is False
    assert document["violation"] is True
    assert document["check_complete"] is True


@pytest.mark.parametrize(
    ("described", "loaded", "fragment"),
    [
        ([], [MOCK], "no ros2_control hardware block"),
        ([MOCK], [], "no hardware component"),
        ([], [], "no ros2_control"),
    ],
)
def test_nothing_to_compare_is_not_verified(
    backend_identity: ModuleType, described: list[str], loaded: list[str], fragment: str
) -> None:
    result = verdict(backend_identity, described, loaded)
    assert (result.verified, result.violation, result.complete) == (False, False, True)
    assert fragment in result.detail
    assert result.plugin == ""


def test_health_document(backend_identity: ModuleType, interface: Any) -> None:
    unchecked = backend_identity.BackendVerdict().to_json()
    assert unchecked == {
        "expected_hardware_plugin": MOCK,
        "hardware_plugin": None,
        "verified": False,
        "violation": False,
        "check_complete": False,
        "detail": "the hardware backend has not been checked yet",
        "description_hardware": [],
        "hardware_components": [],
    }
    verified = verdict(backend_identity, [MOCK], [MOCK]).to_json()
    assert verified["hardware_plugin"] == MOCK
    assert verified["description_hardware"] == [{"name": "d0", "type": "system", "plugin": MOCK}]
    assert verified["hardware_components"] == [
        {"name": "l0", "type": "system", "plugin": MOCK, "state": "active"}
    ]
    documented = set(interface.document["components"]["schemas"]["Backend"]["properties"])
    assert set(verified) <= documented
