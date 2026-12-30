"""The robot bridge's HTTP adapter, loaded from the source tree without ROS.

The adapter's package lives in ``ros2_ws/src/mri_robot_bridge`` and is installed by the ROS
build. Its modules for validation, errors, transforms, payload rules, the start-up scene,
the hardware identity and the robot model import nothing from ROS, so they are loaded here
by path and tested with the project's own interpreter. The modules that talk to ROS are
covered by ``tests/robot``.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
PACKAGE_NAME = "mri_robot_bridge"
PACKAGE_DIR = REPO_ROOT / "ros2_ws" / "src" / "mri_robot_bridge" / PACKAGE_NAME
OPENAPI_SUPPORT = REPO_ROOT / "tests" / "robot" / "openapi_support.py"


def _load(name: str, path: Path, package_dir: Path | None = None) -> ModuleType:
    """Import a module from a file under a given name; a package when ``package_dir`` is set."""
    search = None if package_dir is None else [str(package_dir)]
    spec = importlib.util.spec_from_file_location(name, path, submodule_search_locations=search)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _adapter_package() -> ModuleType:
    loaded = sys.modules.get(PACKAGE_NAME)
    if loaded is None:
        return _load(PACKAGE_NAME, PACKAGE_DIR / "__init__.py", PACKAGE_DIR)
    origin = Path(str(loaded.__file__)).resolve()
    assert origin == PACKAGE_DIR / "__init__.py", (
        f"{PACKAGE_NAME} was already imported from {origin}; these tests need the source tree"
    )
    return loaded


@pytest.fixture(scope="session")
def adapter_module() -> Callable[[str], ModuleType]:
    """Import one module of the adapter package by its short name, for example ``errors``."""
    _adapter_package()

    def load(name: str) -> ModuleType:
        module = importlib.import_module(f"{PACKAGE_NAME}.{name}")
        assert Path(str(module.__file__)).resolve().parent == PACKAGE_DIR
        return module

    return load


@pytest.fixture(scope="session")
def errors(adapter_module: Callable[[str], ModuleType]) -> ModuleType:
    return adapter_module("errors")


@pytest.fixture(scope="session")
def transforms(adapter_module: Callable[[str], ModuleType]) -> ModuleType:
    return adapter_module("transforms")


@pytest.fixture(scope="session")
def validation(adapter_module: Callable[[str], ModuleType]) -> ModuleType:
    return adapter_module("validation")


@pytest.fixture(scope="session")
def payload(adapter_module: Callable[[str], ModuleType]) -> ModuleType:
    return adapter_module("payload")


@pytest.fixture(scope="session")
def default_scene(adapter_module: Callable[[str], ModuleType]) -> ModuleType:
    return adapter_module("default_scene")


@pytest.fixture(scope="session")
def backend_identity(adapter_module: Callable[[str], ModuleType]) -> ModuleType:
    return adapter_module("backend_identity")


@pytest.fixture(scope="session")
def robot_model(adapter_module: Callable[[str], ModuleType]) -> ModuleType:
    return adapter_module("robot_model")


@pytest.fixture(scope="session")
def interface() -> Any:
    """The interface document ``interfaces/robot_bridge_v1.yaml`` with its schema lookups."""
    support = _load("cortexnav_robot_openapi_support", OPENAPI_SUPPORT)
    return support.InterfaceDocument()
