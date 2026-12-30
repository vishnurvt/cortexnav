"""Fixtures for the tests of the Slicer module's plain-Python library.

The library lives beside the module, not in an installed package, so it is put on the
import path here. It needs nothing but the standard library and NumPy, which is how it runs
inside Slicer. The client and the event reader are tested against the real service process.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = ROOT / "slicer" / "MRIRobotWorkbench"
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))


def _load_service_process() -> Any:
    name = "cortexnav_slicer_service_process"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).with_name("service_process.py")
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def service_process() -> Any:
    """The helper module that starts services and builds project material."""
    return _load_service_process()


@pytest.fixture(scope="session")
def phantom_observation(service_process: Any, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The generated phantom image set (observation part only), made once per run."""
    found: Path = service_process.generate_phantom(tmp_path_factory.mktemp("phantom") / "set")
    return found


@pytest.fixture(scope="module")
def service(service_process: Any, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    """A running service with the integration tests' job handlers, shared by one module."""
    running = service_process.RunningService(tmp_path_factory.mktemp("service")).start()
    yield running
    running.stop()


@pytest.fixture
def fresh_service(service_process: Any, tmp_path: Path) -> Iterator[Any]:
    """A service of its own for a test that stops and restarts it."""
    running = service_process.RunningService(tmp_path / "service").start()
    yield running
    running.stop()


@pytest.fixture(scope="module")
def phantom_project(service: Any, service_process: Any, phantom_observation: Path) -> str:
    """A project with the two phantom volumes, opened in the shared service. Returns its id."""
    directory = service_process.build_phantom_project(
        service.data_root / "phantom_study", phantom_observation, project_id="prj_phantom"
    )
    service.call("POST", "/projects/open", {"path": str(directory)})
    return "prj_phantom"


@pytest.fixture
def silent_server(service_process: Any) -> Iterator[Any]:
    """A real listener that accepts and never answers, as a hung service would."""
    server = service_process.SilentServer()
    yield server
    server.close()


@pytest.fixture
def closed_port(service_process: Any) -> int:
    """A loopback port on which nothing listens."""
    port: int = service_process.closed_port()
    return port
