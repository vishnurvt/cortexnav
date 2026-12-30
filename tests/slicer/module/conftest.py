"""Fixtures for the tests that run the CortexNav module in the real 3D Slicer.

Every test starts the real service process and points the module at it. Slicer runs a
script from ``scripts/``; the script drives the module's own widgets and writes what it
saw to ``result.json``. Where a test must act from outside while the module is open (stop
the service, edit an object behind the module's back), the script asks for a named step
by writing a file and waits until the test has carried it out.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = ROOT / "slicer" / "MRIRobotWorkbench"
SCRIPTS = Path(__file__).resolve().parent / "scripts"
SCREENSHOT_VARIABLE = "CORTEXNAV_SCREENSHOT_DIR"


def _load_service_process() -> Any:
    name = "cortexnav_slicer_service_process"
    if name in sys.modules:
        return sys.modules[name]
    path = ROOT / "tests" / "unit" / "slicer_lib" / "service_process.py"
    spec = importlib.util.spec_from_file_location(name, path)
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


@pytest.fixture
def module_service(service_process: Any, tmp_path: Path) -> Iterator[Any]:
    """A running service of its own for one test."""
    running = service_process.RunningService(tmp_path / "service").start()
    yield running
    running.stop()


@pytest.fixture
def phantom_project(module_service: Any, service_process: Any, phantom_observation: Path) -> str:
    """A project with the two phantom volumes, known to the test's service. Returns its id."""
    directory = service_process.build_phantom_project(
        module_service.data_root / "phantom_study", phantom_observation, project_id="prj_phantom"
    )
    module_service.call("POST", "/projects/open", {"path": str(directory)})
    return "prj_phantom"


@pytest.fixture
def silent_server(service_process: Any) -> Iterator[Any]:
    """A real listener that accepts and never answers, as a hung service would."""
    server = service_process.SilentServer()
    yield server
    server.close()


def _keep_screenshots(out: Path) -> None:
    """Copy the run's screenshots to the directory named by the environment, when one is."""
    wanted = os.environ.get(SCREENSHOT_VARIABLE)
    if not wanted:
        return
    target = Path(wanted)
    target.mkdir(parents=True, exist_ok=True)
    for image in sorted(out.glob("*.png")):
        shutil.copyfile(image, target / image.name)


@pytest.fixture
def run_module(
    run_slicer: Callable[..., Any], tmp_path: Path
) -> Callable[..., tuple[Any, dict[str, Any], Path]]:
    """Run a script of ``scripts/`` in Slicer with the module loaded.

    Returns the run, the script's ``result.json`` and the output directory. ``steps`` maps
    a step name to what the test does when the script asks for it.
    """

    def run(
        script: str,
        service_url: str,
        *args: str,
        steps: dict[str, Callable[[], Any]] | None = None,
        timeout_s: int = 240,
    ) -> tuple[Any, dict[str, Any], Path]:
        out = tmp_path / "out"
        out.mkdir()
        finished: list[Any] = []

        def slicer_run() -> None:
            finished.append(
                run_slicer(
                    SCRIPTS / script,
                    out,
                    *args,
                    timeout_s=timeout_s,
                    module_paths=(MODULE_DIR,),
                    environment={"CORTEXNAV_SERVICE_URL": service_url},
                )
            )

        thread = threading.Thread(target=slicer_run)
        thread.start()
        failures: list[str] = []
        while thread.is_alive():
            for request in sorted(out.glob("*.request")):
                name = request.stem
                answer: dict[str, Any] = {"ok": True}
                try:
                    answer["value"] = (steps or {})[name]()
                except Exception as error:  # reported to the script, and fails the test below
                    answer = {"ok": False, "error": repr(error)}
                    failures.append(f"step {name}: {error!r}")
                request.unlink()
                done = out / f"{name}.done"
                partial = out / f"{name}.partial"
                partial.write_text(json.dumps(answer), encoding="utf-8")
                partial.replace(done)
            time.sleep(0.02)
        thread.join()
        _keep_screenshots(out)
        assert not failures, failures
        result_file = out / "result.json"
        result = json.loads(result_file.read_text(encoding="utf-8")) if result_file.exists() else {}
        return finished[0], result, out

    return run
