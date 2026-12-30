"""Start the real service process and build real project material for the module's tests.

Loaded by path from the ``conftest.py`` of ``tests/unit/slicer_lib`` and of
``tests/slicer/module``. Nothing here is a stand-in: the service is the process that
``python -m mri_robot_service`` starts (with the integration tests' job handlers when asked
for, so that real jobs can run), projects are written by ``ProjectStore`` and the voxels
come from the phantom generator through the real importer.
"""

from __future__ import annotations

import io
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from mri_robot_core.clock import monotonic_ns, s_to_ns
from mri_robot_core.image_io import import_volume
from mri_robot_core.models import FRAME_IMAGE_REFERENCE, image_moving_frame
from mri_robot_core.phantom import generate_phantom_dataset
from mri_robot_core.project import ProjectStore

ROOT = Path(__file__).resolve().parents[3]
LAUNCHER = ROOT / "tests" / "integration" / "service_launcher.py"
CREATED_UTC = "2026-03-04T09:30:00.125000Z"
FIXED_VOLUME_ID = "phantom_t1"
MOVING_VOLUME_ID = "phantom_t2"


def wait_until(condition: Any, *, timeout_s: float, what: str, interval_s: float = 0.02) -> Any:
    """Poll ``condition`` until it returns something true; raise after ``timeout_s`` seconds."""
    deadline = monotonic_ns() + s_to_ns(timeout_s)
    while True:
        value = condition()
        if value:
            return value
        if monotonic_ns() >= deadline:
            raise AssertionError(f"timed out after {timeout_s:g} s waiting for {what}")
        time.sleep(interval_s)


class RunningService:
    """One service process with its own home directory and data root."""

    def __init__(self, root: Path, *, test_handlers: bool = True) -> None:
        self.root = root
        self.home = root / "home"
        self.data_root = root / "data"
        self.home.mkdir(parents=True, exist_ok=True)
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.test_handlers = test_handlers
        self.process: subprocess.Popen[bytes] | None = None
        self.port = 0
        self.url = ""
        self.output_path = root / "service-output.log"

    def _environment(self, port: int) -> dict[str, str]:
        environment = {
            name: value for name, value in os.environ.items() if not name.startswith("CORTEXNAV_")
        }
        environment.update(
            {
                "CORTEXNAV_HOME": str(self.home),
                "CORTEXNAV_PORT": str(port),
                "CORTEXNAV_DATA_ROOTS": str(self.data_root),
                "CORTEXNAV_MAX_WORKERS": "2",
                "CORTEXNAV_CANCEL_GRACE_S": "1.0",
                "CORTEXNAV_TERMINATE_GRACE_S": "1.0",
                "CORTEXNAV_SHUTDOWN_GRACE_S": "0.5",
                "CORTEXNAV_SSE_KEEPALIVE_S": "0.5",
                # Nothing listens there: the robot simulation is not part of these tests.
                "CORTEXNAV_BRIDGE_URL": "http://127.0.0.1:9",
                "PYTHONUNBUFFERED": "1",
            }
        )
        return environment

    def output(self) -> str:
        """Everything the process wrote to standard output and error."""
        if not self.output_path.is_file():
            return ""
        return self.output_path.read_text(encoding="utf-8", errors="replace")

    def start(self, *, port: int = 0) -> RunningService:
        """Start the process and wait until it answers. ``port=0`` lets the system choose."""
        command = [sys.executable, str(LAUNCHER)]
        if not self.test_handlers:
            command = [sys.executable, "-m", "mri_robot_service"]
        runtime_file = self.home / "service.json"
        with open(self.output_path, "ab") as output:
            self.process = subprocess.Popen(
                command,
                env=self._environment(port),
                stdout=output,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                cwd=self.root,
            )
        process = self.process

        def published() -> bool:
            if process.poll() is not None:
                raise AssertionError(
                    f"the service exited with code {process.returncode} during start-up:\n"
                    + self.output()[-4000:]
                )
            if not runtime_file.is_file():
                return False
            try:
                described = json.loads(runtime_file.read_text(encoding="utf-8"))
            except ValueError:
                return False
            if described.get("pid") != process.pid:
                return False
            self.port = int(described["port"])
            self.url = str(described["url"])
            return True

        wait_until(published, timeout_s=60.0, what="the service to publish its runtime file")
        wait_until(self.answers, timeout_s=30.0, what="the service to answer /health")
        return self

    def answers(self) -> bool:
        """True when ``GET /health`` returns 200."""
        try:
            with urllib.request.urlopen(f"{self.url}/health", timeout=5) as response:
                return bool(response.status == 200)
        except (urllib.error.URLError, OSError):
            return False

    @property
    def running(self) -> bool:
        """True while the process has not exited."""
        return self.process is not None and self.process.poll() is None

    def stop(self, *, timeout_s: float = 60.0) -> None:
        """Shut the process down cleanly; kill it if it does not stop in time."""
        if self.process is None or self.process.poll() is not None:
            return
        self.process.send_signal(signal.SIGINT)
        try:
            self.process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=30)

    def call(self, method: str, path: str, body: Any = None) -> Any:
        """Send one request with ``urllib`` and return the decoded JSON answer.

        This is the tests' own way to ask the service what it holds, independent of the
        client under test.
        """
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(f"{self.url}{path}", data=data, method=method)
        if data is not None:
            request.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())

    def submit_job(self, project_id: str, parameters: dict[str, Any]) -> dict[str, Any]:
        """Queue a job of the integration tests' kind (needs ``test_handlers``)."""
        body = {"parameters": parameters, "input_revisions": {}}
        found: dict[str, Any] = self.call("POST", f"/test/projects/{project_id}/jobs", body)
        return found


def generate_phantom(directory: Path) -> Path:
    """Generate the default phantom image set and return its observation folder."""
    return generate_phantom_dataset(directory).observation_dir


def _npy_bytes(data_ijk: Any) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, data_ijk, allow_pickle=False)
    return buffer.getvalue()


def build_phantom_project(directory: Path, observation_dir: Path, *, project_id: str) -> Path:
    """Write a project that holds the generated phantom's two sequences as real volumes.

    The NIfTI files are read by the real importer; the voxel arrays are stored as
    artifacts in the project's own format. ``phantom_t1`` is the reference image and
    ``phantom_t2`` a moving image. Returns the project directory.
    """
    store = ProjectStore.create(directory, name="Phantom study", project_id=project_id)
    for volume_id in (FIXED_VOLUME_ID, MOVING_VOLUME_ID):
        imported = import_volume(observation_dir / "images" / f"{volume_id}.nii.gz")
        artifact = store.add_artifact(
            _npy_bytes(imported.data_ijk), extension="npy", media_type="application/x-npy"
        )
        fixed = volume_id == FIXED_VOLUME_ID
        store.put(
            imported.to_volume(
                id=volume_id,
                label="Phantom T1" if fixed else "Phantom T2",
                frame=FRAME_IMAGE_REFERENCE if fixed else image_moving_frame(volume_id),
                data_origin="synthetic_phantom",
                artifact=artifact,
                created_utc=CREATED_UTC,
            ),
            expected_revision=0,
        )
    return directory


class SilentServer:
    """A listener that accepts connections and never answers them."""

    def __init__(self) -> None:
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(16)
        self.port: int = self._listener.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._accepted: list[socket.socket] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._accept, daemon=True)
        self._thread.start()

    def _accept(self) -> None:
        self._listener.settimeout(0.1)
        while not self._stop.is_set():
            try:
                connection, _ = self._listener.accept()
            except (TimeoutError, OSError):
                continue
            self._accepted.append(connection)

    @property
    def accepted(self) -> int:
        """Connections accepted so far."""
        return len(self._accepted)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        for connection in self._accepted:
            connection.close()
        self._listener.close()


def closed_port() -> int:
    """Return a loopback port on which nothing listens."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
    return port
