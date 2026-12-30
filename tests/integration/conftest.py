"""Fixtures for the service integration tests.

These tests start the real service process on a free loopback port with a temporary
``CORTEXNAV_HOME`` and drive it over HTTP. Nothing is mocked: jobs run in real child
processes, projects live in real directories, and the event stream is read over a real
connection.

Durations are measured on the raw monotonic clock (``mri_robot_core.clock``), the same clock
the service uses, so a reading taken in the test process can be compared with one taken in
the service.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import importlib.util
import io
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import numpy as np
import psutil
import pytest

from mri_robot_core.clock import monotonic_ns, ns_to_s, s_to_ns
from mri_robot_core.models import (
    FRAME_IMAGE_REFERENCE,
    ImportPolicy,
    Volume,
    image_moving_frame,
)
from mri_robot_core.phantom import generate_phantom_dataset
from mri_robot_core.project import ProjectStore

LAUNCHER = Path(__file__).with_name("service_launcher.py")
MEASUREMENTS = pytest.StashKey[dict[str, Any]]()

FIXED_VOLUME_ID = "vol_t1"
MOVING_VOLUME_ID = "vol_t2"
CREATED_UTC = "2026-03-04T09:30:00.125000Z"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark every test of this folder as an integration test."""
    here = Path(__file__).parent
    for item in items:
        if here in item.path.parents:
            item.add_marker(pytest.mark.integration)


def pytest_terminal_summary(terminalreporter: Any, config: pytest.Config) -> None:
    """Print the latencies and durations the tests measured."""
    measured = config.stash.get(MEASUREMENTS, {})
    if not measured:
        return
    terminalreporter.section("service measurements")
    for name in sorted(measured):
        terminalreporter.write_line(f"{name}: {json.dumps(measured[name], sort_keys=True)}")


@pytest.fixture(scope="session")
def measurements(request: pytest.FixtureRequest) -> dict[str, Any]:
    """Where tests record what they measured; printed at the end of the run."""
    return request.config.stash.setdefault(MEASUREMENTS, {})


# --------------------------------------------------------------------------------------
# Waiting
# --------------------------------------------------------------------------------------


def wait_until(
    condition: Callable[[], Any], *, timeout_s: float, what: str, interval_s: float = 0.02
) -> Any:
    """Poll ``condition`` until it returns something true; fail the test after ``timeout_s``."""
    deadline = monotonic_ns() + s_to_ns(timeout_s)
    while True:
        value = condition()
        if value:
            return value
        if monotonic_ns() >= deadline:
            pytest.fail(f"timed out after {timeout_s:g} s waiting for {what}")
        time.sleep(interval_s)


def process_exists(pid: int) -> bool:
    """True while a process with this id exists and is not a zombie."""
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


# --------------------------------------------------------------------------------------
# The service process
# --------------------------------------------------------------------------------------


class ServiceProcess:
    """One running service process and an HTTP client for it."""

    def __init__(self, home: Path, command: list[str], environment: dict[str, str]) -> None:
        self.home = home
        self.command = command
        self.environment = environment
        self.process: subprocess.Popen[bytes] | None = None
        self.url = ""
        self.port = 0
        self.output_path = home.parent / f"{home.name}-output.log"
        self.client: httpx.Client | None = None
        self.startup_s = 0.0

    @property
    def pid(self) -> int:
        assert self.process is not None
        return self.process.pid

    def output(self) -> str:
        """Everything the process wrote to standard output and error."""
        if not self.output_path.is_file():
            return ""
        return self.output_path.read_text(encoding="utf-8", errors="replace")

    def start(self) -> ServiceProcess:
        """Start the process and wait until it answers on its port."""
        runtime_file = self.home / "service.json"
        started = monotonic_ns()
        with open(self.output_path, "ab") as output:
            self.process = subprocess.Popen(
                self.command,
                env=self.environment,
                stdout=output,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                cwd=self.home.parent,
            )

        def ready() -> bool:
            assert self.process is not None
            if self.process.poll() is not None:
                pytest.fail(
                    f"the service exited with code {self.process.returncode} during start-up:\n"
                    + self.output()[-4000:]
                )
            if not runtime_file.is_file():
                return False
            try:
                described = json.loads(runtime_file.read_text(encoding="utf-8"))
            except ValueError:
                return False
            if described.get("pid") != self.process.pid:
                return False
            self.port = int(described["port"])
            self.url = str(described["url"])
            return True

        wait_until(ready, timeout_s=60.0, what="the service to publish its runtime file")
        self.client = httpx.Client(base_url=self.url, trust_env=False, timeout=30.0)
        wait_until(lambda: self._answers(), timeout_s=30.0, what="the service to answer /health")
        self.startup_s = ns_to_s(monotonic_ns() - started)
        return self

    def _answers(self) -> bool:
        assert self.client is not None
        try:
            return self.client.get("/health").status_code == 200
        except httpx.TransportError:
            return False

    def stop(self, *, timeout_s: float = 60.0) -> int:
        """Ask the process to shut down cleanly and return its exit code."""
        assert self.process is not None
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
        try:
            code = self.process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=30)
            pytest.fail(
                f"the service did not shut down within {timeout_s:g} s:\n" + self.output()[-4000:]
            )
        self._close_client()
        return code

    def kill(self) -> None:
        """End the process abruptly, as a crash or a power cut would."""
        assert self.process is not None
        self.process.kill()
        self.process.wait(timeout=30)
        self._close_client()

    def _close_client(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None

    def discard(self) -> None:
        """Make sure nothing is left running (test teardown)."""
        if self.process is not None and self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=30)
        self._close_client()

    # ---------------------------------------------------------------- HTTP helpers

    def request(self, method: str, path: str, **arguments: Any) -> httpx.Response:
        assert self.client is not None
        return self.client.request(method, path, **arguments)

    def get(self, path: str, **arguments: Any) -> httpx.Response:
        return self.request("GET", path, **arguments)

    def post(self, path: str, **arguments: Any) -> httpx.Response:
        return self.request("POST", path, **arguments)

    def put(self, path: str, **arguments: Any) -> httpx.Response:
        return self.request("PUT", path, **arguments)

    def delete(self, path: str, **arguments: Any) -> httpx.Response:
        return self.request("DELETE", path, **arguments)

    def ok(self, method: str, path: str, *, status: int = 200, **arguments: Any) -> Any:
        """Send a request, require the given status and return the JSON body."""
        response = self.request(method, path, **arguments)
        assert response.status_code == status, (
            f"{method} {path} returned {response.status_code}, expected {status}: {response.text}"
        )
        return response.json()

    def submit(
        self,
        project_id: str,
        parameters: dict[str, Any],
        *,
        input_revisions: dict[str, int] | None = None,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        """Queue a job of the test kind and return it."""
        headers = {} if trace_id is None else {"X-Trace-Id": trace_id}
        job: dict[str, Any] = self.ok(
            "POST",
            f"/test/projects/{project_id}/jobs",
            status=202,
            json={"parameters": parameters, "input_revisions": input_revisions or {}},
            headers=headers,
        )
        return job

    def job(self, job_id: str) -> dict[str, Any]:
        found: dict[str, Any] = self.ok("GET", f"/jobs/{job_id}")
        return found

    def wait_for_job(
        self, job_id: str, states: tuple[str, ...], *, timeout_s: float = 60.0
    ) -> dict[str, Any]:
        """Poll a job until it is in one of ``states`` and return it."""

        def reached() -> dict[str, Any] | None:
            job = self.job(job_id)
            return job if job["state"] in states else None

        found: dict[str, Any] = wait_until(
            reached, timeout_s=timeout_s, what=f"job {job_id} to become {' or '.join(states)}"
        )
        return found

    def stream(self, project_id: str, **arguments: Any) -> EventStream:
        """Open the project's event stream in a background reader."""
        return EventStream(self.url, project_id, **arguments).open()


# --------------------------------------------------------------------------------------
# The event stream
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StreamEvent:
    """One event as received: its id, type, decoded data and the two clock readings."""

    sequence: int
    type: str
    data: dict[str, Any]
    emitted_ns: int | None
    received_ns: int

    @property
    def payload(self) -> dict[str, Any]:
        found: dict[str, Any] = self.data["payload"]
        return found

    @property
    def job_id(self) -> str | None:
        found: str | None = self.data["job_id"]
        return found

    @property
    def latency_s(self) -> float | None:
        """Seconds from commit in the service to receipt here, when the service said when."""
        if self.emitted_ns is None:
            return None
        return ns_to_s(self.received_ns - self.emitted_ns)


@dataclass
class EventStream:
    """A Server-Sent Events client that records everything it receives."""

    base_url: str
    project_id: str
    last_event_id: int | None = None
    as_query: bool = False
    read_delay_s: float = 0.0
    events: list[StreamEvent] = field(default_factory=list)
    comments: list[str] = field(default_factory=list)
    retry_ms: int | None = None
    status_code: int | None = None
    headers: dict[str, str] = field(default_factory=dict)
    error_body: dict[str, Any] | None = None
    failure: Exception | None = None

    def __post_init__(self) -> None:
        self._condition = threading.Condition()
        self._opened = threading.Event()
        self.ended = threading.Event()
        address = urlsplit(self.base_url)
        self._connection = http.client.HTTPConnection(address.hostname, address.port, timeout=30)
        self._thread = threading.Thread(target=self._read, name="sse-reader", daemon=True)

    def open(self) -> EventStream:
        self._thread.start()
        assert self._opened.wait(timeout=30), "the event stream did not open"
        return self

    def _read(self) -> None:
        headers = {"Accept": "text/event-stream"}
        path = f"/projects/{self.project_id}/events"
        if self.last_event_id is not None:
            if self.as_query:
                path += f"?last_event_id={self.last_event_id}"
            else:
                headers["Last-Event-ID"] = str(self.last_event_id)
        try:
            self._connection.request("GET", path, headers=headers)
            response = self._connection.getresponse()
            self.status_code = response.status
            self.headers = {name.lower(): value for name, value in response.getheaders()}
            if response.status != 200:
                self.error_body = json.loads(response.read())
                return
            # Once the stream is open, reads wait as long as the stream is quiet.
            self._connection.sock.settimeout(None)
            self._opened.set()
            self._parse(line.decode("utf-8").rstrip("\r\n") for line in response)
        except (http.client.HTTPException, OSError, ValueError) as exc:
            # A dropped connection ends the stream; the test decides whether that was expected.
            self.failure = exc
        finally:
            self._opened.set()
            self.ended.set()
            with self._condition:
                self._condition.notify_all()

    def _parse(self, lines: Iterator[str]) -> None:
        fields: dict[str, str] = {}
        for line in lines:
            if self.read_delay_s:
                time.sleep(self.read_delay_s)
            if line == "":
                if "id" in fields:
                    self._record(fields)
                fields = {}
            elif line.startswith(":"):
                with self._condition:
                    self.comments.append(line[1:].strip())
                    self._condition.notify_all()
            else:
                name, _, value = line.partition(":")
                fields[name] = value.removeprefix(" ")
                if name == "retry":
                    self.retry_ms = int(fields.pop("retry"))

    def _record(self, fields: dict[str, str]) -> None:
        emitted = fields.get("emitted-ns")
        event = StreamEvent(
            sequence=int(fields["id"]),
            type=fields["event"],
            data=json.loads(fields["data"]),
            emitted_ns=None if emitted is None else int(emitted),
            received_ns=monotonic_ns(),
        )
        with self._condition:
            self.events.append(event)
            self._condition.notify_all()

    def wait_for(
        self, predicate: Callable[[StreamEvent], bool], *, timeout_s: float = 60.0, what: str
    ) -> StreamEvent:
        """Return the first received event that satisfies ``predicate``."""
        deadline = monotonic_ns() + s_to_ns(timeout_s)
        checked = 0
        with self._condition:
            while True:
                for event in self.events[checked:]:
                    if predicate(event):
                        return event
                checked = len(self.events)
                remaining_s = ns_to_s(deadline - monotonic_ns())
                if remaining_s <= 0 or self.ended.is_set():
                    pytest.fail(
                        f"the event stream did not deliver {what} "
                        f"(received {[item.type for item in self.events]})"
                    )
                self._condition.wait(timeout=min(remaining_s, 0.1))

    def wait_for_count(self, count: int, *, timeout_s: float = 60.0) -> None:
        """Wait until at least ``count`` events have been received."""
        wait_until(
            lambda: len(self.events) >= count,
            timeout_s=timeout_s,
            what=f"{count} events on the stream (have {len(self.events)})",
        )

    def wait_for_comment(self, text: str, *, timeout_s: float = 30.0) -> None:
        wait_until(
            lambda: any(text in comment for comment in self.comments),
            timeout_s=timeout_s,
            what=f"the comment {text!r} on the stream",
        )

    def sequences(self) -> list[int]:
        with self._condition:
            return [event.sequence for event in self.events]

    def of_type_any(self) -> list[StreamEvent]:
        """Every event received so far, in order."""
        with self._condition:
            return list(self.events)

    def of_type(self, event_type: str, job_id: str | None = None) -> list[StreamEvent]:
        with self._condition:
            return [
                event
                for event in self.events
                if event.type == event_type and (job_id is None or event.job_id == job_id)
            ]

    def close(self) -> None:
        """Drop the connection at once, also while the reader is waiting for data."""
        connection_socket = self._connection.sock
        if connection_socket is not None:
            with contextlib.suppress(OSError):
                connection_socket.shutdown(socket.SHUT_RDWR)
        self._thread.join(timeout=10)
        assert not self._thread.is_alive(), "the event stream reader did not stop"
        self._connection.close()


# --------------------------------------------------------------------------------------
# Starting services
# --------------------------------------------------------------------------------------


class ServiceFactory:
    """Starts service processes for one test scope and stops them afterwards."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.data_root = root / "data"
        self.data_root.mkdir(parents=True, exist_ok=True)
        self._started: list[ServiceProcess] = []
        self._streams: list[EventStream] = []
        self._count = 0

    def environment(self, home: Path, overrides: dict[str, str]) -> dict[str, str]:
        environment = {
            name: value for name, value in os.environ.items() if not name.startswith("CORTEXNAV_")
        }
        environment.update(
            {
                "CORTEXNAV_HOME": str(home),
                "CORTEXNAV_PORT": "0",
                "CORTEXNAV_DATA_ROOTS": str(self.data_root),
                "CORTEXNAV_MAX_WORKERS": "2",
                "CORTEXNAV_CANCEL_GRACE_S": "1.0",
                "CORTEXNAV_TERMINATE_GRACE_S": "1.0",
                "CORTEXNAV_SHUTDOWN_GRACE_S": "0.5",
                "CORTEXNAV_SSE_KEEPALIVE_S": "0.5",
                "CORTEXNAV_BRIDGE_URL": "http://127.0.0.1:9",
                "PYTHONUNBUFFERED": "1",
            }
        )
        environment.update(overrides)
        return environment

    def command(self, *, plain: bool) -> list[str]:
        if plain:
            return [sys.executable, "-m", "mri_robot_service"]
        return [sys.executable, str(LAUNCHER)]

    def new_home(self) -> Path:
        self._count += 1
        home = self.root / f"home{self._count}"
        home.mkdir()
        return home

    def start(
        self, *, home: Path | None = None, plain: bool = False, **overrides: str
    ) -> ServiceProcess:
        """Start a service. ``plain`` runs ``python -m mri_robot_service`` without test handlers."""
        chosen = self.new_home() if home is None else home
        service = ServiceProcess(
            chosen, self.command(plain=plain), self.environment(chosen, overrides)
        )
        self._started.append(service)
        return service.start()

    def run_to_exit(
        self, *, home: Path | None = None, timeout_s: float = 60.0, **overrides: str
    ) -> subprocess.CompletedProcess[str]:
        """Run ``python -m mri_robot_service`` and return once it has exited by itself."""
        chosen = self.new_home() if home is None else home
        return subprocess.run(
            self.command(plain=True),
            env=self.environment(chosen, overrides),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            stdin=subprocess.DEVNULL,
            cwd=self.root,
            check=False,
        )

    def track(self, stream: EventStream) -> EventStream:
        self._streams.append(stream)
        return stream

    def close(self) -> None:
        for stream in self._streams:
            stream.close()
        for service in self._started:
            service.discard()


@pytest.fixture
def services(tmp_path: Path) -> Iterator[ServiceFactory]:
    """Start services that live for one test."""
    factory = ServiceFactory(tmp_path)
    yield factory
    factory.close()


@pytest.fixture(scope="module")
def shared_services(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ServiceFactory]:
    """Start services shared by the tests of one module."""
    factory = ServiceFactory(tmp_path_factory.mktemp("service"))
    yield factory
    factory.close()


@pytest.fixture(scope="module")
def service(shared_services: ServiceFactory) -> ServiceProcess:
    """A running service with the test job handlers, shared by one module."""
    return shared_services.start()


@pytest.fixture(scope="module")
def plain_service(shared_services: ServiceFactory) -> ServiceProcess:
    """The service exactly as ``python -m mri_robot_service`` starts it, shared by one module."""
    return shared_services.start(plain=True)


# --------------------------------------------------------------------------------------
# Project material
# --------------------------------------------------------------------------------------


def oblique_affine_ras_m(spacing_m: tuple[float, float, float]) -> np.ndarray:
    """A voxel-to-RAS affine in metres: anisotropic, rotated about an oblique axis, offset."""
    axis = np.array([0.36, -0.48, 0.8])
    angle = 0.37
    skew = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    rotation = np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)
    affine = np.eye(4)
    affine[:3, :3] = rotation @ np.diag(spacing_m)
    affine[:3, 3] = (-0.0912, 0.1034, -0.0457)
    return affine


def volume_bytes(shape: tuple[int, int, int], seed: int) -> bytes:
    """The bytes of a ``.npy`` file holding a seeded ``uint16`` array of the given shape."""
    values = np.random.default_rng(seed).integers(0, 4095, size=shape, dtype=np.uint16)
    buffer = io.BytesIO()
    np.save(buffer, values)
    return buffer.getvalue()


def add_volume(
    store: ProjectStore, volume_id: str, *, shape: tuple[int, int, int], seed: int
) -> Volume:
    """Store a real array as an artifact and a volume that describes it."""
    data = volume_bytes(shape, seed)
    artifact = store.add_artifact(data, extension="npy", media_type="application/x-npy")
    affine_ras_m = oblique_affine_ras_m((0.0009, 0.0011, 0.0016))
    affine_lps_mm = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine_ras_m
    affine_lps_mm[:3, :] *= 1000.0
    fixed = volume_id == FIXED_VOLUME_ID
    return store.put(
        Volume(
            id=volume_id,
            label=f"Sequence {volume_id}",
            frame=FRAME_IMAGE_REFERENCE if fixed else image_moving_frame(volume_id),
            data_origin="synthetic_phantom",
            source_format="nifti",
            shape_ijk=shape,
            dtype="uint16",
            affine_ras_m_from_voxel=affine_ras_m,
            original_convention="LPS",
            original_units="mm",
            original_affine_from_voxel=affine_lps_mm,
            import_policy=ImportPolicy(),
            content_hash=hashlib.sha256(data).hexdigest(),
            artifact=artifact,
            metadata={"EchoTime_ms": 3.4},
            created_utc=CREATED_UTC,
        ),
        expected_revision=0,
    )


def build_project(
    directory: Path,
    *,
    project_id: str,
    name: str = "Phantom study",
    shape: tuple[int, int, int] = (12, 10, 8),
) -> ProjectStore:
    """Create a project directory holding a fixed and a moving volume with real voxel files."""
    store = ProjectStore.create(directory, name=name, project_id=project_id)
    add_volume(store, FIXED_VOLUME_ID, shape=shape, seed=21)
    add_volume(store, MOVING_VOLUME_ID, shape=shape, seed=22)
    return store


def target_body(
    label: str,
    position_m: tuple[float, float, float],
    *,
    target_id: str | None = None,
    volume_id: str = FIXED_VOLUME_ID,
    **extra: Any,
) -> dict[str, Any]:
    """The request body of a target in the fixed image, or in the moving image's own frame."""
    fixed = volume_id == FIXED_VOLUME_ID
    body: dict[str, Any] = {
        "label": label,
        "frame": FRAME_IMAGE_REFERENCE if fixed else image_moving_frame(volume_id),
        "position_m": list(position_m),
        "source_volume_id": volume_id,
        **extra,
    }
    if target_id is not None:
        body["id"] = target_id
    return body


IMAGE_POINTS_M = [
    (0.0865, -0.11225, -0.04),
    (0.0815, -0.19525, -0.008),
    (-0.058, -0.36625, 0.1),
    (0.222, -0.23625, 0.0),
    (0.08465, -0.14215, -0.02735),
]
PHANTOM_POINTS_M = [
    (0.061, -0.012, 0.047),
    (-0.055, 0.071, 0.019),
    (0.012, -0.083, -0.036),
    (-0.027, 0.004, 0.078),
    (0.044, 0.052, -0.061),
]


def fiducial_pair_body(index: int, **extra: Any) -> dict[str, Any]:
    """The request body of one of five well-spread, non-coplanar correspondences."""
    return {
        "id": f"F{index + 1}",
        "label": f"Fiducial {index + 1}",
        "image_point": {
            "frame": FRAME_IMAGE_REFERENCE,
            "position_m": list(IMAGE_POINTS_M[index]),
            "provenance": "slicer_markup",
            "source_volume_id": FIXED_VOLUME_ID,
        },
        "phantom_point": {
            "frame": "phantom",
            "position_m": list(PHANTOM_POINTS_M[index]),
            "provenance": "phantom_design",
        },
        **extra,
    }


@dataclass(frozen=True)
class Material:
    """Builders the tests use, exposed through one fixture."""

    build_project: Callable[..., ProjectStore] = build_project
    add_volume: Callable[..., Volume] = add_volume
    target_body: Callable[..., dict[str, Any]] = target_body
    fiducial_pair_body: Callable[..., dict[str, Any]] = fiducial_pair_body
    wait_until: Callable[..., Any] = wait_until
    process_exists: Callable[[int], bool] = process_exists
    fixed_volume_id: str = FIXED_VOLUME_ID
    moving_volume_id: str = MOVING_VOLUME_ID


@pytest.fixture(scope="session")
def material() -> Material:
    """Builders for project directories and request bodies, and the waiting helpers."""
    return Material()


# --------------------------------------------------------------------------------------
# Generated phantom images
# --------------------------------------------------------------------------------------

FINISHED_STATES = ("SUCCEEDED", "FAILED", "CANCELLED", "INTERRUPTED")
PHANTOM_FIXED = "phantom_t1"
PHANTOM_MOVING = "phantom_t2"


@dataclass(frozen=True)
class PhantomData:
    """A generated phantom image set under a data root. Only its observation side is used.

    The tests read what an operator would have: the images, the annotations placed on them
    and the image set manifest. The evaluation-only side of the dataset is never opened.
    """

    observation: Path
    manifest: dict[str, Any]

    def nifti(self, name: str) -> Path:
        return self.observation / "images" / f"{name}.nii.gz"

    def dicom(self, name: str | None = None) -> Path:
        folder = self.observation / "images" / "dicom"
        return folder if name is None else folder / name

    def listed(self, name: str) -> dict[str, Any]:
        """The image set manifest's entry of one volume."""
        found: dict[str, Any] = next(
            item for item in self.manifest["volumes"] if item["volume_id"] == name
        )
        return found

    def annotations(self, name: str) -> dict[str, Any]:
        """The fiducials and targets annotated on one image, as stored beside it."""
        path = self.observation / "annotations" / f"{name}.json"
        document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return document


def generate_phantom(directory: Path) -> PhantomData:
    """Generate the default phantom image set into ``directory``."""
    dataset = generate_phantom_dataset(directory)
    return PhantomData(observation=dataset.observation_dir, manifest=dict(dataset.image_manifest))


def import_volume(
    service: ServiceProcess,
    project_id: str,
    path: Path | str,
    *,
    role: str,
    volume_id: str,
    timeout_s: float = 120.0,
    **body: Any,
) -> dict[str, Any]:
    """Queue an import through the API and return the job once it has finished."""
    job = service.ok(
        "POST",
        f"/projects/{project_id}/volumes/import",
        status=202,
        json={"path": str(path), "role": role, "volume_id": volume_id, **body},
    )
    return service.wait_for_job(job["id"], FINISHED_STATES, timeout_s=timeout_s)


def pair_bodies(
    annotated: list[dict[str, Any]],
    *,
    volume_id: str,
    evaluation_only: tuple[str, ...] = (),
    excluded: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Fiducial pair bodies from annotated image fiducials, each paired with its design twin."""
    return [
        {
            "id": item["id"],
            "label": item["label"],
            "image_point": {
                "frame": item["frame"],
                "position_m": item["position_m"],
                "covariance_m2": item["covariance_m2"],
                "provenance": item["provenance"],
                "source_volume_id": volume_id,
            },
            "phantom_fiducial_id": item["id"],
            "evaluation_only": item["id"] in evaluation_only,
            "included": item["id"] not in excluded,
        }
        for item in annotated
    ]


def store_targets(
    service: ServiceProcess,
    project_id: str,
    annotated: list[dict[str, Any]],
    *,
    volume_id: str,
) -> list[dict[str, Any]]:
    """Store annotated targets with their annotated role; return the stored targets."""
    return [
        service.ok(
            "POST",
            f"/projects/{project_id}/targets",
            status=201,
            json={
                "id": item["id"],
                "label": item["label"],
                "frame": item["frame"],
                "position_m": item["position_m"],
                "source_volume_id": volume_id,
                "role": item["role"],
            },
        )["target"]
        for item in annotated
    ]


def phantom_project(
    service: ServiceProcess,
    data: PhantomData,
    name: str,
    *,
    moving: bool = True,
    evaluation_only: tuple[str, ...] = ("F10", "F11", "F12"),
    target_count: int = 6,
) -> str:
    """Create a project holding the phantom images, its fiducial pairs and some targets.

    The fixed image is imported from NIfTI as ``vol_t1`` and, with ``moving``, the second
    sequence from its DICOM series as ``vol_t2``. Returns the project id.
    """
    project_id = service.ok("POST", "/projects", status=201, json={"name": name})["id"]
    imports = [(data.nifti(PHANTOM_FIXED), "fixed", FIXED_VOLUME_ID)]
    if moving:
        imports.append((data.dicom(PHANTOM_MOVING), "moving", MOVING_VOLUME_ID))
    for path, role, volume_id in imports:
        job = import_volume(service, project_id, path, role=role, volume_id=volume_id)
        assert job["state"] == "SUCCEEDED", job
    annotated = data.annotations(PHANTOM_FIXED)
    service.ok(
        "PUT",
        f"/projects/{project_id}/fiducials",
        json={
            "expected_revision": 0,
            "pairs": pair_bodies(
                annotated["fiducials"], volume_id=FIXED_VOLUME_ID, evaluation_only=evaluation_only
            ),
        },
    )
    store_targets(
        service, project_id, annotated["targets"][:target_count], volume_id=FIXED_VOLUME_ID
    )
    return project_id


def run_job(
    service: ServiceProcess, path: str, body: dict[str, Any], *, timeout_s: float = 300.0
) -> dict[str, Any]:
    """POST a request that queues a job and return the job once it has finished."""
    job = service.ok("POST", path, status=202, json=body)
    return service.wait_for_job(job["id"], FINISHED_STATES, timeout_s=timeout_s)


def job_events(
    service: ServiceProcess, project_id: str, job_id: str, *, timeout_s: float = 60.0
) -> list[StreamEvent]:
    """Replay a project's events and return those of one finished job, in order.

    The stream is read until the job's summary has arrived (a succeeded job) or its final
    state change (any other end); the summary is published after the state change.
    """
    stream = service.stream(project_id, last_event_id=0)

    def finished(event: StreamEvent) -> bool:
        if event.job_id != job_id:
            return False
        if event.type == "job.summary":
            return True
        return event.type == "job.state_changed" and event.payload["to_state"] in (
            "FAILED",
            "CANCELLED",
            "INTERRUPTED",
        )

    try:
        stream.wait_for(finished, timeout_s=timeout_s, what=f"the end of job {job_id}")
        return [event for event in stream.of_type_any() if event.job_id == job_id]
    finally:
        stream.close()


@dataclass(frozen=True)
class Imaging:
    """Helpers of the imaging and registration tests, exposed through one fixture."""

    generate_phantom: Callable[[Path], PhantomData] = generate_phantom
    import_volume: Callable[..., dict[str, Any]] = import_volume
    pair_bodies: Callable[..., list[dict[str, Any]]] = pair_bodies
    store_targets: Callable[..., list[dict[str, Any]]] = store_targets
    phantom_project: Callable[..., str] = phantom_project
    run_job: Callable[..., dict[str, Any]] = run_job
    job_events: Callable[..., list[StreamEvent]] = job_events
    finished_states: tuple[str, ...] = FINISHED_STATES
    fixed_name: str = PHANTOM_FIXED
    moving_name: str = PHANTOM_MOVING


@pytest.fixture(scope="session")
def imaging() -> Imaging:
    """Builders for imports, fiducial pairs and phantom projects."""
    return Imaging()


@pytest.fixture(scope="module")
def phantom_data(shared_services: ServiceFactory) -> PhantomData:
    """The default phantom image set, generated under the data root of this module's services."""
    return generate_phantom(shared_services.data_root / "phantom")


def assert_error(
    response: httpx.Response, status: int, code: str, *, affected: str | None = None
) -> dict[str, Any]:
    """Require a structured error response and return its ``error`` object."""
    assert response.status_code == status, response.text
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    assert set(body) == {"error"}
    error: dict[str, Any] = body["error"]
    assert set(error) == {
        "code",
        "message",
        "affected",
        "recoverable",
        "action",
        "details",
        "trace_id",
    }
    assert error["code"] == code, error
    for name in ("message", "affected", "action"):
        assert isinstance(error[name], str), name
        assert error[name].strip(), name
    assert isinstance(error["recoverable"], bool)
    assert isinstance(error["details"], dict)
    assert error["trace_id"] == response.headers["x-trace-id"]
    if affected is not None:
        assert error["affected"] == affected
    return error


@pytest.fixture(scope="session")
def expect_error() -> Callable[..., dict[str, Any]]:
    """The checker for structured error responses."""
    return assert_error


# --------------------------------------------------------------------------------------
# The robot bridge stand-in
# --------------------------------------------------------------------------------------


def _load_bridge_double_module() -> Any:
    """Load ``bridge_double.py`` from this folder; test modules cannot import it by name."""
    spec = importlib.util.spec_from_file_location(
        "cortexnav_bridge_double", Path(__file__).with_name("bridge_double.py")
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def bridge_double_module() -> Any:
    return _load_bridge_double_module()


@pytest.fixture
def bridge_double(bridge_double_module: Any) -> Iterator[Any]:
    """A running stand-in for the robot bridge, in its initial state."""
    double = bridge_double_module.BridgeDouble().start()
    yield double
    double.close()
