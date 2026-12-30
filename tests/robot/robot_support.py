"""Helpers for the robot acceptance tests: an HTTP client and the test geometry.

The tests talk to the running robot stack through its loopback HTTP adapter only. Nothing
here imports ROS. Geometry is NumPy.

Conventions: column vectors; ``T_parent_from_child`` maps a point expressed in the child
frame into the parent frame. Lengths are metres, angles are radians. Durations are measured
on ``CLOCK_MONOTONIC_RAW``.
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float64]
#: Three coordinates or components, as a sequence or an array.
Vector = Sequence[float] | NDArray[np.float64]

REPO_ROOT = Path(__file__).resolve().parents[2]
#: ROS domain of the test stack, and where its HTTP adapter listens.
TEST_DOMAIN = 78
BRIDGE_PORT = 8766
BRIDGE_URL = f"http://127.0.0.1:{BRIDGE_PORT}"

BASE_FRAME = "base_link"
TIP_FRAME = "pointer_tip"

# Nominal workcell and phantom, from docs/architecture.md ("Demonstration phantom and
# workcell"). All in base_link, metres.
TABLE_SIZE_M = (1.6, 1.2, 0.05)
TABLE_CENTRE_M = (0.4, 0.0, -0.025)
PHANTOM_ORIGIN_M = (0.45, 0.0, 0.105)
PHANTOM_SEMI_AXES_M = (0.075, 0.095, 0.085)
BASE_PLATE_SIZE_M = (0.24, 0.30, 0.02)
# The plate's top face is 0.085 m below the phantom origin; its centre is 0.01 m lower.
BASE_PLATE_CENTRE_IN_PHANTOM_M = (0.0, 0.0, -0.095)
STANDOFF_M = 0.05

IDLE_STATES = ("READY", "SUCCEEDED", "STOPPED", "ABORTED")
BUSY_STATES = ("PLANNING", "EXECUTING", "STOPPING")


def mono_raw_ns() -> int:
    """Reading of ``CLOCK_MONOTONIC_RAW`` in nanoseconds."""
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)


def seconds_since(start_ns: int) -> float:
    """Seconds on the raw clock since ``start_ns``."""
    return (mono_raw_ns() - start_ns) * 1.0e-9


def run_script(*arguments: str, timeout_s: float = 300.0) -> subprocess.CompletedProcess[str]:
    """Run one of the repository's shell scripts and capture its output."""
    return subprocess.run(
        ["bash", *arguments],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )


# --------------------------------------------------------------------------- geometry


def unit(vector: Vector) -> NDArray[np.float64]:
    """Return ``vector`` scaled to length one."""
    array = np.asarray(vector, dtype=np.float64)
    return array / np.linalg.norm(array)


def translation(xyz: Vector) -> Matrix:
    """Return a pure translation ``T_parent_from_child`` (metres)."""
    matrix = np.eye(4)
    matrix[:3, 3] = xyz
    return matrix


def pointing_pose(tip_position: Vector, pointing_direction: Vector) -> Matrix:
    """Return ``T_base_link_from_pointer_tip`` for a tip position and a pointing direction.

    The pointing axis is ``pointer_tip +z``. The roll about that axis is fixed by keeping
    ``pointer_tip +x`` as close as possible to ``base_link -y``, which is the roll of the
    robot's start configuration.
    """
    z_axis = unit(pointing_direction)
    reference = np.array([0.0, -1.0, 0.0])
    x_axis = unit(reference - np.dot(reference, z_axis) * z_axis)
    y_axis = np.cross(z_axis, x_axis)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2] = x_axis, y_axis, z_axis
    pose[:3, 3] = tip_position
    return pose


def ellipsoid_exit_distance(point: Vector, direction: Vector, semi_axes: Vector) -> float:
    """Distance from a point inside an origin-centred ellipsoid to its surface along a ray."""
    scale = 1.0 / np.asarray(semi_axes, dtype=np.float64)
    p = np.asarray(point, dtype=np.float64) * scale
    d = unit(direction) * scale
    a = float(np.dot(d, d))
    b = 2.0 * float(np.dot(p, d))
    c = float(np.dot(p, p)) - 1.0
    if c >= 0.0:
        raise ValueError("the point is not inside the ellipsoid")
    return (-b + float(np.sqrt(b * b - 4.0 * a * c))) / (2.0 * a)


def standoff_pose(
    T_base_from_phantom: Matrix,
    target_in_phantom: Vector,
    approach_in_phantom: Vector,
    standoff_m: float = STANDOFF_M,
) -> Matrix:
    """Pointer-tip pose at the standoff distance outside the phantom, aimed at a target.

    ``approach_in_phantom`` points from the target outwards, towards the tool. The tip sits
    on that ray, ``standoff_m`` beyond the ellipsoid surface, and ``pointer_tip +z`` points
    back along the ray at the target.
    """
    outward = unit(approach_in_phantom)
    to_surface = ellipsoid_exit_distance(target_in_phantom, outward, PHANTOM_SEMI_AXES_M)
    tip_in_phantom = np.asarray(target_in_phantom) + (to_surface + standoff_m) * outward
    rotation = T_base_from_phantom[:3, :3]
    tip = rotation @ tip_in_phantom + T_base_from_phantom[:3, 3]
    return pointing_pose(tip, rotation @ (-outward))


def ellipsoid_mesh(
    semi_axes: Sequence[float], rings: int = 14, segments: int = 24
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Closed triangle mesh of an origin-centred ellipsoid, outward-facing triangles.

    The vertices lie on the ellipsoid, so the flat triangles are slightly inside it.
    """
    vertices = [[0.0, 0.0, 1.0]]
    for ring in range(1, rings):
        polar = np.pi * ring / rings
        for segment in range(segments):
            azimuth = 2.0 * np.pi * segment / segments
            vertices.append(
                [np.sin(polar) * np.cos(azimuth), np.sin(polar) * np.sin(azimuth), np.cos(polar)]
            )
    vertices.append([0.0, 0.0, -1.0])
    south = len(vertices) - 1

    def at(ring: int, segment: int) -> int:
        return 1 + (ring - 1) * segments + segment % segments

    triangles = []
    for segment in range(segments):
        triangles.append([0, at(1, segment), at(1, segment + 1)])
        triangles.append([south, at(rings - 1, segment + 1), at(rings - 1, segment)])
    for ring in range(1, rings - 1):
        for segment in range(segments):
            a, b = at(ring, segment), at(ring, segment + 1)
            c, d = at(ring + 1, segment), at(ring + 1, segment + 1)
            triangles.append([a, c, d])
            triangles.append([a, d, b])
    scaled = np.asarray(vertices) * np.asarray(semi_axes, dtype=np.float64)
    return scaled, np.asarray(triangles, dtype=np.int64)


# ------------------------------------------------------------------------------ scene


def transform_json(parent: str, child: str, matrix: Matrix) -> dict[str, Any]:
    """Serialise ``T_parent_from_child`` the way the adapter expects it."""
    return {
        "parent_frame": parent,
        "child_frame": child,
        "matrix": [[float(v) for v in row] for row in np.asarray(matrix)],
    }


def table_object() -> dict[str, Any]:
    """The workcell table. The robot is mounted on it, so its fixed base may touch it."""
    return {
        "id": "table",
        "type": "box",
        "size_m": list(TABLE_SIZE_M),
        "pose": transform_json(BASE_FRAME, "table", translation(TABLE_CENTRE_M)),
        "allowed_base_contact": True,
    }


def phantom_objects(T_base_from_phantom: Matrix) -> list[dict[str, Any]]:
    """The phantom: base plate as a box, body as a triangle mesh."""
    vertices, triangles = ellipsoid_mesh(PHANTOM_SEMI_AXES_M)
    plate = T_base_from_phantom @ translation(BASE_PLATE_CENTRE_IN_PHANTOM_M)
    return [
        {
            "id": "phantom_base_plate",
            "type": "box",
            "size_m": list(BASE_PLATE_SIZE_M),
            "pose": transform_json(BASE_FRAME, "phantom_base_plate", plate),
        },
        {
            "id": "phantom_body",
            "type": "mesh",
            "vertices_m": vertices.tolist(),
            "triangles": triangles.tolist(),
            "pose": transform_json(BASE_FRAME, "phantom_body", T_base_from_phantom),
        },
    ]


def workcell_scene(
    revision: str, T_base_from_phantom: Matrix | None, extra: Sequence[dict[str, Any]] = ()
) -> dict[str, Any]:
    """Body of ``PUT /v1/scene``: the table, optionally the phantom, and extra objects."""
    objects = [table_object()]
    if T_base_from_phantom is not None:
        objects.extend(phantom_objects(T_base_from_phantom))
    objects.extend(extra)
    return {"scene_revision": revision, "frame_id": BASE_FRAME, "objects": objects}


# ----------------------------------------------------------------------------- client


@dataclass(frozen=True)
class Reply:
    """An HTTP response: status code, decoded JSON body and headers."""

    status: int
    body: dict[str, Any]
    headers: dict[str, str]

    @property
    def error_code(self) -> str | None:
        error = self.body.get("error")
        return error.get("code") if isinstance(error, dict) else None


class RobotClient:
    """Minimal JSON client for the robot bridge adapter."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def send(
        self, method: str, path: str, data: bytes | None = None, timeout_s: float = 120.0
    ) -> Reply:
        """Send raw bytes and decode the JSON reply, whatever its status."""
        request = urllib.request.Request(self.base_url + path, data=data, method=method)
        if data is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                return Reply(response.status, json.loads(response.read()), dict(response.headers))
        except urllib.error.HTTPError as error:
            return Reply(error.code, json.loads(error.read()), dict(error.headers))

    def call(self, method: str, path: str, body: Any = None, timeout_s: float = 120.0) -> Reply:
        """Send a JSON body (or none)."""
        data = None if body is None else json.dumps(body).encode("utf-8")
        return self.send(method, path, data, timeout_s)

    def get(self, path: str) -> dict[str, Any]:
        """GET a resource that must answer 200."""
        reply = self.call("GET", path)
        assert reply.status == 200, f"GET {path} gave {reply.status}: {reply.body}"
        return reply.body

    def state(self) -> dict[str, Any]:
        return self.get("/v1/state")

    def plan(self, T_base_from_tip: Matrix, **parameters: Any) -> Reply:
        body = {"target": transform_json(BASE_FRAME, TIP_FRAME, T_base_from_tip), **parameters}
        return self.call("POST", "/v1/plans", body)

    def execute(self, plan_id: str) -> Reply:
        return self.call("POST", f"/v1/plans/{plan_id}/execute")

    def stop(self, reason: str) -> Reply:
        return self.call("POST", "/v1/stop", {"reason": reason})

    def put_scene(self, scene: dict[str, Any]) -> Reply:
        return self.call("PUT", "/v1/scene", scene)

    def latest_event_seq(self) -> int:
        return int(self.state()["latest_event_seq"])

    def events(self, after: int, timeout_s: float = 0.0) -> dict[str, Any]:
        return self.get(f"/v1/events?after={after}&timeout_s={timeout_s:g}")

    def wait_for_event(
        self, after: int, wanted: Callable[[dict[str, Any]], bool], timeout_s: float
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Long-poll until an event satisfies ``wanted``.

        Returns that event and every event seen since ``after``, in order.
        """
        seen: list[dict[str, Any]] = []
        cursor = after
        start_ns = mono_raw_ns()
        while seconds_since(start_ns) < timeout_s:
            page = self.events(cursor, timeout_s=2.0)
            for event in page["events"]:
                seen.append(event)
                cursor = max(cursor, int(event["seq"]))
                if wanted(event):
                    return event, seen
        kinds = [event["type"] for event in seen]
        raise AssertionError(f"no matching event within {timeout_s} s; saw {kinds}")

    def wait_execution_finished(
        self, plan_id: str, after: int, timeout_s: float
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Wait for the EXECUTION_FINISHED event of a plan."""
        return self.wait_for_event(
            after,
            lambda event: event["type"] == "EXECUTION_FINISHED" and event["plan_id"] == plan_id,
            timeout_s,
        )

    def wait_until_idle(self, timeout_s: float = 60.0) -> dict[str, Any]:
        """Wait until nothing is planning, executing or stopping; return the state."""
        start_ns = mono_raw_ns()
        while True:
            state = self.state()
            if state["execution"]["state"] not in BUSY_STATES:
                return state
            if seconds_since(start_ns) > timeout_s:
                raise AssertionError(f"still {state['execution']['state']} after {timeout_s} s")
            time.sleep(0.05)

    def move_to(self, T_base_from_tip: Matrix, **parameters: Any) -> dict[str, Any]:
        """Plan to a pose, execute the plan and wait for its end. Returns the final state."""
        planned = self.plan(T_base_from_tip, **parameters)
        assert planned.status == 200, f"planning failed: {planned.body}"
        plan_id = planned.body["plan_id"]
        cursor = self.latest_event_seq()
        started = self.execute(plan_id)
        assert started.status == 202, f"execution refused: {started.body}"
        duration = float(planned.body["trajectory"]["duration_s"])
        finished, _ = self.wait_execution_finished(plan_id, cursor, 2.0 * duration + 30.0)
        assert finished["state"] == "SUCCEEDED", finished
        return self.state()


#: A pose beside the workcell, clear of the phantom and of anything placed above it.
PARK_POSE = pointing_pose((0.15, 0.45, 0.40), (0.0, 0.0, -1.0))


def leave_pose(client: RobotClient, T_base_from_tip: Matrix) -> None:
    """If the pointer tip is at (or next to) the given pose, move it to the park pose.

    A test that must see a real motion to a pose calls this first, so that it does not
    depend on where an earlier test left the robot.
    """
    current = matrix_of(client.state()[f"T_{BASE_FRAME}_from_{TIP_FRAME}"])
    if float(np.linalg.norm(current[:3, 3] - T_base_from_tip[:3, 3])) < 0.05:
        client.move_to(PARK_POSE)


def joint_map(state: dict[str, Any]) -> dict[str, float]:
    """Joint name to position (radians) from a ``/v1/state`` document."""
    return dict(zip(state["joint_names"], state["joint_positions"], strict=True))


def matrix_of(transform: dict[str, Any]) -> Matrix:
    """4x4 matrix of a serialised transform."""
    return np.asarray(transform["matrix"], dtype=np.float64)


def max_joint_difference(before: dict[str, Any], after: dict[str, Any]) -> float:
    """Largest joint position difference (radians) between two ``/v1/state`` documents."""
    assert before["joint_names"] == after["joint_names"]
    difference = np.asarray(before["joint_positions"]) - np.asarray(after["joint_positions"])
    return float(np.abs(difference).max())
