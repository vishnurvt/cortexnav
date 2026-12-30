"""One project of the running service, driven over HTTP as any client would drive it.

The images, the clicks on fiducials and the target positions come from the observation
folder of the generated phantom data set, so the project knows its targets only through its
own registration. The pose the simulated phantom is placed at is chosen here, which makes
it a reference the service never sees as an answer.

Lengths are metres, angles radians. ``T_A_from_B`` maps column vectors in B into A.
"""

from __future__ import annotations

import json
import statistics
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Final, TypeVar

import numpy as np

from benchmarks import metrics
from benchmarks.live.bench import MANIFESTS, LiveBench, as_matrix, largest_change
from benchmarks.manifest import Box, Placement, Reach, Speed
from benchmarks.metrics import Array
from benchmarks.suites.point_registration import load_design
from mri_robot_cli.demo.client import ServiceClient, wait_until
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_tracking.calibration import calibration_fingerprint, calibration_from_dict

__all__ = [
    "ENDED",
    "FIXED_VOLUME",
    "MOVING_VOLUME",
    "POINT_REGISTRATION",
    "WHOLE_PLATE",
    "AgeSampler",
    "Attempted",
    "LiveProject",
    "Motion",
    "MotionEndedError",
    "altered_tracking_manifest",
    "altered_workcell",
    "attempt",
]

T = TypeVar("T")

FIXED_VOLUME: Final = "phantom_t1"
MOVING_VOLUME: Final = "phantom_t2"
POINT_REGISTRATION: Final = "bench_points"
ENDED: Final = ("SUCCEEDED", "STOPPED", "ABORTED")
WHOLE_PLATE: Final = {"u_min": 0.0, "v_min": 0.0, "u_max": 1.0, "v_max": 1.0}

_JOB_TIMEOUT_S: Final = 600.0
_TRACKING_TIMEOUT_S: Final = 60.0
_MOTION_TIMEOUT_S: Final = 180.0
_SETTLED_M: Final = 0.0015
_SETTLED_RAD: Final = 0.0087
_FINISHED_JOB: Final = ("SUCCEEDED", "FAILED", "CANCELLED", "INTERRUPTED")
_PASSING: Final = (ErrorCode.TRACKING_STALE, ErrorCode.TRACKING_UNAVAILABLE)
"""Reasons that can pass by themselves when other work keeps the processor busy."""


@dataclass(frozen=True)
class Attempted:
    """The outcome of something that may be tried again: what it gave, or how it ended.

    ``earlier`` holds the reason each unsuccessful attempt before the last one ended with.
    """

    result: Any
    error: CortexNavError | None
    earlier: tuple[str, ...]

    @property
    def attempts(self) -> int:
        """How many attempts it took, the last one included."""
        return len(self.earlier) + 1

    def note(self) -> str:
        """A sentence about the earlier attempts, or an empty text."""
        if not self.earlier:
            return ""
        return f"{len(self.earlier)} earlier attempts ended: " + " ".join(self.earlier)


def attempt(
    run: Callable[[], T], *, limit: int, between: Callable[[], object], expected: str = ""
) -> Attempted:
    """Run something up to ``limit`` times while it ends for old tracking data.

    Any other error ends it at once, and so does the ``expected`` one. Nothing is hidden:
    the outcome lists every attempt. ``between`` runs before the next attempt, to wait for
    usable tracking.
    """
    earlier: list[str] = []
    while True:
        try:
            return Attempted(run(), None, tuple(earlier))
        except CortexNavError as error:
            final = error.code not in _PASSING or error.code.value == expected
            if final or len(earlier) + 1 >= limit:
                return Attempted(None, error, tuple(earlier))
            earlier.append(f"[{error.code.value}] {error.message}")
            between()


class MotionEndedError(CortexNavError):
    """A motion that did not reach its goal. ``view`` is the plan with its stored execution."""

    def __init__(self, view: Mapping[str, Any]) -> None:
        execution = view["execution"] or {}
        reason = ((execution.get("stop") or {}).get("cause") or {}).get("reason")
        state = view["plan"]["state"]
        if reason is None:
            super().__init__(
                ErrorCode.INVALID_STATE,
                f"The motion ended as {state}. {execution.get('explanation', '')}".strip(),
                f"robot_plan:{view['plan']['id']}",
            )
        else:
            super().__init__(reason["code"], reason["message"], reason["affected"])
        self.view = view


class AgeSampler:
    """Reads the tracking age from the service at an interval while a motion runs.

    The stored execution keeps the monitor's tick gaps but not the ages it saw, so the ages
    are read from outside, over HTTP, by a thread of its own.
    """

    def __init__(self, base_url: str, project_id: str, interval_s: float) -> None:
        self._client = ServiceClient(base_url)
        self._path = f"/projects/{project_id}/tracking"
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read, name="tracking-age", daemon=True)
        self.ages_s: list[float] = []
        self.unusable = 0
        self.limit_s: float | None = None

    def __enter__(self) -> AgeSampler:
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._stop.set()
        self._thread.join(timeout=30)
        self._client.close()

    def _read(self) -> None:
        while not self._stop.is_set():
            try:
                document = self._client.get(self._path)
            except CortexNavError:
                return  # The service is gone; what was read so far stands.
            if document["age_s"] is not None:
                self.ages_s.append(float(document["age_s"]))
            self.unusable += not document["usable"]
            self.limit_s = document["max_age_s"]
            self._stop.wait(self._interval_s)

    def columns(self) -> dict[str, Any]:
        """The ``tracking_age_*`` cells of a result row."""
        if not self.ages_s:
            return {}
        return {
            "tracking_age_samples": len(self.ages_s),
            "tracking_age_median_s": statistics.median(self.ages_s),
            "tracking_age_max_s": max(self.ages_s),
            "tracking_age_limit_s": self.limit_s,
            "tracking_unusable_samples": self.unusable,
        }


@dataclass(frozen=True)
class Motion:
    """A finished motion: the plan's view and the tracking ages read while it ran."""

    view: dict[str, Any]
    ages: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------------------
# Altered inputs
# --------------------------------------------------------------------------------------


def altered_workcell(path: Path, obstacle: Box) -> Path:
    """Write the default workcell with one more obstacle; its policy stays as it is."""
    document = json.loads((MANIFESTS / "workcell_default.json").read_text(encoding="utf-8"))
    document["id"] = f"workcell-with-{obstacle.id.replace('_', '-')}"
    document["obstacles"].append(
        {
            "id": obstacle.id,
            "frame": "base_link",
            "kind": "box",
            "size_m": list(obstacle.size_m),
            "center_m": list(obstacle.center_m),
        }
    )
    path.write_text(json.dumps(document, indent=1), encoding="utf-8")
    return path


def altered_tracking_manifest(
    path: Path, change: Callable[[dict[str, Any]], None], *, refresh_checksum: bool
) -> Path:
    """Write the default tracking manifest after ``change`` edited its calibration record.

    With ``refresh_checksum`` the file is a valid manifest with another calibration.
    Without it the recorded checksum no longer fits, as after damage or a careless edit.
    """
    document = json.loads((MANIFESTS / "tracking_default.json").read_text(encoding="utf-8"))
    change(document["calibration"])
    if refresh_checksum:
        document["calibration_sha256"] = calibration_fingerprint(
            calibration_from_dict(document["calibration"])
        )
    path.write_text(json.dumps(document, indent=1), encoding="utf-8")
    return path


# --------------------------------------------------------------------------------------
# The project
# --------------------------------------------------------------------------------------


class LiveProject:
    """A project in the running service and what the suites do with it."""

    def __init__(self, bench: LiveBench, dataset: Path, project_id: str, directory: Path) -> None:
        self.bench = bench
        self.dataset = dataset
        self.id = project_id
        self.directory = directory
        self.pose: Array = nominal_pose()
        """``T_base_link_from_phantom``: where the simulated phantom was placed."""
        design = load_design()
        self.design_m = dict(zip(design.target_ids, design.targets_m, strict=True))
        """Target positions of the phantom design, in the phantom frame."""

    @classmethod
    def create(
        cls, bench: LiveBench, dataset: Path, name: str, *, moving: bool = False
    ) -> LiveProject:
        """Create a project, import the reference image and register it to the phantom.

        ``moving`` imports the second image as well.
        """
        made = cls.empty(bench, dataset, name)
        made.import_volume(FIXED_VOLUME, "fixed")
        if moving:
            made.import_volume(MOVING_VOLUME, "moving")
        made.put_pairs(made.annotated_pairs())
        made.register_points()
        return made

    @classmethod
    def empty(cls, bench: LiveBench, dataset: Path, name: str) -> LiveProject:
        """Create a project without any content."""
        project = bench.api.post("/projects", {"name": name})
        return cls(bench, dataset, project["id"], Path(project["path"]))

    def path(self, tail: str = "") -> str:
        """An API path below this project."""
        return f"/projects/{self.id}{tail}"

    def get(self, tail: str = "", **query: str | int | float) -> Any:
        """``GET`` a document of this project."""
        # Not ``api.get``: its own first parameter is called ``path``, as one query is.
        return self.bench.api.request("GET", self.path(tail), query=query or None)

    def post(self, tail: str, body: Any = None) -> Any:
        """``POST`` to this project."""
        return self.bench.api.post(self.path(tail), body)

    def put(self, tail: str, body: Any) -> Any:
        """``PUT`` a document of this project."""
        return self.bench.api.put(self.path(tail), body)

    def reopen(self) -> dict[str, Any]:
        """Open the project's directory, as after a restart; returns its description."""
        document: dict[str, Any] = self.bench.api.post(
            "/projects/open", {"path": str(self.directory)}
        )
        return document

    # ------------------------------------------------------------------ jobs and images

    def finished(self, job: Mapping[str, Any]) -> dict[str, Any]:
        """Wait until a job has ended, in whatever way, and return it."""

        def ended() -> dict[str, Any] | None:
            current: dict[str, Any] = self.bench.api.get(f"/jobs/{job['id']}")
            return current if current["state"] in _FINISHED_JOB else None

        return wait_until(
            ended,
            timeout_s=_JOB_TIMEOUT_S,
            what=f"the {job['kind']} job to finish",
            affected=f"job:{job['id']}",
        )

    def run_job(self, tail: str, body: Mapping[str, Any]) -> dict[str, Any]:
        """Queue a job and wait for its end."""
        return self.finished(self.post(tail, dict(body)))

    def nifti(self, volume_id: str) -> Path:
        """The NIfTI file of a generated volume."""
        return self.dataset / "observation" / "images" / f"{volume_id}.nii.gz"

    def dicom(self, volume_id: str) -> Path:
        """The DICOM series folder of a generated volume."""
        return self.dataset / "observation" / "images" / "dicom" / volume_id

    def import_job(self, source: Path, role: str, volume_id: str, **options: Any) -> dict[str, Any]:
        """Import a file or folder and return the finished job, however it ended."""
        body = {"path": str(source), "role": role, "volume_id": volume_id, **options}
        return self.run_job("/volumes/import", body)

    def import_volume(self, volume_id: str, role: str) -> None:
        """Import one of the generated volumes; raises the error of a failed import."""
        self.require(self.import_job(self.nifti(volume_id), role, volume_id))

    @staticmethod
    def require(job: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return a succeeded job; raise the error of any other."""
        if job["state"] == "SUCCEEDED":
            return job
        if job["error"] is not None:
            raise CortexNavError.from_dict(job["error"])
        raise CortexNavError(
            ErrorCode.INVALID_STATE,
            f"The {job['kind']} job ended as {job['state']}.",
            f"job:{job['id']}",
        )

    # ------------------------------------------------------------------ registration

    def annotations(self, volume_id: str = FIXED_VOLUME) -> dict[str, Any]:
        """The simulated clicks in one volume: fiducials and targets, in its frame."""
        path = self.dataset / "observation" / "annotations" / f"{volume_id}.json"
        document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return document

    def annotated_pairs(self) -> list[dict[str, Any]]:
        """One pair per clicked fiducial, named by the design fiducial it belongs to."""
        return [
            {
                "id": click["id"],
                "label": click["label"],
                "image_point": {
                    "frame": click["frame"],
                    "position_m": list(click["position_m"]),
                    "provenance": "simulated_annotation",
                    "source_volume_id": FIXED_VOLUME,
                },
                "phantom_fiducial_id": click["id"],
            }
            for click in self.annotations()["fiducials"]
        ]

    def put_pairs(self, pairs: Sequence[Mapping[str, Any]]) -> None:
        """Replace the project's fiducial pairs."""
        revision = self.get("/fiducials")["collection_revision"]
        self.put("/fiducials", {"expected_revision": revision, "pairs": list(pairs)})

    def register_points(
        self, registration_id: str = POINT_REGISTRATION, **options: Any
    ) -> dict[str, Any]:
        """Run a point registration and return its stored view, usable or not."""
        body = {"registration_id": registration_id, **options}
        self.require(self.run_job("/registrations/points", body))
        view: dict[str, Any] = self.get(f"/registrations/points/{registration_id}")
        return view

    # ------------------------------------------------------------------ targets

    def add_target(self, target_id: str) -> str:
        """Store a target of the design where it was clicked in the reference image."""
        click = next(item for item in self.annotations()["targets"] if item["id"] == target_id)
        return self.put_target(target_id, click["position_m"])

    def add_target_at(self, target_id: str, position_phantom_m: Sequence[float]) -> str:
        """Store a target at a phantom position, taken into the image by the registration."""
        view = self.get(f"/registrations/points/{POINT_REGISTRATION}")
        T_image_from_phantom = np.linalg.inv(as_matrix(view["T_phantom_from_image"]["matrix"]))
        image = metrics.apply(T_image_from_phantom, np.array([position_phantom_m]))[0]
        return self.put_target(target_id, [float(value) for value in image])

    def put_target(self, target_id: str, position_m: Sequence[float]) -> str:
        """Store a target at a position in the reference image."""
        self.post(
            "/targets",
            {
                "id": target_id,
                "label": f"Target {target_id}",
                "frame": "image_reference",
                "position_m": list(position_m),
                "source_volume_id": FIXED_VOLUME,
            },
        )
        return target_id

    def move_target(self, target_id: str, shift_m: Sequence[float]) -> None:
        """Edit a stored target: move it by ``shift_m`` in the image."""
        target = self.get(f"/targets/{target_id}")["target"]
        position = np.array(target["position_m"]) + np.array(shift_m)
        self.put(
            f"/targets/{target_id}",
            {
                "expected_revision": target["revision"],
                "label": target["label"],
                "frame": target["frame"],
                "position_m": [float(value) for value in position],
                "source_volume_id": target["source_volume_id"],
            },
        )

    # ------------------------------------------------------------------ tracking

    def setup(self, **paths: Path) -> dict[str, Any]:
        """Install the navigation setup; every manifest that is not named is the default."""
        body = {name: str(path) for name, path in paths.items()}
        document: dict[str, Any] = self.put("/navigation/setup", body)
        return document

    def tracking(self) -> dict[str, Any]:
        """The tracking document."""
        document: dict[str, Any] = self.get("/tracking")
        return document

    def start_tracking(self, placement: Placement | None = None, *, wait: bool = True) -> None:
        """Start the synthetic camera on the phantom, at a new placement if one is given."""
        if placement is not None:
            self.pose = placed(placement)
        if self.tracking()["state"] == "running":
            self.post("/tracking/stop")
        self.post(
            "/tracking/start",
            {
                "source": "synthetic",
                "seed": self.bench.settings.tracking_seed,
                "phantom_pose": pose_body(self.pose),
            },
        )
        if wait:
            self.wait_tracking()

    def place_phantom(self, placement: Placement) -> None:
        """Move the simulated phantom and wait until the tracked pose has followed."""
        self.pose = placed(placement)
        self.simulate(phantom_pose=pose_body(self.pose))
        self.wait_tracking()

    def push_phantom(self, shift_m: Sequence[float]) -> None:
        """Move the phantom in ``base_link`` at once, without waiting for the tracker."""
        self.pose = self.pose.copy()
        self.pose[:3, 3] += np.array(shift_m)
        self.simulate(phantom_pose=pose_body(self.pose))

    def close(self) -> None:
        """Stop the project's tracking, so that the next project can start its own."""
        if self.tracking()["state"] == "running":
            self.post("/tracking/stop")

    def simulate(self, **changes: Any) -> None:
        """Change the simulated world of the running camera."""
        self.post("/tracking/simulation", changes)

    def wait_tracking(self) -> dict[str, Any]:
        """Wait until tracking is usable and stands at the pose the phantom was placed at."""

        def settled() -> dict[str, Any] | None:
            document = self.tracking()
            if not document["usable"] or document["T_base_link_from_phantom"] is None:
                return None
            tracked = as_matrix(document["T_base_link_from_phantom"]["matrix"])
            near = (
                float(np.linalg.norm(tracked[:3, 3] - self.pose[:3, 3])) <= _SETTLED_M
                and metrics.rotation_difference(tracked, self.pose) <= _SETTLED_RAD
            )
            return document if near else None

        return wait_until(
            settled,
            timeout_s=_TRACKING_TIMEOUT_S,
            what="tracking to be usable at the pose the phantom was placed at",
            affected="tracking",
        )

    def wait_frame(self) -> dict[str, Any]:
        """Wait until the tracker has worked on a frame, whatever it made of it."""

        def processed() -> dict[str, Any] | None:
            document = self.tracking()
            return document if document["latest"] is not None else None

        return wait_until(
            processed,
            timeout_s=_TRACKING_TIMEOUT_S,
            what="the first camera frame to be processed",
            affected="tracking",
        )

    def wait_unusable(self, *codes: str, timeout_s: float = 20.0) -> dict[str, Any]:
        """Wait until tracking is not usable for one of the given reasons."""

        def lost() -> dict[str, Any] | None:
            document = self.tracking()
            reason = document["reason"]
            return document if reason is not None and reason["code"] in codes else None

        return wait_until(
            lost,
            timeout_s=timeout_s,
            what=f"tracking to be unusable for {' or '.join(codes)}",
            affected="tracking",
        )

    # ------------------------------------------------------------------ motion

    def request_plan(
        self,
        target_id: str,
        speed: Speed,
        *,
        approach_direction: Sequence[float] | None = None,
        standoff_m: float | None = None,
    ) -> tuple[dict[str, Any], str]:
        """Queue a plan and wait for the planning job; returns the job and the plan's id."""
        body: dict[str, Any] = {"target_id": target_id, **speed.model_dump()}
        if approach_direction is not None:
            body["approach_direction"] = list(approach_direction)
        if standoff_m is not None:
            body["standoff_m"] = standoff_m
        submitted = self.post("/robot/plans", body)
        return self.finished(submitted["job"]), str(submitted["plan_id"])

    def plan(self, reach: Reach, speed: Speed) -> dict[str, Any]:
        """Plan the motion of a reachable scenario; returns the stored plan's view."""
        job, plan_id = self.request_plan(
            reach.target_id,
            speed,
            approach_direction=reach.approach_direction,
            standoff_m=reach.standoff_m,
        )
        self.require(job)
        return self.plan_view(plan_id)

    def ready_plan(self, reach: Reach, speed: Speed) -> Attempted:
        """Plan, trying again when only old tracking data stood in the way."""
        return attempt(
            lambda: self.plan(reach, speed),
            limit=self.bench.settings.attempts,
            between=self.wait_tracking,
        )

    def plan_view(self, plan_id: str) -> dict[str, Any]:
        """A stored plan with its execution."""
        view: dict[str, Any] = self.get(f"/robot/plans/{plan_id}")
        return view

    def execute(self, plan_id: str) -> None:
        """Ask for the execution of a plan; a refusal raises its reason."""
        self.post(f"/robot/plans/{plan_id}/execute")

    def wait_plan(self, plan_id: str, *states: str) -> dict[str, Any]:
        """Wait until a plan is in one of ``states`` and return its view."""

        def reached() -> dict[str, Any] | None:
            view = self.plan_view(plan_id)
            return view if view["plan"]["state"] in states else None

        return wait_until(
            reached,
            timeout_s=_MOTION_TIMEOUT_S,
            what=f"plan {plan_id} to be {' or '.join(states)}",
            affected=f"robot_plan:{plan_id}",
        )

    def wait_moving(self, plan_id: str, start: Mapping[str, float], travel_rad: float) -> None:
        """Wait until a joint has turned by ``travel_rad``; raises when the motion ended first."""

        def on_the_way() -> bool:
            if self.plan_view(plan_id)["plan"]["state"] in (*ENDED, "UNKNOWN"):
                raise MotionEndedError(self.wait_plan(plan_id, *ENDED, "UNKNOWN"))
            return largest_change(start, self.bench.joints()) > travel_rad

        wait_until(on_the_way, timeout_s=60.0, what="the robot to move", affected="robot")

    def start_moving(
        self, reach: Reach, speed: Speed, travel_rad: float
    ) -> tuple[dict[str, Any], dict[str, float]]:
        """Plan and execute, and return once the robot is on its way.

        Returns the plan's view and the joints from before the motion.
        """
        view = self.plan(reach, speed)
        start = self.bench.joints()
        self.execute(view["plan"]["id"])
        self.wait_moving(view["plan"]["id"], start, travel_rad)
        return view, start

    def move(self, reach: Reach, speed: Speed, age_interval_s: float) -> Motion:
        """Plan and execute to the end; a motion that ended otherwise raises its cause."""
        view = self.plan(reach, speed)
        plan_id = view["plan"]["id"]
        with AgeSampler(self.bench.service.url, self.id, age_interval_s) as sampler:
            self.execute(plan_id)
            view = self.wait_plan(plan_id, *ENDED)
        if view["plan"]["state"] != "SUCCEEDED":
            raise MotionEndedError(view)
        return Motion(view, sampler.columns())

    def design_target_m(self, target_id: str) -> Array:
        """Where the design puts a target in ``base_link``, at the pose the phantom stands."""
        return metrics.apply(self.pose, self.design_m[target_id].reshape(1, 3))[0]


# --------------------------------------------------------------------------------------
# Poses
# --------------------------------------------------------------------------------------


def nominal_pose() -> Array:
    """The workcell's nominal ``T_base_link_from_phantom``."""
    document = json.loads((MANIFESTS / "workcell_default.json").read_text(encoding="utf-8"))
    return as_matrix(document["nominal_T_base_link_from_phantom"])


def placed(placement: Placement) -> Array:
    """``T_base_link_from_phantom`` of a declared placement."""
    pose = nominal_pose() @ metrics.rigid(
        metrics.axis_angle_matrix((0.0, 0.0, 1.0), placement.yaw_rad), (0.0, 0.0, 0.0)
    )
    pose[:3, 3] += np.array(placement.translation_m)
    return pose


def pose_body(pose: Array) -> dict[str, Any]:
    """The request body of a phantom pose."""
    return {
        "parent_frame": "base_link",
        "child_frame": "phantom",
        "matrix": [[float(value) for value in row] for row in pose],
    }
