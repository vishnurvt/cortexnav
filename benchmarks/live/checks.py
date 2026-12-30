"""What was kept, and what was claimed.

Two questions are asked after every injected failure. :func:`stored_objects` and
:func:`lost_objects` answer whether the results made before it survived, and
:func:`unacknowledged` whether anything is shown as completed that nobody confirmed. Both
read the project through the service, as the user's window would, and compare it with the
files on disk and with the robot bridge's own event log.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any, Final

from benchmarks.live.bench import LiveBench, process_exists, refusal
from benchmarks.live.events import EventReader
from benchmarks.live.project import LiveProject
from mri_robot_cli.demo.client import wait_until

__all__ = [
    "damaged_files",
    "exists",
    "lost_objects",
    "start_worker",
    "stored_objects",
    "transitions",
    "unacknowledged",
    "worker_gone",
]

_COLLECTIONS: Final = (
    "volumes",
    "fiducials",
    "targets",
    "point_registrations",
    "image_registrations",
    "transforms",
    "robot_plans",
    "artifacts",
)
_WORKER_GONE_TIMEOUT_S: Final = 20.0
_MARKS: Final = ("valid", "invalid_reason", "invalidated_reason")
"""Members that say whether a result is out of date. The product sets them when an input
changes, and the result itself stays as it was."""


def stored_objects(project: LiveProject) -> dict[str, Any]:
    """Every stored object of the project as the service reports it, by kind and id.

    The marks that a result is out of date are left out: they are no part of the result.
    """
    manifest = project.get("", include_manifest="true")["manifest"]
    return {
        f"{collection}/{name}": {key: item for key, item in value.items() if key not in _MARKS}
        for collection in _COLLECTIONS
        for name, value in manifest[collection].items()
    }


def lost_objects(
    project: LiveProject, before: Mapping[str, Any], *, changing: Collection[str] = ()
) -> list[str]:
    """The objects of ``before`` that are gone or different now.

    ``changing`` names objects, by the start of their name, that the scenario itself changes,
    such as the plan whose motion it interrupts.
    """
    now = stored_objects(project)
    return [
        name
        for name, value in before.items()
        if not name.startswith(tuple(changing)) and (name not in now or now[name] != value)
    ]


def damaged_files(project: LiveProject) -> list[str]:
    """Artifacts whose file is missing or no longer has its recorded SHA-256."""
    report = project.get("/integrity", mode="hash")
    return [f"{issue['artifact_id']}: {issue['code']}" for issue in report["issues"]]


def unacknowledged(project: LiveProject, finished_plans: Collection[str]) -> list[str]:
    """Whatever the project shows as completed without a confirmation behind it.

    A plan that reads ``SUCCEEDED`` needs an execution that the bridge confirmed, and an
    ``EXECUTION_FINISHED`` event of the bridge with that state: ``finished_plans`` holds the
    bridge plan ids of those events. A job that reads ``SUCCEEDED`` needs its recorded
    transition from ``RUNNING``.
    """
    found = []
    for view in project.get("/robot/plans")["plans"]:
        plan, execution = view["plan"], view["execution"]
        if plan["state"] != "SUCCEEDED":
            continue
        confirmed = execution is not None and execution["confirmed"]
        if not confirmed or plan["bridge_plan_id"] not in finished_plans:
            found.append(f"robot_plan:{plan['id']}")
    for job in project.get("/jobs")["jobs"]:
        if job["state"] == "SUCCEEDED" and transitions(project.bench, job["id"])[-2:] != [
            "RUNNING",
            "SUCCEEDED",
        ]:
            found.append(f"job:{job['id']}")
    return found


def transitions(bench: LiveBench, job_id: str) -> list[str]:
    """The states a job went through, in order."""
    document = bench.api.get(f"/jobs/{job_id}/transitions")
    return [str(item["to_state"]) for item in document["transitions"]]


def exists(project: LiveProject, tail: str) -> bool:
    """Whether the project has the object at an API path."""
    error = refusal(lambda: project.get(tail))
    if error is not None and error.code.value != "NOT_FOUND":
        raise error
    return error is None


def start_worker(
    project: LiveProject, tail: str, body: Mapping[str, Any], *, message: str
) -> tuple[dict[str, Any], int]:
    """Queue a job and wait until its worker process reports ``message`` as its progress.

    Returns the job and the worker's process id, which the service announces on the event
    stream. A job that ends before that cannot be interrupted any more and raises an error.
    """
    with EventReader(project.bench.service.url, project.id, after=0) as events:
        job: dict[str, Any] = project.post(tail, dict(body))
        started = events.wait_for(
            lambda event: event.type == "job.started" and event.job_id == job["id"],
            what="the start of the job",
        )
        events.wait_for(
            lambda event: (
                event.job_id == job["id"]
                and event.type == "job.progress"
                and str(event.payload["message"]).startswith(message)
            ),
            what=f"the progress {message!r} of the job",
            timeout_s=120.0,
        )
    return job, int(started.payload["pid"])


def worker_gone(pid: int) -> None:
    """Wait until a worker process has ended; raises when it is still there."""
    wait_until(
        lambda: not process_exists(pid),
        timeout_s=_WORKER_GONE_TIMEOUT_S,
        what=f"the worker process {pid} to end",
        affected=f"process:{pid}",
        interval_s=0.005,
    )
