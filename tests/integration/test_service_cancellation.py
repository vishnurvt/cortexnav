"""Cancellation is real: the worker process is gone and nothing it wrote is kept.

The service under test asks a worker to stop, terminates it after 1.0 s
(``CORTEXNAV_CANCEL_GRACE_S``) and kills it after a further 1.0 s
(``CORTEXNAV_TERMINATE_GRACE_S``).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from mri_robot_core.clock import monotonic_ns, ns_to_s

CANCEL_GRACE_S = 1.0
TERMINATE_GRACE_S = 1.0


def files_under(directory: Path) -> list[str]:
    return sorted(
        str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file()
    )


@pytest.fixture(scope="module")
def project(service, shared_services, material):
    directory = shared_services.data_root / "study-cancel"
    material.build_project(directory, project_id="prj_cancel")
    service.ok("POST", "/projects/open", json={"path": str(directory)})
    return directory


@pytest.fixture
def stream(service, shared_services, project):
    latest = service.ok("GET", "/projects/prj_cancel", params={"include_manifest": "false"})[
        "latest_event_sequence"
    ]
    return shared_services.track(service.stream("prj_cancel", last_event_id=latest))


def state_change(job_id: str, state: str):
    def matches(event) -> bool:
        return (
            event.type == "job.state_changed"
            and event.job_id == job_id
            and event.payload["to_state"] == state
        )

    return matches


def start_and_wait_for_work(service, stream, parameters, *, progress_at_least: float):
    """Submit a job and return it with its worker's pid once it is in the middle of its work."""
    job = service.submit("prj_cancel", parameters)
    started = stream.wait_for(
        lambda event: event.type == "job.started" and event.job_id == job["id"],
        what="the worker to start",
    )
    stream.wait_for(
        lambda event: (
            event.type == "job.progress"
            and event.job_id == job["id"]
            and event.payload["progress"] >= progress_at_least
        ),
        what="the job to be in the middle of its work",
    )
    return job, started.payload["pid"]


def cancel_and_time(service, stream, job_id: str) -> tuple[dict, float]:
    """Request cancellation; return the response and the seconds until ``CANCELLED`` arrived."""
    requested_ns = monotonic_ns()
    response = service.ok("POST", f"/jobs/{job_id}/cancel", status=202)
    cancelled = stream.wait_for(state_change(job_id, "CANCELLED"), what="the job to be cancelled")
    return response, ns_to_s(cancelled.received_ns - requested_ns)


@pytest.mark.gate
def test_cancelling_a_job_in_the_middle_of_its_computation_stops_the_process_and_keeps_nothing(
    service, project, stream, material, measurements
):
    """Gate: cancel a mid-computation job; its worker is gone and no partial output is committed."""
    artifacts_before = files_under(project / "artifacts")
    detail_before = service.ok("GET", "/projects/prj_cancel", params={"include_manifest": "false"})
    job, worker = start_and_wait_for_work(
        service,
        stream,
        {"scenario": "compute", "seed": 3, "steps": 300, "step_s": 0.1, "report_id": "never"},
        progress_at_least=0.01,
    )
    job_id = job["id"]
    temp_dir = project / "tmp" / "jobs" / job_id
    # The job really is mid-computation: a live process with a half-written output file.
    assert material.process_exists(worker)
    assert (temp_dir / "payload.bin.part").is_file()
    running = service.job(job_id)
    assert running["state"] == "RUNNING"
    assert 0 < running["progress"] < 1

    response, seconds = cancel_and_time(service, stream, job_id)

    # The request is acknowledged as a request; CANCELLED comes only when the work has stopped.
    assert response["state"] == "CANCEL_REQUESTED"
    assert response["cancel_requested_utc"] is not None
    assert response["finished_utc"] is None
    # When CANCELLED is announced, the worker process no longer exists.
    assert not material.process_exists(worker)
    assert seconds < CANCEL_GRACE_S, "a cooperative handler stops within one step"
    cancelled = service.job(job_id)
    assert cancelled["state"] == "CANCELLED"
    assert cancelled["finished_utc"] is not None
    assert cancelled["output_ids"] == {}
    assert cancelled["artifact_ids"] == []
    assert cancelled["error"] is None
    assert 0 < cancelled["progress"] < 1

    # No partial output was committed and none is left on disk.
    assert not temp_dir.exists()
    assert files_under(project / "tmp") == []
    assert files_under(project / "artifacts") == artifacts_before
    detail_after = service.ok("GET", "/projects/prj_cancel", params={"include_manifest": "false"})
    assert detail_after["generation"] == detail_before["generation"]
    assert detail_after["counts"] == detail_before["counts"]
    assert "never" not in service.ok("GET", "/projects/prj_cancel")["manifest"]["reports"]

    history = service.ok("GET", f"/jobs/{job_id}/transitions")["transitions"]
    assert [(item["from_state"], item["to_state"]) for item in history] == [
        (None, "QUEUED"),
        ("QUEUED", "RUNNING"),
        ("RUNNING", "CANCEL_REQUESTED"),
        ("CANCEL_REQUESTED", "CANCELLED"),
    ]
    assert history[-1]["reason"] == "the worker stopped when asked"
    log = (service.home / "logs" / "jobs" / f"{job_id}.log").read_text()
    assert f"job {job_id} stopped on request" in log
    # Asking again is harmless and changes nothing.
    assert service.ok("POST", f"/jobs/{job_id}/cancel", status=202) == cancelled
    measurements["cancel_cooperative_s"] = round(seconds, 3)


@pytest.mark.gate
def test_a_handler_that_ignores_the_request_is_terminated_with_its_children(
    service, project, stream, material, measurements
):
    """Gate: a handler that never checks for cancellation is terminated after the grace period."""
    artifacts_before = files_under(project / "artifacts")
    job, worker = start_and_wait_for_work(
        service,
        stream,
        {"scenario": "stubborn", "spawn_child": True},
        progress_at_least=0.1,
    )
    job_id = job["id"]
    announced = stream.wait_for(
        lambda event: event.type == "job.message" and event.job_id == job_id,
        what="the handler to name its child process",
    )
    child = int(re.fullmatch(r"child pid (\d+)", announced.payload["message"]).group(1))
    assert material.process_exists(worker)
    assert material.process_exists(child)
    assert (project / "tmp" / "jobs" / job_id / "partial.bin").is_file()

    response, seconds = cancel_and_time(service, stream, job_id)

    assert response["state"] == "CANCEL_REQUESTED"
    # It was given the whole grace period, then stopped for real.
    assert CANCEL_GRACE_S <= seconds < CANCEL_GRACE_S + TERMINATE_GRACE_S
    assert not material.process_exists(worker)
    material.wait_until(
        lambda: not material.process_exists(child), timeout_s=5, what="the child process to go"
    )
    cancelled = service.job(job_id)
    assert cancelled["state"] == "CANCELLED"
    assert cancelled["artifact_ids"] == []
    assert files_under(project / "tmp") == []
    assert files_under(project / "artifacts") == artifacts_before
    history = service.ok("GET", f"/jobs/{job_id}/transitions")["transitions"]
    assert history[-1]["reason"] == "the worker was terminated after it did not stop when asked"
    notes = [
        event.payload
        for event in stream.of_type("job.message", job_id)
        if event.payload["source"] == "service"
    ]
    assert [note["message"] for note in notes] == [
        "The worker did not stop within 1 s of being asked; it was sent SIGTERM."
    ]
    measurements["cancel_terminated_s"] = round(seconds, 3)


@pytest.mark.gate
def test_a_handler_that_also_ignores_termination_is_killed(
    service, project, stream, material, measurements
):
    """Gate: a worker that ignores SIGTERM too is killed, and only then reported cancelled."""
    job, worker = start_and_wait_for_work(
        service, stream, {"scenario": "stubborn", "ignore_sigterm": True}, progress_at_least=0.1
    )
    job_id = job["id"]

    response, seconds = cancel_and_time(service, stream, job_id)

    assert response["state"] == "CANCEL_REQUESTED"
    assert CANCEL_GRACE_S + TERMINATE_GRACE_S <= seconds < CANCEL_GRACE_S + TERMINATE_GRACE_S + 2
    assert not material.process_exists(worker)
    assert service.job(job_id)["state"] == "CANCELLED"
    assert files_under(project / "tmp") == []
    history = service.ok("GET", f"/jobs/{job_id}/transitions")["transitions"]
    assert history[-1]["reason"] == "the worker was killed after it ignored termination"
    notes = [
        event.payload["message"]
        for event in stream.of_type("job.message", job_id)
        if event.payload["source"] == "service"
    ]
    assert notes == [
        "The worker did not stop within 1 s of being asked; it was sent SIGTERM.",
        "The worker ignored SIGTERM for 1 s; it was sent SIGKILL.",
    ]
    measurements["cancel_killed_s"] = round(seconds, 3)


def test_while_cancellation_is_pending_the_job_is_not_reported_cancelled(
    service, project, stream, material
):
    job, worker = start_and_wait_for_work(
        service, stream, {"scenario": "stubborn"}, progress_at_least=0.1
    )

    response = service.ok("POST", f"/jobs/{job['id']}/cancel", status=202)

    # Until the process is gone the state stays CANCEL_REQUESTED, whoever asks and however often.
    assert response["state"] == "CANCEL_REQUESTED"
    assert material.process_exists(worker)
    assert service.job(job["id"])["state"] == "CANCEL_REQUESTED"
    assert service.ok("POST", f"/jobs/{job['id']}/cancel", status=202)["state"] == (
        "CANCEL_REQUESTED"
    )
    listed = service.ok("GET", "/projects/prj_cancel/jobs", params={"state": "CANCEL_REQUESTED"})
    assert [item["id"] for item in listed["jobs"]] == [job["id"]]
    stream.wait_for(state_change(job["id"], "CANCELLED"), what="the cancellation to finish")
    assert not material.process_exists(worker)


def test_cancelling_one_job_leaves_the_other_running_job_alone(service, project, stream):
    keep = service.submit(
        "prj_cancel", {"scenario": "compute", "seed": 5, "steps": 12, "step_s": 0.1}
    )
    drop, _ = start_and_wait_for_work(
        service,
        stream,
        {"scenario": "compute", "seed": 6, "steps": 300, "step_s": 0.1},
        progress_at_least=0.01,
    )

    service.ok("POST", f"/jobs/{drop['id']}/cancel", status=202)

    stream.wait_for(state_change(drop["id"], "CANCELLED"), what="the cancelled job")
    stream.wait_for(state_change(keep["id"], "SUCCEEDED"), what="the other job to succeed")
    kept = service.job(keep["id"])
    assert kept["state"] == "SUCCEEDED"
    assert len(kept["artifact_ids"]) == 2
    assert files_under(project / "tmp") == []


def test_a_finished_job_cannot_be_cancelled(service, project, stream, expect_error):
    job = service.submit("prj_cancel", {"scenario": "compute", "seed": 9, "steps": 1})
    stream.wait_for(state_change(job["id"], "SUCCEEDED"), what="the job to succeed")
    done = service.job(job["id"])

    response = service.post(f"/jobs/{job['id']}/cancel")

    error = expect_error(response, 409, "INVALID_STATE", affected=f"job:{job['id']}")
    assert error["details"] == {"state": "SUCCEEDED"}
    assert service.job(job["id"]) == done
    assert len(done["artifact_ids"]) == 2
