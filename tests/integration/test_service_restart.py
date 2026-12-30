"""Persistence across a service crash, a restart and a clean shutdown.

Failure scenario "backend restart during scientific processing": the service is killed while
jobs run. After a restart on the same home, everything that had completed is still there,
every unfinished job is ``INTERRUPTED`` and never successful, and a rerun works.
"""

from __future__ import annotations

import hashlib
import statistics
from pathlib import Path

import pytest

from mri_robot_core.clock import monotonic_ns, ns_to_s


def files_under(directory: Path) -> list[str]:
    return sorted(
        str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file()
    )


def state_change(job_id: str, state: str):
    def matches(event) -> bool:
        return (
            event.type == "job.state_changed"
            and event.job_id == job_id
            and event.payload["to_state"] == state
        )

    return matches


def worker_started(job_id: str):
    return lambda event: event.type == "job.started" and event.job_id == job_id


def prepare(services, material, *, project_id: str):
    """Start a service and give it a project with a target and one completed job."""
    service = services.start(CORTEXNAV_CANCEL_GRACE_S="30", CORTEXNAV_TERMINATE_GRACE_S="30")
    directory = services.data_root / f"study-{project_id}"
    material.build_project(directory, project_id=project_id)
    service.ok("POST", "/projects/open", json={"path": str(directory)})
    service.ok(
        "POST",
        f"/projects/{project_id}/targets",
        status=201,
        json=material.target_body("Entry", (0.0815, -0.19525, -0.008), target_id="T-entry"),
    )
    stream = services.track(service.stream(project_id))
    completed = service.submit(
        project_id,
        {"scenario": "compute", "seed": 11, "steps": 2, "report_id": "report-done"},
        input_revisions={"targets": 1},
    )
    stream.wait_for(state_change(completed["id"], "SUCCEEDED"), what="the first job to succeed")
    return service, directory, stream, service.job(completed["id"])


@pytest.mark.gate
@pytest.mark.failure_scenario
def test_killing_the_service_mid_job_loses_nothing_completed_and_marks_the_rest_interrupted(
    services, material
):
    """Gate: persistence and restart with a job running, one being cancelled and one queued."""
    service, directory, stream, completed = prepare(services, material, project_id="prj_crash")
    manifest_before = service.ok("GET", "/projects/prj_crash")["manifest"]
    artifacts_before = files_under(directory / "artifacts")

    computing = service.submit(
        "prj_crash",
        {"scenario": "compute", "seed": 12, "steps": 30, "step_s": 0.1, "report_id": "report-late"},
        input_revisions={"targets": 1},
        trace_id="trace-computing",
    )
    stubborn = service.submit("prj_crash", {"scenario": "stubborn", "ignore_sigterm": True})
    queued = service.submit("prj_crash", {"scenario": "compute", "seed": 13, "steps": 1})
    workers = [
        stream.wait_for(worker_started(job["id"]), what="the worker").payload["pid"]
        for job in (computing, stubborn)
    ]
    stream.wait_for(
        lambda event: (
            event.type == "job.progress"
            and event.job_id == computing["id"]
            and event.payload["progress"] >= 0.2
        ),
        what="the computation to be under way",
    )
    # One job is being cancelled when the crash comes; its worker ignores the request.
    assert service.ok("POST", f"/jobs/{stubborn['id']}/cancel", status=202)["state"] == (
        "CANCEL_REQUESTED"
    )
    assert service.job(queued["id"])["state"] == "QUEUED"
    assert service.job(computing["id"])["state"] == "RUNNING"
    assert all(material.process_exists(pid) for pid in workers)
    assert (directory / "tmp" / "jobs" / computing["id"] / "payload.bin.part").is_file()
    last_sequence_before = stream.events[-1].sequence

    service.kill()

    # No worker outlives the service.
    material.wait_until(
        lambda: not any(material.process_exists(pid) for pid in workers),
        timeout_s=10,
        what="the workers to end with the service",
    )

    restarted = services.start(
        home=service.home, CORTEXNAV_CANCEL_GRACE_S="30", CORTEXNAV_TERMINATE_GRACE_S="30"
    )

    # Unfinished jobs are INTERRUPTED: finished, without outputs, and not successful.
    for job, was in ((computing, "RUNNING"), (stubborn, "CANCEL_REQUESTED"), (queued, "QUEUED")):
        after = restarted.job(job["id"])
        assert after["state"] == "INTERRUPTED", job
        assert after["finished_utc"] is not None
        assert after["output_ids"] == {}
        assert after["artifact_ids"] == []
        assert after["error"] is None
        history = restarted.ok("GET", f"/jobs/{job['id']}/transitions")["transitions"]
        assert (history[-1]["from_state"], history[-1]["to_state"]) == (was, "INTERRUPTED")
        assert history[-1]["reason"] == f"the service restarted while the job was {was}"
    assert restarted.job(computing["id"])["progress"] < 1
    assert restarted.job(computing["id"])["trace_id"] == "trace-computing"
    assert restarted.job(stubborn["id"])["cancel_requested_utc"] is not None
    assert restarted.job(queued["id"])["started_utc"] is None
    assert restarted.ok("GET", "/health")["jobs"] == {"running": 0, "queued": 0, "max_workers": 2}

    # Everything that had completed is intact: the project, its edits, the job and its files.
    assert restarted.job(completed["id"]) == completed
    detail = restarted.ok("GET", "/projects/prj_crash")
    assert detail["manifest"] == manifest_before
    assert detail["status"]["integrity_ok"] is True
    assert detail["integrity"]["mode"] == "hash"
    assert detail["manifest"]["targets"]["T-entry"]["position_m"] == [0.0815, -0.19525, -0.008]
    report = detail["manifest"]["reports"]["report-done"]
    assert report["job_id"] == completed["id"]
    assert "report-late" not in detail["manifest"]["reports"]
    for artifact_id in completed["artifact_ids"]:
        view = restarted.ok("GET", f"/projects/prj_crash/artifacts/{artifact_id}")
        content = restarted.get(f"/projects/prj_crash/artifacts/{artifact_id}/content").content
        assert hashlib.sha256(content).hexdigest() == view["artifact"]["sha256"]
    assert files_under(directory / "artifacts") == artifacts_before
    # The half-written outputs of the interrupted jobs are gone.
    assert files_under(directory / "tmp") == []

    # The event history survived and continues with larger sequence numbers.
    replay = services.track(restarted.stream("prj_crash"))
    replay.wait_for(state_change(queued["id"], "INTERRUPTED"), what="the interruptions")
    sequences = replay.sequences()
    assert sequences == sorted(set(sequences))
    old = [event for event in replay.events if event.sequence <= last_sequence_before]
    assert [event.sequence for event in old] == [
        event.sequence for event in stream.events if event.sequence <= last_sequence_before
    ]
    assert [event.data for event in old] == [
        event.data for event in stream.events if event.sequence <= last_sequence_before
    ]
    interrupted = [
        event
        for event in replay.events
        if event.type == "job.state_changed" and event.payload["to_state"] == "INTERRUPTED"
    ]
    assert {event.job_id for event in interrupted} == {
        computing["id"],
        stubborn["id"],
        queued["id"],
    }
    assert min(event.sequence for event in interrupted) > last_sequence_before

    # A rerun is a new job from the stored inputs and configuration, and it completes.
    rerun = restarted.ok("POST", f"/jobs/{computing['id']}/rerun", status=202)
    assert rerun["rerun_of_job_id"] == computing["id"]
    assert rerun["parameters"] == computing["parameters"]
    assert rerun["input_revisions"] == {"targets": 1}
    done = restarted.wait_for_job(rerun["id"], ("SUCCEEDED", "FAILED"))
    assert done["state"] == "SUCCEEDED"
    assert done["output_ids"] == {"report": "report-late"}
    assert restarted.job(computing["id"])["state"] == "INTERRUPTED"
    final = restarted.ok("GET", "/projects/prj_crash")["manifest"]
    assert final["reports"]["report-late"]["job_id"] == rerun["id"]
    assert final["reports"]["report-done"] == report


def test_a_clean_shutdown_interrupts_running_and_queued_jobs_and_leaves_no_process(
    services, material
):
    service, directory, stream, completed = prepare(services, material, project_id="prj_stop")
    first = service.submit(
        "prj_stop", {"scenario": "compute", "seed": 21, "steps": 400, "step_s": 0.1}
    )
    second = service.submit("prj_stop", {"scenario": "stubborn"})
    waiting = service.submit("prj_stop", {"scenario": "compute", "seed": 22, "steps": 1})
    workers = [
        stream.wait_for(worker_started(job["id"]), what="the worker").payload["pid"]
        for job in (first, second)
    ]

    code = service.stop()

    # The process waited for its workers: none is left the moment it has exited.
    assert code == 0
    assert not any(material.process_exists(pid) for pid in workers)
    assert files_under(directory / "tmp") == []
    assert not (service.home / "service.json").exists()
    # The stream was told about the interruptions before it ended.
    ended = {
        event.job_id: event.payload["reason"]
        for event in stream.events
        if event.type == "job.state_changed" and event.payload["to_state"] == "INTERRUPTED"
    }
    assert ended[waiting["id"]] == "the service shut down while the job was queued"
    assert ended[first["id"]].startswith("the service shut down while the job was running")

    restarted = services.start(home=service.home)
    for job in (first, second, waiting):
        after = restarted.job(job["id"])
        assert after["state"] == "INTERRUPTED"
        assert after["artifact_ids"] == []
    assert restarted.job(waiting["id"])["started_utc"] is None
    assert restarted.job(completed["id"]) == completed
    history = restarted.ok("GET", f"/jobs/{second['id']}/transitions")["transitions"]
    assert history[-1]["reason"] == (
        "the service shut down while the job was running; the worker was terminated after it "
        "did not stop when asked"
    )
    rerun = restarted.ok("POST", f"/jobs/{waiting['id']}/rerun", status=202)
    assert restarted.wait_for_job(rerun["id"], ("SUCCEEDED", "FAILED"))["state"] == "SUCCEEDED"


def test_the_project_index_and_edits_survive_a_restart(services, material):
    service = services.start(plain=True)
    created = service.ok("POST", "/projects", status=201, json={"name": "Kept across restarts"})
    directory = services.data_root / "study-kept"
    material.build_project(directory, project_id="prj_kept")
    service.ok("POST", "/projects/open", json={"path": str(directory)})
    service.ok(
        "PUT",
        "/projects/prj_kept/fiducials",
        json={
            "expected_revision": 0,
            "pairs": [material.fiducial_pair_body(index) for index in range(5)],
        },
    )
    fiducials = service.ok("GET", "/projects/prj_kept/fiducials")
    listed = service.ok("GET", "/projects")
    assert service.stop() == 0

    restarted = services.start(home=service.home, plain=True)

    assert restarted.ok("GET", "/projects") == listed
    assert restarted.ok("GET", "/projects/prj_kept/fiducials") == fiducials
    assert restarted.ok("GET", f"/projects/{created['id']}")["name"] == "Kept across restarts"
    # Revisions continue where they were: the old revision is still the one to edit against.
    again = restarted.ok(
        "PUT",
        "/projects/prj_kept/fiducials",
        json={"expected_revision": 1, "pairs": [material.fiducial_pair_body(0)]},
    )
    assert again["collection_revision"] == 2


def timed(call) -> tuple[object, float]:
    """Run ``call`` and return its result with the seconds it took on the raw clock."""
    started = monotonic_ns()
    result = call()
    return result, ns_to_s(monotonic_ns() - started)


def test_save_and_reopen_times_of_a_realistic_project_are_measured(
    services, material, measurements
):
    """Two 160 x 160 x 128 volumes (6.6 MB each), five fiducial pairs and twelve targets."""
    service = services.start(plain=True)
    directory = services.data_root / "study-realistic"
    material.build_project(directory, project_id="prj_real", shape=(160, 160, 128))
    _, first_open_s = timed(
        lambda: service.ok("POST", "/projects/open", json={"path": str(directory)})
    )
    service.ok(
        "PUT",
        "/projects/prj_real/fiducials",
        json={
            "expected_revision": 0,
            "pairs": [material.fiducial_pair_body(index) for index in range(5)],
        },
    )
    edits = []
    for index in range(12):
        body = material.target_body(
            f"Target {index + 1}", (0.0815 + 0.0013 * index, -0.19525 + 0.0007 * index, -0.008)
        )
        _, seconds = timed(
            lambda body=body: service.ok(
                "POST", "/projects/prj_real/targets", status=201, json=body
            )
        )
        edits.append(seconds)
    saves = [timed(lambda: service.ok("POST", "/projects/prj_real/save"))[1] for _ in range(5)]
    before = service.ok("GET", "/projects/prj_real")
    assert service.stop() == 0

    restarted = services.start(home=service.home, plain=True)
    after, reopen_s = timed(lambda: restarted.ok("GET", "/projects/prj_real"))
    _, second_read_s = timed(lambda: restarted.ok("GET", "/projects/prj_real"))

    # The reopened project is the saved one, with every artifact checked against its hash.
    assert after["manifest"] == before["manifest"]
    assert after["counts"]["targets"] == 12
    assert after["counts"]["fiducials"] == 5
    assert after["integrity"]["mode"] == "hash"
    assert after["integrity"]["artifact_count"] == 2
    assert after["integrity"]["issues"] == []
    artifact_bytes = sum(
        item["artifact"]["size_bytes"]
        for item in restarted.ok("GET", "/projects/prj_real/artifacts")["artifacts"]
    )
    assert artifact_bytes > 13_000_000
    measurements["project_save_and_reopen_s"] = {
        "project": "2 volumes, 5 fiducial pairs, 12 targets",
        "artifact_megabytes": round(artifact_bytes / 1e6, 1),
        "edit_save_median": round(statistics.median(edits), 4),
        "checkpoint_save_median": round(statistics.median(saves), 4),
        "reopen_with_hash_check": round(reopen_s, 4),
        "first_open_with_hash_check": round(first_open_s, 4),
        "read_when_already_open": round(second_read_s, 4),
        "what": "HTTP round trips on loopback, raw monotonic clock",
    }
