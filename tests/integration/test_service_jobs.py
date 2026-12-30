"""The job engine over HTTP: real child processes, progress, commits, failures, queueing."""

from __future__ import annotations

import hashlib
import json
import os
import statistics
from pathlib import Path

import pytest

PRIVATE_TEXT = "scan of patient folder"


def expected_digest(seed: int, rounds: int) -> str:
    """The answer the hashing job must produce, computed here independently."""
    value = f"cortexnav-test-{seed}".encode()
    for _ in range(rounds):
        value = hashlib.sha256(value).digest()
    return value.hex()


def expected_payload(seed: int, size: int) -> bytes:
    block = hashlib.sha256(f"payload-{seed}".encode()).digest()
    return (block * (size // len(block) + 1))[:size]


def files_under(directory: Path) -> list[str]:
    return sorted(
        str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file()
    )


@pytest.fixture(scope="module")
def project(service, shared_services, material):
    """A project with two volumes and one target, opened in the service."""
    directory = shared_services.data_root / "study-jobs"
    material.build_project(directory, project_id="prj_jobs")
    service.ok("POST", "/projects/open", json={"path": str(directory)})
    service.ok(
        "POST",
        "/projects/prj_jobs/targets",
        status=201,
        json=material.target_body("Entry", (0.0815, -0.19525, -0.008), target_id="T-entry"),
    )
    return directory


@pytest.fixture
def stream(service, shared_services, project):
    """The project's event stream, following only what happens from now on."""
    latest = service.ok("GET", "/projects/prj_jobs", params={"include_manifest": "false"})[
        "latest_event_sequence"
    ]
    return shared_services.track(service.stream("prj_jobs", last_event_id=latest))


def finished(job_id: str, state: str):
    def matches(event) -> bool:
        return (
            event.type == "job.state_changed"
            and event.job_id == job_id
            and event.payload["to_state"] == state
        )

    return matches


# --------------------------------------------------------------------------------------
# A successful job
# --------------------------------------------------------------------------------------


def test_a_job_runs_in_its_own_process_reports_progress_and_commits_its_outputs(
    service, project, stream, material, measurements
):
    revisions = service.ok("GET", "/projects/prj_jobs", params={"include_manifest": "false"})
    inputs = {
        "targets": revisions["collection_revisions"]["targets"],
        "volume:vol_t1": 1,
        "target:T-entry": 1,
    }
    artifacts_before = files_under(project / "artifacts")

    submitted = service.submit(
        "prj_jobs",
        {"scenario": "compute", "seed": 7, "steps": 5, "step_s": 0.1, "report_id": "report-a"},
        input_revisions=inputs,
        trace_id="job-trace-1",
    )
    job_id = submitted["id"]
    assert submitted["state"] in ("QUEUED", "RUNNING")
    assert submitted["kind"] == "report"
    assert submitted["project_id"] == "prj_jobs"
    assert submitted["trace_id"] == "job-trace-1"
    assert submitted["input_revisions"] == inputs
    assert submitted["output_ids"] == {}
    assert submitted["rerun_of_job_id"] is None

    stream.wait_for(lambda event: event.type == "job.summary", what="the job summary")
    events = [event for event in stream.events if event.job_id == job_id]

    # Every event of the job carries the trace identifier of the request that started it.
    assert {event.data["trace_id"] for event in events} == {"job-trace-1"}
    assert [event.sequence for event in events] == sorted(event.sequence for event in events)
    types = [event.type for event in events]
    states = [
        (event.payload["from_state"], event.payload["to_state"])
        for event in events
        if event.type == "job.state_changed"
    ]
    assert states == [(None, "QUEUED"), ("QUEUED", "RUNNING"), ("RUNNING", "SUCCEEDED")]
    assert types.index("job.started") > types.index("job.state_changed")
    assert types[-2:] == ["job.state_changed", "job.summary"]

    # The work ran in a child process of the service, which is gone now.
    started = stream.of_type("job.started", job_id)[0].payload
    worker = started["pid"]
    assert worker not in (service.pid, os.getpid())
    assert not material.process_exists(worker)
    assert 0 < started["start_latency_s"] < 10
    assert started["start_latency_s"] == pytest.approx(
        started["queue_wait_s"] + started["spawn_s"], abs=1e-6
    )

    # Progress arrived on the stream while the job ran, never going backwards.
    progress = [event.payload["progress"] for event in stream.of_type("job.progress", job_id)]
    assert len(progress) >= 3
    assert progress == sorted(progress)
    assert progress[-1] == 1.0
    assert 0 < progress[1] < 1
    last_progress = stream.of_type("job.progress", job_id)[-1]
    assert last_progress.payload["message"] == "step 5 of 5"
    assert last_progress.sequence < stream.wait_for(finished(job_id, "SUCCEEDED"), what="").sequence
    messages = [event.payload for event in stream.of_type("job.message", job_id)]
    assert {"message": "finished 5 steps", "source": "job"} in messages
    summary = stream.of_type("job.summary", job_id)[0].payload["summary"]
    assert summary == {"digest": expected_digest(7, 100000), "steps": 5, "target_count": 1}

    # The finished job lists what it produced.
    job = service.job(job_id)
    assert job["state"] == "SUCCEEDED"
    assert job["progress"] == 1.0
    assert job["error"] is None
    assert job["output_ids"] == {"report": "report-a"}
    assert len(job["artifact_ids"]) == 2
    assert job["started_utc"] <= job["finished_utc"]
    assert job["cancel_requested_utc"] is None

    # The outputs are committed artifacts with the right content.
    manifest = service.ok("GET", "/projects/prj_jobs")["manifest"]
    report = manifest["reports"]["report-a"]
    assert report["job_id"] == job_id
    assert report["revision"] == 1
    assert report["input_revisions"] == inputs
    assert sorted(report["artifact_ids"].values()) == sorted(job["artifact_ids"])
    answer = service.get(
        f"/projects/prj_jobs/artifacts/{report['artifact_ids']['answer']}/content"
    ).json()
    assert answer == {
        "seed": 7,
        "rounds": 100000,
        "digest": expected_digest(7, 100000),
        "inputs": inputs,
        "target_ids": ["T-entry"],
    }
    payload = service.get(
        f"/projects/prj_jobs/artifacts/{report['artifact_ids']['payload']}/content"
    )
    assert payload.content == expected_payload(7, 4096)
    for artifact_id in job["artifact_ids"]:
        view = service.ok("GET", f"/projects/prj_jobs/artifacts/{artifact_id}")
        assert view["artifact"]["produced_by_job_id"] == job_id
        assert view["dependants"] == ["report:report-a"]
        assert view["available"] is True
        lineage = service.ok(
            "GET", "/projects/prj_jobs/lineage", params={"key": f"artifact:{artifact_id}"}
        )
        assert lineage["job_id"] == job_id
        assert {item["key"]: item["used_revision"] for item in lineage["inputs"]} == inputs
        assert lineage["inputs_changed"] is False
    assert len(files_under(project / "artifacts")) == len(artifacts_before) + 2

    # Nothing temporary is left, and the job has its own log.
    assert files_under(project / "tmp") == []
    log = (service.home / "logs" / "jobs" / f"{job_id}.log").read_text()
    assert f"job {job_id} kind=report" in log
    assert "[handler] finished 5 steps" in log

    # The recorded history matches the events that announced it.
    history = service.ok("GET", f"/jobs/{job_id}/transitions")
    assert [(item["from_state"], item["to_state"]) for item in history["transitions"]] == states
    assert [item["event_sequence"] for item in history["transitions"]] == [
        event.sequence for event in events if event.type == "job.state_changed"
    ]
    assert history["transitions"][0]["reason"] == "submitted"
    assert history["transitions"][-1]["reason"] == "outputs committed"
    measurements["job_progress_events_for_5_steps"] = len(progress)


def test_identical_output_is_stored_once(service, project, stream):
    parameters = {"scenario": "compute", "seed": 7, "steps": 5, "step_s": 0.01}
    before = files_under(project / "artifacts")

    first = service.submit("prj_jobs", parameters)
    second = service.submit("prj_jobs", parameters)
    done = [service.wait_for_job(job["id"], ("SUCCEEDED", "FAILED")) for job in (first, second)]

    assert [job["state"] for job in done] == ["SUCCEEDED", "SUCCEEDED"]
    # Same content, same hash: both jobs point at the same immutable files.
    assert sorted(done[0]["artifact_ids"]) == sorted(done[1]["artifact_ids"])
    assert done[0]["output_ids"] == {}
    after = files_under(project / "artifacts")
    assert len(after) - len(before) <= 2
    for artifact_id in done[0]["artifact_ids"]:
        view = service.ok("GET", f"/projects/prj_jobs/artifacts/{artifact_id}")
        with open(view["path"], "rb") as stream_:
            assert hashlib.sha256(stream_.read()).hexdigest() == view["artifact"]["sha256"]


# --------------------------------------------------------------------------------------
# Failures
# --------------------------------------------------------------------------------------


def test_a_failing_handler_gives_a_structured_error_and_commits_nothing(service, project, stream):
    before = files_under(project / "artifacts")
    count_before = service.ok("GET", "/projects/prj_jobs")["counts"]["artifacts"]

    submitted = service.submit("prj_jobs", {"scenario": "fail"}, trace_id="job-trace-fail")
    failed = stream.wait_for(finished(submitted["id"], "FAILED"), what="the failure")
    job = service.job(submitted["id"])

    assert job["state"] == "FAILED"
    assert job["error"] == {
        "code": "REGISTRATION_FAILED",
        "message": "The optimiser diverged at level 2 of 3.",
        "affected": "image_registration",
        "recoverable": True,
        "action": "Check the inputs and parameters, then run the registration again.",
        "details": {"level": 2, "metric": -0.125},
        "trace_id": "job-trace-fail",
    }
    assert failed.payload["error"] == job["error"]
    assert job["output_ids"] == {}
    assert job["artifact_ids"] == []
    assert job["finished_utc"] is not None
    assert 0 < job["progress"] < 1
    # The partial file the handler wrote was discarded with its temporary directory.
    assert files_under(project / "tmp") == []
    assert files_under(project / "artifacts") == before
    assert service.ok("GET", "/projects/prj_jobs")["counts"]["artifacts"] == count_before


def test_an_unexpected_exception_is_internal_with_the_traceback_only_in_the_job_log(
    service, project, stream
):
    submitted = service.submit("prj_jobs", {"scenario": "crash"})
    failed = stream.wait_for(finished(submitted["id"], "FAILED"), what="the failure")
    response = service.get(f"/jobs/{submitted['id']}")
    job = response.json()

    assert job["error"]["code"] == "INTERNAL"
    assert job["error"]["affected"] == f"job:{submitted['id']}"
    assert job["error"]["details"] == {"exception_type": "RuntimeError"}
    assert job["error"]["recoverable"] is False
    for text in (response.text, json.dumps(failed.data)):
        assert PRIVATE_TEXT not in text
        assert "Traceback" not in text
        assert "service_test_handlers" not in text
    log = (service.home / "logs" / "jobs" / f"{submitted['id']}.log").read_text()
    assert "Traceback (most recent call last)" in log
    assert PRIVATE_TEXT in log
    assert files_under(project / "tmp") == []


def test_a_worker_that_dies_is_a_failure_with_its_exit_code(service, project, stream):
    submitted = service.submit("prj_jobs", {"scenario": "die"})
    stream.wait_for(finished(submitted["id"], "FAILED"), what="the failure")
    job = service.job(submitted["id"])

    assert job["error"]["code"] == "INTERNAL"
    assert job["error"]["details"] == {"exit_code": 41}
    assert "exited with code 41" in job["error"]["message"]
    assert job["error"]["recoverable"] is True
    assert files_under(project / "tmp") == []


@pytest.mark.parametrize(
    ("parameters", "code", "affected", "details"),
    [
        ({"scenario": "missing_output"}, "INTERNAL", None, {"exception_type": "ValueError"}),
        ({"scenario": "unheard-of"}, "INVALID_INPUT", "parameters.scenario", {}),
        ({"scenario": "compute", "steps": "five"}, "INVALID_INPUT", "parameters.steps", {}),
    ],
)
def test_other_handler_failures_are_structured_too(
    service, project, parameters, code, affected, details
):
    submitted = service.submit("prj_jobs", parameters)
    job = service.wait_for_job(submitted["id"], ("FAILED", "SUCCEEDED"))

    assert job["state"] == "FAILED"
    assert job["error"]["code"] == code
    assert job["error"]["affected"] == (affected or f"job:{job['id']}")
    assert job["error"]["details"] == details
    assert job["artifact_ids"] == []
    assert files_under(project / "tmp") == []


def test_a_refused_commit_fails_the_job_and_keeps_no_artifact(service, project):
    before = files_under(project / "artifacts")
    generation = service.ok("GET", "/projects/prj_jobs")["generation"]

    submitted = service.submit(
        "prj_jobs", {"scenario": "compute", "seed": 31, "steps": 1, "refuse_commit": True}
    )
    job = service.wait_for_job(submitted["id"], ("FAILED", "SUCCEEDED"))

    assert job["state"] == "FAILED"
    assert job["error"]["code"] == "INVALID_STATE"
    assert job["error"]["affected"] == "report"
    assert job["artifact_ids"] == []
    # The whole commit is one manifest save: artifacts and objects, or nothing.
    assert files_under(project / "artifacts") == before
    assert service.ok("GET", "/projects/prj_jobs")["generation"] == generation
    assert files_under(project / "tmp") == []


# --------------------------------------------------------------------------------------
# Inputs are checked when the job is submitted
# --------------------------------------------------------------------------------------


def test_a_job_against_a_stale_or_missing_input_is_not_created(service, project, expect_error):
    jobs_before = service.ok("GET", "/projects/prj_jobs/jobs")["jobs"]
    current = service.ok("GET", "/projects/prj_jobs")["collection_revisions"]["targets"]

    stale = service.post(
        "/test/projects/prj_jobs/jobs",
        json={"parameters": {"scenario": "compute"}, "input_revisions": {"targets": current + 1}},
    )
    error = expect_error(stale, 409, "REVISION_CONFLICT", affected="targets")
    assert error["details"] == {"expected_revision": current + 1, "current_revision": current}

    missing = service.post(
        "/test/projects/prj_jobs/jobs",
        json={"parameters": {"scenario": "compute"}, "input_revisions": {"volume:vol_none": 1}},
    )
    expect_error(missing, 404, "NOT_FOUND", affected="volume:vol_none")

    unknown_project = service.post(
        "/test/projects/prj_none/jobs", json={"parameters": {"scenario": "compute"}}
    )
    expect_error(unknown_project, 404, "NOT_FOUND", affected="project:prj_none")
    assert service.ok("GET", "/projects/prj_jobs/jobs")["jobs"] == jobs_before


# --------------------------------------------------------------------------------------
# Queueing and the worker limit
# --------------------------------------------------------------------------------------


def test_no_more_jobs_run_at_once_than_the_limit_and_the_rest_wait_their_turn(
    service, project, stream
):
    parameters = {"scenario": "compute", "steps": 6, "step_s": 0.1}
    submitted = [
        service.submit("prj_jobs", {**parameters, "seed": 40 + index}) for index in range(5)
    ]
    ids = [job["id"] for job in submitted]

    for job_id in ids:
        stream.wait_for(finished(job_id, "SUCCEEDED"), what=f"job {job_id} to succeed")

    running = 0
    most = 0
    started_order = []
    for event in stream.events:
        if event.type != "job.state_changed" or event.job_id not in ids:
            continue
        if event.payload["to_state"] == "RUNNING":
            running += 1
            started_order.append(event.job_id)
        elif event.payload["from_state"] in ("RUNNING", "CANCEL_REQUESTED"):
            running -= 1
        most = max(most, running)
    # The service was started with two workers: two ran together, never three.
    assert most == 2
    assert started_order == ids
    waits = {
        event.job_id: event.payload["queue_wait_s"]
        for event in stream.of_type("job.started")
        if event.job_id in ids
    }
    assert waits[ids[4]] > waits[ids[0]]
    assert waits[ids[4]] > 0.5
    assert service.ok("GET", "/health")["jobs"] == {"running": 0, "queued": 0, "max_workers": 2}


def test_cancelling_a_queued_job_never_starts_it(service, project, stream):
    long = {"scenario": "compute", "steps": 400, "step_s": 0.1}
    first = service.submit("prj_jobs", {**long, "seed": 51})
    second = service.submit("prj_jobs", {**long, "seed": 52})
    for job in (first, second):
        stream.wait_for(
            lambda event, job_id=job["id"]: event.type == "job.started" and event.job_id == job_id,
            what="both workers to start",
        )
    queued = service.submit("prj_jobs", {"scenario": "compute", "seed": 53})
    assert queued["state"] == "QUEUED"
    assert service.ok("GET", "/health")["jobs"]["queued"] == 1

    cancelled = service.ok("POST", f"/jobs/{queued['id']}/cancel", status=202)

    # Cancelled at once, without ever having had a worker.
    assert cancelled["state"] == "CANCELLED"
    assert cancelled["started_utc"] is None
    assert cancelled["finished_utc"] is not None
    assert cancelled["cancel_requested_utc"] is not None
    for job in (first, second):
        assert service.ok("POST", f"/jobs/{job['id']}/cancel", status=202)["state"] in (
            "CANCEL_REQUESTED",
            "CANCELLED",
        )
        stream.wait_for(finished(job["id"], "CANCELLED"), what="the running jobs to stop")
    # With both workers free again, the cancelled job still does not start.
    follow_up = service.submit("prj_jobs", {"scenario": "compute", "seed": 54, "steps": 1})
    stream.wait_for(finished(follow_up["id"], "SUCCEEDED"), what="the follow-up job")
    history = service.ok("GET", f"/jobs/{queued['id']}/transitions")["transitions"]
    assert [(item["from_state"], item["to_state"]) for item in history] == [
        (None, "QUEUED"),
        ("QUEUED", "CANCELLED"),
    ]
    assert history[-1]["reason"] == "cancelled while queued; never started"
    assert not [event for event in stream.of_type("job.started") if event.job_id == queued["id"]]
    assert not (service.home / "logs" / "jobs" / f"{queued['id']}.log").exists()
    assert service.job(queued["id"])["state"] == "CANCELLED"
    # Repeating the request changes nothing.
    assert service.ok("POST", f"/jobs/{queued['id']}/cancel", status=202) == cancelled


# --------------------------------------------------------------------------------------
# Running a job again
# --------------------------------------------------------------------------------------


def test_a_finished_job_can_be_run_again_from_its_stored_inputs(
    service, project, stream, material, expect_error
):
    targets = service.ok("GET", "/projects/prj_jobs")["collection_revisions"]["targets"]
    parameters = {"scenario": "compute", "seed": 61, "steps": 2, "report_id": "report-rerun"}
    original = service.submit(
        "prj_jobs", parameters, input_revisions={"targets": targets}, trace_id="first-run"
    )
    stream.wait_for(finished(original["id"], "SUCCEEDED"), what="the original job")

    rerun = service.ok(
        "POST", f"/jobs/{original['id']}/rerun", status=202, headers={"X-Trace-Id": "second-run"}
    )

    assert rerun["id"] != original["id"]
    assert rerun["rerun_of_job_id"] == original["id"]
    assert rerun["parameters"] == parameters
    assert rerun["input_revisions"] == {"targets": targets}
    assert rerun["trace_id"] == "second-run"
    stream.wait_for(finished(rerun["id"], "SUCCEEDED"), what="the rerun")
    done = service.job(rerun["id"])
    assert done["output_ids"] == {"report": "report-rerun"}
    report = service.ok("GET", "/projects/prj_jobs")["manifest"]["reports"]["report-rerun"]
    assert report["job_id"] == rerun["id"]
    assert report["revision"] == 2
    # The original is left exactly as it finished.
    assert service.job(original["id"])["state"] == "SUCCEEDED"
    assert service.job(original["id"])["rerun_of_job_id"] is None

    # Once an input has been edited, an exact rerun is refused; the current inputs can be used.
    service.ok(
        "POST",
        "/projects/prj_jobs/targets",
        status=201,
        json=material.target_body("Second", (0.222, -0.23625, 0.0), target_id="T-second"),
    )
    refused = service.post(f"/jobs/{original['id']}/rerun")
    error = expect_error(refused, 409, "REVISION_CONFLICT", affected="targets")
    assert error["details"] == {"expected_revision": targets, "current_revision": targets + 1}
    updated = service.ok(
        "POST", f"/jobs/{original['id']}/rerun", status=202, json={"use_current_inputs": True}
    )
    assert updated["input_revisions"] == {"targets": targets + 1}
    # The summary is the job's last event, sent after the state change.
    summary = stream.wait_for(
        lambda event: event.type == "job.summary" and event.job_id == updated["id"],
        what="the summary of the rerun on current inputs",
    )
    assert summary.payload["summary"]["target_count"] == 2
    assert service.job(updated["id"])["state"] == "SUCCEEDED"


def test_failed_and_cancelled_jobs_can_be_run_again_but_unfinished_ones_cannot(
    service, project, stream, expect_error
):
    failed = service.submit("prj_jobs", {"scenario": "fail"})
    stream.wait_for(finished(failed["id"], "FAILED"), what="the failure")
    again = service.ok("POST", f"/jobs/{failed['id']}/rerun", status=202)
    stream.wait_for(finished(again["id"], "FAILED"), what="the rerun to fail the same way")
    assert service.job(again["id"])["error"]["code"] == "REGISTRATION_FAILED"
    assert service.job(again["id"])["rerun_of_job_id"] == failed["id"]

    running = service.submit("prj_jobs", {"scenario": "compute", "steps": 400, "step_s": 0.1})
    stream.wait_for(
        lambda event: event.type == "job.started" and event.job_id == running["id"],
        what="the long job to start",
    )
    refused = service.post(f"/jobs/{running['id']}/rerun")
    error = expect_error(refused, 409, "INVALID_STATE", affected=f"job:{running['id']}")
    assert error["details"] == {"state": "RUNNING"}
    service.ok("POST", f"/jobs/{running['id']}/cancel", status=202)
    stream.wait_for(finished(running["id"], "CANCELLED"), what="the cancellation")
    rerun = service.ok("POST", f"/jobs/{running['id']}/rerun", status=202)
    assert rerun["rerun_of_job_id"] == running["id"]
    service.ok("POST", f"/jobs/{rerun['id']}/cancel", status=202)
    service.wait_for_job(rerun["id"], ("CANCELLED",))


# --------------------------------------------------------------------------------------
# Listing
# --------------------------------------------------------------------------------------


def test_jobs_are_listed_newest_first_and_can_be_filtered_by_state(service, project):
    ok = service.submit("prj_jobs", {"scenario": "compute", "seed": 71, "steps": 1})
    bad = service.submit("prj_jobs", {"scenario": "fail"})
    for job in (ok, bad):
        service.wait_for_job(job["id"], ("SUCCEEDED", "FAILED"))

    listed = service.ok("GET", "/projects/prj_jobs/jobs", params={"limit": 1000})["jobs"]
    ids = [job["id"] for job in listed]
    assert ids.index(bad["id"]) < ids.index(ok["id"])
    assert [job["created_utc"] for job in listed] == sorted(
        (job["created_utc"] for job in listed), reverse=True
    )
    failed = service.ok("GET", "/projects/prj_jobs/jobs", params={"state": "FAILED"})["jobs"]
    assert bad["id"] in [job["id"] for job in failed]
    assert {job["state"] for job in failed} == {"FAILED"}
    both = service.ok(
        "GET", "/projects/prj_jobs/jobs", params=[("state", "FAILED"), ("state", "SUCCEEDED")]
    )["jobs"]
    assert {job["state"] for job in both} == {"FAILED", "SUCCEEDED"}
    assert len(service.ok("GET", "/projects/prj_jobs/jobs", params={"limit": 2})["jobs"]) == 2
    assert service.job(ok["id"]) in listed


# --------------------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------------------


def test_job_start_latency_is_measured(service, project, stream, measurements):
    """From the submit request reaching the engine to the handler starting in its process."""
    latencies = []
    spawns = []
    for index in range(12):
        job = service.submit("prj_jobs", {"scenario": "compute", "seed": 80 + index, "steps": 1})
        stream.wait_for(finished(job["id"], "SUCCEEDED"), what="the job")
        started = stream.of_type("job.started", job["id"])[0].payload
        latencies.append(started["start_latency_s"])
        spawns.append(started["spawn_s"])

    measurements["job_start_latency_s"] = {
        "samples": len(latencies),
        "median": round(statistics.median(latencies), 4),
        "min": round(min(latencies), 4),
        "max": round(max(latencies), 4),
        "what": "idle engine; submit accepted to handler entered, raw monotonic clock",
    }
    measurements["worker_spawn_s"] = {
        "samples": len(spawns),
        "median": round(statistics.median(spawns), 4),
        "max": round(max(spawns), 4),
    }
    assert all(0 < value < 10 for value in latencies)
