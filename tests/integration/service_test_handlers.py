"""Job handlers that exist only for the integration tests.

The service's job engine is exercised with real child processes doing real CPU work, but the
work itself is test material: iterated hashing with a known answer. These handlers are
registered by ``service_launcher.py`` and are never part of the installed service.

``run`` dispatches on ``parameters["scenario"]``:

``chatter``
    Sends many long messages, to fill the event stream with history.
``compute``
    CPU-bound hashing in steps, with progress after each step and a cancellation check
    between steps. Writes an in-progress file first and the finished outputs last.
``fail``
    Writes a partial file, then raises a structured error.
``crash``
    Raises an ordinary exception whose text must never reach an API response.
``die``
    Ends the worker process abruptly with exit code 41.
``missing_output``
    Returns a result that names a file it never wrote.
``stubborn``
    Writes a partial file and then computes forever without ever checking for
    cancellation; optionally ignores ``SIGTERM`` too and starts a child process.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
from collections.abc import Callable, Mapping

from mri_robot_core.clock import monotonic_ns, s_to_ns
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.project import ReportRecord, object_key
from mri_robot_service.jobs import CommitContext, JobContext, JobResult

PRIVATE_TEXT = "scan of patient folder /home/someone/private/scan.nii"


def chained_digest(seed: int, rounds: int) -> str:
    """The reference answer of the hashing work: ``rounds`` chained SHA-256 rounds."""
    value = f"cortexnav-test-{seed}".encode()
    for _ in range(rounds):
        value = hashlib.sha256(value).digest()
    return value.hex()


def payload_bytes(seed: int, size: int) -> bytes:
    """Deterministic content of the binary output, ``size`` bytes long."""
    block = hashlib.sha256(f"payload-{seed}".encode()).digest()
    return (block * (size // len(block) + 1))[:size]


def _burn_until(deadline_ns: int) -> None:
    """Keep one CPU core busy until the raw monotonic clock reaches ``deadline_ns``."""
    value = b"burn"
    while monotonic_ns() < deadline_ns:
        for _ in range(2000):
            value = hashlib.sha256(value).digest()


def _number(parameters: Mapping[str, object], key: str, default: float) -> float:
    value = parameters.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CortexNavError(
            ErrorCode.INVALID_INPUT, f"The parameter {key} must be a number.", f"parameters.{key}"
        )
    return float(value)


def _compute(context: JobContext) -> JobResult:
    parameters = context.parameters
    seed = int(_number(parameters, "seed", 1))
    steps = int(_number(parameters, "steps", 4))
    rounds_per_step = int(_number(parameters, "rounds_per_step", 20000))
    step_s = _number(parameters, "step_s", 0.05)
    size = int(_number(parameters, "payload_bytes", 4096))

    in_progress = context.temp_dir / "payload.bin.part"
    in_progress.write_bytes(payload_bytes(seed, size)[: size // 2])
    context.report_progress(0.0, "started")

    value = f"cortexnav-test-{seed}".encode()
    for step in range(steps):
        context.raise_if_cancelled()
        deadline_ns = monotonic_ns() + s_to_ns(step_s)
        for _ in range(rounds_per_step):
            value = hashlib.sha256(value).digest()
        _burn_until(deadline_ns)
        context.report_progress((step + 1) / steps, f"step {step + 1} of {steps}")
    context.raise_if_cancelled()

    in_progress.unlink()
    (context.temp_dir / "payload.bin").write_bytes(payload_bytes(seed, size))
    manifest = context.project.manifest
    answer = {
        "seed": seed,
        "rounds": steps * rounds_per_step,
        "digest": value.hex(),
        "inputs": dict(context.inputs),
        "target_ids": sorted(manifest.targets),
    }
    (context.temp_dir / "answer.json").write_text(json.dumps(answer, sort_keys=True))
    context.log(f"finished {steps} steps")
    return JobResult(
        files=(
            context.output_file(
                "answer", "answer.json", media_type="application/json", extension="json"
            ),
            context.output_file(
                "payload", "payload.bin", media_type="application/octet-stream", extension="bin"
            ),
        ),
        data={
            "report_id": parameters.get("report_id"),
            "refuse_commit": bool(parameters.get("refuse_commit", False)),
        },
        summary={"digest": value.hex(), "steps": steps, "target_count": len(manifest.targets)},
    )


def _fail(context: JobContext) -> JobResult:
    (context.temp_dir / "partial.bin").write_bytes(b"half of a result")
    context.report_progress(0.5, "about to fail")
    raise CortexNavError(
        ErrorCode.REGISTRATION_FAILED,
        "The optimiser diverged at level 2 of 3.",
        "image_registration",
        details={"level": 2, "metric": -0.125},
    )


def _crash(context: JobContext) -> JobResult:
    (context.temp_dir / "partial.bin").write_bytes(b"half of a result")
    raise RuntimeError(PRIVATE_TEXT)


def _die(context: JobContext) -> JobResult:
    (context.temp_dir / "partial.bin").write_bytes(b"half of a result")
    sys.stdout.flush()
    os._exit(41)


def _missing_output(context: JobContext) -> JobResult:
    return JobResult(
        files=(
            context.output_file(
                "answer", "never-written.json", media_type="application/json", extension="json"
            ),
        )
    )


def _stubborn(context: JobContext) -> JobResult:
    parameters = context.parameters
    if parameters.get("ignore_sigterm"):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    (context.temp_dir / "partial.bin").write_bytes(b"half of a result")
    if parameters.get("spawn_child"):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        context.log(f"child pid {child.pid}")
    context.report_progress(0.1, "computing without checking for cancellation")
    _burn_until(monotonic_ns() + s_to_ns(600.0))
    return JobResult()


def _chatter(context: JobContext) -> JobResult:
    count = int(_number(context.parameters, "messages", 100))
    length = int(_number(context.parameters, "length", 1900))
    for index in range(count):
        context.log(f"{index:06d} " + "m" * length)
    return JobResult(summary={"messages": count})


_SCENARIOS: Mapping[str, Callable[[JobContext], JobResult]] = {
    "chatter": _chatter,
    "compute": _compute,
    "fail": _fail,
    "crash": _crash,
    "die": _die,
    "missing_output": _missing_output,
    "stubborn": _stubborn,
}


def run(context: JobContext) -> JobResult:
    """Run the scenario named in the job's parameters."""
    scenario = str(context.parameters.get("scenario"))
    if scenario not in _SCENARIOS:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The test handler knows no scenario {scenario!r}.",
            "parameters.scenario",
        )
    return _SCENARIOS[scenario](context)


def commit(context: CommitContext) -> dict[str, str]:
    """Store a report record that points at the job's artifacts, when the job asks for one."""
    if context.data.get("refuse_commit"):
        raise CortexNavError(
            ErrorCode.INVALID_STATE,
            "The test committer was asked to refuse this result.",
            "report",
        )
    report_id = context.data.get("report_id")
    if not isinstance(report_id, str):
        return {}
    editor = context.editor
    record = ReportRecord(
        id=report_id,
        title="Hashing run",
        kind="test",
        artifact_ids={role: ref.id for role, ref in context.artifacts.items()},
        input_revisions=dict(context.job.input_revisions),
        parameters=dict(context.job.parameters),
        summary=dict(context.summary),
        job_id=context.job.id,
        created_utc=editor.now_utc,
    )
    stored = editor.put(
        record, expected_revision=editor.revision_of(object_key("report", report_id))
    )
    return {"report": stored.id}
