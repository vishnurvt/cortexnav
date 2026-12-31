"""What the demonstration records: typed step results, the summary and their comparison.

Every number carries its unit and says whether another run with the same manifest must
give the same value: ``repeat_tolerance`` is the largest allowed difference, and ``null``
marks a value that belongs to one run only, such as a duration. Facts are words and yes/no
answers that must be equal in every run; references are identifiers and wordings of one
run and are never compared.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable
from enum import Enum
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from mri_robot_cli.demo.manifest import Repeat, RepeatTolerances
from mri_robot_core.clock import monotonic_ns, ns_to_s, utc_now_iso
from mri_robot_core.errors import CortexNavError, ErrorCode

__all__ = [
    "SUMMARY_FILE",
    "Check",
    "DemoSummary",
    "Number",
    "PathScrubber",
    "ProcessRecord",
    "ProjectRecord",
    "StepRecorder",
    "StepResult",
    "StepStatus",
    "compare_summaries",
    "write_json",
]

SUMMARY_FILE: Final = "demo_summary.json"


class StepStatus(str, Enum):
    """How a step, or the whole run, ended.

    ``SKIPPED`` is a step that does not apply on this machine, with the reason in its
    message; ``NOT_RUN`` one that an earlier failure left out. ``BLOCKED`` means that a
    prerequisite is missing and ``INTERRUPTED`` that the run was asked to stop.
    """

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    BLOCKED = "blocked"
    INTERRUPTED = "interrupted"
    SKIPPED = "skipped"
    NOT_RUN = "not_run"


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class Number(_Record):
    """One measured or computed value with its unit (``m``, ``rad``, ``s``, ``count``...)."""

    value: float | int
    unit: str
    repeat_tolerance: float | None


class Check(_Record):
    """One condition that was tested on a real response, and how it came out."""

    name: str
    passed: bool
    detail: str


class StepResult(_Record):
    """One step of the run.

    Times are UTC for display; ``duration_s`` is measured on the raw monotonic clock.
    ``error`` is the structured error a failed step ended with.
    """

    id: str
    title: str
    status: StepStatus
    message: str = ""
    started_utc: str | None = None
    finished_utc: str | None = None
    duration_s: float | None = None
    numbers: dict[str, Number] = Field(default_factory=dict)
    facts: dict[str, JsonValue] = Field(default_factory=dict)
    references: dict[str, JsonValue] = Field(default_factory=dict)
    checks: list[Check] = Field(default_factory=list)
    error: dict[str, JsonValue] | None = None


class ProcessRecord(_Record):
    """A process the run used: whether the run started it and whether it was stopped."""

    name: Literal["service", "robot_stack", "slicer"]
    started_by_demo: bool
    pid: int | None
    port: int | None
    ros_domain_id: int | None = None
    display: str | None = None
    stopped: bool = Field(description="True when the demo stopped it and saw it gone.")
    note: str = ""


class ProjectRecord(_Record):
    """The project the run made, where all of it is, and the exported manifest."""

    id: str
    location: str = Field(description="Where the full project is, relative to CORTEXNAV_HOME.")
    manifest_file: str | None = Field(
        description="The exported manifest, relative to the output directory."
    )
    manifest_sha256: str | None = Field(
        description="SHA-256 of the project's own manifest.json, before paths were shortened."
    )
    shortened_paths: list[str] = Field(
        default_factory=list,
        description="Members of the exported manifest in which the start of an absolute path "
        "was replaced; everything else equals the project's own manifest.",
    )


class DemoSummary(_Record):
    """The document written as ``demo_summary.json``."""

    schema_name: Literal["cortexnav.demo_summary"] = Field(
        default="cortexnav.demo_summary", alias="schema"
    )
    schema_version: Literal[1] = 1
    statement: str
    form: Literal["headless", "interactive"]
    status: StepStatus
    failed_step: str | None
    message: str
    started_utc: str
    finished_utc: str
    duration_s: float
    demo_manifest: dict[str, JsonValue]
    seeds: dict[str, int]
    input_sha256: dict[str, str]
    versions: dict[str, JsonValue]
    ports: dict[str, int]
    processes: list[ProcessRecord]
    project: ProjectRecord | None
    files: dict[str, str | None] = Field(
        description="Files of this run beside the summary; null for one that was not made."
    )
    steps: list[StepResult]
    cleanup_problems: list[str]

    def step(self, step_id: str) -> StepResult:
        """The result of one step; ``KeyError`` when the run has no such step."""
        for step in self.steps:
            if step.id == step_id:
                return step
        raise KeyError(step_id)

    def to_json(self) -> dict[str, Any]:
        """The document as JSON-ready data."""
        return self.model_dump(mode="json", by_alias=True)


# --------------------------------------------------------------------------------------
# Recording a step
# --------------------------------------------------------------------------------------


class StepRecorder:
    """Collects what one step measured and checked.

    A check that does not hold is recorded and ends the step at once with a structured
    error, so nothing after it can report a success.
    """

    def __init__(self, step_id: str, title: str, tolerances: RepeatTolerances) -> None:
        self._result = StepResult(
            id=step_id, title=title, status=StepStatus.NOT_RUN, started_utc=utc_now_iso()
        )
        self._tolerances = tolerances
        self._started_ns = monotonic_ns()

    def number(self, name: str, value: float, unit: str, repeat: Repeat | None = None) -> float:
        """Record a finite value. ``repeat`` names its repeat tolerance, ``None`` for a value
        that belongs to this run only."""
        if not math.isfinite(value):
            raise CortexNavError(
                ErrorCode.NON_FINITE_VALUE,
                f"The value {name} of step {self._result.id} is not finite.",
                f"demo:{self._result.id}.{name}",
            )
        tolerance = None if repeat is None else self._tolerances.value(repeat)
        self._result.numbers[name] = Number(value=value, unit=unit, repeat_tolerance=tolerance)
        return value

    def fact(self, name: str, value: JsonValue) -> None:
        """Record something every run must give the same."""
        self._result.facts[name] = value

    def reference(self, name: str, value: JsonValue) -> None:
        """Record an identifier or a wording of this run."""
        self._result.references[name] = value

    def require(
        self,
        name: str,
        passed: bool,
        detail: str,
        *,
        code: ErrorCode = ErrorCode.INVALID_STATE,
        action: str | None = None,
    ) -> None:
        """Record a check; one that does not hold raises ``CortexNavError(code)``."""
        self._result.checks.append(Check(name=name, passed=passed, detail=detail))
        if not passed:
            raise CortexNavError(
                code,
                f"The check '{name}' does not hold: {detail}.",
                f"demo:{self._result.id}",
                recoverable=False,
                action=action
                or "Read the step's numbers in the summary and the service log, then run the "
                "demonstration again.",
            )

    def at_most(
        self, name: str, value: float, limit: float, unit: str, repeat: Repeat | None = None
    ) -> float:
        """Record a value together with the check that it is not above ``limit``."""
        self.number(name, value, unit, repeat)
        self.require(name, value <= limit, f"{value:.3g} {unit}, limit {limit:.3g} {unit}")
        return value

    @property
    def result(self) -> StepResult:
        """What has been recorded so far."""
        return self._result

    def finish(
        self, status: StepStatus, message: str, error: CortexNavError | None = None
    ) -> StepResult:
        """Close the step and return its result."""
        self._result.status = status
        self._result.message = message
        self._result.finished_utc = utc_now_iso()
        self._result.duration_s = ns_to_s(monotonic_ns() - self._started_ns)
        self._result.error = None if error is None else error.to_dict()
        return self._result


# --------------------------------------------------------------------------------------
# Files that may be shared
# --------------------------------------------------------------------------------------


class PathScrubber:
    """Replaces the start of absolute paths, so that a document names no user or machine.

    The longest matching folder wins: a project inside the home directory is written as
    ``$CORTEXNAV_HOME/projects/...`` and not as ``~/...``.
    """

    def __init__(self, folders: Iterable[tuple[str, Path]]) -> None:
        """``folders`` pairs each replacement text with a folder it stands for."""
        pairs: dict[str, str] = {}
        for name, folder in folders:
            for spelling in (folder.absolute(), folder.resolve()):
                text = str(spelling)
                if text != spelling.anchor:
                    pairs.setdefault(text, name)
        self._pairs = sorted(pairs.items(), key=lambda pair: len(pair[0]), reverse=True)

    def text(self, value: str) -> str:
        """``value`` with every known folder replaced."""
        for folder, name in self._pairs:
            value = value.replace(folder, name)
        return value

    def document(self, value: Any) -> tuple[Any, list[str]]:
        """A copy of JSON data with paths replaced, and the members that were changed."""
        changed: list[str] = []

        def walk(item: Any, where: str) -> Any:
            if isinstance(item, str):
                replaced = self.text(item)
                if replaced != item:
                    changed.append(where)
                return replaced
            if isinstance(item, dict):
                return {
                    self.text(key): walk(entry, f"{where}/{key}") for key, entry in item.items()
                }
            if isinstance(item, list):
                return [walk(entry, f"{where}/{index}") for index, entry in enumerate(item)]
            return item

        return walk(value, ""), changed


def write_json(path: Path, document: Any) -> None:
    """Write JSON in one step, so that a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    try:
        partial.write_text(
            json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
        )
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


# --------------------------------------------------------------------------------------
# Comparing two runs
# --------------------------------------------------------------------------------------


def compare_summaries(first: DemoSummary, second: DemoSummary) -> list[str]:
    """Every difference between two runs that the manifest's tolerances do not allow.

    Compared are the overall status, the seeds, the steps with their status, the checks
    that were made, the facts, and each number that has a repeat tolerance. An empty list
    means that the runs agree.
    """
    found: list[str] = []
    if first.status is not second.status:
        found.append(f"status: {first.status.value} and {second.status.value}")
    if first.seeds != second.seeds:
        found.append("seeds differ")
    if [step.id for step in first.steps] != [step.id for step in second.steps]:
        return [*found, "the runs do not have the same steps"]
    for one, other in zip(first.steps, second.steps, strict=True):
        found += [f"{one.id}: {difference}" for difference in _step_differences(one, other)]
    return found


def _step_differences(one: StepResult, other: StepResult) -> list[str]:
    found: list[str] = []
    if one.status is not other.status:
        found.append(f"status {one.status.value} and {other.status.value}")
    if [(c.name, c.passed) for c in one.checks] != [(c.name, c.passed) for c in other.checks]:
        found.append("the checks differ")
    if one.facts != other.facts:
        names = sorted(
            name
            for name in {*one.facts, *other.facts}
            if one.facts.get(name) != other.facts.get(name)
        )
        found.append(f"facts differ: {', '.join(names)}")
    if set(one.numbers) != set(other.numbers):
        found.append("the numbers differ in name")
    for name in sorted(set(one.numbers) & set(other.numbers)):
        a, b = one.numbers[name], other.numbers[name]
        if a.repeat_tolerance is None and b.repeat_tolerance is None:
            continue
        if a.unit != b.unit or a.repeat_tolerance != b.repeat_tolerance:
            found.append(f"{name}: unit or tolerance differs")
        elif abs(a.value - b.value) > (a.repeat_tolerance or 0.0):
            found.append(
                f"{name}: {a.value:.6g} and {b.value:.6g} {a.unit}, "
                f"tolerance {a.repeat_tolerance:.3g}"
            )
    return found
