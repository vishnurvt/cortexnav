"""An evidence directory: the result tables and the documents that describe a run.

:func:`load_evidence` reads whatever a directory holds and never fails on a missing file: a
table that is absent stays ``None``, which the gates and the report show as not measured. A
file that is present but unreadable is listed in ``problems`` with the reason, and is
treated as absent, so a damaged file cannot contribute numbers.

Besides the tables (:mod:`mri_robot_core.reporting.tables`) a directory may hold:

``environment_manifest.json``
    The machine and software, from :mod:`mri_robot_core.reporting.environment`.
``run_manifest.json``
    Which benchmark suites wrote the tables, when, in which mode, with which command and
    from which fixture manifest (:class:`RunManifest`).
``failure_scenarios.json``
    Expected and observed behaviour of injected failures run through the whole stack
    (:class:`FailureScenario`), written by the full-stack runs.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import Field, JsonValue, ValidationError

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import CoreModel
from mri_robot_core.reporting.environment import ENVIRONMENT_FILE, read_environment_manifest
from mri_robot_core.reporting.gates import ResultTables
from mri_robot_core.reporting.tables import (
    FULL_STACK_FILE,
    GUARD_FILE,
    NUMERICAL_FILE,
    PERFORMANCE_FILE,
    REGISTRATION_FILE,
    ROBOT_FILE,
    TABLE_FILES,
    TRACKING_FILE,
    VALIDITY_FILE,
    read_rows,
)

__all__ = [
    "FAILURE_SCENARIOS_FILE",
    "FAILURE_SCENARIOS_SCHEMA",
    "RUN_MANIFEST_FILE",
    "RUN_MANIFEST_SCHEMA",
    "Evidence",
    "FailureScenario",
    "FailureVariant",
    "RunManifest",
    "SuiteRun",
    "load_evidence",
    "read_failure_scenarios",
    "read_run_manifest",
    "write_failure_scenarios",
    "write_run_manifest",
]

RUN_MANIFEST_FILE: Final = "run_manifest.json"
RUN_MANIFEST_SCHEMA: Final = "cortexnav.benchmark_run"
FAILURE_SCENARIOS_FILE: Final = "failure_scenarios.json"
FAILURE_SCENARIOS_SCHEMA: Final = "cortexnav.failure_scenarios"

_TABLE_FIELDS: Final[Mapping[str, str]] = {
    REGISTRATION_FILE: "registration",
    TRACKING_FILE: "tracking",
    ROBOT_FILE: "robot",
    NUMERICAL_FILE: "numerical",
    GUARD_FILE: "guards",
    VALIDITY_FILE: "validity",
    PERFORMANCE_FILE: "performance",
    FULL_STACK_FILE: "full_stack",
}


class SuiteRun(CoreModel):
    """One benchmark suite as it was last run into an evidence directory.

    ``mode`` is ``quick`` or ``full``. ``command`` is the command line that ran it.
    ``commit`` and ``dirty`` describe the source tree at that time and are empty when Git
    could not say. ``cases`` counts what the suite ran, by kind. ``files`` are the tables it
    wrote. ``notes`` are plain statements about the run, such as the warm-up policy.

    ``blocked`` is empty for a suite that ran. Otherwise it says why the suite did not run;
    the suite then has no rows and its gates are not measured.
    """

    suite: str
    mode: str
    command: str
    started_utc: str
    finished_utc: str
    duration_s: float
    commit: str | None = None
    dirty: bool | None = None
    cases: dict[str, int] = Field(default_factory=dict)
    files: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    blocked: str = ""


class RunManifest(CoreModel):
    """``run_manifest.json``: the fixture manifest and the suites behind the tables.

    ``fixture_manifest`` is the content of the frozen benchmark manifest that declared the
    cases and seeds, with its identifier and the SHA-256 of the file. ``fixture_summary``
    states the same in a few labelled lines for the head of a report, for example
    ``"Point registration seeds": "20 seeds, 1101 to 1120"``.
    """

    format: Literal["cortexnav.benchmark_run"] = RUN_MANIFEST_SCHEMA
    schema_version: Literal[1] = 1
    fixture_manifest_id: str
    fixture_manifest_sha256: str
    fixture_manifest: dict[str, JsonValue]
    fixture_summary: dict[str, str] = Field(default_factory=dict)
    suites: dict[str, SuiteRun] = Field(default_factory=dict)


class FailureVariant(CoreModel):
    """One way in which the failure of a scenario was injected, and what was seen.

    ``injected`` says what was done to the running system. ``preserved`` is whether the
    results that had to survive did, and ``preserved_check`` how that was found out.
    ``completed_without_acknowledgement`` is true when anything was shown as completed that
    the worker or the robot bridge had not confirmed. ``evidence`` holds the codes, messages
    and identifiers behind the observation. ``attempts`` counts how often the variant was
    tried; more than one means that earlier attempts ended for old tracking data.
    """

    id: str
    injected: str
    expected: str
    observed: str
    preserved: bool
    preserved_check: str
    completed_without_acknowledgement: bool
    passed: bool
    attempts: int = 1
    duration_s: float | None = None
    evidence: dict[str, JsonValue] = Field(default_factory=dict)


class FailureScenario(CoreModel):
    """One injected failure run through the whole stack: what was expected and what happened.

    A scenario that covers several ways to cause the same failure lists each in
    ``variants``; it passes only when all of them do, and ``expected`` and ``observed`` then
    sum them up. ``recoverable_preserved`` and ``completed_without_acknowledgement`` are
    empty when they were not checked.
    """

    id: str
    title: str
    expected: str
    observed: str
    passed: bool
    detail: str = ""
    injected: str = ""
    recoverable_preserved: bool | None = None
    completed_without_acknowledgement: bool | None = None
    variants: tuple[FailureVariant, ...] = ()


@dataclass(frozen=True)
class Evidence:
    """Everything read from an evidence directory.

    ``problems`` maps a file name to the reason it could not be used. ``files`` lists the
    evidence files that were read successfully.
    """

    tables: ResultTables = field(default_factory=ResultTables)
    environment: Mapping[str, Any] | None = None
    run: RunManifest | None = None
    failure_scenarios: Sequence[FailureScenario] | None = None
    problems: Mapping[str, str] = field(default_factory=dict)
    files: tuple[str, ...] = ()

    def blocked_suites(self) -> dict[str, str]:
        """The suites that did not run, each with the reason, from the run manifest."""
        suites = {} if self.run is None else self.run.suites
        return {name: item.blocked for name, item in suites.items() if item.blocked}


def _write_json(path: Path, document: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.partial-{os.getpid()}")
    partial.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)
    return path


def _read_json(path: Path, what: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CortexNavError(
            ErrorCode.ARTIFACT_MISSING,
            f"The {what} {path.name} does not exist.",
            f"file:{path.name}",
        ) from None
    except (OSError, ValueError) as exc:
        raise _unreadable(path, what, type(exc).__name__) from exc


def _unreadable(path: Path, what: str, problem: str) -> CortexNavError:
    return CortexNavError(
        ErrorCode.ARTIFACT_CORRUPTED,
        f"The {what} {path.name} cannot be read: {problem}.",
        f"file:{path.name}",
    )


def write_run_manifest(path: str | Path, manifest: RunManifest) -> Path:
    """Write ``run_manifest.json``, replacing the file in one step."""
    return _write_json(Path(path), manifest.model_dump(mode="json"))


def read_run_manifest(path: str | Path) -> RunManifest:
    """Read ``run_manifest.json``; raises ``ARTIFACT_MISSING`` or ``ARTIFACT_CORRUPTED``."""
    source = Path(path)
    document = _read_json(source, "run manifest")
    try:
        return RunManifest.model_validate(document)
    except ValidationError as exc:
        raise _unreadable(source, "run manifest", exc.errors()[0]["msg"]) from exc


def write_failure_scenarios(path: str | Path, scenarios: Sequence[FailureScenario]) -> Path:
    """Write ``failure_scenarios.json``, replacing the file in one step."""
    return _write_json(
        Path(path),
        {
            "schema": FAILURE_SCENARIOS_SCHEMA,
            "schema_version": 1,
            "scenarios": [scenario.model_dump(mode="json") for scenario in scenarios],
        },
    )


def read_failure_scenarios(path: str | Path) -> list[FailureScenario]:
    """Read ``failure_scenarios.json``; raises ``ARTIFACT_MISSING`` or ``ARTIFACT_CORRUPTED``."""
    source = Path(path)
    document = _read_json(source, "failure scenario file")
    if not isinstance(document, dict) or document.get("schema") != FAILURE_SCENARIOS_SCHEMA:
        raise _unreadable(
            source, "failure scenario file", f"it is not a {FAILURE_SCENARIOS_SCHEMA} document"
        )
    try:
        return [FailureScenario.model_validate(item) for item in document["scenarios"]]
    except (KeyError, TypeError, ValidationError) as exc:
        raise _unreadable(source, "failure scenario file", type(exc).__name__) from exc


def load_evidence(directory: str | Path) -> Evidence:
    """Read every evidence file found in ``directory``.

    Missing files are not an error. Unreadable ones are reported in ``problems`` and left
    out. Raises ``CortexNavError(NOT_FOUND)`` only when ``directory`` is not a directory.
    """
    root = Path(directory)
    if not root.is_dir():
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"The evidence directory {root.name} does not exist.",
            "evidence_directory",
            action="Run the benchmarks first, or pass the directory they wrote to.",
        )
    problems: dict[str, str] = {}
    files: list[str] = []
    tables: dict[str, Any] = {}
    for name, model in TABLE_FILES.items():
        if not (root / name).is_file():
            continue
        try:
            tables[_TABLE_FIELDS[name]] = read_rows(root / name, model)
            files.append(name)
        except CortexNavError as exc:
            problems[name] = exc.message
    environment: Mapping[str, Any] | None = None
    run: RunManifest | None = None
    scenarios: list[FailureScenario] | None = None
    if (root / ENVIRONMENT_FILE).is_file():
        try:
            environment = read_environment_manifest(root / ENVIRONMENT_FILE)
            files.append(ENVIRONMENT_FILE)
        except CortexNavError as exc:
            problems[ENVIRONMENT_FILE] = exc.message
    if (root / RUN_MANIFEST_FILE).is_file():
        try:
            run = read_run_manifest(root / RUN_MANIFEST_FILE)
            files.append(RUN_MANIFEST_FILE)
        except CortexNavError as exc:
            problems[RUN_MANIFEST_FILE] = exc.message
    if (root / FAILURE_SCENARIOS_FILE).is_file():
        try:
            scenarios = read_failure_scenarios(root / FAILURE_SCENARIOS_FILE)
            files.append(FAILURE_SCENARIOS_FILE)
        except CortexNavError as exc:
            problems[FAILURE_SCENARIOS_FILE] = exc.message
    return Evidence(
        tables=ResultTables(**tables),
        environment=environment,
        run=run,
        failure_scenarios=scenarios,
        problems=problems,
        files=tuple(files),
    )
