"""How a failure scenario is declared, run and judged.

A variant states its expected outcome as the text that the observation is written in, so
the comparison is equality and nothing is left to interpretation afterwards. Besides the
outcome, two things are checked for every variant in the same way:

* what the project held before the injection is still there and unchanged, and every stored
  file still has its recorded hash;
* nothing reads as completed that the worker or the robot bridge did not confirm.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import JsonValue

from benchmarks.context import SuiteContext
from benchmarks.live.bench import LiveBench
from benchmarks.live.checks import damaged_files, lost_objects, stored_objects, unacknowledged
from benchmarks.live.project import (
    LiveProject,
)
from benchmarks.manifest import FailureInjection, Reach
from mri_robot_core.clock import monotonic_ns, ns_to_s
from mri_robot_core.errors import CortexNavError
from mri_robot_core.reporting import FailureScenario, FailureVariant

__all__ = ["Scenario", "Seen", "Stage", "Variant", "error_evidence", "judge"]


@dataclass(frozen=True)
class Seen:
    """What a variant led to.

    ``observed`` is in the wording of the declared expectation. ``changing`` names stored
    objects, by the start of their name, that the scenario changes on purpose. ``evidence``
    holds codes, messages and ids. ``attempts`` counts the tries when earlier ones ended for
    old tracking data.
    """

    observed: str
    evidence: dict[str, JsonValue] = field(default_factory=dict)
    changing: tuple[str, ...] = ()
    attempts: int = 1


@dataclass(frozen=True)
class Variant:
    """One declared injection. ``inject`` does it and returns what was seen."""

    id: str
    injected: str
    expected: str
    inject: Callable[[Stage, LiveProject], Seen]
    robot: bool = False
    """True when the project needs targets, a setup and running tracking first."""


@dataclass(frozen=True)
class Scenario:
    """One of the fifteen scenarios."""

    id: str
    title: str
    variants: tuple[Variant, ...]


@dataclass(frozen=True)
class Stage:
    """The processes, the data and the declared sizes the scenarios work with."""

    bench: LiveBench
    dataset: Path
    context: SuiteContext

    @property
    def sizes(self) -> FailureInjection:
        """How large the injected errors are."""
        return self.context.manifest.failure_scenarios

    @property
    def reach(self) -> Reach:
        """The target the motions go to."""
        return self.context.manifest.reach(self.sizes.motion_target)

    def folder(self, name: str) -> Path:
        """A new folder the service may read, for altered copies of the input."""
        path = self.bench.data / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def project(self, name: str, *, robot: bool) -> LiveProject:
        """A project with an image and a valid registration, and a tracked phantom if asked."""
        project = LiveProject.create(self.bench, self.dataset, name)
        if robot:
            project.setup()
            project.add_target(self.reach.target_id)
            project.start_tracking(self.reach.phantom)
        return project


def error_evidence(error: CortexNavError | Mapping[str, Any] | None) -> dict[str, JsonValue]:
    """The structured error as evidence: code, message, affected object and advice."""
    if error is None:
        return {}
    document = error.to_dict() if isinstance(error, CortexNavError) else dict(error)
    return {
        name: document[name] for name in ("code", "message", "affected", "recoverable", "action")
    }


def _preserved(
    project: LiveProject, before: Mapping[str, Any], changing: tuple[str, ...]
) -> tuple[bool, str]:
    """Whether everything stored before is still there, and how that was found out."""
    lost = lost_objects(project, before, changing=changing)
    damaged = damaged_files(project)
    kept = [name for name in before if not name.startswith(changing)] if changing else before
    text = (
        f"{len(kept)} objects stored before the injection were read again through the service "
        "and compared, apart from marks that a result is out of date; the SHA-256 of every "
        "stored file was recomputed"
    )
    if changing:
        text += f". Changed on purpose: {', '.join(changing)}"
    if lost:
        text += f". Lost or changed: {', '.join(lost)}"
    if damaged:
        text += f". Damaged: {', '.join(damaged)}"
    return not lost and not damaged, text + "."


def _not_run(variant: Variant, error: CortexNavError, duration_s: float) -> FailureVariant:
    """A variant that did not come to its end. It fails, with the reason."""
    return FailureVariant(
        id=variant.id,
        injected=variant.injected,
        expected=variant.expected,
        observed=f"The scenario did not come to its end: {error.message}",
        preserved=False,
        preserved_check="Not checked, because the scenario did not come to its end.",
        completed_without_acknowledgement=False,
        passed=False,
        duration_s=duration_s,
        evidence=error_evidence(error),
    )


def judge(stage: Stage, variant: Variant) -> FailureVariant:
    """Inject one variant into a project of its own and compare the outcome."""
    began = monotonic_ns()
    try:
        stage.bench.heal()
        project = stage.project(variant.id, robot=variant.robot)
        before = stored_objects(project)
        seen = variant.inject(stage, project)
        preserved, check = _preserved(project, before, seen.changing)
        claimed = unacknowledged(project, stage.bench.finished_plans())
        project.close()
    except CortexNavError as error:
        return _not_run(variant, error, ns_to_s(monotonic_ns() - began))
    evidence = dict(seen.evidence) | {"project": project.id}
    if claimed:
        evidence["completed_without_acknowledgement"] = list(claimed)
    return FailureVariant(
        id=variant.id,
        injected=variant.injected,
        expected=variant.expected,
        observed=seen.observed,
        preserved=preserved,
        preserved_check=check,
        completed_without_acknowledgement=bool(claimed),
        passed=seen.observed == variant.expected and preserved and not claimed,
        attempts=seen.attempts,
        duration_s=ns_to_s(monotonic_ns() - began),
        evidence=evidence,
    )


def summarise(scenario: Scenario, variants: list[FailureVariant]) -> FailureScenario:
    """The scenario from its variants; it passes only when every one of them does."""
    failed = [variant.id for variant in variants if not variant.passed]
    one = len(variants) == 1
    return FailureScenario(
        id=scenario.id,
        title=scenario.title,
        injected=" ".join(variant.injected for variant in variants),
        expected=variants[0].expected
        if one
        else "; ".join(f"{variant.id}: {variant.expected}" for variant in variants),
        observed=variants[0].observed
        if one
        else "; ".join(f"{variant.id}: {variant.observed}" for variant in variants),
        passed=not failed,
        detail=f"Failed: {', '.join(failed)}." if failed else "",
        recoverable_preserved=all(variant.preserved for variant in variants),
        completed_without_acknowledgement=any(
            variant.completed_without_acknowledgement for variant in variants
        ),
        variants=tuple(variants),
    )
