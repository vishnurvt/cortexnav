"""What a suite is given and what it returns."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.manifest import BenchmarkManifest, Mode
from mri_robot_core.reporting import FailureScenario

__all__ = ["SuiteBlockedError", "SuiteContext", "SuiteOutput"]


class SuiteBlockedError(Exception):
    """A suite cannot run here because something it needs is missing. The text says what.

    The suite then has no rows and its gates read as not measured, with this reason.
    """


@dataclass(frozen=True)
class SuiteContext:
    """What a suite is given.

    ``work_dir`` is a scratch directory for rendered fixtures, outside the repository. A
    suite keeps to a subdirectory named after itself, apart from fixtures that several
    suites share. ``evidence_dir`` is the directory the run writes to; only the suite that
    takes over the record of a run made elsewhere reads from it. ``log`` prints one progress
    line.
    """

    manifest: BenchmarkManifest
    mode: Mode
    work_dir: Path
    log: Callable[[str], None] = print
    evidence_dir: Path | None = None

    @property
    def quick(self) -> bool:
        """True in quick mode."""
        return self.mode == "quick"


@dataclass(frozen=True)
class SuiteOutput:
    """What a suite returns: rows by table file, case counts by kind, and notes.

    ``scenarios`` are injected failures for ``failure_scenarios.json``. ``unmet`` names what
    did not end as declared although no gate covers it; the run then does not pass.
    """

    tables: Mapping[str, list[Any]]
    cases: Mapping[str, int]
    notes: tuple[str, ...] = ()
    scenarios: tuple[FailureScenario, ...] = ()
    unmet: tuple[str, ...] = ()
