"""What a suite is given and what it returns."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.manifest import BenchmarkManifest, Mode

__all__ = ["SuiteContext", "SuiteOutput"]


@dataclass(frozen=True)
class SuiteContext:
    """What a suite is given.

    ``work_dir`` is a scratch directory for rendered fixtures, outside the repository. A
    suite keeps to a subdirectory named after itself, apart from fixtures that several
    suites share. ``log`` prints one progress line.
    """

    manifest: BenchmarkManifest
    mode: Mode
    work_dir: Path
    log: Callable[[str], None] = print

    @property
    def quick(self) -> bool:
        """True in quick mode."""
        return self.mode == "quick"


@dataclass(frozen=True)
class SuiteOutput:
    """What a suite returns: rows by table file, case counts by kind, and notes."""

    tables: Mapping[str, list[Any]]
    cases: Mapping[str, int]
    notes: tuple[str, ...] = ()
