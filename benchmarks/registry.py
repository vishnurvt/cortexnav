"""The registry of benchmark suites.

A suite is a function that takes a :class:`~benchmarks.context.SuiteContext` and returns a
:class:`~benchmarks.context.SuiteOutput`: rows for the result tables, how many cases it
ran, and notes about the run. It writes no file itself; the runner merges the rows into the
evidence directory. The suites are in :data:`SUITES`, in run order.

Suites on real processes
------------------------
``robot``, ``full_stack`` and ``failure_scenarios`` start the service and the robot stack
and drive them. They run in full mode only and need the robot workspace. In quick mode, and
where something they need is missing, they are recorded as not run with the reason
(:class:`~benchmarks.context.SuiteBlockedError`), and their gates read as not measured.
Nothing stands in for them.

``slicer_window`` runs nothing. It takes over the record of a run made through the
application's window (``slicer_window_run.json`` in the evidence directory) and is recorded
as not run until that file exists.

To add a suite: write ``benchmarks/suites/<name>.py`` with a ``run(context)`` function, add
an entry here with the rows it owns, and add its cases to the benchmark manifest.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final

from benchmarks.context import SuiteContext, SuiteOutput
from benchmarks.suites import (
    coordinates,
    failure_scenarios,
    full_stack,
    guards,
    image_import,
    image_registration,
    performance,
    point_registration,
    robot,
    slicer_window,
    tracking,
)
from mri_robot_core.models import CoreModel
from mri_robot_core.reporting import (
    FULL_STACK_FILE,
    GUARD_FILE,
    NUMERICAL_FILE,
    PERFORMANCE_FILE,
    REGISTRATION_FILE,
    ROBOT_FILE,
    TRACKING_FILE,
    VALIDITY_FILE,
)

__all__ = ["SUITES", "Suite", "suite_names"]

_NEEDS_PROCESSES: Final = (
    "quick mode starts no processes. This suite starts the service and the robot stack; run "
    "it with --full."
)


@dataclass(frozen=True)
class Suite:
    """A suite and the rows it owns.

    ``owns`` maps a table file to the test that picks this suite's rows out of it. When the
    suite runs again, exactly those rows are replaced and the rest of the file is kept.
    ``full_only`` is empty for a suite that also runs in quick mode; otherwise it says why
    the suite does not.
    """

    name: str
    title: str
    run: Callable[[SuiteContext], SuiteOutput]
    owns: Mapping[str, Callable[[Any], bool]] = field(default_factory=dict)
    full_only: str = ""


def _all(_row: CoreModel) -> bool:
    return True


def _suite_is(name: str) -> Callable[[Any], bool]:
    return lambda row: bool(row.suite == name)


def _kind_is(name: str) -> Callable[[Any], bool]:
    return lambda row: bool(row.kind == name)


def _load() -> dict[str, Suite]:
    suites = (
        Suite(
            "coordinates",
            "Coordinate algebra",
            coordinates.run,
            {NUMERICAL_FILE: _suite_is(coordinates.SUITE)},
        ),
        Suite(
            "import",
            "Image import",
            image_import.run,
            {
                NUMERICAL_FILE: lambda row: bool(
                    row.suite in (image_import.SUITE, image_import.FIXTURE_SUITE)
                )
            },
        ),
        Suite("guards", "Reflection and unit guards", guards.run, {GUARD_FILE: _all}),
        Suite(
            "point_registration",
            "Point registration",
            point_registration.run,
            {REGISTRATION_FILE: _kind_is("point")},
        ),
        Suite(
            "image_registration",
            "Image registration",
            image_registration.run,
            {REGISTRATION_FILE: _kind_is("image")},
        ),
        Suite("tracking", "Tracking", tracking.run, {TRACKING_FILE: _all, VALIDITY_FILE: _all}),
        Suite(
            "performance",
            "Performance",
            performance.run,
            {PERFORMANCE_FILE: lambda row: row.metric not in full_stack.METRICS},
        ),
        Suite(
            "robot",
            "Robot scenarios",
            robot.run,
            {ROBOT_FILE: _all},
            full_only=_NEEDS_PROCESSES,
        ),
        Suite(
            "full_stack",
            "Runs through the whole stack",
            full_stack.run,
            {
                FULL_STACK_FILE: lambda row: row.run_kind != slicer_window.RUN_KIND,
                PERFORMANCE_FILE: lambda row: row.metric in full_stack.METRICS,
            },
            full_only=_NEEDS_PROCESSES,
        ),
        Suite(
            "failure_scenarios",
            "Failure scenarios",
            failure_scenarios.run,
            full_only=_NEEDS_PROCESSES,
        ),
        Suite(
            "slicer_window",
            "Run through the application's window",
            slicer_window.run,
            {FULL_STACK_FILE: lambda row: row.run_kind == slicer_window.RUN_KIND},
        ),
    )
    return {suite.name: suite for suite in suites}


SUITES: Final[Mapping[str, Suite]] = _load()
"""Every suite, in the order a full run takes them."""


def suite_names() -> tuple[str, ...]:
    """Names of the suites, in run order."""
    return tuple(SUITES)
