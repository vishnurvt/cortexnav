"""The registry of benchmark suites and the two places where further suites attach.

A suite is a function that takes a :class:`~benchmarks.context.SuiteContext` and returns a
:class:`~benchmarks.context.SuiteOutput`: rows for the result tables, how many cases it
ran, and notes about the run. It writes no file itself; the runner merges the rows into the
evidence directory.

Available suites, in run order, are in :data:`SUITES`.

Extension points
----------------
Two suites need parts of the system that are built separately. They are declared in
:data:`PLANNED` so the command line can name them, and the report shows their gates as not
measured until they exist. Nothing stands in for them.

``robot``
    Robot scenarios through the real planning and execution stack: at least five reachable
    targets and five unreachable or invalid ones, plus stale-plan and stop scenarios. The
    suite returns ``robot_results.csv`` rows
    (:class:`mri_robot_core.reporting.RobotRow`). ``category`` is ``reachable``,
    ``unreachable``, ``invalid``, ``invalidation`` or ``stop``; endpoint and pointing
    errors are computed by the suite's own forward kinematics from the reported joints;
    ``invalidation_outcome`` is ``execution_prevented`` or ``stale_plan_executed``.

``full_stack``
    Normal and interrupted runs through the application, the service and the robot stack.
    The suite returns ``full_stack_results.csv`` rows
    (:class:`mri_robot_core.reporting.StackCheckRow`) whose ``gate`` is ``persistence`` or
    ``cancellation``, and writes ``failure_scenarios.json`` with
    :func:`mri_robot_core.reporting.write_failure_scenarios`.

To add one: write ``benchmarks/suites/<name>.py`` with a ``run(context)`` function, move
its entry from :data:`PLANNED` to :data:`SUITES` with the tables it owns, and add its cases
to the benchmark manifest. The gates for both are already declared in
:mod:`mri_robot_core.reporting.gates` and need no change.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final

from benchmarks.context import SuiteContext, SuiteOutput
from benchmarks.suites import (
    coordinates,
    guards,
    image_import,
    image_registration,
    performance,
    point_registration,
    tracking,
)
from mri_robot_core.models import CoreModel
from mri_robot_core.reporting import (
    GUARD_FILE,
    NUMERICAL_FILE,
    PERFORMANCE_FILE,
    REGISTRATION_FILE,
    TRACKING_FILE,
    VALIDITY_FILE,
)

__all__ = ["PLANNED", "SUITES", "Suite", "suite_names"]


@dataclass(frozen=True)
class Suite:
    """A suite and the rows it owns.

    ``owns`` maps a table file to the test that picks this suite's rows out of it. When the
    suite runs again, exactly those rows are replaced and the rest of the file is kept.
    """

    name: str
    title: str
    run: Callable[[SuiteContext], SuiteOutput]
    owns: Mapping[str, Callable[[Any], bool]] = field(default_factory=dict)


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
        Suite("performance", "Performance", performance.run, {PERFORMANCE_FILE: _all}),
    )
    return {suite.name: suite for suite in suites}


SUITES: Final[Mapping[str, Suite]] = _load()
"""Every available suite, in the order a full run takes them."""

PLANNED: Final[Mapping[str, str]] = {
    "robot": (
        "robot scenarios through the planning and execution stack; needs the robot "
        "workspace to be built and running"
    ),
    "full_stack": (
        "normal and interrupted runs through the application, the service and the robot "
        "stack; needs all three to be running"
    ),
}
"""Suites that are declared but not yet available, with what each still needs."""


def suite_names() -> tuple[str, ...]:
    """Names of the available suites, in run order."""
    return tuple(SUITES)
