"""The fifteen failure scenarios, injected into a running service and robot stack.

The scenarios and what each must lead to are declared in ``benchmarks/failures``. This test
runs the same executables as the benchmark's full mode, on processes of its own (the ports
and the ROS domain in the benchmark manifest) and with the default workcell, whose tracking
age limit is 0.25 s. A variant that ends for old tracking data may be tried again up to the
declared number of attempts; the failure message shows how many it took.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

_REPOSITORY = str(Path(__file__).resolve().parents[2])
if _REPOSITORY not in sys.path:
    sys.path.insert(0, _REPOSITORY)

from benchmarks.context import SuiteContext  # noqa: E402
from benchmarks.failures import SCENARIOS  # noqa: E402
from benchmarks.failures.stage import Scenario, Stage  # noqa: E402
from benchmarks.live.bench import LiveBench  # noqa: E402
from benchmarks.manifest import load_manifest  # noqa: E402
from benchmarks.shared import phantom_dataset  # noqa: E402
from benchmarks.suites.failure_scenarios import run_scenario  # noqa: E402

pytestmark = [pytest.mark.failure_scenario, pytest.mark.timeout(900)]


@pytest.fixture(scope="module")
def stage(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Stage]:
    """A service and a robot stack for this module, stopped at its end."""
    context = SuiteContext(
        load_manifest().manifest, "full", tmp_path_factory.mktemp("failure-scenarios")
    )
    with LiveBench(context, "failure_scenarios") as bench:
        yield Stage(bench, phantom_dataset(context), context)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda scenario: scenario.id)
def test_an_injected_failure_ends_as_declared(stage: Stage, scenario: Scenario) -> None:
    found = run_scenario(stage, scenario)

    for variant in found.variants:
        shown = f"{variant.id} after {variant.attempts} attempts: {variant.evidence}"
        assert variant.observed == variant.expected, shown
        assert variant.preserved, variant.preserved_check
        assert not variant.completed_without_acknowledgement, shown
    assert found.passed
    assert len(found.variants) == len(scenario.variants)
