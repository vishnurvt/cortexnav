"""The fifteen failure scenarios on real processes, one after the other.

The declarations are in :mod:`benchmarks.failures`. Every variant gets a project of its own
in the running service. A variant that cannot be brought to its end has failed; the next one
starts on processes that were checked and, if need be, started again.
"""

from __future__ import annotations

from benchmarks.context import SuiteContext, SuiteOutput
from benchmarks.failures import SCENARIOS
from benchmarks.failures.stage import Scenario, Stage, judge, summarise
from benchmarks.live.bench import LiveBench
from benchmarks.shared import phantom_dataset
from mri_robot_core.reporting import FailureScenario

__all__ = ["run", "run_scenario"]


def run_scenario(stage: Stage, scenario: Scenario) -> FailureScenario:
    """Inject every variant of a scenario and sum them up."""
    variants = []
    for variant in scenario.variants:
        found = judge(stage, variant)
        stage.context.log(
            f"failure scenario {scenario.id}/{found.id}: "
            f"{'as expected' if found.passed else 'NOT as expected'}: {found.observed}"
        )
        variants.append(found)
    return summarise(scenario, variants)


def run(context: SuiteContext) -> SuiteOutput:
    """Run all scenarios in order."""
    with LiveBench(context, "failure_scenarios") as bench:
        stage = Stage(bench, phantom_dataset(context), context)
        found = tuple(run_scenario(stage, scenario) for scenario in SCENARIOS)
    return SuiteOutput(
        tables={},
        cases={
            "scenarios": len(found),
            "variants": sum(len(scenario.variants) for scenario in found),
        },
        notes=(context.manifest.failure_scenarios.description,),
        scenarios=found,
        unmet=tuple(
            f"failure scenario {scenario.title}: {scenario.detail}"
            for scenario in found
            if not scenario.passed
        ),
    )
