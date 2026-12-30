"""Shared fixtures for the benchmark tests.

The suites run here on a reduced case list cut from the repository's own benchmark
manifest: the same fixtures, seeds and limits, fewer of them. Each suite runs once per test
session and several tests read its rows.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

# The benchmarks are a repository-level package, not an installed one.
_REPOSITORY = str(Path(__file__).resolve().parents[3])
if _REPOSITORY not in sys.path:
    sys.path.insert(0, _REPOSITORY)

from benchmarks.context import SuiteContext, SuiteOutput  # noqa: E402
from benchmarks.manifest import BenchmarkManifest, LoadedManifest, load_manifest  # noqa: E402
from benchmarks.registry import SUITES  # noqa: E402

REDUCED_SEEDS = (101, 102, 103)
REDUCED_DEGENERATE = ("collinear-exact", "coplanar-robust", "collinear-consensus")


def reduce(manifest: BenchmarkManifest) -> BenchmarkManifest:
    """The manifest with fewer cases in quick mode; no fixture value is changed."""
    points = manifest.point_registration
    images = manifest.image_registration
    timing = manifest.performance
    once = timing.image_import.model_copy(update={"quick_repetitions": 2, "warmup": 1})
    return manifest.model_copy(
        update={
            "id": "benchmark-reduced",
            "coordinate_algebra": manifest.coordinate_algebra.model_copy(
                update={"quick_transform_count": 10, "quick_chain_count": 10}
            ),
            "image_import": manifest.image_import.model_copy(
                update={
                    "grids": tuple(
                        grid
                        for grid in manifest.image_import.grids
                        if grid.id in ("oblique-pir", "left-handed-las")
                    )
                }
            ),
            "point_registration": points.model_copy(
                update={
                    "quick_seeds": REDUCED_SEEDS,
                    "degenerate": tuple(
                        case for case in points.degenerate if case.id in REDUCED_DEGENERATE
                    ),
                }
            ),
            "image_registration": images.model_copy(
                update={"cases": tuple(case for case in images.cases if case.id == "same-rot05")}
            ),
            # The manifest must name a case it holds; the scenario itself does not run here.
            "failure_scenarios": manifest.failure_scenarios.model_copy(
                update={"image_case": "same-rot05"}
            ),
            "tracking": manifest.tracking.model_copy(
                update={
                    "quick_sequences": ("clean-static", "occlusion"),
                    "quick_realtime_sequences": ("occlusion",),
                }
            ),
            "performance": timing.model_copy(
                update={
                    "image_import": once,
                    "point_registration": once,
                    "project_save_reload": once,
                    "image_registration": once.model_copy(
                        update={"quick_repetitions": 1, "warmup": 0}
                    ),
                    "tracking_realtime_sequence": "clean-static",
                }
            ),
        }
    )


@pytest.fixture(scope="session")
def loaded() -> LoadedManifest:
    """The repository's benchmark manifest as the runner reads it."""
    return load_manifest()


@pytest.fixture(scope="session")
def reduced(loaded: LoadedManifest) -> BenchmarkManifest:
    return reduce(loaded.manifest)


@pytest.fixture(scope="session")
def reduced_file(reduced: BenchmarkManifest, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The reduced manifest as a file the runner can be pointed at."""
    path = tmp_path_factory.mktemp("manifest") / "benchmark_reduced.json"
    path.write_text(
        json.dumps(reduced.model_dump(mode="json", by_alias=True), indent=2), encoding="utf-8"
    )
    return path


@pytest.fixture(scope="session")
def work_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Where rendered fixtures are kept for the session, outside the repository."""
    return tmp_path_factory.mktemp("benchmark-work")


@pytest.fixture(scope="session")
def context(reduced: BenchmarkManifest, work_dir: Path) -> SuiteContext:
    return SuiteContext(reduced, "quick", work_dir, log=lambda _line: None)


@pytest.fixture(scope="session")
def suite_output(context: SuiteContext) -> Callable[[str], SuiteOutput]:
    """Runs a suite on the reduced manifest, once per session however often it is asked for."""
    done: dict[str, SuiteOutput] = {}

    def run(name: str) -> SuiteOutput:
        if name not in done:
            done[name] = SUITES[name].run(context)
        return done[name]

    return run
