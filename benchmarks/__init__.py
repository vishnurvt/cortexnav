"""Benchmarks: measured evidence for the acceptance gates.

Run from the repository root::

    python -m benchmarks --quick
    python -m benchmarks --full
    python -m benchmarks --only tracking --out artifacts/evidence

Each suite runs the code under test on declared fixtures, compares what it returns with
ground truth, and writes result tables. The tables, the gate results, the environment
manifest and the two reports end up in one evidence directory.

How truth is kept apart
-----------------------
* Every fixture, seed and case is frozen in ``fixtures/manifests/benchmark_default.json``.
* This package and the tests are the only code that reads oracle files or true transforms.
  The installed packages under ``src/`` never do.
* Every error is computed here, in :mod:`benchmarks.metrics`, with NumPy alone. The
  evaluation helpers of the packages under test are not used, and no output is compared
  with a cached value it was built from.

``docs/evaluation.md`` describes each suite and how to read the report.
"""
