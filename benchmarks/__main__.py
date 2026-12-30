"""``python -m benchmarks``: run the benchmark suites and render the report."""

from __future__ import annotations

import sys

from benchmarks.runner import main

if __name__ == "__main__":
    sys.exit(main())
