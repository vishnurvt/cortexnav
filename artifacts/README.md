# Artifacts

Output of the project's own commands. Only `artifacts/evidence/` and this file are tracked; everything else under `artifacts/` is ignored by Git (for example `artifacts/ci/`, which the continuous-integration jobs fill and upload).

## The evidence bundle: `artifacts/evidence/`

The bundle is what a reader needs to check the project's measured claims without running anything. Every file is written by a command; none is edited by hand.

### From the benchmarks

Written by `make benchmark` (`cortexnav benchmark`, which runs `python -m benchmarks`). `docs/evaluation.md` describes the suites, the gates and how truth is kept apart from the code under test.

| File | Content |
|---|---|
| `numerical_results.csv` | Coordinate algebra and import geometry checks |
| `guard_results.csv` | Inputs that must be refused, and whether they were |
| `registration_results.csv` | One row per point or image registration case |
| `tracking_results.csv`, `tracking_validity_results.csv` | One row per tracked frame, and the validity decisions per sequence |
| `performance_results.csv` | Timing measurements |
| `gates.json` | Every gate with its limit, measured value, sample count, status and source table |
| `run_manifest.json` | The benchmark manifest as read, its SHA-256, and per suite the command, mode, times and case counts |
| `environment_manifest.json` | Operating system, processor, library versions, ROS and Slicer versions, source commit, clock source. No host name, user name or home directory |
| `benchmark_report.html`, `benchmark_report.md` | The reports rendered from the tables above |

The tables of the robot and full-stack suites appear here once those suites have run; a gate whose suite has not run is listed in `gates.json` as not measured, never as passed.

Units are in the column names. A value that does not apply is an empty cell, not zero. A report states which mode (quick or full) produced each part.

### From verification

Written by `make verify` (`scripts/verify.sh`).

| File | Content |
|---|---|
| `verification.log` | Each acceptance level in order with every exact command, its start and end in UTC, its duration on the raw monotonic clock, its exit code and its status, then the summary table and the exit code of the run |
| `verification/<level>.log` | The output of that level's commands |

A level is `passed`, `failed` or `blocked`; a blocked level names the missing prerequisite. A run restricted with `--only` says so in the log (`partial_run`). Home directories and the checkout path are replaced by `~` and `<repository>` before anything is written.

## Regenerating

From the repository root, after `make bootstrap`:

```
make benchmark                       # quick subset, a few minutes; rewrites the tables, gates and reports
make benchmark BENCHMARK_MODE=full   # every declared case
make report                          # render the reports again from the existing tables
make verify                          # every acceptance level; rewrites verification.log
```

`make benchmark BENCHMARK_ARGS="--only tracking"` runs one suite and keeps the rows of the others. To write somewhere else, pass `--out DIR` the same way; `make verify VERIFY_ARGS="--evidence DIR"` does the same for the verification log.

The benchmarks render their fixtures into a temporary folder and remove it. The fixtures a developer works with are separate: `make fixtures` writes them to `fixtures/generated/`, which is not tracked.

A failed gate or a failed level is a result and stays in the bundle as it was measured. The fixture and the limit are not changed to make it pass.
