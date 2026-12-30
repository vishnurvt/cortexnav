# Evaluation

This document describes how CortexNav is measured: what each benchmark suite does, where the true answers come from and how they are kept away from the code being measured, how to run the benchmarks, and how to read the report they write.

It holds no results. Measured values are written by the benchmarks into `artifacts/evidence/` and shown in `benchmark_report.html`; nothing in this document is a measurement. The limits quoted here are the declared acceptance values, not outcomes.

Everything is measured on synthetic fixtures made by this project. The results are acceptance results for the software on those fixtures. They are not clinical validation, and they say nothing about accuracy on patients, real scanners, a real camera or a physical robot.

## The parts

| Part | Where | What it does |
|---|---|---|
| Benchmark suites | `benchmarks/` | Build fixtures, run the code under test, compare the outcome with the truth, return rows |
| Fixture declaration | `fixtures/manifests/benchmark_default.json` | Every seed, case, grid, sequence, repetition count and the warm-up policy |
| Tables, statistics, gates, report | `src/mri_robot_core/reporting/` | Row models and CSV files, summary statistics, gate evaluation, charts and the two reports |
| Evidence | `artifacts/evidence/` | What a run wrote. Never edited by hand |

The suites are a repository-level package. They are run from the repository root with `python -m benchmarks` and are not installed with the product.

## How truth is kept apart

A benchmark is only worth something if the code under test cannot see the answer and the check does not repeat the code's own arithmetic. Four rules hold throughout.

1. **The product never reads an oracle file.** Fixture generators write what an importer or a tracker may read into an `observation/` directory and the true answer into a separate `oracle/` directory. Only `benchmarks/` and the tests open the second. The reporting package reads result tables and nothing else.
2. **The error arithmetic is the benchmarks' own.** `benchmarks/metrics.py` applies transforms, inverts them, measures distances and rotation angles with NumPy alone. It imports nothing from the packages under test, and it does not use their evaluation helpers.
3. **The reference is built another way.** Rotations come from Rodrigues' formula in extended precision, not from the library's own constructors. Import geometry is checked against the analytic definition of the grid the files were written on. No output is compared with a cached value it was derived from.
4. **Targets take no part in the fit.** Registration error is measured at points the registration never received.

Fixtures are asymmetric on purpose: oblique orientations, unequal voxel spacing, different shapes along each axis, translations with three different components, and a left-handed grid. A sign or axis mistake cannot cancel on them.

## Suites

Each suite is a function that receives the manifest and a work directory and returns rows. The runner writes the rows to the tables. A suite writes no evidence file itself.

| Suite name | Table | Gates it supplies |
|---|---|---|
| `coordinates` | `numerical_results.csv` | Coordinate algebra |
| `import` | `numerical_results.csv` | Import equivalence |
| `guards` | `guard_results.csv` | Reflection and unit guard |
| `point_registration` | `registration_results.csv` | Noiseless, noisy, robust-fit and degenerate-fit gates |
| `image_registration` | `registration_results.csv` | Image registration |
| `tracking` | `tracking_results.csv`, `tracking_validity_results.csv` | Clean translation, clean orientation, stressed validity, timeout |
| `performance` | `performance_results.csv` | none; timings are reported, not gated |

### Numerical correctness

**Coordinate algebra** (`benchmarks/suites/coordinates.py`). Random rigid transforms and points are drawn in extended precision from the manifest's seed. The library's float64 results are compared with the extended-precision reference for: applying a transform to points, the inverse, the inverse applied to the forward result, composition of three transforms, conversion between LPS millimetres and RAS metres in both directions, the quaternion round trip, the voxel affine conversion, and whole chains resolved through the frame graph from the robot base to a voxel index and back. A row reports the largest error over a batch of ten transforms, the number of points behind it and the largest coordinate involved, which tells how many digits the error leaves. The limit is 1e-9 m on the largest error of any check.

**Image import** (`benchmarks/suites/image_import.py`). For each declared grid a volume is written with one voxel per landmark set to a unique value. The landmark's true position follows from the grid's definition: centre, spacing, axis directions and tilt, worked out in extended precision. The volume is written as NIfTI and, where a classic DICOM series can hold the grid, as DICOM. Both are imported and each landmark is located by its value, so the check covers the voxel array order as well as the affine. Three comparisons are made: NIfTI import against the definition, DICOM import against the definition, and the two imports against each other. The default phantom data set is imported in both forms too, and the true fiducial and target positions from its oracle must land at the same points through both. The limit is 1e-6 m on the largest disagreement.

The same files are also read with SimpleITK, which shares no reader with the importers. Those rows are listed under their own heading and take no part in the gate: they show that the fixture files mean what the definition says, so an importer error cannot be mistaken for a fixture error or the other way round.

**Reflection and unit guards** (`benchmarks/suites/guards.py`). Deliberately wrong inputs are given to the code that should refuse them, each beside a control without the error that must be accepted. The kinds of error are a left/right flip, a factor of 1000 in length, a calibration that is not rigid, and a length unit that is not declared. They are injected into fiducial registration, image import, the tracking calibration, the transform model and the board tracker. A case counts as handled when the outcome is the declared one: the expected refusal code for an injected error, acceptance for a control. The gate requires every case.

### Registration accuracy

**Point registration** (`benchmarks/suites/point_registration.py`). The phantom design supplies twelve fiducials and twenty-four separate targets. A true `T_phantom_from_image` is declared in the manifest. Image-side fiducial positions are computed from it with the benchmarks' own arithmetic, perturbed as the case requires, and given to `register_points`. The returned transform is then applied to the true image positions of the targets and compared with their phantom positions.

| Case group | What is done | Gate |
|---|---|---|
| Noiseless | Exact positions, both fit methods | RMS error at the targets below 1e-6 m |
| Noisy | 0.25 mm Gaussian noise per axis, one case per declared seed | Median over seeds of the RMS error at the targets below 1.5 mm |
| Outliers | Two of ten fiducials displaced by 15 to 30 mm, fitted by the ordinary and by the robust method with the same data | The robust fit is better at the targets for every seed |
| Degenerate | Collinear, coplanar, three-point and coincident sets, exact and noisy, and a line with gross outliers | Every one is rejected |

Fiducial registration error is listed beside the target error but is never used as the accuracy figure: it measures the fit, not the result.

**Image registration** (`benchmarks/suites/image_registration.py`). The phantom is rendered twice on two different oblique, anisotropic grids. Between the two renderings the phantom is turned about its own centre and shifted by a declared amount, so the true `T_image_moving_from_image_reference` is known. `register_images_rigid` receives the two images and nothing else. The error is the distance, at thirty-six landmarks the registration never saw, between where the returned transform puts them and where they truly are. The cases span rotation, shift, noise, bias field and both contrasts. Ten lie inside the capture range documented in [registration.md](registration.md); the manifest loader refuses a case whose declared group does not match its size. The gate is the median over those cases of the median landmark error, below 2 mm. A case that the registration reports as not valid counts as a case without a value, however small its error.

One further case lies outside the capture range. It is not part of the gate. It is reported under failure scenarios, where the expectation is that the result is flagged as unusable, not that it is correct.

### Tracking performance

**Offline pass** (`benchmarks/suites/tracking.py`). Each declared sequence is rendered into camera images from known board poses. The tracker receives the images and the calibration. Every frame becomes a row: whether the fixture declares the board visible, whether the frame was dropped, how many markers were truly in view and how many were detected, whether the pose was accepted and why not, the errors of the pose against the oracle, the tracker's own predicted uncertainty, and whether the tracking state called itself usable just before the next frame together with the age of the newest accepted frame at that moment.

- *Clean sequences* give the two accuracy gates: the median translation error below 2 mm and the median orientation error below 1 degree, over every declared-visible frame. A declared-visible frame without an accepted pose counts as a failure and pulls the median up; it is not left out.
- *Stressed sequences* (covering, frames dropped by the camera, movement out of view, defocus, blur) give the validity gate: while the state reports usable, the newest accepted frame must be no older than 0.25 s. A frame at which the state reports usable before any frame was accepted fails the gate outright.

**Real-time replay** (`benchmarks/realtime.py`). Stressed sequences are also replayed at the camera cadence through the same runner the service uses, while a separate thread polls the tracking state every millisecond and keeps its own record of accepted acquisitions. Each change from usable to not usable becomes a row with the age at the last usable poll, the age at the first unusable one, and the error code raised when the pose is demanded at that moment. The timeout gate requires that the state was never reported usable beyond 0.25 s, that it did not lapse before that age, and that demanding the pose raised the stale-tracking error.

The report also sets the tracker's predicted uncertainty against the observed error, grouped by the predicted value, for every frame that gave a pose.

### Robot mock behaviour

Six gates concern the robot side and the system as a whole: endpoint position and orientation for reachable presets, pointing geometry, invalidation of stale plans, persistence across a restart, and cancellation. They need the real planning and execution stack and the running service, and are measured by two suites that attach to this package:

| Suite name | Needs | Returns |
|---|---|---|
| `robot` | The robot workspace built and running | `robot_results.csv` rows: reachable, unreachable, invalid, invalidation and stop scenarios, with endpoint and pointing errors computed by the suite's own forward kinematics from the reported joints |
| `full_stack` | The application, the service and the robot stack running | `full_stack_results.csv` rows for the persistence and cancellation checks of normal and interrupted runs, and `failure_scenarios.json` |

Until a suite exists its gates read "not measured" in the report and in `gates.json`. Nothing stands in for them, and a gate without a measurement is never counted as passed. The row models, the gate definitions and the report sections for both suites are already in place, so adding a suite means writing `benchmarks/suites/<name>.py` with a `run(context)` function and moving its entry from `PLANNED` to `SUITES` in `benchmarks/registry.py`. The module documentation there states the row conventions.

### Performance

`benchmarks/suites/performance.py` times image import in both forms, point registration with both methods, one image registration, project save and reopen, and the tracking pipeline in real time from frame acquisition to delivered pose. It also records the update rate, the project size on disk and the peak memory of a fresh process that imports one volume.

Durations are read from `mri_robot_core.clock.monotonic_ns()`, the raw monotonic clock, never from wall time. Warm-up repetitions run first, are written to the table marked as warm-up and are left out of every statistic. The repetition counts and the warm-up policy are in the manifest and are printed in the report. These are timings of desktop Python on a general-purpose operating system: they describe the machine named in the report under its load at the time and are not hard real-time figures.

## Running the benchmarks

From the repository root, inside the project environment:

```
python -m benchmarks --quick
python -m benchmarks --full
```

| Option | Meaning |
|---|---|
| `--quick` | A fixed subset: a few minutes. The default |
| `--full` | Every declared case |
| `--only SUITE` | Run one suite; may be repeated. The rows of the other suites are kept |
| `--out DIR` | Evidence directory. Default `artifacts/evidence` |
| `--work-dir DIR` | Keep rendered fixtures here and reuse them. Default: a temporary directory that is removed |
| `--manifest FILE` | Another benchmark manifest |
| `--report-only` | Run nothing; evaluate the gates and render the reports from the files in `--out` |

Quick mode takes fewer random transforms, leaves out one import grid, registers three image pairs on smaller grids, runs five of the twelve tracking sequences and one real-time replay, and uses fewer timing repetitions. It runs every point-registration seed, because those are fast. The subset is fixed in the manifest, so two quick runs measure the same cases. A report always states which mode produced each part.

A run writes, into the evidence directory:

| File | Content |
|---|---|
| `registration_results.csv`, `tracking_results.csv`, `robot_results.csv` | One row per case, frame or scenario. Units are in the column names. A value that does not apply is an empty cell, never zero |
| `numerical_results.csv`, `guard_results.csv`, `tracking_validity_results.csv`, `performance_results.csv`, `full_stack_results.csv` | The other tables behind the report |
| `gates.json` | Every gate with its limit, measured value, sample count, status and source table |
| `environment_manifest.json` | Operating system, processor, memory, graphics processor, Python and library versions, ROS and 3D Slicer versions, source commit and whether the tree had uncommitted changes, clock source. A value that could not be determined is recorded as unknown with the reason. No host name, user name or home directory is recorded |
| `run_manifest.json` | The fixture manifest as it was read, its SHA-256, and for each suite the command, mode, times, case counts and notes |
| `benchmark_report.html`, `benchmark_report.md` | The reports |

The exit code is 0 only if every gate of the suites that ran has passed. It is 1 if one of them failed or could not be measured, and 2 if a suite ended with an error. A suite that ends with an error has its rows cleared, so its gates cannot show the result of an earlier run. If the evidence directory holds results of a different fixture manifest, the tables are started afresh.

A failed gate is a result. The fixture and the limit are not changed to make it pass; the report lists the cases behind it.

## Reading the report

`benchmark_report.html` is one file with no external fonts, scripts or images, so it can be archived or sent as it is. It prints with every folded part expanded. `benchmark_report.md` is the short form: commands, conditions, the gate table, the main tables, limitations and software attribution.

The sections come in a fixed order.

1. **What was measured, and on what.** Machine, software versions, source commit, fixtures and seeds, and which suite ran in which mode.
2. **Acceptance gates.** One row per gate: the measured value, the limit, the number of cases, the status and the table it came from. Failed gates are named above the table with their detail. The status is given as a word beside an icon, never by colour alone.
3. **Numerical correctness**, **Registration accuracy**, **Tracking performance**, **Robot mock behaviour**, **Performance.** The tables and charts behind the gates.
4. **Failure scenarios.** The injected errors and their controls, image registration outside its capture range, and failures injected into the whole stack.
5. **Limitations**, with the software the measurements rely on.
6. **Configuration and diagnostics**, folded: the fixture manifest, the environment manifest and the gates as data. Long per-case tables are folded inside their own sections.

Three conventions apply everywhere.

- **Not measured means no result.** A section whose table is absent says so and shows no numbers. A gate without a measurement is "not measured", which is neither passed nor failed.
- **Percentiles need samples.** The median, minimum and maximum are always given. p50 and p95 are given from twenty values on; below that the maximum stands for the tail and the percentile cell holds a dash. The sample count is stated with every statistic.
- **Difficult cases stay in.** Worst cases are listed by identifier. A case that produced no value is counted as a failure beside the statistics, and in a gated median it counts as larger than any value.

Every number in the report comes from the tables and JSON files beside it. The gate table is evaluated from the tables at the moment the report is rendered, so the two cannot disagree. To check a figure, open the table named in the caption.

## Reports for one project

The service can render the same report for the stored results of one project with `mri_robot_core.reporting.render_project_report`. It takes plain rows and an output directory and knows nothing about how a project is stored. Error columns can only be filled where ground truth exists; for imported images they stay empty, the gates that need them read "not measured", and the statement at the head of the report says that no error figure is given for imported images.

## Tests of the evaluation code

```
python -m pytest tests/unit/reporting tests/unit/benchmarks -q
```

`tests/unit/reporting/` covers the statistics, CSV round trips and damaged files, every gate in its passed, failed and not-measured state, the environment manifest, and the reports rendered from a small hand-written result set and from an empty one. `tests/unit/benchmarks/` covers the benchmarks' own error arithmetic against hand-derived values, the manifest and its loader, the runner and its exit codes, and each suite on a reduced case list. Some of those tests put a deliberate defect into the code under test, such as an inverse that forgets to rotate the translation or an importer that mirrors left and right, and check that the suite reports it and the gate fails.

The benchmarks are outside `src`, so the type checker is pointed at them explicitly:

```
mypy benchmarks
```
