# Developer guide

How to set up a checkout, what the commands are, how each test level is run, and where to add a new image format or camera source. CortexNav is research software: it is not a medical device and is not for clinical use.

## Reference host

| | |
|---|---|
| Operating system | Ubuntu 22.04 |
| Python | 3.10 |
| ROS | ROS 2 Humble with MoveIt 2, ros2_control and the UR description |
| 3D Slicer | 5.12.4 (stable Linux build) |

Everything in this guide was run on Ubuntu 22.04 under WSL2. The scripts use nothing specific to WSL, and the continuous-integration files target plain Ubuntu 22.04, but no other host has been exercised; treat a native installation or another distribution as untested.

## Install

Run these from the repository root.

1. System packages (needs root, Ubuntu 22.04 only): `sudo scripts/install_system_deps.sh`. It adds the ROS 2 apt source and installs ROS 2 Humble, MoveIt 2, the UR packages, ros2_control, colcon, Xvfb and the capture tools. It does not touch the system Python.
2. 3D Slicer (no root): `scripts/dev/fetch_slicer.sh` downloads the stable Linux build into `~/opt` and prints the path of the executable. Put `SLICER_BIN=<that path>` into `.env.local`, or leave it out: a `Slicer-*` folder under `~/opt` is found by itself.
3. `make bootstrap`. It reports each prerequisite as present or missing, builds the Python environment from `requirements.lock` with hash checking, builds the ROS 2 workspace with colcon, records the resolved versions and, when there is no `.env.local` yet, writes one with the locations it used. For anything it cannot install it prints the exact command and ends with exit code 69. Its only network use is pip installing the locked packages; in the checkout it writes `.env.local` (when absent) and the `src/cortexnav.egg-info` of the editable install, nothing else. `make bootstrap BOOTSTRAP_ARGS=--check` only reports.
4. `cortexnav doctor` (or `bash scripts/verify/in_env.sh cortexnav doctor` without an activated environment) shows the same findings at any later time, with the command that fixes each.

### Locations

Four variables say where things live. A value in the environment wins, then the untracked `.env.local` at the repository root, then the default.

| Variable | Default | Holds |
|---|---|---|
| `CORTEXNAV_VENV` | `~/.venvs/cortexnav` | The isolated Python environment |
| `CORTEXNAV_ROS_PREFIX` | `~/.cache/cortexnav/ros` | colcon's `build/`, `install/` and `log/` |
| `CORTEXNAV_HOME` | `~/.local/share/cortexnav` | Runtime state: service database, logs, process records, `bootstrap/` with the recorded versions, `samples/`, and `cache/` for ruff, mypy and compiled Python files |
| `SLICER_BIN` | `Slicer` on `PATH`, else the newest `~/opt/Slicer-*/Slicer` | The Slicer executable |

All defaults are outside the repository tree, and `make bootstrap` refuses a location inside it: no environment, build output or database belongs in the checkout. The robot scripts fall back to `ros2_ws` inside the tree when `CORTEXNAV_ROS_PREFIX` is set nowhere, which is why bootstrap writes `.env.local`; the `make` targets always pass the resolved value on.

The `make` targets need no activated environment and no wrapper script. They call `scripts/verify/in_env.sh`, which resolves the locations, changes to the repository root and puts the environment's `bin` first on `PATH`. To run any other command the same way: `bash scripts/verify/in_env.sh <command>`.

### Notes for WSL2

These were checked on the reference host.

- The checkout may be on a Windows drive and its path may contain spaces: the `make` targets were run from `/mnt/d/<folder with a space>/cortexnav`. File access there is slower than on the Linux file system.
- Shell scripts need LF line endings. `.gitattributes` enforces that for a Git checkout; an editor on the Windows side that writes CRLF breaks them.
- Tests and recordings use a private Xvfb display with software OpenGL. A person at the machine gets Slicer and RViz windows through WSLg (`DISPLAY=:0`). `docs/slicer-runtime.md` records what was measured in both modes.
- The WSL kernel steers `CLOCK_MONOTONIC` and steps the wall clock (`docs/slicer-runtime.md` records what was observed). CortexNav measures every duration on `CLOCK_MONOTONIC_RAW`; `cortexnav doctor` reports the current steering under "Clock discipline".

## The `cortexnav` command

Every command has `--help`, prints text for a person or one JSON document with `--json`, and reports a failure as one line with the error code, the explanation and the affected object, followed by one line with the corrective action.

| Command | What it does |
|---|---|
| `cortexnav doctor` | Reports prerequisites, versions, ports, displays and the clock; names the fix for each missing item |
| `cortexnav fixtures [--data-dir DIR] [--manifests DIR] [--sequence ID]... [--no-images] [--no-tracking] [--force]` | Generates the phantom image set and the tracking sequences from `fixtures/manifests`, or verifies the ones already there |
| `cortexnav fetch-sample [--name MRHead] [--cache-dir DIR] [--offline] [--list]` | Fetches the documented public sample image, verifies its checksum, prints its provenance. The only command that uses the network |
| `cortexnav import PATH [--series KEY] [--list-series] [--affine automatic\|sform\|qform] [--unit m\|mm\|um]` | Runs the real importer on a NIfTI file or DICOM folder and prints geometry, conventions, decisions and the content hash |
| `cortexnav register points IMAGE_POINTS PHANTOM_POINTS [--out DIR] [--method ...] [--correspondences FILE] ...` | Point registration from files; writes `result.json` and `T_phantom_from_image.json` |
| `cortexnav register images FIXED MOVING [--out DIR] [--no-overlays] ...` | Rigid image registration; writes the result, both transforms, the ITK transform file, the resampled image and overlays |
| `cortexnav tracking replay SEQUENCE_DIR [--manifest FILE] [--no-frames]` | Replays a recorded sequence through the tracker at its recorded cadence; prints per-frame validity, latency and rate statistics |
| `cortexnav serve [--home DIR] [--host H] [--port N] [--data-root DIR]... [--bridge-url URL] [--log-level L] [--check]` | Runs the service with its settings (`docs/service.md`) |
| `cortexnav benchmark [--quick\|--full] [--only SUITE]... [--out DIR] [--work-dir DIR] [--manifest FILE]` | Runs the benchmark suites (`docs/evaluation.md`) |
| `cortexnav report [--out DIR]` | Renders the reports again from the tables in the evidence directory |

Exit codes: 0 done; 1 a structured error; 2 a wrong command line; 3 the command ran but the result is not usable (a registration that is not valid, a required prerequisite that `doctor` did not find, a service that could not start). `benchmark` and `report` pass on the exit code of the benchmarks package: 0 every measured gate passed, 1 a gate failed or was not measured, 2 a suite ended with an error. Both need a source checkout, because the `benchmarks` package lives at the repository root and is not installed; outside one they say so and exit with 1.

`CORTEXNAV_TRACEBACK=1` lets an unexpected exception through with its traceback instead of the one-line `INTERNAL` error.

### Fixtures

`cortexnav fixtures` writes into `fixtures/generated`, which Git ignores:

```
fixtures/generated/
  fixtures_manifest.json
  phantom_default/observation/     images (NIfTI and DICOM), phantom design, simulated annotations
  phantom_default/oracle/          ground truth of the image set
  tracking/observations/<id>/      camera frames and their manifest, per sequence
  tracking/oracle/<id>/            true pose per frame
```

`fixtures_manifest.json` records the SHA-256 of each input manifest, the library versions and every file written: observation files with SHA-256 and size, oracle files with path and size only. Generation is deterministic, so equal inputs give an equal manifest. A second run verifies the recorded files and writes nothing; a changed file or changed input manifests are reported, and `--force` generates afresh. A folder that holds anything the manifest does not record is refused, never overwritten.

## `make` targets

| Target | Runs | Needs |
|---|---|---|
| `make help` | The list of targets | |
| `make bootstrap` | `scripts/bootstrap.sh` | `python3` with venv |
| `make fixtures` | `cortexnav fixtures` | Python environment |
| `make lint` | `ruff check .` and `ruff format --check .` | Python environment |
| `make typecheck` | `mypy` (on `src/`) | Python environment |
| `make test` | `python -m pytest tests/unit` | Python environment |
| `make test-integration` | `python -m pytest tests/integration` | Python environment |
| `make robot-up` | `scripts/robot_up.sh` | ROS 2 Humble, built workspace |
| `make test-robot` | `python -m pytest tests/robot tests/system` | ROS 2 Humble, built workspace |
| `make slicer-up` | `scripts/slicer_up.sh` with the CortexNav module | Slicer binary, a display |
| `make test-slicer` | `python -m pytest tests/slicer` | Slicer binary, Xvfb |
| `make demo` | `cortexnav demo` | The demonstration command, which this build does not have yet |
| `make benchmark` | `cortexnav benchmark --quick`; `BENCHMARK_MODE=full` for every case | Python environment |
| `make report` | `cortexnav report` | Tables in `artifacts/evidence` |
| `make verify` | `scripts/verify.sh` | See below |
| `make down` | `scripts/down.sh` | |

Extra arguments go through variables: `PYTEST_ARGS`, `FIXTURES_ARGS`, `ROBOT_ARGS`, `SLICER_ARGS`, `DEMO_ARGS`, `BENCHMARK_ARGS`, `VERIFY_ARGS`, `BOOTSTRAP_ARGS`. For example `make test PYTEST_ARGS="-k fixtures -x"` or `make robot-up ROBOT_ARGS=--rviz`.

`make down` stops only what this project started and recorded under `CORTEXNAV_HOME`: the robot stack (`run/robot_stack.env`), Slicer (`run/slicer.pid`) and the service (`service.json`). Each record is checked against the live process before a signal is sent; any other ROS, Slicer or service process is left alone.

## Test levels

| Level | Command | What it covers |
|---|---|---|
| Lint | `make lint` | ruff rules and formatting, whole repository |
| Types | `make typecheck` | mypy on `src/` with the settings in `pyproject.toml` |
| Unit | `make test` | Numerics, coordinate frames, importers, registration, tracking, navigation, project storage, reporting, the command line, the benchmark code |
| Integration | `make test-integration` | The HTTP API against the real service process |
| Robot | `make test-robot` | The robot stack through its HTTP bridge (`tests/robot`) and service plus stack together (`tests/system`). The tests start the stack on ROS domain 78 themselves and use one that is already running there |
| Slicer | `make test-slicer` | Module load, markup interaction and rendering inside the real Slicer under Xvfb |
| Benchmark | `make benchmark` | The quick benchmark subset with its gates |

The Slicer tests fail with `blocked: Slicer not found` when there is no Slicer binary; they are not skipped. `make verify` checks the prerequisites of every level before it runs it.

### `make verify`

`scripts/verify.sh` runs the levels in this order: lint, types, unit, integration, robot, system, slicer, benchmark, demo. Each level ends as one of:

- `passed`: every command exited with 0;
- `failed`: a command exited with another code;
- `blocked`: a prerequisite is missing (no Python environment, no ROS 2, no built workspace, no Slicer binary, no Xvfb, no demonstration command) or a command reported that itself with exit code 69. The reason is recorded.

A later level still runs after an earlier one failed or was blocked, and no level is left without a status. The exit code is 0 only when every level passed, 1 when any level failed, and 69 when nothing failed but something is blocked. Until the demonstration command exists, the demo level is blocked and `make verify` therefore cannot end with 0.

`artifacts/evidence/verification.log` holds each exact command with its start, end, duration, exit code and status, and the summary table; `artifacts/evidence/verification/<level>.log` holds each level's output.

```
make verify                                   # every level
make verify VERIFY_ARGS="--only unit"         # one level; the log says the run was partial
make verify VERIFY_ARGS=--list                # levels, prerequisites and commands; runs nothing
```

The levels are defined in `scripts/verify/levels.sh` with three words: `level`, `requires` and `step`.

## Repository layout

| Path | Content |
|---|---|
| `src/mri_robot_core/` | Coordinates, models, image import, registration, navigation, reporting. No dependency on ROS, Slicer or the service |
| `src/mri_robot_tracking/` | Camera sources, detector, tracker, runner, synthetic sequences |
| `src/mri_robot_service/` | The local HTTP service: projects, jobs, events, robot bridge client |
| `src/mri_robot_cli/` | The `cortexnav` command |
| `slicer/` | The 3D Slicer module |
| `ros2_ws/src/` | ROS 2 packages: messages, description, bridge, bring-up |
| `benchmarks/` | The benchmark suites; a repository-level package, not installed |
| `fixtures/manifests/` | The inputs every fixture is generated from. `fixtures/generated/` is not tracked |
| `interfaces/` | The service and robot bridge interface documents |
| `tests/unit`, `tests/integration`, `tests/robot`, `tests/system`, `tests/slicer` | One folder per test level |
| `scripts/` | Bootstrap, verification, robot and Slicer launchers |
| `artifacts/evidence/` | The evidence bundle (`artifacts/README.md`) |
| `docs/` | Architecture, conventions and one document per subsystem |

## How truth files are kept apart

The fixture generators write two separate trees: what the product may read (`observation/`, `observations/`) and the true answer (`oracle/`). The rules:

- Code under `src/` and `slicer/` never opens an oracle file. Only `benchmarks/` and the tests do.
- `cortexnav fixtures` writes oracle files through the generators and records them by path and size; it never reads them back, also not to hash them.
- `cortexnav tracking replay` and the importers are handed an observation folder and nothing else.
- `tests/unit/image_io/test_phantom_separation.py` and `tests/unit/tracking/test_tracking_sequences.py` check the separation for the core and tracking packages, and `tests/unit/cli/test_cli_fixtures.py` checks that verifying fixtures opens no oracle file.

`docs/evaluation.md` has the full rules for the benchmarks, and `docs/data-provenance.md` says where every piece of data comes from.

## Adding an imaging source

The importers live in `src/mri_robot_core/image_io/`. `import_volume` in `importer.py` chooses the reader from what the path is (a folder is a DICOM series, `.nii` and `.nii.gz` are NIfTI) and never guesses from content. A new format needs:

1. A reader module beside `nifti.py` and `dicom.py` with a function `read_<format>(path, policy) -> ImportedVolume`. It must fill every field: `data_ijk` through `canonical_voxels`, `affine_ras_m_from_voxel` in RAS metres (use `ras_affine_to_metres` and `check_grid_geometry` from `canonical.py`), the convention and unit the file states, the original affine unchanged, the policy that was applied, one `import_decisions` entry for every choice the reader made, and metadata free of personal information. Anything the file does not state is refused with a `CortexNavError`, not assumed.
2. A new member of `VolumeFormat` in `models.py`, and a branch in `import_volume` keyed on the path.
3. A writer for synthetic files of that format if the phantom generator should produce them, so the format gets the same matched-geometry tests as NIfTI and DICOM.
4. Tests next to `tests/unit/image_io/test_image_nifti.py` and its failure-path twin, on asymmetric, oblique grids.

`cortexnav import` and the service use `import_volume`, so they need no change.

## Adding a tracking source

A camera source is anything that satisfies the `CameraSource` protocol in `src/mri_robot_tracking/sources.py`:

- `read(stop) -> CameraFrame | None` blocks until the next frame and returns `None` when the stream ended or `stop` was set;
- `skipped_frames` counts frames the source could not produce in time;
- `close()` releases it and may be called twice.

Each `CameraFrame` carries a frame index that also counts lost frames, the image, and an acquisition stamp read from `mri_robot_core.clock.monotonic_ns()`. `ReplaySource` (a recorded sequence at its cadence) and `CaptureSource` (a camera or video through OpenCV) are the two models to copy. A new source is handed to `TrackingRunner(source, BoardTracker(calibration, policy), on_sample)` exactly like they are; the service chooses its source in `src/mri_robot_service/live/tracking.py`. A source never reads a true pose, and its tests belong beside `tests/unit/tracking/test_tracking_runner.py`.

## Continuous integration

`.github/workflows/ci.yml` has five jobs, each calling the same `make` targets: lint, types and unit tests; the integration tests in the real service process; the robot stack in a `ros:humble-ros-base` container (build, C++ tests, `tests/robot`, `tests/system`); the Slicer tests under Xvfb with Slicer 5.12.4 downloaded from download.slicer.org, verified against a pinned SHA-256 and cached; and the quick benchmark. Test results, logs and evidence are uploaded even when a job fails. `.github/workflows/benchmark-full.yml` runs the full benchmark and is started by hand.

Both workflows declare read-only permissions, pin every action to a commit, cancel a superseded run, use no secret and deploy or publish nothing.

**These workflows have been checked locally for syntax only** (parsed as YAML, with their structure asserted; `actionlint` was not available). **They have not run on hosted runners.** Expect to adjust them on the first real run, in particular the package list of the robot job, which uses the versions the ROS repository serves today where `docker/robot/Dockerfile` pins the ones the stack was developed with.
