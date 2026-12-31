# Contributing

CortexNav is research software. It is not a medical device and is not for clinical use; nothing contributed here may claim otherwise.

## Set up

`docs/developer-guide.md` has the full instructions. In short, on Ubuntu 22.04:

```
sudo scripts/install_system_deps.sh    # once; ROS 2 Humble, MoveIt 2, Xvfb and tools
scripts/dev/fetch_slicer.sh            # once; 3D Slicer into ~/opt
make bootstrap                         # Python environment, ROS workspace, .env.local
make fixtures                          # synthetic images and camera sequences
```

`cortexnav doctor` says what is present, what is missing and how to fix it.

## Before you propose a change

```
make lint
make typecheck
make test
make test-integration
```

Run `make test-robot` and `make test-system` for changes to the robot stack or the service's robot routes, `make test-slicer` for changes to the Slicer module, and `make benchmark` for changes to numerics, registration or tracking. `make verify` runs every level and writes `artifacts/evidence/verification.log`. `make down` stops what the project started.

## Rules of the code base

- **Units and frames.** Lengths are metres and angles radians at every boundary. A transform is named `T_<parent>_from_<child>` and maps child coordinates into the parent. Every point and transform carries its frame; a bare list of three numbers never crosses a boundary. See `docs/coordinate-conventions.md`.
- **Errors.** A failure that crosses a boundary is a `CortexNavError` with a code, an explanation, the affected object, whether it is recoverable and the corrective action.
- **Truth stays separate.** Code under `src/` and `slicer/` never reads an oracle or ground-truth file. Only `benchmarks/` and tests do.
- **Clocks.** Ages, timeouts and durations use `mri_robot_core.clock.monotonic_ns()`. Wall time is for display.
- **Nothing is assumed about an image.** Orientation, units and series are read from the file or refused; they are not guessed.
- **Local only.** Services bind to `127.0.0.1`. No command uses the network except `cortexnav fetch-sample`.
- **Nothing in the tree that is built.** Environments, build output, databases and fixtures live outside the repository or in ignored folders. Tests write to `tmp_path`.

## Tests

- Every behaviour has a test, including its failure paths. Tests run the real code on real small inputs: no mocked integration stands in for a required one, and no test is skipped to make a run pass.
- Numerical tests compare with an independent answer, on asymmetric and oblique fixtures, so a sign or axis mistake cannot cancel.
- A failed benchmark gate is a result. The fixture and the limit are not changed to make it pass.
- Test file names are unique across the repository (pytest runs with `--import-mode=importlib`); shared helpers go into the folder's `conftest.py`.

## Style

Python 3.10 with type hints, `from __future__ import annotations`, docstrings that state units and frames, small functions and no dead code. `ruff` formats and lints (line length 100); `mypy` checks `src/`. Shell scripts start with a comment that states usage and exit codes, record the processes they start and stop only those.

Documentation is plain and specific: sentence case, no figures that were not measured, no claim that was not checked. A slot with nothing real to fill it stays empty or is removed.

## Changes

Keep a change to one subject, with its tests and the documentation it affects. Describe what was run and what was not. New dependencies go into `pyproject.toml` and `requirements.lock` with hashes, and are named with their licence in the change description.
