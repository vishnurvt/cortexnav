# CortexNav

CortexNav is a workbench that takes a point chosen in an MR image and turns it into a motion of a simulated robot arm: the image is registered to a physical phantom, the phantom is tracked by a simulated camera, and a UR5e in mock hardware plans and executes an approach that points at the target.

The hard part of such a chain is not any single step. It is that every step has its own coordinate convention, its own error and its own way of going out of date, and that a mistake in any of them still looks plausible on screen. CortexNav makes each transform explicit, measures the error at points that took no part in the fit, and refuses to plan or move when an input is stale, changed or not good enough.

> **Research software.** Not a medical device and not for clinical use. All images, camera frames and robot motions are synthetic or simulated. The reported errors describe this software on synthetic data; they are not evidence of clinical accuracy.

![The CortexNav module in 3D Slicer](artifacts/evidence/demo_slicer.png)

## What it does

| Step | What happens |
|---|---|
| Import | NIfTI files and classic single-frame MR DICOM series are read with their full geometry, checked with a second library, and hashed. Units, reflections and shears that do not add up are refused. |
| Register | Fiducials are refined to the marker centre and fitted to the phantom (weighted least squares, or RANSAC with refinement). A second MR contrast is aligned by mutual information. Error is reported at held-out points. |
| Track | A simulated camera sees an ArUco board on the phantom. Each pose carries its reprojection error, uncertainty and age; an implausible or old one is not used. |
| Plan | The target is carried through the chain into the robot's base frame. MoveIt 2 plans an approach that stops 50 mm from the surface and points at the target. |
| Execute | The motion runs on UR5e mock hardware while its inputs are watched. If the target, registration, calibration, scene or tracking changes, it stops. |
| Report | Every result keeps its inputs, parameters, versions and hashes. A project reopens after a restart, and a movement is never resumed. |

The user works in 3D Slicer. A local service holds the projects and runs the computation; a bridge connects it to ROS 2.

```
3D Slicer module  ──HTTP, events──▶  service (127.0.0.1:8765)  ──HTTP──▶  bridge (127.0.0.1:8766)  ──▶  MoveIt 2, UR5e mock hardware
   panels, views                      projects, jobs, tracking,              readiness, plans,
                                      navigation, validity                   motion, stop
```

## Run it

Reference host: Ubuntu 22.04 (native, or WSL2 on Windows), Python 3.10, ROS 2 Humble, 3D Slicer 5.12.4. It was built and measured under WSL2. The automated checks also run on GitHub's Ubuntu 22.04 machines.

```bash
sudo scripts/install_system_deps.sh   # ROS 2 Humble, MoveIt 2, UR packages, Xvfb
scripts/dev/fetch_slicer.sh           # 3D Slicer into ~/opt
make bootstrap                        # Python environment and ROS workspace
make demo                             # the whole workflow, with Slicer and RViz
```

`make demo` chooses the interactive form when a display is available and the headless one otherwise. Force either with `cortexnav demo --interactive` or `cortexnav demo --headless`; `--keep-running` leaves the windows open to continue by hand. Summary, screenshots and recording go to `artifacts/evidence`.

`cortexnav doctor` says what is missing on a machine. The [walkthrough](docs/walkthrough.md) goes through the same workflow step by step.

## Measured results

From the full benchmark on the reference host, against declared limits. Truth is the generator's own geometry.

<!-- results:start -->
| Quantity | Measured | Limit | Cases |
| --- | ---: | ---: | --- |
| Coordinate algebra, largest error | 2.5e-15 m | 1e-9 m | 170 checks |
| NIfTI against DICOM, largest landmark disagreement | 1.4e-08 m | 1e-6 m | 12 checks |
| Injected flips, unit and calibration errors handled as expected | 19 of 19 | all | 14 errors, 5 controls |
| Point registration with 0.25 mm noise, median target error | 0.149 mm | 1.5 mm | 20 seeds |
| Same with 20 % outliers, robust fit better than ordinary | 20 of 20 (median 0.201 against 4.370 mm) | all | 20 seeds |
| Image registration inside the capture range, median landmark error | 0.196 mm (max 0.402 mm) | 2 mm | 10 pairs |
| Tracking on clean sequences, median error | 0.023 mm, 0.004° | 2 mm, 1° | 230 frames |
| Oldest tracking still accepted | 250 ms | 250 ms | 129 frames, 7 losses in real time |
| Robot endpoint against the plan, largest error | 0.001 mm, 0.0001° | 1 mm, 1° | 15 motions |
| Pointer ray to target, largest distance | 0.001 mm | 1 mm | 15 motions |
| Stale plans refused | 6 of 6 | all | changed target, registration, calibration, scene |
| Persistence and cancellation checks met | 29 of 29, 13 of 13 | all | service killed during a registration and during a motion |

All 18 acceptance gates passed. The fifteen failure scenarios of the specification, injected in 30 variants into the running system, each ended as declared beforehand. A stop request during motion was acknowledged in a median of 11 ms (at most 21 ms) and the arm was at rest after a median of 17 ms (at most 28 ms), over 20 stops.

The endpoint and pointer rows compare the simulated arm with its own plan. The whole chain, from the image to the pointer, carries the registration and tracking errors above; in the recorded demonstration the pointer ray passed 0.70 mm and 0.42 mm from the designed position of the two targets.
<!-- results:end -->

The complete report, with every case, failure and test condition, is [benchmark_report.md](artifacts/evidence/benchmark_report.md) (and `benchmark_report.html` beside it). [docs/evaluation.md](docs/evaluation.md) explains how each number is obtained. The robot figures describe planning and mock hardware, which has no dynamics, friction or calibration error; a real arm would do worse.

`make benchmark` repeats the measurements and `make verify` runs every check.

## What is original here and what is not

CortexNav builds on established software and does not claim its algorithms:

| Used for | Library |
|---|---|
| Image display, markups, 3D scene, desktop application | [3D Slicer](https://www.slicer.org) |
| Image registration components: metric, optimiser, resampling | [SimpleITK](https://simpleitk.org) |
| Marker detection and pose from points | [OpenCV](https://opencv.org) |
| Motion planning, controllers, robot description | [MoveIt 2](https://moveit.ai), [ros2_control](https://control.ros.org), Universal Robots' ROS 2 packages |
| File formats | [NiBabel](https://nipy.org/nibabel), [pydicom](https://pydicom.github.io) |
| Service and command line | FastAPI, Uvicorn, Pydantic, Typer |

Written for this project:

- **The chain.** Typed frames and units from voxel to robot base, with guards for flipped axes, wrong units and non-rigid matrices.
- **Registration.** Weighted rigid and robust point fits with degeneracy checks and bootstrap dispersion, and the acceptance checks around the image registration, including one that rejects results whose field of view cuts the object.
- **Tracking quality.** Pose uncertainty, plausibility and age rules; a rejected pose blocks use until a later one is accepted.
- **Validity.** Which result depends on which input, what an edit makes out of date, and what stops a motion that is under way.
- **Reliability.** Versioned projects with atomic saves, jobs in processes that can be cancelled, honest recovery after a crash.
- **The robot bridge.** A stop that is acknowledged and confirmed at rest, and never shown as done before that.
- **The evidence.** A phantom with known truth, independent geometry and kinematics checks, fifteen injected failure scenarios, and a benchmark that reports what it could not measure.
- **The workflow** in Slicer.

## Documentation

| | |
|---|---|
| [Walkthrough](docs/walkthrough.md) | From import to the saved report |
| [Architecture](docs/architecture.md), [coordinate conventions](docs/coordinate-conventions.md) | The parts and the transform chain |
| [Registration](docs/registration.md), [tracking](docs/tracking.md), [navigation](docs/navigation.md), [robot](docs/robot.md) | Methods, checks and limits |
| [Service](docs/service.md), [live routes](docs/service-live.md), [Slicer module](docs/slicer-module.md) | Interfaces |
| [Evaluation](docs/evaluation.md), [limitations](docs/limitations.md) | What was measured, and what was not |
| [Data provenance](docs/data-provenance.md) | Generated and imported images, and their licences |
| [Developer guide](docs/developer-guide.md), [contributing](CONTRIBUTING.md) | Set-up, tests, adding a source |

## Licence

Apache-2.0, see [LICENSE](LICENSE). Dependencies keep their own licences.
