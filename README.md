<div align="center">

# CortexNav

**Pick a point in an MRI scan. Watch a robot arm plan its way there, point at it, and refuse to move when something it relies on has changed.**

[![CI](https://github.com/vishnurvt/cortexnav/actions/workflows/ci.yml/badge.svg)](https://github.com/vishnurvt/cortexnav/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/vishnurvt/cortexnav?color=0e7c91)](https://github.com/vishnurvt/cortexnav/releases)
[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-0e7c91)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-0e7c91)](pyproject.toml)
[![ROS 2 Humble](https://img.shields.io/badge/ROS%202-Humble-0e7c91)](docs/robot.md)
[![3D Slicer 5.12](https://img.shields.io/badge/3D%20Slicer-5.12-0e7c91)](docs/slicer-module.md)

[Results](#measured-results) · [Quick start](#quick-start) · [Walkthrough](docs/walkthrough.md) · [Architecture](docs/architecture.md) · [Roadmap](#roadmap) · [All documentation](docs/README.md)

</div>

![CortexNav running in 3D Slicer beside RViz: fiducials are registered, the phantom is tracked, an approach is planned and executed, an outdated plan is refused and a motion is stopped](docs/images/demo.gif)

<p align="center"><sub>One unattended run of the demonstration, sped up. The <a href="artifacts/evidence/demo_recording.mp4">original recording</a> is in real time.</sub></p>

CortexNav is an image-guided robotics workbench that runs the whole chain on one computer. It reads an MRI scan, registers it to a phantom, tracks that phantom with a camera, carries a chosen target into the robot's frame, and plans and executes a UR5e approach that stops 50 mm from the surface and points at the target. You work in 3D Slicer; MoveIt 2 and ROS 2 move the arm.

| **18 of 18** | **0.149 mm** | **15 of 15** | **11 ms** | **3,205** |
|:---:|:---:|:---:|:---:|:---:|
| acceptance gates passed | median target error, point registration | injected failures handled as specified | median time to acknowledge a stop | automated tests passed |

> [!NOTE]
> CortexNav is research software, not a medical device. The phantom images, the camera and the robot are simulated, and every figure here describes the software on that data.

## Why it is hard

No single step of such a chain is the difficult part. Every step has its own coordinate convention, its own error and its own way of going out of date, and a mistake in any of them still looks plausible on screen. A flipped axis, a factor of 1000 or a pose that is half a second old all produce a confident picture of the wrong place.

CortexNav is built around that problem:

- **Every transform is explicit.** Each one names its two frames, its units, its source and its age. A chain with a missing, invalid or outdated link does not resolve.
- **Error is measured where it matters.** Accuracy is reported at points that took no part in the fit, never as the residual of the fit itself.
- **Validity is enforced, not just displayed.** Change a target, a registration, a calibration or the scene, or move the phantom, and the plan made from it can no longer be executed. If it happens during a motion, the robot stops.

<table>
<tr>
<td width="50%"><img src="docs/images/frame-chain.png" alt="The tracked marker board in the camera image, above a table of the transforms with source, age and validity"></td>
<td width="50%"><img src="docs/images/stale-plan-refused.png" alt="The panel reports that the plan is no longer valid because the phantom moved 27.19 mm after planning, with limits of 2 mm and 1 degree"></td>
</tr>
<tr>
<td><b>The chain, live.</b> The tracked board, and every transform with its source, age and validity.</td>
<td><b>A refusal with its reason.</b> The phantom moved 27 mm after planning, so the plan is void and Execute is disabled.</td>
</tr>
</table>

## How it works

```mermaid
flowchart LR
    I["<b>Import</b><br/>NIfTI, DICOM"] --> R["<b>Register</b><br/>fiducials, second contrast"]
    R --> T["<b>Track</b><br/>ArUco board, 20 Hz"]
    T --> P["<b>Plan</b><br/>MoveIt 2, UR5e"]
    P --> E["<b>Execute</b><br/>monitored motion"]
    E --> O["<b>Report</b><br/>inputs, errors, versions"]
```

| Step | What happens |
|---|---|
| **Import** | NIfTI files and classic MRI DICOM series are read with their full geometry, checked with a second library and hashed. Units, reflections and shears that do not add up are refused, never guessed. |
| **Register** | Fiducials are refined to the marker centre and fitted to the phantom by weighted least squares, or RANSAC with refinement. A second MRI contrast is aligned by mutual information. |
| **Track** | A camera sees an ArUco board on the phantom. Each pose carries its reprojection error, uncertainty and age. Implausible poses and poses older than 250 ms are not used. |
| **Plan** | The target is carried through the chain into the robot's base frame, and MoveIt 2 plans a collision-checked approach. |
| **Execute** | The arm moves while its inputs are watched. A stop counts as done only when the robot confirms that it is at rest. |
| **Report** | Every result keeps its inputs, parameters, versions and hashes. A project reopens after a crash, and a movement is never resumed by itself. |

For a target in the image, the chain is one product of named transforms:

```math
p_{base} = T_{base \leftarrow camera}\; T_{camera \leftarrow board}\; T_{board \leftarrow phantom}\; T_{phantom \leftarrow image}\; A_{image \leftarrow voxel}\; p_{voxel}
```

### Architecture

Three separate processes, so that a failure in one is contained, and visible in the others:

```mermaid
flowchart LR
    S["<b>3D Slicer module</b><br/>panels, slices, 3D scene"]
    V["<b>Local service</b><br/>projects, jobs, tracking,<br/>navigation, validity"]
    B["<b>Robot bridge</b><br/>readiness, plans,<br/>motion, stop"]
    M["<b>MoveIt 2 and ros2_control</b><br/>UR5e, simulated hardware"]
    C["<b>Scientific core</b><br/>coordinates, registration, geometry"]
    S -- "HTTP, live events" --> V
    V -- "HTTP" --> B
    B -- "ROS 2" --> M
    V --> C
```

The core knows nothing about Slicer, ROS or the network. All traffic stays on the machine. [Architecture](docs/architecture.md) has the contracts between the parts.

<p align="center"><img src="docs/images/robot-plan.png" width="760" alt="The planned UR5e approach in RViz, drawn as a trail of arm positions above the phantom, with the table and the camera post"></p>
<p align="center"><sub>A planned approach in RViz. The table, phantom, marker plate, camera and post are all collision objects.</sub></p>

## Measured results

From the full benchmark. The limits were declared before the run, and the truth is the generator's own geometry, kept in files that the measured code never opens.

<!-- results:start -->
| Quantity | Measured | Limit | Cases |
| --- | ---: | ---: | --- |
| Coordinate algebra, largest error | 2.5e-15 m | 1e-9&nbsp;m | 170 checks |
| NIfTI against DICOM, largest landmark disagreement | 1.4e-08 m | 1e-6&nbsp;m | 12 checks |
| Injected flips, unit and calibration errors handled as expected | 19 of 19 | all | 14 errors, 5 controls |
| Point registration with 0.25 mm noise, median target error | 0.149 mm | 1.5&nbsp;mm | 20 seeds |
| Same with 20 % outliers, robust fit better than ordinary | 20 of 20 (median 0.201 against 4.370 mm) | all | 20 seeds |
| Image registration inside the capture range, median landmark error | 0.196 mm (max 0.402 mm) | 2&nbsp;mm | 10 pairs |
| Tracking on clean sequences, median error | 0.023 mm, 0.004° | 2&nbsp;mm,&nbsp;1° | 230 frames |
| Oldest tracking still accepted | 250 ms | 250&nbsp;ms | 129 frames, 7 losses in real time |
| Robot endpoint against the plan, largest error | 0.001 mm, 0.0001° | 1&nbsp;mm,&nbsp;1° | 15 motions |
| Pointer ray to target, largest distance | 0.001 mm | 1&nbsp;mm | 15 motions |
| Stale plans refused | 6 of 6 | all | changed target, registration, calibration, scene |
| Persistence and cancellation checks met | 29 of 29, 13 of 13 | all | service killed during a registration and during a motion |

**Failures are tested as carefully as successes.** Fifteen kinds of failure were injected in 30 variants into the running system: swapped fiducials, millimetres passed as metres, missing slices, hidden markers, a phantom that moves during a motion, a service killed in the middle of a job, a lost robot connection, damaged files. Each ended as declared beforehand. Over 20 stops during motion, the request was acknowledged in a median of 11 ms (at most 21 ms) and the arm was at rest after a median of 17 ms (at most 28 ms).

<table>
<tr>
<td width="50%"><img src="docs/images/chart-robust-registration.svg" alt="Error of the robust and the ordinary fit at held-out targets for 20 seeds with gross outliers; the robust error is lower for every seed"></td>
<td width="50%"><img src="docs/images/chart-tracking.svg" alt="Tracking error and accepted, rejected and dropped frames for twelve camera sequences"></td>
</tr>
<tr>
<td><b>With 20 % outliers</b>, the robust fit is better for all 20 seeds. Its median error is more than 20 times lower.</td>
<td><b>Tracking under stress.</b> Four clean sequences and eight difficult ones. When the markers are hidden throughout, no frame is accepted.</td>
</tr>
</table>

The robot rows compare the simulated arm with its own plan. End to end, from the image to the pointer, the pointer ray passed 0.70 mm and 0.42 mm from the designed position of the two targets in the recorded demonstration.
<!-- results:end -->

**Check it yourself.** The [benchmark report](artifacts/evidence/benchmark_report.md) shows every case, including those outside the supported range. The [evidence folder](artifacts/README.md) has the raw tables, the environment and the verification logs, and [Evaluation](docs/evaluation.md) explains how each number is obtained.

## Quick start

You need Ubuntu 22.04, native or in WSL2 on Windows. No GPU, scanner, camera or robot is required.

```bash
git clone https://github.com/vishnurvt/cortexnav.git && cd cortexnav
sudo scripts/install_system_deps.sh   # ROS 2 Humble, MoveIt 2, UR packages, Xvfb
scripts/dev/fetch_slicer.sh           # 3D Slicer into ~/opt
make bootstrap                        # Python environment and ROS workspace
make demo                             # the whole workflow, with Slicer and RViz
```

| Command | What it does |
|---|---|
| `make demo` | Runs the whole workflow, in Slicer when there is a display and headless otherwise |
| `cortexnav demo --interactive --keep-running` | Leaves the windows open, so that you can carry on by hand |
| `cortexnav doctor` | Says what is missing on this machine and how to fix it |
| `make verify` | Runs every check: lint, types, five test levels, quick benchmark and demo |
| `make benchmark BENCHMARK_MODE=full` | Repeats every measurement above |

The [walkthrough](docs/walkthrough.md) goes through the same workflow step by step. The robot stack also runs in a [container](docker/robot/README.md).

## Engineering

- **Five test levels, with the real programs.** 2,625 unit, 422 integration, 96 robot, 34 system and 28 Slicer tests run against the real service, the real MoveIt stack and the real 3D Slicer. [CI](.github/workflows/ci.yml) runs all five levels on every push; only the combined Slicer and robot demo is left to a workstation.
- **Truth kept apart.** The product never reads a ground-truth file, and tests enforce it.
- **Work that can be cancelled.** Scientific jobs run in their own processes. Cancelling one ends real work, and a crash leaves an honest record.
- **Reproducible inputs.** Images and camera frames are generated from versioned manifests with fixed seeds. The Python dependencies are locked with hashes.
- **Readable contracts.** The [service](interfaces/service_v1.json) and the [robot bridge](interfaces/robot_bridge_v1.yaml) each have an OpenAPI document, and both are tested against it.

### Written here, and built on

Written for this project: the typed frame and unit system, the point registration and its quality checks, the acceptance rules around the image registration, the tracking validity model, the rules for what an edit makes invalid, the job and project engine, the robot bridge with its confirmed stop, the Slicer workflow, and the phantom, failure and benchmark suites.

It stands on excellent open source and does not claim its algorithms:

| Used for | Library |
|---|---|
| Image display, markups, 3D scene, desktop application | [3D Slicer](https://www.slicer.org) |
| Image registration components: metric, optimiser, resampling | [SimpleITK](https://simpleitk.org) |
| Marker detection and pose from points | [OpenCV](https://opencv.org) |
| Motion planning, controllers, robot description | [MoveIt 2](https://moveit.ai), [ros2_control](https://control.ros.org), Universal Robots' ROS 2 packages |
| File formats | [NiBabel](https://nipy.org/nibabel), [pydicom](https://pydicom.github.io) |
| Service and command line | FastAPI, Uvicorn, Pydantic, Typer |

## Roadmap

The full chain works in simulation today. The next steps move it closer to real data and real hardware:

- [ ] **Real images.** Measure registration on scans of a physical phantom with known landmarks
- [ ] **Real camera.** Calibrate and evaluate a physical camera; the capture interface is already there
- [ ] **Richer robot simulation.** Add dynamics and controller behaviour to the kinematic UR5e
- [ ] **More formats.** Enhanced multi-frame and JPEG-compressed DICOM
- [ ] **Wider registration.** Larger starting rotations between contrasts, and scans that cut the object
- [ ] **More platforms.** Newer Ubuntu and ROS 2 releases

[Scope and roadmap](docs/roadmap.md) sets out, area by area, what is covered today and what comes next.

## Documentation

| Start here | |
|---|---|
| [Walkthrough](docs/walkthrough.md) | From import to the saved report |
| [Architecture](docs/architecture.md) | The processes, the contracts and the storage |
| [Coordinate conventions](docs/coordinate-conventions.md) | Frames, units and the transform chain |
| [Evaluation](docs/evaluation.md) | What is measured, and how |
| [Developer guide](docs/developer-guide.md) | Set-up, tests, adding a source |

The [documentation index](docs/README.md) lists the rest: registration, tracking, navigation, robot, service and Slicer module.

## Contributing, citing and licence

Contributions are welcome; [CONTRIBUTING.md](CONTRIBUTING.md) has the set-up and the rules of the code base. To cite CortexNav, use the "Cite this repository" button or [CITATION.cff](CITATION.cff).

Apache-2.0, see [LICENSE](LICENSE). Dependencies keep their own licences.
