# Changelog

Versions follow [Semantic Versioning](https://semver.org).

## 0.1.0 - 2026-12-31

First public release: the whole chain from an MRI scan to a simulated UR5e approach.

### Included

- **Import** of NIfTI and classic single-frame MRI DICOM with full geometry, a second-library check and structured refusals.
- **Registration** from fiducials (weighted least squares, RANSAC with refinement) with error at independent points, and of a second MRI contrast by mutual information.
- **Tracking** of an ArUco board in synthetic or replayed camera images, with uncertainty, plausibility and age rules.
- **Navigation** from an image target to an external standoff pose, with a validity model that refuses outdated plans and stops motions.
- **Robot stack**: UR5e on ros2_control mock hardware, MoveIt 2 planning with collision checks, and a stop that is confirmed at rest. Also available as a container.
- **3D Slicer module** covering the workflow from project to report.
- **Local service** with versioned projects, cancellable jobs, live events and recovery after a crash.
- **Command line**: `cortexnav doctor`, `demo`, `import`, `register`, `tracking`, `serve`, `benchmark` and more.
- **Evidence**: 18 acceptance gates, 15 injected failure scenarios in 30 variants, and a benchmark report with every case.

The project is research software and not a medical device. [Scope and roadmap](docs/roadmap.md) says what is covered and what comes next.
