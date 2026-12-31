# Documentation

New here? Read the [walkthrough](walkthrough.md) first, then [architecture](architecture.md). The [README](../README.md) has the overview and the measured results.

## Use it

| Page | What it answers |
|---|---|
| [Walkthrough](walkthrough.md) | How do I get from an image to a finished motion and a saved report? |
| [Slicer module](slicer-module.md) | What does each part of the panel and the 3D view show? |
| [Robot container](../docker/robot/README.md) | How do I run the robot stack without installing ROS? |

## Understand it

| Page | What it answers |
|---|---|
| [Architecture](architecture.md) | Which processes run, who owns what, and what are the contracts between them? |
| [Coordinate conventions](coordinate-conventions.md) | How are frames, units and transforms named, and how are mistakes caught? |
| [Registration](registration.md) | How are image and phantom aligned, and what does each error figure mean? |
| [Camera tracking](tracking.md) | How does an image become a pose, and when may that pose be used? |
| [Navigation](navigation.md) | How does a target become an approach, and what makes a plan invalid? |
| [Robot stack](robot.md) | How does the simulated UR5e plan, move and stop? |

## Check it

| Page | What it answers |
|---|---|
| [Benchmark report](../artifacts/evidence/benchmark_report.md) | What was measured, case by case? |
| [Evaluation](evaluation.md) | How is it measured, and how is the truth kept away from the code under test? |
| [Evidence bundle](../artifacts/README.md) | What is in each results file, and how is it regenerated? |
| [Data provenance](data-provenance.md) | Where does every image come from, and which formats are read? |
| [Scope and roadmap](roadmap.md) | What is covered today, and what comes next? |

## Build on it

| Page | What it answers |
|---|---|
| [Developer guide](developer-guide.md) | How do I set it up, test it, or add an image format or camera? |
| [Service](service.md), [live routes](service-live.md) | Which HTTP routes are there, and how do they behave? |
| [Slicer runtime](slicer-runtime.md) | How is the real 3D Slicer started, tested and recorded? |
| [Interface design](../DESIGN.md) | Which design rules does the interface follow? |
| [Contributing](../CONTRIBUTING.md) | What are the rules of the code base? |
| [Changelog](../CHANGELOG.md) | What changed in each version? |

The figures in [images](images/) are cut from the recorded demonstration or taken from the benchmark report in `artifacts/evidence`.
