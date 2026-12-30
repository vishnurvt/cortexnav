# Robot stack container

`Dockerfile` builds the robot side of CortexNav on `ros:humble-ros-base`: the UR5e on
ros2_control mock hardware, MoveIt 2, the bridge node and the loopback HTTP adapter, with no
display. `docs/robot.md` describes the stack itself.

## Status

This image has not been built or run. The Docker engine was not running on the machine the
stack was developed on (`docker info` failed), and it was not started for this. Everything
below is therefore the intended use, not a tested procedure. The stack itself was built and
tested directly on Ubuntu 22.04 under WSL 2, with the same package versions the Dockerfile
pins.

## Build

From the repository root:

```bash
docker build -f docker/robot/Dockerfile -t cortexnav-robot:humble .
```

The build compiles the workspace with `scripts/robot_build.sh` and runs the C++ unit tests.
`Dockerfile.dockerignore` limits the build context to the files the image copies.

## Test

```bash
docker run --rm cortexnav-robot:humble test
```

This runs `python -m pytest tests/robot -q` inside the container. The test session starts
the stack on ROS domain 78, drives it through HTTP on the container's loopback interface,
and stops it again.

## Run

```bash
docker run --rm --name cortexnav-robot cortexnav-robot:humble
```

The stack runs in the foreground on ROS domain 77; stop it with `docker stop cortexnav-robot`.

The adapter binds to `127.0.0.1` inside the container, so publishing a port with `-p` does
not reach it. To use it from the host, share the host's network namespace on a Linux host:

```bash
docker run --rm --network host cortexnav-robot:humble
```

and read `http://127.0.0.1:8766/v1/health`. With host networking, ROS traffic stays on the
loopback interface (`ROS_LOCALHOST_ONLY=1`).

## Package versions

The apt packages are pinned to the versions installed on the development machine, read
with `dpkg-query -W`. The ROS apt repository keeps only the newest build of each package,
so a pin can stop resolving after the repository moves on. The build then fails at the
`apt-get install` step and names the package. To update the pins, install the packages on
an Ubuntu 22.04 machine, run the robot tests there, and copy the versions that
`dpkg-query -W -f '${Package}=${Version}\n' <packages>` prints.

The Python packages for the tests are pinned to the versions in `requirements.lock`.

## What is not in the image

- An X server. RViz is installed because the bringup package depends on it, but the entry
  point never starts it.
- The driver for physical UR robots is not installed. The robot description declares
  `mock_components/GenericSystem` and the stack refuses to become ready with anything else.
