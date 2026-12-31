# CortexNav robot stack: UR5e on ros2_control mock hardware, MoveIt 2, the bridge node and
# the loopback HTTP adapter, without a display.
#
# Build from the repository root:
#   docker build -f docker/robot/Dockerfile -t cortexnav-robot:humble .
#
# The apt packages are pinned to the versions the stack was developed and tested with
# (taken from dpkg-query on that machine). If the ROS apt repository no longer serves one
# of them the build stops with apt's "version not found" message; see README.md here.
#
# The image contains ur_description only. The driver for physical UR robots is not
# installed, and the robot description declares mock hardware and nothing else.
FROM ros:humble-ros-base

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential=12.9ubuntu3 \
      cmake=3.22.1-1ubuntu1.22.04.2 \
      procps=2:3.3.17-6ubuntu2.1 \
      python3-colcon-common-extensions=0.3.0-100 \
      python3-numpy=1:1.21.5-1ubuntu22.04.1 \
      python3-yaml=5.4.1-1ubuntu1 \
      python3-venv=3.10.6-1~22.04.1 \
      python3-pip=22.0.2+dfsg-1ubuntu0.7 \
      ros-humble-ament-cmake-gtest=1.3.15-1jammy.20261031.122400 \
      ros-humble-ament-lint-auto=0.12.15-1jammy.20261031.122345 \
      ros-humble-controller-manager=2.54.4-1jammy.20261110.114722 \
      ros-humble-controller-manager-msgs=2.54.4-1jammy.20261105.205808 \
      ros-humble-hardware-interface=2.54.4-1jammy.20261110.113147 \
      ros-humble-joint-state-broadcaster=2.54.1-1jammy.20261110.120247 \
      ros-humble-joint-trajectory-controller=2.54.1-1jammy.20261110.120319 \
      ros-humble-moveit-core=2.5.10-1jammy.20261110.124105 \
      ros-humble-moveit-kinematics=2.5.10-1jammy.20261110.141806 \
      ros-humble-moveit-planners-ompl=2.5.10-1jammy.20261110.140309 \
      ros-humble-moveit-ros-move-group=2.5.10-1jammy.20261110.143145 \
      ros-humble-moveit-ros-planning=2.5.10-1jammy.20261110.134113 \
      ros-humble-moveit-ros-planning-interface=2.5.10-1jammy.20261123.222430 \
      ros-humble-moveit-ros-visualization=2.5.10-1jammy.20261123.223552 \
      ros-humble-moveit-simple-controller-manager=2.5.10-1jammy.20261110.132958 \
      ros-humble-random-numbers=2.0.5-1jammy.20261031.123736 \
      ros-humble-rmw-cyclonedds-cpp=1.3.6-1jammy.20261105.210505 \
      ros-humble-robot-state-publisher=3.0.3-2jammy.20261110.103121 \
      ros-humble-rosgraph-msgs=1.2.3-1jammy.20261105.210615 \
      ros-humble-rviz2=11.2.30-1jammy.20261123.221330 \
      ros-humble-srdfdom=2.0.7-1jammy.20261105.230455 \
      ros-humble-tf2-eigen=0.25.24-1jammy.20261110.114518 \
      ros-humble-tinyxml2-vendor=0.7.7-1jammy.20261031.125044 \
      ros-humble-ur-description=2.16.0-1jammy.20261123.222715 \
      ros-humble-urdf=2.6.1-1jammy.20261101.101445 \
      ros-humble-xacro=2.1.1-1jammy.20261031.125215 \
 && rm -rf /var/lib/apt/lists/*

# Build output and run-time state live outside the source tree, as on a workstation.
ENV CORTEXNAV_ROS_PREFIX=/opt/cortexnav/ros \
    CORTEXNAV_HOME=/var/lib/cortexnav \
    CORTEXNAV_TEST_VENV=/opt/cortexnav/venv \
    ROS_LOCALHOST_ONLY=1 \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

RUN useradd --create-home --shell /bin/bash cortexnav \
 && mkdir -p /opt/cortexnav /var/lib/cortexnav /srv/cortexnav \
 && chown -R cortexnav:cortexnav /opt/cortexnav /var/lib/cortexnav /srv/cortexnav
USER cortexnav
WORKDIR /srv/cortexnav

# The tests talk to the stack over HTTP only. Their interpreter is a virtual environment,
# never the system Python that ROS uses. It holds exactly the versions of requirements.lock,
# because the tests build their scenes and approach poses with the navigation core.
COPY --chown=cortexnav:cortexnav requirements.lock ./
RUN python3 -m venv "$CORTEXNAV_TEST_VENV" \
 && "$CORTEXNAV_TEST_VENV/bin/pip" install --no-cache-dir --require-hashes -r requirements.lock

COPY --chown=cortexnav:cortexnav pyproject.toml ./
COPY --chown=cortexnav:cortexnav ros2_ws/src ros2_ws/src
COPY --chown=cortexnav:cortexnav fixtures/manifests fixtures/manifests
COPY --chown=cortexnav:cortexnav src/mri_robot_core src/mri_robot_core
COPY --chown=cortexnav:cortexnav src/mri_robot_tracking src/mri_robot_tracking
COPY --chown=cortexnav:cortexnav scripts/robot scripts/robot
COPY --chown=cortexnav:cortexnav scripts/robot_build.sh scripts/robot_up.sh scripts/robot_down.sh scripts/
COPY --chown=cortexnav:cortexnav interfaces/robot_bridge_v1.yaml interfaces/
COPY --chown=cortexnav:cortexnav tests/robot tests/robot
COPY --chown=cortexnav:cortexnav tests/unit/conftest.py tests/unit/conftest.py
COPY --chown=cortexnav:cortexnav tests/unit/robot_adapter tests/unit/robot_adapter
COPY --chown=cortexnav:cortexnav docker/robot/entrypoint.sh /usr/local/bin/cortexnav-robot

# The workspace build installs fixtures/manifests/workcell_default.json as the start-up
# scene. The adapter's Python modules are then tested without a running stack.
RUN bash scripts/robot_build.sh && bash scripts/robot/unit_tests.sh \
 && PYTHONPATH=/srv/cortexnav/src "$CORTEXNAV_TEST_VENV/bin/python" \
      -m pytest tests/unit/robot_adapter -q

# The adapter listens on 127.0.0.1 inside the container. It is not published; reach it
# from the container itself (the "test" command does) or share the host's network
# namespace explicitly (see README.md).
# `ros2 launch` ends its processes in order on SIGINT, which is what Ctrl+C sends.
STOPSIGNAL SIGINT
ENTRYPOINT ["/usr/local/bin/cortexnav-robot"]
CMD ["up"]
