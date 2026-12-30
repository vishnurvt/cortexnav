#!/usr/bin/env bash
# Install the system packages CortexNav needs on Ubuntu 22.04 (jammy):
# ROS 2 Humble, MoveIt 2, Universal Robots packages, and the libraries that
# 3D Slicer, RViz and the headless display tests depend on.
#
# Run as root:  sudo scripts/install_system_deps.sh
# Safe to re-run. It only adds apt sources and packages; it does not touch
# the system Python or any user configuration.
set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
  echo "error: run as root (sudo $0)" >&2
  exit 2
fi

. /etc/os-release
if [[ "${VERSION_CODENAME:-}" != "jammy" ]]; then
  echo "error: this script supports Ubuntu 22.04 (jammy); found ${PRETTY_NAME:-unknown}" >&2
  exit 3
fi

export DEBIAN_FRONTEND=noninteractive

apt-get update
apt-get install -y --no-install-recommends \
  ca-certificates curl gnupg lsb-release software-properties-common
add-apt-repository -y universe

# ROS 2 apt source. Prefer the packaged source (it carries key rotations);
# fall back to the published archive key.
if ! dpkg -s ros2-apt-source >/dev/null 2>&1 && [[ ! -f /etc/apt/sources.list.d/ros2.list ]]; then
  ver="$(curl -fsSL https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
        | grep -F '"tag_name"' | awk -F'"' '{print $4}' || true)"
  if [[ -n "${ver}" ]] && curl -fsSL -o /tmp/ros2-apt-source.deb \
      "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ver}/ros2-apt-source_${ver}.${VERSION_CODENAME}_all.deb"; then
    dpkg -i /tmp/ros2-apt-source.deb
  else
    curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
      -o /usr/share/keyrings/ros-archive-keyring.gpg
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu ${VERSION_CODENAME} main" \
      > /etc/apt/sources.list.d/ros2.list
  fi
fi

apt-get update

# Build tools and Python.
apt-get install -y \
  build-essential cmake git make rsync jq sqlite3 \
  python3-dev python3-pip python3-venv

# ROS 2 Humble, MoveIt 2, Universal Robots, ros2_control.
apt-get install -y \
  ros-humble-desktop \
  ros-humble-moveit \
  ros-humble-ur \
  ros-humble-ros2-control \
  ros-humble-ros2-controllers \
  ros-humble-rmw-cyclonedds-cpp \
  ros-humble-ament-cmake \
  ros-humble-launch-testing \
  ros-humble-launch-testing-ament-cmake \
  python3-colcon-common-extensions \
  python3-rosdep \
  python3-vcstool

# Virtual display, capture tools, and the shared libraries 3D Slicer and RViz
# load at runtime.
apt-get install -y \
  xvfb x11-utils x11-xserver-utils xdotool imagemagick ffmpeg mesa-utils \
  libgl1-mesa-dri libglu1-mesa libegl1 libopengl0 \
  libpulse-mainloop-glib0 libnss3 libasound2 libxtst6 libxrender1 \
  libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 \
  libxcb-render-util0 libxcb-xinerama0 libxcb-xkb1 libxcb-shape0 \
  libxkbcommon-x11-0 libxcb-cursor0 libfontconfig1 libdbus-1-3

echo "system dependencies installed"
dpkg-query -W -f='${Package} ${Version}\n' \
  ros-humble-desktop ros-humble-moveit ros-humble-ur \
  ros-humble-ros2-control ros-humble-ros2-controllers 2>/dev/null || true
