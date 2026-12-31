#!/usr/bin/env bash
# Build the CortexNav ROS 2 workspace with colcon.
#
# Build, install and log directories live under CORTEXNAV_ROS_PREFIX, never inside the
# source tree.
#
# Usage: scripts/robot_build.sh [--clean] [extra colcon build arguments...]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/robot/common.sh
. "$HERE/robot/common.sh"

clean=0
extra=()
for arg in "$@"; do
  case "$arg" in
    --clean) clean=1 ;;
    -h|--help)
      sed -n '2,8p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 0 ;;
    *) extra+=("$arg") ;;
  esac
done

cx_source_ros_base

if [ "$clean" -eq 1 ]; then
  echo "robot_build: removing $CORTEXNAV_ROS_PREFIX/{build,install,log}"
  rm -rf "$CORTEXNAV_ROS_PREFIX/build" "$CORTEXNAV_ROS_PREFIX/install" "$CORTEXNAV_ROS_PREFIX/log"
fi
mkdir -p "$CORTEXNAV_ROS_PREFIX"
cx_drop_foreign_builds "$CORTEXNAV_ROS_PREFIX/build"

echo "robot_build: source  $CX_REPO_ROOT/ros2_ws/src"
echo "robot_build: prefix  $CORTEXNAV_ROS_PREFIX"

cd "$CX_REPO_ROOT"
set +e
colcon --log-base "$CORTEXNAV_ROS_PREFIX/log" build \
  --base-paths ros2_ws/src \
  --build-base "$CORTEXNAV_ROS_PREFIX/build" \
  --install-base "$CORTEXNAV_ROS_PREFIX/install" \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=/usr/bin/python3 \
  "${extra[@]}"
status=$?
set -e

if [ "$status" -ne 0 ]; then
  echo >&2
  echo "robot_build: FAILED (colcon exit $status)." >&2
  echo "robot_build: the error output of each failed package is printed above;" >&2
  echo "robot_build: full logs are under $CORTEXNAV_ROS_PREFIX/log/latest_build/<package>/stdout_stderr.log" >&2
  exit "$status"
fi
echo "robot_build: ok. Workspace installed at $CORTEXNAV_ROS_PREFIX/install"
