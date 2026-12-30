#!/usr/bin/env bash
# Run the C++ unit tests of the bridge support library (JSON writer, hardware identity).
#
# Usage: scripts/robot/unit_tests.sh
#
# Needs a finished scripts/robot_build.sh. Starts no ROS process.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/robot/common.sh
. "$HERE/common.sh"

cx_source_ros_workspace
binary="$CORTEXNAV_ROS_PREFIX/build/mri_robot_bridge/test_bridge_support"
if [ ! -x "$binary" ]; then
  echo "unit_tests: $binary is missing; run scripts/robot_build.sh first." >&2
  exit 2
fi
exec "$binary"
