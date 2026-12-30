#!/usr/bin/env bash
# Print the processed URDF of the CortexNav robot on standard output.
#
# The text is produced the same way the launch file produces the robot_description
# parameter, so its SHA-256 equals the urdf_sha256 that GET /v1/robot_model reports for a
# stack built from the same sources.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/robot/common.sh
. "$HERE/common.sh"

cx_source_ros_workspace
share="$(ros2 pkg prefix --share mri_robot_description)"
exec /usr/bin/python3 -c '
import sys
import xacro

sys.stdout.write(xacro.process_file(sys.argv[1]).toxml())
' "$share/urdf/cortexnav_ur5e.urdf.xacro"
