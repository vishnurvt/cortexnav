#!/usr/bin/env bash
# Survey which pairs of robot links can collide, to maintain the disabled-collision list
# in ros2_ws/src/mri_robot_description/srdf/cortexnav_ur5e.srdf.
#
# Runs collision_pair_survey (mri_robot_bridge) on the processed robot description: random
# joint configurations inside the joint limits, MoveIt's collision checker for each one.
# The JSON report goes to standard output or to the given file. See docs/robot.md.
#
# Usage: scripts/robot/compute_disabled_collisions.sh [--trials N] [--seed S] [--output report.json]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/robot/common.sh
. "$HERE/common.sh"

trials=20000
seed=20260101
output=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --trials) trials="${2:?--trials needs a number}"; shift ;;
    --seed) seed="${2:?--seed needs a number}"; shift ;;
    --output) output="${2:?--output needs a file}"; shift ;;
    *) echo "compute_disabled_collisions: unknown argument '$1'" >&2; exit 2 ;;
  esac
  shift
done

cx_source_ros_workspace
share="$(ros2 pkg prefix --share mri_robot_description)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

xacro "$share/urdf/cortexnav_ur5e.urdf.xacro" > "$work/robot.urdf"
# Only the planning group matters here; no pair is disabled beforehand.
cat > "$work/groups.srdf" <<'SRDF'
<?xml version="1.0" encoding="UTF-8"?>
<robot name="cortexnav_ur5e">
  <group name="ur_manipulator">
    <chain base_link="base_link" tip_link="pointer_tip"/>
  </group>
</robot>
SRDF

if [ -n "$output" ]; then
  ros2 run mri_robot_bridge collision_pair_survey \
    --urdf "$work/robot.urdf" --srdf "$work/groups.srdf" --trials "$trials" --seed "$seed" > "$output"
  echo "compute_disabled_collisions: wrote $output" >&2
else
  ros2 run mri_robot_bridge collision_pair_survey \
    --urdf "$work/robot.urdf" --srdf "$work/groups.srdf" --trials "$trials" --seed "$seed"
fi
