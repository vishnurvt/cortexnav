#!/usr/bin/env bash
# Entry point of the robot stack image.
#
#   up [--domain N]   run the stack without a display in the foreground (default, domain 77)
#   test [args...]    start the stack on domain 78, run tests/robot against it, stop it
#   <command...>      run any other command with the ROS environment sourced
set -euo pipefail

cd /srv/cortexnav
mode="${1:-up}"
[ "$#" -gt 0 ] && shift

case "$mode" in
  up)
    domain=77
    if [ "${1:-}" = "--domain" ]; then
      domain="$2"
    fi
    exec bash scripts/robot/with_ros_env.sh --domain "$domain" \
      ros2 launch mri_robot_bringup robot.launch.py rviz:=false "domain:=$domain"
    ;;
  test)
    # The tests import the navigation core from the source tree.
    export PYTHONPATH="/srv/cortexnav/src${PYTHONPATH:+:$PYTHONPATH}"
    exec "$CORTEXNAV_TEST_VENV/bin/python" -m pytest tests/robot -q "$@"
    ;;
  *)
    exec bash scripts/robot/with_ros_env.sh "$mode" "$@"
    ;;
esac
