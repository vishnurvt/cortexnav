#!/usr/bin/env bash
# Stop what this project started, and nothing else.
#
# Usage: scripts/down.sh
#
# Three things can be running, each with a record under CORTEXNAV_HOME:
#   the robot stack   run/robot_stack.env  stopped by scripts/robot_down.sh
#   3D Slicer         run/slicer.pid       stopped by scripts/slicer_up.sh --stop
#   the service       service.json         stopped here with SIGTERM
# A ROS 2, Slicer or service process without such a record was started by someone else and
# is never signalled. A record whose process is gone, or whose process id now belongs to
# another program, is left alone and reported.
#
# Exit codes: 0 everything recorded is stopped or nothing was running; 1 something is left.
set -uo pipefail

# shellcheck source=scripts/verify/env.sh
. "$(dirname "${BASH_SOURCE[0]}")/verify/env.sh"
cd "$CX_ROOT" || exit 1

SERVICE_STOP_TIMEOUT_S=30
left=0

echo "down: state directory $CORTEXNAV_HOME"

bash scripts/robot_down.sh || left=1
bash scripts/slicer_up.sh --stop || left=1

# Print the process id recorded in service.json, or nothing.
recorded_service_pid() {
  sed -n 's/.*"pid"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$1" 2>/dev/null | head -n 1
}

# True when the process is the CortexNav service: `python -m mri_robot_service` or
# `cortexnav serve`, judged by its argument list, not by a substring of it.
is_service() {
  local -a arguments=()
  local index
  [ -r "/proc/$1/cmdline" ] || return 1
  mapfile -d '' -t arguments <"/proc/$1/cmdline"
  for index in "${!arguments[@]}"; do
    case "${arguments[$index]}" in
      -m) [ "${arguments[$((index + 1))]:-}" = "mri_robot_service" ] && return 0 ;;
      cortexnav | */cortexnav) [ "${arguments[$((index + 1))]:-}" = "serve" ] && return 0 ;;
    esac
  done
  return 1
}

# True while the process exists and has not exited. A process that has exited but was not
# yet collected by its parent still has an entry; its state is Z.
still_running() {
  local state
  kill -0 "$1" 2>/dev/null || return 1
  state="$(sed 's/^.*) //' "/proc/$1/stat" 2>/dev/null | cut -d ' ' -f 1)"
  [ "$state" != "Z" ]
}

# Whole seconds since boot; not affected by a stepped wall clock.
uptime_s() {
  local up _
  read -r up _ </proc/uptime
  echo "${up%.*}"
}

runtime_file="$CORTEXNAV_HOME/service.json"
if [ ! -f "$runtime_file" ]; then
  echo "down: no service is recorded as running; nothing to stop"
else
  pid="$(recorded_service_pid "$runtime_file")"
  if [ -z "$pid" ] || ! still_running "$pid"; then
    echo "down: the recorded service (process ${pid:-?}) is not running"
  elif ! is_service "$pid"; then
    echo "down: process $pid is not the CortexNav service; leaving it alone" >&2
  else
    echo "down: stopping the service (process $pid)"
    kill -TERM "$pid" 2>/dev/null || true
    deadline=$(($(uptime_s) + SERVICE_STOP_TIMEOUT_S))
    while still_running "$pid" && [ "$(uptime_s)" -lt "$deadline" ]; do
      sleep 0.2
    done
    if still_running "$pid"; then
      echo "down: FAILED. The service (process $pid) is still running after ${SERVICE_STOP_TIMEOUT_S} s." >&2
      left=1
    else
      echo "down: the service has stopped"
    fi
  fi
fi

if [ "$left" -ne 0 ]; then
  echo "down: something this project started is still running; see the messages above" >&2
  exit 1
fi
echo "down: nothing this project started is left running"
