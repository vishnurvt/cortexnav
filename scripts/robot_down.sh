#!/usr/bin/env bash
# Stop the robot stack that scripts/robot_up.sh started, and nothing else.
#
# Usage: scripts/robot_down.sh
#
# The stack is identified by the process group recorded in $CORTEXNAV_HOME/run. The group
# leader's start time is compared with the recorded one, so a reused PID is never
# signalled. The group gets SIGINT, then SIGTERM, then SIGKILL, each only if needed.
#
# Exit codes: 0 stopped or nothing to stop, 1 processes were left behind.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/robot/common.sh
. "$HERE/robot/common.sh"

if [ ! -f "$CX_ROBOT_STATE_FILE" ]; then
  echo "robot_down: no robot stack is recorded as running; nothing to stop"
  rm -f "$CX_ROBOT_PID_FILE"
  exit 0
fi

# shellcheck disable=SC1090
. "$CX_ROBOT_STATE_FILE"
pgid="${ROBOT_STACK_PGID:-}"

# Signal the group only while it is provably the one robot_up.sh started.
owned() {
  cx_group_alive "$pgid" && cx_group_owned "$pgid" "${ROBOT_STACK_START_TICKS:-}"
}

wait_gone() {
  local seconds="$1"
  local end=$(( $(date +%s) + seconds ))
  while cx_group_alive "$pgid"; do
    [ "$(date +%s)" -ge "$end" ] && return 1
    sleep 0.2
  done
  return 0
}

if [ -z "$pgid" ] || ! cx_group_alive "$pgid"; then
  echo "robot_down: the recorded stack (process group ${pgid:-?}) is not running"
elif ! owned; then
  echo "robot_down: process group $pgid is not the stack that robot_up.sh started; leaving it alone" >&2
else
  echo "robot_down: stopping process group $pgid (domain ${ROBOT_STACK_DOMAIN:-?}, port ${ROBOT_STACK_PORT:-?})"
  kill -INT -- "-$pgid" 2>/dev/null || true
  if ! wait_gone 20; then
    echo "robot_down: still running after SIGINT; sending SIGTERM"
    kill -TERM -- "-$pgid" 2>/dev/null || true
    if ! wait_gone 10; then
      echo "robot_down: still running after SIGTERM; sending SIGKILL"
      kill -KILL -- "-$pgid" 2>/dev/null || true
      wait_gone 5 || true
    fi
  fi
fi

if [ -n "$pgid" ] && cx_group_alive "$pgid" && cx_group_owned "$pgid" "${ROBOT_STACK_START_TICKS:-}"; then
  echo "robot_down: FAILED. These processes of the stack are still running:" >&2
  ps -eo pid=,pgid=,args= | awk -v g="$pgid" '$2 == g' >&2
  exit 1
fi

if [ "${ROBOT_STACK_HEADLESS:-false}" = true ] && [ -n "${ROBOT_STACK_DISPLAY:-}" ]; then
  # Xvfb was killed with the group; remove the lock files it could not clean up itself.
  number="${ROBOT_STACK_DISPLAY#:}"
  if ! pgrep -f "Xvfb :${number} " >/dev/null 2>&1; then
    rm -f "/tmp/.X${number}-lock" "/tmp/.X11-unix/X${number}" 2>/dev/null || true
  fi
fi

rm -f "$CX_ROBOT_STATE_FILE" "$CX_ROBOT_PID_FILE"
echo "robot_down: stopped; no process of the stack is left"
