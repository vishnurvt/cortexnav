#!/usr/bin/env bash
# End the robot stack that scripts/robot_up.sh started abruptly, as a crash would: every
# process of its group gets SIGKILL and nothing is cleaned up. Run scripts/robot_down.sh
# afterwards to remove the record of the stack.
#
# Usage: tests/system/kill_robot_stack.sh
#
# Exit codes: 0 killed, 1 no stack of robot_up.sh is running.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/robot/common.sh
. "$HERE/../../scripts/robot/common.sh"

if [ ! -f "$CX_ROBOT_STATE_FILE" ]; then
  echo "kill_robot_stack: no robot stack is recorded as running" >&2
  exit 1
fi
# shellcheck disable=SC1090
. "$CX_ROBOT_STATE_FILE"
pgid="${ROBOT_STACK_PGID:-}"
if ! cx_stack_running "$pgid" "${ROBOT_STACK_START_TICKS:-}"; then
  echo "kill_robot_stack: the recorded stack (process group ${pgid:-?}) is not running" >&2
  exit 1
fi
kill -KILL -- "-$pgid"
end=$(( $(date +%s) + 10 ))
while cx_group_alive "$pgid"; do
  if [ "$(date +%s)" -ge "$end" ]; then
    echo "kill_robot_stack: processes of group $pgid are still running" >&2
    exit 1
  fi
  sleep 0.1
done
echo "kill_robot_stack: process group $pgid killed"
