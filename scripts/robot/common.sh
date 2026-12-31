#!/usr/bin/env bash
# Shared settings for the robot scripts. Source this file; do not execute it.
#
# It resolves the repository root, loads the optional untracked .env.local, and defines
# the paths and the ROS 2 environment every robot script uses.

CX_ROBOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CX_REPO_ROOT="$(cd "$CX_ROBOT_DIR/../.." && pwd)"

# Values already present in the environment win over .env.local.
if [ -f "$CX_REPO_ROOT/.env.local" ]; then
  while IFS='=' read -r cx_key cx_value; do
    cx_value="${cx_value%$'\r'}"
    case "$cx_key" in
      CORTEXNAV_ROS_PREFIX|CORTEXNAV_HOME)
        if [ -z "${!cx_key:-}" ]; then export "$cx_key=$cx_value"; fi ;;
    esac
  done < "$CX_REPO_ROOT/.env.local"
  unset cx_key cx_value
fi

export CORTEXNAV_ROS_PREFIX="${CORTEXNAV_ROS_PREFIX:-$CX_REPO_ROOT/ros2_ws}"
export CORTEXNAV_HOME="${CORTEXNAV_HOME:-$HOME/.local/share/cortexnav}"

CX_ROS_DISTRO_SETUP="/opt/ros/humble/setup.bash"
CX_RUN_DIR="$CORTEXNAV_HOME/run"
CX_LOG_DIR="$CORTEXNAV_HOME/logs"
CX_ROBOT_STATE_FILE="$CX_RUN_DIR/robot_stack.env"
CX_ROBOT_PID_FILE="$CX_RUN_DIR/robot_stack.pid"
CX_BRIDGE_HOST="127.0.0.1"
CX_BRIDGE_PORT_DEFAULT=8766

# ROS 2 uses the system Python. Leave any active virtual environment so that neither the
# build nor the nodes pick up its interpreter.
cx_leave_virtualenv() {
  if [ -n "${VIRTUAL_ENV:-}" ]; then
    PATH="$(printf '%s' "$PATH" | tr ':' '\n' | grep -v -x -F "$VIRTUAL_ENV/bin" | paste -sd ':' -)"
    export PATH
    unset VIRTUAL_ENV PYTHONHOME
    hash -r 2>/dev/null || true
  fi
}

# Source ROS 2 Humble only (enough to build).
cx_source_ros_base() {
  cx_leave_virtualenv
  if [ ! -f "$CX_ROS_DISTRO_SETUP" ]; then
    echo "ROS 2 Humble was not found at $CX_ROS_DISTRO_SETUP." >&2
    echo "Install it first (see docs/robot.md), then run this script again." >&2
    return 1
  fi
  set +u
  # shellcheck disable=SC1090
  . "$CX_ROS_DISTRO_SETUP"
  set -u
}

# Source ROS 2 Humble and the built CortexNav workspace, and pin the network settings.
cx_source_ros_workspace() {
  cx_source_ros_base || return 1
  local setup="$CORTEXNAV_ROS_PREFIX/install/setup.bash"
  if [ ! -f "$setup" ]; then
    echo "The robot workspace is not built: $setup is missing." >&2
    echo "Run scripts/robot_build.sh first." >&2
    return 1
  fi
  set +u
  # shellcheck disable=SC1090
  . "$setup"
  set -u
  export ROS_LOCALHOST_ONLY=1
  export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
}

# A process that has exited but was not collected by its parent keeps an entry in state Z.
# In a container without an init process that entry can stay for good. It runs nothing and
# no signal removes it, so none of the checks below counts it as alive.

# True when the process with this PID exists and has not exited.
cx_pid_alive() {
  [ -n "${1:-}" ] && [ -n "$(ps -o stat= -p "$1" 2>/dev/null | awk '$1 !~ /^Z/')" ]
}

# The running processes of a process group: PID, group, state and command line.
cx_group_members() {
  ps -eo pid=,pgid=,stat=,args= | awk -v g="$1" '$2 == g && $3 !~ /^Z/'
}

# True when any running process is left in this process group.
cx_group_alive() {
  [ -n "${1:-}" ] && [ -n "$(cx_group_members "$1")" ]
}

# Start time of a process in clock ticks since boot (field 22 of /proc/<pid>/stat), which
# together with the PID identifies one process for the lifetime of the machine.
cx_start_ticks() {
  [ -r "/proc/$1/stat" ] || return 1
  # The command name (field 2) may contain spaces; cut after its closing parenthesis.
  sed 's/^.*) //' "/proc/$1/stat" | awk '{print $20}'
}

# True when the process group still belongs to the stack recorded with these start ticks:
# either its leader is alive with the recorded start time, or the leader has gone and only
# its former members remain in the session it created.
cx_group_owned() {
  local pgid="$1" ticks="$2"
  if cx_pid_alive "$pgid"; then
    [ -n "$ticks" ] && [ "$(cx_start_ticks "$pgid" 2>/dev/null)" = "$ticks" ]
    return
  fi
  # Leader gone: the remaining members must all be in the session the leader created.
  [ -z "$(ps -eo pgid=,sid=,stat= | awk -v g="$pgid" '$1 == g && $2 != g && $3 !~ /^Z/')" ]
}

# True when the recorded stack is still running.
cx_stack_running() {
  local pgid="$1" ticks="$2"
  [ -n "$pgid" ] && cx_group_alive "$pgid" && cx_group_owned "$pgid" "$ticks"
}

# True when something listens on 127.0.0.1:<port>.
cx_port_in_use() {
  (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null
}

# Print the body of GET /v1/health, or fail.
cx_health() {
  /usr/bin/python3 - "$1" <<'PY'
import sys
import urllib.request

try:
    with urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/v1/health", timeout=3) as response:
        sys.stdout.write(response.read().decode("utf-8"))
except Exception:
    sys.exit(1)
PY
}

# Read a JSON document on standard input and print one field (dotted path).
cx_json_field() {
  /usr/bin/python3 -c '
import json
import sys

try:
    value = json.load(sys.stdin)
    for key in sys.argv[1].split("."):
        value = value[key]
except Exception:
    sys.exit(1)
if isinstance(value, bool):
    print("true" if value else "false")
elif isinstance(value, list):
    for item in value:
        print("  - " + str(item))
else:
    print(value)
' "$1"
}

# Remove build folders that CMake configured for the sources of another checkout. CMake
# refuses to use them once that folder is gone, and would otherwise build its sources.
cx_drop_foreign_builds() {
  local cache home sources
  sources="$(realpath -m "$CX_REPO_ROOT/ros2_ws/src")"
  for cache in "$1"/*/CMakeCache.txt; do
    [ -f "$cache" ] || continue
    home="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$cache")"
    case "$(realpath -m "${home:-/}")/" in
      "$sources"/*) ;;
      *)
        echo "robot_build: $(basename "$(dirname "$cache")") was configured from ${home:-an unknown folder}; building it afresh"
        rm -rf "$(dirname "$cache")"
        ;;
    esac
  done
}
