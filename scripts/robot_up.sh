#!/usr/bin/env bash
# Start the CortexNav robot stack (ros2_control mock hardware, MoveIt 2, the bridge node
# and the HTTP adapter) and wait until GET /v1/health reports ready.
#
# Usage: scripts/robot_up.sh [--rviz] [--headless-display] [--domain N] [--port N] [--timeout S]
#
#   --rviz              also start RViz on the current display (WSLg or X11)
#   --headless-display  start RViz on a private Xvfb display with software rendering
#   --domain N          ROS_DOMAIN_ID (default 77; the tests use 78)
#   --port N            HTTP adapter port on 127.0.0.1 (default 8766)
#   --timeout S         seconds to wait for readiness (default 120)
#
# The process group and PID are recorded under $CORTEXNAV_HOME/run, logs go to
# $CORTEXNAV_HOME/logs. Only scripts/robot_down.sh stops what this script started.
#
# Exit codes: 0 ready, 1 failed to become ready, 2 usage, 3 already running.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/robot/common.sh
. "$HERE/robot/common.sh"

rviz=false
headless=false
domain=77
port="$CX_BRIDGE_PORT_DEFAULT"
timeout_s=120

usage() { sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

while [ "$#" -gt 0 ]; do
  case "$1" in
    --rviz) rviz=true ;;
    --headless-display) rviz=true; headless=true ;;
    --domain) domain="${2:?--domain needs a number}"; shift ;;
    --port) port="${2:?--port needs a number}"; shift ;;
    --timeout) timeout_s="${2:?--timeout needs seconds}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "robot_up: unknown argument '$1'" >&2; usage >&2; exit 2 ;;
  esac
  shift
done
for value in "$domain" "$port" "$timeout_s"; do
  case "$value" in
    ''|*[!0-9]*) echo "robot_up: --domain, --port and --timeout take whole numbers" >&2; exit 2 ;;
  esac
done
if [ "$domain" -gt 101 ]; then
  echo "robot_up: ROS_DOMAIN_ID must be between 0 and 101" >&2
  exit 2
fi

mkdir -p "$CX_RUN_DIR" "$CX_LOG_DIR"

# Refuse to start twice.
if [ -f "$CX_ROBOT_STATE_FILE" ]; then
  # shellcheck disable=SC1090
  . "$CX_ROBOT_STATE_FILE"
  if cx_stack_running "${ROBOT_STACK_PGID:-}" "${ROBOT_STACK_START_TICKS:-}"; then
    echo "robot_up: the robot stack is already running (process group $ROBOT_STACK_PGID," >&2
    echo "robot_up: domain ${ROBOT_STACK_DOMAIN:-?}, port ${ROBOT_STACK_PORT:-?}). Stop it with scripts/robot_down.sh." >&2
    exit 3
  fi
  echo "robot_up: removing the record of a stack that is no longer running"
  rm -f "$CX_ROBOT_STATE_FILE" "$CX_ROBOT_PID_FILE"
fi

cx_source_ros_workspace

if cx_port_in_use "$port"; then
  echo "robot_up: 127.0.0.1:$port is already in use by a process this script did not start." >&2
  echo "robot_up: free the port or choose another with --port." >&2
  exit 1
fi

display_note="none"
xvfb_display=""
if [ "$rviz" = true ]; then
  if [ "$headless" = true ]; then
    for candidate in 97 98 99 96 95 94; do
      if [ ! -e "/tmp/.X${candidate}-lock" ] && [ ! -e "/tmp/.X11-unix/X${candidate}" ]; then
        xvfb_display=":${candidate}"
        break
      fi
    done
    if [ -z "$xvfb_display" ]; then
      echo "robot_up: no free X display number for Xvfb" >&2
      exit 1
    fi
    display_note="xvfb $xvfb_display"
  else
    if [ -z "${DISPLAY:-}" ]; then
      echo "robot_up: --rviz needs a display, but DISPLAY is not set. Use --headless-display instead." >&2
      exit 1
    fi
    display_note="$DISPLAY"
  fi
fi

stamp="$(date +%Y%m%d-%H%M%S)"
log_file="$CX_LOG_DIR/robot_stack_${stamp}.log"
export ROS_LOG_DIR="$CX_LOG_DIR/ros"
mkdir -p "$ROS_LOG_DIR"

# The stack runs in its own session, so its process group contains exactly what was
# started here: Xvfb (if any), ros2 launch and every node.
CX_UP_PIDFILE="$CX_ROBOT_PID_FILE" CX_UP_XVFB="$xvfb_display" CX_UP_RVIZ="$rviz" \
CX_UP_DOMAIN="$domain" CX_UP_PORT="$port" \
setsid bash -c '
  echo "$$" > "$CX_UP_PIDFILE"
  export ROS_LOCALHOST_ONLY=1
  export ROS_DOMAIN_ID="$CX_UP_DOMAIN"
  export PYTHONUNBUFFERED=1
  export RCUTILS_COLORIZED_OUTPUT=0
  if [ -n "$CX_UP_XVFB" ]; then
    Xvfb "$CX_UP_XVFB" -screen 0 1600x1000x24 -nolisten tcp &
    export DISPLAY="$CX_UP_XVFB"
    export LIBGL_ALWAYS_SOFTWARE=1
    # One drawing thread: software rendering otherwise takes the processors that tracking
    # and planning need on a small machine.
    export LP_NUM_THREADS="${LP_NUM_THREADS:-1}"
    export QT_QPA_PLATFORM=xcb
    unset WAYLAND_DISPLAY
    for _ in $(seq 1 50); do
      [ -e "/tmp/.X11-unix/X${CX_UP_XVFB#:}" ] && break
      sleep 0.1
    done
  elif [ "$CX_UP_RVIZ" = true ]; then
    export QT_QPA_PLATFORM=xcb
  fi
  exec ros2 launch mri_robot_bringup robot.launch.py \
    "rviz:=$CX_UP_RVIZ" "domain:=$CX_UP_DOMAIN" "http_port:=$CX_UP_PORT"
' > "$log_file" 2>&1 < /dev/null &

# Wait for the session leader to record its PID.
pgid=""
for _ in $(seq 1 50); do
  if [ -s "$CX_ROBOT_PID_FILE" ]; then
    pgid="$(cat "$CX_ROBOT_PID_FILE")"
    break
  fi
  sleep 0.1
done
if [ -z "$pgid" ] || ! cx_pid_alive "$pgid"; then
  echo "robot_up: the launch process did not start. Log: $log_file" >&2
  tail -n 40 "$log_file" >&2 || true
  rm -f "$CX_ROBOT_PID_FILE"
  exit 1
fi

{
  echo "ROBOT_STACK_PGID=$pgid"
  echo "ROBOT_STACK_START_TICKS=$(cx_start_ticks "$pgid")"
  echo "ROBOT_STACK_DOMAIN=$domain"
  echo "ROBOT_STACK_PORT=$port"
  echo "ROBOT_STACK_RVIZ=$rviz"
  echo "ROBOT_STACK_DISPLAY=${xvfb_display:-${DISPLAY:-}}"
  echo "ROBOT_STACK_HEADLESS=$headless"
  echo "ROBOT_STACK_LOG=$log_file"
  echo "ROBOT_STACK_STARTED=$stamp"
} > "$CX_ROBOT_STATE_FILE"
ln -sfn "$log_file" "$CX_LOG_DIR/robot_stack.log"

echo "robot_up: started process group $pgid (domain $domain, port $port, display $display_note)"
echo "robot_up: log $log_file"
echo "robot_up: waiting up to ${timeout_s} s for http://$CX_BRIDGE_HOST:$port/v1/health to report ready"

deadline=$(( $(date +%s) + timeout_s ))
health=""
while :; do
  if ! cx_pid_alive "$pgid"; then
    echo "robot_up: FAILED. The launch process exited before the stack was ready." >&2
    tail -n 60 "$log_file" >&2 || true
    "$HERE/robot_down.sh" >/dev/null 2>&1 || true
    exit 1
  fi
  health="$(cx_health "$port" || true)"
  if [ "$(printf '%s' "$health" | cx_json_field ready)" = "true" ]; then
    break
  fi
  if [ "$(date +%s)" -ge "$deadline" ]; then
    echo "robot_up: FAILED. The stack did not become ready within ${timeout_s} s." >&2
    if [ -n "$health" ]; then
      echo "robot_up: last health report gave these reasons:" >&2
      printf '%s' "$health" | cx_json_field not_ready_reasons >&2
    else
      echo "robot_up: the HTTP adapter never answered on port $port." >&2
    fi
    echo "robot_up: last log lines:" >&2
    tail -n 60 "$log_file" >&2 || true
    "$HERE/robot_down.sh" >&2 || true
    exit 1
  fi
  sleep 0.5
done

echo "robot_up: ready. Backend: $(printf '%s' "$health" | cx_json_field backend.hardware_plugin)"
