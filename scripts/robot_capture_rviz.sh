#!/usr/bin/env bash
# Save a screenshot of the RViz window of the running robot stack.
#
# Usage: scripts/robot_capture_rviz.sh <output.png>
#
# The stack must have been started by scripts/robot_up.sh with --rviz (the current display,
# for example WSLg) or --headless-display (a private Xvfb display with software rendering).
# The image is taken from the X server that RViz draws on: the pixels of the RViz window
# itself, not a rendering made for the purpose.
#
# Exit codes: 0 image written, 1 failed, 2 usage.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/robot/common.sh
. "$HERE/robot/common.sh"

if [ "$#" -ne 1 ]; then
  sed -n '2,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
  exit 2
fi
output="$1"
case "$output" in
  *.png) ;;
  *) echo "robot_capture_rviz: the output file must end in .png" >&2; exit 2 ;;
esac

if [ ! -f "$CX_ROBOT_STATE_FILE" ]; then
  echo "robot_capture_rviz: no robot stack is running. Start one with scripts/robot_up.sh --rviz." >&2
  exit 1
fi
# shellcheck disable=SC1090
. "$CX_ROBOT_STATE_FILE"
if ! cx_stack_running "${ROBOT_STACK_PGID:-}" "${ROBOT_STACK_START_TICKS:-}"; then
  echo "robot_capture_rviz: the recorded robot stack is no longer running." >&2
  exit 1
fi
if [ "${ROBOT_STACK_RVIZ:-false}" != true ] || [ -z "${ROBOT_STACK_DISPLAY:-}" ]; then
  echo "robot_capture_rviz: the stack was started without RViz. Restart it with --rviz or --headless-display." >&2
  exit 1
fi
for tool in xdotool import; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "robot_capture_rviz: '$tool' is needed (packages xdotool and imagemagick)." >&2
    exit 1
  fi
done

export DISPLAY="$ROBOT_STACK_DISPLAY"
mkdir -p "$(dirname "$output")"

# The RViz window is the visible window whose process belongs to the stack's process group.
find_window() {
  local window pid pgid
  for window in $(xdotool search --onlyvisible --name 'RViz' 2>/dev/null); do
    pid="$(xdotool getwindowpid "$window" 2>/dev/null || true)"
    [ -n "$pid" ] || continue
    pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')"
    if [ "$pgid" = "$ROBOT_STACK_PGID" ]; then
      echo "$window"
      return 0
    fi
  done
  return 1
}

window=""
for _ in $(seq 1 60); do
  if window="$(find_window)"; then
    break
  fi
  sleep 0.5
done
if [ -z "$window" ]; then
  echo "robot_capture_rviz: no RViz window of the stack was found on display $DISPLAY." >&2
  exit 1
fi

# Give the 3D view time to load meshes and draw the first frames.
sleep "${CORTEXNAV_RVIZ_SETTLE_S:-4}"
if [ "${ROBOT_STACK_HEADLESS:-false}" != true ]; then
  xdotool windowactivate "$window" >/dev/null 2>&1 || true
  sleep 0.5
fi

tmp="$(mktemp --suffix=.png)"
trap 'rm -f "$tmp"' EXIT
if ! import -window "$window" "$tmp" 2>/dev/null; then
  echo "robot_capture_rviz: the window could not be captured from display $DISPLAY." >&2
  exit 1
fi

# Refuse to report success for an empty frame.
colours="$(identify -format '%k' "$tmp" 2>/dev/null || echo 0)"
if [ "${colours:-0}" -lt 16 ]; then
  echo "robot_capture_rviz: the captured image is blank ($colours colours); RViz has not drawn yet." >&2
  exit 1
fi
mv "$tmp" "$output"
trap - EXIT
echo "robot_capture_rviz: wrote $output ($(identify -format '%wx%h' "$output"), display $DISPLAY)"
