#!/usr/bin/env bash
# Shared settings for every script that starts 3D Slicer. Source it; do not run it.
#
# After `slicer_resolve`, SLICER_BIN is the absolute path of a real executable. The search order is:
#   1. SLICER_BIN from the environment
#   2. SLICER_BIN from the repository's untracked .env.local
#   3. `Slicer` on PATH
#   4. the newest ~/opt/Slicer-*/Slicer
# A SLICER_BIN that is set but wrong is an error; it never falls through to another copy.

CORTEXNAV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Exit codes that belong to these scripts rather than to the program they start.
SLICER_EXIT_USAGE=64
SLICER_EXIT_BLOCKED=69
SLICER_EXIT_TIMEOUT=124

# Print the value of KEY from .env.local, or nothing.
_slicer_env_local() {
  local file="${CORTEXNAV_ENV_FILE:-$CORTEXNAV_ROOT/.env.local}"
  [ -f "$file" ] || return 0
  sed -n "s/^[[:space:]]*$1=//p" "$file" | tail -n 1 | tr -d '\r' | sed -e 's/^"\(.*\)"$/\1/' -e "s/^'\(.*\)'\$/\1/"
}

if [ -z "${CORTEXNAV_HOME:-}" ]; then
  CORTEXNAV_HOME="$(_slicer_env_local CORTEXNAV_HOME)"
  CORTEXNAV_HOME="${CORTEXNAV_HOME:-$HOME/.local/share/cortexnav}"
fi
export CORTEXNAV_HOME

slicer_blocked() {
  echo "blocked: $*" >&2
  exit "$SLICER_EXIT_BLOCKED"
}

slicer_resolve() {
  local configured="${SLICER_BIN:-$(_slicer_env_local SLICER_BIN)}"
  if [ -n "$configured" ]; then
    [ -f "$configured" ] && [ -x "$configured" ] ||
      slicer_blocked "Slicer not found: SLICER_BIN is '$configured', which is not an executable file. Correct SLICER_BIN in the environment or in .env.local."
    SLICER_BIN="$configured"
  elif command -v Slicer >/dev/null 2>&1; then
    SLICER_BIN="$(command -v Slicer)"
  else
    SLICER_BIN="$(find "$HOME/opt" -mindepth 2 -maxdepth 2 -path '*/Slicer-*/Slicer' -type f -executable 2>/dev/null | sort -V | tail -n 1)"
    [ -n "$SLICER_BIN" ] ||
      slicer_blocked "Slicer not found: set SLICER_BIN, put Slicer on PATH, or unpack a stable Linux build under ~/opt."
  fi
  export SLICER_BIN
}

slicer_require() {
  local tool
  for tool in "$@"; do
    command -v "$tool" >/dev/null 2>&1 || slicer_blocked "required program '$tool' is not installed."
  done
}

# Slicer carries its own Python, Qt and VTK. A sourced ROS workspace or an active virtual
# environment must not reach it through these variables.
slicer_clean_environment() {
  unset PYTHONPATH PYTHONHOME PYTHONSTARTUP VIRTUAL_ENV LD_LIBRARY_PATH LD_PRELOAD
  unset QT_PLUGIN_PATH QT_QPA_PLATFORM_PLUGIN_PATH QML2_IMPORT_PATH
}

# Select software OpenGL on an X server that has no GPU of its own. Under WSL, Mesa would
# otherwise choose the D3D12 driver even inside Xvfb, and images would depend on the host's GPU.
slicer_use_software_gl() {
  export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe
}

# Start a private Xvfb and set XVFB_PID and DISPLAY. $1 is WIDTHxHEIGHT, $2 a log file.
#
# The display number is chosen here instead of with -displayfd: under WSLg /tmp/.X11-unix is
# mounted read-only, and -displayfd then rejects every number in turn, while an explicit number
# works through the abstract socket.
slicer_start_xvfb() {
  local number _
  slicer_require Xvfb setsid
  for number in $(seq 90 189); do
    [ ! -e "/tmp/.X$number-lock" ] || continue
    ! grep -q "/tmp/.X11-unix/X$number\$" /proc/net/unix || continue
    # Its own session keeps a Ctrl-C meant for the calling script from ending it before Slicer.
    setsid Xvfb ":$number" -screen 0 "${1}x24" -nolisten tcp -noreset >"$2" 2>&1 </dev/null &
    XVFB_PID=$!
    for _ in $(seq 100); do
      kill -0 "$XVFB_PID" 2>/dev/null || break
      # The lock file names the server that owns the display, so a lost race is noticed.
      if grep -q "/tmp/.X11-unix/X$number\$" /proc/net/unix &&
        [ "$(tr -d '[:space:]' <"/tmp/.X$number-lock" 2>/dev/null)" = "$XVFB_PID" ]; then
        export DISPLAY=":$number"
        return 0
      fi
      sleep 0.1
    done
    slicer_kill_group "$XVFB_PID"
    XVFB_PID=""
  done
  echo "error: Xvfb did not start; the end of its last log follows" >&2
  tail -n 20 "$2" >&2
  return 1
}

# Whole seconds since boot. SECONDS follows the wall clock, which WSL steps when it resynchronises
# with Windows, and a timeout would then end early or late.
slicer_uptime() {
  local up _
  read -r up _ </proc/uptime
  echo "${up%.*}"
}

# Print the kernel start time of a process, which together with its PID identifies it for good.
slicer_start_time() {
  sed -e 's/^.*) //' "/proc/$1/stat" 2>/dev/null | cut -d ' ' -f 20
}

# Stop one process group that these scripts created: SIGTERM, then SIGKILL after 5 s.
slicer_kill_group() {
  local group="${1:-}" _
  [ -n "$group" ] || return 0
  kill -TERM -- "-$group" 2>/dev/null || return 0
  for _ in $(seq 50); do
    kill -0 -- "-$group" 2>/dev/null || return 0
    sleep 0.1
  done
  kill -KILL -- "-$group" 2>/dev/null || true
}
