#!/usr/bin/env bash
# Start 3D Slicer for a person, or stop the one this script started.
#
#   scripts/slicer_up.sh [--display wslg|xvfb] [--module-path DIR]... [--module NAME]
#   scripts/slicer_up.sh --stop
#   scripts/slicer_up.sh --status      exit 0 when running, 3 when not
#
#   --display wslg    (default) the desktop session in DISPLAY (:0 when unset)
#   --display xvfb    a private 1920x1080 virtual screen with software OpenGL
#   --module-path DIR add a scripted module directory; may be repeated
#   --module NAME     open this module once Slicer is up
#
# One instance is managed at a time. Its process record is $CORTEXNAV_HOME/run/slicer.pid and
# its log is under $CORTEXNAV_HOME/logs/. The user's own Slicer settings apply.
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/slicer_env.sh"

READY_TIMEOUT_S=120
run_directory="$CORTEXNAV_HOME/run"
record="$run_directory/slicer.pid"

usage() {
  echo "error: $*" >&2
  sed -n '2,/^set /p' "${BASH_SOURCE[0]}" | sed -n 's/^# \{0,1\}//p' >&2
  exit "$SLICER_EXIT_USAGE"
}

# The record has one "name pid start_time" line per process group. The start time makes sure that
# a reused PID is never mistaken for ours.
recorded_pid() {
  local name pid started
  [ -f "$record" ] || return 1
  while read -r name pid started; do
    if [ "$name" = "$1" ] && [ -n "$started" ] && [ "$(slicer_start_time "$pid")" = "$started" ]; then
      echo "$pid"
      return 0
    fi
  done <"$record"
  return 1
}

stop_recorded() {
  local name pid stopped=1
  for name in slicer xvfb; do
    if pid="$(recorded_pid "$name")"; then
      slicer_kill_group "$pid"
      [ "$name" != slicer ] || stopped=0
    fi
  done
  rm -f "$record"
  return "$stopped"
}

display=wslg module="" action=start
module_paths=()
while [ $# -gt 0 ]; do
  case "$1" in
    --display | --module-path | --module)
      [ $# -ge 2 ] || usage "$1 needs a value"
      case "$1" in
        --display) display="$2" ;;
        --module-path) module_paths+=("$2") ;;
        --module) module="$2" ;;
      esac
      shift 2
      ;;
    --stop) action=stop; shift ;;
    --status) action=status; shift ;;
    *) usage "unknown argument $1" ;;
  esac
done
[[ "$display" = xvfb || "$display" = wslg ]] || usage "--display must be xvfb or wslg"

case "$action" in
  stop)
    if stop_recorded; then echo "Slicer stopped"; else echo "Slicer was not running"; fi
    exit 0
    ;;
  status)
    if pid="$(recorded_pid slicer)"; then echo "Slicer is running (PID $pid)"; exit 0; fi
    echo "Slicer is not running"
    exit 3
    ;;
esac

if pid="$(recorded_pid slicer)"; then
  echo "error: Slicer is already running (PID $pid); stop it with scripts/slicer_up.sh --stop" >&2
  exit 1
fi
stop_recorded || true # clears a stale record and a virtual screen left behind by a closed Slicer

slicer_resolve
slicer_require setsid realpath
mkdir -p "$run_directory" "$CORTEXNAV_HOME/logs"
log="$CORTEXNAV_HOME/logs/slicer-$(date +%Y%m%dT%H%M%S).log"

arguments=(--no-splash)
if [ ${#module_paths[@]} -gt 0 ]; then
  resolved=()
  for path in "${module_paths[@]}"; do
    [ -d "$path" ] || usage "module path not found: $path"
    resolved+=("$(realpath "$path")")
  done
  arguments+=(--additional-module-paths "${resolved[@]}")
fi

slicer_clean_environment
if [ "$display" = xvfb ]; then
  slicer_use_software_gl
  unset WAYLAND_DISPLAY
  slicer_start_xvfb 1920x1080 "$CORTEXNAV_HOME/logs/slicer-xvfb.log" || exit 1
  echo "xvfb $XVFB_PID $(slicer_start_time "$XVFB_PID")" >>"$record"
else
  export DISPLAY="${DISPLAY:-:0}"
fi

ready="$run_directory/slicer.ready"
rm -f "$ready"
export CORTEXNAV_SLICER_READY_FILE="$ready" CORTEXNAV_SLICER_MODULE="$module"
export PYTHONDONTWRITEBYTECODE=1
setsid "$SLICER_BIN" "${arguments[@]}" \
  --python-script "$CORTEXNAV_ROOT/scripts/slicer/announce_ready.py" >"$log" 2>&1 </dev/null &
slicer_pid=$!
sleep 0.2 # setsid has replaced itself with Slicer by now; the start time does not change
echo "slicer $slicer_pid $(slicer_start_time "$slicer_pid")" >>"$record"

deadline=$(($(slicer_uptime) + READY_TIMEOUT_S))
while [ ! -s "$ready" ]; do
  if ! kill -0 "$slicer_pid" 2>/dev/null || [ "$(slicer_uptime)" -ge "$deadline" ]; then
    echo "error: Slicer did not come up; end of $log:" >&2
    tail -n 30 "$log" >&2
    stop_recorded
    exit 1
  fi
  sleep 0.2
done
state="$(cat "$ready")"
rm -f "$ready"
echo "Slicer is running on $DISPLAY (PID $slicer_pid), log: $log"
if [ "$state" != ready ]; then
  echo "error: $state; Slicer was left running" >&2
  exit 1
fi
