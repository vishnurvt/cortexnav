#!/usr/bin/env bash
# Run a Python script inside a real 3D Slicer with its main window shown.
#
#   scripts/slicer_run_script.sh <script.py> [options] [-- args...]
#
#   --display xvfb|wslg   xvfb (default): private virtual screen, software OpenGL
#                         wslg: the desktop session in DISPLAY (:0 when unset)
#   --timeout S           kill this Slicer after S seconds (default 180)
#   --module-path DIR     add a scripted module directory; may be repeated
#   --size WxH            main window size, and the screen size under Xvfb (default 1920x1080)
#   --log FILE            log file (default: a new file under $CORTEXNAV_HOME/logs)
#
# The script gets its arguments in sys.argv[1:] and can `import slicer_harness`. It must end by
# calling slicer_harness.finish(status). Exit status:
#   the script's status   when it called finish()
#   1                     on an uncaught Python exception, or if Slicer exited without finish()
#   64 / 69 / 124         bad usage / blocked: a prerequisite is missing / timed out
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/slicer_env.sh"

usage() {
  echo "error: $*" >&2
  sed -n '2,/^set /p' "${BASH_SOURCE[0]}" | sed -n 's/^# \{0,1\}//p' >&2
  exit "$SLICER_EXIT_USAGE"
}

script="" display=xvfb timeout_s=180 size="${CORTEXNAV_RECORDING_SIZE:-1920x1080}" log=""
module_paths=() script_args=()
while [ $# -gt 0 ]; do
  case "$1" in
    --display | --timeout | --module-path | --size | --log)
      [ $# -ge 2 ] || usage "$1 needs a value"
      case "$1" in
        --display) display="$2" ;;
        --timeout) timeout_s="$2" ;;
        --module-path) module_paths+=("$2") ;;
        --size) size="$2" ;;
        --log) log="$2" ;;
      esac
      shift 2
      ;;
    --) shift; script_args=("$@"); break ;;
    -*) usage "unknown option $1" ;;
    *) [ -z "$script" ] || usage "more than one script given; put its arguments after --"
       script="$1"; shift ;;
  esac
done
[ -n "$script" ] || usage "no script given"
[ -f "$script" ] || usage "script not found: $script"
[[ "$timeout_s" =~ ^[1-9][0-9]*$ ]] || usage "--timeout must be a whole number of seconds"
[[ "$size" =~ ^[1-9][0-9]*x[1-9][0-9]*$ ]] || usage "--size must look like 1920x1080"
[[ "$display" = xvfb || "$display" = wslg ]] || usage "--display must be xvfb or wslg"
script="$(realpath "$script")"

slicer_resolve
slicer_require setsid realpath

run_dir="$(mktemp -d "${TMPDIR:-/tmp}/cortexnav-slicer.XXXXXX")"
if [ -z "$log" ]; then
  mkdir -p "$CORTEXNAV_HOME/logs"
  log="$CORTEXNAV_HOME/logs/slicer-$(basename "$script" .py)-$(date +%Y%m%dT%H%M%S)-$$.log"
fi
mkdir -p "$(dirname "$log")"
log="$(realpath "$log")"
: >"$log"

XVFB_PID="" slicer_pid=""
cleanup() {
  trap - EXIT INT TERM HUP
  slicer_kill_group "$slicer_pid"
  slicer_kill_group "$XVFB_PID"
  rm -rf "$run_dir"
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM HUP

slicer_clean_environment
if [ "$display" = xvfb ]; then
  slicer_use_software_gl
  # Slicer's Qt only has the X11 plugin; a visible Wayland socket must not influence it.
  unset WAYLAND_DISPLAY
  if [ -n "${CORTEXNAV_RECORDING_DISPLAY:-}" ]; then
    export DISPLAY="$CORTEXNAV_RECORDING_DISPLAY"
  else
    slicer_start_xvfb "$size" "$run_dir/xvfb.log" || exit 1
  fi
else
  [ -z "${CORTEXNAV_RECORDING_DISPLAY:-}" ] || usage "a recording needs --display xvfb"
  export DISPLAY="${DISPLAY:-:0}"
fi

arguments=(--testing --no-splash)
if [ ${#module_paths[@]} -gt 0 ]; then
  resolved=()
  for path in "${module_paths[@]}"; do
    [ -d "$path" ] || usage "module path not found: $path"
    resolved+=("$(realpath "$path")")
  done
  arguments+=(--additional-module-paths "${resolved[@]}")
fi

# Arguments travel in a file, NUL separated, so that Slicer cannot take them for its own options.
: >"$run_dir/args"
[ ${#script_args[@]} -eq 0 ] || printf '%s\0' "${script_args[@]}" >"$run_dir/args"
export CORTEXNAV_SLICER_RUN_DIR="$run_dir" CORTEXNAV_SLICER_SCRIPT="$script"
export CORTEXNAV_SLICER_WINDOW_SIZE="$size" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
CORTEXNAV_SLICER_LAUNCH_UPTIME="$(cut -d " " -f 1 /proc/uptime)"
export CORTEXNAV_SLICER_LAUNCH_UPTIME

echo "Slicer: $SLICER_BIN" >&2
echo "display: $display ($DISPLAY), log: $log" >&2
# Slicer gets its own process group, so the timeout reaches its launcher, the application and
# any helper processes, and nothing else.
setsid "$SLICER_BIN" "${arguments[@]}" \
  --python-script "$CORTEXNAV_ROOT/scripts/slicer/bootstrap.py" >>"$log" 2>&1 </dev/null &
slicer_pid=$!

# Uncaught exceptions, written by slicer_harness.fail().
append_failure() {
  [ ! -s "$run_dir/failure" ] || cat "$run_dir/failure" >>"$log"
}

# One second more, because the clock counts whole seconds.
deadline=$(($(slicer_uptime) + timeout_s + 1))
while kill -0 "$slicer_pid" 2>/dev/null; do
  if [ "$(slicer_uptime)" -ge "$deadline" ]; then
    slicer_kill_group "$slicer_pid"
    append_failure
    echo "error: Slicer did not finish within ${timeout_s} s and was stopped" | tee -a "$log" >&2
    exit "$SLICER_EXIT_TIMEOUT"
  fi
  sleep 0.2
done
wait "$slicer_pid"
slicer_status=$?
append_failure

if [ ! -s "$run_dir/status" ]; then
  echo "error: Slicer exited with status $slicer_status but the script never called finish()" |
    tee -a "$log" >&2
  [ "$slicer_status" -ne 0 ] || slicer_status=1
  exit "$slicer_status"
fi
script_status="$(cat "$run_dir/status")"
if [ "$script_status" -eq 0 ] && [ "$slicer_status" -ne 0 ]; then
  echo "error: the script succeeded but Slicer exited with status $slicer_status" |
    tee -a "$log" >&2
  exit "$slicer_status"
fi
if [ "$script_status" -ne 0 ]; then
  echo "error: the script finished with status $script_status; end of the log:" >&2
  tail -n 40 "$log" >&2
fi
exit "$script_status"
