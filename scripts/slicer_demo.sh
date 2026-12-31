#!/usr/bin/env bash
# Open the windows of the interactive demonstration (cortexnav demo --interactive).
#
#   scripts/slicer_demo.sh screen WxH               start a private virtual screen; prints DISPLAY
#   scripts/slicer_demo.sh window DIR URL [WxH]     start Slicer with the module on DISPLAY;
#                                                   prints its PID
#
# DIR is where the demonstration and scripts/slicer_demo_driver.py exchange requests, URL the
# address of the service. With a size, Slicer gets a window of that size on a private screen and
# settings of its own; without one it opens as the user's own Slicer does.
#
# The processes are recorded in $CORTEXNAV_HOME/run/slicer.pid like those of slicer_up.sh, so
# "scripts/slicer_up.sh --stop" and "make down" stop them.
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/slicer_env.sh"

record="$CORTEXNAV_HOME/run/slicer.pid"
mkdir -p "$CORTEXNAV_HOME/run" "$CORTEXNAV_HOME/logs"

usage() {
  sed -n '2,/^set /p' "${BASH_SOURCE[0]}" | sed -n 's/^# \{0,1\}//p' >&2
  exit "$SLICER_EXIT_USAGE"
}

case "${1:-}" in
  screen)
    [[ "${2:-}" =~ ^[1-9][0-9]*x[1-9][0-9]*$ ]] || usage
    if bash "$CORTEXNAV_ROOT/scripts/slicer_up.sh" --status >/dev/null; then
      echo "error: Slicer already runs on this state directory; stop it with scripts/slicer_up.sh --stop" >&2
      exit 1
    fi
    bash "$CORTEXNAV_ROOT/scripts/slicer_up.sh" --stop >/dev/null # a screen left behind
    slicer_start_xvfb "$2" "$CORTEXNAV_HOME/logs/slicer-demo-xvfb.log" || exit 1
    echo "xvfb $XVFB_PID $(slicer_start_time "$XVFB_PID")" >>"$record"
    echo "$DISPLAY"
    ;;
  window)
    [ $# -ge 3 ] && [ -d "$2" ] || usage
    if bash "$CORTEXNAV_ROOT/scripts/slicer_up.sh" --status >/dev/null; then
      echo "error: Slicer already runs on this state directory; stop it with scripts/slicer_up.sh --stop" >&2
      exit 1
    fi
    slicer_resolve
    slicer_require setsid
    slicer_clean_environment
    polite=()
    arguments=(--no-splash --additional-module-paths "$CORTEXNAV_ROOT/slicer/MRIRobotWorkbench")
    if [ -n "${4:-}" ]; then
      slicer_use_software_gl
      unset WAYLAND_DISPLAY
      arguments+=(--testing)
      # Drawing without a graphics processor must not hold up the service and the tracking.
      export LP_NUM_THREADS="${LP_NUM_THREADS:-3}"
      polite=(nice -n 10)
    fi
    export CORTEXNAV_DEMO_EXCHANGE="$2" CORTEXNAV_SERVICE_URL="$3" CORTEXNAV_DEMO_WINDOW="${4:-}"
    export PYTHONDONTWRITEBYTECODE=1
    setsid "${polite[@]}" "$SLICER_BIN" "${arguments[@]}" \
      --python-script "$CORTEXNAV_ROOT/scripts/slicer_demo_driver.py" \
      >"$CORTEXNAV_HOME/logs/slicer-demo.log" 2>&1 </dev/null &
    pid=$!
    sleep 0.2 # setsid has replaced itself with Slicer by now; the start time does not change
    echo "slicer $pid $(slicer_start_time "$pid")" >>"$record"
    echo "$pid"
    ;;
  *) usage ;;
esac
