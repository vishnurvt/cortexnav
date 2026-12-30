#!/usr/bin/env bash
# Run every acceptance level in order and record what happened.
#
# Usage: scripts/verify.sh [--only LEVEL]... [--list] [--evidence DIR] [--levels FILE]
#
#   --only LEVEL    run only this level; may be repeated. The log says the run was partial.
#   --list          print the levels, their prerequisites and their exact commands, and
#                   whether each prerequisite is met now. Runs nothing and writes nothing.
#                   --dry-run is the same.
#   --evidence DIR  where the log goes (default artifacts/evidence, or CORTEXNAV_EVIDENCE_DIR)
#   --levels FILE   another level definition (default scripts/verify/levels.sh)
#
# Every level ends with one of three statuses:
#   passed   every command of the level exited with 0
#   failed   a command exited with another code; the level's later commands are not run
#   blocked  a prerequisite is missing (no ROS 2, no Slicer binary, no virtual display, ...)
#            or a command reported that itself with exit code 69. The reason is recorded.
# No level is left out without a status, and a later level still runs after an earlier one
# failed or was blocked.
#
# Written: <evidence>/verification.log with each exact command, its start and end, its exit
# code and its status, and <evidence>/verification/<level>.log with each level's output.
# The evidence folder is tracked, so the home directory and the checkout path are replaced
# by ~ and <repository> in everything written there.
#
# Exit codes: 0 every level passed; 1 at least one level failed; 69 nothing failed but at
# least one level is blocked; 64 wrong command line.
set -uo pipefail

# shellcheck source=scripts/verify/env.sh
. "$(dirname "${BASH_SOURCE[0]}")/verify/env.sh"

EXIT_FAILED=1
EXIT_USAGE=64
EXIT_BLOCKED=69
ROS_SETUP="${CORTEXNAV_ROS_SETUP:-/opt/ros/humble/setup.bash}"

# Replace the checkout path, the home directory and the user's pytest folder in a stream.
escape_pattern() { printf '%s' "$1" | sed 's/[][\\.*^$/]/\\&/g'; }
SCRUB=(
  -e "s/$(escape_pattern "$CX_ROOT")/<repository>/g"
  -e "s/$(escape_pattern "$HOME")/~/g"
  -e 's#/tmp/pytest-of-[^/ ]*#/tmp/pytest-of-<user>#g'
)
scrub() { sed -u "${SCRUB[@]}"; }

usage() {
  echo "error: $*" >&2
  sed -n '2,/^set /p' "${BASH_SOURCE[0]}" | sed -n 's/^# \{0,1\}//p' >&2
  exit "$EXIT_USAGE"
}

# ----------------------------------------------------------------------------------------
# Level definitions
# ----------------------------------------------------------------------------------------

LEVEL_IDS=()
declare -A LEVEL_TITLE LEVEL_REQUIRES LEVEL_STEPS
current_level=""

level() {
  [ "$#" -eq 2 ] || usage "level needs an id and a title"
  [ -z "${LEVEL_TITLE[$1]:-}" ] || usage "level '$1' is defined twice"
  current_level="$1"
  LEVEL_IDS+=("$1")
  LEVEL_TITLE[$1]="$2"
  LEVEL_REQUIRES[$1]=""
  LEVEL_STEPS[$1]=""
}

requires() {
  [ -n "$current_level" ] || usage "requires before the first level"
  LEVEL_REQUIRES[$current_level]+="$*"$'\n'
}

# Commands are kept shell-quoted, one per line, so the log shows exactly what was run and
# the line can be pasted into a shell.
step() {
  [ -n "$current_level" ] || usage "step before the first level"
  local quoted
  quoted="$(printf '%q ' "$@")"
  LEVEL_STEPS[$current_level]+="${quoted% }"$'\n'
}

# ----------------------------------------------------------------------------------------
# Prerequisites: print the reason and return 1 when one is missing
# ----------------------------------------------------------------------------------------

missing() {
  local kind="$1" argument="${2:-}"
  case "$kind" in
    venv)
      [ -x "$CORTEXNAV_VENV/bin/python" ] && return 1
      echo "the Python environment is missing at $CORTEXNAV_VENV; run 'make bootstrap'"
      ;;
    ros)
      [ -f "$ROS_SETUP" ] && return 1
      echo "ROS 2 Humble not found: $ROS_SETUP does not exist; run 'sudo scripts/install_system_deps.sh'"
      ;;
    workspace)
      [ -f "$CORTEXNAV_ROS_PREFIX/install/setup.bash" ] && return 1
      echo "the robot workspace is not built at $CORTEXNAV_ROS_PREFIX; run 'scripts/robot_build.sh'"
      ;;
    slicer)
      local found
      found="$( (. "$CX_ROOT/scripts/slicer_env.sh" && slicer_resolve) 2>&1 >/dev/null)" && return 1
      found="${found#blocked: }"
      echo "${found:-Slicer not found}"
      ;;
    program)
      command -v "$argument" >/dev/null 2>&1 && return 1
      echo "the program '$argument' is not installed"
      ;;
    cortexnav-command)
      [ -x "$CORTEXNAV_VENV/bin/cortexnav" ] &&
        PYTHONDONTWRITEBYTECODE=1 "$CORTEXNAV_VENV/bin/cortexnav" "$argument" --help >/dev/null 2>&1 &&
        return 1
      echo "this build has no 'cortexnav $argument' command yet"
      ;;
    *)
      echo "unknown prerequisite '$kind' in the level definition"
      ;;
  esac
  return 0
}

# ----------------------------------------------------------------------------------------
# Clocks: wall time for display, the raw monotonic clock for durations
# ----------------------------------------------------------------------------------------

utc_now() { date -u +%Y-%m-%dT%H:%M:%SZ; }

monotonic_ms() {
  if command -v python3 >/dev/null 2>&1; then
    python3 -c 'import time; print(time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) // 1000000)'
  else
    awk '{printf "%d\n", $1 * 1000}' /proc/uptime
  fi
}

seconds_between() { awk -v a="$1" -v b="$2" 'BEGIN {printf "%.1f", (b - a) / 1000}'; }

# ----------------------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------------------

only=()
list=0
evidence="${CORTEXNAV_EVIDENCE_DIR:-artifacts/evidence}"
levels_file="$CX_ROOT/scripts/verify/levels.sh"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --only) [ "$#" -ge 2 ] || usage "--only needs a level"; only+=("$2"); shift 2 ;;
    --list | --dry-run) list=1; shift ;;
    --evidence) [ "$#" -ge 2 ] || usage "--evidence needs a folder"; evidence="$2"; shift 2 ;;
    --levels) [ "$#" -ge 2 ] || usage "--levels needs a file"; levels_file="$2"; shift 2 ;;
    -h | --help) sed -n '2,/^set /p' "${BASH_SOURCE[0]}" | sed -n 's/^# \{0,1\}//p'; exit 0 ;;
    *) usage "unknown argument '$1'" ;;
  esac
done
[ -f "$levels_file" ] || usage "the level definition '$levels_file' does not exist"
levels_file="$(realpath -- "$levels_file")"
case "$evidence" in /*) ;; *) evidence="$PWD/$evidence" ;; esac

cd "$CX_ROOT" || exit "$EXIT_USAGE"
# shellcheck disable=SC1090
. "$levels_file"
[ "${#LEVEL_IDS[@]}" -gt 0 ] || usage "the level definition '$levels_file' defines no level"

selected=()
if [ "${#only[@]}" -eq 0 ]; then
  selected=("${LEVEL_IDS[@]}")
else
  for wanted in "${only[@]}"; do
    [ -n "${LEVEL_TITLE[$wanted]:-}" ] || usage "unknown level '$wanted'; the levels are: ${LEVEL_IDS[*]}"
  done
  # Selected levels keep the order of the definition.
  for id in "${LEVEL_IDS[@]}"; do
    for wanted in "${only[@]}"; do
      [ "$id" = "$wanted" ] && selected+=("$id") && break
    done
  done
fi

if [ "$list" -eq 1 ]; then
  for id in "${selected[@]}"; do
    echo "$id: ${LEVEL_TITLE[$id]}"
    while IFS= read -r requirement; do
      [ -n "$requirement" ] || continue
      # shellcheck disable=SC2086
      if reason="$(missing $requirement)"; then
        echo "    requires $requirement: missing ($reason)"
      else
        echo "    requires $requirement: met"
      fi
    done <<<"${LEVEL_REQUIRES[$id]}"
    while IFS= read -r command; do
      [ -n "$command" ] && echo "    $ $command"
    done <<<"${LEVEL_STEPS[$id]}"
  done
  exit 0
fi

# ----------------------------------------------------------------------------------------
# The run
# ----------------------------------------------------------------------------------------

mkdir -p "$evidence/verification" || exit "$EXIT_USAGE"
log="$evidence/verification.log"
partial="no"
[ "${#selected[@]}" -eq "${#LEVEL_IDS[@]}" ] || partial="yes (--only ${only[*]})"
{
  echo "CortexNav verification"
  echo "started_utc: $(utc_now)"
  echo "host: $(uname -srm)"
  echo "level_definition: $levels_file"
  echo "levels: ${selected[*]}"
  echo "partial_run: $partial"
  echo "durations: seconds on the raw monotonic clock; start and end are UTC wall time"
} | scrub >"$log"

declare -A RESULT REASON DURATION
run_started="$(monotonic_ms)"

run_level() {
  local id="$1" output="$evidence/verification/$1.log" status="passed" reason="" code
  local started ended step_started requirement command
  started="$(monotonic_ms)"
  : >"$output"
  printf '\n== %s: %s\n' "$id" "${LEVEL_TITLE[$id]}"
  printf '\n== level: %s (%s)\n' "$id" "${LEVEL_TITLE[$id]}" | scrub >>"$log"

  while IFS= read -r requirement; do
    [ -n "$requirement" ] || continue
    # shellcheck disable=SC2086
    if reason="$(missing $requirement)"; then
      status="blocked"
      echo "prerequisite: $requirement: missing" >>"$log"
      break
    fi
    echo "prerequisite: $requirement: met" >>"$log"
    reason=""
  done <<<"${LEVEL_REQUIRES[$id]}"

  if [ "$status" = "passed" ]; then
    while IFS= read -r command; do
      [ -n "$command" ] || continue
      echo "$ $command"
      {
        echo "command: $command"
        echo "start_utc: $(utc_now)"
      } | scrub >>"$log"
      step_started="$(monotonic_ms)"
      eval "$command" </dev/null 2>&1 | scrub | tee -a "$output"
      code="${PIPESTATUS[0]}"
      {
        echo "end_utc: $(utc_now)"
        echo "duration_s: $(seconds_between "$step_started" "$(monotonic_ms)")"
        echo "exit_code: $code"
      } >>"$log"
      if [ "$code" -eq 0 ]; then
        echo "status: passed" >>"$log"
        continue
      fi
      if [ "$code" -eq "$EXIT_BLOCKED" ]; then
        status="blocked"
        reason="$(grep -m 1 '^blocked: ' "$output" | sed 's/^blocked: //')"
        reason="${reason:-the command reported a missing prerequisite (exit code 69)}"
      else
        status="failed"
        reason="exit code $code from: $command"
      fi
      echo "status: $status" >>"$log"
      break
    done <<<"${LEVEL_STEPS[$id]}"
  fi

  ended="$(monotonic_ms)"
  RESULT[$id]="$status"
  REASON[$id]="$reason"
  DURATION[$id]="$(seconds_between "$started" "$ended")"
  {
    echo "level_status: $status"
    [ -z "$reason" ] || echo "reason: $reason"
    echo "level_duration_s: ${DURATION[$id]}"
    echo "output: verification/$id.log"
  } | scrub >>"$log"
  echo "-- $id: $status${reason:+ ($reason)}"
}

for id in "${selected[@]}"; do
  run_level "$id"
done

passed=0 failed=0 blocked=0
for id in "${selected[@]}"; do
  case "${RESULT[$id]}" in
    passed) passed=$((passed + 1)) ;;
    failed) failed=$((failed + 1)) ;;
    blocked) blocked=$((blocked + 1)) ;;
  esac
done
if [ "$failed" -gt 0 ]; then
  exit_code="$EXIT_FAILED"
elif [ "$blocked" -gt 0 ]; then
  exit_code="$EXIT_BLOCKED"
else
  exit_code=0
fi

summary() {
  printf '\n== summary\n'
  printf '%-12s  %-8s  %10s  %s\n' "level" "status" "seconds" "reason"
  for id in "${selected[@]}"; do
    printf '%-12s  %-8s  %10s  %s\n' "$id" "${RESULT[$id]}" "${DURATION[$id]}" "${REASON[$id]}"
  done
  echo "passed: $passed, failed: $failed, blocked: $blocked"
  echo "partial_run: $partial"
  echo "finished_utc: $(utc_now)"
  echo "total_duration_s: $(seconds_between "$run_started" "$(monotonic_ms)")"
  echo "exit_code: $exit_code"
}
summary | scrub | tee -a "$log"
echo "log: $log"
exit "$exit_code"
