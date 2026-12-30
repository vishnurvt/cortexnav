#!/usr/bin/env bash
# Prepare a checkout for development: detect prerequisites, build the isolated Python
# environment from requirements.lock, build the ROS 2 workspace and record what was resolved.
#
# Usage: scripts/bootstrap.sh [--check] [--skip-python] [--skip-ros] [--rebuild-python]
#
#   --check           detect and report only; build nothing and write nothing
#   --skip-python     leave the Python environment as it is
#   --skip-ros        leave the ROS 2 workspace as it is
#   --rebuild-python  build the Python environment again even when it matches the lock
#
# What it touches: the three locations of scripts/verify/env.sh (all outside the repository
# tree by default), and the untracked .env.local, which is written only when it does not
# exist so that every script resolves the same locations. Building the Python environment
# installs the project in editable mode, which writes src/cortexnav.egg-info (ignored by
# Git); nothing else is written into the checkout. The only network use is pip installing
# the locked packages while that environment is built. It never uses sudo, never
# installs into the system Python and never changes shell start-up files. For what needs
# root or a download it prints the exact command and carries on.
#
# Exit codes: 0 everything the test levels need is present; 1 a build step failed;
# 64 wrong command line or a location inside the repository tree; 69 the builds that could
# run have finished, but a prerequisite this script cannot install is still missing.
set -uo pipefail

# shellcheck source=scripts/verify/env.sh
. "$(dirname "${BASH_SOURCE[0]}")/verify/env.sh"

check_only=0 skip_python=0 skip_ros=0 rebuild_python=0
for argument in "$@"; do
  case "$argument" in
    --check) check_only=1 ;;
    --skip-python) skip_python=1 ;;
    --skip-ros) skip_ros=1 ;;
    --rebuild-python) rebuild_python=1 ;;
    -h | --help) sed -n '2,/^set /p' "${BASH_SOURCE[0]}" | sed -n 's/^# \{0,1\}//p'; exit 0 ;;
    *) echo "error: unknown argument '$argument' (see --help)" >&2; exit 64 ;;
  esac
done

cd "$CX_ROOT" || exit 64
ROS_SETUP="${CORTEXNAV_ROS_SETUP:-/opt/ros/humble/setup.bash}"
ROS_SHARE="$(dirname "$ROS_SETUP")/share"
missing=()
instructions=()

say() { printf '%s\n' "$*"; }
found() { printf '  [present] %s: %s\n' "$1" "$2"; }
absent() {
  printf '  [missing] %s: %s\n' "$1" "$2"
  missing+=("$1")
  case " ${instructions[*]:-} " in *" $3 "*) ;; *) instructions+=("$3") ;; esac
}

SYSTEM="system-packages"
SLICER="slicer-download"

# ----------------------------------------------------------------------------------------
say "CortexNav bootstrap"
say "locations (environment, then .env.local, then the default):"
say "  CORTEXNAV_VENV=$CORTEXNAV_VENV"
say "  CORTEXNAV_ROS_PREFIX=$CORTEXNAV_ROS_PREFIX"
say "  CORTEXNAV_HOME=$CORTEXNAV_HOME"
for name in CORTEXNAV_VENV CORTEXNAV_ROS_PREFIX CORTEXNAV_HOME; do
  if cx_inside_repository "${!name}"; then
    echo "error: $name=${!name} is inside the repository tree." >&2
    echo "Environments, build output and runtime state stay outside it. Set $name to a" >&2
    echo "folder elsewhere in .env.local (for example under your home directory)." >&2
    exit 64
  fi
done

# ----------------------------------------------------------------------------------------
say "prerequisites:"
if [ -r /etc/os-release ]; then
  # shellcheck disable=SC1091
  release="$(. /etc/os-release && printf '%s' "${PRETTY_NAME:-unknown}")"
  codename="$(. /etc/os-release && printf '%s' "${VERSION_CODENAME:-}")"
else
  release="unknown" codename=""
fi
if [ "$codename" = "jammy" ]; then
  found "operating system" "$release"
else
  printf '  [warning] operating system: %s; the project is tested on Ubuntu 22.04 only\n' "$release"
fi

system_python="$(command -v python3 || true)"
if [ -n "$system_python" ] && python3 -c 'import sys; sys.exit(not ((3, 10) <= sys.version_info[:2] < (3, 13)))'; then
  if python3 -c 'import ensurepip, venv' 2>/dev/null; then
    found "Python" "$(python3 -c 'import platform; print(platform.python_version())') with venv ($system_python)"
  else
    absent "Python venv module" "python3 cannot create virtual environments (python3-venv)" "$SYSTEM"
  fi
else
  absent "Python" "python3 3.10 to 3.12 is needed${system_python:+; found $(python3 -V 2>&1)}" "$SYSTEM"
fi

if [ -f "$ROS_SETUP" ]; then found "ROS 2 Humble" "$ROS_SETUP"; else absent "ROS 2 Humble" "$ROS_SETUP does not exist" "$SYSTEM"; fi
for package in moveit_ros_move_group ur_description controller_manager joint_trajectory_controller rmw_cyclonedds_cpp; do
  if [ -d "$ROS_SHARE/$package" ]; then
    found "ROS package $package" "$(sed -n 's:.*<version>\(.*\)</version>.*:\1:p' "$ROS_SHARE/$package/package.xml" 2>/dev/null | head -n 1)"
  else
    absent "ROS package $package" "not under $ROS_SHARE" "$SYSTEM"
  fi
done
for program in colcon Xvfb xdotool ffmpeg; do
  if command -v "$program" >/dev/null 2>&1; then
    found "$program" "$(command -v "$program")"
  else
    absent "$program" "not on PATH" "$SYSTEM"
  fi
done
if slicer_path="$( (. scripts/slicer_env.sh && slicer_resolve && printf '%s' "$SLICER_BIN") 2>/dev/null)"; then
  found "3D Slicer" "$slicer_path"
else
  slicer_path=""
  absent "3D Slicer" "no executable found (SLICER_BIN, PATH, ~/opt/Slicer-*)" "$SLICER"
fi

print_instructions() {
  [ "${#instructions[@]}" -gt 0 ] || return 0
  say "this script cannot install the following; run these yourself:"
  for instruction in "${instructions[@]}"; do
    case "$instruction" in
      "$SYSTEM")
        say "  sudo scripts/install_system_deps.sh"
        say "      (apt packages for Ubuntu 22.04: Python venv, ROS 2 Humble, MoveIt 2, the UR"
        say "      description, ros2_control, colcon, Xvfb and the capture tools; needs root)"
        ;;
      "$SLICER")
        say "  scripts/dev/fetch_slicer.sh"
        say "      (downloads the stable 3D Slicer for Linux into ~/opt, no root needed; then put"
        say "      SLICER_BIN=<the path it prints> into .env.local)"
        ;;
    esac
  done
}

if [ "$check_only" -eq 1 ]; then
  print_instructions
  if [ "${#missing[@]}" -gt 0 ]; then
    say "check: ${#missing[@]} prerequisite(s) missing; nothing was built or written"
    exit 69
  fi
  say "check: every prerequisite is present; nothing was built or written"
  exit 0
fi

# ----------------------------------------------------------------------------------------
# Python environment
# ----------------------------------------------------------------------------------------
python_matches_lock() {
  [ -f "$CORTEXNAV_VENV/.ready" ] && [ -x "$CORTEXNAV_VENV/bin/cortexnav" ] || return 1
  PYTHONDONTWRITEBYTECODE=1 "$CORTEXNAV_VENV/bin/cortexnav" doctor --json 2>/dev/null |
    "$CORTEXNAV_VENV/bin/python" -c '
import json
import sys

checks = {item["id"]: item["status"] for item in json.load(sys.stdin)["checks"]}
sys.exit(0 if checks.get("python_packages") == "present" else 1)
'
}

python_ready=0
if [ "$skip_python" -eq 1 ]; then
  say "python: left as it is (--skip-python)"
  [ -x "$CORTEXNAV_VENV/bin/python" ] && python_ready=1
elif [ "$rebuild_python" -eq 0 ] && python_matches_lock; then
  say "python: $CORTEXNAV_VENV already matches requirements.lock; nothing to install"
  python_ready=1
elif [ -z "$system_python" ]; then
  say "python: not built, python3 is missing"
else
  say "python: building $CORTEXNAV_VENV from requirements.lock (hash-checked)"
  mkdir -p "$(dirname "$CORTEXNAV_VENV")"
  if bash scripts/dev/make_venv.sh "$CORTEXNAV_VENV"; then
    python_ready=1
  else
    echo "error: building the Python environment failed; see the output above." >&2
    exit 1
  fi
fi

# ----------------------------------------------------------------------------------------
# ROS 2 workspace
# ----------------------------------------------------------------------------------------
if [ "$skip_ros" -eq 1 ]; then
  say "ros: left as it is (--skip-ros)"
elif [ ! -f "$ROS_SETUP" ] || ! command -v colcon >/dev/null 2>&1; then
  say "ros: not built, ROS 2 Humble or colcon is missing (see the commands below)"
else
  say "ros: building the workspace into $CORTEXNAV_ROS_PREFIX"
  if ! bash scripts/robot_build.sh; then
    echo "error: building the ROS 2 workspace failed; see the output above." >&2
    exit 1
  fi
fi

# ----------------------------------------------------------------------------------------
# Record what was resolved
# ----------------------------------------------------------------------------------------
# The version of colcon-core as installed, read from the package database and, failing that,
# from the Python distribution. `colcon version-check` is not used: it asks the package
# index and writes a log folder into the working directory.
colcon_version() {
  local version=""
  if command -v dpkg-query >/dev/null 2>&1; then
    version="$(dpkg-query -W -f='${Version}' python3-colcon-core 2>/dev/null || true)"
  fi
  if [ -z "$version" ] && command -v python3 >/dev/null 2>&1; then
    version="$(PYTHONDONTWRITEBYTECODE=1 python3 -c \
      'import importlib.metadata as m; print(m.version("colcon-core"))' 2>/dev/null || true)"
  fi
  if [ -n "$version" ]; then
    echo "$version"
  elif command -v colcon >/dev/null 2>&1; then
    echo "unknown (colcon is on PATH, but neither dpkg nor python3 knows a colcon-core package)"
  else
    echo "unknown (colcon is not installed)"
  fi
}

record="$CORTEXNAV_HOME/bootstrap"
mkdir -p "$record"
{
  echo "recorded_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "operating_system: $release"
  echo "kernel: $(uname -sr)"
  echo "repository: $CX_ROOT"
  echo "requirements_lock_sha256: $(sha256sum requirements.lock | cut -d ' ' -f 1)"
  echo "CORTEXNAV_VENV: $CORTEXNAV_VENV"
  echo "CORTEXNAV_ROS_PREFIX: $CORTEXNAV_ROS_PREFIX"
  echo "CORTEXNAV_HOME: $CORTEXNAV_HOME"
  echo "python: $([ "$python_ready" -eq 1 ] && "$CORTEXNAV_VENV/bin/python" -V 2>&1 || echo "not built")"
  echo "colcon: $(colcon_version)"
  echo "slicer: ${slicer_path:-not found}"
  echo "missing: ${missing[*]:-none}"
} >"$record/versions.txt"
if [ "$python_ready" -eq 1 ]; then
  "$CORTEXNAV_VENV/bin/python" -m pip freeze --all >"$record/python-packages.txt" 2>/dev/null
fi
if command -v dpkg-query >/dev/null 2>&1; then
  dpkg-query -W -f '${Package}=${Version}\n' 'ros-humble-*' >"$record/ros-packages.txt" 2>/dev/null || true
fi
say "recorded: resolved versions in $record (versions.txt, python-packages.txt, ros-packages.txt)"

if [ ! -e .env.local ]; then
  {
    echo "# Locations of the CortexNav development environment. Untracked; edit freely."
    echo "CORTEXNAV_VENV=$CORTEXNAV_VENV"
    echo "CORTEXNAV_ROS_PREFIX=$CORTEXNAV_ROS_PREFIX"
    echo "CORTEXNAV_HOME=$CORTEXNAV_HOME"
    [ -z "$slicer_path" ] || echo "SLICER_BIN=$slicer_path"
  } >.env.local
  say "wrote: .env.local with the locations above, so every script resolves the same ones"
fi

print_instructions
if [ "${#missing[@]}" -gt 0 ]; then
  say "bootstrap: finished what it could; ${#missing[@]} prerequisite(s) still missing"
  exit 69
fi
say "bootstrap: done. Next: make fixtures, make test"
