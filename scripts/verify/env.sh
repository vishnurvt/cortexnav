#!/usr/bin/env bash
# Where the development environment lives. Source this file; do not execute it.
#
# After sourcing, these are set and exported:
#   CORTEXNAV_VENV        the isolated Python environment   default ~/.venvs/cortexnav
#   CORTEXNAV_ROS_PREFIX  build, install and log of the ROS workspace
#                                                           default ~/.cache/cortexnav/ros
#   CORTEXNAV_HOME        runtime state, logs and process records
#                                                           default ~/.local/share/cortexnav
# and CX_ROOT is the repository root.
#
# A value already in the environment wins, then the untracked .env.local at the repository
# root, then the default. All three defaults are outside the repository tree. The file read
# can be replaced with CORTEXNAV_ENV_FILE, which the Slicer scripts honour as well.

CX_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Print the value of KEY from .env.local, or nothing. The last assignment wins; a trailing
# carriage return and one pair of surrounding quotes are removed.
cx_env_local() {
  local file="${CORTEXNAV_ENV_FILE:-$CX_ROOT/.env.local}"
  [ -f "$file" ] || return 0
  sed -n "s/^[[:space:]]*$1=//p" "$file" | tail -n 1 | tr -d '\r' |
    sed -e 's/^"\(.*\)"$/\1/' -e "s/^'\(.*\)'\$/\1/"
}

# Set and export NAME from the environment, .env.local or the default given.
cx_resolve() {
  local name="$1" default="$2" value="${!1:-}"
  [ -n "$value" ] || value="$(cx_env_local "$name")"
  [ -n "$value" ] || value="$default"
  case "$value" in
    "~") value="$HOME" ;;
    "~/"*) value="$HOME/${value#\~/}" ;;
  esac
  export "$name=$value"
}

cx_resolve CORTEXNAV_VENV "$HOME/.venvs/cortexnav"
cx_resolve CORTEXNAV_ROS_PREFIX "$HOME/.cache/cortexnav/ros"
cx_resolve CORTEXNAV_HOME "$HOME/.local/share/cortexnav"

# True when PATH is inside the repository tree.
cx_inside_repository() {
  local target
  target="$(realpath -m -- "$1")"
  case "$target/" in
    "$(realpath -- "$CX_ROOT")"/*) return 0 ;;
  esac
  return 1
}
