#!/usr/bin/env bash
# Run a command from the repository root inside the project's environment.
#
# Usage: scripts/verify/in_env.sh [--no-venv] <command> [args...]
#
# The environment locations are resolved as scripts/verify/env.sh describes and exported,
# so every script started from here agrees on them. The caches of ruff, mypy and Python
# are pointed at $CORTEXNAV_HOME/cache unless the environment already names a place. Unless --no-venv is given, the isolated
# Python environment is put first on PATH; ROS and Slicer scripts leave it again themselves.
#
# Exit codes: the command's own; 64 for a wrong command line; 69 when the Python
# environment has not been built yet.
set -euo pipefail

# shellcheck source=scripts/verify/env.sh
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"

use_venv=1
if [ "${1:-}" = "--no-venv" ]; then
  use_venv=0
  shift
fi
if [ "$#" -eq 0 ]; then
  echo "usage: scripts/verify/in_env.sh [--no-venv] <command> [args...]" >&2
  exit 64
fi

cd "$CX_ROOT"
# Tool caches and compiled Python files go under the state directory, not into the checkout.
export RUFF_CACHE_DIR="${RUFF_CACHE_DIR:-$CORTEXNAV_HOME/cache/ruff}"
export MYPY_CACHE_DIR="${MYPY_CACHE_DIR:-$CORTEXNAV_HOME/cache/mypy}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-$CORTEXNAV_HOME/cache/pycache}"
if [ "$use_venv" -eq 1 ]; then
  if [ ! -x "$CORTEXNAV_VENV/bin/python" ]; then
    echo "blocked: the Python environment is missing at $CORTEXNAV_VENV." >&2
    echo "Run 'make bootstrap' to build it, or set CORTEXNAV_VENV in .env.local." >&2
    exit 69
  fi
  export VIRTUAL_ENV="$CORTEXNAV_VENV"
  export PATH="$CORTEXNAV_VENV/bin:$PATH"
  unset PYTHONHOME
fi
exec "$@"
