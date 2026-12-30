#!/usr/bin/env bash
# Create the project virtual environment and install the package in editable mode.
# Usage: scripts/dev/make_venv.sh [venv-path]
set -euo pipefail
VENV="${1:-${CORTEXNAV_VENV:-.venv}}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
rm -f "$VENV/.ready"
python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install --quiet --upgrade pip setuptools wheel
if [[ -f "$ROOT/requirements.lock" ]]; then
  "$VENV/bin/python" -m pip install --quiet --require-hashes -r "$ROOT/requirements.lock"
  "$VENV/bin/python" -m pip install --quiet --no-deps -e "$ROOT"
else
  "$VENV/bin/python" -m pip install --quiet -e "$ROOT[dev]"
fi
"$VENV/bin/python" -c "import numpy, scipy, SimpleITK, nibabel, pydicom, pydantic, cv2, fastapi; print('numpy', numpy.__version__, '| cv2', cv2.__version__, '| SimpleITK', SimpleITK.__version__, '| pydantic', pydantic.__version__)"
touch "$VENV/.ready"
echo "virtual environment ready at $VENV"
