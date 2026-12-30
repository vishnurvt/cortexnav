"""Run one script inside Slicer for ``scripts/slicer_run_script.sh``.

Slicer executes this file once its main window is up. It makes ``slicer_harness`` importable, gives
the script its own ``sys.argv``, and turns every uncaught exception into a failed run: in the
script body, in a Qt or VTK callback, or on a background thread.
"""

import os
import sys

_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_root, "tests", "slicer", "harness"))

import slicer_harness  # noqa: E402  (needs the path above)

slicer_harness.run_script(os.environ["CORTEXNAV_SLICER_SCRIPT"])
