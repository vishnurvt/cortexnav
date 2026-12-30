"""Tell ``scripts/slicer_up.sh`` that the main window is up, after opening the requested module."""

import os

import slicer

_module = os.environ.get("CORTEXNAV_SLICER_MODULE", "")
_state = "ready"
if _module:
    slicer.util.selectModule(_module)
    if slicer.util.selectedModule() != _module:
        _state = f"module {_module} did not open"
with open(os.environ["CORTEXNAV_SLICER_READY_FILE"], "w", encoding="utf-8") as _stream:
    _stream.write(_state + "\n")
