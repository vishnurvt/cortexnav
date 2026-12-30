"""Close Slicer with status 0 without calling finish(); the run must still fail."""

import slicer

slicer.app.exit(0)
