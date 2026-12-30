"""Raise in a Qt callback while the script is waiting; the run must fail."""

import qt
import slicer_harness as harness


def explode() -> None:
    raise ValueError("deliberate failure in a Qt callback")


qt.QTimer.singleShot(100, explode)
harness.process_events(5)
harness.finish(0)
