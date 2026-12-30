"""Raise on a background thread while the script is waiting; the run must fail."""

import threading

import slicer_harness as harness


def explode() -> None:
    raise ValueError("deliberate failure on a thread")


threading.Thread(target=explode, name="exploding").start()
harness.process_events(5)
harness.finish(0)
