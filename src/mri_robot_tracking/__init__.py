"""CortexNav tracking: synthetic camera, ArUco detection, pose estimation, replay.

Import from the submodules:

* ``calibration``, ``manifest``: calibration data, thresholds and the frozen fixture.
* ``detector``, ``tracker``, ``state``, ``runner``: image to pose, sample, validity, loop.
* ``sources``: recorded sequences, replay and real cameras.
* ``motion``, ``renderer``, ``synthetic``: the synthetic camera and its sequences.
* ``evaluation``: errors against truth supplied by the caller.

``docs/tracking.md`` describes the frames, the thresholds and the measured performance.
"""
