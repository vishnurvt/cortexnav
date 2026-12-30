"""Replays a recorded sequence at its cadence and watches the tracking state.

The sequence is delivered frame by frame at absolute deadlines on the raw monotonic clock
by the tracking package's own replay source and runner, as in live use. Two things are
observed from outside:

* every delivered sample, with the moment it arrived here, which gives the delay from a
  frame's acquisition to its pose and the update rate;
* the tracking state, polled at a short fixed interval on its own thread. The benchmark
  keeps its own record of the newest accepted acquisition, so the age at which tracking
  stopped being usable is measured here and not taken from the state's word.

After the last frame the poll continues for longer than the age limit, so the lapse that
follows the end of the stream is seen as well.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Final

from mri_robot_core.clock import monotonic_ns, ns_to_s, s_to_ns, sleep_until_ns
from mri_robot_core.errors import CortexNavError
from mri_robot_core.models import TrackingSample
from mri_robot_tracking.manifest import TrackingManifest
from mri_robot_tracking.runner import RunnerStats, TrackingRunner
from mri_robot_tracking.sources import RecordedSequence, ReplaySource
from mri_robot_tracking.state import TrackingState
from mri_robot_tracking.tracker import BoardTracker

__all__ = ["Delivery", "Lapse", "Replay", "replay"]

_TAIL_S: Final = 0.15
"""How much longer than the age limit the state is polled after the stream ends."""


@dataclass(frozen=True)
class Delivery:
    """One sample and the raw monotonic time at which it reached the benchmark."""

    sample: TrackingSample
    arrived_ns: int

    @property
    def latency_s(self) -> float:
        """Seconds from the frame's acquisition stamp to the arrival of its sample."""
        return ns_to_s(self.arrived_ns - self.sample.acquisition_monotonic_ns)


@dataclass(frozen=True)
class Lapse:
    """One change from usable to not usable, as the poll saw it.

    Ages are of the newest accepted acquisition by the benchmark's own record, in seconds.
    """

    reason_code: str
    last_usable_age_s: float
    first_unusable_age_s: float
    require_valid_code: str


@dataclass
class Replay:
    """What one real-time replay produced."""

    deliveries: list[Delivery] = field(default_factory=list)
    lapses: list[Lapse] = field(default_factory=list)
    polls: int = 0
    stats: RunnerStats | None = None

    def update_rate_hz(self) -> float | None:
        """Delivered samples per second, from first to last arrival."""
        if len(self.deliveries) < 2:
            return None
        elapsed = ns_to_s(self.deliveries[-1].arrived_ns - self.deliveries[0].arrived_ns)
        return (len(self.deliveries) - 1) / elapsed if elapsed > 0.0 else None


class _Watch:
    """Polls a tracking state and records each lapse of usability."""

    def __init__(self, state: TrackingState, interval_s: float, result: Replay) -> None:
        self._state = state
        self._interval_ns = s_to_ns(interval_s)
        self._result = result
        self._stop = threading.Event()
        self.accepted_ns: int | None = None
        self._thread = threading.Thread(target=self._loop, name="validity-poll", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    def _loop(self) -> None:
        deadline = monotonic_ns()
        usable_before = False
        age_before = 0.0
        while not self._stop.is_set():
            deadline += self._interval_ns
            sleep_until_ns(deadline)
            accepted = self.accepted_ns
            now = monotonic_ns()
            assessment = self._state.status(now)
            if accepted != self.accepted_ns:
                continue  # a sample arrived during the poll; the next poll sees a settled state
            self._result.polls += 1
            age = ns_to_s(now - accepted) if accepted is not None else 0.0
            if usable_before and not assessment.usable:
                self._result.lapses.append(
                    Lapse(
                        _code(assessment.reason),
                        age_before,
                        age,
                        self._demand_pose(now),
                    )
                )
            usable_before, age_before = assessment.usable, age

    def _demand_pose(self, now_ns: int) -> str:
        """Ask for the accepted pose as execution would; return the error code raised."""
        try:
            self._state.require_valid(now_ns)
        except CortexNavError as error:
            return error.code.value
        return ""


def _code(reason: object) -> str:
    code = getattr(reason, "code", None)
    return str(getattr(code, "value", code or ""))


def replay(
    manifest: TrackingManifest, sequence: RecordedSequence, poll_interval_s: float
) -> Replay:
    """Replay ``sequence`` once in real time and return what was observed."""
    result = Replay()
    state = TrackingState(manifest.calibration, max_age_s=manifest.max_sample_age_s)
    watch = _Watch(state, poll_interval_s, result)

    def on_sample(sample: TrackingSample) -> None:
        state.update(sample)
        if sample.valid:
            watch.accepted_ns = sample.acquisition_monotonic_ns
        result.deliveries.append(Delivery(sample, monotonic_ns()))

    runner = TrackingRunner(
        ReplaySource(sequence), BoardTracker(manifest.calibration, manifest.policy), on_sample
    )
    watch.start()
    try:
        result.stats = runner.run()
        sleep_until_ns(monotonic_ns() + s_to_ns(manifest.max_sample_age_s + _TAIL_S))
    finally:
        watch.stop()
    return result
