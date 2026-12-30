"""A picture of the robot bridge: its newest health and state, asked for on demand.

:class:`BridgeWatch` asks the bridge when a caller needs an answer and the one it holds is
older than the caller accepts. It never asks on its own, so a service nobody uses sends
nothing to the bridge. An unreachable bridge is a state of the picture, not an exception:
a caller waits for a bridge that does not answer no longer than one short attempt.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Final

from mri_robot_core.clock import monotonic_ns, ns_to_s
from mri_robot_core.errors import CortexNavError
from mri_robot_core.models import ErrorInfo
from mri_robot_core.navigation import RobotStatus
from mri_robot_service.bridge_client import BridgeClient, BridgeHealth, BridgeState
from mri_robot_service.config import Settings
from mri_robot_service.live.inputs import robot_status

__all__ = ["BridgePicture", "BridgeWatch"]

_MAX_PICTURE_AGE_S: Final = 0.25
_ANSWER_TIMEOUT_S: Final = 1.0


@dataclass(frozen=True)
class BridgePicture:
    """What the bridge answered at ``observed_monotonic_ns`` (raw monotonic clock).

    ``health`` and ``state`` are both present when the bridge answered and both ``None``
    when it did not; ``problem`` then says why.
    """

    health: BridgeHealth | None
    state: BridgeState | None
    observed_monotonic_ns: int
    problem: ErrorInfo | None = None

    @property
    def available(self) -> bool:
        """True when the bridge answered."""
        return self.health is not None and self.state is not None

    def age_s(self, now_monotonic_ns: int | None = None) -> float:
        """Seconds since the bridge was asked."""
        now = monotonic_ns() if now_monotonic_ns is None else now_monotonic_ns
        return ns_to_s(now - self.observed_monotonic_ns)

    def status(self) -> RobotStatus:
        """The picture as the robot report of the navigation rules."""
        detail = "" if self.problem is None else self.problem.message
        return robot_status(self.health, self.state, self.observed_monotonic_ns, detail=detail)


class BridgeWatch:
    """Asks the robot bridge on demand and keeps the newest :class:`BridgePicture`.

    The watch has its own bridge client with a short answer time and no repetition, so
    asking an unreachable bridge costs at most the connection timeout.
    """

    def __init__(self, settings: Settings) -> None:
        self._client = BridgeClient(
            settings.bridge_url,
            connect_timeout_s=settings.bridge_connect_timeout_s,
            timeout_s=min(settings.bridge_timeout_s, _ANSWER_TIMEOUT_S),
            retries=0,
        )
        self._lock = threading.Lock()
        self._ask_lock = threading.Lock()
        self._picture: BridgePicture | None = None

    @property
    def client(self) -> BridgeClient:
        """The watch's bridge client: short answer time, never repeated."""
        return self._client

    def close(self) -> None:
        """Close the client."""
        self._client.close()

    def refresh(self) -> BridgePicture:
        """Ask the bridge now and return the answer. Requests are made one at a time."""
        with self._ask_lock:
            try:
                state = self._client.state()
                health = self._client.health()
            except CortexNavError as error:
                picture = BridgePicture(None, None, monotonic_ns(), ErrorInfo.from_error(error))
            else:
                picture = BridgePicture(health, state, monotonic_ns())
            with self._lock:
                self._picture = picture
            return picture

    def picture(self, max_age_s: float = _MAX_PICTURE_AGE_S) -> BridgePicture:
        """Return the newest picture, asking the bridge first when it is older than allowed."""
        with self._lock:
            picture = self._picture
        if picture is None or picture.age_s() > max_age_s:
            return self.refresh()
        return picture
