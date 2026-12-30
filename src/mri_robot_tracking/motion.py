"""Declared, seeded phantom motions in ``base_link`` for the synthetic camera.

A motion answers one question: where is the phantom at time ``t_s`` after the start of the
sequence. Each is ``T_base_link_from_phantom(t) = T_start`` moved by a displacement (metres,
along ``base_link`` axes) and turned by a rotation vector (radians, ``base_link`` axes) about
the phantom's own origin.
"""

from __future__ import annotations

import math
import threading
from typing import Annotated, Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike
from pydantic import Field
from scipy.spatial.transform import Rotation

from mri_robot_core.coordinates import (
    Matrix,
    make_rigid,
    require_rigid,
)
from mri_robot_core.models import CoreModel, NonNegativeFloat, PositiveFloat, Vector3

__all__ = [
    "DriftMotion",
    "LivePhantom",
    "Motion",
    "PhantomMotion",
    "StartPose",
    "StaticMotion",
    "StepMotion",
    "SweepMotion",
    "smooth_step",
]


def _rotation_from_vector(rotation_vector_rad: ArrayLike) -> Matrix:
    return np.asarray(Rotation.from_rotvec(rotation_vector_rad).as_matrix(), dtype=np.float64)


def smooth_step(fraction: float) -> float:
    """Map 0..1 to 0..1 with zero speed at both ends (peak speed 1.5 times the mean)."""
    x = min(max(fraction, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


class PhantomMotion(Protocol):
    """Anything that can place the phantom in ``base_link`` at a time."""

    def pose_at(self, t_s: float) -> Matrix:
        """Return ``T_base_link_from_phantom`` (metres) at ``t_s`` seconds."""
        ...


class StartPose(CoreModel):
    """``T_base_link_from_phantom`` at the start: a position and a rotation vector."""

    position_m: Vector3
    rotation_vector_rad: Vector3 = (0.0, 0.0, 0.0)

    def displaced(self, displacement_m: ArrayLike, rotation_vector_rad: ArrayLike) -> Matrix:
        """Return the start pose moved and turned as the module's docstring describes."""
        rotation = _rotation_from_vector(rotation_vector_rad) @ _rotation_from_vector(
            self.rotation_vector_rad
        )
        return make_rigid(rotation, np.array(self.position_m) + np.asarray(displacement_m))


class StaticMotion(CoreModel):
    """The phantom does not move."""

    kind: Literal["static"] = "static"
    start: StartPose

    def pose_at(self, t_s: float) -> Matrix:
        """Return ``T_base_link_from_phantom`` in metres."""
        return self.start.displaced(np.zeros(3), np.zeros(3))


class DriftMotion(CoreModel):
    """Slow wander: on each axis a sine whose phase is drawn from ``seed``.

    ``amplitude_m`` and ``amplitude_rad`` are per-axis amplitudes and ``period_s`` the base
    period. The six axes use slightly different periods so the path does not repeat within a
    sequence. The displacement is zero at ``t = 0``.
    """

    kind: Literal["drift"] = "drift"
    start: StartPose
    amplitude_m: Vector3
    amplitude_rad: Vector3
    period_s: PositiveFloat
    seed: int = Field(ge=0)

    def pose_at(self, t_s: float) -> Matrix:
        """Return ``T_base_link_from_phantom`` in metres."""
        phases = np.random.default_rng(self.seed).uniform(0.0, 2.0 * math.pi, size=6)
        rates = 2.0 * math.pi / (self.period_s * np.array([1.0, 1.23, 0.87, 1.11, 0.93, 1.37]))
        wave = np.sin(rates * t_s + phases) - np.sin(phases)
        return self.start.displaced(
            np.array(self.amplitude_m) * wave[:3], np.array(self.amplitude_rad) * wave[3:]
        )


class StepMotion(CoreModel):
    """The phantom is somewhere else, at once, from ``step_at_s`` on."""

    kind: Literal["step"] = "step"
    start: StartPose
    step_at_s: PositiveFloat
    displacement_m: Vector3
    rotation_vector_rad: Vector3 = (0.0, 0.0, 0.0)

    def pose_at(self, t_s: float) -> Matrix:
        """Return ``T_base_link_from_phantom`` in metres."""
        moved = t_s >= self.step_at_s
        return self.start.displaced(
            self.displacement_m if moved else np.zeros(3),
            self.rotation_vector_rad if moved else np.zeros(3),
        )


class SweepMotion(CoreModel):
    """Out along ``displacement_m`` and back, once per ``period_s``, on a cosine.

    The speed peaks at ``pi * |displacement_m| / period_s``.
    """

    kind: Literal["sweep"] = "sweep"
    start: StartPose
    displacement_m: Vector3
    rotation_vector_rad: Vector3 = (0.0, 0.0, 0.0)
    period_s: PositiveFloat

    def pose_at(self, t_s: float) -> Matrix:
        """Return ``T_base_link_from_phantom`` in metres."""
        reach = 0.5 * (1.0 - math.cos(2.0 * math.pi * t_s / self.period_s))
        return self.start.displaced(
            reach * np.array(self.displacement_m), reach * np.array(self.rotation_vector_rad)
        )


Motion = Annotated[
    StaticMotion | DriftMotion | StepMotion | SweepMotion, Field(discriminator="kind")
]
"""A motion that can be declared in a manifest."""


class _Move(CoreModel):
    start_s: NonNegativeFloat
    duration_s: NonNegativeFloat
    displacement_m: Vector3
    rotation_vector_rad: Vector3


class LivePhantom:
    """A phantom that can be moved while the synthetic camera is running.

    ``move_to`` may be called from any thread. The move starts at the most recent time the
    camera asked about, so the phantom never jumps back.
    """

    def __init__(self, T_base_link_from_phantom: ArrayLike) -> None:
        self._lock = threading.Lock()
        self._start = require_rigid(T_base_link_from_phantom, name="T_base_link_from_phantom")
        self._move: _Move | None = None
        self._now_s = 0.0

    def move_to(self, T_base_link_from_phantom: ArrayLike, *, duration_s: float = 0.0) -> None:
        """Move to a new pose over ``duration_s`` seconds; zero means at once."""
        goal = require_rigid(T_base_link_from_phantom, name="T_base_link_from_phantom")
        with self._lock:
            here = self._pose(self._now_s)
            turn = Rotation.from_matrix(goal[:3, :3] @ here[:3, :3].T).as_rotvec()
            self._start = here
            self._move = _Move(
                start_s=self._now_s,
                duration_s=duration_s,
                displacement_m=tuple(goal[:3, 3] - here[:3, 3]),
                rotation_vector_rad=tuple(turn),
            )

    def pose_at(self, t_s: float) -> Matrix:
        """Return ``T_base_link_from_phantom`` in metres."""
        with self._lock:
            self._now_s = max(self._now_s, t_s)
            return self._pose(t_s)

    def _pose(self, t_s: float) -> Matrix:
        if self._move is None:
            return self._start.copy()
        elapsed, duration = t_s - self._move.start_s, self._move.duration_s
        reach = smooth_step(elapsed / duration) if duration > 0.0 else 1.0
        turn = _rotation_from_vector(reach * np.array(self._move.rotation_vector_rad))
        return make_rigid(
            turn @ self._start[:3, :3],
            self._start[:3, 3] + reach * np.array(self._move.displacement_m),
        )
