"""Synthetic sequences: the only code that knows both the image and the true pose.

:class:`SyntheticScene` places the phantom, works out where the board is in the camera frame
through the calibration chain, and renders it. :class:`SyntheticSource` streams the images
alone. :func:`write_sequence` stores images and truth in two separate directories::

    <root>/observations/<sequence_id>/sequence.json
    <root>/observations/<sequence_id>/frames/frame_000000.png
    <root>/oracle/<sequence_id>/trajectory.json

This module writes the oracle file and never reads one. Reading it is left to the evaluation
code in the benchmarks and the tests.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from mri_robot_core.clock import monotonic_ns, s_to_ns
from mri_robot_core.coordinates import Matrix, apply_to_points, compose, invert_rigid
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_tracking.calibration import (
    board_object_points,
    board_size_m,
    project_points,
)
from mri_robot_tracking.evaluation import PoseTruth
from mri_robot_tracking.manifest import OcclusionEpisode, SequenceSpec, TrackingManifest
from mri_robot_tracking.motion import PhantomMotion
from mri_robot_tracking.renderer import BoardRenderer, ImageConditions, OccluderRegion
from mri_robot_tracking.sources import (
    SEQUENCE_FILE,
    CameraFrame,
    ObservationManifest,
    ObservedFrame,
    utc_of,
    wait_until,
)

__all__ = ["SceneFrame", "SequencePaths", "SyntheticScene", "SyntheticSource", "write_sequence"]

_EXPOSURE_POSES: Final = 5
_NOISE_STREAM: Final = 1
_DROP_STREAM: Final = 2


@dataclass(frozen=True)
class SceneFrame:
    """One rendered frame with its truth. ``image`` is ``None`` for a dropped frame."""

    image: NDArray[np.uint8] | None
    truth: PoseTruth


class SyntheticScene:
    """The camera, the board and a moving phantom.

    ``capture(k, t)`` depends only on the arguments, the seed and the motion, so frames can
    be rendered in any order and always come out the same.
    """

    def __init__(
        self,
        manifest: TrackingManifest,
        motion: PhantomMotion,
        *,
        seed: int,
        conditions: ImageConditions | None = None,
        occlusions: Sequence[OcclusionEpisode] = (),
        dropped_frames: Sequence[int] = (),
        drop_probability: float = 0.0,
        renderer: BoardRenderer | None = None,
    ) -> None:
        self.manifest = manifest
        self.motion = motion
        self._seed = seed
        self._conditions = conditions or ImageConditions()
        self._occlusions = tuple(occlusions)
        self._dropped = frozenset(dropped_frames)
        self._drop_probability = drop_probability
        self._cover: OccluderRegion | None = None
        self._renderer = renderer or make_renderer(manifest)
        calibration = manifest.calibration
        self._T_camera_from_base = invert_rigid(calibration.T_base_link_from_camera.as_array())
        self._T_phantom_from_board = invert_rigid(
            calibration.T_marker_board_from_phantom.as_array()
        )
        self._corners = board_object_points(calibration.board)

    @classmethod
    def from_spec(
        cls,
        manifest: TrackingManifest,
        spec: SequenceSpec,
        *,
        renderer: BoardRenderer | None = None,
    ) -> SyntheticScene:
        """Build the scene a sequence specification describes."""
        return cls(
            manifest,
            spec.motion,
            seed=spec.seed,
            conditions=spec.conditions,
            occlusions=spec.occlusions,
            dropped_frames=spec.dropped_frames,
            drop_probability=spec.drop_probability,
            renderer=renderer,
        )

    def set_cover(self, region: OccluderRegion | None) -> None:
        """Cover part of the plate from now on, on top of declared episodes; ``None`` clears."""
        self._cover = region

    def camera_from_board(self, t_s: float) -> Matrix:
        """Return the true ``T_camera_from_marker_board`` in metres at ``t_s``."""
        return compose(
            self._T_camera_from_base, self.motion.pose_at(t_s), self._T_phantom_from_board
        )

    def _occluder_at(self, t_s: float) -> OccluderRegion | None:
        if self._cover is not None:
            return self._cover
        for episode in self._occlusions:
            if episode.start_s <= t_s < episode.end_s:
                return episode.region
        return None

    def _is_dropped(self, index: int) -> bool:
        if index in self._dropped:
            return True
        draw = np.random.default_rng([self._seed, _DROP_STREAM, index]).random()
        return bool(draw < self._drop_probability)

    def _truth(
        self, index: int, t_s: float, occluder: OccluderRegion | None, dropped: bool
    ) -> PoseTruth:
        T = self.camera_from_board(t_s)
        regime, camera = self.manifest.visibility, self.manifest.calibration.camera
        quads = apply_to_points(T, self._corners.reshape(-1, 3)).reshape(-1, 4, 3)
        size = np.array([camera.image_width_px, camera.image_height_px])
        field_limit = 1.5 * float(
            np.linalg.norm(size / np.diag(np.array(camera.camera_matrix))[:2])
        )
        visible, shortest = 0, math.inf
        for quad, corners in zip(quads, self._corners, strict=True):
            in_front = bool((quad[:, 2] > 0.0).all())
            # The lens model means nothing far outside the image, so skip such points.
            if not in_front or (np.hypot(quad[:, 0], quad[:, 1]) > field_limit * quad[:, 2]).any():
                continue
            pixels = project_points(camera, quad)
            inside = (pixels >= regime.border_px) & (pixels <= size - 1 - regime.border_px)
            if not inside.all() or self._is_covered(corners, occluder):
                continue
            visible += 1
            sides = np.linalg.norm(pixels - np.roll(pixels, -1, axis=0), axis=1)
            shortest = min(shortest, float(sides.min()))
        grid_w, grid_h = board_size_m(self.manifest.calibration.board)
        centre = apply_to_points(T, [0.5 * grid_w, 0.5 * grid_h, 0.0])
        cosine = float(T[:3, 2] @ centre / np.linalg.norm(centre))
        angle = math.acos(min(max(cosine, -1.0), 1.0))
        return PoseTruth(
            frame_index=index,
            t_s=t_s,
            T_base_link_from_phantom=self.motion.pose_at(t_s).tolist(),
            T_camera_from_marker_board=T.tolist(),
            dropped=dropped,
            visible_marker_count=visible,
            shortest_marker_side_px=shortest if visible else None,
            view_angle_rad=angle,
            declared_visible=(
                not dropped
                and visible >= regime.min_visible_markers
                and shortest >= regime.min_marker_side_px
                and angle <= regime.max_view_angle_rad
            ),
        )

    def _is_covered(self, corners: Matrix, occluder: OccluderRegion | None) -> bool:
        if occluder is None:
            return False
        margin = self.manifest.appearance.margin_m
        plate = np.array(board_size_m(self.manifest.calibration.board)) + 2.0 * margin
        low, high = ((corners[k, :2] + margin) / plate for k in (0, 2))
        return bool(
            low[0] < occluder.u_max
            and high[0] > occluder.u_min
            and low[1] < occluder.v_max
            and high[1] > occluder.v_min
        )

    def capture(self, index: int, t_s: float) -> SceneFrame:
        """Render frame ``index``, exposed around ``t_s`` seconds after the start."""
        occluder, dropped = self._occluder_at(t_s), self._is_dropped(index)
        truth = self._truth(index, t_s, occluder, dropped)
        if dropped:
            return SceneFrame(None, truth)
        exposure = self._conditions.exposure_s
        if exposure > 0.0:
            offsets = ((np.arange(_EXPOSURE_POSES) + 0.5) / _EXPOSURE_POSES - 0.5) * exposure
            poses = [self.camera_from_board(max(t_s + float(dt), 0.0)) for dt in offsets]
        else:
            poses = [np.array(truth.T_camera_from_marker_board)]
        image = self._renderer.render(
            poses,
            self._conditions,
            np.random.default_rng([self._seed, _NOISE_STREAM, index]),
            occluder=occluder,
        )
        return SceneFrame(image, truth)


def make_renderer(manifest: TrackingManifest) -> BoardRenderer:
    """Return a renderer for the manifest. It can be shared between scenes."""
    return BoardRenderer(
        manifest.calibration, manifest.appearance, background_seed=manifest.background_seed
    )


class SyntheticSource:
    """Renders frames on the fly at the manifest's cadence, without writing files.

    Each frame is rendered ahead of its deadline on the raw monotonic clock and stamped with
    that deadline, so rendering time does not count as tracking latency. A deadline that has
    been missed by a whole period is skipped and counted. Only images leave this class.
    ``duration_s=None`` streams until stopped.
    """

    def __init__(self, scene: SyntheticScene, *, duration_s: float | None = None) -> None:
        self._scene = scene
        self._rate_hz = scene.manifest.frame_rate_hz
        self._count = None if duration_s is None else max(round(duration_s * self._rate_hz), 1)
        self._index = 0
        self._start_ns: int | None = None
        self._skipped = 0

    @property
    def skipped_frames(self) -> int:
        """Frames whose deadline passed before they could be rendered."""
        return self._skipped

    def _deadline_ns(self, index: int) -> int:
        assert self._start_ns is not None
        return self._start_ns + s_to_ns(index / self._rate_hz)

    def read(self, stop: threading.Event) -> CameraFrame | None:
        """Return the next frame at its deadline; ``None`` at the end or when stopped."""
        if self._start_ns is None:
            self._start_ns = monotonic_ns() + 2 * s_to_ns(1.0 / self._rate_hz)
        while self._deadline_ns(self._index + 1) <= monotonic_ns():
            self._index += 1
            self._skipped += 1
        if stop.is_set() or (self._count is not None and self._index >= self._count):
            return None
        index, deadline = self._index, self._deadline_ns(self._index)
        self._index += 1
        frame = self._scene.capture(index, index / self._rate_hz)
        if not wait_until(deadline, stop):
            return None
        return CameraFrame(index, frame.image, deadline, utc_of(deadline))

    def close(self) -> None:
        """Nothing to release."""


@dataclass(frozen=True)
class SequencePaths:
    """Where :func:`write_sequence` put the two halves of a sequence."""

    observation_dir: Path
    oracle_file: Path


def write_sequence(
    manifest: TrackingManifest,
    spec: SequenceSpec,
    root: Path,
    *,
    renderer: BoardRenderer | None = None,
) -> SequencePaths:
    """Render a sequence and write its observations and its oracle under ``root``.

    The bytes depend only on the manifest, the specification and the OpenCV version. Raises
    ``CortexNavError(INVALID_INPUT)`` when the sequence already exists there.
    """
    paths = SequencePaths(
        observation_dir=Path(root) / "observations" / spec.id,
        oracle_file=Path(root) / "oracle" / spec.id / "trajectory.json",
    )
    if paths.observation_dir.exists() or paths.oracle_file.exists():
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"Sequence {spec.id} already exists in {Path(root).name}.",
            f"sequence:{spec.id}",
            action="Choose an empty output folder, or remove the old sequence first.",
        )
    (paths.observation_dir / "frames").mkdir(parents=True)
    paths.oracle_file.parent.mkdir(parents=True)

    scene = SyntheticScene.from_spec(manifest, spec, renderer=renderer)
    rate = manifest.frame_rate_hz
    observed: list[ObservedFrame] = []
    truths: list[PoseTruth] = []
    for index in range(spec.frame_count(rate)):
        frame = scene.capture(index, index / rate)
        truths.append(frame.truth)
        name = digest = None
        if frame.image is not None:
            name = f"frames/frame_{index:06d}.png"
            ok, encoded = cv2.imencode(".png", frame.image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise CortexNavError(
                    ErrorCode.INTERNAL,
                    f"Frame {index} could not be encoded.",
                    f"sequence:{spec.id}",
                )
            data = encoded.tobytes()
            (paths.observation_dir / name).write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
        observed.append(
            ObservedFrame(
                index=index, acquisition_offset_ns=s_to_ns(index / rate), file=name, sha256=digest
            )
        )
    calibration = manifest.calibration
    observation = ObservationManifest(
        sequence_id=spec.id,
        frame_rate_hz=rate,
        image_width_px=calibration.camera.image_width_px,
        image_height_px=calibration.camera.image_height_px,
        camera_calibration_id=calibration.camera.id,
        board_calibration_id=calibration.board.id,
        calibration_sha256=manifest.calibration_sha256,
        frames=tuple(observed),
    )
    (paths.observation_dir / SEQUENCE_FILE).write_text(
        observation.model_dump_json(indent=1) + "\n", encoding="utf-8"
    )
    oracle = {
        "schema_version": 1,
        "sequence_id": spec.id,
        "calibration_sha256": manifest.calibration_sha256,
        "specification": spec.model_dump(mode="json"),
        "frames": [truth.model_dump(mode="json") for truth in truths],
    }
    paths.oracle_file.write_text(json.dumps(oracle, indent=1) + "\n", encoding="utf-8")
    return paths
