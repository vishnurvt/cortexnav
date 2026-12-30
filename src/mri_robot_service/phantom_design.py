"""The phantom design this installation registers images against.

The design is the manifest loaded by :func:`mri_robot_core.phantom_spec.load_phantom_spec`.
It gives the phantom side of every fiducial pair and the reference positions of the
evaluation targets, all in the ``phantom`` frame, in metres. It is a design, known before
any image exists; it is not ground truth about an image.
"""

from __future__ import annotations

import functools
import hashlib
from dataclasses import dataclass

from pydantic import JsonValue

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import Fiducial, FiducialPair, Point
from mri_robot_core.phantom_spec import PhantomSpec, default_phantom_spec_path, load_phantom_spec

__all__ = [
    "DESIGN_POSITION_TOLERANCE_M",
    "PhantomDesign",
    "design_phantom_point",
    "phantom_design",
    "require_design_positions",
]

DESIGN_POSITION_TOLERANCE_M = 1e-9
"""Largest distance, in metres, between a stored phantom point and the design position it
names that still counts as the same point. It allows for JSON round-off and nothing else."""


@dataclass(frozen=True)
class PhantomDesign:
    """The loaded phantom design and the SHA-256 of the manifest file it came from."""

    spec: PhantomSpec
    sha256: str

    def identity(self) -> dict[str, JsonValue]:
        """The design's id, revision and file hash, for provenance records."""
        return {"id": self.spec.id, "revision": self.spec.revision, "sha256": self.sha256}

    def fiducial_point(self, fiducial_id: str) -> Fiducial | None:
        """The design fiducial with this id as a point in ``phantom``, or ``None``."""
        return next((item for item in self.spec.fiducial_points() if item.id == fiducial_id), None)

    def target_point(self, target_id: str) -> Point | None:
        """The design's evaluation target with this id as a point in ``phantom``, or ``None``."""
        return next((item for item in self.spec.target_points() if item.id == target_id), None)


@functools.lru_cache(maxsize=1)
def phantom_design() -> PhantomDesign:
    """Load the phantom design once per process.

    Raises ``CortexNavError`` as :func:`mri_robot_core.phantom_spec.load_phantom_spec` when
    the manifest is missing or does not validate.
    """
    path = default_phantom_spec_path()
    spec = load_phantom_spec(path)
    return PhantomDesign(spec=spec, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def design_phantom_point(design: PhantomDesign, pair_id: str, fiducial_id: str) -> Fiducial:
    """Return the phantom side of pair ``pair_id``, taken from design fiducial ``fiducial_id``.

    The point is in ``phantom``, in metres, with provenance ``phantom_design``.

    Raises ``CortexNavError(NOT_FOUND)`` when the design has no such fiducial.
    """
    found = design.fiducial_point(fiducial_id)
    if found is None:
        known = ", ".join(item.id for item in design.spec.fiducials)
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"The phantom design {design.spec.id} has no fiducial {fiducial_id!r}.",
            f"fiducial_pair:{pair_id}.phantom_fiducial_id",
            action=f"Name one of the design's fiducials: {known}.",
            details={"phantom_fiducial_id": fiducial_id, "phantom_design": design.identity()},
        )
    return Fiducial(
        id=f"{pair_id}.phantom",
        label=found.label,
        frame=found.frame,
        position_m=found.position_m,
        provenance="phantom_design",
        source_markup_id=fiducial_id,
    )


def require_design_positions(design: PhantomDesign, pairs: list[FiducialPair]) -> None:
    """Require every pair that names a design fiducial to hold exactly its design position.

    A pair is stored with the coordinates of the design it was made from. If the design has
    changed since, or the stored coordinates were edited, the correspondence no longer means
    what its name says, and a registration is refused instead of being fitted to either.

    Raises ``CortexNavError(INVALID_INPUT)`` naming every such pair with its distance in
    metres, and ``CortexNavError(NOT_FOUND)`` for a pair that names an unknown fiducial.
    """
    differing: dict[str, float] = {}
    for pair in pairs:
        if pair.phantom_fiducial_id is None:
            continue
        expected = design_phantom_point(design, pair.id, pair.phantom_fiducial_id)
        offset = sum(
            (a - b) ** 2
            for a, b in zip(pair.phantom_point.position_m, expected.position_m, strict=True)
        )
        distance_m = float(offset**0.5)
        if distance_m > DESIGN_POSITION_TOLERANCE_M:
            differing[pair.id] = distance_m
    if differing:
        worst = max(differing, key=lambda pair_id: differing[pair_id])
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"{len(differing)} fiducial pair(s) name a phantom design fiducial but hold other "
            f"coordinates; pair {worst} is {differing[worst] * 1000.0:.3f} mm from its design "
            "position.",
            f"fiducial_pair:{worst}.phantom_point",
            action="Store the pairs again with phantom_fiducial_id so the design position is "
            "used, or send explicit phantom points without naming a design fiducial.",
            details={"distance_m": differing, "phantom_design": design.identity()},
        )
