"""Does a field of view cut the object?

Mutual information is computed where the two images overlap. When the grid of an image cuts
the object, the similarity is computed on a cut object and its optimum can lie away from the
true alignment: a part of the object has no counterpart in the other image, or has one only
at some orientations. The share of all voxels that overlap does not reveal this: it counts
background, and it is one number for six faces.

:func:`measure_field_of_view` therefore measures the object, not the grid, and reports
every face separately:

* **In each image on its own**: the share of each boundary face of the grid that is
  foreground. A face that is partly foreground cuts the object.
* **Under a transform between the images**: the share of one image's foreground that lies
  beyond each face of the other image's grid, in both directions. This is the content one
  image shows and the other lacks.

Both are needed. The first catches a cut that both images share, which the second does not
see; the second still works when the cut end of the object is too faint in one image to
count as foreground there.

Foreground rule
---------------
A voxel is foreground when its intensity is above Otsu's threshold of its own image. The
threshold is found on a histogram of :data:`HISTOGRAM_BINS` bins between the image's minimum
and its :data:`CLIP_PERCENTILE` percentile, with brighter voxels counted in the last bin so
that a few very bright voxels cannot push the threshold above the tissue. The rule assumes a
dark background, which holds for MR images in air. An image without two intensity classes
has no foreground and every share is zero.

Everything here is a measurement on voxel grids in RAS metres. The decision about what a
result may claim is made in :mod:`mri_robot_core.registration.images`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mri_robot_core.coordinates import Matrix, invert_affine, invert_rigid, require_rigid
from mri_robot_core.registration.sitk_adapter import GridImage

__all__ = [
    "CLIP_PERCENTILE",
    "FIELD_OF_VIEW_FACES",
    "FOREGROUND_RULE",
    "HISTOGRAM_BINS",
    "FieldOfViewReport",
    "foreground_mask",
    "measure_field_of_view",
]

FIELD_OF_VIEW_FACES: Final = ("i_low", "i_high", "j_low", "j_high", "k_low", "k_high")
"""The six faces of a voxel grid: the first and the last index along each array axis."""

HISTOGRAM_BINS: Final = 256
"""Bins of the histogram on which Otsu's threshold is found."""

CLIP_PERCENTILE: Final = 99.5
"""Intensities above this percentile are counted in the last histogram bin."""

FOREGROUND_RULE: Final = (
    f"intensity above Otsu's threshold of the image ({HISTOGRAM_BINS} bins from the minimum "
    f"to the {CLIP_PERCENTILE:g}th percentile)"
)
"""The foreground rule, as stored with every report."""


def foreground_mask(data_ijk: ArrayLike) -> tuple[NDArray[np.bool_], float | None]:
    """Return the foreground of a volume and the threshold that defines it.

    The threshold maximises the between-class variance of the clipped histogram (Otsu's
    method) and is in the image's own intensity units. It is ``None``, with an empty mask,
    when the image has a single intensity.
    """
    values = np.asarray(data_ijk, dtype=np.float64)
    low = float(values.min())
    high = float(np.percentile(values, CLIP_PERCENTILE))
    if not high > low:
        high = float(values.max())
    if not high > low:
        return np.zeros(values.shape, dtype=bool), None
    histogram, edges = np.histogram(
        np.clip(values, low, high), bins=HISTOGRAM_BINS, range=(low, high)
    )
    probability = histogram / histogram.sum()
    centres = 0.5 * (edges[:-1] + edges[1:])
    weight_below = np.cumsum(probability)
    mean_below = np.cumsum(probability * centres)
    spread = weight_below * (1.0 - weight_below)
    between = np.zeros_like(spread)
    usable = spread > 0.0
    between[usable] = (mean_below[-1] * weight_below[usable] - mean_below[usable]) ** 2 / spread[
        usable
    ]
    threshold = float(edges[int(np.argmax(between)) + 1])
    mask: NDArray[np.bool_] = values > threshold
    return mask, threshold


def _face_shares(mask: NDArray[np.bool_]) -> dict[str, float]:
    """Share of each boundary face of the grid that is foreground."""
    faces = (mask[0], mask[-1], mask[:, 0], mask[:, -1], mask[:, :, 0], mask[:, :, -1])
    return {name: float(face.mean()) for name, face in zip(FIELD_OF_VIEW_FACES, faces, strict=True)}


def _beyond_faces(
    mask: NDArray[np.bool_],
    A_other_voxel_from_voxel: Matrix,
    other_shape: tuple[int, int, int],
) -> tuple[dict[str, float], float]:
    """Share of the foreground beyond each face of the other grid, and beyond any face.

    A voxel centre is inside the other grid when its continuous index there lies within
    half a voxel of the first and last index on every axis.
    """
    indices = np.argwhere(mask).astype(np.float64)
    if indices.shape[0] == 0:
        return dict.fromkeys(FIELD_OF_VIEW_FACES, 0.0), 0.0
    mapped = indices @ A_other_voxel_from_voxel[:3, :3].T + A_other_voxel_from_voxel[:3, 3]
    beyond = np.empty((indices.shape[0], 6), dtype=bool)
    for axis in range(3):
        beyond[:, 2 * axis] = mapped[:, axis] < -0.5
        beyond[:, 2 * axis + 1] = mapped[:, axis] > other_shape[axis] - 0.5
    shares = {
        name: float(beyond[:, index].mean()) for index, name in enumerate(FIELD_OF_VIEW_FACES)
    }
    return shares, float(beyond.any(axis=1).mean())


@dataclass(frozen=True)
class FieldOfViewReport:
    """How the two fields of view cut the object, face by face.

    Attributes
    ----------
    foreground_rule:
        The rule that defines foreground, :data:`FOREGROUND_RULE`.
    fixed_threshold, moving_threshold:
        Foreground threshold of each image in its own intensity units; ``None`` for an
        image with a single intensity.
    fixed_foreground_voxels, moving_foreground_voxels:
        Number of foreground voxels of each image.
    fixed_face_foreground_share, moving_face_foreground_share:
        For each face of the image's own grid, the share of that face's voxels that are
        foreground. Zero when the object lies inside the grid.
    fixed_foreground_beyond_moving_face:
        For each face of the moving grid, the share of the fixed image's foreground that
        the transform puts beyond it: content the fixed image shows and the moving image
        lacks.
    moving_foreground_beyond_fixed_face:
        The reverse: for each face of the fixed grid, the share of the moving image's
        foreground that lies beyond it.
    fixed_foreground_outside_moving, moving_foreground_outside_fixed:
        Share of each image's foreground that lies outside the other grid through any face.
    """

    foreground_rule: str
    fixed_threshold: float | None
    moving_threshold: float | None
    fixed_foreground_voxels: int
    moving_foreground_voxels: int
    fixed_face_foreground_share: dict[str, float]
    moving_face_foreground_share: dict[str, float]
    fixed_foreground_beyond_moving_face: dict[str, float]
    moving_foreground_beyond_fixed_face: dict[str, float]
    fixed_foreground_outside_moving: float
    moving_foreground_outside_fixed: float

    @property
    def worst_unmatched(self) -> tuple[str, str, float]:
        """The largest share of foreground beyond one face of the other grid.

        Returns ``(image, face, share)``: ``image`` is ``"fixed"`` or ``"moving"``, the image
        whose foreground is unmatched, and ``face`` is the face of the *other* grid it lies
        beyond.
        """
        candidates = [
            ("fixed", face, share)
            for face, share in self.fixed_foreground_beyond_moving_face.items()
        ] + [
            ("moving", face, share)
            for face, share in self.moving_foreground_beyond_fixed_face.items()
        ]
        return max(candidates, key=lambda candidate: candidate[2])

    @property
    def worst_face_share(self) -> tuple[str, str, float]:
        """The largest foreground share on a boundary face: ``(image, face, share)``."""
        candidates = [
            ("fixed", face, share) for face, share in self.fixed_face_foreground_share.items()
        ] + [("moving", face, share) for face, share in self.moving_face_foreground_share.items()]
        return max(candidates, key=lambda candidate: candidate[2])

    def describe(self) -> str:
        """Two sentences naming the most heavily cut face and the worst unmatched content."""
        cut_image, cut_face, cut_share = self.worst_face_share
        image, face, share = self.worst_unmatched
        other = "moving" if image == "fixed" else "fixed"
        return (
            f"{100.0 * cut_share:.1f} % of face {cut_face} of the {cut_image} image's grid is "
            f"foreground, and {100.0 * share:.1f} % of the {image} image's foreground lies "
            f"beyond face {face} of the {other} image's grid."
        )

    def as_dict(self) -> dict[str, Any]:
        """Return the report as JSON-ready values, with the two worst cases named."""
        unmatched_image, unmatched_face, unmatched_share = self.worst_unmatched
        cut_image, cut_face, cut_share = self.worst_face_share
        return {
            "foreground_rule": self.foreground_rule,
            "fixed_threshold": self.fixed_threshold,
            "moving_threshold": self.moving_threshold,
            "fixed_foreground_voxels": self.fixed_foreground_voxels,
            "moving_foreground_voxels": self.moving_foreground_voxels,
            "fixed_face_foreground_share": dict(self.fixed_face_foreground_share),
            "moving_face_foreground_share": dict(self.moving_face_foreground_share),
            "fixed_foreground_beyond_moving_face": dict(self.fixed_foreground_beyond_moving_face),
            "moving_foreground_beyond_fixed_face": dict(self.moving_foreground_beyond_fixed_face),
            "fixed_foreground_outside_moving": self.fixed_foreground_outside_moving,
            "moving_foreground_outside_fixed": self.moving_foreground_outside_fixed,
            "worst_unmatched": {
                "image": unmatched_image,
                "beyond_face_of_other_grid": unmatched_face,
                "share": unmatched_share,
            },
            "worst_face": {"image": cut_image, "face": cut_face, "share": cut_share},
        }


def measure_field_of_view(
    fixed: GridImage,
    moving: GridImage,
    T_image_moving_from_image_reference: ArrayLike,
) -> FieldOfViewReport:
    """Measure how each field of view cuts the object, alone and against the other image.

    Parameters
    ----------
    fixed, moving:
        The two volumes, with voxel affines in RAS metres.
    T_image_moving_from_image_reference:
        Rigid 4x4 matrix in RAS metres mapping reference-image points to moving-image
        points, the direction returned by the image registration.

    Raises ``CortexNavError(INVALID_TRANSFORM)`` when the matrix is not rigid, and the errors
    of ``invert_affine`` for a singular voxel affine.
    """
    T_moving_from_reference = require_rigid(
        T_image_moving_from_image_reference, name="T_image_moving_from_image_reference"
    )
    A_fixed = np.asarray(fixed.affine_ras_m_from_voxel, dtype=np.float64)
    A_moving = np.asarray(moving.affine_ras_m_from_voxel, dtype=np.float64)
    fixed_mask, fixed_threshold = foreground_mask(fixed.data_ijk)
    moving_mask, moving_threshold = foreground_mask(moving.data_ijk)
    A_moving_voxel_from_fixed_voxel = (
        invert_affine(A_moving, name="moving affine") @ T_moving_from_reference @ A_fixed
    )
    A_fixed_voxel_from_moving_voxel = (
        invert_affine(A_fixed, name="fixed affine")
        @ invert_rigid(T_moving_from_reference)
        @ A_moving
    )
    fixed_beyond, fixed_outside = _beyond_faces(
        fixed_mask, A_moving_voxel_from_fixed_voxel, moving.shape_ijk
    )
    moving_beyond, moving_outside = _beyond_faces(
        moving_mask, A_fixed_voxel_from_moving_voxel, fixed.shape_ijk
    )
    return FieldOfViewReport(
        foreground_rule=FOREGROUND_RULE,
        fixed_threshold=fixed_threshold,
        moving_threshold=moving_threshold,
        fixed_foreground_voxels=int(fixed_mask.sum()),
        moving_foreground_voxels=int(moving_mask.sum()),
        fixed_face_foreground_share=_face_shares(fixed_mask),
        moving_face_foreground_share=_face_shares(moving_mask),
        fixed_foreground_beyond_moving_face=fixed_beyond,
        moving_foreground_beyond_fixed_face=moving_beyond,
        fixed_foreground_outside_moving=fixed_outside,
        moving_foreground_outside_fixed=moving_outside,
    )
