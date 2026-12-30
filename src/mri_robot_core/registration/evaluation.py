"""Independent error measurement for registrations.

Fiducial registration error (FRE) is the residual of the fiducials a transform was fitted
to. It measures how well the model fits its own data and says little about error elsewhere.
Target registration error (TRE) is the error at points that took no part in the fit and
whose true positions are known from an independent reference. The two are different
quantities and this module computes only the second.

:func:`evaluate_target_registration_error` refuses to run when an evaluation point is one
of the fitted fiducials, by identifier or by position. Nothing in this package estimates
TRE from fitted fiducials.

The reference positions are supplied by the caller (a benchmark or a test). This module
reads no files.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np

from mri_robot_core.coordinates import Matrix, apply_to_points
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import (
    FRAME_PHANTOM,
    CoreModel,
    Count,
    Identifier,
    NonNegativeFloat,
    PhysicalFrameId,
    Point,
    RegistrationStatus,
    Revision,
    Transform,
    TransformKind,
    Vector3,
)
from mri_robot_core.registration._common import duplicates, positions_m, require_frame
from mri_robot_core.registration.points import PointRegistrationOutcome

__all__ = [
    "INDEPENDENCE_DISTANCE_M",
    "LandmarkErrorSummary",
    "TargetRegistrationError",
    "evaluate_landmark_error",
    "evaluate_target_registration_error",
]

INDEPENDENCE_DISTANCE_M: Final = 1e-6
"""An evaluation point closer than this (1 micrometre) to a fitted fiducial is that fiducial
under another name and is refused."""


class LandmarkErrorSummary(CoreModel):
    """Errors of mapped points against independent reference positions.

    Every length is in metres and every vector is expressed in ``frame``, the parent frame
    of the evaluated transform. ``error_vectors_m[i]`` is the mapped position minus the
    reference position of ``point_ids[i]`` and ``errors_m[i]`` is its length.
    """

    transform_id: Identifier
    frame: PhysicalFrameId
    child_frame: PhysicalFrameId
    point_ids: tuple[Identifier, ...]
    error_vectors_m: tuple[Vector3, ...]
    errors_m: tuple[NonNegativeFloat, ...]
    count: Count
    rms_m: NonNegativeFloat
    mean_m: NonNegativeFloat
    median_m: NonNegativeFloat
    p95_m: NonNegativeFloat
    max_m: NonNegativeFloat


class TargetRegistrationError(LandmarkErrorSummary):
    """Target registration error of a point registration at independent points.

    ``fitted_pair_ids`` lists the pairs that took part in the estimate; none of the
    evaluated points is among them. ``registration_status`` is recorded because an error can
    also be measured for a registration that failed its residual limit.
    """

    registration_id: Identifier
    registration_version: Revision
    registration_status: RegistrationStatus
    fitted_pair_ids: tuple[Identifier, ...]


def _matched_positions(
    points_child: Sequence[Point], reference_points_parent: Sequence[Point]
) -> tuple[list[str], Matrix, Matrix]:
    """Pair evaluation points with reference points by id and return their positions."""
    for what, points in (
        ("evaluation point", points_child),
        ("reference point", reference_points_parent),
    ):
        repeated = duplicates([point.id for point in points])
        if repeated:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"Duplicate {what} id(s): {', '.join(repeated)}.",
                f"point:{repeated[0]}",
                details={"duplicate_ids": repeated},
            )
    if not points_child:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            "No evaluation points were given; an error needs at least one independent point.",
            "evaluation_points",
        )
    reference_by_id = {point.id: point for point in reference_points_parent}
    child_ids = [point.id for point in points_child]
    missing = sorted(set(child_ids) - set(reference_by_id))
    unmatched = sorted(set(reference_by_id) - set(child_ids))
    if missing or unmatched:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            "Evaluation points and reference points must correspond one to one by id; "
            f"without a reference: {', '.join(missing) or 'none'}; without an evaluation "
            f"point: {', '.join(unmatched) or 'none'}.",
            "reference_points",
            details={"missing_reference": missing, "unmatched_reference": unmatched},
        )
    child = positions_m(points_child, name="evaluation points")
    parent = positions_m([reference_by_id[i] for i in child_ids], name="reference points")
    return child_ids, child, parent


def _summary_fields(
    T_parent_from_child: Transform, ids: list[str], child_m: Matrix, parent_m: Matrix
) -> dict[str, object]:
    vectors = apply_to_points(T_parent_from_child.as_array(), child_m) - parent_m
    lengths = np.linalg.norm(vectors, axis=1)
    return {
        "transform_id": T_parent_from_child.id,
        "frame": T_parent_from_child.parent_frame,
        "child_frame": T_parent_from_child.child_frame,
        "point_ids": tuple(ids),
        "error_vectors_m": tuple(tuple(float(v) for v in row) for row in vectors),
        "errors_m": tuple(float(v) for v in lengths),
        "count": len(ids),
        "rms_m": float(np.sqrt((lengths**2).mean())),
        "mean_m": float(lengths.mean()),
        "median_m": float(np.median(lengths)),
        "p95_m": float(np.percentile(lengths, 95.0)),
        "max_m": float(lengths.max()),
    }


def evaluate_landmark_error(
    T_parent_from_child: Transform,
    points_child: Sequence[Point],
    reference_points_parent: Sequence[Point],
) -> LandmarkErrorSummary:
    """Measure a rigid transform against independent landmarks with known positions.

    Each point of ``points_child`` (expressed in the transform's child frame) is mapped
    into the parent frame and compared with the reference point of the same id (expressed
    in the parent frame). All positions are in metres.

    Use this for image registration, with landmarks that the optimiser never saw. For a
    point registration use :func:`evaluate_target_registration_error`, which also checks
    that the points were not fitted.

    Raises ``CortexNavError``: ``INVALID_TRANSFORM`` when the transform is not rigid,
    ``FRAME_MISMATCH`` when points are not in the transform's frames, ``INVALID_INPUT``
    when ids are duplicated or do not correspond one to one.
    """
    if T_parent_from_child.kind is not TransformKind.RIGID:
        raise CortexNavError(
            ErrorCode.INVALID_TRANSFORM,
            f"{T_parent_from_child.name} is a voxel affine; landmark error is measured for a "
            "rigid transform between physical frames.",
            f"transform:{T_parent_from_child.id}",
        )
    require_frame(points_child, T_parent_from_child.child_frame, what="Evaluation points")
    require_frame(
        reference_points_parent, T_parent_from_child.parent_frame, what="Reference points"
    )
    ids, child_m, parent_m = _matched_positions(points_child, reference_points_parent)
    return LandmarkErrorSummary.model_validate(
        _summary_fields(T_parent_from_child, ids, child_m, parent_m)
    )


def evaluate_target_registration_error(
    registration: PointRegistrationOutcome,
    evaluation_points_image: Sequence[Point],
    reference_points_phantom: Sequence[Point],
) -> TargetRegistrationError:
    """Measure target registration error at independent points.

    Parameters
    ----------
    registration:
        The outcome of :func:`~mri_robot_core.registration.register_points`. Its transform
        is evaluated and its pairs define which points count as fitted.
    evaluation_points_image:
        Points in the registration's image frame that took no part in the fit.
    reference_points_phantom:
        The known positions of the same points (same ids) in ``phantom``, from a source
        independent of the registration.

    Raises
    ------
    CortexNavError
        ``INVALID_INPUT`` when an evaluation point is a fitted fiducial: its id equals the
        id of a pair that took part in the estimate or of either point of such a pair, or
        its position lies within :data:`INDEPENDENCE_DISTANCE_M` of a fitted image
        fiducial. A pair counts as fitted when it was included, whether it ended up an
        inlier or a rejected outlier; an excluded pair is independent. Also
        ``REGISTRATION_FAILED`` when the registration produced no transform, and the errors
        of :func:`evaluate_landmark_error`.
    """
    T_phantom_from_image = registration.T_phantom_from_image
    if T_phantom_from_image is None:
        raise CortexNavError(
            ErrorCode.REGISTRATION_FAILED,
            f"Registration {registration.result.id!r} has status "
            f"{registration.result.status.value!r} and produced no transform, so there is "
            "nothing to evaluate.",
            f"registration:{registration.result.id}",
        )
    require_frame(
        evaluation_points_image, registration.result.image_frame, what="Evaluation points"
    )
    require_frame(reference_points_phantom, FRAME_PHANTOM, what="Reference points")
    fitted = [pair for pair in registration.pairs if pair.is_used]
    fitted_ids: set[str] = set()
    for pair in fitted:
        fitted_ids.update((pair.id, pair.image_point.id, pair.phantom_point.id))
    evaluated_ids = {point.id for point in evaluation_points_image} | {
        point.id for point in reference_points_phantom
    }
    reused = sorted(evaluated_ids & fitted_ids)
    if reused:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"Evaluation point(s) {', '.join(reused)} were used to fit registration "
            f"{registration.result.id!r}. Target registration error is measured only at "
            "points that took no part in the fit; the residual of a fitted fiducial is "
            "fiducial registration error.",
            f"point:{reused[0]}",
            details={"fitted_ids": reused},
        )
    ids, image_m, phantom_m = _matched_positions(evaluation_points_image, reference_points_phantom)
    if fitted:
        fitted_image_m = positions_m([pair.image_point for pair in fitted], name="fitted fiducials")
        distance = np.linalg.norm(image_m[:, None, :] - fitted_image_m[None, :, :], axis=2)
        coincident = np.argwhere(distance < INDEPENDENCE_DISTANCE_M)
        if coincident.size:
            evaluation_index, fitted_index = (int(value) for value in coincident[0])
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"Evaluation point {ids[evaluation_index]!r} lies at the position of fitted "
                f"fiducial {fitted[fitted_index].image_point.id!r}; it is the same point under "
                "another id, so its error would not be independent.",
                f"point:{ids[evaluation_index]}",
                details={"fitted_fiducial_id": fitted[fitted_index].image_point.id},
            )
    return TargetRegistrationError.model_validate(
        {
            **_summary_fields(T_phantom_from_image, ids, image_m, phantom_m),
            "registration_id": registration.result.id,
            "registration_version": registration.result.version,
            "registration_status": registration.result.status,
            "fitted_pair_ids": tuple(pair.id for pair in fitted),
        }
    )
