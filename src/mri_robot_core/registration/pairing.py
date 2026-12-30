"""Explicit fiducial correspondences.

A registration is only as good as its correspondences, so they are built explicitly and a
fiducial without a partner is reported, never dropped. :func:`build_fiducial_pairs` joins
image fiducials to phantom fiducials by an explicit id mapping or, failing that, by equal
labels.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import FRAME_PHANTOM, Fiducial, FiducialPair, is_image_frame
from mri_robot_core.registration._common import duplicates, require_frame

__all__ = ["build_fiducial_pairs"]


def build_fiducial_pairs(
    image_fiducials: Sequence[Fiducial],
    phantom_fiducials: Sequence[Fiducial],
    *,
    correspondences: Mapping[str, str] | None = None,
    require_all_phantom: bool = True,
) -> list[FiducialPair]:
    """Pair image fiducials with phantom fiducials and report missing correspondences.

    Parameters
    ----------
    image_fiducials:
        Landmarks measured in one image frame.
    phantom_fiducials:
        The known landmarks in ``phantom``.
    correspondences:
        Maps the id of each image fiducial to the id of its phantom fiducial. ``None``
        pairs the fiducials whose labels are equal.
    require_all_phantom:
        When true, a phantom fiducial without an image partner is an error too. Pass false
        when only some of the phantom's landmarks were marked in the image.

    Returns
    -------
    list[FiducialPair]
        One pair per image fiducial, in the order of ``image_fiducials``. A pair's id and
        label are those of its image fiducial.

    Raises
    ------
    CortexNavError
        ``INVALID_INPUT`` listing every missing correspondence, duplicate id, duplicate
        label or phantom fiducial claimed twice; ``FRAME_MISMATCH`` for points outside the
        expected frames.
    """
    image_fiducials = tuple(image_fiducials)
    phantom_fiducials = tuple(phantom_fiducials)
    if image_fiducials:
        frame = image_fiducials[0].frame
        if not is_image_frame(frame):
            raise CortexNavError(
                ErrorCode.FRAME_MISMATCH,
                f"Image fiducials are expressed in an image frame; {frame!r} is not one.",
                f"point:{image_fiducials[0].id}",
            )
        require_frame(image_fiducials, frame, what="Image fiducials")
    require_frame(phantom_fiducials, FRAME_PHANTOM, what="Phantom fiducials")
    for what, ids in (
        ("image fiducial", [point.id for point in image_fiducials]),
        ("phantom fiducial", [point.id for point in phantom_fiducials]),
    ):
        repeated = duplicates(ids)
        if repeated:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"Duplicate {what} id(s): {', '.join(repeated)}.",
                f"point:{repeated[0]}",
                details={"duplicate_ids": repeated, "kind": what},
            )
    if correspondences is None:
        for what, points in (("image", image_fiducials), ("phantom", phantom_fiducials)):
            repeated = duplicates([point.label for point in points])
            if repeated:
                raise CortexNavError(
                    ErrorCode.INVALID_INPUT,
                    f"The {what} fiducials share the label(s) {', '.join(repeated)}, so "
                    "labels cannot decide the correspondence. Rename them or pass the "
                    "correspondences explicitly.",
                    f"point:{next(p.id for p in points if p.label == repeated[0])}",
                    details={"duplicate_labels": repeated, "set": what},
                )
        id_of_label = {point.label: point.id for point in phantom_fiducials}
        partner_id = {point.id: id_of_label.get(point.label) for point in image_fiducials}
    else:
        partner_id = {point.id: correspondences.get(point.id) for point in image_fiducials}
    phantom_by_id = {point.id: point for point in phantom_fiducials}
    missing_image = sorted(
        point_id for point_id, partner in partner_id.items() if partner not in phantom_by_id
    )
    claimed = [partner for partner in partner_id.values() if partner in phantom_by_id]
    claimed_twice = duplicates([partner for partner in claimed if partner is not None])
    missing_phantom = sorted(set(phantom_by_id) - set(claimed)) if require_all_phantom else []
    if missing_image or missing_phantom or claimed_twice:
        problems = []
        if missing_image:
            problems.append(
                f"image fiducial(s) without a phantom partner: {', '.join(missing_image)}"
            )
        if missing_phantom:
            problems.append(
                f"phantom fiducial(s) without an image partner: {', '.join(missing_phantom)}"
            )
        if claimed_twice:
            problems.append(
                f"phantom fiducial(s) paired with more than one image fiducial: "
                f"{', '.join(claimed_twice)}"
            )
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The fiducial correspondences are incomplete: {'; '.join(problems)}.",
            "fiducial_pairs",
            details={
                "image_without_partner": missing_image,
                "phantom_without_partner": missing_phantom,
                "phantom_claimed_twice": claimed_twice,
            },
        )
    pairs = []
    for point in image_fiducials:
        partner = partner_id[point.id]
        assert partner is not None
        pairs.append(
            FiducialPair(
                id=point.id,
                label=point.label,
                image_point=point,
                phantom_point=phantom_by_id[partner],
            )
        )
    return pairs
