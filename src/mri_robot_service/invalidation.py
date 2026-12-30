"""Which stored results an edit makes stale.

The rule is the one of :mod:`mri_robot_core.navigation`: ``DEPENDENCY_RULES`` says what each
kind of result depends on, and ``invalidated_by`` follows it from the edited object to every
result that used it, directly or through another result. This module only translates between
the project's object keys and that vocabulary.

* A fiducial pair is added, changed or removed: every point registration, then the plans
  that used one of them.
* A volume is replaced or removed: the registrations that used it, then the plans that used
  those or the volume.
* A target is changed or removed: the plans to that target.
* A camera or marker board calibration is replaced or removed: the plans that used it.
* A registration is stored again, or removed: the plans that used it.

When a registration is marked invalid, the transforms it produced are marked too, so code
that reads a transform alone sees ``valid=False``. An object that the edit itself stored is
never marked by that edit. Reports are dated records of the revisions they measured and are
not marked; they state their input revisions.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Final

from mri_robot_core.models import ImageRegistrationResult, PointRegistrationResult
from mri_robot_core.navigation import (
    ObjectKind,
    ObjectRef,
    StoredResult,
    invalidated_by,
    stored_image_registration,
    stored_plan,
    stored_point_registration,
)
from mri_robot_core.project import (
    Change,
    ChangeKind,
    InvalidationRequest,
    ProjectManifest,
    object_key,
)

__all__ = ["dependency_invalidation_rule", "edited_object"]

_KIND_OF_KEY: Final[dict[str, ObjectKind]] = {
    "fiducial_pair": ObjectKind.FIDUCIALS,
    "volume": ObjectKind.VOLUME,
    "target": ObjectKind.TARGET,
    "camera_calibration": ObjectKind.CAMERA_CALIBRATION,
    "board_calibration": ObjectKind.BOARD_CALIBRATION,
    "transform": ObjectKind.TOOL_CALIBRATION,
    "point_registration": ObjectKind.POINT_REGISTRATION,
    "image_registration": ObjectKind.IMAGE_REGISTRATION,
}
"""The dependency kind an edited object key stands for. A stored transform counts as a tool
calibration: a plan names the transform it used for the tool by id, and no other result
depends on a transform directly."""


def edited_object(key: str) -> ObjectRef | None:
    """The dependency reference of an edited object key, or ``None`` when nothing depends on it.

    Fiducial pairs are one input together: an edit of any pair is an edit of ``fiducials``.
    """
    kind_name, _, object_id = key.partition(":")
    kind = _KIND_OF_KEY.get(kind_name)
    if kind is None or not object_id:
        return None
    if kind is ObjectKind.FIDUCIALS:
        return ObjectRef(kind=kind)
    return ObjectRef(kind=kind, id=object_id)


def _stored_results(manifest: ProjectManifest) -> list[StoredResult]:
    return [
        *(stored_point_registration(item) for item in manifest.point_registrations.values()),
        *(stored_image_registration(item) for item in manifest.image_registrations.values()),
        *(stored_plan(item) for item in manifest.robot_plans.values()),
    ]


def _output_transform_keys(manifest: ProjectManifest, key: str) -> list[str]:
    registration = manifest.get_object(key)
    if not isinstance(registration, (PointRegistrationResult, ImageRegistrationResult)):
        return []
    return [object_key("transform", item) for item in registration.output_transform_ids]


def dependency_invalidation_rule(
    manifest: ProjectManifest, changes: Sequence[Change]
) -> Iterable[InvalidationRequest]:
    """Name every stored result the changes of one edit make stale, with the reason.

    ``manifest`` is the project as it will be saved. Each result is named once, for the
    first change that reaches it, and ``caused_by`` is the key of that change.
    """
    stored_now = {change.key for change in changes if change.kind is not ChangeKind.REMOVED}
    results = _stored_results(manifest)
    requests: dict[str, InvalidationRequest] = {}
    seen_edits: set[str] = set()
    for change in changes:
        edited = edited_object(change.key)
        if edited is None or str(edited) in seen_edits:
            continue
        seen_edits.add(str(edited))
        for item in invalidated_by(edited, results):
            key = str(item.ref)
            if key in stored_now or key in requests:
                continue
            requests[key] = InvalidationRequest(
                key=key, reason=item.explanation, caused_by=change.key
            )
            for transform_key in _output_transform_keys(manifest, key):
                if transform_key not in stored_now and transform_key not in requests:
                    requests[transform_key] = InvalidationRequest(
                        key=transform_key,
                        reason=f"{transform_key} is out of date because {key} is: "
                        f"{item.explanation}",
                        caused_by=change.key,
                    )
    return list(requests.values())
