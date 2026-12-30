"""Reflection and unit guards: deliberately wrong inputs, and what became of them.

Four kinds of error are injected: a left/right flip, a factor of one thousand in a length,
a calibration that is not rigid, and a file that does not say its unit. Each case states
what a correct system does with the input and records what happened. Each kind also has a
control: the same input without the error, which must be accepted. A guard that refused
everything would otherwise look perfect.

The cases reach the fiducial registration, the image importer, the tracking calibration,
the transform model and the board tracker.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import numpy as np
from pydantic import ValidationError

from benchmarks import metrics
from benchmarks.context import SuiteContext, SuiteOutput
from benchmarks.shared import tracking_manifest, tracking_sequence
from benchmarks.suites.image_import import AnalyticGrid, landmark_volume, write_nifti
from benchmarks.suites.point_registration import build_pairs, load_design
from mri_robot_core.errors import CortexNavError
from mri_robot_core.image_io import import_volume
from mri_robot_core.models import (
    FRAME_MARKER_BOARD,
    FRAME_PHANTOM,
    ImportPolicy,
    PointRegistrationMethod,
    SpatialUnit,
    Transform,
)
from mri_robot_core.registration import default_point_registration_parameters, register_points
from mri_robot_core.reporting import GUARD_FILE, GuardRow
from mri_robot_tracking.calibration import calibration_from_dict
from mri_robot_tracking.sources import CameraFrame, RecordedSequence
from mri_robot_tracking.tracker import BoardTracker

__all__ = ["run"]

_ACCEPTED: Final = "accepted"
_FLIP: Final = "left_right_flip"
_FACTOR: Final = "factor_1000"
_NON_RIGID: Final = "non_rigid_calibration"
_UNKNOWN: Final = "unknown_unit"

Observation = tuple[str, str, str]
"""What happened: status, error code (empty when none) and a detail text."""


def _observe(action: Callable[[], Observation]) -> Observation:
    """Run ``action`` and turn a structured or validation error into an observation."""
    try:
        return action()
    except CortexNavError as error:
        return "refused", error.code.value, error.message
    except ValidationError as error:
        return "refused", "ValidationError", str(error.errors()[0]["msg"])


def _guard(
    category: str,
    case_id: str,
    subsystem: str,
    injected: str,
    expected: str,
    action: Callable[[], Observation],
    met: Callable[[Observation], bool],
) -> GuardRow:
    observation = _observe(action)
    status, code, detail = observation
    return GuardRow(
        category=category,
        case_id=case_id,
        subsystem=subsystem,
        injected=injected,
        expected=expected,
        observed_status=status,
        observed_code=code,
        detected=met(observation),
        detail=detail,
    )


def _refused_with(*codes: str) -> Callable[[Observation], bool]:
    return lambda observation: observation[0] != _ACCEPTED and observation[1] in codes


def _is_accepted(observation: Observation) -> bool:
    return observation[0] == _ACCEPTED


# --------------------------------------------------------------------------------------
# Fiducial registration
# --------------------------------------------------------------------------------------


def _register(image_m: np.ndarray, phantom_m: np.ndarray, ids: tuple[str, ...]) -> Observation:
    outcome = register_points(
        build_pairs(ids, image_m, phantom_m),
        default_point_registration_parameters(PointRegistrationMethod.WEIGHTED_LEAST_SQUARES),
        registration_id="benchmark-guard",
    )
    diagnostics = outcome.result.diagnostics
    handedness: Any = diagnostics.get("handedness") or {}
    scale: Any = diagnostics.get("scale") or {}
    flags = (
        f"reflection suspected: {bool(handedness.get('reflection_suspected'))}; "
        f"unit error suspected: {bool(scale.get('unit_error_suspected'))}"
    )
    error = outcome.error()
    if error is None:
        return _ACCEPTED, "", flags
    return outcome.status.value, error.code.value, f"{flags}. {error.message}"


def _point_rows(context: SuiteContext) -> list[GuardRow]:
    design = load_design()
    T_image_from_phantom = np.asarray(
        metrics.invert_extended(context.manifest.point_registration.T_phantom_from_image.matrix()),
        dtype=np.float64,
    )
    image = metrics.apply(T_image_from_phantom, design.fiducials_m)
    ids, phantom = design.fiducial_ids, design.fiducials_m
    where = "fiducial registration"
    return [
        _guard(
            _FLIP,
            "points-control",
            where,
            "Nothing: the fiducials as they are",
            "Accepted as valid",
            lambda: _register(image, phantom, ids),
            _is_accepted,
        ),
        _guard(
            _FLIP,
            "points-mirrored-left-right",
            where,
            "The x coordinate of every image fiducial negated, as when LPS is read as RAS",
            "Not valid, with a reflection suspected",
            lambda: _register(image * np.array([-1.0, 1.0, 1.0]), phantom, ids),
            lambda seen: seen[0] != _ACCEPTED and "reflection suspected: True" in seen[2],
        ),
        _guard(
            _FACTOR,
            "points-image-in-millimetres",
            where,
            "Image fiducials given in millimetres where metres are expected",
            "Refused as a unit mismatch",
            lambda: _register(image * 1000.0, phantom, ids),
            _refused_with("UNIT_MISMATCH"),
        ),
        _guard(
            _FACTOR,
            "points-image-thousandth",
            where,
            "Image fiducials one thousand times too small",
            "Refused as a unit mismatch",
            lambda: _register(image * 0.001, phantom, ids),
            _refused_with("UNIT_MISMATCH"),
        ),
    ]


# --------------------------------------------------------------------------------------
# Image import
# --------------------------------------------------------------------------------------


def _import(path: Path, expected_spacing_m: np.ndarray, policy: ImportPolicy | None) -> Observation:
    """Import a file; accepted only when the voxel size comes out as defined."""
    volume = import_volume(path, policy)
    spacing = np.asarray(volume.spacing_m, dtype=np.float64)
    explicit = [d.topic for d in volume.import_decisions if not d.automatic]
    detail = (
        "voxel size "
        + " x ".join(f"{1000 * value:.3f}" for value in spacing)
        + " mm; decisions supplied by the caller: "
        + (", ".join(explicit) or "none")
    )
    if not np.allclose(np.sort(spacing), np.sort(expected_spacing_m), rtol=1e-5):
        return "wrong geometry", "", detail
    return _ACCEPTED, "", detail


def _import_rows(context: SuiteContext) -> list[GuardRow]:
    grid = context.manifest.image_import.grids[0]
    analytic = AnalyticGrid(grid)
    affine = analytic.affine_ras_m()
    data = landmark_volume(grid, np.zeros((0, 3), dtype=np.int64))
    spacing = np.array(grid.spacing_m)
    directory = context.work_dir / "guards"
    directory.mkdir(parents=True, exist_ok=True)

    def written(name: str, **options: Any) -> Path:
        path = directory / f"{name}.nii.gz"
        path.unlink(missing_ok=True)
        write_nifti(path, data, affine, **options)
        return path

    mirrored = affine.copy()
    mirrored[0, :] *= -1.0
    where = "image import"
    millimetres = ImportPolicy(unit_override=SpatialUnit.MILLIMETRE)
    return [
        _guard(
            _FACTOR,
            "nifti-control",
            where,
            "Nothing: a NIfTI file in millimetres that says so",
            "Imported with the defined voxel size",
            lambda: _import(written("control"), spacing, None),
            _is_accepted,
        ),
        _guard(
            _FLIP,
            "nifti-sform-mirrors-qform",
            where,
            "A NIfTI file whose sform is the left/right mirror image of its qform",
            "Refused as an ambiguous affine",
            lambda: _import(written("mirror", sform_ras_m=mirrored), spacing, None),
            _refused_with("AMBIGUOUS_AFFINE"),
        ),
        _guard(
            _FACTOR,
            "nifti-millimetres-declared-metres",
            where,
            "A NIfTI file in millimetres whose header declares metres",
            "Refused as a unit mismatch",
            lambda: _import(written("metres", unit="meter"), spacing, None),
            _refused_with("UNIT_MISMATCH"),
        ),
        _guard(
            _FACTOR,
            "nifti-millimetres-declared-micrometres",
            where,
            "A NIfTI file in millimetres whose header declares micrometres",
            "Refused as a unit mismatch",
            lambda: _import(written("microns", unit="micron"), spacing, None),
            _refused_with("UNIT_MISMATCH"),
        ),
        _guard(
            _UNKNOWN,
            "nifti-unit-not-declared",
            where,
            "A NIfTI file whose header declares no spatial unit",
            "Refused: the unit is unknown and is not guessed",
            lambda: _import(written("unknown", unit="unknown"), spacing, None),
            _refused_with("UNKNOWN_SPATIAL_UNITS"),
        ),
        _guard(
            _UNKNOWN,
            "nifti-unit-supplied-by-caller",
            where,
            "The same file, imported with millimetres stated explicitly by the caller",
            "Imported with the defined voxel size, the unit recorded as the caller's choice",
            lambda: _import(written("override", unit="unknown"), spacing, millimetres),
            lambda seen: _is_accepted(seen) and "caller: none" not in seen[2],
        ),
    ]


# --------------------------------------------------------------------------------------
# Calibration and transforms
# --------------------------------------------------------------------------------------


def _calibration(change: Callable[[dict[str, Any]], None]) -> Observation:
    record = tracking_manifest().calibration.model_dump(mode="json")
    change(record)
    calibration_from_dict(record)
    return _ACCEPTED, "", "the calibration record validated"


def _scale_rotation(record: dict[str, Any], name: str, factor: np.ndarray) -> None:
    matrix = np.array(record[name]["matrix"], dtype=np.float64)
    matrix[:3, :3] = matrix[:3, :3] @ factor
    record[name]["matrix"] = matrix.tolist()


def _scale_translation(record: dict[str, Any], name: str, factor: float) -> None:
    matrix = np.array(record[name]["matrix"], dtype=np.float64)
    matrix[:3, 3] *= factor
    record[name]["matrix"] = matrix.tolist()


def _transform(matrix: np.ndarray) -> Observation:
    Transform(
        id="benchmark-guard",
        parent_frame=FRAME_MARKER_BOARD,
        child_frame=FRAME_PHANTOM,
        matrix=matrix.tolist(),
        source="benchmark fixture",
    )
    return _ACCEPTED, "", "the transform validated"


def _calibration_rows() -> list[GuardRow]:
    board = "T_marker_board_from_phantom"
    camera = "T_base_link_from_camera"
    shear = np.eye(3)
    shear[0, 1] = 0.03
    rigid = metrics.rigid(metrics.axis_angle_matrix([0.2, -0.5, 0.8], 0.4), [0.02, -0.01, 0.05])
    scaled = rigid.copy()
    scaled[:3, :3] *= 1.02
    where = "tracking calibration"
    refused = _refused_with("CALIBRATION_INVALID")
    return [
        _guard(
            _NON_RIGID,
            "calibration-control",
            where,
            "Nothing: the declared calibration",
            "Accepted",
            lambda: _calibration(lambda record: None),
            _is_accepted,
        ),
        _guard(
            _NON_RIGID,
            "calibration-scaled-rotation",
            where,
            f"{board} with its rotation scaled by 1.02",
            "Refused as an invalid calibration",
            lambda: _calibration(lambda r: _scale_rotation(r, board, 1.02 * np.eye(3))),
            refused,
        ),
        _guard(
            _NON_RIGID,
            "calibration-sheared",
            where,
            f"{camera} with a shear of 0.03 in its rotation",
            "Refused as an invalid calibration",
            lambda: _calibration(lambda r: _scale_rotation(r, camera, shear)),
            refused,
        ),
        _guard(
            _FLIP,
            "calibration-mirrored",
            where,
            f"{board} with one axis of its rotation negated",
            "Refused as an invalid calibration",
            lambda: _calibration(lambda r: _scale_rotation(r, board, np.diag([-1.0, 1.0, 1.0]))),
            refused,
        ),
        _guard(
            _FACTOR,
            "calibration-translation-in-millimetres",
            where,
            f"{camera} with its translation in millimetres",
            "Refused as an invalid calibration",
            lambda: _calibration(lambda r: _scale_translation(r, camera, 1000.0)),
            refused,
        ),
        _guard(
            _NON_RIGID,
            "transform-control",
            "transform model",
            "Nothing: a rigid transform",
            "Accepted",
            lambda: _transform(rigid),
            _is_accepted,
        ),
        _guard(
            _NON_RIGID,
            "transform-scaled",
            "transform model",
            "A transform declared rigid whose rotation is scaled by 1.02",
            "Refused when the transform is built",
            lambda: _transform(scaled),
            _refused_with("ValidationError"),
        ),
    ]


# --------------------------------------------------------------------------------------
# Tracking
# --------------------------------------------------------------------------------------


def _track(frame: CameraFrame, mirror: bool) -> Observation:
    manifest = tracking_manifest()
    image = frame.image
    assert image is not None, "the first frame of the clean sequence has an image"
    if mirror:
        image = np.ascontiguousarray(image[:, ::-1])
    shown = CameraFrame(frame.index, image, frame.acquisition_monotonic_ns, frame.acquisition_utc)
    sample = BoardTracker(manifest.calibration, manifest.policy).process(shown)
    detail = f"{sample.visible_marker_count} markers seen; {sample.validity_detail}".strip("; ")
    if sample.valid:
        return _ACCEPTED, "", detail
    return sample.validity_reason.value, "", detail


def _tracking_rows(context: SuiteContext) -> list[GuardRow]:
    manifest = tracking_manifest()
    paths = tracking_sequence(context, manifest, "clean-static")
    sequence = RecordedSequence(paths.observation_dir, manifest.calibration)
    frame = next(iter(sequence.frames(0)))
    where = "board tracker"
    return [
        _guard(
            _FLIP,
            "camera-image-control",
            where,
            "Nothing: the first frame of the clean static sequence",
            "A pose is accepted",
            lambda: _track(frame, mirror=False),
            _is_accepted,
        ),
        _guard(
            _FLIP,
            "camera-image-mirrored",
            where,
            "The same frame mirrored left to right",
            "No pose is accepted",
            lambda: _track(frame, mirror=True),
            lambda seen: not _is_accepted(seen),
        ),
    ]


def run(context: SuiteContext) -> SuiteOutput:
    """Run every guard case and return the rows."""
    rows = [
        *_point_rows(context),
        *_import_rows(context),
        *_calibration_rows(),
        *_tracking_rows(context),
    ]
    missed = [row.case_id for row in rows if not row.detected]
    context.log(
        f"guards: {len(rows) - len(missed)} of {len(rows)} cases as expected"
        + (f"; not as expected: {', '.join(missed)}" if missed else "")
    )
    controls = sum(row.case_id.endswith("control") for row in rows)
    return SuiteOutput(
        {GUARD_FILE: rows}, {"injected errors": len(rows) - controls, "controls": controls}
    )
