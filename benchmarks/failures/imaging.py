"""Scenarios 1 to 8: orientation, units, headers, series, landmarks and image registration."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import nibabel as nib
import numpy as np
import pydicom

from benchmarks.failures.stage import Scenario, Seen, Stage, Variant, error_evidence
from benchmarks.live.bench import refusal
from benchmarks.live.checks import exists
from benchmarks.live.project import (
    FIXED_VOLUME,
    LiveProject,
    altered_tracking_manifest,
)
from benchmarks.suites.image_registration import build_pair
from mri_robot_core.registration import GridImage

__all__ = ["IMAGING"]

_RETRY_OK: Final = "corrected: valid, usable"
_FIDUCIALS: Final = ("fiducials/",)
"""The clicked positions are what these scenarios put wrong and then right again."""


# --------------------------------------------------------------------------------------
# Fiducials: orientation, units, geometry, identity
# --------------------------------------------------------------------------------------


def _describe(view: dict[str, Any]) -> str:
    registration = view["registration"]
    usable = "usable" if view["usable"] else "not usable"
    code = f", {view['error_code']}" if view["error_code"] else ""
    return f"{registration['status']}, {usable}{code}"


def _registration_evidence(view: dict[str, Any]) -> dict[str, Any]:
    registration = view["registration"]
    return {
        "registration": registration["id"],
        "code": view["error_code"],
        "message": registration["status_detail"],
        "fre_rms_m": registration.get("fre_rms_m"),
        "outlier_ids": list(registration.get("outlier_ids") or ()),
    }


def _with_pairs(
    project: LiveProject, change: Callable[[list[dict[str, Any]]], None]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Register altered pairs, then the right ones again; returns both stored results."""
    pairs = project.annotated_pairs()
    change(pairs)
    project.put_pairs(pairs)
    wrong = project.register_points("altered")
    project.put_pairs(project.annotated_pairs())
    right = project.register_points("corrected")
    return wrong, right


def _position(pair: dict[str, Any]) -> list[float]:
    position: list[float] = pair["image_point"]["position_m"]
    return position


def _mirrored(_stage: Stage, project: LiveProject) -> Seen:
    def mirror(pairs: list[dict[str, Any]]) -> None:
        for pair in pairs:
            _position(pair)[0] *= -1.0

    wrong, right = _with_pairs(project, mirror)
    suspected = wrong["registration"]["diagnostics"]["handedness"]["reflection_suspected"]
    return Seen(
        f"{_describe(wrong)}, reflection {'suspected' if suspected else 'not suspected'}; "
        f"corrected: {_describe(right)}",
        _registration_evidence(wrong),
        _FIDUCIALS,
    )


def _millimetres(_stage: Stage, project: LiveProject) -> Seen:
    def scale(pairs: list[dict[str, Any]]) -> None:
        for pair in pairs:
            pair["image_point"]["position_m"] = [1000.0 * value for value in _position(pair)]

    wrong, right = _with_pairs(project, scale)
    return Seen(
        f"{_describe(wrong)}; corrected: {_describe(right)}",
        _registration_evidence(wrong),
        _FIDUCIALS,
    )


def _refused_setup(
    stage: Stage, project: LiveProject, name: str, change: Callable[[dict[str, Any]], None]
) -> Seen:
    """Offer a tracking manifest with an altered calibration, then the default one."""
    path = altered_tracking_manifest(
        stage.folder(name) / "tracking.json", change, refresh_checksum=False
    )
    error = refusal(lambda: project.setup(tracking_manifest_path=path))
    installed = project.get("/navigation/setup")["installed"]
    default = project.setup()
    return Seen(
        f"setup {'accepted' if error is None else f'refused, {error.code.value}'}, "
        f"{'something' if installed else 'nothing'} stored; default setup "
        f"{'usable' if default['usable'] else 'not usable'}",
        error_evidence(error),
    )


def _extrinsic_in_millimetres(stage: Stage, project: LiveProject) -> Seen:
    def scale(calibration: dict[str, Any]) -> None:
        for row in calibration["T_base_link_from_camera"]["matrix"][:3]:
            row[3] *= 1000.0

    return _refused_setup(stage, project, "extrinsic_mm", scale)


def _marker_in_millimetres(stage: Stage, project: LiveProject) -> Seen:
    def scale(calibration: dict[str, Any]) -> None:
        calibration["board"]["marker_length_m"] *= 1000.0
        calibration["board"]["marker_separation_m"] *= 1000.0

    return _refused_setup(stage, project, "marker_mm", scale)


def _line(stage: Stage, project: LiveProject, offset_m: float) -> Seen:
    """Put all clicked and designed points on a line, every second one ``offset_m`` beside it."""
    step = stage.sizes.collinear_spacing_m
    along, beside = np.array([0.6, 0.48, 0.64]), np.array([0.8, -0.36, -0.48])

    def line_up(pairs: list[dict[str, Any]]) -> None:
        for index, pair in enumerate(pairs):
            point = [
                float(value) for value in index * step * along + (index % 2) * offset_m * beside
            ]
            pair["image_point"]["position_m"] = point
            del pair["phantom_fiducial_id"]
            pair["phantom_point"] = {
                "frame": "phantom",
                "position_m": point,
                "provenance": "simulated_annotation",
            }

    wrong, right = _with_pairs(project, line_up)
    transform = "no transform" if wrong["T_phantom_from_image"] is None else "a transform"
    return Seen(
        f"{_describe(wrong)}, {transform}; corrected: {_describe(right)}",
        _registration_evidence(wrong),
        _FIDUCIALS,
    )


def _collinear(stage: Stage, project: LiveProject) -> Seen:
    return _line(stage, project, 0.0)


def _nearly_collinear(stage: Stage, project: LiveProject) -> Seen:
    return _line(stage, project, stage.sizes.nearly_collinear_offset_m)


def _both_methods(project: LiveProject, change: Callable[[list[dict[str, Any]]], None]) -> Seen:
    """Fit altered pairs with the ordinary and with the robust method."""
    pairs = project.annotated_pairs()
    change(pairs)
    project.put_pairs(pairs)
    ordinary = project.register_points("ordinary")
    robust = project.register_points(
        "robust", method="ransac_weighted_refinement", ransac_seed=20261230
    )
    outliers = sorted(robust["registration"]["outlier_ids"])
    return Seen(
        f"ordinary fit: {_describe(ordinary)}; robust fit: {_describe(robust)}, set aside "
        + (" and ".join(outliers) or "none"),
        {
            "ordinary": _registration_evidence(ordinary),
            "robust": _registration_evidence(robust),
        },
        _FIDUCIALS,
    )


def _swapped(stage: Stage, project: LiveProject) -> Seen:
    def swap(pairs: list[dict[str, Any]]) -> None:
        first, second = (
            next(pair for pair in pairs if pair["id"] == name)
            for name in stage.sizes.swapped_fiducials
        )
        first["image_point"], second["image_point"] = second["image_point"], first["image_point"]

    return _both_methods(project, swap)


def _displaced(stage: Stage, project: LiveProject) -> Seen:
    def displace(pairs: list[dict[str, Any]]) -> None:
        pair = next(item for item in pairs if item["id"] == stage.sizes.displaced_fiducial)
        moved = np.array(_position(pair)) + np.array(stage.sizes.displacement_m)
        pair["image_point"]["position_m"] = [float(value) for value in moved]

    return _both_methods(project, displace)


# --------------------------------------------------------------------------------------
# Image files
# --------------------------------------------------------------------------------------


def _refused_import(
    project: LiveProject, source: Path, again: Callable[[], dict[str, Any]], how: str
) -> Seen:
    """Import a source that must fail, check that nothing was stored, then import it right."""
    job = project.import_job(source, "moving", "altered")
    stored = exists(project, "/volumes/altered")
    second = again()
    code = "" if job["error"] is None else f", {job['error']['code']}"
    return Seen(
        f"import {job['state']}{code}, {'a' if stored else 'no'} volume stored; {how}: "
        f"{second['state']}",
        {"job": job["id"], **error_evidence(job["error"])},
    )


def _two_affines(stage: Stage, project: LiveProject) -> Seen:
    image = nib.Nifti1Image.from_filename(project.nifti(FIXED_VOLUME))
    shifted = image.affine.copy()
    shifted[:3, 3] += 1000.0 * np.array(stage.sizes.qform_shift_m)
    image.set_qform(shifted, code=1)
    image.set_sform(image.affine, code=1)
    path = stage.folder("two_affines") / "two_affines.nii.gz"
    nib.save(image, path)
    return _refused_import(
        project,
        path,
        lambda: project.import_job(path, "moving", "chosen", affine_selection="sform"),
        "with the sform chosen",
    )


def _mixed_series(_stage: Stage, project: LiveProject) -> Seen:
    folder = project.dicom(FIXED_VOLUME).parent
    listed = project.get("/volumes/series", path=str(project.dicom(FIXED_VOLUME)))["series"]
    return _refused_import(
        project,
        folder,
        lambda: project.import_job(folder, "moving", "chosen", series_key=listed[0]["series_key"]),
        "with one series named",
    )


def _altered_series(
    stage: Stage, project: LiveProject, name: str, change: Callable[[list[Path]], None]
) -> Seen:
    """Copy the DICOM series, change it, and import it; then import the original."""
    original = project.dicom(FIXED_VOLUME)
    folder = stage.folder("series") / name
    shutil.copytree(original, folder)

    def height(path: Path) -> float:
        header = pydicom.dcmread(path, stop_before_pixels=True)
        row = [float(value) for value in header.ImageOrientationPatient]
        normal = np.cross(row[:3], row[3:])
        return float(normal @ np.array([float(value) for value in header.ImagePositionPatient]))

    change(sorted(folder.iterdir(), key=height))
    return _refused_import(
        project,
        folder,
        lambda: project.import_job(original, "moving", "original"),
        "the unaltered series",
    )


def _edit(path: Path, change: Callable[[pydicom.Dataset], object]) -> None:
    dataset = pydicom.dcmread(path)
    change(dataset)
    dataset.save_as(path, enforce_file_format=True)


def _duplicate_slice(stage: Stage, project: LiveProject) -> Seen:
    def duplicate(slices: list[Path]) -> None:
        middle = len(slices) // 2
        position = pydicom.dcmread(slices[middle], stop_before_pixels=True).ImagePositionPatient
        _edit(slices[middle + 1], lambda data: setattr(data, "ImagePositionPatient", position))

    return _altered_series(stage, project, "duplicate", duplicate)


def _missing_slice(stage: Stage, project: LiveProject) -> Seen:
    return _altered_series(
        stage, project, "missing_slice", lambda slices: slices[len(slices) // 2].unlink()
    )


def _missing_position(stage: Stage, project: LiveProject) -> Seen:
    def remove(slices: list[Path]) -> None:
        _edit(slices[len(slices) // 2], lambda data: data.pop("ImagePositionPatient"))

    return _altered_series(stage, project, "missing_position", remove)


def _irregular_slice(stage: Stage, project: LiveProject) -> Seen:
    def shift(slices: list[Path]) -> None:
        def move(data: pydicom.Dataset) -> None:
            row = [float(value) for value in data.ImageOrientationPatient]
            normal = np.cross(row[:3], row[3:])
            moved = np.array([float(value) for value in data.ImagePositionPatient])
            moved = moved + 1000.0 * stage.sizes.slice_shift_m * normal
            data.ImagePositionPatient = [f"{value:.6f}" for value in moved]

        _edit(slices[len(slices) // 2], move)

    return _altered_series(stage, project, "irregular", shift)


# --------------------------------------------------------------------------------------
# Image registration
# --------------------------------------------------------------------------------------


def _write_grid(image: GridImage, path: Path) -> Path:
    """Write a rendered image as NIfTI. Both use RAS axes; the file is in millimetres."""
    affine = np.array(image.affine_ras_m_from_voxel, dtype=np.float64)
    affine[:3] *= 1000.0
    volume = nib.Nifti1Image(np.asarray(image.data_ijk, dtype=np.float32), affine)
    volume.header.set_xyzt_units("mm")
    volume.set_qform(affine, code=1)
    volume.set_sform(affine, code=1)
    nib.save(volume, path)
    return path


def _outside_capture_range(stage: Stage, project: LiveProject) -> Seen:
    settings = stage.context.manifest.image_registration
    case = next(item for item in settings.cases if item.id == stage.sizes.image_case)
    pair = build_pair(settings, "quick", case)
    folder = stage.folder("outside_capture_range")
    turned = LiveProject.empty(stage.bench, stage.dataset, "Turned images")
    for volume_id, role, image in (
        ("fixed", "fixed", pair.fixed),
        ("moving", "moving", pair.moving),
    ):
        path = _write_grid(image, folder / f"{volume_id}.nii.gz")
        turned.require(turned.import_job(path, role, volume_id))
    job = turned.run_job(
        "/registrations/images", {"registration_id": "turned", "moving_volume_id": "moving"}
    )
    turned.require(job)
    view = turned.get("/registrations/images/turned")
    transform = view["T_image_moving_from_image_reference"]
    offered = transform is not None and transform["valid"]
    return Seen(
        f"{_describe(view)}, {'a valid' if offered else 'no valid'} transform; both images "
        f"{'kept' if not turned.get('/integrity', mode='hash')['issues'] else 'damaged'}",
        {
            "job": job["id"],
            "registration_project": turned.id,
            "code": view["error_code"],
            "quality_flags": view["registration"]["diagnostics"].get("quality_flags"),
        },
    )


# --------------------------------------------------------------------------------------
# The declarations
# --------------------------------------------------------------------------------------

_NOT_USABLE: Final = "excessive_residual, not usable, REGISTRATION_QUALITY_FAILED"
_DEGENERATE: Final = (
    f"degenerate_geometry, not usable, DEGENERATE_FIDUCIALS, no transform; {_RETRY_OK}"
)
_SETUP_REFUSED: Final = "setup refused, CALIBRATION_INVALID, nothing stored; default setup usable"
_SERIES_REFUSED: Final = (
    "import FAILED, UNSUPPORTED_DICOM, no volume stored; the unaltered series: SUCCEEDED"
)

IMAGING: Final = (
    Scenario(
        "left_right_orientation",
        "Left/right orientation error",
        (
            Variant(
                "mirrored-clicks",
                "The x coordinate of every clicked fiducial has the wrong sign, as after "
                "reading an image with left and right exchanged.",
                f"{_NOT_USABLE}, reflection suspected; {_RETRY_OK}",
                _mirrored,
            ),
        ),
    ),
    Scenario(
        "unit_calibration",
        "Incorrect mm/m calibration",
        (
            Variant(
                "clicks-in-millimetres",
                "The clicked fiducials are sent in millimetres where metres are expected.",
                f"excessive_residual, not usable, UNIT_MISMATCH; {_RETRY_OK}",
                _millimetres,
            ),
            Variant(
                "camera-pose-in-millimetres",
                "The camera position in the calibration file is in millimetres.",
                _SETUP_REFUSED,
                _extrinsic_in_millimetres,
            ),
            Variant(
                "marker-size-in-millimetres",
                "The marker length and separation in the calibration file are in millimetres.",
                _SETUP_REFUSED,
                _marker_in_millimetres,
            ),
        ),
    ),
    Scenario(
        "ambiguous_nifti",
        "Ambiguous NIfTI qform/sform",
        (
            Variant(
                "two-affines",
                "The qform of a NIfTI file is shifted against its sform by 3.9 mm; both are "
                "marked as scanner coordinates.",
                "import FAILED, AMBIGUOUS_AFFINE, no volume stored; with the sform chosen: "
                "SUCCEEDED",
                _two_affines,
            ),
        ),
    ),
    Scenario(
        "mixed_dicom",
        "Mixed DICOM series and duplicate slice positions",
        (
            Variant(
                "mixed-series",
                "A folder that holds two DICOM series is imported without naming one.",
                "import FAILED, AMBIGUOUS_SERIES, no volume stored; with one series named: "
                "SUCCEEDED",
                _mixed_series,
            ),
            Variant(
                "duplicate-position",
                "Two slices of a series carry the same ImagePositionPatient.",
                _SERIES_REFUSED,
                _duplicate_slice,
            ),
        ),
    ),
    Scenario(
        "irregular_dicom",
        "Missing/irregular DICOM slice geometry",
        (
            Variant(
                "missing-slice",
                "The middle slice of a series is deleted.",
                _SERIES_REFUSED,
                _missing_slice,
            ),
            Variant(
                "missing-position",
                "ImagePositionPatient is removed from the middle slice.",
                _SERIES_REFUSED,
                _missing_position,
            ),
            Variant(
                "irregular-spacing",
                "The middle slice is shifted by 0.7 mm along the slice normal.",
                _SERIES_REFUSED,
                _irregular_slice,
            ),
        ),
    ),
    Scenario(
        "degenerate_fiducials",
        "Collinear or nearly degenerate fiducials",
        (
            Variant("collinear", "All fiducials lie on one line.", _DEGENERATE, _collinear),
            Variant(
                "nearly-collinear",
                "Every second fiducial lies 0.2 mm beside the line.",
                _DEGENERATE,
                _nearly_collinear,
            ),
        ),
    ),
    Scenario(
        "swapped_fiducials",
        "Swapped fiducial identities and outliers",
        (
            Variant(
                "swapped-identities",
                "The clicks of F02 and F08 are exchanged.",
                f"ordinary fit: {_NOT_USABLE}; robust fit: valid, usable, set aside F02 and F08",
                _swapped,
            ),
            Variant(
                "outlier",
                "The click of F04 is displaced by 19.3 mm.",
                f"ordinary fit: {_NOT_USABLE}; robust fit: valid, usable, set aside F04",
                _displaced,
            ),
        ),
    ),
    Scenario(
        "outside_capture_range",
        "Image registration outside its capture range",
        (
            Variant(
                "turned-by-90-degrees",
                "The moving image is turned by 90 degrees against the fixed one, far outside "
                "the documented capture range.",
                f"{_NOT_USABLE}, no valid transform; both images kept",
                _outside_capture_range,
            ),
        ),
    ),
)
