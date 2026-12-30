"""``cortexnav import``: inspect a NIfTI file or a DICOM folder with the real importer.

Nothing is stored. The command runs :func:`mri_robot_core.image_io.import_volume` and prints
what a project would record: the geometry, the conventions of the file, every decision the
import took, and the content hash of the voxels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import nibabel
import numpy as np
import typer

from mri_robot_cli.console import JsonOption, emit, fail, format_matrix, handled
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io import (
    DicomSeriesInfo,
    ImportedVolume,
    import_volume,
    list_dicom_series,
)
from mri_robot_core.models import AffineSelection, ImportPolicy, SpatialUnit

__all__ = ["describe_series", "describe_volume", "import_command"]


def describe_volume(volume: ImportedVolume) -> dict[str, Any]:
    """Return what an import found, as a JSON-ready mapping.

    Lengths are metres unless the key says otherwise. ``axis_directions`` names the
    anatomical direction each voxel axis points closest to, read from the RAS affine.
    """
    affine = np.asarray(volume.affine_ras_m_from_voxel, dtype=np.float64)
    return {
        "source_format": volume.source_format.value,
        "shape_ijk": list(volume.shape_ijk),
        "dtype": volume.dtype,
        "spacing_m": list(volume.spacing_m),
        "affine_ras_m_from_voxel": affine.tolist(),
        "axis_directions": list(nibabel.orientations.aff2axcodes(affine)),
        "right_handed_index_order": bool(np.linalg.det(affine[:3, :3]) > 0.0),
        "original_convention": volume.original_convention.value,
        "original_units": volume.original_units.value,
        "original_affine_from_voxel": np.asarray(volume.original_affine_from_voxel).tolist(),
        "import_policy": volume.import_policy.model_dump(mode="json"),
        "import_decisions": [item.model_dump(mode="json") for item in volume.import_decisions],
        "metadata": volume.metadata,
        "content_hash": volume.content_hash,
    }


def describe_series(series: tuple[DicomSeriesInfo, ...]) -> list[dict[str, Any]]:
    """Return a DICOM series listing as JSON-ready mappings."""
    return [item.model_dump(mode="json") for item in series]


def _volume_lines(path: Path, found: dict[str, Any]) -> list[str]:
    ni, nj, nk = found["shape_ijk"]
    spacing_mm = " x ".join(f"{value * 1000.0:.4g}" for value in found["spacing_m"])
    axes = ", ".join(
        f"{name} towards {code}" for name, code in zip("ijk", found["axis_directions"], strict=True)
    )
    handed = "right-handed" if found["right_handed_index_order"] else "left-handed"
    lines = [
        f"source:        {path} ({found['source_format']})",
        f"shape (i,j,k): {ni} x {nj} x {nk} voxels, {found['dtype']}",
        f"spacing:       {spacing_mm} mm",
        f"voxel axes:    {axes} ({handed} index order)",
        "affine_ras_m_from_voxel (voxel indices i, j, k to RAS metres):",
        *format_matrix(found["affine_ras_m_from_voxel"]),
        f"file states:   {found['original_convention']} in {found['original_units']}; "
        "kept as original_affine_from_voxel",
    ]
    policy = found["import_policy"]
    lines.append(
        f"policy:        affine selection {policy['affine_selection']}, unit override "
        f"{policy['unit_override'] or 'none'}"
    )
    lines.append("decisions:")
    for decision in found["import_decisions"]:
        by = "automatic" if decision["automatic"] else "chosen by the caller"
        lines.append(f"  {decision['topic']}: {decision['choice']} ({by}). {decision['reason']}")
    if not found["import_decisions"]:
        lines.append("  none")
    lines.append("metadata:")
    for key, value in sorted(found["metadata"].items()):
        lines.append(f"  {key}: {value}")
    lines.append(f"content hash:  {found['content_hash']}")
    return lines


def _series_lines(series: list[dict[str, Any]]) -> list[str]:
    lines = [f"{len(series)} DICOM series:"]
    for item in series:
        if item["supported"]:
            ni, nj, nk = item["shape_ijk"]
            spacing = " x ".join(f"{value * 1000.0:.4g}" for value in item["spacing_m"])
            what = f"{ni} x {nj} x {nk} voxels, {spacing} mm"
        else:
            what = f"not importable [{item['unsupported_code']}]: {item['unsupported_reason']}"
        number = "-" if item["series_number"] is None else str(item["series_number"])
        lines.append(
            f"  --series {item['series_key']}  number {number}, {item['file_count']} file(s), "
            f"{item['modality'] or 'unknown modality'}, {item['transfer_syntax_name']}: {what}"
        )
    return lines


def import_command(
    path: Annotated[
        Path,
        typer.Argument(help="A NIfTI file (.nii, .nii.gz) or a folder holding a DICOM series."),
    ],
    series: Annotated[
        str | None,
        typer.Option(
            "--series",
            help="Series key of the DICOM series to import, as printed by --list-series.",
        ),
    ] = None,
    list_series: Annotated[
        bool,
        typer.Option("--list-series", help="List the DICOM series in the folder and stop."),
    ] = False,
    affine: Annotated[
        AffineSelection,
        typer.Option(
            "--affine",
            help="Which NIfTI affine to use when the sform and the qform disagree.",
        ),
    ] = AffineSelection.AUTOMATIC,
    unit: Annotated[
        SpatialUnit | None,
        typer.Option(
            "--unit",
            help="Length unit to assume when a NIfTI header declares none.",
        ),
    ] = None,
    json_mode: JsonOption = False,
) -> None:
    """Import an image with the real importer and print what was found.

    Prints the grid, the affine to RAS metres, the convention and unit the file states,
    every decision the import took and the content hash. Orientation is never guessed. A
    folder with several DICOM series is listed, and one is chosen with --series.
    """
    with handled(json_mode):
        policy = ImportPolicy(affine_selection=affine, unit_override=unit)
        if list_series:
            listing = describe_series(list_dicom_series(path, policy))
            emit(json_mode, {"path": str(path), "series": listing}, _series_lines(listing))
            return
        try:
            volume = import_volume(path, policy, series_key=series)
        except CortexNavError as error:
            if error.code is not ErrorCode.AMBIGUOUS_SERIES:
                raise
            listing = describe_series(list_dicom_series(path, policy))
            if not json_mode:
                for line in _series_lines(listing):
                    typer.echo(line)
            fail(error, json_mode, extra={"series": listing})
        found = describe_volume(volume)
        emit(json_mode, {"path": str(path), **found}, _volume_lines(path, found))
