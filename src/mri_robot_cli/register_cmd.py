"""``cortexnav register points`` and ``cortexnav register images``.

Both run a registration of :mod:`mri_robot_core.registration` on files and write the result
record and the transforms as JSON. Lengths are metres, transforms are named
``T_<parent>_from_<child>`` and map column vectors from the child frame into the parent.

A registration whose status is not ``valid`` still has its record written, for inspection;
the command then reports the reason as an error and ends with exit code 3.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import BaseModel

from mri_robot_cli.console import (
    EXIT_NOT_OK,
    JsonOption,
    emit,
    error_lines,
    format_matrix,
    handled,
    note,
)
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io import import_volume, write_nifti
from mri_robot_core.models import Fiducial, PointRegistrationMethod, Transform
from mri_robot_core.phantom_spec import load_phantom_spec
from mri_robot_core.registration import (
    DEFAULT_MAX_FRE_M,
    DEFAULT_MIN_PAIRS,
    DEFAULT_RANSAC_ITERATIONS,
    DEFAULT_RANSAC_THRESHOLD_M,
    GridImage,
    ImageRegistrationProgress,
    build_fiducial_pairs,
    build_inspection_overlays,
    default_image_registration_parameters,
    default_point_registration_parameters,
    register_images_rigid,
    register_points,
)
from mri_robot_service.png import encode_gray_png, preview_rows

__all__ = [
    "FIXED_VOLUME_ID",
    "MOVING_VOLUME_ID",
    "read_image_fiducials",
    "read_phantom_fiducials",
    "register_app",
]

FIXED_VOLUME_ID = "fixed"
MOVING_VOLUME_ID = "moving"

register_app = typer.Typer(
    help="Run a registration from files and write the result and the transforms as JSON.",
    no_args_is_help=True,
    add_completion=False,
)


# --------------------------------------------------------------------------------------
# Reading and writing
# --------------------------------------------------------------------------------------


def _read_json(path: Path, what: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"The {what} file {path} cannot be read: {type(exc).__name__}.",
            f"file:{path.name}",
            recoverable=True,
            action="Check the path of the file.",
        ) from exc
    except ValueError as exc:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The {what} file {path.name} is not valid JSON: {exc}.",
            f"file:{path.name}",
        ) from exc


def _fiducial_list(document: Any, path: Path, what: str) -> list[Fiducial]:
    records = document.get("fiducials") if isinstance(document, dict) else None
    if not isinstance(records, list) or not records:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The {what} file {path.name} holds no list named 'fiducials'.",
            f"file:{path.name}",
            action="Pass a JSON document whose 'fiducials' member lists points with id, "
            "label, frame, position_m and provenance.",
        )
    return [Fiducial.model_validate(record) for record in records]


def read_image_fiducials(path: Path) -> list[Fiducial]:
    """Read fiducials marked in an image from a JSON document with a ``fiducials`` list.

    Each entry is a :class:`~mri_robot_core.models.Fiducial`: ``id``, ``label``, ``frame``
    (an image frame), ``position_m`` in metres and ``provenance``. The annotation files of
    a generated phantom image set have this form.

    Raises ``CortexNavError`` (``NOT_FOUND``, ``INVALID_INPUT``) or
    ``pydantic.ValidationError`` for an entry that is not a fiducial.
    """
    return _fiducial_list(_read_json(path, "image fiducial"), path, "image fiducial")


def read_phantom_fiducials(path: Path) -> list[Fiducial]:
    """Read the phantom side of the correspondences, in the ``phantom`` frame, metres.

    The file is either a phantom design manifest (it has a ``body`` member; its fiducials
    are taken as designed) or a JSON document with a ``fiducials`` list like the one
    :func:`read_image_fiducials` reads.
    """
    document = _read_json(path, "phantom fiducial")
    if isinstance(document, dict) and "body" in document:
        return list(load_phantom_spec(path).fiducial_points())
    return _fiducial_list(document, path, "phantom fiducial")


def _write_json(path: Path, content: BaseModel | Mapping[str, Any]) -> Path:
    document = content.model_dump(mode="json") if isinstance(content, BaseModel) else content
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path


def _transform_lines(transform: Transform) -> list[str]:
    usable = "" if transform.valid else " (marked not valid; for inspection only)"
    return [
        f"T_{transform.parent_frame}_from_{transform.child_frame}{usable}, metres:",
        *format_matrix(transform.matrix),
    ]


def _finish(
    json_mode: bool,
    document: dict[str, Any],
    lines: list[str],
    error: CortexNavError | None,
) -> None:
    """Print the result; a result that is not valid ends the command with exit code 3."""
    if error is not None:
        document["error"] = error.to_dict()
    emit(json_mode, document, lines)
    if error is not None:
        if not json_mode:
            for line in error_lines(error):
                typer.echo(line, err=True)
        raise typer.Exit(EXIT_NOT_OK)


# --------------------------------------------------------------------------------------
# Points
# --------------------------------------------------------------------------------------


@register_app.command("points")
def register_points_command(
    image_points: Annotated[
        Path,
        typer.Argument(
            help="JSON file with the fiducials marked in the image (a 'fiducials' list in "
            "an image frame, metres)."
        ),
    ],
    phantom_points: Annotated[
        Path,
        typer.Argument(
            help="The phantom side: a phantom design manifest, or a JSON file with a "
            "'fiducials' list in the phantom frame."
        ),
    ],
    out: Annotated[
        Path, typer.Option("--out", help="Folder for result.json and the transform.")
    ] = Path("registration-points"),
    correspondences: Annotated[
        Path | None,
        typer.Option(
            "--correspondences",
            help="JSON object mapping each image fiducial id to its phantom fiducial id. "
            "Default: fiducials with equal labels are paired.",
        ),
    ] = None,
    method: Annotated[
        PointRegistrationMethod, typer.Option("--method", help="Fit method.")
    ] = PointRegistrationMethod.WEIGHTED_LEAST_SQUARES,
    min_pairs: Annotated[
        int, typer.Option("--min-pairs", help="Fewest pairs a fit may use.")
    ] = DEFAULT_MIN_PAIRS,
    max_fre_m: Annotated[
        float,
        typer.Option("--max-fre-m", help="Largest RMS fiducial registration error, metres."),
    ] = DEFAULT_MAX_FRE_M,
    ransac_threshold_m: Annotated[
        float,
        typer.Option("--ransac-threshold-m", help="Inlier distance of the robust fit, metres."),
    ] = DEFAULT_RANSAC_THRESHOLD_M,
    ransac_iterations: Annotated[
        int, typer.Option("--ransac-iterations", help="Iterations of the robust fit.")
    ] = DEFAULT_RANSAC_ITERATIONS,
    seed: Annotated[
        int, typer.Option("--seed", help="Seed of the robust fit and the bootstrap.")
    ] = 0,
    bootstrap_samples: Annotated[
        int,
        typer.Option(
            "--bootstrap-samples",
            help="Bootstrap resamples for the dispersion estimate; 0 turns it off.",
        ),
    ] = 0,
    json_mode: JsonOption = False,
) -> None:
    """Register image fiducials to phantom fiducials and write T_phantom_from_image.

    Writes result.json (status, residuals, inliers, diagnostics) and, when a transform was
    estimated, T_phantom_from_image.json. The fiducial registration error measures the fit;
    it is not an accuracy figure for targets.
    """
    with handled(json_mode):
        image = read_image_fiducials(image_points)
        phantom = read_phantom_fiducials(phantom_points)
        mapping = None
        if correspondences is not None:
            mapping = _read_json(correspondences, "correspondence")
            if not isinstance(mapping, dict):
                raise CortexNavError(
                    ErrorCode.INVALID_INPUT,
                    f"{correspondences.name} must hold one JSON object mapping image "
                    "fiducial ids to phantom fiducial ids.",
                    f"file:{correspondences.name}",
                )
        pairs = build_fiducial_pairs(
            image, phantom, correspondences=mapping, require_all_phantom=False
        )
        outcome = register_points(
            pairs,
            default_point_registration_parameters(
                method,
                min_pairs=min_pairs,
                max_fre_m=max_fre_m,
                ransac_threshold_m=ransac_threshold_m,
                ransac_iterations=ransac_iterations,
                ransac_seed=seed,
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=seed,
            ),
        )
        out.mkdir(parents=True, exist_ok=True)
        written = {"result": str(_write_json(out / "result.json", outcome.result))}
        transform = outcome.T_phantom_from_image
        if transform is not None:
            written["T_phantom_from_image"] = str(
                _write_json(out / "T_phantom_from_image.json", transform)
            )
        result = outcome.result
        document = {
            "status": result.status.value,
            "valid": outcome.is_valid,
            "pair_count": len(pairs),
            "fitted_pair_ids": list(outcome.fitted_pair_ids),
            "outlier_ids": list(result.outlier_ids),
            "fre_rms_m": result.fre_rms_m,
            "T_phantom_from_image": transform,
            "result": result,
            "written": written,
            "elapsed_s": outcome.elapsed_s,
        }
        fre = "not available" if result.fre_rms_m is None else f"{result.fre_rms_m * 1e3:.3f} mm"
        lines = [
            f"status:     {result.status.value}",
            f"method:     {result.parameters.method.value}",
            f"pairs:      {len(pairs)} given, {len(result.inlier_ids)} inlier(s), "
            f"{len(result.outlier_ids)} outlier(s)",
            f"FRE (RMS):  {fre} (measures the fit, not target accuracy)",
        ]
        if transform is not None:
            lines += _transform_lines(transform)
        if result.residuals:
            lines.append("residuals, mm:")
            lines += [
                f"  {item.pair_id:<12} {item.residual_m * 1e3:8.3f}"
                f"{'' if item.inlier else '  outlier'}"
                for item in result.residuals
            ]
        lines += [f"written:    {path}" for path in written.values()]
        lines.append(f"elapsed:    {outcome.elapsed_s:.3f} s")
        _finish(json_mode, document, lines, outcome.error())


# --------------------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------------------


def _numbers(text: str, option: str, convert: type[int] | type[float]) -> tuple[Any, ...]:
    try:
        values = tuple(convert(part) for part in text.split(",") if part.strip())
    except ValueError:
        values = ()
    if not values:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"{option} takes numbers separated by commas; got {text!r}.",
            option.lstrip("-"),
        )
    return values


def _write_overlays(out: Path, fixed: GridImage, moving: GridImage, transform: Transform) -> dict:
    overlays = build_inspection_overlays(fixed, moving, transform)
    files = {
        "overlay_checkerboard": (overlays.checkerboard_before, overlays.checkerboard_after),
        "overlay_difference": (overlays.difference_before, overlays.difference_after),
    }
    written: dict[str, str] = {}
    for name, (before, after) in files.items():
        path = out / f"{name}.png"
        path.write_bytes(encode_gray_png(preview_rows(before, after)))
        written[name] = str(path)
    return {
        "files": written,
        "layout": "top row before registration, bottom row after; three central index slices",
        "mean_abs_difference_before": overlays.mean_abs_difference_before,
        "mean_abs_difference_after": overlays.mean_abs_difference_after,
    }


@register_app.command("images")
def register_images_command(
    fixed: Annotated[
        Path, typer.Argument(help="The fixed (reference) image: a NIfTI file or a DICOM folder.")
    ],
    moving: Annotated[
        Path, typer.Argument(help="The moving image: a NIfTI file or a DICOM folder.")
    ],
    out: Annotated[
        Path, typer.Option("--out", help="Folder for the result, transforms and overlays.")
    ] = Path("registration-images"),
    fixed_series: Annotated[
        str | None, typer.Option("--fixed-series", help="Series key of the fixed DICOM series.")
    ] = None,
    moving_series: Annotated[
        str | None,
        typer.Option("--moving-series", help="Series key of the moving DICOM series."),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Seed of the metric sampling.")] = 0,
    max_iterations: Annotated[
        int, typer.Option("--max-iterations", help="Optimiser iterations per resolution level.")
    ] = 300,
    sampling_fraction: Annotated[
        float,
        typer.Option("--sampling-fraction", help="Share of fixed voxels sampled per level."),
    ] = 0.01,
    shrink_factors: Annotated[
        str, typer.Option("--shrink-factors", help="Shrink factor of each level, coarse to fine.")
    ] = "4,2,1",
    smoothing_sigmas_m: Annotated[
        str,
        typer.Option("--smoothing-sigmas-m", help="Smoothing of each level, metres."),
    ] = "0.004,0.002,0",
    overlays: Annotated[
        bool,
        typer.Option("--overlays/--no-overlays", help="Write checkerboard and difference PNGs."),
    ] = True,
    json_mode: JsonOption = False,
) -> None:
    """Rigidly register the moving image onto the fixed image.

    Writes result.json, both transform directions as JSON, the ITK transform file (LPS
    millimetres), the processing configuration, the moving image resampled on the fixed
    grid and, unless turned off, before-and-after overlays. The fixed image's frame is
    image_reference and the moving image's is image_moving:moving.
    """
    with handled(json_mode):
        fixed_volume = import_volume(fixed, series_key=fixed_series)
        moving_volume = import_volume(moving, series_key=moving_series)
        fixed_grid = GridImage(
            fixed_volume.data_ijk, fixed_volume.affine_ras_m_from_voxel, FIXED_VOLUME_ID
        )
        moving_grid = GridImage(
            moving_volume.data_ijk, moving_volume.affine_ras_m_from_voxel, MOVING_VOLUME_ID
        )
        parameters = default_image_registration_parameters(
            shrink_factors=_numbers(shrink_factors, "--shrink-factors", int),
            smoothing_sigmas_m=_numbers(smoothing_sigmas_m, "--smoothing-sigmas-m", float),
            sampling_fraction=sampling_fraction,
            seed=seed,
            max_iterations=max_iterations,
        )
        last_level = [-1]

        def progress(report: ImageRegistrationProgress) -> None:
            if report.stage == "optimising" and report.level != last_level[0]:
                last_level[0] = report.level
                note(json_mode, f"optimising level {report.level + 1} of {report.level_count}")

        outcome = register_images_rigid(fixed_grid, moving_grid, parameters, progress=progress)
        out.mkdir(parents=True, exist_ok=True)
        result = outcome.result
        written = {
            "result": str(_write_json(out / "result.json", result)),
            "processing_configuration": str(
                _write_json(out / "processing_configuration.json", outcome.processing_configuration)
            ),
        }
        forward = outcome.T_image_moving_from_image_reference
        backward = outcome.T_image_reference_from_image_moving
        for name, transform in (
            ("T_image_moving_from_image_reference", forward),
            ("T_image_reference_from_image_moving", backward),
        ):
            if transform is not None:
                written[name] = str(_write_json(out / f"{name}.json", transform))
        if outcome.transform_file_text is not None:
            path = out / "T_image_moving_from_image_reference_lps_mm.tfm"
            path.write_text(outcome.transform_file_text, encoding="utf-8", newline="\n")
            written["itk_transform_file"] = str(path)
        if outcome.resampled_moving is not None:
            path = out / "moving_on_fixed_grid.nii.gz"
            write_nifti(
                path,
                outcome.resampled_moving.data_ijk,
                outcome.resampled_moving.affine_ras_m_from_voxel,
                form_code="aligned",
            )
            written["resampled_moving"] = str(path)
        overlay_record = None
        if overlays and forward is not None:
            overlay_record = _write_overlays(out, fixed_grid, moving_grid, forward)
            written.update(overlay_record["files"])
        document = {
            "status": result.status.value,
            "valid": outcome.is_valid,
            "iterations": result.iterations,
            "final_metric": result.final_metric,
            "stop_reason": result.stop_reason,
            "fixed_content_hash": fixed_volume.content_hash,
            "moving_content_hash": moving_volume.content_hash,
            "T_image_moving_from_image_reference": forward,
            "T_image_reference_from_image_moving": backward,
            "overlays": overlay_record,
            "result": result,
            "written": written,
            "elapsed_s": outcome.elapsed_s,
        }
        metric = "not available" if result.final_metric is None else f"{result.final_metric:.6f}"
        lines = [
            f"status:      {result.status.value}",
            f"iterations:  {result.iterations}, final metric {metric} (lower is better)",
            f"stopped:     {result.stop_reason or 'no reason recorded'}",
        ]
        for transform in (forward, backward):
            if transform is not None:
                lines += _transform_lines(transform)
        lines += [f"written:     {path}" for path in written.values()]
        lines.append(f"elapsed:     {outcome.elapsed_s:.1f} s")
        _finish(json_mode, document, lines, outcome.error())
