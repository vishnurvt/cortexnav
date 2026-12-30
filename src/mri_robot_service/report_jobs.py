"""The project report job.

The report is rendered by :mod:`mri_robot_core.reporting` from tables this module fills
with the project's stored results. Nothing is computed again and nothing is estimated: a
cell is filled only from a stored registration or the measurements kept beside it, and is
left empty otherwise.

What the tables hold
--------------------
One row per stored registration, in the group ``project``:

* The status, the failure code of a status other than ``valid``, the fitted pairs, inliers
  and outliers, the fiducial registration error and the measured duration come from the
  stored result.
* The independent-error columns are filled for a point registration made on a generated
  phantom image, from the error the registration job measured at held-out pairs and design
  targets (annotated image positions against the phantom design). For imported images they
  stay empty: the report states that no accuracy is given for imported images.
* The columns that compare a transform with a true transform stay empty. A project holds no
  true transform.

Tracking and robot tables are not written: a project stores no per-frame tracking record
and no scenario table, so the report lists those parts as not measured.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, Literal

from pydantic import JsonValue

from mri_robot_core.clock import monotonic_ns, ns_to_s
from mri_robot_core.models import (
    DataOrigin,
    ImageRegistrationResult,
    PointRegistrationResult,
    Volume,
)
from mri_robot_core.project import ProjectManifest, ReportRecord, object_key
from mri_robot_core.reporting import (
    ENVIRONMENT_FILE,
    GATES_FILE,
    HTML_REPORT_FILE,
    MARKDOWN_REPORT_FILE,
    REGISTRATION_FILE,
    RegistrationRow,
    collect_environment_manifest,
    gate_counts,
    render_project_report,
)
from mri_robot_service.job_models import (
    REPORT_ARTIFACTS,
    ReportJob,
    json_object,
    parse_job_parameters,
    require_same_revisions,
)
from mri_robot_service.jobs import CommitContext, JobContext, JobResult
from mri_robot_service.phantom_design import phantom_design
from mri_robot_service.registration_records import (
    image_registration_error_code,
    independent_error_of,
    point_registration_error_code,
    point_registration_measurements,
    processing_configuration,
)
from mri_robot_service.volume_access import volume_of_frame

__all__ = [
    "REPORT_KIND",
    "commit_report",
    "project_data_origin",
    "registration_rows",
    "run_report",
]

REPORT_KIND: Final = "project"
_FILE_OF_ROLE: Final[Mapping[str, str]] = {
    "html": HTML_REPORT_FILE,
    "markdown": MARKDOWN_REPORT_FILE,
    "registration_table": REGISTRATION_FILE,
    "gates": GATES_FILE,
    "environment": ENVIRONMENT_FILE,
}
"""The file the renderer writes for each role of :data:`REPORT_ARTIFACTS`."""

_REPORT_FOLDER: Final = "report"


def project_data_origin(
    volumes: Sequence[Volume],
) -> Literal["synthetic", "imported", "mixed"]:
    """How the report describes the project's data.

    ``synthetic`` when every volume is a generated phantom image, ``mixed`` when only some
    are, and ``imported`` otherwise, which includes a project without volumes: nothing then
    shows that its data was generated.
    """
    generated = [volume.data_origin is DataOrigin.SYNTHETIC_PHANTOM for volume in volumes]
    if generated and all(generated):
        return "synthetic"
    return "mixed" if any(generated) else "imported"


def _stale_note(manifest: ProjectManifest, key: str) -> str:
    mark = manifest.invalidations.get(key)
    return "" if mark is None else f" Out of date: {mark.reason}"


def _point_row(
    directory: Path, manifest: ProjectManifest, result: PointRegistrationResult
) -> RegistrationRow:
    measurements = point_registration_measurements(directory, manifest, result.id)
    volume = volume_of_frame(manifest, result.image_frame)
    generated = volume is not None and volume.data_origin is DataOrigin.SYNTHETIC_PHANTOM
    error = independent_error_of(measurements) if generated else None
    evaluation = {} if measurements is None else measurements.get("evaluation") or {}
    elapsed = None if measurements is None else measurements.get("elapsed_s")
    if error is not None:
        detail = (
            f"Independent error at {len(evaluation.get('pair_ids', []))} held-out pair(s) and "
            f"{len(evaluation.get('target_ids', []))} design target(s): annotated image "
            "positions against the phantom design."
        )
    elif generated:
        detail = "No independent point was available, so no error is given."
    else:
        detail = "Not a generated phantom image, so no error is given."
    key = object_key("point_registration", result.id)
    return RegistrationRow(
        kind="point",
        group="project",
        case_id=f"{result.id} v{result.version}",
        method=result.parameters.method.value,
        modality=result.image_frame,
        status=result.status.value,
        failure_code=point_registration_error_code(measurements) or "",
        transform_returned=result.T_phantom_from_image_id is not None,
        pair_count=sum(1 for item in result.residuals if item.used_in_fit),
        inlier_count=len(result.inlier_ids),
        outlier_count=len(result.outlier_ids),
        fre_rms_m=result.fre_rms_m,
        tre_count=None if error is None else error.count,
        tre_rms_m=None if error is None else error.rms_m,
        tre_median_m=None if error is None else error.median_m,
        tre_max_m=None if error is None else error.max_m,
        wall_time_s=float(elapsed) if isinstance(elapsed, (int, float)) else None,
        detail=detail + _stale_note(manifest, key),
    )


def _image_row(
    directory: Path, manifest: ProjectManifest, result: ImageRegistrationResult
) -> RegistrationRow:
    configuration = processing_configuration(directory, manifest, result)
    measured = {} if configuration is None else configuration.get("measured") or {}
    elapsed = measured.get("registration_s")
    flags = result.diagnostics.get("quality_flags")
    fired = ", ".join(str(item) for item in flags) if isinstance(flags, list) and flags else "none"
    key = object_key("image_registration", result.id)
    return RegistrationRow(
        kind="image",
        group="project",
        case_id=f"{result.id} v{result.version}",
        method=f"{result.parameters.metric}, {result.parameters.optimizer}",
        modality=f"{result.moving_volume_id} onto {result.fixed_volume_id}",
        status=result.status.value,
        failure_code=image_registration_error_code(result) or "",
        transform_returned=result.T_image_moving_from_image_reference_id is not None,
        wall_time_s=float(elapsed) if isinstance(elapsed, (int, float)) else None,
        detail=(
            f"{result.iterations} iteration(s); quality checks that fired: {fired}."
            + _stale_note(manifest, key)
        ),
    )


def registration_rows(directory: Path, manifest: ProjectManifest) -> list[RegistrationRow]:
    """One report row per stored registration of the project, point registrations first.

    ``directory`` is the project directory, read for the measurements kept beside each
    registration. Lengths are metres and durations seconds.
    """
    return [
        *(_point_row(directory, manifest, item) for item in manifest.point_registrations.values()),
        *(_image_row(directory, manifest, item) for item in manifest.image_registrations.values()),
    ]


def run_report(context: JobContext) -> JobResult:
    """Render the project's report from its stored results and return its files.

    Raises ``CortexNavError(REVISION_CONFLICT)`` when the project changed between the request
    and the start of the job, and whatever :mod:`mri_robot_core.reporting` raises for
    evidence it cannot render.
    """
    job = parse_job_parameters(ReportJob, context.parameters, context.job_id)
    manifest = context.project.manifest
    require_same_revisions(manifest.revision_of, context.inputs, when="when the job started")
    started_ns = monotonic_ns()
    context.report_progress(0.05, "collecting the stored results")
    rows = registration_rows(context.project.directory, manifest)
    origin = project_data_origin(list(manifest.volumes.values()))
    context.raise_if_cancelled()
    context.report_progress(0.2, "describing the machine and software")
    environment = collect_environment_manifest(
        None,
        test_configuration={
            "mode": "project_report",
            "project_id": manifest.project_id,
            "report_id": job.report_id,
            "input_revisions": dict(context.inputs),
            "phantom_design": phantom_design().identity(),
        },
    )
    context.raise_if_cancelled()
    context.report_progress(0.4, "rendering the report")
    paths = render_project_report(
        context.temp_dir / _REPORT_FOLDER,
        project_id=manifest.project_id,
        project_name=manifest.name,
        data_origin=origin,
        registration_rows=rows,
        environment=environment,
    )
    context.raise_if_cancelled()
    counts = gate_counts(paths.gates)
    summary: dict[str, JsonValue] = {
        "report_id": job.report_id,
        "data_origin": origin,
        "registration_rows": len(rows),
        "point_registrations": sum(1 for row in rows if row.kind == "point"),
        "image_registrations": sum(1 for row in rows if row.kind == "image"),
        "valid_registrations": sum(1 for row in rows if row.status == "valid"),
        "rows_with_independent_error": sum(1 for row in rows if row.tre_rms_m is not None),
        "gates": dict(counts),
        "html_bytes": paths.html.stat().st_size,
        "markdown_bytes": paths.markdown.stat().st_size,
        "elapsed_s": ns_to_s(monotonic_ns() - started_ns),
    }
    context.report_progress(1.0, "report rendered")
    return JobResult(
        files=tuple(
            context.output_file(
                role,
                f"{_REPORT_FOLDER}/{_FILE_OF_ROLE[role]}",
                media_type=media_type,
                extension=extension,
            )
            for role, (media_type, extension) in REPORT_ARTIFACTS.items()
        ),
        data={"report": {"title": f"Project report: {manifest.name}", "summary": summary}},
        summary=summary,
    )


def commit_report(context: CommitContext) -> Mapping[str, str]:
    """Store the report record with its files.

    Raises ``CortexNavError(REVISION_CONFLICT)`` when the project changed while the report
    was rendered: the report would describe results that are no longer the stored ones.
    """
    job = context.job
    editor = context.editor
    require_same_revisions(editor.revision_of, job.input_revisions, when="when the job finished")
    parameters = parse_job_parameters(ReportJob, job.parameters, job.id)
    rendered = json_object(context.data, "report", job.id)
    key = object_key("report", parameters.report_id)
    record = ReportRecord(
        id=parameters.report_id,
        title=str(rendered["title"]),
        kind=REPORT_KIND,
        artifact_ids={role: ref.id for role, ref in context.artifacts.items()},
        input_revisions=dict(job.input_revisions),
        parameters={"renderer": "mri_robot_core.reporting"},
        summary=dict(rendered["summary"]),
        job_id=job.id,
        created_utc=editor.now_utc,
    )
    stored = editor.put(record, expected_revision=editor.revision_of(key))
    return {"report": stored.id, **{role: ref.id for role, ref in context.artifacts.items()}}
