"""The volume import job: read an image, establish its origin, store it twice.

The handler runs in the job's worker process and writes two files to the job's temporary
directory: the canonical voxel array and a NIfTI copy for viewers (see
:mod:`mri_robot_service.volume_access`). The committer turns them into artifacts and the
:class:`~mri_robot_core.models.Volume` record in one save. Nothing of a failed or cancelled
import reaches the project.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from pydantic import JsonValue

from mri_robot_core.clock import monotonic_ns, ns_to_s
from mri_robot_core.image_io import (
    SERIES_KEY_SETTING,
    import_volume,
    save_data_ijk,
    write_nifti,
)
from mri_robot_core.models import ArtifactRef, Volume
from mri_robot_core.project import artifact_relative_path, object_key
from mri_robot_service.data_origin import establish_data_origin, require_declared_origin
from mri_robot_service.job_models import (
    ImportJob,
    frame_of_role,
    json_object,
    parse_job_parameters,
    require_reference_frame_free,
    require_same_revisions,
)
from mri_robot_service.jobs import CommitContext, JobContext, JobResult
from mri_robot_service.paths import resolve_import_path
from mri_robot_service.volume_access import (
    MEDIA_NIFTI,
    MEDIA_NPY,
    NIFTI_EXTENSION,
    ROLE_NIFTI,
    ROLE_VOXELS,
    require_nifti_geometry,
)

__all__ = ["commit_import", "run_import"]

_VOXELS_FILE: Final = "voxels.npy"
_NIFTI_FILE: Final = f"volume.{NIFTI_EXTENSION}"
_HASH_CHUNK_BYTES: Final = 1024 * 1024


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_HASH_CHUNK_BYTES), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def run_import(context: JobContext) -> JobResult:
    """Import the image named by the job and write the two files of the volume.

    Raises the importer's ``CortexNavError`` unchanged (``AMBIGUOUS_AFFINE``,
    ``UNKNOWN_SPATIAL_UNITS``, ``UNSUPPORTED_IMAGE``, ``UNSUPPORTED_DICOM``,
    ``UNSUPPORTED_TRANSFER_SYNTAX``, ``AMBIGUOUS_SERIES``, ``UNIT_MISMATCH``, ...),
    ``PATH_NOT_ALLOWED`` when the path no longer resolves inside a data root,
    ``INVALID_INPUT`` when a declared data origin is not supported by the evidence, and
    ``REVISION_CONFLICT`` or ``INVALID_STATE`` when the project no longer has room for the
    volume as it was requested.
    """
    job = parse_job_parameters(ImportJob, context.parameters, context.job_id)
    started_ns = monotonic_ns()
    manifest = context.project.manifest
    require_same_revisions(
        manifest.revision_of,
        {object_key("volume", job.volume_id): job.expected_revision},
        when="when the job started",
    )
    require_reference_frame_free(
        manifest.volumes, job.volume_id, frame_of_role(job.role, job.volume_id)
    )
    roots = [Path(root) for root in job.data_roots]
    path = resolve_import_path(job.path, roots)
    context.report_progress(0.05, "reading the image")
    imported = import_volume(path, job.import_policy, series_key=job.series_key)
    read_ns = monotonic_ns()
    context.raise_if_cancelled()

    finding = establish_data_origin(path, imported.content_hash, roots)
    require_declared_origin(job.declared_data_origin, finding)
    context.log(f"data origin: {finding.origin.value} ({finding.reason})")
    context.report_progress(0.55, "writing the voxel array")

    voxels_path = context.temp_dir / _VOXELS_FILE
    save_data_ijk(voxels_path, imported.data_ijk)
    context.raise_if_cancelled()
    context.report_progress(0.7, "writing the NIfTI copy")
    nifti_path = context.temp_dir / _NIFTI_FILE
    write_nifti(nifti_path, imported.data_ijk, imported.affine_ras_m_from_voxel)
    nifti_distance_m = require_nifti_geometry(
        nifti_path, imported.affine_ras_m_from_voxel, imported.shape_ijk
    )
    written_ns = monotonic_ns()
    context.raise_if_cancelled()

    sha256, size_bytes = _sha256_file(voxels_path)
    record = imported.to_volume(
        id=job.volume_id,
        label=job.label,
        frame=frame_of_role(job.role, job.volume_id),
        data_origin=finding.origin,
        # The reference is replaced by the committed artifact; this one only describes the
        # file as it will be stored, so that the record validates here already.
        artifact=ArtifactRef(
            id=f"art_{sha256[:16]}",
            sha256=sha256,
            relative_path=artifact_relative_path(sha256, "npy"),
            size_bytes=size_bytes,
            media_type=MEDIA_NPY,
            created_utc=context.job.created_utc,
        ),
        created_utc=context.job.created_utc,
    )
    record = record.updated(
        import_decisions=[
            *(item.model_dump() for item in record.import_decisions),
            finding.decision(job.declared_data_origin).model_dump(),
        ],
        metadata={**record.metadata, "data_origin_evidence": finding.evidence},
    )
    timing_s = {
        "read": ns_to_s(read_ns - started_ns),
        "write": ns_to_s(written_ns - read_ns),
        "total": ns_to_s(monotonic_ns() - started_ns),
    }
    context.report_progress(1.0, "import finished")
    volume_fields: dict[str, JsonValue] = record.model_dump(
        mode="json", exclude={"artifact", "created_utc", "revision"}
    )
    return JobResult(
        files=(
            context.output_file(ROLE_VOXELS, _VOXELS_FILE, media_type=MEDIA_NPY, extension="npy"),
            context.output_file(
                ROLE_NIFTI, _NIFTI_FILE, media_type=MEDIA_NIFTI, extension=NIFTI_EXTENSION
            ),
        ),
        data={
            "volume": volume_fields,
            "source": {
                "path": str(path),
                "series_key": imported.import_policy.settings.get(SERIES_KEY_SETTING),
            },
            "timing_s": timing_s,
        },
        summary={
            "volume_id": record.id,
            "frame": record.frame,
            "source_format": record.source_format.value,
            "data_origin": record.data_origin.value,
            "shape_ijk": list(record.shape_ijk),
            "spacing_m": list(record.spacing_m),
            "dtype": record.dtype,
            "content_hash": record.content_hash,
            "nifti_max_corner_distance_m": nifti_distance_m,
            "timing_s": timing_s,
        },
    )


def commit_import(context: CommitContext) -> Mapping[str, str]:
    """Store the imported volume with its two artifacts.

    Raises ``CortexNavError``: ``REVISION_CONFLICT`` when the volume is not at the revision
    the import was requested against, and ``INVALID_STATE`` when the project already has
    another fixed volume or the volume would change its frame.
    """
    job = parse_job_parameters(ImportJob, context.job.parameters, context.job.id)
    editor = context.editor
    voxels = context.artifacts[ROLE_VOXELS]
    nifti = context.artifacts[ROLE_NIFTI]
    fields = json_object(context.data, "volume", context.job.id)
    volume = Volume.model_validate({**fields, "artifact": voxels, "created_utc": editor.now_utc})
    require_reference_frame_free(editor.objects("volumes"), volume.id, volume.frame)
    stored = editor.put(volume, expected_revision=job.expected_revision)
    editor.record_lineage(
        object_key("volume", stored.id),
        input_revisions={},
        parameters={
            "import_policy": stored.import_policy.model_dump(mode="json"),
            "source_format": stored.source_format.value,
            "data_origin": stored.data_origin.value,
            "declared_data_origin": (
                None if job.declared_data_origin is None else job.declared_data_origin.value
            ),
            "source": context.data["source"],
            "timing_s": context.data["timing_s"],
        },
        job_id=context.job.id,
        artifact_ids=(voxels.id, nifti.id),
    )
    return {"volume": stored.id, ROLE_VOXELS: voxels.id, ROLE_NIFTI: nifti.id}
