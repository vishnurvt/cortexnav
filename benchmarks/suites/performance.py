"""Performance: how long the main operations take and how much they hold.

Every duration is the difference of two readings of the raw monotonic clock
(:func:`mri_robot_core.clock.monotonic_ns`) taken here, around the call. Each timed
operation first runs the warm-up repetitions the manifest states; they are written to the
table marked as warm-up and never enter a statistic. Nothing is averaged here: every
repetition is one row, and the report derives the median and, from twenty values on, the
95th percentile.

Measured:

* image import, NIfTI and DICOM, of the default phantom volume;
* peak resident memory of a fresh process that imports the package and one volume, with
  the same process without the volume as the baseline;
* point registration, ordinary and robust;
* image registration of one declared pair on the grids of the mode;
* tracking in real time at the declared cadence: delay from a frame's acquisition to the
  arrival of its pose, and the update rate;
* saving and reopening a project that holds both phantom volumes, and its size on disk.

These are timings of desktop Python on a general-purpose operating system. They are not
hard real-time figures.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Final

import numpy as np

from benchmarks import metrics
from benchmarks.context import SuiteContext, SuiteOutput
from benchmarks.manifest import Repetitions
from benchmarks.realtime import replay
from benchmarks.shared import phantom_dataset, tracking_manifest, tracking_sequence
from benchmarks.suites.image_registration import build_pair
from benchmarks.suites.point_registration import build_pairs, load_design
from mri_robot_core.clock import monotonic_ns, ns_to_s
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io import import_volume
from mri_robot_core.models import PointRegistrationMethod
from mri_robot_core.project import ProjectStore
from mri_robot_core.registration import (
    default_point_registration_parameters,
    register_images_rigid,
    register_points,
)
from mri_robot_core.reporting import PERFORMANCE_FILE, PerformanceRow
from mri_robot_tracking.sources import RecordedSequence

__all__ = ["run", "timed_rows"]

_PEAK_MEMORY_CODE: Final = """
import sys
from mri_robot_core.image_io import import_volume
if sys.argv[1] != "-":
    import_volume(sys.argv[1])
try:
    with open("/proc/self/status", encoding="ascii") as status:
        line = next(line for line in status if line.startswith("VmHWM:"))
    print(int(line.split()[1]) * 1024)
except OSError:
    import psutil
    print(psutil.Process().memory_info().peak_wset)
"""
"""Run in a fresh interpreter: import one volume, or none for ``-``, and print the peak
resident set size of the process in bytes.

On Linux the value is ``VmHWM`` of the process's own address space. ``getrusage`` is not
used: its high-water mark survives ``exec`` and would report the memory of the benchmark
process that started the child. On Windows the peak working set is used."""


def timed_rows(
    metric: str,
    case_id: str,
    operation: Callable[[], object],
    repetitions: int,
    warmup: int,
    detail: str = "",
) -> list[PerformanceRow]:
    """Time ``operation``: first the warm-up runs, then the measured repetitions."""
    rows = []
    for index in range(warmup + repetitions):
        began = monotonic_ns()
        operation()
        duration = ns_to_s(monotonic_ns() - began)
        rows.append(
            PerformanceRow(
                metric=metric,
                case_id=case_id,
                repetition=index - warmup if index >= warmup else index,
                warmup=index < warmup,
                duration_s=duration,
                detail=detail,
            )
        )
    return rows


def _tree_size(directory: Path) -> int:
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def _volumes(context: SuiteContext) -> list[tuple[str, Path, Path]]:
    """Volume id, NIfTI file and DICOM folder of each volume of the phantom data set."""
    base = phantom_dataset(context) / "observation"
    listing = json.loads((base / "image_manifest.json").read_text(encoding="utf-8"))
    return [
        (entry["volume_id"], base / entry["nifti"]["path"], base / entry["dicom"]["directory"])
        for entry in listing["volumes"]
    ]


def _import_rows(context: SuiteContext, plan: Repetitions) -> list[PerformanceRow]:
    volume_id, nifti, dicom = _volumes(context)[0]
    shape = "x".join(str(size) for size in import_volume(nifti).shape_ijk)
    rows: list[PerformanceRow] = []
    for form, path, size in (
        ("NIfTI", nifti, nifti.stat().st_size),
        ("DICOM", dicom, _tree_size(dicom)),
    ):
        rows += timed_rows(
            "image import",
            f"{volume_id} {form}",
            lambda path=path: import_volume(path),  # type: ignore[misc]
            plan.count(context.mode),
            plan.warmup,
            f"{shape} voxels, {size} bytes on disk",
        )
    return rows


def _peak_memory(path: str) -> int:
    """Peak resident memory in bytes of a fresh process that imports ``path`` (or nothing)."""
    done = subprocess.run(
        [sys.executable, "-c", _PEAK_MEMORY_CODE, path],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        raise CortexNavError(
            ErrorCode.INTERNAL,
            f"The memory measurement process failed: {done.stderr.strip()[-300:]}",
            "benchmark:import_peak_memory",
        )
    return int(done.stdout.strip().splitlines()[-1])


def _memory_rows(context: SuiteContext, plan: Repetitions) -> list[PerformanceRow]:
    volume_id, nifti, dicom = _volumes(context)[0]
    rows = []
    for case_id, path, detail in (
        ("no volume", "-", "fresh process, package imported, nothing read"),
        (f"{volume_id} NIfTI", str(nifti), "fresh process, one volume imported"),
        (f"{volume_id} DICOM", str(dicom), "fresh process, one volume imported"),
    ):
        for repetition in range(plan.count(context.mode)):
            rows.append(
                PerformanceRow(
                    metric="peak process memory",
                    case_id=case_id,
                    repetition=repetition,
                    warmup=False,
                    size_bytes=_peak_memory(path),
                    detail=detail,
                )
            )
    return rows


def _point_rows(context: SuiteContext, plan: Repetitions) -> list[PerformanceRow]:
    settings = context.manifest.point_registration
    design = load_design()
    T_image_from_phantom = np.asarray(
        metrics.invert_extended(settings.T_phantom_from_image.matrix()), dtype=np.float64
    )
    rng = np.random.default_rng(settings.seeds[0])
    image = metrics.apply(T_image_from_phantom, design.fiducials_m)
    image = image + settings.noise_sigma_m * rng.standard_normal(image.shape)
    pairs = build_pairs(design.fiducial_ids, image, design.fiducials_m)
    rows: list[PerformanceRow] = []
    for label, method in (
        ("ordinary fit", PointRegistrationMethod.WEIGHTED_LEAST_SQUARES),
        ("robust fit", PointRegistrationMethod.RANSAC_WEIGHTED_REFINEMENT),
    ):
        parameters = default_point_registration_parameters(method)
        rows += timed_rows(
            "point registration",
            label,
            lambda parameters=parameters: register_points(  # type: ignore[misc]
                pairs, parameters, registration_id="benchmark"
            ),
            plan.count(context.mode),
            plan.warmup,
            f"{len(pairs)} fiducial pairs",
        )
    return rows


def _image_rows(context: SuiteContext, plan: Repetitions) -> list[PerformanceRow]:
    settings = context.manifest.image_registration
    wanted = context.manifest.performance.image_registration_case
    case = next(case for case in settings.cases if case.id == wanted)
    pair = build_pair(settings, context.mode, case)
    shapes = " and ".join(
        "x".join(str(size) for size in image.shape_ijk) for image in (pair.fixed, pair.moving)
    )
    return timed_rows(
        "image registration",
        case.id,
        lambda: register_images_rigid(pair.fixed, pair.moving, registration_id="benchmark"),
        plan.count(context.mode),
        plan.warmup,
        f"{shapes} voxels",
    )


def _tracking_rows(context: SuiteContext, plan: Repetitions) -> list[PerformanceRow]:
    settings = context.manifest
    manifest = tracking_manifest()
    sequence_id = settings.performance.tracking_realtime_sequence
    paths = tracking_sequence(context, manifest, sequence_id)
    sequence = RecordedSequence(paths.observation_dir, manifest.calibration)
    rows: list[PerformanceRow] = []
    frame = 0
    for run_index in range(plan.count(context.mode)):
        observed = replay(manifest, sequence, settings.tracking.poll_interval_s)
        for delivery in observed.deliveries:
            if delivery.sample.source_frame_index is None:
                continue
            rows.append(
                PerformanceRow(
                    metric="tracking acquisition to pose",
                    case_id=sequence_id,
                    repetition=frame,
                    warmup=False,
                    duration_s=delivery.latency_s,
                    detail=f"real time at {manifest.frame_rate_hz:g} frames per second",
                )
            )
            frame += 1
        rate = observed.update_rate_hz()
        stats = observed.stats
        if rate is not None and stats is not None:
            rows.append(
                PerformanceRow(
                    metric="tracking update rate",
                    case_id=sequence_id,
                    repetition=run_index,
                    warmup=False,
                    rate_hz=rate,
                    detail=(
                        f"declared cadence {manifest.frame_rate_hz:g} Hz; {stats.received} "
                        f"frames received, {stats.processed} processed, "
                        f"{stats.overload_dropped} superseded before processing, "
                        f"{stats.source_skipped} skipped by the source"
                    ),
                )
            )
    return rows


def _project_rows(context: SuiteContext, plan: Repetitions) -> list[PerformanceRow]:
    directory = context.work_dir / "performance" / "project"
    if directory.parent.exists():
        shutil.rmtree(directory.parent)
    directory.parent.mkdir(parents=True)
    store = ProjectStore.create(directory, name="Benchmark project")
    for _volume_id, nifti, _dicom in _volumes(context):
        store.add_artifact(nifti.read_bytes(), extension="nii.gz", media_type="application/gzip")
    count = plan.count(context.mode)
    what = "project with both phantom volumes as artifacts"
    rows = timed_rows("project save", "checkpoint", store.checkpoint, count, plan.warmup, what)
    rows += timed_rows(
        "project reopen",
        "open and verify hashes",
        lambda: ProjectStore.open(directory),
        count,
        plan.warmup,
        what,
    )
    report = store.checkpoint()
    for case_id, size in (
        ("manifest", report.manifest_size_bytes),
        ("project directory", _tree_size(directory)),
    ):
        rows.append(
            PerformanceRow(
                metric="project size on disk",
                case_id=case_id,
                repetition=0,
                warmup=False,
                size_bytes=size,
                detail=what,
            )
        )
    return rows


def run(context: SuiteContext) -> SuiteOutput:
    """Time every declared operation and return one row per repetition."""
    plan = context.manifest.performance
    rows: list[PerformanceRow] = []
    for label, part in (
        ("image import", lambda: _import_rows(context, plan.image_import)),
        ("peak memory", lambda: _memory_rows(context, plan.import_peak_memory)),
        ("point registration", lambda: _point_rows(context, plan.point_registration)),
        ("image registration", lambda: _image_rows(context, plan.image_registration)),
        ("tracking in real time", lambda: _tracking_rows(context, plan.tracking_realtime)),
        ("project save and reopen", lambda: _project_rows(context, plan.project_save_reload)),
    ):
        made = part()
        rows.extend(made)
        context.log(f"performance: {label}, {len(made)} rows")
    return SuiteOutput(
        {PERFORMANCE_FILE: rows},
        {
            "operations": len({(row.metric, row.case_id) for row in rows}),
            "repetitions": sum(not row.warmup for row in rows),
            "warm-up runs": sum(row.warmup for row in rows),
        },
        (f"Warm-up policy: {plan.warmup_policy}",),
    )
