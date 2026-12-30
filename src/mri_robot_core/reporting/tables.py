"""Typed rows of the result tables, and reading and writing them as CSV.

Every table is a list of rows of one model. Column names are the model's field names, in
order, and carry their unit: ``_m`` metres, ``_rad`` radians, ``_s`` seconds, ``_px``
pixels, ``_bytes`` bytes, ``_hz`` hertz. A cell is empty when the quantity does not apply to
that row or was not measured. An empty cell is never written as zero, and a zero in a file
is a measured zero.

The tables are plain data. Whoever fills them decides where the numbers come from: the
benchmarks compute errors against ground truth with their own code, and the service fills
them from a project's stored results, where no ground truth exists and the error columns
stay empty. Nothing in this package reads a ground-truth file.

Files
-----
====================================  ==========================  ===========================
File                                  Row model                   One row per
====================================  ==========================  ===========================
``registration_results.csv``          :class:`RegistrationRow`    registration case or seed
``tracking_results.csv``              :class:`TrackingRow`        camera frame
``robot_results.csv``                 :class:`RobotRow`           robot scenario
``numerical_results.csv``             :class:`NumericalRow`       coordinate or import check
``guard_results.csv``                 :class:`GuardRow`           injected error
``tracking_validity_results.csv``     :class:`ValidityLapseRow`   loss of tracking validity
``performance_results.csv``           :class:`PerformanceRow`     timed or sized repetition
``full_stack_results.csv``            :class:`StackCheckRow`      check in a full-stack run
====================================  ==========================  ===========================
"""

from __future__ import annotations

import csv
import io
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Final, Literal, TypeVar

from pydantic import ValidationError

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import CoreModel

__all__ = [
    "FULL_STACK_FILE",
    "GUARD_FILE",
    "NUMERICAL_FILE",
    "PERFORMANCE_FILE",
    "REGISTRATION_FILE",
    "ROBOT_FILE",
    "TABLE_FILES",
    "TRACKING_FILE",
    "VALIDITY_FILE",
    "GuardRow",
    "NumericalRow",
    "PerformanceRow",
    "RegistrationRow",
    "RobotRow",
    "StackCheckRow",
    "TrackingRow",
    "ValidityLapseRow",
    "read_rows",
    "rows_from_csv_text",
    "rows_to_csv_text",
    "write_rows",
]

REGISTRATION_FILE: Final = "registration_results.csv"
TRACKING_FILE: Final = "tracking_results.csv"
ROBOT_FILE: Final = "robot_results.csv"
NUMERICAL_FILE: Final = "numerical_results.csv"
GUARD_FILE: Final = "guard_results.csv"
VALIDITY_FILE: Final = "tracking_validity_results.csv"
PERFORMANCE_FILE: Final = "performance_results.csv"
FULL_STACK_FILE: Final = "full_stack_results.csv"


class RegistrationRow(CoreModel):
    """One registration case, or one seed of a seeded case.

    ``group`` says what the case is for:

    * point registration: ``noiseless``, ``noisy``, ``outlier_ordinary``, ``outlier_robust``,
      ``degenerate``;
    * image registration: ``capture_range`` (inside the documented capture range) and
      ``outside_capture_range``;
    * ``project`` for a registration stored in a project, where no ground truth exists.

    ``status`` is what the registration itself reported and ``failure_code`` the error code
    of a status other than ``valid``. ``transform_returned`` says whether a transform came
    back at all, usable or not.

    ``fre_rms_m`` is the fiducial registration error over the fitted pairs. The ``tre_*``
    columns are errors at ``tre_count`` independent points that took no part in the fit
    (held-out targets for point registration, landmarks for image registration); they are
    empty when no ground truth exists or no transform was returned. ``rotation_error_rad``
    and ``translation_error_m`` compare the returned transform with the true one, the
    translation at the origin of the image frame.
    """

    kind: Literal["point", "image"]
    group: str
    case_id: str
    seed: int | None = None
    method: str = ""
    modality: str = ""
    status: str
    failure_code: str = ""
    transform_returned: bool
    pair_count: int | None = None
    inlier_count: int | None = None
    outlier_count: int | None = None
    fre_rms_m: float | None = None
    tre_count: int | None = None
    tre_rms_m: float | None = None
    tre_median_m: float | None = None
    tre_max_m: float | None = None
    rotation_error_rad: float | None = None
    translation_error_m: float | None = None
    applied_rotation_rad: float | None = None
    applied_translation_m: float | None = None
    noise_sigma_m: float | None = None
    wall_time_s: float | None = None
    detail: str = ""


class TrackingRow(CoreModel):
    """One camera frame of one sequence.

    ``clean`` marks the sequences the clean-tracking gate applies to. ``declared_visible``
    follows from the true geometry alone. ``accepted`` and ``validity_reason`` are the
    tracker's verdict on the frame.

    The three error columns compare the frame's pose with the true pose and are filled for
    every frame that produced a pose, accepted or rejected; the ``accepted`` column tells
    the two apart. ``translation_error_m`` is at the board origin, ``phantom_error_m`` at
    the phantom origin, both in the camera frame. ``predicted_phantom_std_m`` is the
    tracker's own prediction, to hold against ``phantom_error_m``.

    ``tracking_usable`` is the tracking state right after the frame was processed, and
    ``accepted_age_s`` the age, at that moment, of the newest accepted acquisition (empty
    before the first accepted frame). ``processing_latency_s`` is the time the tracker
    needed for the frame; it excludes the camera cadence and any transport delay, and is
    empty for a dropped frame, which has no image to process.
    """

    sequence_id: str
    clean: bool
    frame_index: int
    t_s: float
    dropped: bool
    declared_visible: bool
    true_visible_marker_count: int | None = None
    detected_marker_count: int | None = None
    accepted: bool
    validity_reason: str
    translation_error_m: float | None = None
    rotation_error_rad: float | None = None
    phantom_error_m: float | None = None
    predicted_phantom_std_m: float | None = None
    quality: float | None = None
    reprojection_error_px: float | None = None
    tracking_usable: bool
    accepted_age_s: float | None = None
    processing_latency_s: float | None = None


class RobotRow(CoreModel):
    """One robot scenario run through the planning and execution stack.

    ``category`` is ``reachable``, ``unreachable``, ``invalid``, ``invalidation`` or
    ``stop``. ``expected_outcome`` and ``observed_outcome`` use the robot action states
    (``succeeded``, ``aborted``, ``stopped``) or ``refused`` for a request that never became
    a plan. ``error_code`` is the structured error of a refusal or failure.

    The endpoint errors compare the pointer tip computed independently from the reported
    joints with the commanded standoff pose. ``pointing_error_m`` is the distance from the
    target to the pointer's ray. The two stop times run from the stop request to the
    bridge's acknowledgement and to the first state report with the joints at rest.
    ``invalidation_outcome`` is ``execution_prevented`` or ``stale_plan_executed`` for a
    scenario that changes an input after planning, or ``not_tested`` when no plan came about
    that could have been invalidated; that counts as not prevented.

    ``case_id`` is the declared scenario and ``repetition`` the run of it, so that
    ``scenario_id`` is unique in the table. ``attempts`` counts how often the run was tried:
    more than one means that earlier attempts were refused or stopped for old tracking data,
    and ``detail`` says so. ``design_target_error_m`` is the distance from the pointer's ray
    to the target of the phantom's design at the pose the phantom was placed at; it includes
    the errors of registration and tracking, which ``pointing_error_m`` does not.
    ``repeat_distance_m`` is the distance between the pointer tip after this run and after the
    first completed run of the same scenario.

    ``max_tick_gap_s`` and ``ticks`` are the longest time between two checks of the motion
    monitor and their number, from the stored execution. The ``tracking_age_*`` columns
    summarise the age of the newest accepted camera frame, read ``tracking_age_samples``
    times during the motion, against the limit ``tracking_age_limit_s``.
    ``tracking_unusable_samples`` counts the readings that found tracking not usable.

    ``joint_change_rad`` is the largest change of a joint while the robot had to stay where
    it was (after the end of a motion, or during a refused request) and ``motions_started``
    how many motions the bridge started during the scenario. ``load_average_1m`` is the
    operating system's one-minute load average at the end of the scenario, everything else on
    the machine included; it is empty where the system has none.
    """

    scenario_id: str
    category: str
    expected_outcome: str
    observed_outcome: str
    error_code: str = ""
    planning_time_s: float | None = None
    execution_duration_s: float | None = None
    endpoint_position_error_m: float | None = None
    endpoint_orientation_error_rad: float | None = None
    pointing_error_m: float | None = None
    stop_request_to_acknowledge_s: float | None = None
    stop_request_to_rest_s: float | None = None
    invalidation_outcome: str = ""
    detail: str = ""
    case_id: str = ""
    repetition: int = 1
    attempts: int = 1
    expected_error_code: str = ""
    design_target_error_m: float | None = None
    repeat_distance_m: float | None = None
    max_tick_gap_s: float | None = None
    ticks: int | None = None
    tracking_age_samples: int | None = None
    tracking_age_median_s: float | None = None
    tracking_age_max_s: float | None = None
    tracking_age_limit_s: float | None = None
    tracking_unusable_samples: int | None = None
    joint_change_rad: float | None = None
    motions_started: int | None = None
    load_average_1m: float | None = None


class NumericalRow(CoreModel):
    """One numerical check of coordinate algebra or of image import.

    ``suite`` is ``coordinate_algebra`` or ``import_equivalence``. ``max_error_m`` is the
    largest disagreement over ``sample_count`` points between the code under test and an
    independent reference, and ``scale_m`` the largest coordinate magnitude involved, which
    says how many digits the error leaves.
    """

    suite: str
    check: str
    case_id: str
    sample_count: int
    max_error_m: float
    scale_m: float | None = None
    detail: str = ""


class GuardRow(CoreModel):
    """One deliberately wrong input and whether it was detected.

    ``category`` is ``left_right_flip``, ``factor_1000``, ``non_rigid_calibration`` or
    ``unknown_unit`` for the reflection and unit guard, and any other name for further
    injected errors. ``expected`` states what a correct system does with the input,
    ``observed_status`` and ``observed_code`` what it did, and ``detected`` whether that
    met the expectation.
    """

    category: str
    case_id: str
    subsystem: str
    injected: str
    expected: str
    observed_status: str
    observed_code: str = ""
    detected: bool
    detail: str = ""


class ValidityLapseRow(CoreModel):
    """One moment at which tracking stopped being usable, observed in real time.

    While a sequence is replayed at its cadence, the tracking state is polled every
    ``poll_interval_s``. A row is written when the state turns from usable to not usable.
    ``last_usable_age_s`` is the age of the newest accepted acquisition at the last poll
    that found tracking usable, and ``first_unusable_age_s`` at the first poll that did
    not. ``reason_code`` is the error the state gave, and ``require_valid_code`` the error
    raised when the accepted pose was demanded at that moment (empty if none was raised).
    """

    sequence_id: str
    lapse_index: int
    reason_code: str
    max_age_s: float
    last_usable_age_s: float
    first_unusable_age_s: float
    require_valid_code: str = ""
    poll_interval_s: float


class PerformanceRow(CoreModel):
    """One timed or sized repetition.

    ``metric`` names what was measured and ``case_id`` on what. Exactly one of
    ``duration_s``, ``size_bytes`` and ``rate_hz`` is filled. ``warmup`` marks repetitions
    that ran before measurement began; they are kept in the file and left out of every
    summary.
    """

    metric: str
    case_id: str
    repetition: int
    warmup: bool
    duration_s: float | None = None
    size_bytes: int | None = None
    rate_hz: float | None = None
    detail: str = ""


class StackCheckRow(CoreModel):
    """One check made during a run through the whole stack (application, service, robot).

    ``gate`` names the acceptance gate the check belongs to: ``persistence``,
    ``cancellation``, or another name for a check that belongs to no gate. ``run_kind`` is
    ``normal``, ``interrupted`` or ``slicer_window`` for a run made through the application's
    window, whose steps were recorded by that run.
    """

    run_id: str
    run_kind: str
    gate: str
    check_id: str
    expected: str
    observed: str
    passed: bool
    detail: str = ""


TABLE_FILES: Final[dict[str, type[CoreModel]]] = {
    REGISTRATION_FILE: RegistrationRow,
    TRACKING_FILE: TrackingRow,
    ROBOT_FILE: RobotRow,
    NUMERICAL_FILE: NumericalRow,
    GUARD_FILE: GuardRow,
    VALIDITY_FILE: ValidityLapseRow,
    PERFORMANCE_FILE: PerformanceRow,
    FULL_STACK_FILE: StackCheckRow,
}
"""Every table file with the model of its rows."""

Row = TypeVar("Row", bound=CoreModel)


def _cell(value: object) -> str:
    """Text of one cell: empty for ``None``, ``true``/``false``, shortest exact float."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def rows_to_csv_text(rows: Iterable[CoreModel], model: type[CoreModel]) -> str:
    """Return ``rows`` as CSV text with a header line, even when there are no rows.

    Floats are written with the shortest text that reads back to the same value.
    """
    columns = list(model.model_fields)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        if not isinstance(row, model):
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"A {type(row).__name__} cannot be written to a table of {model.__name__}.",
                f"table:{model.__name__}",
            )
        data = row.model_dump()
        writer.writerow([_cell(data[name]) for name in columns])
    return buffer.getvalue()


def rows_from_csv_text(text: str, model: type[Row], *, name: str = "table") -> list[Row]:
    """Parse CSV text written by :func:`rows_to_csv_text`.

    The header must be exactly the model's columns in order, so that a file from another
    version is refused instead of being read with shifted meanings. An empty cell becomes
    ``None``, or the empty string in a text column.

    Raises ``CortexNavError(ARTIFACT_CORRUPTED)`` naming the line and the column at fault.
    """
    columns = list(model.model_fields)
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration:
        raise _corrupted(name, "it is empty; a result table starts with a header line") from None
    if header != columns:
        raise _corrupted(
            name,
            f"its header is {','.join(header)!r}, but {model.__name__} has the columns "
            f"{','.join(columns)!r}",
        )
    text_columns = {
        column for column, info in model.model_fields.items() if info.annotation in (str, "str")
    }
    rows: list[Row] = []
    for line_number, cells in enumerate(reader, start=2):
        if not cells:
            continue
        if len(cells) != len(columns):
            raise _corrupted(
                name, f"line {line_number} has {len(cells)} cells instead of {len(columns)}"
            )
        record = {
            column: (cell if cell != "" or column in text_columns else None)
            for column, cell in zip(columns, cells, strict=True)
        }
        try:
            rows.append(model.model_validate(record))
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(part) for part in first["loc"])
            raise _corrupted(name, f"line {line_number}, column {where}: {first['msg']}") from exc
    return rows


def _corrupted(name: str, problem: str) -> CortexNavError:
    return CortexNavError(
        ErrorCode.ARTIFACT_CORRUPTED,
        f"The result table {name} cannot be read: {problem}.",
        f"file:{name}",
        action="Run the benchmark again to regenerate the table.",
    )


def write_rows(path: str | Path, rows: Sequence[CoreModel], model: type[CoreModel]) -> Path:
    """Write ``rows`` to ``path`` as UTF-8 CSV, replacing the file in one step."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.partial-{os.getpid()}")
    with partial.open("w", encoding="utf-8", newline="") as handle:
        handle.write(rows_to_csv_text(rows, model))
    partial.replace(target)
    return target


def read_rows(path: str | Path, model: type[Row]) -> list[Row]:
    """Read a table written by :func:`write_rows`.

    Raises ``CortexNavError(ARTIFACT_MISSING)`` when the file does not exist and
    ``ARTIFACT_CORRUPTED`` when it does not hold the model's columns and types.
    """
    source = Path(path)
    try:
        with source.open(encoding="utf-8", newline="") as handle:
            text = handle.read()
    except FileNotFoundError:
        raise CortexNavError(
            ErrorCode.ARTIFACT_MISSING,
            f"The result table {source.name} does not exist.",
            f"file:{source.name}",
            action="Run the benchmark suite that produces it.",
        ) from None
    except (OSError, UnicodeDecodeError) as exc:
        raise _corrupted(source.name, f"{type(exc).__name__}") from exc
    return rows_from_csv_text(text, model, name=source.name)
