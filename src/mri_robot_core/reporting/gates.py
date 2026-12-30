"""The numerical acceptance gates, evaluated from the result tables.

:data:`GATE_DEFINITIONS` declares every gate: what is measured, the threshold, and the table
the measurement is taken from. :func:`evaluate_gates` computes each gate from the rows it
is given and returns one :class:`GateResult` per gate with one of three outcomes:

``passed``
    A measurement exists and meets the threshold.
``failed``
    A measurement exists and does not meet it, or cases the gate needs produced no value.
``not_measured``
    The table is absent or holds no row the gate applies to. A gate without a measurement
    is never reported as passed.

The thresholds are acceptance limits on declared synthetic fixtures. They are not claims of
clinical performance. They are constants here and are not read from any results file, so a
run cannot move its own goalposts.

How the tables are reduced
--------------------------
* Coordinate algebra, import equivalence: the largest error of any check.
* Reflection and unit guard: the share of injected errors detected, and only when all four
  kinds (left/right flip, factor 1000, non-rigid calibration, unknown unit) are present.
* Noiseless point registration: the largest independent-target RMS error.
* Noisy point registration: the median over seeds of the held-out RMS error of each seed.
* Outliers: the share of seeds in which the robust fit has a smaller independent error than
  the ordinary fit; degenerate fixtures: the share rejected.
* Image registration: the median over cases of each case's median landmark error.
* Clean tracking: the median error over frames that are declared visible in clean
  sequences.
* Hidden frames, tracking timeout: the largest age of the newest accepted frame at which
  tracking was still reported usable.
* Robot, persistence, cancellation: the largest error or the share of checks met.

In every median a case without a value (a failed fit, a visible frame that was not
accepted) counts as larger than any measured value.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import ValidationError

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import CoreModel
from mri_robot_core.reporting.statistics import median_counting_failures, summarize
from mri_robot_core.reporting.tables import (
    FULL_STACK_FILE,
    GUARD_FILE,
    NUMERICAL_FILE,
    REGISTRATION_FILE,
    ROBOT_FILE,
    TRACKING_FILE,
    VALIDITY_FILE,
    GuardRow,
    NumericalRow,
    PerformanceRow,
    RegistrationRow,
    RobotRow,
    StackCheckRow,
    TrackingRow,
    ValidityLapseRow,
)

__all__ = [
    "GATES_FILE",
    "GATES_SCHEMA",
    "GATE_DEFINITIONS",
    "GUARD_CATEGORIES",
    "GateDefinition",
    "GateResult",
    "GateStatus",
    "ResultTables",
    "evaluate_gates",
    "format_gate_value",
    "gate_counts",
    "read_gates",
    "write_gates",
]

GATES_FILE: Final = "gates.json"
GATES_SCHEMA: Final = "cortexnav.gates"

GUARD_CATEGORIES: Final[tuple[str, ...]] = (
    "left_right_flip",
    "factor_1000",
    "non_rigid_calibration",
    "unknown_unit",
)
"""The four kinds of injected error the reflection and unit guard must detect."""

_ONE_DEGREE_RAD: Final = math.radians(1.0)
_STATUS_VALID: Final = "valid"
_STALE_CODE: Final = "TRACKING_STALE"


class GateStatus(str, Enum):
    """Outcome of a gate."""

    PASSED = "passed"
    FAILED = "failed"
    NOT_MEASURED = "not_measured"


@dataclass(frozen=True)
class GateDefinition:
    """One declared gate.

    ``threshold`` is in ``unit`` (``m``, ``rad``, ``s`` or ``fraction``) and the gate is met
    when ``measured <comparison> threshold``. ``display`` chooses how values are written for
    people: ``m_sci`` (metres, scientific), ``mm``, ``deg``, ``ms`` or ``percent``.
    ``suite`` names the benchmark suite that produces the measurement.
    """

    id: str
    area: str
    title: str
    requirement: str
    quantity: str
    comparison: Literal["<", "<=", ">="]
    threshold: float
    unit: Literal["m", "rad", "s", "fraction"]
    display: Literal["m_sci", "mm", "deg", "ms", "percent"]
    source_file: str
    suite: str


class GateResult(CoreModel):
    """A gate with its measurement.

    ``measured`` is in ``unit`` and is empty when nothing was measured or when the value is
    not finite (more than half of the cases failed). ``sample_count`` is the number of cases
    behind the measurement and ``failures`` how many of them produced no value or did not
    meet their expectation. ``detail`` names tails, failures and the worst cases.
    """

    id: str
    area: str
    title: str
    requirement: str
    quantity: str
    comparison: str
    threshold: float
    unit: str
    display: str
    measured: float | None
    sample_count: int
    failures: int
    status: GateStatus
    source_file: str
    suite: str
    detail: str


@dataclass(frozen=True)
class ResultTables:
    """The rows of every result table. ``None`` means the table does not exist."""

    registration: Sequence[RegistrationRow] | None = None
    tracking: Sequence[TrackingRow] | None = None
    robot: Sequence[RobotRow] | None = None
    numerical: Sequence[NumericalRow] | None = None
    guards: Sequence[GuardRow] | None = None
    validity: Sequence[ValidityLapseRow] | None = None
    performance: Sequence[PerformanceRow] | None = None
    full_stack: Sequence[StackCheckRow] | None = None


GATE_DEFINITIONS: Final[tuple[GateDefinition, ...]] = (
    GateDefinition(
        "coordinate_algebra",
        "Numerical correctness",
        "Coordinate algebra",
        "Forward/inverse and composition errors below 1e-9 m in float64 for controlled, "
        "finite, well-conditioned cases",
        "Largest error of any check",
        "<",
        1e-9,
        "m",
        "m_sci",
        NUMERICAL_FILE,
        "coordinates",
    ),
    GateDefinition(
        "import_equivalence",
        "Numerical correctness",
        "Import equivalence",
        "Matched synthetic NIfTI and DICOM landmark physical locations agree within 1e-6 m",
        "Largest landmark disagreement between the two forms and the analytic definition",
        "<",
        1e-6,
        "m",
        "m_sci",
        NUMERICAL_FILE,
        "import",
    ),
    GateDefinition(
        "reflection_unit_guard",
        "Numerical correctness",
        "Reflection and unit guard",
        "Left/right flip, factor-1000 error, non-rigid calibration and unknown-unit fixtures "
        "are detected",
        "Share of cases handled as expected",
        ">=",
        1.0,
        "fraction",
        "percent",
        GUARD_FILE,
        "guards",
    ),
    GateDefinition(
        "point_noiseless",
        "Registration accuracy",
        "Noiseless point registration",
        "Independent target RMS error below 1e-6 m",
        "Largest independent-target RMS error",
        "<",
        1e-6,
        "m",
        "m_sci",
        REGISTRATION_FILE,
        "point_registration",
    ),
    GateDefinition(
        "point_noisy",
        "Registration accuracy",
        "Noisy point registration",
        "With well-spread fiducials and 0.25 mm Gaussian measurement noise, median "
        "held-out-target TRE below 1.5 mm across the fixed evaluation seeds",
        "Median over seeds of the held-out RMS error",
        "<",
        0.0015,
        "m",
        "mm",
        REGISTRATION_FILE,
        "point_registration",
    ),
    GateDefinition(
        "outlier_robust",
        "Registration accuracy",
        "Outlier handling, robust fit",
        "With 20% large outliers, the robust fit improves independent TRE over the ordinary fit",
        "Share of seeds in which the robust fit is better",
        ">=",
        1.0,
        "fraction",
        "percent",
        REGISTRATION_FILE,
        "point_registration",
    ),
    GateDefinition(
        "degenerate_rejected",
        "Registration accuracy",
        "Outlier handling, degenerate fits",
        "Degenerate fits are rejected",
        "Share of degenerate fixtures rejected",
        ">=",
        1.0,
        "fraction",
        "percent",
        REGISTRATION_FILE,
        "point_registration",
    ),
    GateDefinition(
        "image_registration",
        "Registration accuracy",
        "Image registration",
        "On small known rigid perturbations within the documented capture range, median "
        "independent landmark error below 2 mm across the required synthetic cases",
        "Median over cases of the median landmark error",
        "<",
        0.002,
        "m",
        "mm",
        REGISTRATION_FILE,
        "image_registration",
    ),
    GateDefinition(
        "tracking_clean_translation",
        "Tracking performance",
        "Synthetic tracking, clean: translation",
        "On declared visible, nondegenerate board poses, median translation error below 2 mm",
        "Median translation error over declared-visible frames",
        "<",
        0.002,
        "m",
        "mm",
        TRACKING_FILE,
        "tracking",
    ),
    GateDefinition(
        "tracking_clean_rotation",
        "Tracking performance",
        "Synthetic tracking, clean: orientation",
        "On declared visible, nondegenerate board poses, median orientation error below 1 degree",
        "Median orientation error over declared-visible frames",
        "<",
        _ONE_DEGREE_RAD,
        "rad",
        "deg",
        TRACKING_FILE,
        "tracking",
    ),
    GateDefinition(
        "tracking_hidden_validity",
        "Tracking performance",
        "Synthetic tracking, stressed",
        "Hidden or out-of-view frames cannot remain valid indefinitely",
        "Largest age of the newest accepted frame while tracking was reported usable",
        "<=",
        0.25,
        "s",
        "ms",
        TRACKING_FILE,
        "tracking",
    ),
    GateDefinition(
        "tracking_timeout",
        "Tracking performance",
        "Tracking timeout",
        "Invalidity is raised after the declared age threshold and before execution can proceed",
        "Largest age at which tracking was still reported usable, in real time",
        "<=",
        0.25,
        "s",
        "ms",
        VALIDITY_FILE,
        "tracking",
    ),
    GateDefinition(
        "robot_endpoint_position",
        "Robot mock behaviour",
        "Robot mock endpoint: position",
        "For reachable presets, the independently computed TCP endpoint is within 1 mm of "
        "the commanded standoff pose",
        "Largest endpoint position error",
        "<",
        0.001,
        "m",
        "mm",
        ROBOT_FILE,
        "robot",
    ),
    GateDefinition(
        "robot_endpoint_orientation",
        "Robot mock behaviour",
        "Robot mock endpoint: orientation",
        "For reachable presets, the independently computed TCP endpoint is within 1 degree "
        "of the commanded standoff pose",
        "Largest endpoint orientation error",
        "<",
        _ONE_DEGREE_RAD,
        "rad",
        "deg",
        ROBOT_FILE,
        "robot",
    ),
    GateDefinition(
        "pointing_geometry",
        "Robot mock behaviour",
        "Pointing geometry",
        "For noiseless accepted fixtures, target-to-pointer-ray distance below 1 mm",
        "Largest distance from the target to the pointer ray",
        "<",
        0.001,
        "m",
        "mm",
        ROBOT_FILE,
        "robot",
    ),
    GateDefinition(
        "invalidation",
        "Robot mock behaviour",
        "Invalidation",
        "A changed target, registration, calibration or scene prevents execution of the stale plan",
        "Share of invalidation scenarios in which execution was prevented",
        ">=",
        1.0,
        "fraction",
        "percent",
        ROBOT_FILE,
        "robot",
    ),
    GateDefinition(
        "persistence",
        "Robot mock behaviour",
        "Persistence",
        "Restart preserves completed inputs and results; interrupted jobs are not marked "
        "successful; movement does not resume by itself",
        "Share of persistence checks met",
        ">=",
        1.0,
        "fraction",
        "percent",
        FULL_STACK_FILE,
        "full_stack",
    ),
    GateDefinition(
        "cancellation",
        "Robot mock behaviour",
        "Cancellation",
        "Scientific and robot cancellations end the worker or action, or fail with an "
        "explicit acknowledgement",
        "Share of cancellation checks met",
        ">=",
        1.0,
        "fraction",
        "percent",
        FULL_STACK_FILE,
        "full_stack",
    ),
)
"""Every gate, in report order."""


# --------------------------------------------------------------------------------------
# Measurements
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Measurement:
    """What a table yields for one gate. ``value`` may be infinite."""

    value: float | None
    samples: int
    failures: int = 0
    detail: str = ""
    violated: bool = False
    """True when a condition of the gate was broken that the value does not express."""


def _missing(reason: str) -> _Measurement:
    return _Measurement(None, 0, detail=reason)


def _mm(value_m: float) -> str:
    return f"{1000.0 * value_m:.3f} mm"


def _largest_numerical_error(suite: str) -> Callable[[ResultTables], _Measurement]:
    def measure(tables: ResultTables) -> _Measurement:
        rows = [row for row in tables.numerical or () if row.suite == suite]
        if not rows:
            return _missing(f"No {suite} check is in the table.")
        worst = max(rows, key=lambda row: row.max_error_m)
        points = sum(row.sample_count for row in rows)
        return _Measurement(
            worst.max_error_m,
            len(rows),
            detail=f"{len(rows)} checks over {points} points; largest in {worst.case_id} "
            f"({worst.check}).",
        )

    return measure


def _guard(tables: ResultTables) -> _Measurement:
    rows = [row for row in tables.guards or () if row.category in GUARD_CATEGORIES]
    absent = [name for name in GUARD_CATEGORIES if all(row.category != name for row in rows)]
    if absent:
        return _missing("No fixture for: " + ", ".join(absent) + ".")
    missed = [row.case_id for row in rows if not row.detected]
    detail = (
        f"{len(rows) - len(missed)} of {len(rows)} cases handled as expected, controls included."
    )
    if missed:
        detail += " Not as expected: " + ", ".join(missed) + "."
    return _Measurement((len(rows) - len(missed)) / len(rows), len(rows), len(missed), detail)


def _registration_rows(tables: ResultTables, kind: str, group: str) -> list[RegistrationRow]:
    return [row for row in tables.registration or () if row.kind == kind and row.group == group]


def _solved(row: RegistrationRow, value: float | None) -> bool:
    return row.status == _STATUS_VALID and value is not None


def _point_noiseless(tables: ResultTables) -> _Measurement:
    rows = _registration_rows(tables, "point", "noiseless")
    if not rows:
        return _missing("No noiseless point registration is in the table.")
    values = [row.tre_rms_m for row in rows if _solved(row, row.tre_rms_m)]
    failed = [row.case_id for row in rows if not _solved(row, row.tre_rms_m)]
    detail = f"{len(rows)} case(s), {rows[0].tre_count or 0} independent targets each."
    if failed:
        detail += " Not valid: " + ", ".join(failed) + "."
    numbers = [value for value in values if value is not None]
    return _Measurement(
        max(numbers) if numbers else None, len(rows), len(failed), detail, bool(failed)
    )


def _median_gate(
    rows: Sequence[RegistrationRow], value_of: Callable[[RegistrationRow], float | None]
) -> _Measurement:
    values: list[float] = []
    ids: list[str] = []
    failed: list[str] = []
    for row in rows:
        value = value_of(row)
        if row.status == _STATUS_VALID and value is not None:
            values.append(value)
            ids.append(row.case_id)
        else:
            failed.append(row.case_id)
    summary = summarize(values, ids, failures=len(failed))
    parts = [f"{len(rows)} cases"]
    if summary.p95 is not None:
        parts.append(f"p95 {_mm(summary.p95)}")
    if summary.maximum is not None:
        parts.append(f"max {_mm(summary.maximum)} ({summary.worst[0].case_id})")
    detail = ", ".join(parts) + "."
    if failed:
        detail += f" {len(failed)} without a valid result: " + ", ".join(failed) + "."
    return _Measurement(
        median_counting_failures(values, len(failed)), len(rows), len(failed), detail
    )


def _point_noisy(tables: ResultTables) -> _Measurement:
    rows = _registration_rows(tables, "point", "noisy")
    if not rows:
        return _missing("No noisy point registration is in the table.")
    return _median_gate(rows, lambda row: row.tre_rms_m)


def _image_registration(tables: ResultTables) -> _Measurement:
    rows = _registration_rows(tables, "image", "capture_range")
    if not rows:
        return _missing("No image registration inside the capture range is in the table.")
    return _median_gate(rows, lambda row: row.tre_median_m)


def _outlier_robust(tables: ResultTables) -> _Measurement:
    ordinary = {row.seed: row for row in _registration_rows(tables, "point", "outlier_ordinary")}
    robust = {row.seed: row for row in _registration_rows(tables, "point", "outlier_robust")}
    seeds = sorted(
        (seed for seed in robust if seed in ordinary), key=lambda seed: (seed is None, seed)
    )
    if not seeds:
        return _missing("No outlier case with both an ordinary and a robust fit is in the table.")
    worse: list[str] = []
    for seed in seeds:
        fit, reference = robust[seed], ordinary[seed]
        improved = _solved(fit, fit.tre_rms_m) and (
            reference.tre_rms_m is None
            or (fit.tre_rms_m is not None and fit.tre_rms_m < reference.tre_rms_m)
        )
        if not improved:
            worse.append(fit.case_id)
    robust_values = [value for seed in seeds if (value := robust[seed].tre_rms_m) is not None]
    ordinary_values = [value for seed in seeds if (value := ordinary[seed].tre_rms_m) is not None]
    detail = f"{len(seeds) - len(worse)} of {len(seeds)} seeds improved."
    if robust_values and ordinary_values:
        detail += (
            f" Median independent RMS error: robust "
            f"{_mm(summarize(robust_values).median or 0.0)}, ordinary "
            f"{_mm(summarize(ordinary_values).median or 0.0)}."
        )
    if worse:
        detail += " Not improved: " + ", ".join(worse) + "."
    return _Measurement((len(seeds) - len(worse)) / len(seeds), len(seeds), len(worse), detail)


def _degenerate(tables: ResultTables) -> _Measurement:
    rows = _registration_rows(tables, "point", "degenerate")
    if not rows:
        return _missing("No degenerate fixture is in the table.")
    accepted = [row.case_id for row in rows if row.status == _STATUS_VALID]
    detail = f"{len(rows) - len(accepted)} of {len(rows)} degenerate fixtures rejected."
    if accepted:
        detail += " Accepted: " + ", ".join(accepted) + "."
    return _Measurement((len(rows) - len(accepted)) / len(rows), len(rows), len(accepted), detail)


def _clean_tracking(
    value_of: Callable[[TrackingRow], float | None], unit: str
) -> Callable[[ResultTables], _Measurement]:
    def text(value: float) -> str:
        return _mm(value) if unit == "m" else f"{math.degrees(value):.3f} deg"

    def measure(tables: ResultTables) -> _Measurement:
        rows = [row for row in tables.tracking or () if row.clean and row.declared_visible]
        if not rows:
            return _missing("No declared-visible frame of a clean sequence is in the table.")
        values: list[float] = []
        ids: list[str] = []
        failures = 0
        for row in rows:
            value = value_of(row)
            if row.accepted and value is not None:
                values.append(value)
                ids.append(f"{row.sequence_id}#{row.frame_index}")
            else:
                failures += 1
        summary = summarize(values, ids, failures=failures)
        sequences = len({row.sequence_id for row in rows})
        detail = f"{len(rows)} declared-visible frames of {sequences} clean sequences"
        if summary.p95 is not None:
            detail += f", p95 {text(summary.p95)}"
        if summary.maximum is not None:
            detail += f", max {text(summary.maximum)} ({summary.worst[0].case_id})"
        detail += f". Detection failures: {failures}."
        return _Measurement(median_counting_failures(values, failures), len(rows), failures, detail)

    return measure


def _hidden_validity(tables: ResultTables) -> _Measurement:
    rows = list(tables.tracking or ())
    unseen = [row for row in rows if row.dropped or not row.declared_visible]
    if not unseen:
        return _missing("No hidden, out-of-view or dropped frame is in the table.")
    usable = [row for row in rows if row.tracking_usable]
    orphans = [row for row in usable if row.accepted_age_s is None]
    ages = [row.accepted_age_s for row in usable if row.accepted_age_s is not None]
    unusable_unseen = sum(not row.tracking_usable for row in unseen)
    detail = (
        f"{len(unseen)} frames that were not declared visible (hidden, partly covered, out "
        f"of view or dropped); tracking was not usable after {unusable_unseen} of them."
    )
    if orphans:
        detail += (
            f" Tracking was reported usable at {len(orphans)} frame(s) before any frame had "
            "been accepted."
        )
    return _Measurement(
        max(ages) if ages else 0.0, len(unseen), len(orphans), detail, bool(orphans)
    )


def _timeout(tables: ResultTables) -> _Measurement:
    rows = [row for row in tables.validity or () if row.reason_code == _STALE_CODE]
    if not rows:
        return _missing("No loss of validity through age was observed.")
    early = [row for row in rows if row.first_unusable_age_s <= row.max_age_s]
    unraised = [row for row in rows if row.require_valid_code != _STALE_CODE]
    earliest = min(row.first_unusable_age_s for row in rows)
    detail = (
        f"{len(rows)} losses of validity through age; earliest observed at "
        f"{1000.0 * earliest:.1f} ms. Asking for the pose raised {_STALE_CODE} in "
        f"{len(rows) - len(unraised)} of {len(rows)}."
    )
    if early:
        detail += f" {len(early)} came before the age threshold."
    failures = len({(row.sequence_id, row.lapse_index) for row in (*early, *unraised)})
    return _Measurement(
        max(row.last_usable_age_s for row in rows), len(rows), failures, detail, failures > 0
    )


def _robot_endpoint(
    value_of: Callable[[RobotRow], float | None], unit: str
) -> Callable[[ResultTables], _Measurement]:
    def measure(tables: ResultTables) -> _Measurement:
        rows = [row for row in tables.robot or () if row.category == "reachable"]
        if not rows:
            return _missing("No reachable robot scenario is in the table.")
        pairs = [
            (row.scenario_id, value)
            for row in rows
            if row.observed_outcome == "succeeded" and (value := value_of(row)) is not None
        ]
        failed = [row.scenario_id for row in rows if row.scenario_id not in dict(pairs)]
        cases = {row.case_id or row.scenario_id for row in rows}
        runs = f"{len(rows)} runs of " if len(cases) < len(rows) else ""
        detail = f"{runs}{len(cases)} reachable scenarios."
        if pairs:
            worst_id, worst = max(pairs, key=lambda pair: pair[1])
            shown = _mm(worst) if unit == "m" else f"{math.degrees(worst):.3f} deg"
            detail += f" Largest {shown} in {worst_id}."
        if failed:
            detail += " Without a completed endpoint: " + ", ".join(failed) + "."
        return _Measurement(
            max(value for _, value in pairs) if pairs else None,
            len(rows),
            len(failed),
            detail,
            bool(failed),
        )

    return measure


def _pointing(tables: ResultTables) -> _Measurement:
    pairs = [
        (row.scenario_id, row.pointing_error_m)
        for row in tables.robot or ()
        if row.pointing_error_m is not None
    ]
    if not pairs:
        return _missing("No pointing error is in the table.")
    worst_id, worst = max(pairs, key=lambda pair: pair[1])
    return _Measurement(worst, len(pairs), detail=f"{len(pairs)} motions; largest in {worst_id}.")


def _invalidation(tables: ResultTables) -> _Measurement:
    rows = [row for row in tables.robot or () if row.invalidation_outcome]
    if not rows:
        return _missing("No invalidation scenario is in the table.")
    open_rows = [row for row in rows if row.invalidation_outcome != "execution_prevented"]
    untested = [row.scenario_id for row in open_rows if row.invalidation_outcome == "not_tested"]
    executed = [row.scenario_id for row in open_rows if row.scenario_id not in untested]
    detail = f"Execution prevented in {len(rows) - len(open_rows)} of {len(rows)} scenarios."
    if executed:
        detail += " Not prevented: " + ", ".join(executed) + "."
    if untested:
        detail += " Not tested, because no plan was made: " + ", ".join(untested) + "."
    return _Measurement((len(rows) - len(open_rows)) / len(rows), len(rows), len(open_rows), detail)


def _stack_checks(gate: str) -> Callable[[ResultTables], _Measurement]:
    def measure(tables: ResultTables) -> _Measurement:
        rows = [row for row in tables.full_stack or () if row.gate == gate]
        if not rows:
            return _missing(f"No {gate} check from a full-stack run is in the table.")
        unmet = [f"{row.run_id}/{row.check_id}" for row in rows if not row.passed]
        detail = f"{len(rows) - len(unmet)} of {len(rows)} checks met."
        if unmet:
            detail += " Not met: " + ", ".join(unmet) + "."
        return _Measurement((len(rows) - len(unmet)) / len(rows), len(rows), len(unmet), detail)

    return measure


_MEASURES: Final[Mapping[str, Callable[[ResultTables], _Measurement]]] = {
    "coordinate_algebra": _largest_numerical_error("coordinate_algebra"),
    "import_equivalence": _largest_numerical_error("import_equivalence"),
    "reflection_unit_guard": _guard,
    "point_noiseless": _point_noiseless,
    "point_noisy": _point_noisy,
    "outlier_robust": _outlier_robust,
    "degenerate_rejected": _degenerate,
    "image_registration": _image_registration,
    "tracking_clean_translation": _clean_tracking(lambda row: row.translation_error_m, "m"),
    "tracking_clean_rotation": _clean_tracking(lambda row: row.rotation_error_rad, "rad"),
    "tracking_hidden_validity": _hidden_validity,
    "tracking_timeout": _timeout,
    "robot_endpoint_position": _robot_endpoint(lambda row: row.endpoint_position_error_m, "m"),
    "robot_endpoint_orientation": _robot_endpoint(
        lambda row: row.endpoint_orientation_error_rad, "rad"
    ),
    "pointing_geometry": _pointing,
    "invalidation": _invalidation,
    "persistence": _stack_checks("persistence"),
    "cancellation": _stack_checks("cancellation"),
}


def _meets(value: float, comparison: str, threshold: float) -> bool:
    if comparison == "<":
        return value < threshold
    if comparison == "<=":
        return value <= threshold
    return value >= threshold


def _result(definition: GateDefinition, measurement: _Measurement, blocked: str = "") -> GateResult:
    value = measurement.value
    if measurement.samples == 0:
        status = GateStatus.NOT_MEASURED
    elif (
        value is None
        or measurement.violated
        or not _meets(value, definition.comparison, definition.threshold)
    ):
        status = GateStatus.FAILED
    else:
        status = GateStatus.PASSED
    detail = measurement.detail
    if status is GateStatus.NOT_MEASURED and blocked:
        detail = f"{detail} The {definition.suite} suite did not run: {blocked}".strip()
    if value is not None and not math.isfinite(value):
        detail = (detail + " The median falls on a case without a value.").strip()
    return GateResult(
        id=definition.id,
        area=definition.area,
        title=definition.title,
        requirement=definition.requirement,
        quantity=definition.quantity,
        comparison=definition.comparison,
        threshold=definition.threshold,
        unit=definition.unit,
        display=definition.display,
        measured=value if value is not None and math.isfinite(value) else None,
        sample_count=measurement.samples,
        failures=measurement.failures,
        status=status,
        source_file=definition.source_file,
        suite=definition.suite,
        detail=detail,
    )


def evaluate_gates(
    tables: ResultTables, blocked: Mapping[str, str] | None = None
) -> tuple[GateResult, ...]:
    """Evaluate every declared gate from ``tables``, in the order of the declaration.

    ``blocked`` maps a suite that did not run to the reason. It is added to the detail of
    the suite's gates that are not measured and changes no status.
    """
    reasons = blocked or {}
    return tuple(
        _result(definition, _MEASURES[definition.id](tables), reasons.get(definition.suite, ""))
        for definition in GATE_DEFINITIONS
    )


def gate_counts(gates: Sequence[GateResult]) -> dict[str, int]:
    """Number of gates with each status, keyed by the status value."""
    return {status.value: sum(gate.status is status for gate in gates) for status in GateStatus}


def format_gate_value(value: float | None, display: str) -> str:
    """Write a gate value for people, with its unit; an empty value gives an empty string.

    ``m_sci`` writes metres in scientific notation, ``mm`` millimetres, ``deg`` degrees and
    ``ms`` milliseconds from SI values, and ``percent`` a share as a percentage.
    """
    if value is None:
        return ""
    if display == "m_sci":
        return f"{value:.2e} m"
    if display == "mm":
        return f"{1000.0 * value:.3f} mm"
    if display == "deg":
        return f"{math.degrees(value):.3f} deg"
    if display == "ms":
        return f"{1000.0 * value:.1f} ms"
    if display == "percent":
        return f"{100.0 * value:.0f} %"
    raise ValueError(f"unknown display unit {display!r}")


# --------------------------------------------------------------------------------------
# gates.json
# --------------------------------------------------------------------------------------


def write_gates(path: str | Path, gates: Sequence[GateResult], *, evaluated_utc: str) -> Path:
    """Write the gate results to ``path`` as JSON, replacing the file in one step."""
    target = Path(path)
    document = {
        "schema": GATES_SCHEMA,
        "schema_version": 1,
        "evaluated_utc": evaluated_utc,
        "counts": gate_counts(gates),
        "gates": [gate.model_dump(mode="json") for gate in gates],
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.partial-{os.getpid()}")
    partial.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    partial.replace(target)
    return target


def read_gates(path: str | Path) -> tuple[tuple[GateResult, ...], str]:
    """Read ``gates.json``: the gate results and the time they were evaluated.

    Raises ``CortexNavError(ARTIFACT_MISSING)`` or ``ARTIFACT_CORRUPTED``.
    """
    source = Path(path)
    try:
        document: Any = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CortexNavError(
            ErrorCode.ARTIFACT_MISSING,
            f"The gate file {source.name} does not exist.",
            f"file:{source.name}",
        ) from None
    except (OSError, ValueError) as exc:
        raise _bad_gates(source, type(exc).__name__) from exc
    if not isinstance(document, dict) or document.get("schema") != GATES_SCHEMA:
        raise _bad_gates(source, f"it is not a {GATES_SCHEMA} document")
    try:
        gates = tuple(GateResult.model_validate(item) for item in document["gates"])
        evaluated = str(document["evaluated_utc"])
    except (KeyError, TypeError, ValidationError) as exc:
        raise _bad_gates(source, type(exc).__name__) from exc
    return gates, evaluated


def _bad_gates(source: Path, problem: str) -> CortexNavError:
    return CortexNavError(
        ErrorCode.ARTIFACT_CORRUPTED,
        f"The gate file {source.name} cannot be read: {problem}.",
        f"file:{source.name}",
        action="Run the benchmark again to regenerate it.",
    )
