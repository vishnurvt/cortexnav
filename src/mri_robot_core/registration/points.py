"""Image-to-phantom registration from paired fiducials, with checks and diagnostics.

:func:`register_points` estimates ``T_phantom_from_image`` from explicit
:class:`~mri_robot_core.models.FiducialPair` correspondences. It never estimates scale,
never returns a reflection and never repairs the input silently: unit errors, mirrored
point sets, swapped identities and ill-conditioned configurations are reported.

What is raised and what is returned
-----------------------------------
* Input that has no meaning as a registration problem raises ``CortexNavError``: duplicate
  identifiers, image points in more than one image frame, non-finite values, unknown
  settings.
* Everything else returns a :class:`PointRegistrationOutcome` whose status is one of
  ``valid``, ``insufficient_data``, ``degenerate_geometry``, ``excessive_residual`` or
  ``failed_computation``, always with diagnostics.
  :meth:`PointRegistrationOutcome.raise_for_status` turns a non-valid status into the
  matching structured error.

A transform is returned only for ``valid`` and, marked ``valid=False`` for inspection, for
``excessive_residual``. No other status carries a transform.

Fiducial registration error (FRE) is reported here. Target registration error is not: it
needs independent points and lives in :mod:`mri_robot_core.registration.evaluation`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from mri_robot_core.clock import monotonic_ns, utc_now_iso
from mri_robot_core.coordinates import Matrix, rotation_angle_rad
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import (
    FRAME_IMAGE_REFERENCE,
    FRAME_PHANTOM,
    BootstrapSummary,
    FiducialPair,
    FiducialResidual,
    Point,
    PointRegistrationMethod,
    PointRegistrationParameters,
    PointRegistrationResult,
    RegistrationStatus,
    Transform,
    is_image_frame,
)
from mri_robot_core.registration._common import (
    duplicates,
    format_mm,
    json_safe,
    positions_m,
    require_frame,
    require_setting,
    settings_from_additional,
)
from mri_robot_core.registration.rigid import (
    DEFAULT_MIN_SINGULAR_RATIO_COLLINEAR,
    DEFAULT_MIN_SINGULAR_RATIO_COPLANAR,
    GeometryCriteria,
    PointSetConditioning,
    kabsch,
    pair_weights,
    point_set_conditioning,
)
from mri_robot_core.registration.robust import (
    handedness_check,
    ransac_consensus,
    residual_vectors,
    rms_length,
    scale_diagnosis,
    suspected_swaps,
    unit_error_sentence,
)
from mri_robot_core.registration.uncertainty import bootstrap_target_dispersion

__all__ = [
    "DEFAULT_MAX_FRE_M",
    "DEFAULT_MIN_PAIRS",
    "DEFAULT_MIN_POINT_SEPARATION_M",
    "DEFAULT_RANSAC_ITERATIONS",
    "DEFAULT_RANSAC_THRESHOLD_M",
    "PointFitSettings",
    "PointRegistrationOutcome",
    "default_point_registration_parameters",
    "register_points",
]

DEFAULT_MIN_PAIRS: Final = 4
"""Fewest included pairs the application workflow accepts.

Three non-collinear pairs determine a rigid transform exactly and leave no residual to
judge it by. Four is the smallest number that can be non-coplanar and that leaves redundancy.
"""

DEFAULT_MAX_FRE_M: Final = 0.002
"""Default limit on the RMS fiducial registration error, 2 mm (research-demo value).

With 0.25 mm of localisation noise per axis the expected FRE of eight fiducials is about
0.38 mm, so 2 mm is roughly five times the expected value: noise passes, while a mislabelled
or misplaced fiducial, a mirrored set or a unit error does not.
"""

DEFAULT_RANSAC_THRESHOLD_M: Final = 0.002
"""Default residual below which a pair counts as an inlier in the robust fit, 2 mm."""

DEFAULT_RANSAC_ITERATIONS: Final = 500
"""Default number of random minimal samples drawn by the robust fit.

With three-point samples and 30 % outliers the chance that a single sample is clean is
about 0.34, so 500 draws miss every clean sample with probability below 1e-90.
"""

DEFAULT_MIN_POINT_SEPARATION_M: Final = 0.001
"""Two fiducials of one set closer than this (1 mm) are treated as the same point."""

_ERROR_CODE_OF_STATUS: Final[Mapping[RegistrationStatus, ErrorCode]] = {
    RegistrationStatus.INSUFFICIENT_DATA: ErrorCode.INSUFFICIENT_FIDUCIALS,
    RegistrationStatus.DEGENERATE_GEOMETRY: ErrorCode.DEGENERATE_FIDUCIALS,
    RegistrationStatus.EXCESSIVE_RESIDUAL: ErrorCode.REGISTRATION_QUALITY_FAILED,
    RegistrationStatus.FAILED_COMPUTATION: ErrorCode.REGISTRATION_FAILED,
}


# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PointFitSettings:
    """Method settings read from ``PointRegistrationParameters.additional``.

    Every field can be overridden by a key of the same name in ``additional``; an unknown
    key is rejected so that a misspelt setting cannot be ignored silently.

    Attributes
    ----------
    min_singular_ratio_collinear, min_singular_ratio_coplanar:
        Conditioning thresholds; see :class:`~mri_robot_core.registration.rigid.GeometryCriteria`.
    mirror_detection_margin:
        The smallest principal RMS extent ``s3`` must satisfy
        ``2 * s3 >= mirror_detection_margin * max_fre_m``. A mirrored point set leaves an
        RMS residual of ``2 * s3``, so the default of 2 makes a left/right error exceed the
        residual limit by at least a factor of two.
    min_point_separation_m:
        Two fiducials of one set closer than this are reported as duplicates.
    ransac_sample_size:
        Number of pairs in a random minimal sample; three is the minimum for a rigid fit.
    ransac_refinement_rounds:
        Most rounds of refit-and-reclassify after the best sample is found.
    swap_fre_ratio:
        Two pairs are reported as probably swapped when exchanging their phantom points
        lowers the FRE of the fit to at most this fraction of its value as given.
    use_covariance:
        Whether measurement covariances take part in the weights.
    """

    min_singular_ratio_collinear: float = DEFAULT_MIN_SINGULAR_RATIO_COLLINEAR
    min_singular_ratio_coplanar: float = DEFAULT_MIN_SINGULAR_RATIO_COPLANAR
    mirror_detection_margin: float = 2.0
    min_point_separation_m: float = DEFAULT_MIN_POINT_SEPARATION_M
    ransac_sample_size: int = 3
    ransac_refinement_rounds: int = 10
    swap_fre_ratio: float = 0.5
    use_covariance: bool = True

    @classmethod
    def from_additional(cls, additional: Mapping[str, Any]) -> PointFitSettings:
        """Build the settings from ``additional``, validating names, types and ranges.

        Raises ``CortexNavError(INVALID_INPUT)`` naming the offending key.
        """
        settings = settings_from_additional(cls, additional, what="point registration")
        for name, ok in (
            ("min_singular_ratio_collinear", 0.0 < settings.min_singular_ratio_collinear < 1.0),
            ("min_singular_ratio_coplanar", 0.0 < settings.min_singular_ratio_coplanar < 1.0),
            ("mirror_detection_margin", settings.mirror_detection_margin >= 0.0),
            ("min_point_separation_m", settings.min_point_separation_m >= 0.0),
            ("ransac_sample_size", settings.ransac_sample_size >= 3),
            ("ransac_refinement_rounds", settings.ransac_refinement_rounds >= 0),
            ("swap_fre_ratio", 0.0 < settings.swap_fre_ratio < 1.0),
        ):
            require_setting(ok, name, getattr(settings, name), what="point registration")
        return settings

    def geometry_criteria(self, max_fre_m: float) -> GeometryCriteria:
        """Return the conditioning rule for a fit with the residual limit ``max_fre_m``."""
        return GeometryCriteria(
            min_singular_ratio_collinear=self.min_singular_ratio_collinear,
            min_singular_ratio_coplanar=self.min_singular_ratio_coplanar,
            min_smallest_extent_m=0.5 * self.mirror_detection_margin * max_fre_m,
        )


def default_point_registration_parameters(
    method: PointRegistrationMethod = PointRegistrationMethod.WEIGHTED_LEAST_SQUARES,
    *,
    min_pairs: int = DEFAULT_MIN_PAIRS,
    max_fre_m: float = DEFAULT_MAX_FRE_M,
    ransac_threshold_m: float = DEFAULT_RANSAC_THRESHOLD_M,
    ransac_iterations: int = DEFAULT_RANSAC_ITERATIONS,
    ransac_seed: int = 0,
    bootstrap_samples: int = 0,
    bootstrap_seed: int = 0,
    additional: Mapping[str, Any] | None = None,
) -> PointRegistrationParameters:
    """Return the documented default settings for ``method``.

    The RANSAC fields are filled for both methods so the same record can be reused when the
    method is switched; the weighted least-squares fit ignores them.
    """
    return PointRegistrationParameters(
        method=method,
        min_pairs=min_pairs,
        max_fre_m=max_fre_m,
        ransac_threshold_m=ransac_threshold_m,
        ransac_iterations=ransac_iterations,
        ransac_seed=ransac_seed,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed if bootstrap_samples > 0 else None,
        additional=dict(additional or {}),
    )


# --------------------------------------------------------------------------------------
# Outcome
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PointRegistrationOutcome:
    """Everything one call of :func:`register_points` produced.

    Attributes
    ----------
    result:
        The storable record: status, residuals, inliers, FRE, diagnostics, bootstrap.
    T_phantom_from_image:
        The estimated transform, mapping the image frame into ``phantom``, in metres. It is
        present and valid for status ``valid``; present but marked ``valid=False`` for
        ``excessive_residual``; ``None`` for every other status.
    pairs:
        The fiducial pairs that were passed in, in the same order.
    elapsed_s:
        Measured duration of the call in seconds.
    """

    result: PointRegistrationResult
    T_phantom_from_image: Transform | None
    pairs: tuple[FiducialPair, ...]
    elapsed_s: float

    @property
    def status(self) -> RegistrationStatus:
        """The registration status."""
        return self.result.status

    @property
    def is_valid(self) -> bool:
        """True when the status is ``valid``."""
        return self.result.status is RegistrationStatus.VALID

    @property
    def fitted_pair_ids(self) -> tuple[str, ...]:
        """Ids of the pairs that took part in the estimate: inliers and rejected outliers."""
        return tuple(pair.id for pair in self.pairs if pair.is_used)

    def error(self) -> CortexNavError | None:
        """Return the structured error for a non-valid status, or ``None`` when valid."""
        if self.is_valid:
            return None
        code = ErrorCode(
            self.result.diagnostics.get("error_code")
            or _ERROR_CODE_OF_STATUS[self.result.status].value
        )
        return CortexNavError(
            code,
            self.result.status_detail,
            f"registration:{self.result.id}",
            details={"status": self.result.status.value},
        )

    def raise_for_status(self) -> None:
        """Raise the structured error of a non-valid status; do nothing when valid."""
        error = self.error()
        if error is not None:
            raise error


# --------------------------------------------------------------------------------------
# Input checks
# --------------------------------------------------------------------------------------


def _check_identifiers(pairs: Sequence[FiducialPair]) -> None:
    for what, ids in (
        ("fiducial pair", [pair.id for pair in pairs]),
        ("image fiducial", [pair.image_point.id for pair in pairs]),
        ("phantom fiducial", [pair.phantom_point.id for pair in pairs]),
    ):
        repeated = duplicates(ids)
        if repeated:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"Duplicate {what} id(s): {', '.join(repeated)}. Each fiducial belongs to "
                "exactly one correspondence.",
                f"fiducial_pair:{repeated[0]}",
                details={"duplicate_ids": repeated, "kind": what},
            )


def _resolve_image_frame(pairs: Sequence[FiducialPair], image_frame: str | None) -> str:
    frame = image_frame
    if frame is None:
        frame = pairs[0].image_point.frame if pairs else FRAME_IMAGE_REFERENCE
    if not is_image_frame(frame):
        raise CortexNavError(
            ErrorCode.FRAME_MISMATCH,
            f"Image fiducials are expressed in an image frame; {frame!r} is not one.",
            "image_frame",
            details={"frame": frame},
        )
    require_frame([pair.image_point for pair in pairs], frame, what="Image fiducials")
    require_frame([pair.phantom_point for pair in pairs], FRAME_PHANTOM, what="Phantom fiducials")
    return frame


def _check_targets(targets: Sequence[Point], image_frame: str) -> None:
    repeated = duplicates([target.id for target in targets])
    if repeated:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"Duplicate target id(s): {', '.join(repeated)}.",
            f"target:{repeated[0]}",
            details={"duplicate_ids": repeated},
        )
    require_frame(targets, image_frame, what="Targets for the bootstrap summary")


# --------------------------------------------------------------------------------------
# The registration
# --------------------------------------------------------------------------------------


@dataclass
class _Draft:
    """Mutable pieces of a result while it is being assembled."""

    status: RegistrationStatus = RegistrationStatus.FAILED_COMPUTATION
    detail: str = ""
    error_code: ErrorCode | None = None
    T_phantom_from_image: Matrix | None = None
    residuals: tuple[FiducialResidual, ...] = ()
    inlier_ids: tuple[str, ...] = ()
    outlier_ids: tuple[str, ...] = ()
    fre_rms_m: float | None = None
    bootstrap: BootstrapSummary | None = None

    def fail(self, status: RegistrationStatus, detail: str, code: ErrorCode | None = None) -> None:
        self.status = status
        self.detail = detail
        self.error_code = code or _ERROR_CODE_OF_STATUS[status]


def register_points(
    pairs: Sequence[FiducialPair],
    parameters: PointRegistrationParameters | None = None,
    *,
    registration_id: str = "point-registration",
    version: int = 1,
    image_frame: str | None = None,
    input_revisions: Mapping[str, int] | None = None,
    targets: Sequence[Point] = (),
    job_id: str | None = None,
    created_utc: str | None = None,
) -> PointRegistrationOutcome:
    """Estimate ``T_phantom_from_image`` from paired fiducials.

    Parameters
    ----------
    pairs:
        Explicit correspondences. Each image point is expressed in the same image frame
        (``image_reference`` or ``image_moving:<volume_id>``) and each phantom point in
        ``phantom``, all in metres. Only pairs whose ``is_used`` is true take part.
    parameters:
        Method, limits, seeds and further settings (see :class:`PointFitSettings`).
        ``None`` means :func:`default_point_registration_parameters`.
    registration_id, version:
        Identity of the stored result. The transform's id is
        ``<registration_id>.T_phantom_from_image`` and it carries the same version.
    image_frame:
        The image frame the pairs must be in. ``None`` takes it from the first pair.
    input_revisions:
        Revision of each input, for the stored record. ``None`` records
        ``fiducial_pair:<id>`` with the revision of every pair.
    targets:
        Points in the image frame for which the bootstrap dispersion is reported when
        ``parameters.bootstrap_samples`` is positive and the fit is valid.
    job_id, created_utc:
        Provenance for the record; ``created_utc`` defaults to the current UTC time.

    Returns
    -------
    PointRegistrationOutcome
        Always with a status and diagnostics. See the module documentation for which
        statuses carry a transform.

    Raises
    ------
    CortexNavError
        ``INVALID_INPUT`` for duplicate identifiers or unknown settings, ``FRAME_MISMATCH``
        for points outside the expected frames, ``NON_FINITE_VALUE`` for NaN or infinity.
    """
    started_ns = monotonic_ns()
    pairs = tuple(pairs)
    params = parameters or default_point_registration_parameters()
    settings = PointFitSettings.from_additional(params.additional)
    criteria = settings.geometry_criteria(params.max_fre_m)
    _check_identifiers(pairs)
    frame = _resolve_image_frame(pairs, image_frame)
    targets = tuple(targets)
    _check_targets(targets, frame)
    all_image_m = positions_m([pair.image_point for pair in pairs], name="image fiducials")
    all_phantom_m = positions_m([pair.phantom_point for pair in pairs], name="phantom fiducials")
    used_index = np.array([index for index, pair in enumerate(pairs) if pair.is_used], dtype=int)
    used = [pairs[index] for index in used_index]
    weights, weight_mode = pair_weights(used, use_covariance=settings.use_covariance)

    diagnostics: dict[str, Any] = {
        "method": params.method.value,
        "settings": asdict(settings),
        "geometry_criteria": criteria.as_dict(),
        "pair_count": len(pairs),
        "included_pair_count": len(used),
        "excluded_pair_ids": [pair.id for pair in pairs if not pair.is_used],
        "weighting": {
            "mode": weight_mode,
            "weights": {pair.id: float(w) for pair, w in zip(used, weights, strict=True)},
        },
    }
    draft = _Draft()
    try:
        _estimate(
            draft,
            diagnostics,
            pairs=pairs,
            used_index=used_index,
            image_m=all_image_m,
            phantom_m=all_phantom_m,
            weights=weights,
            params=params,
            settings=settings,
            criteria=criteria,
        )
        if draft.status is RegistrationStatus.VALID and params.bootstrap_samples > 0:
            _add_bootstrap(
                draft,
                diagnostics,
                pairs,
                weight_of={pair.id: float(w) for pair, w in zip(used, weights, strict=True)},
                targets=targets,
                params=params,
                criteria=criteria,
            )
    except np.linalg.LinAlgError as exc:
        draft.T_phantom_from_image = None
        draft.residuals, draft.inlier_ids, draft.outlier_ids, draft.fre_rms_m = (), (), (), None
        draft.fail(
            RegistrationStatus.FAILED_COMPUTATION,
            f"The singular value decomposition did not converge: {exc}.",
        )

    created = created_utc or utc_now_iso()
    transform_id = f"{registration_id}.T_phantom_from_image"
    T_phantom_from_image: Transform | None = None
    if draft.T_phantom_from_image is not None:
        is_valid = draft.status is RegistrationStatus.VALID
        T_phantom_from_image = Transform.from_array(
            draft.T_phantom_from_image,
            id=transform_id,
            parent_frame=FRAME_PHANTOM,
            child_frame=frame,
            source="fiducial_registration",
            version=version,
            timestamp_utc=created,
            valid=is_valid,
            invalid_reason=None if is_valid else draft.detail,
        )
    elapsed_s = (monotonic_ns() - started_ns) / 1e9
    diagnostics["error_code"] = None if draft.error_code is None else draft.error_code.value
    diagnostics["elapsed_s"] = elapsed_s
    revisions = (
        {f"fiducial_pair:{pair.id}": pair.revision for pair in pairs}
        if input_revisions is None
        else dict(input_revisions)
    )
    result = PointRegistrationResult(
        id=registration_id,
        version=version,
        status=draft.status,
        status_detail=draft.detail,
        image_frame=frame,
        input_revisions=revisions,
        parameters=params,
        T_phantom_from_image_id=None if T_phantom_from_image is None else transform_id,
        residuals=draft.residuals,
        inlier_ids=draft.inlier_ids,
        outlier_ids=draft.outlier_ids,
        fre_rms_m=draft.fre_rms_m,
        diagnostics=json_safe(diagnostics),
        bootstrap=draft.bootstrap,
        job_id=job_id,
        created_utc=created,
    )
    return PointRegistrationOutcome(
        result=result,
        T_phantom_from_image=T_phantom_from_image,
        pairs=pairs,
        elapsed_s=elapsed_s,
    )


def _estimate(
    draft: _Draft,
    diagnostics: dict[str, Any],
    *,
    pairs: Sequence[FiducialPair],
    used_index: NDArray[np.int_],
    image_m: Matrix,
    phantom_m: Matrix,
    weights: Matrix,
    params: PointRegistrationParameters,
    settings: PointFitSettings,
    criteria: GeometryCriteria,
) -> None:
    """Run the checks and the fit, filling ``draft`` and ``diagnostics``."""
    used_image = image_m[used_index]
    used_phantom = phantom_m[used_index]
    used_ids = [pairs[index].id for index in used_index]
    count = len(used_ids)
    if count < params.min_pairs:
        draft.fail(
            RegistrationStatus.INSUFFICIENT_DATA,
            f"{count} fiducial pair(s) are included; at least {params.min_pairs} are needed.",
        )
        return

    conditioning = {
        "image": point_set_conditioning(used_image),
        "phantom": point_set_conditioning(used_phantom),
    }
    diagnostics["geometry"] = {name: value.as_dict() for name, value in conditioning.items()}
    for name, value in conditioning.items():
        if value.rms_spread_m <= 0.0:
            draft.fail(
                RegistrationStatus.DEGENERATE_GEOMETRY,
                f"The {name} fiducials all lie at one position.",
            )
            return

    scale = scale_diagnosis(
        conditioning["image"].rms_spread_m, conditioning["phantom"].rms_spread_m
    )
    diagnostics["scale"] = scale
    if scale["unit_error_suspected"]:
        _fit_all(draft, diagnostics, pairs, used_index, image_m, phantom_m, weights)
        assert draft.fre_rms_m is not None
        draft.fail(
            RegistrationStatus.EXCESSIVE_RESIDUAL,
            f"The fiducial registration error is {format_mm(draft.fre_rms_m)} and the residual "
            f"pattern looks like a unit error. {unit_error_sentence(scale)}",
            ErrorCode.UNIT_MISMATCH,
        )
        return

    used_pairs = [pairs[index] for index in used_index]
    if _has_duplicate_points(draft, diagnostics, used_pairs, conditioning, settings):
        return
    for name, value in conditioning.items():
        problem = criteria.problem(value, what=f"{name} fiducials")
        if problem is not None:
            diagnostics["geometry"]["problem"] = problem[0]
            draft.fail(RegistrationStatus.DEGENERATE_GEOMETRY, problem[1])
            return

    fit_mask: NDArray[np.bool_] | None = np.ones(count, dtype=bool)
    if params.method is PointRegistrationMethod.RANSAC_WEIGHTED_REFINEMENT:
        fit_mask = _consensus_mask(
            draft,
            diagnostics,
            used_image,
            used_phantom,
            weights,
            used_ids,
            params=params,
            settings=settings,
            criteria=criteria,
        )
    if fit_mask is None:
        return

    _fit_all(draft, diagnostics, pairs, used_index, image_m, phantom_m, weights, fit_mask=fit_mask)
    assert draft.fre_rms_m is not None
    assert draft.T_phantom_from_image is not None
    used_residual_m = np.linalg.norm(
        residual_vectors(draft.T_phantom_from_image, used_image, used_phantom), axis=1
    )
    swaps = suspected_swaps(
        used_image,
        used_phantom,
        weights,
        used_ids,
        fit_mask,
        used_residual_m,
        settings.swap_fre_ratio,
    )
    handedness = handedness_check(
        used_image[fit_mask], used_phantom[fit_mask], weights[fit_mask], draft.fre_rms_m
    )
    diagnostics["suspected_swaps"] = swaps
    diagnostics["handedness"] = handedness
    hints = _hints(swaps, handedness, scale)
    if draft.fre_rms_m > params.max_fre_m:
        draft.fail(
            RegistrationStatus.EXCESSIVE_RESIDUAL,
            " ".join(
                [
                    f"The fiducial registration error is {format_mm(draft.fre_rms_m)}; the "
                    f"limit is {format_mm(params.max_fre_m)}.",
                    *hints,
                ]
            ),
        )
        return
    draft.status = RegistrationStatus.VALID
    draft.error_code = None
    draft.detail = " ".join(hints)


def _has_duplicate_points(
    draft: _Draft,
    diagnostics: dict[str, Any],
    used_pairs: Sequence[FiducialPair],
    conditioning: Mapping[str, PointSetConditioning],
    settings: PointFitSettings,
) -> bool:
    """Fail the draft when two fiducials of one set are closer than the minimum separation."""
    for name, value in conditioning.items():
        separation = value.min_separation_m
        if (
            separation is None
            or value.closest_pair is None
            or separation >= settings.min_point_separation_m
        ):
            continue
        close_pairs = [used_pairs[index] for index in value.closest_pair]
        points = [
            pair.image_point if name == "image" else pair.phantom_point for pair in close_pairs
        ]
        diagnostics["duplicate_points"] = {
            "set": name,
            "point_ids": [point.id for point in points],
            "pair_ids": [pair.id for pair in close_pairs],
            "separation_m": separation,
        }
        draft.fail(
            RegistrationStatus.DEGENERATE_GEOMETRY,
            f"The {name} fiducials {points[0].id!r} and {points[1].id!r} are "
            f"{format_mm(separation)} apart, closer than the "
            f"{format_mm(settings.min_point_separation_m)} separation that makes two "
            "fiducials distinct. Remove or exclude one of them, or correct its position.",
        )
        return True
    return False


def _consensus_mask(
    draft: _Draft,
    diagnostics: dict[str, Any],
    used_image: Matrix,
    used_phantom: Matrix,
    weights: Matrix,
    used_ids: Sequence[str],
    *,
    params: PointRegistrationParameters,
    settings: PointFitSettings,
    criteria: GeometryCriteria,
) -> NDArray[np.bool_] | None:
    """Run the robust search; return the inlier mask, or ``None`` after failing the draft."""
    count = len(used_ids)
    if settings.ransac_sample_size > count:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"ransac_sample_size is {settings.ransac_sample_size} but only {count} pairs "
            "are included.",
            "parameters.additional.ransac_sample_size",
        )
    assert params.ransac_threshold_m is not None
    assert params.ransac_iterations is not None
    assert params.ransac_seed is not None
    robust = ransac_consensus(
        used_image,
        used_phantom,
        weights,
        used_ids,
        threshold_m=params.ransac_threshold_m,
        iterations=params.ransac_iterations,
        seed=params.ransac_seed,
        sample_size=settings.ransac_sample_size,
        refinement_rounds=settings.ransac_refinement_rounds,
        criteria=criteria,
    )
    diagnostics["ransac"] = robust.diagnostics
    if robust.inlier_mask is None:
        draft.fail(
            RegistrationStatus.DEGENERATE_GEOMETRY,
            "Every random sample of fiducials was collinear, so no hypothesis could be formed.",
        )
        return None
    consensus = int(robust.inlier_mask.sum())
    if consensus < max(params.min_pairs, 3):
        draft.fail(
            RegistrationStatus.INSUFFICIENT_DATA,
            f"Only {consensus} of the {count} included pairs agree with one rigid "
            f"transform within {format_mm(params.ransac_threshold_m)}; at least "
            f"{params.min_pairs} are needed.",
        )
        return None
    for points, what in (
        (used_image[robust.inlier_mask], "inlier image fiducials"),
        (used_phantom[robust.inlier_mask], "inlier phantom fiducials"),
    ):
        inlier_conditioning = point_set_conditioning(points)
        problem = criteria.problem(inlier_conditioning, what=what)
        if problem is not None:
            diagnostics["geometry"]["problem"] = problem[0]
            diagnostics["geometry"]["inliers"] = inlier_conditioning.as_dict()
            draft.fail(RegistrationStatus.DEGENERATE_GEOMETRY, problem[1])
            return None
    return robust.inlier_mask


def _hints(
    swaps: Sequence[Mapping[str, Any]],
    handedness: Mapping[str, Any],
    scale: Mapping[str, Any],
) -> list[str]:
    """Sentences that point at the likely cause of a poor fit. Nothing is corrected."""
    hints: list[str] = []
    if handedness["reflection_suspected"]:
        hints.append(
            "A mirror image of the image fiducials would fit with an error of "
            f"{format_mm(handedness['fre_if_mirrored_m'])}: check for a left/right or LPS/RAS "
            "mistake. A reflection is never returned."
        )
    for swap in swaps[:3]:
        first, second = swap["pair_ids"]
        hints.append(
            f"Pairs {first!r} and {second!r} look swapped: exchanging their phantom points "
            f"would lower the error from {format_mm(swap['fre_as_given_m'])} to "
            f"{format_mm(swap['fre_if_swapped_m'])}. Nothing was changed."
        )
    if scale["verdict"] == "size_mismatch":
        hints.append(
            f"The phantom fiducials span {scale['spread_ratio_phantom_over_image']:.3g} times "
            "the image fiducials, which no rigid transform explains; scale is never estimated."
        )
    return hints


def _fit_all(
    draft: _Draft,
    diagnostics: dict[str, Any],
    pairs: Sequence[FiducialPair],
    used_index: NDArray[np.int_],
    image_m: Matrix,
    phantom_m: Matrix,
    weights: Matrix,
    *,
    fit_mask: NDArray[np.bool_] | None = None,
) -> None:
    """Fit the pairs selected by ``fit_mask`` and record residuals for every pair."""
    mask = np.ones(len(used_index), dtype=bool) if fit_mask is None else fit_mask
    fit_index = used_index[mask]
    T_phantom_from_image, corrected, singular, scale_estimate = kabsch(
        image_m[fit_index], phantom_m[fit_index], weights[mask]
    )
    vectors = residual_vectors(T_phantom_from_image, image_m, phantom_m)
    lengths = np.linalg.norm(vectors, axis=1)
    fitted = set(int(index) for index in fit_index)
    draft.T_phantom_from_image = T_phantom_from_image
    draft.residuals = tuple(
        FiducialResidual(
            pair_id=pair.id,
            residual_vector_m=tuple(float(value) for value in vectors[index]),
            residual_m=float(lengths[index]),
            used_in_fit=index in fitted,
            inlier=index in fitted,
        )
        for index, pair in enumerate(pairs)
    )
    draft.inlier_ids = tuple(pairs[index].id for index in fit_index)
    draft.outlier_ids = tuple(pairs[index].id for index in used_index[~mask])
    fit_vectors = vectors[fit_index]
    draft.fre_rms_m = rms_length(fit_vectors)
    fit_weights = weights[mask]
    worst = int(fit_index[int(np.argmax(lengths[fit_index]))])
    diagnostics["fit"] = {
        "pairs_used": len(fit_index),
        "fre_rms_m": draft.fre_rms_m,
        "fre_weighted_rms_m": float(
            np.sqrt((fit_weights * (fit_vectors**2).sum(axis=1)).sum() / fit_weights.sum())
        ),
        "max_residual_m": float(lengths[worst]),
        "max_residual_pair_id": pairs[worst].id,
        "reflection_corrected": corrected,
        "cross_covariance_singular_values_m2": singular.tolist(),
        "similarity_scale_estimate_not_applied": scale_estimate,
        "rotation_angle_rad": rotation_angle_rad(T_phantom_from_image[:3, :3]),
        "translation_norm_m": float(np.linalg.norm(T_phantom_from_image[:3, 3])),
    }


def _add_bootstrap(
    draft: _Draft,
    diagnostics: dict[str, Any],
    pairs: Sequence[FiducialPair],
    *,
    weight_of: Mapping[str, float],
    targets: Sequence[Point],
    params: PointRegistrationParameters,
    criteria: GeometryCriteria,
) -> None:
    """Attach the bootstrap dispersion of the targets to a valid result."""
    if not targets:
        diagnostics["bootstrap"] = {"skipped": "no targets were supplied"}
        return
    assert params.bootstrap_seed is not None
    inliers = set(draft.inlier_ids)
    fitted = [pair for pair in pairs if pair.id in inliers]
    try:
        draft.bootstrap = bootstrap_target_dispersion(
            fitted,
            targets,
            samples=params.bootstrap_samples,
            seed=params.bootstrap_seed,
            weights=[weight_of[pair.id] for pair in fitted],
            criteria=criteria,
        )
    except CortexNavError as exc:
        diagnostics["bootstrap"] = {"skipped": exc.message}
        return
    diagnostics["bootstrap"] = {
        "pairs_resampled": len(fitted),
        "samples_requested": draft.bootstrap.samples_requested,
        "samples_used": draft.bootstrap.samples_used,
        "samples_skipped_degenerate": (
            draft.bootstrap.samples_requested - draft.bootstrap.samples_used
        ),
        "note": "model-dependent dispersion, not a validated confidence interval",
    }
