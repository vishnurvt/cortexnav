"""Request and response bodies of the imaging, registration and report routes.

Every length is in metres and every position is expressed in the frame named beside it.
Stored objects are returned as the domain models of :mod:`mri_robot_core.models`; the
classes here are the request bodies and the envelopes around those models.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, JsonValue

from mri_robot_core.image_io import DicomSeriesInfo
from mri_robot_core.models import (
    AffineSelection,
    ArtifactRef,
    DataOrigin,
    Identifier,
    ImageRegistrationResult,
    Label,
    PointRegistrationMethod,
    PointRegistrationResult,
    RegistrationStatus,
    SpatialUnit,
    Transform,
    Volume,
)
from mri_robot_core.project import Invalidation, ReportRecord
from mri_robot_core.registration import (
    DEFAULT_LOCALIZER_RADIUS_M,
    DEFAULT_MAX_FRE_M,
    DEFAULT_MIN_PAIRS,
    DEFAULT_RANSAC_ITERATIONS,
    DEFAULT_RANSAC_THRESHOLD_M,
    FiducialLocalization,
    TargetRegistrationError,
)
from mri_robot_service.job_models import VolumeRole
from mri_robot_service.schemas import ApiModel, FrameName, PositionM, Real

__all__ = [
    "ArtifactLink",
    "DicomSeriesList",
    "ErrorSummary",
    "FiducialLocalizationView",
    "FiducialLocalize",
    "ImageRegistrationRequest",
    "ImageRegistrationRow",
    "ImageRegistrationView",
    "JobLog",
    "PhantomDesignPoint",
    "PhantomDesignView",
    "PointRegistrationRequest",
    "PointRegistrationRow",
    "PointRegistrationView",
    "RegistrationList",
    "ReportList",
    "ReportRequest",
    "ReportView",
    "VolumeImport",
    "VolumeList",
    "VolumeView",
]

Matrix4 = Annotated[
    tuple[
        tuple[Real, Real, Real, Real],
        tuple[Real, Real, Real, Real],
        tuple[Real, Real, Real, Real],
        tuple[Real, Real, Real, Real],
    ],
    Field(description="4x4 homogeneous matrix for column vectors; translation in metres."),
]


class ArtifactLink(ApiModel):
    """One file of a stored object: where it is on this machine and what it holds."""

    role: str = Field(description="What the file is within its object.", examples=["nifti"])
    artifact: ArtifactRef
    path: str = Field(description="Absolute path of the file on this machine.")
    available: bool = Field(
        description="False when the last integrity check found the file missing or damaged."
    )


# --------------------------------------------------------------------------------------
# Volumes
# --------------------------------------------------------------------------------------


class VolumeImport(ApiModel):
    """Import a NIfTI file or a DICOM series folder as a volume of the project."""

    path: str = Field(
        description="Absolute path of a `.nii` or `.nii.gz` file, or of a folder holding a "
        "DICOM series. It must lie under a configured data root.",
        examples=["/data/phantom/observation/images/phantom_t1.nii.gz"],
    )
    role: VolumeRole = Field(
        description="`fixed`: the reference image, whose frame is `image_reference`; a "
        "project has one. `moving`: an additional sequence, whose frame is "
        "`image_moving:<volume_id>`."
    )
    volume_id: Identifier | None = Field(
        default=None,
        description="Identifier to use. Leave out to have one assigned.",
        examples=["vol_t1"],
    )
    label: Label | None = Field(
        default=None, description="Display name. Defaults to the file or folder name."
    )
    data_origin: DataOrigin | None = Field(
        default=None,
        description="The origin the client believes the data has. The service establishes "
        "the origin itself from the manifest beside the data; a declaration that the "
        "evidence does not support fails the import. Leave out to accept what is "
        "established.",
    )
    affine_selection: AffineSelection = Field(
        default=AffineSelection.AUTOMATIC,
        description="Which NIfTI affine to use. `automatic` is refused with "
        "`AMBIGUOUS_AFFINE` when the qform and the sform disagree; then name one.",
    )
    unit_override: SpatialUnit | None = Field(
        default=None,
        description="The spatial unit to assume for a NIfTI file whose header does not "
        "declare one (`UNKNOWN_SPATIAL_UNITS`). Not accepted for DICOM.",
    )
    settings: dict[str, JsonValue] = Field(
        default_factory=dict,
        description="Numeric importer settings that differ from the defaults listed by "
        "`GET /capabilities`.",
    )
    series_key: str | None = Field(
        default=None,
        description="Which DICOM series of the folder to import, from "
        "`GET /projects/{id}/volumes/series`. Needed when the folder holds more than one.",
        examples=["8c574f6c89cf2640"],
    )
    expected_revision: int = Field(
        default=0,
        ge=0,
        description="0 to create the volume; the current revision of `volume_id` to replace "
        "it. Replacing a volume marks the results computed from it invalid.",
    )


class VolumeView(ApiModel):
    """A stored volume: its record, its state and its files."""

    volume: Volume
    role: VolumeRole
    spacing_m: tuple[float, float, float] = Field(
        description="Voxel spacing along i, j and k, in metres."
    )
    valid: bool = Field(description="False when the volume is marked invalid.")
    available: bool = Field(description="False when the voxel file is missing or damaged.")
    artifacts: dict[str, ArtifactLink] = Field(
        description="`voxels`: the canonical array (`.npy`, indexed `[i, j, k]`). `nifti`: "
        "the same volume as NIfTI-1 (`.nii.gz`) with its geometry in RAS millimetres, for "
        "3D Slicer."
    )
    nifti_path: str | None = Field(
        description="Absolute path of the NIfTI file to load in a viewer; `null` when the "
        "volume has none."
    )
    import_job_id: str | None = Field(description="The job that imported this revision.")


class VolumeList(ApiModel):
    """Every volume of a project."""

    collection_revision: int = Field(ge=0)
    volumes: list[VolumeView]


class DicomSeriesList(ApiModel):
    """The DICOM image series found under a folder, described by technical attributes only."""

    path: str = Field(description="The resolved folder that was searched, recursively.")
    series: list[DicomSeriesInfo]


# --------------------------------------------------------------------------------------
# Fiducial localisation
# --------------------------------------------------------------------------------------


class FiducialLocalize(ApiModel):
    """Refine an approximate click on a marker to the marker's centre."""

    volume_id: Identifier = Field(description="The volume the click was made in.")
    position_m: PositionM
    frame: FrameName | None = Field(
        default=None,
        description="Frame of `position_m`. Defaults to the volume's frame; when given it "
        "must be that frame.",
    )
    id: Identifier = Field(default="click", description="Identifier given to the refined point.")
    label: Label = Field(default="Click")
    radius_m: float = Field(
        default=DEFAULT_LOCALIZER_RADIUS_M,
        gt=0,
        allow_inf_nan=False,
        description="Search radius in metres. The marker and the click error must fit in it.",
    )
    polarity: Literal["bright", "dark"] = Field(
        default="bright", description="Whether the marker is brighter or darker than around it."
    )


class FiducialLocalizationView(ApiModel):
    """A refined marker position and the measurements that support it."""

    localization: FiducialLocalization
    volume_id: Identifier
    volume_revision: int = Field(ge=1)
    elapsed_s: float = Field(ge=0, description="Time the refinement took, in seconds.")


# --------------------------------------------------------------------------------------
# The phantom design
# --------------------------------------------------------------------------------------


class PhantomDesignPoint(ApiModel):
    """A point of the phantom design, in the `phantom` frame."""

    id: Identifier
    label: str
    position_m: tuple[float, float, float] = Field(description="Position in metres in `phantom`.")


class PhantomDesignView(ApiModel):
    """The phantom design registrations are made against.

    A fiducial pair names one of `fiducials` in `phantom_fiducial_id`. `targets` are the
    design's evaluation targets: an evaluation target of the project with the same id is
    compared with it to measure independent error.
    """

    id: str
    revision: int
    sha256: str = Field(description="SHA-256 of the design manifest file.")
    frame: str = Field(examples=["phantom"])
    description: str
    fiducials: list[PhantomDesignPoint]
    targets: list[PhantomDesignPoint]


# --------------------------------------------------------------------------------------
# Registrations
# --------------------------------------------------------------------------------------


class PointRegistrationRequest(ApiModel):
    """Register the project's fiducial pairs of one image frame to the phantom."""

    registration_id: Identifier | None = Field(
        default=None,
        description="Identifier of the registration. Leave out to create a new one. Naming "
        "an existing registration stores a new version of it.",
    )
    image_frame: FrameName | None = Field(
        default=None,
        description="The image frame whose pairs are registered. May be left out when all "
        "pairs of the project share one frame.",
    )
    method: PointRegistrationMethod = PointRegistrationMethod.WEIGHTED_LEAST_SQUARES
    min_pairs: int = Field(default=DEFAULT_MIN_PAIRS, ge=3)
    max_fre_m: float = Field(
        default=DEFAULT_MAX_FRE_M,
        gt=0,
        allow_inf_nan=False,
        description="RMS fiducial registration error, in metres, above which the status is "
        "`excessive_residual`.",
    )
    ransac_threshold_m: float = Field(default=DEFAULT_RANSAC_THRESHOLD_M, gt=0, allow_inf_nan=False)
    ransac_iterations: int = Field(default=DEFAULT_RANSAC_ITERATIONS, ge=1, le=1_000_000)
    ransac_seed: int = Field(default=0, ge=0)
    bootstrap_samples: int = Field(
        default=0,
        ge=0,
        le=100_000,
        description="Resamples for the bootstrap dispersion of the project's targets in this "
        "frame; 0 turns it off.",
    )
    bootstrap_seed: int = Field(default=0, ge=0)
    additional: dict[str, JsonValue] = Field(
        default_factory=dict,
        description="Further method settings (conditioning thresholds and the like); an "
        "unknown key is refused.",
    )
    evaluate_targets: bool = Field(
        default=True,
        description="Also measure independent error at the project's evaluation targets "
        "whose id names a target of the phantom design.",
    )
    expected_fiducials_revision: int | None = Field(
        default=None,
        ge=0,
        description="The revision of the fiducial collection the request was made against. "
        "Leave out to use the current one.",
    )


class ImageRegistrationRequest(ApiModel):
    """Rigidly register a moving volume onto the project's fixed volume.

    The result holds both directions under explicit names:
    `T_image_moving_from_image_reference` (maps fixed-image points into the moving image; the
    resampling transform) and `T_image_reference_from_image_moving` (maps annotations made
    in the moving image into fixed-image coordinates).
    """

    registration_id: Identifier | None = Field(
        default=None,
        description="Identifier of the registration. Leave out to create a new one. Naming "
        "an existing registration stores a new version of it.",
    )
    moving_volume_id: Identifier = Field(description="The volume to align.")
    fixed_volume_id: Identifier | None = Field(
        default=None,
        description="The reference volume. Defaults to the project's fixed volume; when "
        "given it must be that volume.",
    )
    shrink_factors: list[Annotated[int, Field(ge=1)]] | None = Field(
        default=None, description="One per resolution level, coarsest first. Default 4, 2, 1."
    )
    smoothing_sigmas_m: list[Annotated[float, Field(ge=0, allow_inf_nan=False)]] | None = Field(
        default=None,
        description="Smoothing per level, in metres. Default 0.004, 0.002, 0.",
    )
    sampling_fraction: float | None = Field(default=None, gt=0, le=1)
    seed: int | None = Field(default=None, ge=0)
    max_iterations: int | None = Field(default=None, ge=1, description="Per resolution level.")
    interpolator: Literal["linear", "bspline"] | None = None
    additional: dict[str, JsonValue] = Field(
        default_factory=dict,
        description="Further optimiser and quality-check settings; an unknown key is refused.",
    )
    initial_T_image_moving_from_image_reference: Matrix4 | None = Field(
        default=None,
        description="Optional starting transform, in the resampling direction: it maps "
        "`image_reference` points into `image_moving:<moving_volume_id>`, in RAS metres.",
    )
    overlay_tiles: int = Field(
        default=6, ge=1, le=64, description="Checkerboard tiles along the longest grid axis."
    )
    expected_fixed_revision: int | None = Field(default=None, ge=1)
    expected_moving_revision: int | None = Field(default=None, ge=1)


class ErrorSummary(ApiModel):
    """Error at independent points, in metres. This is target registration error, not FRE."""

    count: int = Field(ge=0, description="Number of independent points.")
    rms_m: float
    median_m: float
    p95_m: float
    max_m: float


class PointRegistrationRow(ApiModel):
    """One point registration in a comparison: its settings and its metrics."""

    id: Identifier
    version: int
    status: RegistrationStatus
    usable: bool = Field(
        description="True only when the status is `valid` and no input has changed since."
    )
    stale: bool = Field(description="True when an input changed after it was computed.")
    error_code: str | None = Field(
        description="The error code the status stands for, such as "
        "`REGISTRATION_QUALITY_FAILED` or `FIELD_OF_VIEW_TRUNCATED`; `null` for status "
        "`valid`."
    )
    image_frame: str
    method: PointRegistrationMethod
    fitted_pair_count: int = Field(ge=0, description="Pairs that took part in the estimate.")
    inlier_count: int = Field(ge=0)
    outlier_count: int = Field(ge=0)
    fre_rms_m: float | None = Field(
        description="RMS fiducial registration error over the fitted pairs, in metres. It is "
        "not an error at a target."
    )
    independent_error: ErrorSummary | None = Field(
        description="Error at points that took no part in the fit; `null` when the project "
        "holds none or there is no transform."
    )
    bootstrap_max_p95_radius_m: float | None = Field(
        description="Largest 95th-percentile bootstrap radius over the targets, in metres; a "
        "model-dependent dispersion, not a confidence interval."
    )
    elapsed_s: float | None = Field(description="Measured duration of the fit, in seconds.")
    created_utc: str
    job_id: str | None


class ImageRegistrationRow(ApiModel):
    """One image registration in a comparison: its settings and its diagnostics."""

    id: Identifier
    version: int
    status: RegistrationStatus
    usable: bool = Field(
        description="True only when the status is `valid` and no input has changed since."
    )
    stale: bool = Field(description="True when an input changed after it was computed.")
    error_code: str | None = Field(
        description="The error code the status stands for, such as "
        "`REGISTRATION_QUALITY_FAILED` or `FIELD_OF_VIEW_TRUNCATED`; `null` for status "
        "`valid`."
    )
    fixed_volume_id: Identifier
    moving_volume_id: Identifier
    iterations: int = Field(ge=0)
    final_metric: float | None
    stop_reason: str
    quality_flags: list[str] = Field(description="The quality checks that fired.")
    elapsed_s: float | None = Field(
        description="Measured duration of the registration, in seconds."
    )
    created_utc: str
    job_id: str | None


class RegistrationList(ApiModel):
    """Every stored registration of a project, for comparison side by side."""

    point_registrations: list[PointRegistrationRow]
    image_registrations: list[ImageRegistrationRow]


class PointRegistrationView(ApiModel):
    """A stored point registration with its transform, measurements and files."""

    registration: PointRegistrationResult
    usable: bool = Field(
        description="True only when the status is `valid` and no input has changed since."
    )
    stale: bool
    error_code: str | None = Field(
        description="The error code the status stands for, such as "
        "`REGISTRATION_QUALITY_FAILED` or `FIELD_OF_VIEW_TRUNCATED`; `null` for status "
        "`valid`."
    )
    invalidation: Invalidation | None = Field(
        description="Why the registration is stale; `null` when it is not."
    )
    T_phantom_from_image: Transform | None = Field(
        description="Maps the image frame into `phantom`. Present for `valid`; present but "
        "marked `valid=false` for `excessive_residual`; `null` otherwise."
    )
    independent_error: TargetRegistrationError | None
    independent_error_absent_reason: str | None
    evaluation_pair_ids: list[str] = Field(
        description="Pairs held out of the fit and used to measure independent error."
    )
    evaluation_target_ids: list[str] = Field(
        description="Evaluation targets compared with the phantom design."
    )
    phantom_design: dict[str, JsonValue] | None = Field(
        description="Id, revision and file hash of the phantom design that was used."
    )
    elapsed_s: float | None
    artifacts: dict[str, ArtifactLink]


class ImageRegistrationView(ApiModel):
    """A stored image registration with both transforms and its files."""

    registration: ImageRegistrationResult
    usable: bool = Field(
        description="True only when the status is `valid` and no input has changed since."
    )
    stale: bool
    error_code: str | None = Field(
        description="The error code the status stands for, such as "
        "`REGISTRATION_QUALITY_FAILED` or `FIELD_OF_VIEW_TRUNCATED`; `null` for status "
        "`valid`."
    )
    invalidation: Invalidation | None
    T_image_moving_from_image_reference: Transform | None = Field(
        description="Maps `image_reference` points into the moving image: the transform used "
        "to resample the moving volume onto the fixed grid."
    )
    T_image_reference_from_image_moving: Transform | None = Field(
        description="Maps points of the moving image into `image_reference`."
    )
    elapsed_s: float | None
    artifacts: dict[str, ArtifactLink] = Field(
        description="`resampled_volume`, `checkerboard_before`, `checkerboard_after`, "
        "`difference_before`, `difference_after`: NIfTI volumes on the fixed grid. "
        "`transform_file`: ITK transform file, fixed to moving, LPS millimetres. "
        "`processing_configuration`: JSON. `overlay_preview`: PNG."
    )


# --------------------------------------------------------------------------------------
# Reports and job logs
# --------------------------------------------------------------------------------------


class ReportRequest(ApiModel):
    """Render a report of the project's stored results."""

    report_id: Identifier | None = Field(
        default=None,
        description="Identifier of the report. Leave out to create a new one. Naming an "
        "existing report stores a new revision of it.",
    )


class ReportView(ApiModel):
    """A stored report with its files."""

    report: ReportRecord
    current: bool = Field(
        description="False when an input of the report has changed since it was rendered. "
        "The report then still describes the revisions it names."
    )
    changed_inputs: list[str] = Field(
        description="Keys of the inputs that have changed since the report was rendered."
    )
    artifacts: dict[str, ArtifactLink]


class ReportList(ApiModel):
    """Every stored report of a project, newest first."""

    reports: list[ReportView]


class JobLog(ApiModel):
    """The end of a job's log: what its worker process wrote to standard output and error."""

    job_id: Identifier
    path: str = Field(description="Absolute path of the log file on this machine.")
    exists: bool = Field(description="False when the job has not started a worker yet.")
    size_bytes: int = Field(ge=0)
    truncated: bool = Field(description="True when the file holds more than is returned.")
    lines: list[str] = Field(description="The last lines of the log, oldest first.")
