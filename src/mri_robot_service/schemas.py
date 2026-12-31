"""Request and response bodies of the API.

Every length is in metres and every position is expressed in the frame named beside it.
Stored objects are returned as the domain models of :mod:`mri_robot_core.models`; the
classes here are the request bodies and the envelopes around those models.

Request bodies accept JSON integers where a real number is expected (``0`` for ``0.0``);
the domain models themselves are strict.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from mri_robot_core.models import (
    ArtifactRef,
    FiducialPair,
    Identifier,
    Job,
    JobKind,
    JobState,
    Label,
    Target,
    TargetRole,
)
from mri_robot_core.project import (
    IntegrityReport,
    Invalidation,
    ProjectManifest,
    VerifyMode,
)

__all__ = [
    "ArtifactList",
    "ArtifactView",
    "Capabilities",
    "ClockStatus",
    "DatabaseStatus",
    "FiducialPairInput",
    "FiducialPointInput",
    "FiducialSet",
    "FiducialsReplace",
    "Health",
    "ImagingCapabilities",
    "JobEngineStatus",
    "JobKindCapability",
    "JobList",
    "JobRerun",
    "JobTransitionView",
    "JobTransitions",
    "ProjectCreate",
    "ProjectDetail",
    "ProjectList",
    "ProjectOpen",
    "ProjectStatus",
    "ProjectSummary",
    "RegistrationCapabilities",
    "ReportCapabilities",
    "RobotBackendIdentity",
    "RobotCapabilities",
    "RobotStatus",
    "TargetCreate",
    "TargetDeleted",
    "TargetEnvelope",
    "TargetList",
    "TargetUpdate",
]

Real = Annotated[float, Field(allow_inf_nan=False)]
PositionM = Annotated[
    tuple[Real, Real, Real],
    Field(
        description="Position (x, y, z) in metres, expressed in `frame`.",
        examples=[[0.0125, -0.0310, 0.0480]],
    ),
]
CovarianceM2 = Annotated[
    tuple[tuple[Real, Real, Real], tuple[Real, Real, Real], tuple[Real, Real, Real]],
    Field(description="3x3 measurement covariance in square metres, in the axes of `frame`."),
]
FrameName = Annotated[
    str,
    Field(
        description="Physical frame the position is expressed in: `image_reference`, "
        "`image_moving:<volume_id>` or, for a phantom landmark, `phantom`.",
        examples=["image_reference"],
    ),
]


class ApiModel(BaseModel):
    """Base of the API bodies: unknown fields are refused."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------------------
# Health and capabilities
# --------------------------------------------------------------------------------------


class DatabaseStatus(ApiModel):
    """Whether the state database answers."""

    ok: bool
    journal: str = Field(description="SQLite journal mode in use.", examples=["wal"])


class JobEngineStatus(ApiModel):
    """Load of the job engine."""

    running: int = Field(ge=0, description="Jobs with a live worker process.")
    queued: int = Field(ge=0, description="Jobs waiting for a free worker.")
    max_workers: int = Field(ge=1, description="Most jobs that run at the same time.")


class RobotBackendIdentity(ApiModel):
    """The hardware the robot stack runs on, as the robot bridge reports it."""

    hardware_plugin: str | None = Field(
        description="The ros2_control hardware plugin that is loaded; `null` when unknown.",
        examples=["mock_components/GenericSystem"],
    )
    expected_hardware_plugin: str = Field(examples=["mock_components/GenericSystem"])
    verified: bool = Field(
        description="True when the bridge has verified that only the expected plugin is loaded."
    )
    violation: bool = Field(description="True once any other plugin was seen.")
    simulation: str = Field(
        description="What kind of robot this is, in the bridge's words.",
        examples=["kinematic simulation on ros2_control mock hardware"],
    )
    detail: str = Field(description="How the bridge reached its verdict.")


class RobotStatus(ApiModel):
    """What the robot bridge answered to a health request just now. It never affects `status`."""

    bridge_url: str = Field(description="Loopback URL the robot bridge is expected at.")
    bridge_reachable: bool = Field(
        description="True when the bridge answered its health request within the probe time."
    )
    probe_s: float = Field(ge=0, description="Time the health request took, in seconds.")
    ready: bool | None = Field(
        description="Whether the robot stack reports ready. `null` when the bridge did not "
        "answer; a reachable bridge is not necessarily a ready robot."
    )
    not_ready_reasons: list[str] = Field(
        description="What the bridge says is missing while `ready` is false."
    )
    backend: RobotBackendIdentity | None = Field(
        description="Identity of the hardware backend; `null` when the bridge did not answer."
    )
    problem: str | None = Field(
        description="Why the bridge could not be asked; `null` when it answered."
    )


class RobotCapabilities(ApiModel):
    """What the robot stack behind the bridge is and can plan with."""

    bridge_api_version: str = Field(examples=["v1"])
    backend: RobotBackendIdentity
    ros_distro: str = Field(examples=["humble"])
    planner_ids: list[str] = Field(description="Planner configurations a plan may name.")


class Health(ApiModel):
    """Liveness of the service process and the state of what it depends on.

    `status` is `ok` when the process can serve requests and its database answers, and
    `degraded` when the database does not. The robot never changes it.
    """

    status: str = Field(examples=["ok"], pattern="^(ok|degraded)$")
    service: str = Field(examples=["cortexnav"])
    version: str = Field(examples=["0.1.0"])
    pid: int
    started_utc: str
    uptime_s: float = Field(ge=0, description="Seconds since the service started.")
    database: DatabaseStatus
    jobs: JobEngineStatus
    event_stream_clients: int = Field(ge=0)
    robot: RobotStatus


class ClockStatus(ApiModel):
    """The monotonic clock behind ages and timeouts, and the kernel's rate adjustment.

    The numeric fields are `null` on a platform that does not report them.
    """

    source: str = Field(examples=["CLOCK_MONOTONIC_RAW"])
    tick_us: int | None = Field(description="Kernel tick length in microseconds.")
    tick_offset_ppm: float | None
    frequency_ppm: float | None
    disciplined_rate_error_ppm: float | None = Field(
        description="Rate of the disciplined monotonic clock relative to the raw one, in "
        "parts per million."
    )
    nominal: bool | None = Field(
        description="True when the rate error is within ordinary time synchronisation."
    )


class JobKindCapability(ApiModel):
    """One job kind and whether this service queues jobs of it."""

    kind: JobKind
    available: bool = Field(
        description="True when this service can queue a job of the kind. False with a `note` "
        "means that the work is offered in another way."
    )
    note: str = Field(
        default="",
        description="How the work is done when it is not done by a job; empty otherwise.",
    )


class ImagingCapabilities(ApiModel):
    """What the volume import reads, how its choices can be overridden and what it stores."""

    formats: dict[str, str] = Field(
        description="Each importable format and what to name in the import request."
    )
    affine_selections: list[str] = Field(description="Values of `affine_selection`.")
    unit_overrides: list[str] = Field(description="Values of `unit_override` (NIfTI only).")
    nifti_setting_defaults: dict[str, float] = Field(
        description="Numeric settings of the NIfTI importer and their defaults; lengths in metres."
    )
    dicom_setting_defaults: dict[str, float] = Field(
        description="Numeric settings of the DICOM importer and their defaults; lengths in metres."
    )
    dicom_sop_classes: dict[str, str] = Field(
        description="SOP class UIDs of the DICOM objects that are imported, with their names."
    )
    dicom_transfer_syntaxes: dict[str, str] = Field(
        description="Transfer syntax UIDs whose pixels are decoded, with their names."
    )
    voxel_types: list[str] = Field(description="Voxel types a stored volume may have.")
    data_origins: list[str] = Field(
        description="The origins a volume can be recorded with. The service establishes the "
        "origin from the manifest beside the data."
    )
    stored_artifacts: dict[str, str] = Field(
        description="Role and media type of each file stored with a volume."
    )
    world: str = Field(description="Coordinate convention of every stored affine.")


class RegistrationCapabilities(ApiModel):
    """The registration methods of this installation and their default settings."""

    point_methods: list[str]
    point_defaults: dict[str, JsonValue] = Field(
        description="Default point registration parameters; lengths in metres."
    )
    image_transform: str = Field(examples=["rigid"])
    image_metric: str
    image_optimizer: str
    image_interpolators: list[str]
    image_defaults: dict[str, JsonValue] = Field(
        description="Default image registration parameters; lengths in metres."
    )
    image_backend: str = Field(description="The library that runs image registration.")
    statuses: list[str] = Field(description="Every status a stored registration can have.")
    quality_flags: dict[str, str] = Field(
        description="The checks an image registration result is held against, by flag."
    )
    image_artifacts: list[str] = Field(
        description="Roles of the files stored with an image registration."
    )
    fiducial_localizer_default_radius_m: float


class ReportCapabilities(ApiModel):
    """What a project report is rendered as."""

    formats: dict[str, str] = Field(description="Role and media type of each report file.")
    renderer: str


class Capabilities(ApiModel):
    """What this installation can do and what it runs on."""

    service: str = Field(examples=["cortexnav"])
    version: str = Field(examples=["0.1.0"])
    api_version: str = Field(examples=["1"])
    backend: dict[str, str | None] = Field(
        description="Identity of the computation backend: implementation, Python, platform, "
        "machine and the SQLite library."
    )
    runtime_versions: dict[str, str | None] = Field(
        description="Installed version of each dependency; `null` when it is not installed."
    )
    volume_formats: list[str] = Field(
        description="Image formats the service can import. Empty when no import handler is "
        "registered."
    )
    job_kinds: list[JobKindCapability]
    imaging: ImagingCapabilities | None = Field(
        description="Details of the volume import; `null` when no import handler is registered."
    )
    registration: RegistrationCapabilities | None = Field(
        description="Details of point and image registration; `null` when no registration "
        "handler is registered."
    )
    reports: ReportCapabilities | None = Field(
        description="Details of project reports; `null` when no report handler is registered."
    )
    phantom_design: dict[str, JsonValue] = Field(
        description="Id, revision and file hash of the phantom design registrations are made "
        "against."
    )
    robot: RobotCapabilities | None = Field(
        description="Identity of the robot backend and its planners, read from the robot "
        "bridge just now; `null` when the bridge does not answer."
    )
    clock: ClockStatus
    limits: dict[str, int | float] = Field(
        description="Sizes in bytes, durations in seconds, as named by each key."
    )
    data_roots: list[str] = Field(description="Directories imports are accepted from.")
    length_unit: str = Field(examples=["metre"])


# --------------------------------------------------------------------------------------
# Projects
# --------------------------------------------------------------------------------------


class ProjectCreate(ApiModel):
    """Create an empty project under the service's home directory."""

    name: Label = Field(description="Display name.", examples=["Phantom study 3"])
    project_id: Identifier | None = Field(
        default=None,
        description="Identifier to use. Leave out to have one assigned.",
        examples=["prj_phantom3"],
    )


class ProjectOpen(ApiModel):
    """Open an existing project directory."""

    path: str = Field(
        description="Absolute path of the project directory. It must lie under the "
        "service's projects directory or a configured data root.",
        examples=["/data/cortexnav/projects/prj_phantom3"],
    )
    verify: VerifyMode | None = Field(
        default=None,
        description="How thoroughly to check artifacts: `hash` reads every file, `presence` "
        "checks existence and size, `none` checks nothing. Defaults to the service setting.",
    )


class ProjectSummary(ApiModel):
    """One entry of the project index."""

    id: Identifier
    name: str
    path: str = Field(description="Absolute path of the project directory.")
    created_utc: str
    last_opened_utc: str
    directory_present: bool = Field(description="False when the directory is no longer there.")


class ProjectList(ApiModel):
    """The projects this service knows, most recently opened first."""

    projects: list[ProjectSummary]


class ProjectStatus(ApiModel):
    """Whether everything the project stores can be used."""

    integrity_ok: bool = Field(description="False when an artifact is missing or damaged.")
    artifact_issue_count: int = Field(ge=0)
    unavailable_objects: list[str] = Field(
        description="Keys of the objects that depend on a missing or damaged artifact."
    )
    invalid_objects: list[str] = Field(
        description="Keys of the stored results marked invalid because an input changed."
    )
    recovered_from_backup: bool
    active_jobs: int = Field(ge=0, description="Jobs queued, running or being cancelled.")


class ProjectDetail(ApiModel):
    """A project: where it is, its current revisions, its status and its manifest."""

    id: Identifier
    name: str
    path: str = Field(description="Absolute path of the project directory.")
    created_utc: str
    updated_utc: str
    schema_version: int
    generation: int = Field(ge=0, description="Number of saved changes.")
    collection_revisions: dict[str, int] = Field(
        description="Revision of each editable collection; send it back as "
        "`expected_revision` when replacing the collection."
    )
    object_revisions: dict[str, int] = Field(
        description="Revision of every stored object, by object key such as `target:T1`."
    )
    counts: dict[str, int]
    status: ProjectStatus
    integrity: IntegrityReport
    invalidations: dict[str, Invalidation]
    latest_event_sequence: int = Field(
        ge=0,
        description="Sequence of the newest event of this project. Pass it as "
        "`Last-Event-ID` to follow only what happens from now on.",
    )
    manifest: ProjectManifest | None = Field(
        description="The full manifest; `null` when the request asked to leave it out."
    )


# --------------------------------------------------------------------------------------
# Targets
# --------------------------------------------------------------------------------------


class TargetCreate(ApiModel):
    """A new target, annotated in an image."""

    id: Identifier | None = Field(
        default=None, description="Identifier to use. Leave out to have one assigned."
    )
    label: Label = Field(examples=["Entry A"])
    frame: FrameName
    position_m: PositionM
    source_volume_id: Identifier = Field(
        description="The volume the target was placed in.", examples=["vol_t1"]
    )
    source_markup_id: str | None = Field(
        default=None, description="Identifier of the markup node the target came from."
    )
    role: TargetRole = TargetRole.NAVIGATION


class TargetUpdate(ApiModel):
    """Replace a target. The whole target is sent; nothing is merged."""

    expected_revision: int = Field(
        ge=1, description="The revision of the target this edit was made against."
    )
    label: Label = Field(examples=["Entry A"])
    frame: FrameName
    position_m: PositionM
    source_volume_id: Identifier = Field(examples=["vol_t1"])
    source_markup_id: str | None = None
    role: TargetRole = TargetRole.NAVIGATION


class TargetEnvelope(ApiModel):
    """A stored target with the revision of the target collection after the edit."""

    target: Target
    collection_revision: int = Field(ge=0)
    valid: bool = Field(description="False when the target is marked invalid.")


class TargetList(ApiModel):
    """Every target of a project."""

    collection_revision: int = Field(ge=0)
    targets: list[Target]


class TargetDeleted(ApiModel):
    """Confirmation of a deleted target."""

    deleted_id: Identifier
    last_revision: int = Field(ge=1, description="The revision the target had when deleted.")
    collection_revision: int = Field(ge=0)


# --------------------------------------------------------------------------------------
# Fiducials
# --------------------------------------------------------------------------------------


class FiducialPointInput(ApiModel):
    """One landmark of a correspondence, measured in one frame."""

    frame: FrameName
    position_m: PositionM
    covariance_m2: CovarianceM2 | None = None
    provenance: Label = Field(
        description="Where the coordinates came from.", examples=["slicer_markup"]
    )
    included: bool = True
    source_volume_id: Identifier | None = Field(
        default=None, description="The volume an image landmark was placed in."
    )
    source_markup_id: str | None = None


class FiducialPairInput(ApiModel):
    """An explicit correspondence between an image landmark and a phantom landmark."""

    id: Identifier = Field(examples=["F1"])
    label: Label = Field(examples=["Fiducial 1"])
    image_point: FiducialPointInput
    phantom_point: FiducialPointInput | None = Field(
        default=None,
        description="The phantom landmark, given explicitly. Send either this or "
        "`phantom_fiducial_id`, not both.",
    )
    phantom_fiducial_id: Identifier | None = Field(
        default=None,
        description="A fiducial of the phantom design (`GET /phantom/design`). The service "
        "takes the phantom landmark from the design, so the client sends no coordinates.",
        examples=["F01"],
    )
    included: bool = True
    evaluation_only: bool = Field(
        default=False,
        description="Hold this pair out of every fit and use it only to measure error at an "
        "independent point.",
    )
    weight: float = Field(
        default=1.0, gt=0, allow_inf_nan=False, description="Dimensionless weight in the fit."
    )
    measurement: dict[str, JsonValue] = Field(
        default_factory=dict, description="Measurement metadata kept with the pair."
    )


class FiducialsReplace(ApiModel):
    """Replace the whole set of fiducial correspondences."""

    expected_revision: int = Field(
        ge=0,
        description="The revision of the fiducial collection this edit was made against "
        "(0 for a project that never had fiducials).",
    )
    pairs: list[FiducialPairInput] = Field(max_length=1000)


class FiducialSet(ApiModel):
    """The fiducial correspondences of a project, in stored order."""

    collection_revision: int = Field(ge=0)
    pairs: list[FiducialPair]


# --------------------------------------------------------------------------------------
# Jobs
# --------------------------------------------------------------------------------------


class JobList(ApiModel):
    """Jobs of a project, newest first."""

    jobs: list[Job]


class JobRerun(ApiModel):
    """Options for running a finished job again."""

    use_current_inputs: bool = Field(
        default=False,
        description="False: rerun against exactly the input revisions the job used, and "
        "refuse with `REVISION_CONFLICT` if one has changed. True: use the same inputs at "
        "their present revisions.",
    )


class JobTransitionView(ApiModel):
    """One recorded state change of a job."""

    from_state: JobState | None = Field(description="`null` for the submission.")
    to_state: JobState
    timestamp_utc: str
    reason: str
    event_sequence: int = Field(ge=1, description="Sequence of the event that announced it.")


class JobTransitions(ApiModel):
    """The state history of a job, in order."""

    job_id: Identifier
    transitions: list[JobTransitionView]


# --------------------------------------------------------------------------------------
# Artifacts
# --------------------------------------------------------------------------------------


class ArtifactView(ApiModel):
    """An artifact's metadata: where its file is, its hash and size, and who needs it."""

    artifact: ArtifactRef
    path: str = Field(description="Absolute path of the file on this machine.")
    available: bool = Field(
        description="False when the last integrity check found the file missing or damaged."
    )
    problem: str | None = Field(description="What is wrong with the file, when unavailable.")
    dependants: list[str] = Field(description="Keys of the objects that need this file.")
    inline_download: bool = Field(
        description="True when the file is small enough for the content endpoint."
    )


class ArtifactList(ApiModel):
    """Every artifact a project references."""

    artifacts: list[ArtifactView]
