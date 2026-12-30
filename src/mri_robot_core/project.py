"""Project persistence: a versioned manifest, immutable artifacts and revision-checked edits.

A project is one directory that can be copied to another machine as it is::

    <project>/
      manifest.json                    versioned manifest, replaced atomically on every save
      manifest.json.bak                the previous manifest generation
      artifacts/<aa>/<sha256>.<ext>    immutable, content-addressed files (read-only)
      tmp/                             in-progress outputs; never referenced by the manifest

What this module guarantees
---------------------------
* **Atomic saves.** A new manifest is written to a temporary file in the project directory,
  synced, and renamed over the old one. The old generation is kept as ``manifest.json.bak``
  first. A crash at any point leaves either the old or the new manifest on disk, never a
  partial one.
* **Immutable artifacts.** A file is written under ``tmp/``, hashed, and moved to
  ``artifacts/<aa>/<sha256>.<ext>`` with one rename. An existing artifact is never
  overwritten, and committed files are read-only. The manifest can only refer to paths of
  that form, so an in-progress output can never be referenced.
* **Integrity on open.** Every referenced artifact is checked for presence and, when asked,
  for its hash. Each missing or corrupted file is reported with the objects that depend on
  it; the project still opens and those objects are marked unavailable.
* **Relocation.** The manifest holds relative paths only.
* **Expected-revision edits.** Every mutation states the revision it was made against and
  raises ``CortexNavError(REVISION_CONFLICT)`` when the stored revision differs. Each
  editable collection and each object has its own revision counter. An object that is
  deleted and created again continues from its old revision, so a stale reference to the
  old object can never match the new one.
* **Lineage.** Every stored result records the ids and revisions of its inputs, its
  configuration and the job that made it.
* **Invalidation.** :meth:`ManifestEditor.mark_invalid` marks a result invalid with a
  reason. A rule function can be plugged into the store; it is called with every change
  set and names the dependants to invalidate in the same save.

Units and frames are those of the stored models (metres, radians, named frames); this module
adds no numbers of its own. Timestamps written here are UTC display strings.

Failures raise :class:`~mri_robot_core.errors.CortexNavError`.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import threading
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import IO, Any, Final, Protocol, TypeVar, cast

from pydantic import Field, JsonValue, ValidationError, model_validator
from typing_extensions import Self

from mri_robot_core.clock import monotonic_ns, ns_to_s, utc_now_iso
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import (
    ArtifactRef,
    BoardCalibration,
    CameraCalibration,
    CoreModel,
    Count,
    FiducialPair,
    Identifier,
    ImageRegistrationResult,
    Label,
    Point,
    PointRegistrationResult,
    Revision,
    RobotPlan,
    Sha256Hex,
    Target,
    Text,
    Transform,
    UtcTimestamp,
    Volume,
    frame_volume_id,
)

try:  # POSIX advisory locks; absent on platforms the service does not run on.
    import fcntl
except ImportError:  # pragma: no cover - exercised only off POSIX
    fcntl = None  # type: ignore[assignment]

__all__ = [
    "ARTIFACTS_DIR",
    "COLLECTION_NAMES",
    "MANIFEST_BACKUP_FILE",
    "MANIFEST_FILE",
    "MANIFEST_SCHEMA_VERSION",
    "TMP_DIR",
    "TRACKING_KEY",
    "ArtifactIssue",
    "ArtifactProblem",
    "ArtifactWriter",
    "Change",
    "ChangeKind",
    "IntegrityReport",
    "Invalidation",
    "InvalidationRequest",
    "InvalidationRule",
    "Lineage",
    "LineageInput",
    "LineageReport",
    "ManifestEditor",
    "MigrationStep",
    "ProjectManifest",
    "ProjectSnapshot",
    "ProjectStore",
    "ReportRecord",
    "SaveReport",
    "StagedArtifact",
    "TrackingConfiguration",
    "VerifyMode",
    "artifact_relative_path",
    "job_temp_dir",
    "migrate_manifest",
    "object_key",
    "read_project",
    "split_object_key",
    "stage_file",
]

MANIFEST_SCHEMA_VERSION: Final = 1
"""Schema version this installation writes. Older versions are migrated; newer are refused."""

MANIFEST_FILE: Final = "manifest.json"
MANIFEST_BACKUP_FILE: Final = "manifest.json.bak"
ARTIFACTS_DIR: Final = "artifacts"
TMP_DIR: Final = "tmp"
TRACKING_KEY: Final = "tracking"
"""Revision key of the single tracking configuration."""

_LOCK_FILE: Final = ".manifest.lock"
_STAGING_DIR: Final = "staging"
_JOBS_DIR: Final = "jobs"
_HASH_CHUNK_BYTES: Final = 1024 * 1024
_EXTENSION_RE = re.compile(r"[a-z0-9]{1,16}(\.[a-z0-9]{1,16}){0,2}")
_ARTIFACT_PATH_RE = re.compile(
    rf"{ARTIFACTS_DIR}/(?P<prefix>[0-9a-f]{{2}})/(?P<sha>[0-9a-f]{{64}})\.(?P<ext>[a-z0-9.]+)"
)

M = TypeVar("M", bound=CoreModel)
T = TypeVar("T")


# --------------------------------------------------------------------------------------
# Records that belong to the project
# --------------------------------------------------------------------------------------


class TrackingConfiguration(CoreModel):
    """The declared tracking source and calibrations of a project.

    ``source`` describes the camera source (for example a replay sequence id) and
    ``settings`` the detector and timing settings; lengths inside them are metres and
    durations seconds, with the unit in the key name. ``revision`` equals the project's
    ``tracking`` collection revision.
    """

    revision: Revision = 1
    camera_calibration_id: Identifier | None = None
    board_calibration_id: Identifier | None = None
    source: dict[str, JsonValue] = Field(default_factory=dict)
    settings: dict[str, JsonValue] = Field(default_factory=dict)
    updated_utc: UtcTimestamp


class ReportRecord(CoreModel):
    """A stored report: its files, what it was computed from and a small summary.

    ``artifact_ids`` maps a role (for example ``html`` or ``markdown``) to an artifact id.
    ``input_revisions`` maps each input key to the revision that was measured.
    """

    id: Identifier
    revision: Revision = 1
    title: Label
    kind: Label
    artifact_ids: dict[str, Identifier] = Field(default_factory=dict)
    input_revisions: dict[str, Count] = Field(default_factory=dict)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    summary: dict[str, JsonValue] = Field(default_factory=dict)
    job_id: Identifier | None = None
    created_utc: UtcTimestamp


class Lineage(CoreModel):
    """What a stored object was made from.

    ``input_revisions`` maps the key of each input (a collection name such as
    ``fiducials`` or an object key such as ``volume:vol_1``) to the revision that was
    used. ``parameters`` is the configuration of the computation and ``job_id`` the job
    that ran it.
    """

    object_key: Text
    input_revisions: dict[str, Count] = Field(default_factory=dict)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    job_id: Identifier | None = None
    artifact_ids: tuple[Identifier, ...] = ()
    recorded_utc: UtcTimestamp


class Invalidation(CoreModel):
    """A mark that says a stored result must not be used, and why.

    ``object_revision`` is the revision that was marked; storing a new revision of the
    object clears the mark. ``caused_by`` is the key of the edit that made it stale.
    """

    object_key: Text
    object_revision: Count
    reason: Text
    caused_by: str | None = None
    marked_utc: UtcTimestamp


class ChangeKind(str, Enum):
    """What an edit did to an object."""

    CREATED = "created"
    UPDATED = "updated"
    REMOVED = "removed"


class Change(CoreModel):
    """One object changed by an edit.

    ``key`` is an object key (``target:T1``) or :data:`TRACKING_KEY`. For a removal,
    ``new_revision`` repeats ``old_revision``.
    """

    key: Text
    kind: ChangeKind
    old_revision: Count
    new_revision: Count


@dataclass(frozen=True)
class InvalidationRequest:
    """A dependant to mark invalid: its object key, the reason and the causing key."""

    key: str
    reason: str
    caused_by: str | None = None


class InvalidationRule(Protocol):
    """Decides which stored results an edit makes stale.

    Called with the manifest as it will be saved and the changes of the edit. Requests
    that name an object which does not exist are ignored.
    """

    def __call__(
        self, manifest: ProjectManifest, changes: Sequence[Change]
    ) -> Iterable[InvalidationRequest]: ...


# --------------------------------------------------------------------------------------
# Collections and keys
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _CollectionSpec:
    """One editable collection of the manifest."""

    name: str
    kind: str
    model: type[CoreModel]
    revision_field: str | None


_COLLECTIONS: Final[tuple[_CollectionSpec, ...]] = (
    _CollectionSpec("volumes", "volume", Volume, "revision"),
    _CollectionSpec("targets", "target", Target, "revision"),
    _CollectionSpec("fiducials", "fiducial_pair", FiducialPair, "revision"),
    _CollectionSpec("transforms", "transform", Transform, "version"),
    _CollectionSpec("camera_calibrations", "camera_calibration", CameraCalibration, "version"),
    _CollectionSpec("board_calibrations", "board_calibration", BoardCalibration, "version"),
    _CollectionSpec(
        "point_registrations", "point_registration", PointRegistrationResult, "version"
    ),
    _CollectionSpec(
        "image_registrations", "image_registration", ImageRegistrationResult, "version"
    ),
    _CollectionSpec("robot_plans", "robot_plan", RobotPlan, None),
    _CollectionSpec("reports", "report", ReportRecord, "revision"),
)
_SPEC_BY_NAME: Final = {spec.name: spec for spec in _COLLECTIONS}
_SPEC_BY_KIND: Final = {spec.kind: spec for spec in _COLLECTIONS}
_SPEC_BY_MODEL: Final = {spec.model: spec for spec in _COLLECTIONS}

COLLECTION_NAMES: Final[tuple[str, ...]] = tuple(spec.name for spec in _COLLECTIONS)
"""Names of the editable collections, which are also their revision keys."""

_ARTIFACT_KIND: Final = "artifact"


def object_key(kind: str, object_id: str) -> str:
    """Return the key ``<kind>:<id>`` used in revision maps, lineage and invalidations."""
    return f"{kind}:{object_id}"


def split_object_key(key: str) -> tuple[str, str]:
    """Split ``<kind>:<id>`` into its two parts.

    Raises ``CortexNavError(INVALID_INPUT)`` when the key has no kind or no id.
    """
    kind, separator, object_id = key.partition(":")
    if not separator or not kind or not object_id:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"{key!r} is not an object key; expected '<kind>:<id>' such as 'target:T1'.",
            "object_key",
        )
    return kind, object_id


def artifact_relative_path(sha256: str, extension: str) -> str:
    """Return ``artifacts/<aa>/<sha256>.<ext>`` for a content hash and a file extension."""
    return f"{ARTIFACTS_DIR}/{sha256[:2]}/{sha256}.{extension}"


def job_temp_dir(project_directory: Path, job_id: str) -> Path:
    """Return the directory ``tmp/jobs/<job_id>`` a job writes its outputs to."""
    return Path(project_directory) / TMP_DIR / _JOBS_DIR / job_id


# --------------------------------------------------------------------------------------
# The manifest
# --------------------------------------------------------------------------------------


def _artifact_dependants(manifest: ProjectManifest) -> dict[str, tuple[str, ...]]:
    """Map each referenced artifact id to the keys of the objects that need its file."""
    found: dict[str, list[str]] = {}

    def add(artifact_id: str, key: str) -> None:
        keys = found.setdefault(artifact_id, [])
        if key not in keys:
            keys.append(key)

    for volume in manifest.volumes.values():
        add(volume.artifact.id, object_key("volume", volume.id))
    for registration in manifest.image_registrations.values():
        for artifact_id in registration.artifact_ids.values():
            add(artifact_id, object_key("image_registration", registration.id))
    for plan in manifest.robot_plans.values():
        if plan.trajectory_artifact_id is not None:
            add(plan.trajectory_artifact_id, object_key("robot_plan", plan.id))
    for report in manifest.reports.values():
        for artifact_id in report.artifact_ids.values():
            add(artifact_id, object_key("report", report.id))
    for key, lineage in manifest.lineage.items():
        if key.startswith(f"{_ARTIFACT_KIND}:"):
            continue
        for artifact_id in lineage.artifact_ids:
            add(artifact_id, key)
    return {artifact_id: tuple(keys) for artifact_id, keys in found.items()}


class ProjectManifest(CoreModel):
    """Everything a project stores, apart from the bytes of its artifacts.

    Each collection maps an object id to the object. ``collection_revisions`` counts the
    edits of each collection (and of :data:`TRACKING_KEY`); ``object_revisions`` holds the
    revision of every object ever stored, by object key, and keeps the last revision of a
    deleted object. ``generation`` counts saved changes.
    """

    schema_version: int = MANIFEST_SCHEMA_VERSION
    project_id: Identifier
    name: Label
    created_utc: UtcTimestamp
    updated_utc: UtcTimestamp
    generation: Count = 0
    collection_revisions: dict[str, Count]
    object_revisions: dict[str, Count] = Field(default_factory=dict)
    volumes: dict[str, Volume] = Field(default_factory=dict)
    targets: dict[str, Target] = Field(default_factory=dict)
    fiducials: dict[str, FiducialPair] = Field(default_factory=dict)
    transforms: dict[str, Transform] = Field(default_factory=dict)
    camera_calibrations: dict[str, CameraCalibration] = Field(default_factory=dict)
    board_calibrations: dict[str, BoardCalibration] = Field(default_factory=dict)
    point_registrations: dict[str, PointRegistrationResult] = Field(default_factory=dict)
    image_registrations: dict[str, ImageRegistrationResult] = Field(default_factory=dict)
    tracking: TrackingConfiguration | None = None
    robot_plans: dict[str, RobotPlan] = Field(default_factory=dict)
    reports: dict[str, ReportRecord] = Field(default_factory=dict)
    artifacts: dict[str, ArtifactRef] = Field(default_factory=dict)
    lineage: dict[str, Lineage] = Field(default_factory=dict)
    invalidations: dict[str, Invalidation] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.schema_version != MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"schema_version is {self.schema_version}; this model describes schema "
                f"{MANIFEST_SCHEMA_VERSION}"
            )
        expected = {*COLLECTION_NAMES, TRACKING_KEY}
        if set(self.collection_revisions) != expected:
            raise ValueError(
                "collection_revisions must have exactly the keys " + ", ".join(sorted(expected))
            )
        self._check_objects()
        self._check_artifacts()
        self._check_marks()
        return self

    def _check_objects(self) -> None:
        for spec in _COLLECTIONS:
            for object_id, obj in getattr(self, spec.name).items():
                key = object_key(spec.kind, object_id)
                if obj.id != object_id:
                    raise ValueError(
                        f"{spec.name}[{object_id!r}] holds an object with id {obj.id!r}"
                    )
                stored = self.object_revisions.get(key)
                if stored is None or stored < 1:
                    raise ValueError(f"object_revisions has no revision for {key}")
                if spec.revision_field is not None:
                    carried = getattr(obj, spec.revision_field)
                    if carried != stored:
                        raise ValueError(
                            f"{key} carries {spec.revision_field} {carried} but "
                            f"object_revisions says {stored}"
                        )
        if self.tracking is not None and (
            self.tracking.revision != self.collection_revisions[TRACKING_KEY]
        ):
            raise ValueError(
                f"the tracking configuration carries revision {self.tracking.revision} but "
                f"collection_revisions says {self.collection_revisions[TRACKING_KEY]}"
            )

    def _check_artifacts(self) -> None:
        for artifact_id, ref in self.artifacts.items():
            if ref.id != artifact_id:
                raise ValueError(f"artifacts[{artifact_id!r}] holds a reference with id {ref.id!r}")
            match = _ARTIFACT_PATH_RE.fullmatch(ref.relative_path)
            if (
                match is None
                or match["sha"] != ref.sha256
                or match["prefix"] != ref.sha256[:2]
                or not _EXTENSION_RE.fullmatch(match["ext"])
            ):
                raise ValueError(
                    f"artifact {artifact_id} has the path {ref.relative_path!r}; a committed "
                    f"artifact lives at {ARTIFACTS_DIR}/<aa>/<sha256>.<ext> for its own hash"
                )
        for artifact_id, keys in _artifact_dependants(self).items():
            if artifact_id not in self.artifacts:
                raise ValueError(
                    f"{', '.join(keys)} refers to artifact {artifact_id}, which is not in the "
                    "artifact index"
                )
        for volume in self.volumes.values():
            if volume.artifact != self.artifacts[volume.artifact.id]:
                raise ValueError(
                    f"volume {volume.id} carries an artifact reference that differs from the "
                    f"artifact index entry {volume.artifact.id}"
                )

    def _check_marks(self) -> None:
        for key, mark in self.invalidations.items():
            if mark.object_key != key:
                raise ValueError(f"invalidations[{key!r}] describes {mark.object_key!r}")
            if self.revision_of(key) != mark.object_revision:
                raise ValueError(
                    f"the invalidation of {key} names revision {mark.object_revision}, which "
                    "is not the stored revision"
                )
        for key, lineage in self.lineage.items():
            if lineage.object_key != key:
                raise ValueError(f"lineage[{key!r}] describes {lineage.object_key!r}")
            if self.revision_of(key) == 0:
                raise ValueError(f"lineage is recorded for {key}, which is not stored")

    def get_object(self, key: str) -> CoreModel | None:
        """Return the stored object or artifact reference for an object key, or ``None``."""
        kind, _, object_id = key.partition(":")
        if kind == _ARTIFACT_KIND:
            return self.artifacts.get(object_id)
        spec = _SPEC_BY_KIND.get(kind)
        if spec is None:
            return None
        return cast("CoreModel | None", getattr(self, spec.name).get(object_id))

    def revision_of(self, key: str) -> int:
        """Return the current revision behind ``key``, or 0 when nothing is stored there.

        ``key`` is a collection name, :data:`TRACKING_KEY` or an object key. An artifact
        is immutable, so ``artifact:<id>`` is at revision 1 while it exists.
        """
        if key in self.collection_revisions:
            return self.collection_revisions[key]
        kind, _, object_id = key.partition(":")
        if kind == _ARTIFACT_KIND:
            return 1 if object_id in self.artifacts else 0
        if self.get_object(key) is None:
            return 0
        return self.object_revisions[key]

    def is_valid(self, key: str) -> bool:
        """False when the object behind ``key`` carries an invalidation mark."""
        return key not in self.invalidations

    def artifact_dependants(self) -> dict[str, tuple[str, ...]]:
        """Map each referenced artifact id to the keys of the objects that need its file."""
        return _artifact_dependants(self)

    def counts(self) -> dict[str, int]:
        """Return the number of objects in each collection, and of artifacts."""
        result = {spec.name: len(getattr(self, spec.name)) for spec in _COLLECTIONS}
        result["artifacts"] = len(self.artifacts)
        return result


# --------------------------------------------------------------------------------------
# Schema migration
# --------------------------------------------------------------------------------------

MigrationStep = Callable[[dict[str, Any]], dict[str, Any]]
"""Turns a manifest of schema ``n`` into schema ``n + 1``. It must set ``schema_version``."""

_MIGRATIONS: Final[dict[int, MigrationStep]] = {}
"""Registered steps, keyed by the schema version they read. Schema 1 is the first."""


def _manifest_problem(message: str, *, action: str, details: Mapping[str, Any]) -> CortexNavError:
    return CortexNavError(
        ErrorCode.INVALID_INPUT,
        message,
        "project_manifest",
        recoverable=False,
        action=action,
        details=details,
    )


def migrate_manifest(
    raw: Mapping[str, Any],
    *,
    target_version: int | None = None,
    steps: Mapping[int, MigrationStep] | None = None,
) -> tuple[dict[str, Any], tuple[int, ...]]:
    """Bring a decoded manifest up to ``target_version`` through explicit steps.

    ``target_version`` defaults to :data:`MANIFEST_SCHEMA_VERSION` and ``steps`` to the
    registered migration steps.

    Returns the migrated manifest and the schema versions that were stepped through (empty
    when the manifest was current). A manifest written by a newer schema is refused: this
    reader cannot know what the new fields mean, so it does not guess.

    Raises ``CortexNavError(INVALID_INPUT)`` when the version is missing, is newer than
    ``target_version``, has no registered step, or a step does not advance the version.
    """
    registry = _MIGRATIONS if steps is None else steps
    if target_version is None:
        target_version = MANIFEST_SCHEMA_VERSION
    version = raw.get("schema_version") if isinstance(raw, Mapping) else None
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise _manifest_problem(
            "The project manifest does not state a schema version, so it cannot be read safely.",
            action="Restore the manifest from its backup, manifest.json.bak.",
            details={"schema_version": repr(version)},
        )
    if version > target_version:
        raise _manifest_problem(
            f"The project manifest uses schema {version}, but this installation reads up to "
            f"schema {target_version}. It was written by a newer CortexNav.",
            action=f"Open the project with a CortexNav version that supports schema {version}.",
            details={"schema_version": version, "supported_schema_version": target_version},
        )
    current = dict(raw)
    applied: list[int] = []
    while version < target_version:
        step = registry.get(version)
        if step is None:
            raise _manifest_problem(
                f"The project manifest uses schema {version} and there is no migration step "
                f"from it towards schema {target_version}.",
                action="Open the project with the CortexNav version that wrote it and save it "
                "again.",
                details={"schema_version": version, "supported_schema_version": target_version},
            )
        current = dict(step(dict(current)))
        if current.get("schema_version") != version + 1:
            raise _manifest_problem(
                f"The migration step from schema {version} produced schema "
                f"{current.get('schema_version')!r}; it must produce schema {version + 1}.",
                action="Report this problem; the installation's migration steps are faulty.",
                details={"schema_version": version},
            )
        applied.append(version)
        version += 1
    return current, tuple(applied)


# --------------------------------------------------------------------------------------
# Files: hashing, syncing, atomic replacement
# --------------------------------------------------------------------------------------


def _sha256_file(path: Path) -> tuple[str, int]:
    """Return the SHA-256 digest and the size in bytes of a file."""
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _fsync_directory(directory: Path) -> None:
    """Flush a directory entry change (a rename or a new file) to disk."""
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_synced(path: Path, data: bytes) -> None:
    """Create ``path`` with ``data`` and flush it to disk. The file must not exist."""
    with open(path, "xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _snapshot_backup(path: Path, backup: Path) -> None:
    """Keep the current file as ``backup`` without ever exposing a partial backup.

    The manifest is only ever replaced by rename, never edited in place, so a hard link is
    a faithful snapshot. Where hard links are not available the bytes are copied and synced.
    """
    staging = backup.with_name(f".{backup.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        try:
            os.link(path, staging)
        except OSError:
            _write_synced(staging, path.read_bytes())
        os.replace(staging, backup)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(staging)


def _replace(source: Path, destination: Path) -> None:
    """Atomically put ``source`` in the place of ``destination``."""
    os.replace(source, destination)


def _write_atomic(path: Path, data: bytes, *, backup: Path | None) -> None:
    """Replace ``path`` with ``data`` so that a crash leaves the old or the new file.

    Steps: write and sync a temporary file beside ``path``; keep the present file as
    ``backup``; rename the temporary file over ``path``. A failure before the rename leaves
    ``path`` untouched and removes the temporary file.
    """
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        _write_synced(temporary, data)
        if backup is not None and path.exists():
            _snapshot_backup(path, backup)
        _replace(temporary, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)


def _remove_stale_temporaries(directory: Path) -> None:
    """Delete manifest temporaries left behind by a save that was killed part-way."""
    for pattern in (f".{MANIFEST_FILE}.*.tmp", f".{MANIFEST_BACKUP_FILE}.*.tmp"):
        for leftover in directory.glob(pattern):
            with contextlib.suppress(OSError):
                leftover.unlink()


@contextlib.contextmanager
def _directory_lock(directory: Path) -> Iterator[None]:
    """Hold the project's advisory save lock, so two processes never save at once."""
    if fcntl is None:  # pragma: no cover - exercised only off POSIX
        yield
        return
    descriptor = os.open(directory / _LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


# --------------------------------------------------------------------------------------
# Artifacts
# --------------------------------------------------------------------------------------


def _require_extension(extension: str) -> str:
    if not isinstance(extension, str) or not _EXTENSION_RE.fullmatch(extension):
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"{extension!r} is not a usable artifact extension; use lower-case letters and "
            "digits without a leading dot, such as 'json' or 'nii.gz'.",
            "artifact.extension",
        )
    return extension


@dataclass(frozen=True)
class StagedArtifact:
    """A finished file under ``tmp/`` with its hash, waiting to be committed.

    ``path`` is absolute. ``sha256`` and ``size_bytes`` describe the file's content at the
    time it was staged.
    """

    path: Path
    sha256: str
    size_bytes: int
    extension: str
    media_type: str


class ArtifactWriter:
    """Writes a new artifact into the project's ``tmp/`` directory, hashing as it goes.

    Use it as a context manager; :meth:`finish` returns the :class:`StagedArtifact` to hand
    to :meth:`ManifestEditor.commit_artifact`. Leaving the block through an exception
    deletes the partial file.
    """

    def __init__(self, staging_directory: Path, *, extension: str, media_type: str) -> None:
        self._extension = _require_extension(extension)
        self._media_type = media_type
        staging_directory.mkdir(parents=True, exist_ok=True)
        self._path = staging_directory / f"{uuid.uuid4().hex}.part"
        self._handle: IO[bytes] | None = open(self._path, "xb")  # noqa: SIM115
        self._digest = hashlib.sha256()
        self._size = 0
        self._staged: StagedArtifact | None = None

    def write(self, data: bytes) -> int:
        """Append ``data`` and return the number of bytes written."""
        if self._handle is None:
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                "The artifact writer is closed; nothing more can be written to it.",
                "artifact_writer",
                recoverable=False,
            )
        self._handle.write(data)
        self._digest.update(data)
        self._size += len(data)
        return len(data)

    def finish(self) -> StagedArtifact:
        """Flush the file to disk and return its staged description. Safe to call twice."""
        if self._staged is None:
            if self._handle is None:
                raise CortexNavError(
                    ErrorCode.INVALID_STATE,
                    "The artifact writer was aborted; there is no file to stage.",
                    "artifact_writer",
                    recoverable=False,
                )
            self._handle.flush()
            os.fsync(self._handle.fileno())
            self._handle.close()
            self._handle = None
            self._staged = StagedArtifact(
                path=self._path,
                sha256=self._digest.hexdigest(),
                size_bytes=self._size,
                extension=self._extension,
                media_type=self._media_type,
            )
        return self._staged

    def abort(self) -> None:
        """Close and delete the partial file."""
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        if self._staged is None:
            with contextlib.suppress(FileNotFoundError):
                self._path.unlink()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if exc_type is None:
            self.finish()
        else:
            self.abort()


def stage_file(path: Path, *, extension: str, media_type: str) -> StagedArtifact:
    """Hash a finished file so that it can be committed as an artifact.

    The file is synced first, so the bytes that were hashed are the bytes on disk. Raises
    ``CortexNavError(INVALID_INPUT)`` when ``path`` is not a regular file (a symbolic link
    is refused: its target could change after hashing).
    """
    _require_extension(extension)
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The output {path.name!r} is not a regular file, so it cannot become an artifact.",
            "artifact.path",
        )
    with open(path, "rb") as handle:
        os.fsync(handle.fileno())
    sha256, size = _sha256_file(path)
    return StagedArtifact(
        path=path, sha256=sha256, size_bytes=size, extension=extension, media_type=media_type
    )


def _place_artifact(directory: Path, staged: StagedArtifact) -> tuple[str, bool]:
    """Move a staged file to its content address. Returns the relative path and whether a
    new file was created.

    When the address already holds the same content the staged copy is dropped. When it
    holds different bytes (a damaged file), that file is set aside under a ``.corrupt-``
    name and the good copy takes the address; nothing is overwritten.
    """
    relative = artifact_relative_path(staged.sha256, staged.extension)
    final = directory / relative
    final.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(final):
        existing_sha, _ = _sha256_file(final)
        if existing_sha == staged.sha256:
            staged.path.unlink()
            return relative, False
        os.rename(final, final.with_name(f"{final.name}.corrupt-{uuid.uuid4().hex[:8]}"))
    os.chmod(staged.path, 0o444)
    os.rename(staged.path, final)
    _fsync_directory(final.parent)
    return relative, True


class ArtifactProblem(str, Enum):
    """What is wrong with a referenced artifact file."""

    MISSING = "missing"
    SIZE_MISMATCH = "size_mismatch"
    HASH_MISMATCH = "hash_mismatch"
    UNREADABLE = "unreadable"


class VerifyMode(str, Enum):
    """How thoroughly artifacts are checked.

    ``PRESENCE`` checks that each file exists with the recorded size. ``HASH`` also reads
    every file and compares its SHA-256. ``NONE`` checks nothing.
    """

    NONE = "none"
    PRESENCE = "presence"
    HASH = "hash"


class ArtifactIssue(CoreModel):
    """One missing or damaged artifact, with the objects that cannot be used without it.

    ``code`` is ``ARTIFACT_MISSING`` or ``ARTIFACT_CORRUPTED``. ``dependants`` are object
    keys such as ``volume:vol_1``.
    """

    artifact_id: Identifier
    relative_path: str
    problem: ArtifactProblem
    code: ErrorCode
    message: Text
    expected_sha256: Sha256Hex
    actual_sha256: Sha256Hex | None = None
    expected_size_bytes: Count
    actual_size_bytes: Count | None = None
    dependants: tuple[str, ...] = ()


class IntegrityReport(CoreModel):
    """Result of checking a project's artifacts.

    ``unavailable_objects`` are the keys of every object that depends on a missing or
    damaged artifact. ``recovered_from_backup`` is true when ``manifest.json`` could not be
    read and the previous generation was used. ``migrated_from_schema`` is the schema
    version the manifest had on disk when it was older than the current one.
    """

    mode: VerifyMode
    checked_utc: UtcTimestamp
    artifact_count: Count
    issues: tuple[ArtifactIssue, ...] = ()
    unavailable_objects: tuple[str, ...] = ()
    recovered_from_backup: bool = False
    migrated_from_schema: int | None = None

    @property
    def ok(self) -> bool:
        """True when no artifact is missing or damaged."""
        return not self.issues


def _check_artifact(directory: Path, ref: ArtifactRef, mode: VerifyMode) -> ArtifactIssue | None:
    """Check one artifact file; return ``None`` when it is sound."""

    def issue(
        problem: ArtifactProblem,
        code: ErrorCode,
        message: str,
        *,
        actual_sha256: str | None = None,
        actual_size_bytes: int | None = None,
    ) -> ArtifactIssue:
        return ArtifactIssue(
            artifact_id=ref.id,
            relative_path=ref.relative_path,
            problem=problem,
            code=code,
            message=message,
            expected_sha256=ref.sha256,
            actual_sha256=actual_sha256,
            expected_size_bytes=ref.size_bytes,
            actual_size_bytes=actual_size_bytes,
        )

    path = directory / ref.relative_path
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return issue(
            ArtifactProblem.MISSING,
            ErrorCode.ARTIFACT_MISSING,
            f"The file {ref.relative_path} of artifact {ref.id} is missing.",
        )
    except OSError as exc:
        return issue(
            ArtifactProblem.UNREADABLE,
            ErrorCode.ARTIFACT_MISSING,
            f"The file {ref.relative_path} of artifact {ref.id} cannot be read "
            f"({exc.strerror or type(exc).__name__}).",
        )
    if size != ref.size_bytes:
        return issue(
            ArtifactProblem.SIZE_MISMATCH,
            ErrorCode.ARTIFACT_CORRUPTED,
            f"The file {ref.relative_path} of artifact {ref.id} is {size} bytes; "
            f"{ref.size_bytes} bytes were recorded.",
            actual_size_bytes=size,
        )
    if mode is not VerifyMode.HASH:
        return None
    try:
        actual, _ = _sha256_file(path)
    except OSError as exc:
        return issue(
            ArtifactProblem.UNREADABLE,
            ErrorCode.ARTIFACT_MISSING,
            f"The file {ref.relative_path} of artifact {ref.id} cannot be read "
            f"({exc.strerror or type(exc).__name__}).",
            actual_size_bytes=size,
        )
    if actual != ref.sha256:
        return issue(
            ArtifactProblem.HASH_MISMATCH,
            ErrorCode.ARTIFACT_CORRUPTED,
            f"The file {ref.relative_path} of artifact {ref.id} no longer matches its "
            f"recorded SHA-256 (found {actual[:12]}..., recorded {ref.sha256[:12]}...).",
            actual_sha256=actual,
            actual_size_bytes=size,
        )
    return None


def _check_integrity(
    directory: Path,
    manifest: ProjectManifest,
    mode: VerifyMode,
    *,
    recovered_from_backup: bool = False,
    migrated_from_schema: int | None = None,
) -> IntegrityReport:
    """Check every artifact in the index and list what depends on each damaged one."""
    issues: list[ArtifactIssue] = []
    unavailable: list[str] = []
    if mode is not VerifyMode.NONE:
        dependants = _artifact_dependants(manifest)
        for ref in manifest.artifacts.values():
            found = _check_artifact(directory, ref, mode)
            if found is None:
                continue
            keys = dependants.get(ref.id, ())
            issues.append(found.updated(dependants=keys))
            unavailable.extend(key for key in keys if key not in unavailable)
    return IntegrityReport(
        mode=mode,
        checked_utc=utc_now_iso(),
        artifact_count=len(manifest.artifacts),
        issues=tuple(issues),
        unavailable_objects=tuple(unavailable),
        recovered_from_backup=recovered_from_backup,
        migrated_from_schema=migrated_from_schema,
    )


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Loaded:
    """A manifest read from disk, with how it was obtained."""

    manifest: ProjectManifest
    disk_bytes: bytes | None
    recovered_from_backup: bool
    migrated_from_schema: int | None


def _decode(data: bytes) -> dict[str, Any] | None:
    """Decode manifest bytes; ``None`` when they are not a JSON object."""
    try:
        decoded = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return decoded if isinstance(decoded, dict) else None


def _first_validation_problem(error: ValidationError) -> str:
    first = error.errors(include_url=False, include_input=False)[0]
    location = ".".join(str(part) for part in first["loc"]) or "manifest"
    return f"{location}: {first['msg']}"


def _load(directory: Path) -> _Loaded:
    """Read, migrate and validate the manifest of a project directory.

    ``manifest.json`` is used when it holds a JSON object. Only when it is absent or not
    decodable is ``manifest.json.bak`` used instead, and the result says so. A manifest
    that decodes but is not valid is an error: falling back would silently undo edits.
    """
    main = directory / MANIFEST_FILE
    backup = directory / MANIFEST_BACKUP_FILE
    data: bytes | None = None
    decoded: dict[str, Any] | None = None
    recovered = False
    if main.is_file():
        data = main.read_bytes()
        decoded = _decode(data)
    if decoded is None and backup.is_file():
        decoded = _decode(backup.read_bytes())
        recovered = decoded is not None
        data = None
    if decoded is None:
        if main.is_file() or backup.is_file():
            raise _manifest_problem(
                f"The manifest of the project directory {directory.name!r} is not readable "
                "JSON, and no usable backup exists.",
                action="Restore manifest.json from a copy of the project.",
                details={"directory": str(directory)},
            )
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"{directory} is not a CortexNav project: it has no {MANIFEST_FILE}.",
            "project_directory",
            details={"directory": str(directory)},
        )
    migrated, applied = migrate_manifest(decoded)
    try:
        manifest = ProjectManifest.model_validate_json(json.dumps(migrated, allow_nan=False))
    except (ValidationError, ValueError) as exc:
        problem = _first_validation_problem(exc) if isinstance(exc, ValidationError) else str(exc)
        raise _manifest_problem(
            f"The manifest of the project directory {directory.name!r} is not valid: {problem}.",
            action="Restore manifest.json from its backup or from a copy of the project.",
            details={"directory": str(directory)},
        ) from exc
    return _Loaded(
        manifest=manifest,
        disk_bytes=None if (recovered or applied) else data,
        recovered_from_backup=recovered,
        migrated_from_schema=applied[0] if applied else None,
    )


@dataclass(frozen=True)
class ProjectSnapshot:
    """Read-only view of a project: its manifest and the paths of its artifacts.

    Job workers use this. It never writes to the project directory.
    """

    directory: Path
    manifest: ProjectManifest

    def artifact_ref(self, artifact_id: str) -> ArtifactRef:
        """Return the reference of an artifact; raises ``NOT_FOUND`` when it is unknown."""
        ref = self.manifest.artifacts.get(artifact_id)
        if ref is None:
            raise CortexNavError(
                ErrorCode.NOT_FOUND,
                f"The project has no artifact {artifact_id!r}.",
                object_key(_ARTIFACT_KIND, artifact_id),
            )
        return ref

    def artifact_path(self, artifact_id: str) -> Path:
        """Return the absolute path of an artifact's file.

        Raises ``NOT_FOUND`` for an unknown id and ``ARTIFACT_MISSING`` when the file is
        not on disk.
        """
        ref = self.artifact_ref(artifact_id)
        path = self.directory / ref.relative_path
        if not path.is_file():
            raise CortexNavError(
                ErrorCode.ARTIFACT_MISSING,
                f"The file {ref.relative_path} of artifact {artifact_id} is missing.",
                object_key(_ARTIFACT_KIND, artifact_id),
                details={"relative_path": ref.relative_path},
            )
        return path


def read_project(directory: Path | str) -> ProjectSnapshot:
    """Read a project without changing anything on disk and without checking artifacts."""
    directory = Path(directory)
    return ProjectSnapshot(directory=directory, manifest=_load(directory).manifest)


# --------------------------------------------------------------------------------------
# Lineage
# --------------------------------------------------------------------------------------


class LineageInput(CoreModel):
    """One input of a stored result: the revision used and the revision stored now.

    ``current_revision`` is 0 when the input no longer exists and ``None`` when the key
    does not name anything this project keeps revisions for. ``changed`` is true when the
    input is known and differs from the revision that was used.
    """

    key: Text
    used_revision: Count
    current_revision: Count | None
    changed: bool


class LineageReport(CoreModel):
    """Where a stored object came from and whether it is still current."""

    object_key: Text
    revision: Count
    job_id: Identifier | None
    parameters: dict[str, JsonValue]
    inputs: tuple[LineageInput, ...]
    artifact_ids: tuple[Identifier, ...]
    inputs_changed: bool
    valid: bool
    invalid_reason: str | None
    available: bool


def _known_revision(manifest: ProjectManifest, key: str) -> int | None:
    """Current revision of ``key``; ``None`` when the key is outside the revision maps."""
    if key in manifest.collection_revisions:
        return manifest.collection_revisions[key]
    kind = key.partition(":")[0]
    if kind == _ARTIFACT_KIND or kind in _SPEC_BY_KIND:
        return manifest.revision_of(key)
    return None


def _plan_inputs(plan: RobotPlan) -> dict[str, int]:
    snapshot = plan.snapshot
    inputs = {
        object_key("target", snapshot.target_id): snapshot.target_revision,
        object_key("volume", snapshot.volume_id): snapshot.volume_revision,
        object_key(
            "point_registration", snapshot.point_registration_id
        ): snapshot.point_registration_version,
        object_key(
            "camera_calibration", snapshot.camera_calibration_id
        ): snapshot.camera_calibration_version,
        object_key(
            "board_calibration", snapshot.board_calibration_id
        ): snapshot.board_calibration_version,
        object_key("tool_calibration", snapshot.tool_calibration_id): (
            snapshot.tool_calibration_version
        ),
    }
    if snapshot.image_registration_id is not None and (
        snapshot.image_registration_version is not None
    ):
        inputs[object_key("image_registration", snapshot.image_registration_id)] = (
            snapshot.image_registration_version
        )
    return inputs


def _derived_lineage(key: str, obj: CoreModel, now_utc: str) -> Lineage | None:
    """Build the lineage a result object already describes about itself."""
    if isinstance(obj, PointRegistrationResult):
        return Lineage(
            object_key=key,
            input_revisions=dict(obj.input_revisions),
            parameters=obj.parameters.model_dump(mode="json"),
            job_id=obj.job_id,
            recorded_utc=now_utc,
        )
    if isinstance(obj, ImageRegistrationResult):
        return Lineage(
            object_key=key,
            input_revisions=dict(obj.input_revisions),
            parameters=obj.parameters.model_dump(mode="json"),
            job_id=obj.job_id,
            artifact_ids=tuple(dict.fromkeys(obj.artifact_ids.values())),
            recorded_utc=now_utc,
        )
    if isinstance(obj, ReportRecord):
        return Lineage(
            object_key=key,
            input_revisions=dict(obj.input_revisions),
            parameters=dict(obj.parameters),
            job_id=obj.job_id,
            artifact_ids=tuple(dict.fromkeys(obj.artifact_ids.values())),
            recorded_utc=now_utc,
        )
    if isinstance(obj, Volume):
        return Lineage(
            object_key=key,
            parameters={
                "import_policy": obj.import_policy.model_dump(mode="json"),
                "source_format": obj.source_format.value,
                "data_origin": obj.data_origin.value,
            },
            artifact_ids=(obj.artifact.id,),
            recorded_utc=now_utc,
        )
    if isinstance(obj, RobotPlan):
        artifact_ids = () if obj.trajectory_artifact_id is None else (obj.trajectory_artifact_id,)
        return Lineage(
            object_key=key,
            input_revisions=_plan_inputs(obj),
            parameters={
                "validity_policy": obj.validity_policy.model_dump(mode="json"),
                "scene_revision": obj.snapshot.scene_revision,
            },
            job_id=obj.job_id,
            artifact_ids=artifact_ids,
            recorded_utc=now_utc,
        )
    return None


# --------------------------------------------------------------------------------------
# Editing
# --------------------------------------------------------------------------------------


def _without_revisions(pair: FiducialPair) -> dict[str, Any]:
    """A fiducial pair's content with every revision counter left out."""
    return pair.model_dump(
        exclude={"revision": True, "image_point": {"revision"}, "phantom_point": {"revision"}}
    )


def _revised_point(old: Point | None, new: Point) -> int:
    """Revision of a pair's point: kept while its content is the same, otherwise advanced."""
    if old is None or old.id != new.id:
        return 1
    same = old.model_dump(exclude={"revision"}) == new.model_dump(exclude={"revision"})
    return old.revision if same else old.revision + 1


def _revised_pair(old: FiducialPair | None, new: FiducialPair, revision: int) -> FiducialPair:
    """Return ``new`` carrying ``revision`` and the right revisions on its two points."""
    image_revision = _revised_point(None if old is None else old.image_point, new.image_point)
    phantom_revision = _revised_point(None if old is None else old.phantom_point, new.phantom_point)
    return new.updated(
        revision=revision,
        image_point={**new.image_point.model_dump(), "revision": image_revision},
        phantom_point={**new.phantom_point.model_dump(), "revision": phantom_revision},
    )


class ManifestEditor:
    """Collects the edits of one atomic save.

    Obtain one through :meth:`ProjectStore.apply`. Every mutating method takes the revision
    the caller based its edit on (0 for an object that must not exist yet) and raises
    ``CortexNavError(REVISION_CONFLICT)`` when the stored revision differs. Nothing reaches
    disk until the function passed to ``apply`` returns; if it raises, every edit is dropped
    and artifacts committed through this editor are removed again.
    """

    def __init__(self, directory: Path, base: ProjectManifest, now_utc: str) -> None:
        self._directory = directory
        self._base = base
        self._now = now_utc
        self._name = base.name
        self._collections: dict[str, dict[str, CoreModel]] = {
            spec.name: dict(getattr(base, spec.name)) for spec in _COLLECTIONS
        }
        self._tracking = base.tracking
        self._collection_revisions = dict(base.collection_revisions)
        self._object_revisions = dict(base.object_revisions)
        self._artifacts = dict(base.artifacts)
        self._lineage = dict(base.lineage)
        self._invalidations = dict(base.invalidations)
        self._changes: list[Change] = []
        self._touched = False
        self._created_files: list[Path] = []

    # ------------------------------------------------------------------ reading

    @property
    def now_utc(self) -> str:
        """The UTC display timestamp this edit will be saved with."""
        return self._now

    @property
    def changes(self) -> tuple[Change, ...]:
        """The object changes made so far, in order."""
        return tuple(self._changes)

    @property
    def touched(self) -> bool:
        """True once anything at all would be saved."""
        return self._touched

    def revision_of(self, key: str) -> int:
        """Return the revision behind ``key`` as edited so far (0 when absent)."""
        if key in self._collection_revisions:
            return self._collection_revisions[key]
        kind, _, object_id = key.partition(":")
        if kind == _ARTIFACT_KIND:
            return 1 if object_id in self._artifacts else 0
        spec = _SPEC_BY_KIND.get(kind)
        if spec is None or object_id not in self._collections[spec.name]:
            return 0
        return self._object_revisions[key]

    def get(self, key: str) -> CoreModel | None:
        """Return the object behind an object key as edited so far, or ``None``."""
        kind, _, object_id = key.partition(":")
        if kind == _ARTIFACT_KIND:
            return self._artifacts.get(object_id)
        spec = _SPEC_BY_KIND.get(kind)
        return None if spec is None else self._collections[spec.name].get(object_id)

    def objects(self, collection: str) -> Mapping[str, CoreModel]:
        """Return a collection as edited so far, by object id."""
        return dict(self._collections[self._collection_spec(collection).name])

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _collection_spec(collection: str) -> _CollectionSpec:
        spec = _SPEC_BY_NAME.get(collection)
        if spec is None:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"{collection!r} is not a project collection; the collections are "
                f"{', '.join(COLLECTION_NAMES)}.",
                "collection",
            )
        return spec

    @staticmethod
    def _kind_spec(kind: str) -> _CollectionSpec:
        spec = _SPEC_BY_KIND.get(kind)
        if spec is None:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"{kind!r} is not a kind of project object; the kinds are "
                f"{', '.join(sorted(_SPEC_BY_KIND))}.",
                "object_key",
            )
        return spec

    @staticmethod
    def _require_revision(key: str, expected: int, current: int) -> None:
        if expected == current:
            return
        if expected == 0:
            message = f"{key} already exists at revision {current}; it cannot be created again."
        elif current == 0:
            message = f"{key} does not exist, but the edit was made against revision {expected}."
        else:
            message = (
                f"{key} is at revision {current}, but the edit was made against revision "
                f"{expected}."
            )
        raise CortexNavError(
            ErrorCode.REVISION_CONFLICT,
            message,
            key,
            details={"expected_revision": expected, "current_revision": current},
        )

    def _bump(self, collection: str) -> None:
        self._collection_revisions[collection] += 1
        self._touched = True

    def _record(self, key: str, kind: ChangeKind, old: int, new: int) -> None:
        self._changes.append(Change(key=key, kind=kind, old_revision=old, new_revision=new))

    def _require_volume(self, volume_id: str, owner: str, frame: str | None) -> None:
        volume = self._collections["volumes"].get(volume_id)
        if not isinstance(volume, Volume):
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"{owner} names the volume {volume_id!r}, which is not in the project.",
                object_key("volume", volume_id),
                action="Import the volume first, or correct the volume id.",
            )
        if frame is not None and volume.frame != frame:
            raise CortexNavError(
                ErrorCode.FRAME_MISMATCH,
                f"{owner} is expressed in {frame!r}, but its volume {volume_id!r} lives in "
                f"{volume.frame!r}.",
                owner,
            )

    def _check_point(self, point: Point, owner: str) -> None:
        if point.source_volume_id is not None:
            self._require_volume(point.source_volume_id, owner, point.frame)
            return
        moving_volume_id = frame_volume_id(point.frame)
        if moving_volume_id is not None:
            self._require_volume(moving_volume_id, owner, point.frame)

    def _check_references(self, key: str, obj: CoreModel) -> None:
        if isinstance(obj, Target):
            self._check_point(obj, key)
        elif isinstance(obj, FiducialPair):
            self._check_point(obj.image_point, f"{key}.image_point")

    # ------------------------------------------------------------------ objects

    def put(self, obj: M, *, expected_revision: int) -> M:
        """Store ``obj`` in its collection and return it with its new revision.

        ``expected_revision`` is 0 to create the object and its current revision to replace
        it. The stored object's own ``revision`` or ``version`` field is set by the
        project: one more than the last revision this id ever had.

        Raises ``REVISION_CONFLICT`` on a mismatch, ``INVALID_INPUT`` for an object of a
        type the project does not store or one that names a missing volume, and
        ``FRAME_MISMATCH`` for a point whose frame is not its volume's frame.
        """
        spec = _SPEC_BY_MODEL.get(type(obj))
        if spec is None:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"A project does not store objects of type {type(obj).__name__}.",
                "object",
            )
        object_id = cast(str, obj.id)  # type: ignore[attr-defined]
        key = object_key(spec.kind, object_id)
        collection = self._collections[spec.name]
        existing = collection.get(object_id)
        current = 0 if existing is None else self._object_revisions[key]
        self._require_revision(key, expected_revision, current)
        self._check_references(key, obj)
        revision = self._object_revisions.get(key, 0) + 1
        stored: CoreModel = obj
        if isinstance(obj, FiducialPair):
            previous = existing if isinstance(existing, FiducialPair) else None
            stored = _revised_pair(previous, obj, revision)
        elif spec.revision_field is not None and getattr(obj, spec.revision_field) != revision:
            stored = obj.updated(**{spec.revision_field: revision})
        collection[object_id] = stored
        self._object_revisions[key] = revision
        self._invalidations.pop(key, None)
        self._lineage.pop(key, None)
        derived = _derived_lineage(key, stored, self._now)
        if derived is not None:
            self._lineage[key] = derived
        self._bump(spec.name)
        self._record(
            key, ChangeKind.CREATED if existing is None else ChangeKind.UPDATED, current, revision
        )
        return cast(M, stored)

    def remove(self, key: str, *, expected_revision: int) -> None:
        """Delete the object behind an object key.

        Its last revision stays recorded, so the id continues from there if it is used
        again. Raises ``NOT_FOUND`` when there is no such object and ``REVISION_CONFLICT``
        on a mismatch.
        """
        kind, object_id = split_object_key(key)
        spec = self._kind_spec(kind)
        collection = self._collections[spec.name]
        if object_id not in collection:
            raise CortexNavError(
                ErrorCode.NOT_FOUND, f"The project has no {kind} {object_id!r}.", key
            )
        current = self._object_revisions[key]
        self._require_revision(key, expected_revision, current)
        del collection[object_id]
        self._invalidations.pop(key, None)
        self._lineage.pop(key, None)
        self._bump(spec.name)
        self._record(key, ChangeKind.REMOVED, current, current)

    def replace_fiducials(
        self, pairs: Sequence[FiducialPair], *, expected_revision: int
    ) -> tuple[FiducialPair, ...]:
        """Replace the whole set of fiducial correspondences.

        ``expected_revision`` is the revision of the ``fiducials`` collection the caller
        last saw. A pair whose content is unchanged keeps its revision; a changed pair
        advances by one; a pair that is left out is deleted. Sending the stored set again
        changes nothing. Returns the stored pairs in the given order.

        Raises ``REVISION_CONFLICT`` on a mismatch and ``INVALID_INPUT`` for duplicate ids.
        """
        current = self._collection_revisions["fiducials"]
        self._require_revision("fiducials", expected_revision, current)
        seen: set[str] = set()
        for pair in pairs:
            if pair.id in seen:
                raise CortexNavError(
                    ErrorCode.INVALID_INPUT,
                    f"The fiducial pair id {pair.id!r} appears more than once.",
                    object_key("fiducial_pair", pair.id),
                )
            seen.add(pair.id)
        collection = self._collections["fiducials"]
        result: dict[str, CoreModel] = {}
        changed = list(collection) != [pair.id for pair in pairs]
        for pair in pairs:
            key = object_key("fiducial_pair", pair.id)
            old = collection.get(pair.id)
            if isinstance(old, FiducialPair) and _without_revisions(old) == _without_revisions(
                pair
            ):
                result[pair.id] = old
                continue
            self._check_references(key, pair)
            previous = old if isinstance(old, FiducialPair) else None
            old_revision = 0 if previous is None else self._object_revisions[key]
            revision = self._object_revisions.get(key, 0) + 1
            result[pair.id] = _revised_pair(previous, pair, revision)
            self._object_revisions[key] = revision
            self._invalidations.pop(key, None)
            self._record(
                key,
                ChangeKind.CREATED if previous is None else ChangeKind.UPDATED,
                old_revision,
                revision,
            )
            changed = True
        for object_id in collection:
            if object_id not in result:
                key = object_key("fiducial_pair", object_id)
                revision = self._object_revisions[key]
                self._invalidations.pop(key, None)
                self._record(key, ChangeKind.REMOVED, revision, revision)
        if changed:
            self._collections["fiducials"] = result
            self._bump("fiducials")
        return tuple(cast(FiducialPair, result[pair.id]) for pair in pairs)

    def set_tracking(
        self, configuration: TrackingConfiguration | None, *, expected_revision: int
    ) -> TrackingConfiguration | None:
        """Store or clear the tracking configuration.

        ``expected_revision`` is the ``tracking`` revision the caller last saw (0 before
        the first configuration). Raises ``REVISION_CONFLICT`` on a mismatch.
        """
        current = self._collection_revisions[TRACKING_KEY]
        self._require_revision(TRACKING_KEY, expected_revision, current)
        revision = current + 1
        stored = None if configuration is None else configuration.updated(revision=revision)
        kind = ChangeKind.REMOVED if stored is None else ChangeKind.UPDATED
        if self._tracking is None and stored is not None:
            kind = ChangeKind.CREATED
        self._tracking = stored
        self._bump(TRACKING_KEY)
        self._record(TRACKING_KEY, kind, current, revision)
        return stored

    def rename(self, name: str) -> None:
        """Change the project's display name."""
        if name != self._name:
            self._name = name
            self._touched = True

    # ------------------------------------------------------------------ artifacts

    def commit_artifact(
        self, staged: StagedArtifact, *, produced_by_job_id: str | None = None
    ) -> ArtifactRef:
        """Move a staged file into ``artifacts/`` and add it to the artifact index.

        The file must lie inside this project's ``tmp/`` directory, so the move is one
        rename on one filesystem. Content that is already stored is not stored twice: the
        existing reference is returned and the staged copy is dropped. If the stored file
        had gone missing or no longer matched its hash, the staged copy restores it.

        Raises ``INVALID_INPUT`` when the staged file is outside ``tmp/``.
        """
        temp_root = (self._directory / TMP_DIR).resolve()
        try:
            staged.path.resolve().relative_to(temp_root)
        except ValueError:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"The output {staged.path.name!r} is not inside the project's {TMP_DIR}/ "
                "directory, so it cannot be committed as an artifact.",
                "artifact.path",
            ) from None
        relative, created = _place_artifact(self._directory, staged)
        for ref in self._artifacts.values():
            if ref.relative_path == relative:
                return ref
        if created:
            self._created_files.append(self._directory / relative)
        artifact_id = self._free_artifact_id(staged.sha256)
        ref = ArtifactRef(
            id=artifact_id,
            sha256=staged.sha256,
            relative_path=relative,
            size_bytes=staged.size_bytes,
            media_type=staged.media_type,
            created_utc=self._now,
            produced_by_job_id=produced_by_job_id,
        )
        self._artifacts[artifact_id] = ref
        self._touched = True
        return ref

    def _free_artifact_id(self, sha256: str) -> str:
        candidate = f"art_{sha256[:16]}"
        suffix = 1
        while candidate in self._artifacts:
            suffix += 1
            candidate = f"art_{sha256[:16]}-{suffix}"
        return candidate

    # ------------------------------------------------------------------ lineage, validity

    def record_lineage(
        self,
        key: str,
        *,
        input_revisions: Mapping[str, int],
        parameters: Mapping[str, JsonValue],
        job_id: str | None = None,
        artifact_ids: Sequence[str] = (),
    ) -> Lineage:
        """Record what the stored object or artifact behind ``key`` was made from.

        Raises ``NOT_FOUND`` when nothing is stored under ``key``.
        """
        if self.revision_of(key) == 0:
            raise CortexNavError(
                ErrorCode.NOT_FOUND, f"Nothing is stored under {key!r} to record lineage for.", key
            )
        lineage = Lineage(
            object_key=key,
            input_revisions=dict(input_revisions),
            parameters=dict(parameters),
            job_id=job_id,
            artifact_ids=tuple(artifact_ids),
            recorded_utc=self._now,
        )
        self._lineage[key] = lineage
        self._touched = True
        return lineage

    def mark_invalid(self, key: str, reason: str, *, caused_by: str | None = None) -> Invalidation:
        """Mark the stored object behind ``key`` invalid, with the reason.

        A transform is also stored with ``valid=False`` and a robot plan with its
        ``invalidated_reason``, so code that reads those objects alone sees the mark. A
        mark that is already present is kept as it is: the first reason stands. The mark
        is cleared when a new revision of the object is stored.

        Raises ``NOT_FOUND`` when there is no such object.
        """
        kind, object_id = split_object_key(key)
        spec = self._kind_spec(kind)
        obj = self._collections[spec.name].get(object_id)
        if obj is None:
            raise CortexNavError(
                ErrorCode.NOT_FOUND, f"The project has no {kind} {object_id!r}.", key
            )
        present = self._invalidations.get(key)
        if present is not None:
            return present
        if isinstance(obj, Transform) and obj.valid:
            self._collections[spec.name][object_id] = obj.invalidated(reason)
        elif isinstance(obj, RobotPlan) and obj.invalidated_reason is None:
            self._collections[spec.name][object_id] = obj.updated(invalidated_reason=reason)
        mark = Invalidation(
            object_key=key,
            object_revision=self._object_revisions[key],
            reason=reason,
            caused_by=caused_by,
            marked_utc=self._now,
        )
        self._invalidations[key] = mark
        self._touched = True
        return mark

    # ------------------------------------------------------------------ results

    def build(self) -> ProjectManifest:
        """Return the manifest these edits produce.

        Raises ``CortexNavError(INVALID_INPUT)`` when the edits would leave the manifest
        inconsistent, for example an object that refers to an artifact that is not indexed.
        """
        if not self._touched:
            return self._base
        try:
            return ProjectManifest(
                schema_version=MANIFEST_SCHEMA_VERSION,
                project_id=self._base.project_id,
                name=self._name,
                created_utc=self._base.created_utc,
                updated_utc=self._now,
                generation=self._base.generation + 1,
                collection_revisions=self._collection_revisions,
                object_revisions=self._object_revisions,
                tracking=self._tracking,
                artifacts=self._artifacts,
                lineage={
                    key: value for key, value in self._lineage.items() if self.revision_of(key) > 0
                },
                invalidations=self._invalidations,
                **cast(Any, self._collections),
            )
        except ValidationError as exc:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"The edit would leave the project inconsistent: {_first_validation_problem(exc)}.",
                f"project:{self._base.project_id}",
            ) from exc

    def discard_created_files(self) -> None:
        """Remove the artifact files this editor created; used when its save did not happen."""
        for path in self._created_files:
            with contextlib.suppress(OSError):
                path.unlink()
        self._created_files.clear()


# --------------------------------------------------------------------------------------
# The store
# --------------------------------------------------------------------------------------


class SaveReport(CoreModel):
    """What a checkpoint wrote: the manifest's generation, hash, size and the time it took."""

    project_id: Identifier
    generation: Count
    manifest_sha256: Sha256Hex
    manifest_size_bytes: Count
    duration_s: float
    saved_utc: UtcTimestamp


class ProjectStore:
    """A project directory opened for reading and writing.

    All edits go through :meth:`apply`, which saves them in one atomic manifest write. The
    store is safe to share between threads. Two processes may open the same directory, but
    a save is refused with ``REVISION_CONFLICT`` when another process has saved since this
    store last read the manifest.
    """

    def __init__(
        self,
        directory: Path,
        manifest: ProjectManifest,
        *,
        disk_digest: str | None,
        invalidation_rule: InvalidationRule | None = None,
    ) -> None:
        self._directory = directory
        self._manifest = manifest
        self._disk_digest = disk_digest
        self._rule = invalidation_rule
        self._lock = threading.RLock()
        self._integrity = IntegrityReport(
            mode=VerifyMode.NONE,
            checked_utc=manifest.updated_utc,
            artifact_count=len(manifest.artifacts),
        )

    # ------------------------------------------------------------------ construction

    @classmethod
    def create(
        cls,
        directory: Path | str,
        *,
        name: str,
        project_id: str | None = None,
        now_utc: str | None = None,
        invalidation_rule: InvalidationRule | None = None,
    ) -> ProjectStore:
        """Create a new, empty project in ``directory``.

        The directory is created when it is absent and must otherwise be empty.
        ``project_id`` defaults to a new ``prj_`` identifier.

        Raises ``CortexNavError(INVALID_STATE)`` when the directory already holds files.
        """
        directory = Path(directory)
        if directory.exists() and any(directory.iterdir()):
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"The directory {directory} is not empty, so a new project cannot be created "
                "in it.",
                "project_directory",
                action="Choose an empty or new directory, or open the existing project.",
            )
        now = utc_now_iso() if now_utc is None else now_utc
        try:
            manifest = ProjectManifest(
                schema_version=MANIFEST_SCHEMA_VERSION,
                project_id=project_id or f"prj_{uuid.uuid4().hex[:12]}",
                name=name,
                created_utc=now,
                updated_utc=now,
                collection_revisions=dict.fromkeys((*COLLECTION_NAMES, TRACKING_KEY), 0),
            )
        except ValidationError as exc:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"The project cannot be created: {_first_validation_problem(exc)}.",
                "project",
            ) from exc
        for part in (directory, directory / ARTIFACTS_DIR, directory / TMP_DIR):
            part.mkdir(parents=True, exist_ok=True)
        store = cls(directory, manifest, disk_digest=None, invalidation_rule=invalidation_rule)
        store._write(manifest)
        return store

    @classmethod
    def open(
        cls,
        directory: Path | str,
        *,
        verify: VerifyMode = VerifyMode.HASH,
        invalidation_rule: InvalidationRule | None = None,
    ) -> ProjectStore:
        """Open an existing project and check its artifacts.

        The project opens even when artifacts are missing or damaged; :attr:`integrity`
        lists each one with the objects that depend on it. A manifest of an older schema is
        migrated and saved, keeping the original as ``manifest.schema-<n>.json``. When
        ``manifest.json`` is unreadable the previous generation is restored from
        ``manifest.json.bak`` and the report says so.

        Raises ``NOT_FOUND`` when the directory is not a project and ``INVALID_INPUT`` when
        its manifest is from a newer schema or is not valid.
        """
        directory = Path(directory)
        loaded = _load(directory)
        digest = (
            None if loaded.disk_bytes is None else hashlib.sha256(loaded.disk_bytes).hexdigest()
        )
        store = cls(
            directory, loaded.manifest, disk_digest=digest, invalidation_rule=invalidation_rule
        )
        for part in (directory / ARTIFACTS_DIR, directory / TMP_DIR):
            part.mkdir(exist_ok=True)
        _remove_stale_temporaries(directory)
        if loaded.migrated_from_schema is not None:
            original = directory / MANIFEST_FILE
            kept = directory / f"manifest.schema-{loaded.migrated_from_schema}.json"
            if original.is_file() and not kept.exists():
                _write_atomic(kept, original.read_bytes(), backup=None)
        if loaded.recovered_from_backup:
            unreadable = directory / MANIFEST_FILE
            if unreadable.is_file():
                os.replace(unreadable, directory / f"{MANIFEST_FILE}.unreadable")
        if loaded.disk_bytes is None:
            # After a recovery the backup is the only good copy, so it is left untouched.
            store._write(
                loaded.manifest, check_disk=False, keep_backup=not loaded.recovered_from_backup
            )
        store._integrity = _check_integrity(
            directory,
            loaded.manifest,
            verify,
            recovered_from_backup=loaded.recovered_from_backup,
            migrated_from_schema=loaded.migrated_from_schema,
        )
        return store

    # ------------------------------------------------------------------ reading

    @property
    def directory(self) -> Path:
        """The project directory."""
        return self._directory

    @property
    def manifest(self) -> ProjectManifest:
        """The manifest as last saved. It is immutable; edits produce a new one."""
        return self._manifest

    @property
    def project_id(self) -> str:
        """The project's identifier."""
        return self._manifest.project_id

    @property
    def integrity(self) -> IntegrityReport:
        """The result of the most recent artifact check."""
        return self._integrity

    @property
    def temp_root(self) -> Path:
        """The project's ``tmp/`` directory."""
        return self._directory / TMP_DIR

    def snapshot(self) -> ProjectSnapshot:
        """Return a read-only view of the project as last saved."""
        return ProjectSnapshot(directory=self._directory, manifest=self._manifest)

    def verify(self, mode: VerifyMode = VerifyMode.HASH) -> IntegrityReport:
        """Check the artifacts again and remember the result as :attr:`integrity`."""
        with self._lock:
            previous = self._integrity
            self._integrity = _check_integrity(
                self._directory,
                self._manifest,
                mode,
                recovered_from_backup=previous.recovered_from_backup,
                migrated_from_schema=previous.migrated_from_schema,
            )
            return self._integrity

    def is_available(self, key: str) -> bool:
        """False when the last artifact check found a file ``key`` depends on missing or damaged."""
        return key not in self._integrity.unavailable_objects

    def artifact_ref(self, artifact_id: str) -> ArtifactRef:
        """Return the reference of an artifact; raises ``NOT_FOUND`` when it is unknown."""
        return self.snapshot().artifact_ref(artifact_id)

    def artifact_path(self, artifact_id: str) -> Path:
        """Return the absolute path of an artifact's file.

        Raises ``NOT_FOUND`` for an unknown id and ``ARTIFACT_MISSING`` when the file is
        not on disk.
        """
        return self.snapshot().artifact_path(artifact_id)

    def read_artifact(self, artifact_id: str, *, max_bytes: int | None = None) -> bytes:
        """Return an artifact's bytes after checking them against the recorded hash.

        Raises ``NOT_FOUND``, ``ARTIFACT_MISSING``, ``ARTIFACT_CORRUPTED`` when the content
        does not match its hash, and ``INVALID_INPUT`` when the artifact is larger than
        ``max_bytes``.
        """
        ref = self.artifact_ref(artifact_id)
        key = object_key(_ARTIFACT_KIND, artifact_id)
        if max_bytes is not None and ref.size_bytes > max_bytes:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"Artifact {artifact_id} is {ref.size_bytes} bytes, more than the "
                f"{max_bytes} bytes that can be read in one piece.",
                key,
                action="Read the file from disk at the path given in the artifact's metadata.",
                details={"size_bytes": ref.size_bytes, "max_bytes": max_bytes},
            )
        data = self.artifact_path(artifact_id).read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != ref.sha256:
            raise CortexNavError(
                ErrorCode.ARTIFACT_CORRUPTED,
                f"The file {ref.relative_path} of artifact {artifact_id} no longer matches its "
                "recorded SHA-256.",
                key,
                details={"expected_sha256": ref.sha256, "actual_sha256": actual},
            )
        return data

    def lineage(self, key: str) -> LineageReport:
        """Report what the object behind ``key`` was made from and whether it is current.

        Raises ``NOT_FOUND`` when nothing is stored under ``key``.
        """
        manifest = self._manifest
        revision = manifest.revision_of(key)
        if revision == 0:
            raise CortexNavError(ErrorCode.NOT_FOUND, f"Nothing is stored under {key!r}.", key)
        record = manifest.lineage.get(key)
        inputs: list[LineageInput] = []
        if record is not None:
            for input_key, used in record.input_revisions.items():
                current = _known_revision(manifest, input_key)
                inputs.append(
                    LineageInput(
                        key=input_key,
                        used_revision=used,
                        current_revision=current,
                        changed=current is not None and current != used,
                    )
                )
        mark = manifest.invalidations.get(key)
        return LineageReport(
            object_key=key,
            revision=revision,
            job_id=None if record is None else record.job_id,
            parameters={} if record is None else dict(record.parameters),
            inputs=tuple(inputs),
            artifact_ids=() if record is None else record.artifact_ids,
            inputs_changed=any(item.changed for item in inputs),
            valid=mark is None,
            invalid_reason=None if mark is None else mark.reason,
            available=self.is_available(key),
        )

    # ------------------------------------------------------------------ writing

    def _write(
        self, manifest: ProjectManifest, *, check_disk: bool = True, keep_backup: bool = True
    ) -> tuple[str, int]:
        """Save ``manifest`` atomically and adopt it. Returns its hash and size in bytes.

        A failure before the rename leaves the disk and this store on the old manifest. If
        the save is interrupted after the rename, the store adopts the new manifest, so that
        memory and disk always agree.
        """
        data = (manifest.model_dump_json(indent=2) + "\n").encode("utf-8")
        digest = hashlib.sha256(data).hexdigest()
        path = self._directory / MANIFEST_FILE
        backup = self._directory / MANIFEST_BACKUP_FILE if keep_backup else None
        project = f"project:{manifest.project_id}"

        def adopt_if_in_place() -> None:
            try:
                in_place = hashlib.sha256(path.read_bytes()).hexdigest() == digest
            except OSError:
                in_place = False
            if in_place:
                self._manifest = manifest
                self._disk_digest = digest

        try:
            with _directory_lock(self._directory):
                if check_disk and self._disk_digest is not None:
                    on_disk = path.read_bytes() if path.is_file() else b""
                    if hashlib.sha256(on_disk).hexdigest() != self._disk_digest:
                        raise CortexNavError(
                            ErrorCode.REVISION_CONFLICT,
                            "The project manifest on disk was changed by another process "
                            "since it was read here.",
                            project,
                            action="Reopen the project and apply the edit to its current state.",
                        )
                try:
                    _write_atomic(path, data, backup=backup)
                except BaseException:
                    adopt_if_in_place()
                    raise
                self._manifest = manifest
                self._disk_digest = digest
                _fsync_directory(self._directory)
        except OSError as exc:
            raise CortexNavError(
                ErrorCode.INTERNAL,
                f"The project manifest could not be saved ({exc.strerror or type(exc).__name__}).",
                project,
                recoverable=True,
                action="Check free disk space and the permissions of the project directory, "
                "then try again.",
                details={"errno": exc.errno},
            ) from exc
        return digest, len(data)

    def apply(self, edit: Callable[[ManifestEditor], T], *, now_utc: str | None = None) -> T:
        """Run ``edit`` against a fresh :class:`ManifestEditor` and save its edits at once.

        Either every edit made by the function is saved in one atomic manifest write, or
        none is: if the function raises, or the save fails, the project stays as it was and
        artifact files committed by the function are removed. When an invalidation rule is
        installed it is called with the changes, and the dependants it names are marked
        invalid in the same save. Returns what ``edit`` returned.
        """
        with self._lock:
            editor = ManifestEditor(
                self._directory, self._manifest, utc_now_iso() if now_utc is None else now_utc
            )
            manifest: ProjectManifest | None = None
            try:
                result = edit(editor)
                manifest = editor.build()
                if self._rule is not None and editor.changes:
                    for request in self._rule(manifest, editor.changes):
                        if editor.get(request.key) is not None:
                            editor.mark_invalid(
                                request.key, request.reason, caused_by=request.caused_by
                            )
                    manifest = editor.build()
                if editor.touched:
                    self._write(manifest)
            except BaseException:
                # A failure after the rename (the directory sync) leaves the new manifest in
                # place and adopted; its artifact files must then stay.
                if self._manifest is not manifest:
                    editor.discard_created_files()
                raise
            return result

    def checkpoint(self) -> SaveReport:
        """Write the current manifest to disk again, atomically, and report what was written.

        Every edit is already saved when :meth:`apply` returns; a checkpoint confirms the
        state on disk and measures the save.
        """
        with self._lock:
            started = monotonic_ns()
            digest, size = self._write(self._manifest)
            return SaveReport(
                project_id=self._manifest.project_id,
                generation=self._manifest.generation,
                manifest_sha256=digest,
                manifest_size_bytes=size,
                duration_s=ns_to_s(monotonic_ns() - started),
                saved_utc=utc_now_iso(),
            )

    def artifact_writer(self, *, extension: str, media_type: str) -> ArtifactWriter:
        """Return a writer for a new artifact under ``tmp/``; it hashes while it writes."""
        return ArtifactWriter(
            self.temp_root / _STAGING_DIR, extension=extension, media_type=media_type
        )

    def add_artifact(
        self,
        data: bytes,
        *,
        extension: str,
        media_type: str,
        produced_by_job_id: str | None = None,
    ) -> ArtifactRef:
        """Store ``data`` as an artifact in one step and return its reference."""
        with self.artifact_writer(extension=extension, media_type=media_type) as writer:
            writer.write(data)
        staged = writer.finish()
        return self.apply(
            lambda editor: editor.commit_artifact(staged, produced_by_job_id=produced_by_job_id)
        )

    def remove_temp(self, relative: str | None = None) -> None:
        """Delete ``tmp/<relative>``, or everything under ``tmp/`` when no path is given.

        Raises ``CortexNavError(INVALID_INPUT)`` when ``relative`` leaves ``tmp/``.
        """
        root = self.temp_root.resolve()
        if relative is None:
            for entry in root.iterdir() if root.is_dir() else ():
                _remove_tree(entry)
            return
        target = (root / relative).resolve()
        if target == root or root not in target.parents:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"{relative!r} is not a path inside the project's {TMP_DIR}/ directory.",
                "temp_path",
            )
        _remove_tree(target)

    # ------------------------------------------------------------------ convenience

    def put(self, obj: M, *, expected_revision: int) -> M:
        """Store one object; see :meth:`ManifestEditor.put`."""
        return self.apply(lambda editor: editor.put(obj, expected_revision=expected_revision))

    def remove(self, key: str, *, expected_revision: int) -> None:
        """Delete one object; see :meth:`ManifestEditor.remove`."""
        self.apply(lambda editor: editor.remove(key, expected_revision=expected_revision))

    def replace_fiducials(
        self, pairs: Sequence[FiducialPair], *, expected_revision: int
    ) -> tuple[FiducialPair, ...]:
        """Replace the fiducial correspondences; see :meth:`ManifestEditor.replace_fiducials`."""
        return self.apply(
            lambda editor: editor.replace_fiducials(pairs, expected_revision=expected_revision)
        )

    def mark_invalid(self, key: str, reason: str, *, caused_by: str | None = None) -> Invalidation:
        """Mark one stored result invalid; see :meth:`ManifestEditor.mark_invalid`."""
        return self.apply(lambda editor: editor.mark_invalid(key, reason, caused_by=caused_by))


def _remove_tree(path: Path) -> None:
    """Delete a file or a directory tree, including read-only entries inside it."""
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
        return
    if not path.exists():
        return

    def retry_writable(function: Callable[..., Any], failed: str, _info: object) -> None:
        os.chmod(os.path.dirname(failed), 0o700)
        os.chmod(failed, 0o700)
        function(failed)

    shutil.rmtree(path, onerror=retry_writable)
