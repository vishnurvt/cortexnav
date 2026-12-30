"""The navigation setup of a project: workcell, phantom design and tracking manifest.

A project records which three manifests its navigation uses. Their bytes are stored as
project artifacts, so each is named by its SHA-256, and the tracking configuration of the
project lists them. The camera and board calibrations of the tracking manifest, and their
two fixed transforms, are stored in the project's calibration and transform collections,
where they receive versions.

:func:`load_cell` reads the setup back for use. It checks every file against its recorded
hash first, so a manifest that was edited on disk is refused instead of being used.

Lengths are metres and angles radians throughout; ``T_A_from_B`` maps B into A.
"""

from __future__ import annotations

import hashlib
import os
import threading
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Final, Protocol

from pydantic import JsonValue

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.geometry import PhantomSurfaces
from mri_robot_core.models import ArtifactRef, CoreModel
from mri_robot_core.phantom_spec import PhantomSpec, load_phantom_spec
from mri_robot_core.project import (
    TRACKING_KEY,
    ManifestEditor,
    ProjectManifest,
    StagedArtifact,
    TrackingConfiguration,
    object_key,
)
from mri_robot_core.workcell import Workcell, load_workcell, tracking_geometry
from mri_robot_tracking.manifest import TrackingManifest, load_tracking_manifest

__all__ = [
    "ROLES",
    "ROLE_PHANTOM",
    "ROLE_TRACKING",
    "ROLE_WORKCELL",
    "SETUP_KEY",
    "Cell",
    "CellCache",
    "ManifestFile",
    "ProjectView",
    "default_manifest_file",
    "install_setup",
    "load_cell",
    "read_manifest_file",
    "setup_of",
]

ROLE_WORKCELL: Final = "workcell"
ROLE_PHANTOM: Final = "phantom"
ROLE_TRACKING: Final = "tracking_manifest"
ROLES: Final = (ROLE_WORKCELL, ROLE_PHANTOM, ROLE_TRACKING)
"""The three manifests of a navigation setup, in the order they are stored."""

SETUP_KEY: Final = "navigation_setup"
"""Key of the setup record inside the project's tracking configuration settings."""

_DEFAULT_FILES: Final = {
    ROLE_WORKCELL: "workcell_default.json",
    ROLE_PHANTOM: "phantom_default.json",
    ROLE_TRACKING: "tracking_default.json",
}
_OVERRIDE_VARIABLES: Final = {
    ROLE_WORKCELL: "CORTEXNAV_WORKCELL_MANIFEST",
    ROLE_PHANTOM: "CORTEXNAV_PHANTOM_MANIFEST",
    ROLE_TRACKING: "CORTEXNAV_TRACKING_MANIFEST",
}
_SOURCE_TREE_MANIFESTS: Final = Path(__file__).resolve().parents[3] / "fixtures" / "manifests"
_SETUP_ACTION: Final = (
    "Install the navigation setup with PUT /projects/{project_id}/navigation/setup."
)


class ProjectView(Protocol):
    """What reading a setup needs from a project: its manifest and its artifact files."""

    @property
    def manifest(self) -> ProjectManifest: ...

    def artifact_ref(self, artifact_id: str) -> ArtifactRef: ...

    def artifact_path(self, artifact_id: str) -> Path: ...


@dataclass(frozen=True)
class ManifestFile:
    """One manifest file chosen for a setup.

    ``origin`` is ``default`` for the installation's default manifest and ``file`` for one
    the user named. ``data`` is the file's content and ``sha256`` its hash.
    """

    role: str
    origin: str
    name: str
    data: bytes
    sha256: str


@dataclass(frozen=True)
class Cell:
    """A loaded navigation setup.

    ``workcell`` and ``phantom`` carry the tracking hardware: the camera stands in the
    workcell and the marker plate is attached to the phantom, so a collision scene built
    from them holds both. ``identity`` is the stored setup record: per role the manifest's
    id, revision, artifact id and SHA-256.
    """

    workcell: Workcell
    phantom: PhantomSurfaces
    phantom_spec: PhantomSpec
    tracking: TrackingManifest
    identity: Mapping[str, Mapping[str, JsonValue]]


# --------------------------------------------------------------------------------------
# Choosing the files
# --------------------------------------------------------------------------------------


def read_manifest_file(role: str, path: Path, *, origin: str) -> ManifestFile:
    """Read a manifest file for a setup.

    Raises ``CortexNavError(NOT_FOUND)`` when the file cannot be read.
    """
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"The {role.replace('_', ' ')} file {path.name} cannot be read: {type(exc).__name__}.",
            f"navigation_setup.{role}",
            action="Check the path of the manifest file.",
        ) from exc
    return ManifestFile(
        role=role, origin=origin, name=path.name, data=data, sha256=hashlib.sha256(data).hexdigest()
    )


def default_manifest_file(role: str, environ: Mapping[str, str] | None = None) -> ManifestFile:
    """Return the installation's default manifest for ``role``.

    The file named by the role's environment variable (``CORTEXNAV_WORKCELL_MANIFEST``,
    ``CORTEXNAV_PHANTOM_MANIFEST``, ``CORTEXNAV_TRACKING_MANIFEST``) is used when it is set;
    otherwise the file in ``fixtures/manifests`` of the source tree when that exists; and
    otherwise the copy packaged with the service.
    """
    file_name = _DEFAULT_FILES[role]
    variables = os.environ if environ is None else environ
    override = variables.get(_OVERRIDE_VARIABLES[role], "").strip()
    if override:
        return read_manifest_file(role, Path(override).expanduser(), origin="default")
    in_tree = _SOURCE_TREE_MANIFESTS / file_name
    if in_tree.is_file():
        return read_manifest_file(role, in_tree, origin="default")
    packaged = resources.files("mri_robot_service.live.defaults").joinpath(file_name)
    data = packaged.read_bytes()
    return ManifestFile(
        role=role,
        origin="default",
        name=file_name,
        data=data,
        sha256=hashlib.sha256(data).hexdigest(),
    )


# --------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Parsed:
    workcell: Workcell
    phantom_spec: PhantomSpec
    tracking: TrackingManifest


def _phantom_surfaces(spec: PhantomSpec) -> PhantomSurfaces:
    return PhantomSurfaces.ellipsoid_on_plate(
        semi_axes_m=spec.body.semi_axes_m,
        plate_size_m=spec.base_plate.size_m,
        plate_top_z_m=spec.base_plate.top_z_m,
    )


def _parse(paths: Mapping[str, Path]) -> _Parsed:
    return _Parsed(
        workcell=load_workcell(paths[ROLE_WORKCELL]),
        phantom_spec=load_phantom_spec(paths[ROLE_PHANTOM]),
        tracking=load_tracking_manifest(paths[ROLE_TRACKING]),
    )


def _equipped(parsed: _Parsed) -> tuple[Workcell, PhantomSurfaces]:
    phantom = _phantom_surfaces(parsed.phantom_spec)
    return tracking_geometry(parsed.workcell, parsed.tracking).install(parsed.workcell, phantom)


# --------------------------------------------------------------------------------------
# Storing
# --------------------------------------------------------------------------------------


def setup_of(manifest: ProjectManifest) -> dict[str, dict[str, JsonValue]] | None:
    """Return the stored setup record of a project, or ``None`` when it has none."""
    configuration = manifest.tracking
    if configuration is None:
        return None
    record = configuration.settings.get(SETUP_KEY)
    if not isinstance(record, dict):
        return None
    entries: dict[str, dict[str, JsonValue]] = {}
    for role in ROLES:
        entry = record.get(role)
        if not isinstance(entry, dict):
            return None
        entries[role] = dict(entry)
    return entries


def _same_content(stored: CoreModel | None, new: CoreModel, version_field: str) -> bool:
    if stored is None:
        return False
    return stored.model_dump(mode="json", exclude={version_field}) == new.model_dump(
        mode="json", exclude={version_field}
    )


def _store_calibration(editor: ManifestEditor, tracking: TrackingManifest) -> bool:
    """Store the calibration records and their transforms; report whether any changed.

    A calibration record gets a new version when its own content or its transform changed,
    so that everything computed with the earlier calibration can tell.
    """
    calibration = tracking.calibration
    changed = False
    for transform, kind, record in (
        (calibration.T_base_link_from_camera, "camera_calibration", calibration.camera),
        (calibration.T_marker_board_from_phantom, "board_calibration", calibration.board),
    ):
        transform_key = object_key("transform", transform.id)
        record_key = object_key(kind, record.id)
        same_transform = _same_content(editor.get(transform_key), transform, "version")
        if same_transform and _same_content(editor.get(record_key), record, "version"):
            continue
        if not same_transform:
            editor.put(transform, expected_revision=editor.revision_of(transform_key))
        editor.put(record, expected_revision=editor.revision_of(record_key))
        changed = True
    return changed


def install_setup(
    editor: ManifestEditor,
    staged: Mapping[str, StagedArtifact],
    files: Mapping[str, ManifestFile],
) -> tuple[dict[str, dict[str, JsonValue]], bool]:
    """Store a navigation setup in a project, inside one manifest save.

    ``staged`` holds the three manifest files, staged under the project's ``tmp/``
    directory, by role; ``files`` describes where each came from. The files are parsed and
    checked before anything is stored. Returns the setup record and whether the project
    changed: installing the setup a project already has changes nothing.

    Raises ``CortexNavError`` when a manifest does not validate: ``CALIBRATION_MISSING`` or
    ``CALIBRATION_INVALID`` for the tracking manifest's calibration, ``INVALID_INPUT``
    otherwise, and whatever placing the tracking hardware in the workcell reports.
    """
    parsed = _parse({role: staged[role].path for role in ROLES})
    _equipped(parsed)  # refuses a camera or plate that cannot be placed
    identities: dict[str, tuple[str, JsonValue]] = {
        ROLE_WORKCELL: (parsed.workcell.id, parsed.workcell.revision),
        ROLE_PHANTOM: (parsed.phantom_spec.id, parsed.phantom_spec.revision),
        ROLE_TRACKING: (parsed.tracking.id, None),
    }
    record: dict[str, dict[str, JsonValue]] = {}
    for role in ROLES:
        ref = editor.commit_artifact(staged[role])
        manifest_id, revision = identities[role]
        record[role] = {
            "id": manifest_id,
            "revision": revision,
            "artifact_id": ref.id,
            "sha256": ref.sha256,
            "origin": files[role].origin,
            "file_name": files[role].name,
        }
    record[ROLE_TRACKING]["calibration_sha256"] = parsed.tracking.calibration_sha256
    changed = _store_calibration(editor, parsed.tracking)
    calibration = parsed.tracking.calibration
    current = editor.build().tracking
    settings: dict[str, JsonValue] = {} if current is None else dict(current.settings)
    if (
        current is None
        or settings.get(SETUP_KEY) != record
        or current.camera_calibration_id != calibration.camera.id
        or current.board_calibration_id != calibration.board.id
    ):
        settings[SETUP_KEY] = dict(record)
        editor.set_tracking(
            TrackingConfiguration(
                camera_calibration_id=calibration.camera.id,
                board_calibration_id=calibration.board.id,
                source={} if current is None else dict(current.source),
                settings=settings,
                updated_utc=editor.now_utc,
            ),
            expected_revision=editor.revision_of(TRACKING_KEY),
        )
        changed = True
    if changed:
        _record_setup_lineage(editor, parsed.tracking, record)
    return record, changed


def _record_setup_lineage(
    editor: ManifestEditor,
    tracking: TrackingManifest,
    record: Mapping[str, Mapping[str, JsonValue]],
) -> None:
    calibration = tracking.calibration
    keys = (
        object_key("camera_calibration", calibration.camera.id),
        object_key("board_calibration", calibration.board.id),
        object_key("transform", calibration.T_base_link_from_camera.id),
        object_key("transform", calibration.T_marker_board_from_phantom.id),
    )
    editor.record_lineage(
        TRACKING_KEY,
        input_revisions={key: editor.revision_of(key) for key in keys},
        parameters={SETUP_KEY: {role: dict(entry) for role, entry in record.items()}},
        artifact_ids=tuple(str(entry["artifact_id"]) for entry in record.values()),
    )


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


def _missing_setup() -> CortexNavError:
    return CortexNavError(
        ErrorCode.CALIBRATION_MISSING,
        "The project has no navigation setup: no workcell, phantom design and tracking "
        "manifest are recorded for it.",
        SETUP_KEY,
        action=_SETUP_ACTION,
    )


def _checked_path(view: ProjectView, role: str, entry: Mapping[str, JsonValue]) -> Path:
    """Path of a setup file whose content still has the recorded hash."""
    artifact_id = str(entry.get("artifact_id"))
    recorded = str(entry.get("sha256"))
    what = role.replace("_", " ")
    affected = f"{SETUP_KEY}.{role}"
    # A tracking manifest that cannot be trusted is a calibration that cannot be trusted.
    code = ErrorCode.CALIBRATION_INVALID if role == ROLE_TRACKING else ErrorCode.ARTIFACT_CORRUPTED
    try:
        ref = view.artifact_ref(artifact_id)
        path = view.artifact_path(artifact_id)
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
    except (CortexNavError, OSError) as exc:
        detail = exc.message if isinstance(exc, CortexNavError) else type(exc).__name__
        raise CortexNavError(
            code,
            f"The stored {what} of the navigation setup cannot be read: {detail}",
            affected,
            action=_SETUP_ACTION,
            details={"artifact_id": artifact_id},
        ) from exc
    if actual != ref.sha256 or actual != recorded:
        raise CortexNavError(
            code,
            f"The stored {what} of the navigation setup does not match its recorded hash; "
            "the file was changed after it was stored.",
            affected,
            action=_SETUP_ACTION,
            details={"artifact_id": artifact_id, "recorded_sha256": recorded, "sha256": actual},
        )
    return path


def load_cell(view: ProjectView, cache: CellCache | None = None) -> Cell:
    """Load the navigation setup of a project for use.

    Every stored manifest is hashed and compared with its record before it is parsed.
    Parsed setups are kept in ``cache`` by their three hashes.

    Raises ``CortexNavError``: ``CALIBRATION_MISSING`` when the project has no setup;
    ``CALIBRATION_INVALID`` when the stored tracking manifest was changed or its calibration
    does not validate; ``ARTIFACT_CORRUPTED`` when the stored workcell or phantom design
    was changed; ``INVALID_INPUT`` when one of them does not validate.
    """
    record = setup_of(view.manifest)
    if record is None:
        raise _missing_setup()
    paths = {role: _checked_path(view, role, record[role]) for role in ROLES}
    key = tuple(str(record[role]["sha256"]) for role in ROLES)
    if cache is not None:
        hit = cache.get(key)
        if hit is not None:
            return _with_identity(hit, record)
    parsed = _parse(paths)
    workcell, phantom = _equipped(parsed)
    cell = Cell(
        workcell=workcell,
        phantom=phantom,
        phantom_spec=parsed.phantom_spec,
        tracking=parsed.tracking,
        identity=record,
    )
    if cache is not None:
        cache.put(key, cell)
    return cell


def _with_identity(cell: Cell, record: Mapping[str, Mapping[str, JsonValue]]) -> Cell:
    return Cell(
        workcell=cell.workcell,
        phantom=cell.phantom,
        phantom_spec=cell.phantom_spec,
        tracking=cell.tracking,
        identity=record,
    )


class CellCache:
    """A small cache of parsed setups, keyed by the hashes of their three files.

    Content that has the same hashes parses to the same setup, so an entry never goes
    stale. Safe to use from several threads.
    """

    def __init__(self, capacity: int = 8) -> None:
        self._capacity = capacity
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, ...], Cell] = OrderedDict()

    def get(self, key: tuple[str, ...]) -> Cell | None:
        """Return the cached setup for these hashes, or ``None``."""
        with self._lock:
            cell = self._entries.get(key)
            if cell is not None:
                self._entries.move_to_end(key)
            return cell

    def put(self, key: tuple[str, ...], cell: Cell) -> None:
        """Remember a parsed setup, dropping the least recently used beyond the capacity."""
        with self._lock:
            self._entries[key] = cell
            self._entries.move_to_end(key)
            while len(self._entries) > self._capacity:
                self._entries.popitem(last=False)
