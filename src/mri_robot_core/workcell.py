"""The simulated workcell: table, robot reach, pointer tool, thresholds and collision scene.

The workcell is loaded from a manifest (``fixtures/manifests/workcell_default.json``) and
validated. From it, a phantom pose and the phantom's surfaces, :func:`build_collision_scene`
makes the list of collision objects for the robot bridge, with a revision derived from the
content: any change to any geometry changes the revision, and nothing else does.

The camera and the marker plate that tracking uses are part of that scene.
:func:`tracking_geometry` places them from the tracking calibration and the sizes declared in
the workcell manifest.

All poses are in ``base_link``, metres. The thresholds are research-demonstration
configuration. They are not device safety specifications.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Final, Literal, Protocol

import numpy as np
from pydantic import ConfigDict, Field, ValidationError, model_validator
from typing_extensions import Self

from mri_robot_core.coordinates import (
    Matrix,
    apply_to_points,
    compose,
    invert_rigid,
    make_rigid,
    orthonormalize_rotation,
    require_rigid,
)
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.geometry import (
    DEFAULT_MESH_MAX_DEVIATION_M,
    GEOMETRY_ID_MARKER_BOARD,
    GEOMETRY_ID_TABLE,
    ApproachDirection,
    BoxSurface,
    EllipsoidSurface,
    PhantomSurfaces,
    ReachEnvelope,
    WorkspaceReport,
    check_workspace,
    compute_approach,
    transform_approach,
)
from mri_robot_core.models import (
    FRAME_BASE_LINK,
    FRAME_CAMERA,
    FRAME_MARKER_BOARD,
    FRAME_PHANTOM,
    FRAME_POINTER_TIP,
    FRAME_TOOL0,
    ApproachPose,
    BoardCalibration,
    CoreModel,
    Count,
    ErrorInfo,
    FiniteFloat,
    Identifier,
    Label,
    Matrix4x4,
    PlanValidityPolicy,
    Point,
    PositiveFloat,
    Revision,
    Sha256Hex,
    Text,
    Transform,
    Vector3,
)

__all__ = [
    "SCENE_REVISION_BITS",
    "WORKCELL_SCHEMA",
    "CameraBodyModel",
    "CameraMountModel",
    "CollisionObject",
    "CollisionScene",
    "MarkerBoardModel",
    "PointerTool",
    "ScenarioCase",
    "TrackingGeometry",
    "TrackingHardware",
    "TrackingSetup",
    "Workcell",
    "WorkcellScenario",
    "WorkcellThresholds",
    "build_collision_scene",
    "build_scenario",
    "default_workcell_path",
    "load_workcell",
    "scene_is_current",
    "tracking_geometry",
]

WORKCELL_SCHEMA: Final = "cortexnav.workcell"
"""Value of the manifest's ``schema`` field."""

SCENE_REVISION_BITS: Final = 52
"""Bits of the content hash used as the integer scene revision. Integers of this size pass
unchanged through JSON readers that store numbers as float64."""


class PointerTool(CoreModel):
    """Versioned calibration of the pointer: ``T_tool0_from_pointer_tip``, metres."""

    id: Identifier
    version: Revision
    T_tool0_from_pointer_tip: Matrix4x4
    source: Label

    @model_validator(mode="after")
    def _check(self) -> Self:
        try:
            require_rigid(self.T_tool0_from_pointer_tip, name="T_tool0_from_pointer_tip")
        except CortexNavError as exc:
            raise ValueError(exc.message) from exc
        return self

    def transform(self) -> Transform:
        """The calibration as a :class:`Transform` record."""
        return Transform(
            id="T_tool0_from_pointer_tip",
            parent_frame=FRAME_TOOL0,
            child_frame=FRAME_POINTER_TIP,
            matrix=self.T_tool0_from_pointer_tip,
            version=self.version,
            source=self.source,
            calibration_id=self.id,
        )


class WorkcellThresholds(CoreModel):
    """Limits used by the navigation rules, with a note stating what they are.

    ``monitoring_interval_s`` is how often tracking is re-examined while the robot moves.
    ``max_robot_state_age_s`` is how old the last robot state report may be before the robot
    state counts as unknown.
    """

    status: Text
    policy: PlanValidityPolicy
    monitoring_interval_s: PositiveFloat
    max_robot_state_age_s: PositiveFloat


class MarkerBoardModel(CoreModel):
    """Declared thickness of the marker plate, metres.

    The plate's footprint and pose are not declared here: they follow from the board
    calibration. The thickness extends from the printed face along ``marker_board +z``.
    """

    thickness_m: PositiveFloat
    reason: Text


class CameraBodyModel(CoreModel):
    """Declared box around the camera and its lens.

    ``size_m`` holds the full side lengths along the ``camera`` axes (x right, y down, z
    along the optical axis) and ``center_in_camera_m`` the box centre in that frame, metres.
    """

    id: Identifier
    size_m: tuple[PositiveFloat, PositiveFloat, PositiveFloat]
    center_in_camera_m: Vector3
    reason: Text


class CameraMountModel(CoreModel):
    """Declared vertical post that carries the camera, aligned with ``base_link``.

    ``section_m`` holds the side lengths along ``base_link`` x and y. The post stands
    ``behind_camera_m`` behind the optical centre, measured horizontally against the viewing
    direction. It reaches from ``base_z_m`` in ``base_link`` to ``top_above_camera_m`` above
    the optical centre. All lengths in metres.
    """

    id: Identifier
    section_m: tuple[PositiveFloat, PositiveFloat]
    behind_camera_m: PositiveFloat
    base_z_m: FiniteFloat
    top_above_camera_m: PositiveFloat
    reason: Text


class TrackingHardware(CoreModel):
    """Declared sizes of the tracking hardware for the collision scene.

    A model of a rigid marker plate and of a bench camera on a post. ``status`` says what
    the numbers are; each part carries the reason for its size.
    """

    status: Text
    marker_board: MarkerBoardModel
    camera_body: CameraBodyModel
    camera_mount: CameraMountModel

    @model_validator(mode="after")
    def _check(self) -> Self:
        ids = {self.camera_body.id, self.camera_mount.id}
        if len(ids) != 2 or GEOMETRY_ID_TABLE in ids:
            raise ValueError("the camera body and the camera mount need ids of their own")
        return self


ScenarioKind = Literal[
    "target_beyond_reach",
    "phantom_outside_workspace",
    "approach_blocked",
    "standoff_inside_table",
    "target_outside_phantom",
    "direction_through_plate",
]


class WorkcellScenario(CoreModel):
    """An invalid or unreachable case, described as data for tests and benchmarks.

    ``decided_by`` says who must refuse it: ``geometry`` (the approach cannot be computed)
    or ``planner`` (the approach exists and the motion planner must fail). ``expected_code``
    is the structured error either way. Fields left out use the workcell's own values.
    """

    id: Identifier
    kind: ScenarioKind
    description: Text
    decided_by: Literal["geometry", "planner"]
    expected_code: ErrorCode
    target_position_phantom_m: Vector3
    approach_direction_phantom: Vector3 | None = None
    standoff_m: PositiveFloat | None = None
    T_base_link_from_phantom: Matrix4x4 | None = None
    obstacles: tuple[BoxSurface, ...] = ()


class Workcell(CoreModel):
    """The workcell description.

    ``nominal_T_base_link_from_phantom`` is the reachable placement preset. It is design
    knowledge, used to set up simulations and to construct test cases; the live phantom pose
    always comes from tracking. ``revision`` counts edits of this description.
    """

    model_config = ConfigDict(populate_by_name=True)

    schema_name: Annotated[Literal["cortexnav.workcell"], Field(alias="schema")] = WORKCELL_SCHEMA
    schema_version: Literal[1] = 1
    id: Identifier
    revision: Revision
    description: Text
    robot_model: Label
    table: BoxSurface
    obstacles: tuple[BoxSurface, ...] = ()
    tracking_hardware: TrackingHardware
    nominal_T_base_link_from_phantom: Matrix4x4
    pointer_tool: PointerTool
    default_standoff_m: PositiveFloat
    reach: ReachEnvelope
    thresholds: WorkcellThresholds
    scenarios: tuple[WorkcellScenario, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.table.id != GEOMETRY_ID_TABLE:
            raise ValueError(f"the table's geometry id must be {GEOMETRY_ID_TABLE!r}")
        if np.any(np.array(self.table.rotation) != np.eye(3)):
            raise ValueError("the table must be aligned with base_link")
        boxes = (self.table, *self.obstacles, *(b for s in self.scenarios for b in s.obstacles))
        for box in boxes:
            if box.frame != FRAME_BASE_LINK:
                raise ValueError(f"{box.id!r} must be expressed in base_link, not {box.frame!r}")
        poses = [("nominal", self.nominal_T_base_link_from_phantom)]
        poses += [
            (s.id, s.T_base_link_from_phantom)
            for s in self.scenarios
            if s.T_base_link_from_phantom is not None
        ]
        for owner, matrix in poses:
            try:
                require_rigid(matrix, name=f"T_base_link_from_phantom ({owner})")
            except CortexNavError as exc:
                raise ValueError(exc.message) from exc
        if len({s.id for s in self.scenarios}) != len(self.scenarios):
            raise ValueError("scenario ids must be unique")
        return self

    @property
    def table_top_z_m(self) -> float:
        """Height of the table surface in ``base_link``, metres."""
        return self.table.center_m[2] + self.table.size_m[2] / 2.0

    def nominal_phantom_pose(self) -> Transform:
        """The reachable placement preset as ``T_base_link_from_phantom``. Not a live pose."""
        return _phantom_pose(self.nominal_T_base_link_from_phantom, "workcell_nominal_preset")

    def check_workspace(self, tcp_pose: Transform) -> WorkspaceReport:
        """Geometric pre-check of ``T_base_link_from_pointer_tip``; a diagnostic only."""
        return check_workspace(
            tcp_pose, self.pointer_tool.transform(), self.reach, table_top_z_m=self.table_top_z_m
        )

    def scenario(self, scenario_id: str) -> WorkcellScenario:
        """Return a scenario by id, or raise ``CortexNavError(NOT_FOUND)``."""
        for item in self.scenarios:
            if item.id == scenario_id:
                return item
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"The workcell {self.id!r} has no scenario {scenario_id!r}.",
            f"scenario:{scenario_id}",
        )


def _phantom_pose(matrix: Matrix4x4, source: str) -> Transform:
    return Transform(
        id="T_base_link_from_phantom",
        parent_frame=FRAME_BASE_LINK,
        child_frame=FRAME_PHANTOM,
        matrix=matrix,
        source=source,
    )


def default_workcell_path() -> Path:
    """Path of ``fixtures/manifests/workcell_default.json`` in the source tree."""
    return Path(__file__).resolve().parents[2] / "fixtures" / "manifests" / "workcell_default.json"


def load_workcell(path: str | Path | None = None) -> Workcell:
    """Load and validate a workcell manifest; without a path, the default one.

    Raises ``CortexNavError(NOT_FOUND)`` when the file cannot be read and
    ``CortexNavError(INVALID_INPUT)`` naming the first bad field when it does not validate.
    """
    source = default_workcell_path() if path is None else Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"The workcell manifest {source} cannot be read: {exc}.",
            "workcell",
            action="Check the path of the workcell manifest.",
        ) from exc
    try:
        return Workcell.model_validate_json(text)
    except ValidationError as exc:
        first = exc.errors()[0]
        field = ".".join(str(part) for part in first["loc"]) or "document"
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The workcell manifest {source.name} is not valid: {field}: {first['msg']} "
            f"({exc.error_count()} problem(s) in total).",
            f"workcell.{field}",
        ) from exc


# --------------------------------------------------------------------------------------
# Collision scene
# --------------------------------------------------------------------------------------


class CollisionObject(CoreModel):
    """One collision object. ``T_base_link_from_object`` places it, in metres.

    A ``box`` has full side lengths ``size_m`` centred on the object origin. A ``mesh`` has
    vertices in the object frame and outward triangles. ``allowed_base_contact`` marks the
    surface the robot stands on, which its fixed base necessarily touches.
    """

    id: Annotated[Identifier, Field(max_length=64)]
    type: Literal["box", "mesh"]
    T_base_link_from_object: Matrix4x4
    size_m: tuple[PositiveFloat, PositiveFloat, PositiveFloat] | None = None
    vertices_m: tuple[Vector3, ...] | None = None
    triangles: tuple[tuple[Count, Count, Count], ...] | None = None
    max_deviation_m: float = 0.0
    allowed_base_contact: bool = False

    @model_validator(mode="after")
    def _check(self) -> Self:
        box = self.size_m is not None and self.vertices_m is None and self.triangles is None
        mesh = self.size_m is None and self.vertices_m is not None and self.triangles is not None
        if not (box if self.type == "box" else mesh):
            raise ValueError("a box needs size_m only; a mesh needs vertices_m and triangles only")
        return self

    def to_bridge(self) -> dict[str, Any]:
        """The object as one entry of the ``PUT /v1/scene`` body."""
        body: dict[str, Any] = {
            "id": self.id,
            "type": self.type,
            "pose": {
                "parent_frame": FRAME_BASE_LINK,
                "child_frame": self.id,
                "convention": "column_vector_T_parent_from_child",
                "translation_unit": "m",
                "matrix": [list(row) for row in self.T_base_link_from_object],
            },
            "allowed_base_contact": self.allowed_base_contact,
        }
        if self.size_m is not None:
            body["size_m"] = list(self.size_m)
        if self.vertices_m is not None and self.triangles is not None:
            body["vertices_m"] = [list(v) for v in self.vertices_m]
            body["triangles"] = [list(t) for t in self.triangles]
        return body


class CollisionScene(CoreModel):
    """The collision objects of the workcell with the phantom at one pose.

    ``revision`` is derived from ``content_sha256``, the hash of every object's id, shape
    and pose. ``T_base_link_from_phantom`` is the phantom pose the scene was built for and
    ``mesh_max_deviation_m`` the requested mesh accuracy.
    """

    revision: Count
    content_sha256: Sha256Hex
    workcell_id: Identifier
    workcell_revision: Revision
    T_base_link_from_phantom: Matrix4x4
    mesh_max_deviation_m: PositiveFloat
    objects: tuple[CollisionObject, ...]

    @property
    def label(self) -> str:
        """The revision as the text label exchanged with the robot bridge."""
        return str(self.revision)

    def to_bridge(self) -> dict[str, Any]:
        """The body of ``PUT /v1/scene``."""
        return {
            "scene_revision": self.label,
            "frame_id": FRAME_BASE_LINK,
            "objects": [item.to_bridge() for item in self.objects],
        }


def _rows4(matrix: Matrix) -> list[list[float]]:
    return [[float(v) for v in row] for row in matrix + 0.0]


def _collision_object(
    surface: BoxSurface | EllipsoidSurface,
    T_base_link_from_frame: Matrix,
    mesh_max_deviation_m: float,
) -> CollisionObject:
    if isinstance(surface, BoxSurface):
        T_frame_from_box = make_rigid(np.array(surface.rotation), surface.center_m)
        return CollisionObject(
            id=surface.id,
            type="box",
            T_base_link_from_object=_rows4(compose(T_base_link_from_frame, T_frame_from_box)),
            size_m=surface.size_m,
            allowed_base_contact=surface.id == GEOMETRY_ID_TABLE,
        )
    mesh = surface.mesh(mesh_max_deviation_m)
    return CollisionObject(
        id=surface.id,
        type="mesh",
        T_base_link_from_object=_rows4(T_base_link_from_frame),
        vertices_m=mesh.vertices_m,
        triangles=mesh.triangles,
        max_deviation_m=mesh.max_deviation_m,
    )


def _require_phantom_pose(T: Transform) -> None:
    if (T.parent_frame, T.child_frame) != (FRAME_BASE_LINK, FRAME_PHANTOM):
        raise CortexNavError(
            ErrorCode.FRAME_MISMATCH,
            f"The scene needs T_base_link_from_phantom; got {T.name}.",
            f"transform:{T.id}",
        )
    if not T.valid:
        raise CortexNavError(
            ErrorCode.INVALID_TRANSFORM,
            f"The scene cannot be built from an invalid phantom pose: {T.invalid_reason}.",
            f"transform:{T.id}",
        )


def build_collision_scene(
    workcell: Workcell,
    T_base_link_from_phantom: Transform,
    phantom: PhantomSurfaces,
    *,
    extra_obstacles: tuple[BoxSurface, ...] = (),
    mesh_max_deviation_m: float = DEFAULT_MESH_MAX_DEVIATION_M,
) -> CollisionScene:
    """Build the collision scene: table, obstacles and the phantom at the given pose.

    Boxes stay boxes; an ellipsoid becomes a mesh that encloses it. The revision is a
    function of the objects alone, so the same geometry always has the same revision.

    Build a scene when a plan is requested, not for every tracking sample: the measured
    pose differs slightly each time, and with it the revision.

    Raises ``CortexNavError`` with ``FRAME_MISMATCH`` or ``INVALID_TRANSFORM`` for an
    unusable phantom pose and ``INVALID_INPUT`` when two objects share an id.
    """
    _require_phantom_pose(T_base_link_from_phantom)
    pose = T_base_link_from_phantom.as_array()
    pose = make_rigid(orthonormalize_rotation(pose[:3, :3]), pose[:3, 3])
    fixed = (workcell.table, *workcell.obstacles, *extra_obstacles)
    for box in extra_obstacles:
        if box.frame != FRAME_BASE_LINK:
            raise CortexNavError(
                ErrorCode.FRAME_MISMATCH,
                f"Obstacle {box.id!r} must be expressed in base_link, not {box.frame!r}.",
                f"geometry:{box.id}",
            )
    objects = [_collision_object(box, np.eye(4), mesh_max_deviation_m) for box in fixed]
    objects += [_collision_object(part, pose, mesh_max_deviation_m) for part in phantom.parts]
    ids = [item.id for item in objects]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The collision scene uses the id(s) {', '.join(duplicates)} more than once.",
            f"geometry:{duplicates[0]}",
        )
    objects.sort(key=lambda item: item.id)
    canonical = json.dumps(
        [item.to_bridge() for item in objects], sort_keys=True, separators=(",", ":")
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return CollisionScene(
        revision=int(digest[: SCENE_REVISION_BITS // 4], 16),
        content_sha256=digest,
        workcell_id=workcell.id,
        workcell_revision=workcell.revision,
        T_base_link_from_phantom=T_base_link_from_phantom.matrix,
        mesh_max_deviation_m=mesh_max_deviation_m,
        objects=tuple(objects),
    )


def scene_is_current(scene: CollisionScene, workcell: Workcell, phantom: PhantomSurfaces) -> bool:
    """True when rebuilding the scene at its own phantom pose gives the same revision.

    False means the table, an obstacle or the phantom geometry was edited after the scene
    was built.
    """
    rebuilt = build_collision_scene(
        workcell,
        _phantom_pose(scene.T_base_link_from_phantom, "collision_scene"),
        phantom,
        mesh_max_deviation_m=scene.mesh_max_deviation_m,
    )
    return rebuilt.content_sha256 == scene.content_sha256


# --------------------------------------------------------------------------------------
# Tracking hardware in the scene
# --------------------------------------------------------------------------------------


class _TrackingCalibrationLike(Protocol):
    @property
    def board(self) -> BoardCalibration: ...

    @property
    def T_base_link_from_camera(self) -> Transform: ...

    @property
    def T_marker_board_from_phantom(self) -> Transform: ...


class _BoardAppearanceLike(Protocol):
    @property
    def margin_m(self) -> float: ...


class TrackingSetup(Protocol):
    """What :func:`tracking_geometry` reads from the tracking manifest.

    ``mri_robot_tracking.manifest.TrackingManifest`` has this shape: ``calibration`` holds
    the board and the two fixed transforms, ``appearance.margin_m`` the white margin around
    the marker grid in metres.
    """

    @property
    def calibration(self) -> _TrackingCalibrationLike: ...

    @property
    def appearance(self) -> _BoardAppearanceLike: ...


@dataclass(frozen=True)
class TrackingGeometry:
    """The tracking hardware as collision geometry.

    ``marker_board`` is the plate in the ``phantom`` frame: it moves with the phantom and
    belongs to its attachments. ``obstacles`` are the camera body and its mount in
    ``base_link``: they stand still and belong to the workcell.
    """

    marker_board: BoxSurface
    obstacles: tuple[BoxSurface, ...]

    def install(
        self, workcell: Workcell, phantom: PhantomSurfaces
    ) -> tuple[Workcell, PhantomSurfaces]:
        """Return the workcell with the camera and the phantom with the marker plate.

        Use the returned pair wherever a scene is built or checked, so that
        :func:`scene_is_current` compares like with like. Raises
        ``CortexNavError(INVALID_INPUT)`` when one of the ids is already in use.
        """
        taken = {box.id for box in (workcell.table, *workcell.obstacles, *phantom.parts)}
        for box in (self.marker_board, *self.obstacles):
            if box.id in taken:
                raise CortexNavError(
                    ErrorCode.INVALID_INPUT,
                    f"The geometry id {box.id!r} is already in use.",
                    f"geometry:{box.id}",
                    action="Install the tracking hardware once, on the loaded workcell.",
                )
        return (
            workcell.updated(obstacles=(*workcell.obstacles, *self.obstacles)),
            phantom.updated(attachments=(*phantom.attachments, self.marker_board)),
        )


def _calibration_matrix(T: Transform, parent: str, child: str) -> Matrix:
    """The rigid matrix of a calibration transform after checking its frames and validity."""
    if (T.parent_frame, T.child_frame) != (parent, child):
        raise CortexNavError(
            ErrorCode.FRAME_MISMATCH,
            f"The collision scene needs T_{parent}_from_{child}; got {T.name}.",
            f"transform:{T.id}",
        )
    if not T.valid:
        raise CortexNavError(
            ErrorCode.INVALID_TRANSFORM,
            f"{T.name} cannot place tracking hardware: {T.invalid_reason}.",
            f"transform:{T.id}",
        )
    matrix = T.as_array()
    return make_rigid(orthonormalize_rotation(matrix[:3, :3], name=T.name), matrix[:3, 3])


def _marker_board_surface(
    board: BoardCalibration, margin_m: float, T_phantom_from_board: Matrix, thickness_m: float
) -> BoxSurface:
    """The marker plate in ``phantom``: the marker grid, its margin and the thickness.

    ``marker_board`` has its origin at the outer corner of the first marker, x and y along
    the grid and z into the plate, so the plate spans ``-margin`` to ``grid + margin`` in x
    and y and ``0`` to ``thickness`` in z.
    """
    pitch = board.marker_length_m + board.marker_separation_m
    grid = (
        board.markers_x * pitch - board.marker_separation_m,
        board.markers_y * pitch - board.marker_separation_m,
    )
    center_in_board = (grid[0] / 2.0, grid[1] / 2.0, thickness_m / 2.0)
    return BoxSurface(
        id=GEOMETRY_ID_MARKER_BOARD,
        frame=FRAME_PHANTOM,
        size_m=(grid[0] + 2.0 * margin_m, grid[1] + 2.0 * margin_m, thickness_m),
        center_m=apply_to_points(T_phantom_from_board, center_in_board),
        rotation=T_phantom_from_board[:3, :3],
    )


def _camera_mount_surface(mount: CameraMountModel, T_base_link_from_camera: Matrix) -> BoxSurface:
    """The post behind the camera, vertical and aligned with ``base_link``."""
    position = T_base_link_from_camera[:3, 3]
    viewing = T_base_link_from_camera[:2, 2]
    horizontal = float(np.linalg.norm(viewing))
    top_z = float(position[2]) + mount.top_above_camera_m
    if horizontal < 1e-6 or top_z <= mount.base_z_m:
        problem = (
            "the camera looks straight down, so no side of it is behind"
            if horizontal < 1e-6
            else f"its top at {top_z:g} m is not above its base at {mount.base_z_m:g} m"
        )
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The camera mount {mount.id!r} cannot be placed: {problem}.",
            f"geometry:{mount.id}",
            action="Change the declared camera mount in the workcell manifest.",
        )
    xy = position[:2] - mount.behind_camera_m * viewing / horizontal
    return BoxSurface(
        id=mount.id,
        frame=FRAME_BASE_LINK,
        size_m=(*mount.section_m, top_z - mount.base_z_m),
        center_m=(float(xy[0]), float(xy[1]), (top_z + mount.base_z_m) / 2.0),
    )


def tracking_geometry(workcell: Workcell, tracking: TrackingSetup) -> TrackingGeometry:
    """Place the marker plate and the camera from the workcell and tracking manifests.

    The plate's footprint is the marker grid plus its margin, and its pose is the inverse of
    the board calibration ``T_marker_board_from_phantom``. The camera body and its mount are
    positioned from ``T_base_link_from_camera``. Thickness and camera sizes are the ones
    declared in ``workcell.tracking_hardware``. Metres throughout.

    Raises ``CortexNavError`` with ``FRAME_MISMATCH`` or ``INVALID_TRANSFORM`` for an
    unusable calibration transform and ``INVALID_INPUT`` when the mount cannot be placed.
    """
    declared = workcell.tracking_hardware
    calibration = tracking.calibration
    T_board_from_phantom = _calibration_matrix(
        calibration.T_marker_board_from_phantom, FRAME_MARKER_BOARD, FRAME_PHANTOM
    )
    T_base_link_from_camera = _calibration_matrix(
        calibration.T_base_link_from_camera, FRAME_BASE_LINK, FRAME_CAMERA
    )
    body = declared.camera_body
    return TrackingGeometry(
        marker_board=_marker_board_surface(
            calibration.board,
            tracking.appearance.margin_m,
            invert_rigid(T_board_from_phantom),
            declared.marker_board.thickness_m,
        ),
        obstacles=(
            BoxSurface(
                id=body.id,
                frame=FRAME_BASE_LINK,
                size_m=body.size_m,
                center_m=apply_to_points(T_base_link_from_camera, body.center_in_camera_m),
                rotation=T_base_link_from_camera[:3, :3],
            ),
            _camera_mount_surface(declared.camera_mount, T_base_link_from_camera),
        ),
    )


# --------------------------------------------------------------------------------------
# Scenarios
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ScenarioCase:
    """A scenario made concrete.

    ``scene`` is the collision scene to load. ``approach_in_base_link`` is the pose to ask
    the planner for, or ``None`` when geometry already refused with ``error``.
    ``workspace`` is the pre-check's opinion of that pose.
    """

    scenario: WorkcellScenario
    T_base_link_from_phantom: Transform
    scene: CollisionScene
    approach_in_base_link: ApproachPose | None
    workspace: WorkspaceReport | None
    error: ErrorInfo | None


def build_scenario(
    workcell: Workcell, scenario: WorkcellScenario, phantom: PhantomSurfaces
) -> ScenarioCase:
    """Turn a scenario into a scene and a pose request, or the geometric refusal."""
    matrix = scenario.T_base_link_from_phantom or workcell.nominal_T_base_link_from_phantom
    pose = _phantom_pose(matrix, f"scenario:{scenario.id}")
    scene = build_collision_scene(workcell, pose, phantom, extra_obstacles=scenario.obstacles)
    target = Point(
        id=scenario.id,
        label=scenario.id,
        frame=FRAME_PHANTOM,
        position_m=scenario.target_position_phantom_m,
    )
    direction = scenario.approach_direction_phantom
    try:
        computed = compute_approach(
            target,
            phantom,
            standoff_m=scenario.standoff_m or workcell.default_standoff_m,
            direction=None if direction is None else ApproachDirection(vector=direction),
        )
    except CortexNavError as exc:
        return ScenarioCase(scenario, pose, scene, None, None, ErrorInfo.from_error(exc))
    approach = transform_approach(computed.approach, pose)
    workspace = workcell.check_workspace(approach.tcp_pose)
    return ScenarioCase(scenario, pose, scene, approach, workspace, None)
