"""Reduces service documents and events to what the interface shows and allows.

:class:`AppState` holds the last documents received from the service, untouched (metres,
radians), with the raw monotonic time each live one arrived. The functions below turn that
state into small immutable views: the four statuses of the status strip, the rows of each
table, and for every control whether it may be used now and, if not, why. Nothing here
talks to the service, to Qt or to the scene, so every rule can be tested on its own.

The five validity levels are the same everywhere: ``valid``, ``stale``, ``failed``,
``unavailable`` (no data yet, or the service cannot be reached) and ``working``.
"""

from __future__ import annotations

import datetime
import json
import re
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from . import formatting
from .api_client import ApiError
from .clock import NS_PER_S, seconds_between
from .units import mm_to_m, voxel_index_from_position_m

__all__ = [
    "ACTIVE_JOB_STATES",
    "FEATURES",
    "LEVEL_FAILED",
    "LEVEL_STALE",
    "LEVEL_UNAVAILABLE",
    "LEVEL_VALID",
    "LEVEL_WORKING",
    "USE_EVALUATION",
    "USE_EXCLUDED",
    "USE_FIT",
    "AppState",
    "ApproachGeometry",
    "Availability",
    "ChainRowView",
    "ComparisonRow",
    "ConnectionView",
    "DependencyRow",
    "DesignChoice",
    "ErrorView",
    "Feature",
    "FiducialRow",
    "IndependentErrorView",
    "IntegrityRow",
    "JobRow",
    "LogEntry",
    "NavigationFacts",
    "Permission",
    "PlanInput",
    "PlanLimits",
    "PlanOptions",
    "PointDetail",
    "ProjectView",
    "RegistrationView",
    "ReportRow",
    "ResidualRow",
    "RobotInput",
    "SeriesRow",
    "Status",
    "TargetRow",
    "TrackingInput",
    "VolumeRow",
    "approach_geometry",
    "approach_query",
    "availability",
    "chain_rows",
    "comparison_rows",
    "connection_view",
    "controls",
    "dependency_rows",
    "design_choices",
    "execution_facts",
    "failed_attempt",
    "fiducial_pair_body",
    "fiducial_rows",
    "fiducial_use",
    "image_from_base_link",
    "image_registration_summary",
    "independent_error_view",
    "integrity_rows",
    "invalidation_notice",
    "job_rows",
    "markers_covered",
    "navigation_facts",
    "newest",
    "plan_body",
    "plan_facts",
    "plan_input_from_manifest",
    "plan_status",
    "point_detail",
    "project_view",
    "registration_status",
    "registration_view",
    "report_rows",
    "residual_segments",
    "robot_input_from_health",
    "robot_readouts",
    "robot_status",
    "series_rows",
    "simulated_pose_body",
    "status_strip",
    "target_body",
    "target_rows",
    "tracking_readouts",
    "tracking_status",
    "tracking_turns_stale_ns",
    "volume_rows",
]

LEVEL_VALID = "valid"
LEVEL_STALE = "stale"
LEVEL_FAILED = "failed"
LEVEL_UNAVAILABLE = "unavailable"
LEVEL_WORKING = "working"

PHASE_IDLE = "idle"
PHASE_CONNECTING = "connecting"
PHASE_CONNECTED = "connected"
PHASE_UNREACHABLE = "unreachable"

ACTIVE_JOB_STATES = ("QUEUED", "RUNNING", "CANCEL_REQUESTED")
FINISHED_JOB_STATES = ("SUCCEEDED", "FAILED", "CANCELLED", "INTERRUPTED")

USE_FIT = "fit"
USE_EVALUATION = "evaluation"
USE_EXCLUDED = "excluded"
HEALTH_STALE_S = 6.0
"""A health answer older than this no longer vouches for the robot's readiness."""
DEFAULT_MAX_AGE_S = 0.25
"""Age limit of a tracked pose, in seconds, until the service has stated its own."""
STREAM_GRACE_S = 3.0
"""How long the event stream may be down before event-driven state counts as unconfirmed."""

_NOT_REACHABLE = "The service is not reachable, so this state is not known."
_NO_PROJECT = "Open or create a project first"


# --------------------------------------------------------------------------------------
# Small value types
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Status:
    """One validity status: a level for the icon and colour, a word, and an explanation."""

    key: str
    title: str
    level: str
    word: str
    detail: str

    @property
    def headline(self) -> str:
        """The status as a sentence of its own, for places without the title beside it."""
        subject = self.key.split(":", 1)[0]
        return _HEADLINES.get((subject, self.word), f"{self.title}: {self.word}")


_HEADLINES = {
    ("registration", "not registered"): "Fiducials not registered yet",
    ("registration", "registering"): "Registering the fiducials",
    ("registration", "valid"): "Fiducial registration valid",
    ("registration", "no longer valid"): "Fiducial registration no longer valid",
    ("registration", "file missing"): "A file of the fiducial registration is missing",
    ("registration", "too few points"): "Fiducial registration failed: too few points",
    ("registration", "points unsuitable"): "Fiducial registration failed: points unsuitable",
    ("registration", "residual too high"): "Fiducial registration failed: residual too high",
    ("registration", "failed"): "Fiducial registration failed",
    ("registration", "not confirmed"): "Fiducial registration not confirmed",
    ("image_registration", "valid"): "Image registration valid",
    ("image_registration", "registering"): "Registering the images",
    ("image_registration", "no longer valid"): "Image registration no longer valid",
    ("image_registration", "failed"): "Image registration failed",
    ("tracking", "not offered"): "The service does not offer tracking",
    ("tracking", "failed"): "Tracking failed",
    ("tracking", "stopped"): "Tracking stopped",
    ("tracking", "not started"): "Tracking not started",
    ("tracking", "waiting"): "Waiting for the first camera frame",
    ("tracking", "pose rejected"): "The phantom pose was rejected",
    ("tracking", "stale"): "Tracking is stale",
    ("tracking", "current"): "Tracking is current",
    ("robot", "unknown"): "Robot state not known yet",
    ("robot", "not connected"): "Robot simulation not connected",
    ("robot", "wrong backend"): "Robot refused: not the simulation",
    ("robot", "stale"): "Robot state out of date",
    ("robot", "planning"): "The robot is planning",
    ("robot", "moving"): "The robot is moving",
    ("robot", "stopping"): "The robot is stopping",
    ("robot", "motion failed"): "The last motion failed",
    ("robot", "outcome unknown"): "End of the last motion not known",
    ("robot", "not ready"): "The robot is not ready",
    ("robot", "ready"): "The robot is ready",
    ("plan", "planning"): "Planning the motion",
    ("plan", "planning failed"): "No motion found",
    ("plan", "none yet"): "No motion plan yet",
    ("plan", "no longer valid"): "The plan is no longer valid",
    ("plan", "ready"): "The plan is ready",
    ("plan", "running"): "The plan is running",
    ("plan", "stopping"): "Stopping the motion",
    ("plan", "stopped"): "The motion was stopped",
    ("plan", "completed"): "The motion was completed",
    ("plan", "motion failed"): "The motion failed",
    ("plan", "outcome unknown"): "End of the motion not known",
    ("plan", "not confirmed"): "The plan is not confirmed",
    **{
        (subject, word): text
        for subject, title in (
            ("registration", "Registration"),
            ("tracking", "Tracking"),
            ("robot", "Robot state"),
            ("plan", "Plan"),
        )
        for word, text in (
            ("unavailable", f"{title} not known: no connection to the service"),
            ("no project", f"{title} not known: no project is open"),
        )
    },
}


@dataclass(frozen=True)
class Permission:
    """Whether a control may be used now; ``reason`` says why not."""

    allowed: bool
    reason: str = ""


_ALLOWED = Permission(True)


def _denied(reason: str) -> Permission:
    return Permission(False, reason)


@dataclass(frozen=True)
class ErrorView:
    """A failure as the interface shows it: what happened, to what, and how to recover."""

    message: str
    affected: str
    action: str
    code: str
    trace_id: str
    recoverable: bool
    conflict: bool = False

    @classmethod
    def from_error(cls, error: ApiError) -> ErrorView:
        """Build the view of an error; a revision conflict gets a message of its own."""
        message, action = error.message, error.action
        if error.is_conflict:
            current = error.details.get("current_revision")
            expected = error.details.get("expected_revision")
            message = (
                "The service refused the edit because the object changed in the meantime "
                f"(edited against revision {expected}, now at revision {current}). "
                "Nothing was written."
            )
            action = (
                "The current state has been loaded again. Check it and repeat the edit if "
                "it is still wanted."
            )
        return cls(
            message=message,
            affected=error.affected,
            action=action,
            code=error.code,
            trace_id=error.trace_id or "",
            recoverable=error.recoverable,
            conflict=error.is_conflict,
        )

    @property
    def support_line(self) -> str:
        """The small line for support: the error code and the trace identifier."""
        return self.code if not self.trace_id else f"{self.code} \u00b7 trace {self.trace_id}"


@dataclass(frozen=True)
class LogEntry:
    """One line of the log view. ``time_utc`` is for display only."""

    time_utc: str
    level: str
    source: str
    text: str
    code: str = ""
    trace_id: str = ""


@dataclass(frozen=True)
class Feature:
    """Something the service may or may not offer: a route and, for jobs, a job kind."""

    key: str
    title: str
    method: str
    path: str
    job_kind: str | None = None


FEATURES: dict[str, Feature] = {
    item.key: item
    for item in (
        Feature(
            "volume_import",
            "volume import",
            "POST",
            "/projects/{project_id}/volumes/import",
            "volume_import",
        ),
        Feature(
            "point_registration",
            "fiducial registration",
            "POST",
            "/projects/{project_id}/registrations/points",
            "point_registration",
        ),
        Feature(
            "image_registration",
            "image registration",
            "POST",
            "/projects/{project_id}/registrations/images",
            "image_registration",
        ),
        Feature("tracking", "tracking", "POST", "/projects/{project_id}/tracking/start"),
        Feature("camera_frame", "the camera image", "GET", "/projects/{project_id}/tracking/frame"),
        Feature(
            "tracking_simulation",
            "the simulated camera controls",
            "POST",
            "/projects/{project_id}/tracking/simulation",
        ),
        Feature("plan_list", "the plan list", "GET", "/projects/{project_id}/robot/plans"),
        Feature("navigation", "navigation", "GET", "/projects/{project_id}/navigation"),
        Feature(
            "navigation_setup",
            "the navigation setup",
            "PUT",
            "/projects/{project_id}/navigation/setup",
        ),
        Feature(
            "navigation_display",
            "the workcell geometry",
            "GET",
            "/projects/{project_id}/navigation/display",
        ),
        Feature("robot", "the robot state", "GET", "/projects/{project_id}/robot"),
        Feature("robot_plan", "motion planning", "POST", "/projects/{project_id}/robot/plans"),
        Feature(
            "robot_execution",
            "motion execution",
            "POST",
            "/projects/{project_id}/robot/plans/{plan_id}/execute",
        ),
        Feature("robot_stop", "robot stop", "POST", "/projects/{project_id}/robot/stop"),
        Feature("report", "report generation", "POST", "/projects/{project_id}/reports", "report"),
        Feature("report_list", "the report list", "GET", "/projects/{project_id}/reports"),
        Feature("phantom_design", "the phantom design", "GET", "/phantom/design"),
        Feature(
            "fiducial_localize",
            "marker refinement",
            "POST",
            "/projects/{project_id}/fiducials/localize",
        ),
        Feature(
            "registrations",
            "the registration comparison",
            "GET",
            "/projects/{project_id}/registrations",
        ),
        Feature(
            "dicom_series",
            "the DICOM series listing",
            "GET",
            "/projects/{project_id}/volumes/series",
        ),
        Feature("job_log", "job logs", "GET", "/jobs/{job_id}/log"),
    )
}


@dataclass(frozen=True)
class Availability:
    """Whether the installed service offers a feature.

    ``offered`` is ``None`` while the service has not been asked. ``statement`` is the
    sentence the section shows when the feature is not offered.
    """

    offered: bool | None
    statement: str = ""


# --------------------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanLimits:
    """What the service accepts in a planning request, from its own OpenAPI description.

    ``standoff_max_m`` is in metres and ``None`` when the service states no limit; the
    standoff itself must be greater than zero. ``speed_min`` and ``speed_max`` bound the
    fraction of the robot's joint velocity limits.
    """

    standoff_max_m: float | None = None
    speed_min: float | None = None
    speed_max: float | None = None


@dataclass(frozen=True)
class PlanOptions:
    """What the user chose for the approach; ``None`` leaves the choice to the service.

    ``standoff_m`` is the distance of the tip from the phantom surface in metres,
    ``direction`` a unit vector in ``phantom`` from the target outward and ``speed`` the
    fraction of the joint velocity limits to use.
    """

    standoff_m: float | None = None
    direction: tuple[float, float, float] | None = None
    speed: float | None = None


def _number_bounds(schema: Any) -> tuple[float | None, float | None]:
    """The lower and upper bound a JSON schema gives for a number, also inside ``anyOf``."""
    if not isinstance(schema, dict):
        return None, None
    for part in [schema, *schema.get("anyOf", [])]:
        if part.get("type") == "number":
            low = part.get("minimum", part.get("exclusiveMinimum"))
            high = part.get("maximum", part.get("exclusiveMaximum"))
            return (
                None if low is None else float(low),
                None if high is None else float(high),
            )
    return None, None


def _plan_limits(document: Mapping[str, Any]) -> PlanLimits:
    """Read the limits of a planning request from the service's OpenAPI description."""
    schemas = (document.get("components") or {}).get("schemas") or {}
    fields = (schemas.get("PlanRequestBody") or {}).get("properties") or {}
    speed_min, speed_max = _number_bounds(fields.get("velocity_scaling"))
    return PlanLimits(
        standoff_max_m=_number_bounds(fields.get("standoff_m"))[1],
        speed_min=speed_min,
        speed_max=speed_max,
    )


def _normalise_route(path: str) -> str:
    """Replace every ``{name}`` of a route template by ``{}`` so templates compare equal."""
    parts = []
    for part in path.split("/"):
        parts.append("{}" if part.startswith("{") and part.endswith("}") else part)
    return "/".join(parts)


def _utc_now() -> str:
    now = datetime.datetime.now(datetime.timezone.utc)
    return now.strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


@dataclass
class AppState:
    """The last documents received from the service, and what the user has selected.

    Documents are kept exactly as the service sent them. ``*_ns`` fields are readings of
    the raw monotonic clock taken when the document arrived.
    """

    base_url: str = ""
    phase: str = PHASE_IDLE
    connection_error: ApiError | None = None
    health: dict[str, Any] | None = None
    health_ns: int | None = None
    capabilities: dict[str, Any] | None = None
    routes: frozenset[tuple[str, str]] | None = None
    missing_routes: dict[str, str] = field(default_factory=dict)
    projects: list[dict[str, Any]] = field(default_factory=list)
    project: dict[str, Any] | None = None
    targets: list[dict[str, Any]] = field(default_factory=list)
    targets_revision: int = 0
    fiducials: list[dict[str, Any]] = field(default_factory=list)
    fiducials_revision: int = 0
    jobs: dict[str, dict[str, Any]] = field(default_factory=dict)
    stream_phase: str = "stopped"
    stream_attempt: int = 0
    stream_error: ApiError | None = None
    stream_down_since_ns: int | None = None
    selected_target_id: str | None = None
    selected_fiducial_id: str | None = None
    active_volume_id: str | None = None
    shown_volume_ids: tuple[str, ...] = ()
    tracking: TrackingInput | None = None
    plan: PlanInput | None = None
    robot: RobotInput | None = None
    plan_limits: PlanLimits = PlanLimits()
    plan_options: PlanOptions = PlanOptions()
    navigation: dict[str, Any] | None = None
    setup: dict[str, Any] | None = None
    tracking_document: dict[str, Any] | None = None
    tracked_pose: dict[str, Any] | None = None
    robot_document: dict[str, Any] | None = None
    display: dict[str, Any] | None = None
    camera: dict[str, Any] | None = None
    phantom_design: dict[str, Any] | None = None
    registrations: dict[str, Any] | None = None
    report_list: dict[str, Any] | None = None
    plan_list: dict[str, Any] | None = None
    point_registration: dict[str, Any] | None = None
    image_registration: dict[str, Any] | None = None
    series: dict[str, Any] | None = None
    job_log: dict[str, Any] | None = None
    errors: dict[str, ErrorView] = field(default_factory=dict)
    busy: set[str] = field(default_factory=set)
    log: deque[LogEntry] = field(default_factory=lambda: deque(maxlen=2000))

    # ------------------------------------------------------------------ connection

    @property
    def connected(self) -> bool:
        """True while the last health request was answered."""
        return self.phase == PHASE_CONNECTED

    @property
    def project_id(self) -> str | None:
        """Identifier of the open project."""
        return None if self.project is None else str(self.project["id"])

    @property
    def manifest(self) -> dict[str, Any]:
        """The open project's manifest; empty without one."""
        if self.project is None:
            return {}
        found = self.project.get("manifest")
        return found if isinstance(found, dict) else {}

    def connecting(self, base_url: str) -> None:
        """A connection attempt to ``base_url`` has started."""
        if base_url != self.base_url:
            self.health = None
            self.health_ns = None
            self.capabilities = None
            self.routes = None
            self.missing_routes = {}
        self.base_url = base_url
        if self.phase != PHASE_CONNECTED:
            self.phase = PHASE_CONNECTING

    def health_ok(self, document: dict[str, Any], now_ns: int) -> bool:
        """Record a health answer; return true when this is a new connection.

        A changed process id means the service was restarted: what it offers is asked
        again and observed missing routes are forgotten.
        """
        restarted = self.health is not None and self.health.get("pid") != document.get("pid")
        fresh = self.phase != PHASE_CONNECTED or restarted
        if restarted:
            self.capabilities = None
            self.routes = None
            self.missing_routes = {}
        self.health = document
        self.health_ns = now_ns
        self.phase = PHASE_CONNECTED
        self.connection_error = None
        self.robot = robot_input_from_health(document, now_ns, self.robot)
        return fresh

    def health_failed(self, error: ApiError) -> bool:
        """Record a failed health request; return true when the connection was just lost."""
        lost = self.phase == PHASE_CONNECTED
        self.phase = PHASE_UNREACHABLE
        self.connection_error = error
        return lost

    def set_capabilities(self, document: dict[str, Any]) -> None:
        """Record ``GET /capabilities``."""
        self.capabilities = document

    def set_openapi(self, document: dict[str, Any]) -> None:
        """Record the routes of the service's own OpenAPI description."""
        routes = set()
        paths = document.get("paths")
        if isinstance(paths, dict):
            for path, methods in paths.items():
                if isinstance(methods, dict):
                    for method in methods:
                        routes.add((str(method).upper(), _normalise_route(str(path))))
        self.routes = frozenset(routes)
        self.plan_limits = _plan_limits(document)

    def note_route_missing(self, feature_key: str, error: ApiError) -> None:
        """Remember that the service answered that it has no route for a feature."""
        self.missing_routes[feature_key] = error.message

    # ------------------------------------------------------------------ project

    def set_projects(self, document: dict[str, Any]) -> None:
        """Record ``GET /projects``."""
        self.projects = list(document.get("projects", []))

    def set_project(self, document: dict[str, Any]) -> None:
        """Record a project detail. A different project clears everything that belonged
        to the previous one."""
        if self.project is None or self.project.get("id") != document.get("id"):
            self.clear_project()
        if document.get("manifest") is None and self.project is not None:
            document = {**document, "manifest": self.project.get("manifest")}
        self.project = document
        if self.active_volume_id not in self.manifest.get("volumes", {}):
            self.active_volume_id = _reference_volume_id(self.manifest)
        self.plan = plan_input_from_manifest(self.manifest, document.get("invalidations", {}))

    def clear_project(self) -> None:
        """Forget the open project and everything that belonged to it."""
        self.project = None
        self.targets, self.targets_revision = [], 0
        self.fiducials, self.fiducials_revision = [], 0
        self.jobs = {}
        self.selected_target_id = None
        self.selected_fiducial_id = None
        self.active_volume_id = None
        self.shown_volume_ids = ()
        self.tracking = None
        self.plan = None
        self.plan_options = PlanOptions()
        self.navigation = None
        self.setup = None
        self.tracking_document = None
        self.tracked_pose = None
        self.robot_document = None
        self.display = None
        self.camera = None
        self.registrations = None
        self.report_list = None
        self.plan_list = None
        self.point_registration = None
        self.image_registration = None
        self.series = None
        self.job_log = None
        self.stream_phase = "stopped"
        self.stream_error = None
        self.stream_down_since_ns = None
        for key in [name for name in self.errors if name != "project"]:
            del self.errors[key]

    def set_targets(self, document: dict[str, Any]) -> None:
        """Record ``GET /projects/{id}/targets``."""
        self.targets = list(document.get("targets", []))
        self.targets_revision = int(document.get("collection_revision", 0))
        known = {target["id"] for target in self.targets}
        if self.selected_target_id not in known:
            self.selected_target_id = None

    def apply_target(self, envelope: dict[str, Any]) -> None:
        """Record the answer to creating or replacing one target."""
        target = envelope["target"]
        self.targets = [item for item in self.targets if item["id"] != target["id"]] + [target]
        self.targets_revision = int(envelope.get("collection_revision", self.targets_revision))

    def remove_target(self, deleted: dict[str, Any]) -> None:
        """Record the answer to deleting a target."""
        self.targets = [item for item in self.targets if item["id"] != deleted["deleted_id"]]
        self.targets_revision = int(deleted.get("collection_revision", self.targets_revision))
        if self.selected_target_id == deleted["deleted_id"]:
            self.selected_target_id = None

    def target(self, target_id: str) -> dict[str, Any] | None:
        """Return the stored target with this id."""
        return next((item for item in self.targets if item["id"] == target_id), None)

    def set_fiducials(self, document: dict[str, Any]) -> None:
        """Record the fiducial set (``GET`` or ``PUT /projects/{id}/fiducials``)."""
        self.fiducials = list(document.get("pairs", []))
        self.fiducials_revision = int(document.get("collection_revision", 0))
        known = {pair["id"] for pair in self.fiducials}
        if self.selected_fiducial_id not in known:
            self.selected_fiducial_id = None

    def fiducial(self, pair_id: str) -> dict[str, Any] | None:
        """Return the stored fiducial pair with this id."""
        return next((item for item in self.fiducials if item["id"] == pair_id), None)

    # ------------------------------------------------------------------ live documents

    def set_tracking(self, document: dict[str, Any]) -> None:
        """Record ``GET /projects/{id}/tracking`` (also the answer to start and stop)."""
        known = (self.tracking_document or {}).get("accepted") or {}
        accepted = document.get("accepted") or {}
        same_session = (self.tracking_document or {}).get("session_id") == document.get(
            "session_id"
        )
        if same_session and known.get("sequence", -1) > accepted.get("sequence", -1):
            # A sample event already told of a newer frame than this answer holds.
            document = {**document, "accepted": known}
            accepted = known
            if (document.get("reason") or {}).get("code") == "TRACKING_STALE":
                # The verdict was about the older frame.
                document = {**document, "usable": True, "reason": None}
        self.tracking_document = document
        reason = document.get("reason") or {}
        error = document.get("error") or {}
        self.tracking = TrackingInput(
            running=document.get("state") == "running",
            usable=bool(document.get("usable")),
            reason_code=str(reason.get("code", "")),
            reason=" ".join(
                part for part in (reason.get("message", ""), reason.get("action", "")) if part
            ),
            acquisition_ns=accepted.get("acquisition_monotonic_ns"),
            max_age_s=float(document.get("max_age_s") or DEFAULT_MAX_AGE_S),
            state=str(document.get("state", "")),
            error=str(error.get("message", "")),
        )
        if document.get("state") != "running":
            self.camera = None
            self.tracked_pose = None

    def apply_tracking_sample(self, payload: Mapping[str, Any]) -> frozenset[str]:
        """Take in a ``tracking.sample`` event: the newest frame and, when valid, its pose.

        Only an accepted sample of the running session changes anything; a rejected one
        leaves the last accepted frame to age. Returns ``frames`` when the phantom moved.
        """
        document, tracking = self.tracking_document, self.tracking
        if document is None or tracking is None or not tracking.running:
            return frozenset()
        if payload.get("session_id") != document.get("session_id") or not payload.get("valid"):
            return frozenset()
        accepted = {**(document.get("accepted") or {}), **payload}
        accepted.pop("T_base_link_from_phantom", None)
        self.tracking_document = {**document, "accepted": accepted, "usable": True}
        self.tracking = replace(
            tracking,
            usable=True,
            reason_code="",
            reason="",
            acquisition_ns=payload.get("acquisition_monotonic_ns"),
        )
        self.tracked_pose = payload.get("T_base_link_from_phantom")
        return frozenset({"frames"})

    def set_robot(self, document: dict[str, Any], now_ns: int) -> None:
        """Record ``GET /projects/{id}/robot``, read at ``now_ns`` on the raw clock."""
        self.robot_document = document
        backend = document.get("backend") or {}
        problem = document.get("problem") or {}
        action = document.get("action") or {}
        self.robot = RobotInput(
            reachable=bool(document.get("available")),
            ready=bool(document.get("ready") or False),
            reasons=tuple(str(reason) for reason in document.get("not_ready_reasons", [])),
            backend_violation=bool(backend.get("violation", False)),
            backend_verified=bool(backend.get("verified", False)),
            simulation=str(backend.get("simulation", "")),
            problem=str(problem.get("message", "")),
            action_state=action.get("state"),
            observed_ns=now_ns,
        )

    # ------------------------------------------------------------------ jobs

    def set_jobs(self, document: dict[str, Any]) -> None:
        """Record ``GET /projects/{id}/jobs``."""
        self.jobs = {job["id"]: job for job in document.get("jobs", [])}

    def upsert_job(self, job: dict[str, Any]) -> None:
        """Record one job document."""
        if self.project_id is not None and job.get("project_id") == self.project_id:
            self.jobs[job["id"]] = job

    def active_jobs(self, kind: str | None = None) -> list[dict[str, Any]]:
        """Jobs that are queued, running or being cancelled, optionally of one kind."""
        return [
            job
            for job in self.jobs.values()
            if job.get("state") in ACTIVE_JOB_STATES and (kind is None or job.get("kind") == kind)
        ]

    # ------------------------------------------------------------------ events

    def set_stream(self, phase: str, attempt: int, error: ApiError | None, now_ns: int) -> None:
        """Record the connection state of the event stream."""
        if phase == "open":
            self.stream_down_since_ns = None
        elif self.stream_down_since_ns is None:
            self.stream_down_since_ns = now_ns
        self.stream_phase = phase
        self.stream_attempt = attempt
        self.stream_error = error

    def apply_event(self, event_type: str, data: Mapping[str, Any]) -> frozenset[str]:
        """Apply one event of the open project and say what has to be read again.

        Events carry references, not documents. The returned names are the documents whose
        stored copy is now out of date: ``project``, ``targets``, ``fiducials``, ``jobs``
        or ``job:<id>``.
        """
        payload = data.get("payload")
        payload = payload if isinstance(payload, dict) else {}
        job_id = data.get("job_id")
        if event_type == "tracking.sample":
            return self.apply_tracking_sample(payload)  # too frequent for the log
        if event_type == "tracking.frame":
            return frozenset()
        entry = _describe_event(event_type, data, payload, self.jobs.get(job_id or ""))
        if entry is not None:
            self.log.append(entry)
        if event_type.startswith("target."):
            return frozenset({"targets", "project"})
        if event_type == "fiducials.replaced":
            return frozenset({"fiducials", "project"})
        if event_type in ("results.invalidated", "project.saved", "project.opened"):
            return frozenset({"project"})
        if event_type.startswith("job.") and isinstance(job_id, str):
            return self._apply_job_event(event_type, job_id, payload)
        if event_type.startswith("tracking."):
            return frozenset({"tracking"})
        if event_type.startswith("navigation."):
            return frozenset({"setup", "project"})
        if event_type.startswith("robot."):
            return frozenset({"robot", "project"})
        return frozenset()

    def _apply_job_event(
        self, event_type: str, job_id: str, payload: Mapping[str, Any]
    ) -> frozenset[str]:
        job = self.jobs.get(job_id)
        if job is None:
            return frozenset({f"job:{job_id}"})
        if event_type == "job.progress":
            self.jobs[job_id] = {
                **job,
                "progress": payload.get("progress", job.get("progress", 0.0)),
                "progress_message": payload.get("message", job.get("progress_message", "")),
            }
            return frozenset()
        if event_type == "job.state_changed":
            state = payload.get("to_state", job.get("state"))
            self.jobs[job_id] = {**job, "state": state, "error": payload.get("error")}
            hints = {f"job:{job_id}"}
            if state == "SUCCEEDED":
                hints.add("project")
            return frozenset(hints)
        return frozenset()

    # ------------------------------------------------------------------ errors and log

    def set_error(self, section: str, error: ApiError) -> ErrorView:
        """Show ``error`` in a section and add it to the log."""
        view = ErrorView.from_error(error)
        self.errors[section] = view
        self.add_log("error", "module", view.message, code=view.code, trace_id=view.trace_id)
        return view

    def clear_error(self, section: str) -> None:
        """Remove the error shown in a section."""
        self.errors.pop(section, None)

    def add_log(
        self, level: str, source: str, text: str, *, code: str = "", trace_id: str = ""
    ) -> None:
        """Add a line to the log view."""
        self.log.append(LogEntry(_utc_now(), level, source, text, code, trace_id))


def _reference_volume_id(manifest: Mapping[str, Any]) -> str | None:
    volumes = manifest.get("volumes", {})
    for volume_id, volume in volumes.items():
        if volume.get("frame") == "image_reference":
            return str(volume_id)
    return next(iter(volumes), None)


_JOB_KIND_LABELS = {
    "volume_import": "Volume import",
    "point_registration": "Fiducial registration",
    "image_registration": "Image registration",
    "robot_plan": "Motion plan",
    "robot_execution": "Motion execution",
    "report": "Report",
}


def _job_label(job: Mapping[str, Any] | None, kind: str | None = None) -> str:
    found = kind or (None if job is None else job.get("kind"))
    return _JOB_KIND_LABELS.get(str(found), "Job")


def _describe_event(
    event_type: str,
    data: Mapping[str, Any],
    payload: Mapping[str, Any],
    job: Mapping[str, Any] | None,
) -> LogEntry | None:
    """Return the log line for an event, or ``None`` for events that are not logged."""
    level, text, code = "info", "", ""
    job_id = data.get("job_id") or ""
    if event_type == "job.progress" or event_type == "job.started":
        return None
    if event_type == "job.state_changed":
        label = _job_label(job, payload.get("kind"))
        text = (
            f"{label} {job_id}: {payload.get('from_state') or 'new'} to {payload.get('to_state')}"
        )
        if payload.get("reason"):
            text += f" ({payload['reason']})"
        error = payload.get("error")
        if isinstance(error, dict):
            level, code = "error", str(error.get("code", ""))
            text += f". {error.get('message', '')} {error.get('action', '')}".rstrip()
        elif payload.get("to_state") in ("CANCELLED", "INTERRUPTED"):
            level = "warning"
    elif event_type == "job.message":
        text = f"{_job_label(job)} {job_id}: {payload.get('message', '')}"
    elif event_type == "job.summary":
        text = f"{_job_label(job)} {job_id} finished with a result summary"
    elif event_type.startswith("target."):
        action = event_type.split(".", 1)[1]
        text = f"Target {payload.get('target_id')} {action} (revision {payload.get('revision')})"
    elif event_type == "fiducials.replaced":
        text = (
            f"Fiducials saved: {_count(int(payload.get('pair_count') or 0), 'pair')}, "
            f"{payload.get('used_pair_count')} used in the fit "
            f"(revision {payload.get('collection_revision')})"
        )
    elif event_type == "results.invalidated":
        level = "warning"
        items = payload.get("items") or []
        listed = "; ".join(f"{item.get('key')}: {item.get('reason')}" for item in items[:5])
        count = int(payload.get("count") or len(items))
        verb = "is" if count == 1 else "are"
        text = f"{_count(count, 'stored result')} {verb} no longer valid. {listed}".rstrip()
    elif event_type == "project.saved":
        text = f"Project saved (generation {payload.get('generation')})"
    elif event_type == "project.created":
        text = f"Project created: {payload.get('name')}"
    elif event_type == "project.opened":
        issues = payload.get("artifact_issue_count", 0)
        text = "Project opened" + (f" with {_count(issues, 'file problem')}" if issues else "")
        level = "warning" if issues else "info"
    else:
        subject, _, what = event_type.partition(".")
        text = f"{subject.capitalize()}: {what.replace('_', ' ')}"
        detail = payload.get("message") or payload.get("reason") or payload.get("state")
        if isinstance(detail, str) and detail:
            text += f" ({detail})"
    return LogEntry(
        time_utc=str(data.get("timestamp_utc") or _utc_now()),
        level=level,
        source="service",
        text=text,
        code=code,
        trace_id=str(data.get("trace_id") or ""),
    )


# --------------------------------------------------------------------------------------
# Connection and dependencies
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ConnectionView:
    """The connection to the service, as the strip and the Project section show it."""

    level: str
    word: str
    detail: str
    action: str
    code: str
    can_reconnect: bool
    live_updates: str


def _stream_interrupted(state: AppState, now_ns: int) -> bool:
    """True when the open project's event stream has been down for longer than the grace."""
    if not state.connected or state.project is None or state.stream_down_since_ns is None:
        return False
    return seconds_between(state.stream_down_since_ns, now_ns) > STREAM_GRACE_S


def connection_view(state: AppState, now_ns: int) -> ConnectionView:
    """Describe the connection: liveness of the service only, never the robot."""
    if state.phase == PHASE_CONNECTED and state.health is not None:
        database_ok = bool(state.health.get("database", {}).get("ok", False))
        version = state.health.get("version", "")
        live = ""
        if state.project is not None:
            if state.stream_phase == "open":
                live = "Live updates on"
            elif _stream_interrupted(state, now_ns):
                live = f"Live updates interrupted, reconnecting (attempt {state.stream_attempt})"
            else:
                live = "Live updates connecting"
        if not database_ok:
            return ConnectionView(
                LEVEL_FAILED,
                "degraded",
                f"The service at {state.base_url} answers, but its state database does not.",
                "Check the service log and restart the service.",
                "",
                True,
                live,
            )
        return ConnectionView(
            LEVEL_VALID,
            "connected",
            f"CortexNav service {version} at {state.base_url}",
            "",
            "",
            False,
            live,
        )
    if state.phase == PHASE_UNREACHABLE and state.connection_error is not None:
        error = state.connection_error
        return ConnectionView(
            LEVEL_UNAVAILABLE,
            "unavailable",
            error.message,
            error.action,
            error.code,
            True,
            "",
        )
    if state.phase == PHASE_CONNECTING:
        return ConnectionView(
            LEVEL_WORKING, "connecting", f"Connecting to {state.base_url}", "", "", False, ""
        )
    return ConnectionView(
        LEVEL_UNAVAILABLE,
        "not connected",
        "The module has not connected to the service yet.",
        "Choose Reconnect.",
        "",
        True,
        "",
    )


@dataclass(frozen=True)
class DependencyRow:
    """One line of the dependency status in the Project section."""

    name: str
    level: str
    word: str
    detail: str


def dependency_rows(state: AppState, now_ns: int) -> tuple[DependencyRow, ...]:
    """Describe what the service depends on. Service liveness and robot readiness are
    separate rows and never stand in for each other."""
    connection = connection_view(state, now_ns)
    rows = [DependencyRow("Service", connection.level, connection.word, connection.detail)]
    if not state.connected or state.health is None:
        return tuple(rows)
    health = state.health
    database = health.get("database", {})
    rows.append(
        DependencyRow(
            "State database",
            LEVEL_VALID if database.get("ok") else LEVEL_FAILED,
            "ok" if database.get("ok") else "failed",
            f"SQLite, journal mode {database.get('journal', 'unknown')}",
        )
    )
    jobs = health.get("jobs", {})
    rows.append(
        DependencyRow(
            "Job workers",
            LEVEL_VALID,
            "ok",
            f"{jobs.get('running', 0)} running, {jobs.get('queued', 0)} queued, "
            f"{jobs.get('max_workers', 0)} at most",
        )
    )
    robot = robot_status(state, now_ns)
    rows.append(DependencyRow("Robot simulation", robot.level, robot.word, robot.detail))
    return tuple(rows)


# --------------------------------------------------------------------------------------
# What the installed service offers
# --------------------------------------------------------------------------------------


def availability(state: AppState, feature_key: str) -> Availability:
    """Say whether the installed service offers a feature.

    The answer comes from the service only: a route it answered as missing, the routes of
    its own OpenAPI description, and the job kinds ``GET /capabilities`` reports a handler
    for. Without any of these the answer is unknown.
    """
    feature = FEATURES[feature_key]
    version = "" if state.health is None else f" (version {state.health.get('version', '?')})"
    lead = f"The installed service{version} does not offer {feature.title} yet"
    if feature_key in state.missing_routes:
        return Availability(False, f"{lead}: {state.missing_routes[feature_key]}")
    known = False
    if state.routes is not None:
        known = True
        if (feature.method, _normalise_route(feature.path)) not in state.routes:
            route = f"{feature.method} {feature.path}"
            return Availability(False, f"{lead}: it has no route {route}.")
    if feature.job_kind is not None and state.capabilities is not None:
        known = True
        kinds = {
            item.get("kind"): bool(item.get("available"))
            for item in state.capabilities.get("job_kinds", [])
        }
        if not kinds.get(feature.job_kind, False):
            return Availability(
                False, f"{lead}: it has no handler for the job kind {feature.job_kind}."
            )
    return Availability(True if known else None)


# --------------------------------------------------------------------------------------
# The four statuses
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TrackingInput:
    """Tracking state reduced to what the status needs.

    ``usable`` is the service's verdict on the pose. ``reason_code`` and ``reason`` explain
    a pose that is not usable. ``acquisition_ns`` is the raw monotonic time at which the
    last accepted frame was acquired (the same clock as this process, on one machine) and
    ``max_age_s`` the oldest such frame that still counts, in seconds.
    """

    running: bool
    usable: bool
    reason_code: str = ""
    reason: str = ""
    acquisition_ns: int | None = None
    max_age_s: float = DEFAULT_MAX_AGE_S
    state: str = "running"
    error: str = ""


@dataclass(frozen=True)
class RobotInput:
    """Robot state reduced to what the status needs.

    ``observed_ns`` is the raw monotonic time at which this was read from the service.
    ``action_state`` is the robot action state when one is known.
    """

    reachable: bool
    ready: bool
    reasons: tuple[str, ...] = ()
    backend_violation: bool = False
    backend_verified: bool = False
    simulation: str = ""
    problem: str = ""
    action_state: str | None = None
    observed_ns: int = 0


@dataclass(frozen=True)
class PlanInput:
    """The current motion plan reduced to what the status needs."""

    plan_id: str
    state: str
    invalidated_reason: str = ""
    target_id: str = ""


def robot_input_from_health(
    health: Mapping[str, Any], now_ns: int, previous: RobotInput | None = None
) -> RobotInput:
    """Read the robot's readiness from the ``robot`` field of a health answer.

    The action state is not part of a health answer and is carried over from ``previous``.
    """
    robot = health.get("robot") or {}
    backend = robot.get("backend") or {}
    return RobotInput(
        reachable=bool(robot.get("bridge_reachable", False)),
        ready=bool(robot.get("ready") or False),
        reasons=tuple(str(reason) for reason in robot.get("not_ready_reasons", [])),
        backend_violation=bool(backend.get("violation", False)),
        backend_verified=bool(backend.get("verified", False)),
        simulation=str(backend.get("simulation", "")),
        problem=str(robot.get("problem") or ""),
        action_state=None if previous is None else previous.action_state,
        observed_ns=now_ns,
    )


def plan_input_from_manifest(
    manifest: Mapping[str, Any], invalidations: Mapping[str, Any]
) -> PlanInput | None:
    """Return the newest stored motion plan, with the reason it was invalidated, if any."""
    plans = list(manifest.get("robot_plans", {}).values())
    if not plans:
        return None
    plan = max(plans, key=lambda item: (str(item.get("updated_utc", "")), str(item.get("id"))))
    mark = invalidations.get(f"robot_plan:{plan['id']}") or {}
    reason = plan.get("invalidated_reason") or mark.get("reason") or ""
    snapshot = plan.get("snapshot") or {}
    return PlanInput(
        plan_id=str(plan["id"]),
        state=str(plan.get("state", "")),
        invalidated_reason=str(reason),
        target_id=str(snapshot.get("target_id", "")),
    )


def _blocked(state: AppState, key: str, title: str) -> Status | None:
    """The status every item shares while the service or the project is missing."""
    if not state.connected:
        return Status(key, title, LEVEL_UNAVAILABLE, "unavailable", _NOT_REACHABLE)
    if state.project is None:
        return Status(key, title, LEVEL_UNAVAILABLE, "no project", f"{_NO_PROJECT}.")
    return None


def _unconfirmed(state: AppState, now_ns: int, status: Status) -> Status:
    """Downgrade a status that rests on events while the event stream is interrupted."""
    if status.level in (LEVEL_VALID, LEVEL_FAILED) and _stream_interrupted(state, now_ns):
        return Status(
            status.key,
            status.title,
            LEVEL_STALE,
            "not confirmed",
            "Live updates are interrupted, so this may have changed. Last known: "
            f"{status.headline}. {status.detail}".rstrip(),
        )
    return status


_REGISTRATION_WORDS = {
    "insufficient_data": "too few points",
    "degenerate_geometry": "points unsuitable",
    "excessive_residual": "residual too high",
    "failed_computation": "failed",
}


def newest(items: Iterable[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """The most recently created of some stored results, or ``None`` when there is none."""
    found = list(items)
    if not found:
        return None
    return max(found, key=lambda item: (str(item.get("created_utc", "")), str(item.get("id"))))


_OBJECT_NAMES = {
    "point_registration": "the fiducial registration",
    "image_registration": "the image registration",
    "robot_plan": "the motion plan",
    "report": "the report",
    "target": "the target",
    "volume": "the image",
}
_OBJECT_KEY = re.compile(rf"\b({'|'.join(_OBJECT_NAMES)}):[A-Za-z0-9_.-]*[A-Za-z0-9]")


def _sentence(text: Any) -> str:
    """Return a reason of the service as a sentence another sentence can follow.

    Object keys such as ``robot_plan:plan_7`` are written as what they name.
    """
    found = _OBJECT_KEY.sub(lambda match: _OBJECT_NAMES[match[1]], str(text).strip())
    found = found[:1].upper() + found[1:]
    return found if not found or found[-1] in ".:!?" else f"{found}."


def _count(number: int, noun: str) -> str:
    """Return ``1 file``, ``3 files``: a number with its noun in the right form."""
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _refused_by_navigation(state: AppState) -> dict[str, Any] | None:
    """The reason navigation gives for not using the stored registration, if it gives one.

    Navigation checks the registration against the present revisions of its inputs each
    time it is evaluated, so it can refuse a registration that carries no stored mark.
    """
    for link in (state.navigation or {}).get("chain", []):
        if link.get("child_frame") != "image_reference" or link.get("valid"):
            continue
        if link.get("transform") is not None and link.get("reason"):
            return {"reason": str(link["reason"])}
    return None


def failed_attempt(state: AppState, kind: str, collection: str) -> str:
    """Why the newest job of a kind failed, or an empty text when it did not fail.

    A stored result that is newer than the failed job makes the failure history.
    """
    job = newest(item for item in state.jobs.values() if item.get("kind") == kind)
    if job is None or job.get("state") != "FAILED":
        return ""
    result = newest(state.manifest.get(collection, {}).values())
    if result is not None and str(result.get("created_utc", "")) > str(job.get("created_utc", "")):
        return ""
    error = job.get("error") or {}
    text = " ".join(part for part in (error.get("message", ""), error.get("action", "")) if part)
    return str(text) or "The job failed without a message. See its log in the Results section."


def registration_status(state: AppState, now_ns: int) -> Status:
    """Quality of the newest fiducial registration of the open project."""
    key, title = "registration", "Registration"
    blocked = _blocked(state, key, title)
    if blocked is not None:
        return blocked
    running = state.active_jobs("point_registration")
    if running:
        message = running[0].get("progress_message") or "The registration job is running"
        return Status(key, title, LEVEL_WORKING, "registering", str(message))
    failure = failed_attempt(state, "point_registration", "point_registrations")
    if failure:
        return _unconfirmed(state, now_ns, Status(key, title, LEVEL_FAILED, "failed", failure))
    result = newest(state.manifest.get("point_registrations", {}).values())
    if result is None:
        return Status(
            key,
            title,
            LEVEL_UNAVAILABLE,
            "not registered",
            "Mark fiducial pairs and register them.",
        )
    object_key = f"point_registration:{result['id']}"
    project = state.project or {}
    mark = project.get("invalidations", {}).get(object_key)
    view = state.point_registration or {}
    if mark is None and view.get("stale") and view["registration"]["id"] == result["id"]:
        mark = view.get("invalidation") or {}
    if mark is None:
        mark = _refused_by_navigation(state)
    if mark is not None:
        status = Status(
            key,
            title,
            LEVEL_STALE,
            "no longer valid",
            f"{_sentence(mark.get('reason') or 'An input changed')} Register the fiducials again.",
        )
    elif object_key in project.get("status", {}).get("unavailable_objects", []):
        status = Status(
            key,
            title,
            LEVEL_FAILED,
            "file missing",
            "A file this registration needs is missing or damaged. See the integrity "
            "findings in the Project section.",
        )
    elif result.get("status") != "valid":
        word = _REGISTRATION_WORDS.get(str(result.get("status")), "failed")
        detail = result.get("status_detail") or "The registration did not pass its checks."
        status = Status(key, title, LEVEL_FAILED, word, str(detail))
    else:
        used = sum(1 for residual in result.get("residuals", []) if residual.get("used_in_fit"))
        fre = formatting.length_mm(result.get("fre_rms_m"))
        status = Status(
            key,
            title,
            LEVEL_VALID,
            "valid",
            f"Fiducial registration error {fre} mm RMS over {_count(used, 'fiducial')}. "
            "This is not the error at a target.",
        )
    return _unconfirmed(state, now_ns, status)


def tracking_status(state: AppState, now_ns: int) -> Status:
    """Freshness of tracking. A pose is current only while its last accepted frame is young."""
    key, title = "tracking", "Tracking"
    blocked = _blocked(state, key, title)
    if blocked is not None:
        return blocked
    offered = availability(state, "tracking")
    if offered.offered is False:
        return Status(key, title, LEVEL_UNAVAILABLE, "not offered", offered.statement)
    tracking = state.tracking
    if tracking is not None and tracking.state == "failed":
        detail = tracking.error or "The camera source failed."
        return Status(key, title, LEVEL_FAILED, "failed", f"{detail} Start tracking again.")
    if tracking is not None and tracking.state in ("ended", "stopped"):
        return Status(
            key, title, LEVEL_UNAVAILABLE, "stopped", "Tracking has stopped. Start it again."
        )
    if tracking is None or not tracking.running:
        return Status(
            key, title, LEVEL_UNAVAILABLE, "not started", "Tracking is not running. Start it."
        )
    age_s = (
        None
        if tracking.acquisition_ns is None
        else seconds_between(tracking.acquisition_ns, now_ns)
    )
    if not tracking.usable and age_s is None and tracking.reason_code == "TRACKING_UNAVAILABLE":
        # The session runs and has not delivered a frame yet: nothing was refused.
        detail = tracking.reason or "No camera frame has been received yet."
        return Status(key, title, LEVEL_UNAVAILABLE, "waiting", detail)
    if not tracking.usable and tracking.reason_code != "TRACKING_STALE":
        detail = tracking.reason or "The newest camera frame was rejected."
        return Status(key, title, LEVEL_FAILED, "pose rejected", detail)
    if age_s is None:
        return Status(
            key, title, LEVEL_UNAVAILABLE, "waiting", "No camera frame has been accepted yet."
        )
    limit_s = tracking.max_age_s
    detail = (
        f"The last accepted frame is {formatting.age_ms(age_s, limit_s)} ms old; "
        f"the limit is {formatting.limit_ms(limit_s)} ms."
    )
    if age_s > limit_s:
        return Status(key, title, LEVEL_STALE, "stale", detail)
    if not tracking.usable:
        # The service refused the frame as too old. Its reason carries the age it saw.
        reason = tracking.reason or "The service reports that the last accepted frame is too old."
        return Status(key, title, LEVEL_STALE, "stale", reason)
    return Status(key, title, LEVEL_VALID, "current", detail)


def tracking_turns_stale_ns(state: AppState) -> int | None:
    """When the newest accepted frame crosses the age limit, on the raw monotonic clock.

    ``None`` while no frame is counted. The panel is redrawn at this moment, so that a
    status never says "current" for longer than the limit allows.
    """
    tracking = state.tracking
    if tracking is None or not tracking.running or tracking.acquisition_ns is None:
        return None
    return tracking.acquisition_ns + round(tracking.max_age_s * NS_PER_S) + 1


_ACTION_WORDS = {
    "PLANNING": (LEVEL_WORKING, "planning"),
    "EXECUTING": (LEVEL_WORKING, "moving"),
    "STOPPING": (LEVEL_WORKING, "stopping"),
    "ABORTED": (LEVEL_FAILED, "motion failed"),
    "UNKNOWN": (LEVEL_FAILED, "outcome unknown"),
}


def robot_status(state: AppState, now_ns: int) -> Status:
    """Readiness of the robot simulation. It is never inferred from the service's liveness."""
    key, title = "robot", "Robot"
    if not state.connected:
        return Status(key, title, LEVEL_UNAVAILABLE, "unavailable", _NOT_REACHABLE)
    robot = state.robot
    if robot is None:
        return Status(
            key, title, LEVEL_UNAVAILABLE, "unknown", "The robot state has not been read yet."
        )
    if not robot.reachable:
        problem = robot.problem or "The robot bridge does not answer."
        return Status(
            key,
            title,
            LEVEL_UNAVAILABLE,
            "not connected",
            f"{problem} Start the robot simulation; the service itself is running.",
        )
    if robot.backend_violation:
        return Status(
            key,
            title,
            LEVEL_FAILED,
            "wrong backend",
            "The robot stack reports a hardware plugin other than mock hardware. Nothing is "
            "sent to it.",
        )
    silent_s = seconds_between(robot.observed_ns, now_ns)
    if silent_s > HEALTH_STALE_S:
        return Status(
            key,
            title,
            LEVEL_STALE,
            "stale",
            f"The robot state was last read {formatting.age(silent_s)} ago.",
        )
    if robot.action_state in _ACTION_WORDS:
        level, word = _ACTION_WORDS[robot.action_state]
        detail = {
            "STOPPING": "A stop was requested. The robot has not acknowledged it yet.",
            "UNKNOWN": "The end of the last motion was not observed. Wait for the bridge to "
            "confirm the robot's state.",
            "ABORTED": "The last motion ended before its goal. Plan again.",
        }.get(robot.action_state, f"The robot is {word}.")
        return Status(key, title, level, word, detail)
    if not robot.ready:
        reasons = "; ".join(robot.reasons) or "the robot stack is still starting"
        return Status(key, title, LEVEL_FAILED, "not ready", f"The robot is not ready: {reasons}.")
    return Status(
        key,
        title,
        LEVEL_VALID,
        "ready",
        robot.simulation or "The robot simulation is ready.",
    )


_PLAN_WORDS = {
    "PLANNING": (LEVEL_WORKING, "planning", "The planner is working."),
    "READY": (LEVEL_VALID, "ready", "The plan is valid and can be executed."),
    "EXECUTING": (LEVEL_WORKING, "running", "The robot is following the plan."),
    "STOPPING": (LEVEL_WORKING, "stopping", "A stop was requested and not yet acknowledged."),
    "STOPPED": (LEVEL_STALE, "stopped", "The motion was stopped on its way. Plan again."),
    "SUCCEEDED": (
        LEVEL_VALID,
        "completed",
        "The robot followed the plan to its end. Plan again for another motion.",
    ),
    "ABORTED": (LEVEL_FAILED, "motion failed", "The motion ended before its goal. Plan again."),
    "UNKNOWN": (
        LEVEL_FAILED,
        "outcome unknown",
        "The end of the motion was not observed. Wait for the robot state, then plan again.",
    ),
}


def _plan_change(state: AppState, plan: PlanInput) -> str:
    """What navigation found changed since a waiting plan was made, or an empty text.

    Navigation checks the plan against the present state each time it is evaluated, which
    is earlier than the mark the service stores with the plan.
    """
    validity = (state.navigation or {}).get("plan") or {}
    if plan.state != "READY" or validity.get("plan_id") != plan.plan_id:
        return ""
    found = validity.get("invalidations") or []
    return str(found[0].get("message", "")) if found else ""


def plan_status(state: AppState, now_ns: int) -> Status:
    """Validity of the newest motion plan."""
    key, title = "plan", "Plan"
    blocked = _blocked(state, key, title)
    if blocked is not None:
        return blocked
    if state.active_jobs("robot_plan"):
        return Status(key, title, LEVEL_WORKING, "planning", "The planning job is running.")
    failure = failed_attempt(state, "robot_plan", "robot_plans")
    if failure:
        return _unconfirmed(
            state, now_ns, Status(key, title, LEVEL_FAILED, "planning failed", failure)
        )
    plan = state.plan
    if plan is None:
        return Status(
            key,
            title,
            LEVEL_UNAVAILABLE,
            "none yet",
            "Select a target and plan an approach.",
        )
    change = plan.invalidated_reason or _plan_change(state, plan)
    if change:
        status = Status(
            key,
            title,
            LEVEL_STALE,
            "no longer valid",
            f"{_sentence(change)} Plan again before executing.",
        )
    else:
        level, word, detail = _PLAN_WORDS.get(
            plan.state,
            (LEVEL_FAILED, "outcome unknown", f"The service gave the plan state {plan.state}."),
        )
        status = Status(key, title, level, word, detail)
    return _unconfirmed(state, now_ns, status)


def invalidation_notice(state: AppState, now_ns: int) -> Status | None:
    """The registration or plan that an edit or a movement has ended, if there is one.

    It is shown under the strip in words, whatever section is open. A registration comes
    first, because a plan depends on it.
    """
    for status in (registration_status(state, now_ns), plan_status(state, now_ns)):
        if status.word == "no longer valid":
            return status
    return None


def status_strip(state: AppState, now_ns: int) -> tuple[Status, Status, Status, Status]:
    """The four statuses of the strip: registration, tracking, robot, plan."""
    return (
        registration_status(state, now_ns),
        tracking_status(state, now_ns),
        robot_status(state, now_ns),
        plan_status(state, now_ns),
    )


# --------------------------------------------------------------------------------------
# What each control may do
# --------------------------------------------------------------------------------------


def _needs_project(state: AppState) -> Permission | None:
    if not state.connected:
        return _denied("The service is not reachable. Choose Reconnect.")
    if state.project is None:
        return _denied(_NO_PROJECT + ".")
    return None


def _needs_feature(state: AppState, feature_key: str) -> Permission | None:
    blocked = _needs_project(state)
    if blocked is not None:
        return blocked
    offered = availability(state, feature_key)
    if offered.offered is False:
        return _denied(offered.statement)
    return None


def _job_permissions(job: Mapping[str, Any] | None) -> tuple[Permission, Permission]:
    if job is None:
        nothing = _denied("Select a job first.")
        return nothing, nothing
    if job.get("state") in ACTIVE_JOB_STATES:
        cancel = (
            _denied("Cancellation was already requested; the job is stopping.")
            if job.get("state") == "CANCEL_REQUESTED"
            else _ALLOWED
        )
        return cancel, _denied("The job has not finished yet.")
    return _denied(f"The job has already finished ({str(job.get('state')).lower()})."), _ALLOWED


def controls(
    state: AppState, now_ns: int, selected_job_id: str | None = None
) -> dict[str, Permission]:
    """For every control of the panel, whether it may be used now and why not.

    The service still decides: these rules only keep a request from being sent when its
    refusal is already certain.
    """
    connected = _ALLOWED if state.connected else _denied("The service is not reachable.")
    project = _needs_project(state) or _ALLOWED
    volumes = state.manifest.get("volumes", {})
    place = project
    if project.allowed and not volumes:
        place = _denied("Import a volume first: a point is marked in an image.")
    elif project.allowed and state.active_volume_id not in state.shown_volume_ids:
        place = _denied("Show the image in the views first, then mark points on it.")
    target = state.target(state.selected_target_id or "")
    pair = state.fiducial(state.selected_fiducial_id or "")
    cancel, rerun = _job_permissions(state.jobs.get(selected_job_id or ""))
    registration = _needs_feature(state, "point_registration") or _ALLOWED
    if registration.allowed and state.active_jobs("point_registration"):
        registration = _denied("A fiducial registration is already running.")
    elif registration.allowed and not any(
        fiducial_use(item) == USE_FIT for item in state.fiducials
    ):
        registration = _denied("Mark fiducial pairs first; none is included in the fit.")
    execute = _needs_feature(state, "robot_execution") or _ALLOWED
    if execute.allowed:
        plan, robot = plan_status(state, now_ns), robot_status(state, now_ns)
        tracking = tracking_status(state, now_ns)
        validity = (state.navigation or {}).get("plan") or {}
        refusals = [*validity.get("invalidations", []), *validity.get("blocks", [])]
        blocking = next(
            (
                status
                for status, passes in (
                    (plan, plan.level == LEVEL_VALID and plan.word == "ready"),
                    (robot, robot.level == LEVEL_VALID),
                    (tracking, tracking.level == LEVEL_VALID),
                )
                if not passes
            ),
            None,
        )
        if blocking is not None:
            execute = _denied(f"{blocking.headline}. {blocking.detail}")
        elif validity and not validity.get("executable", False):
            first = refusals[0].get("message", "") if refusals else "The plan cannot run now."
            execute = _denied(str(first))
    setup = _needs_feature(state, "navigation_setup") or _ALLOWED
    start = _needs_feature(state, "tracking") or _ALLOWED
    stop_tracking = start
    running = state.tracking is not None and state.tracking.running
    stored = state.setup or {}
    if start.allowed and stored.get("installed") and not stored.get("usable"):
        problem = (stored.get("problem") or {}).get("message", "")
        start = _denied(f"The stored navigation setup cannot be used. {problem}".strip())
    elif start.allowed and running:
        start = _denied("Tracking is already running.")
    if stop_tracking.allowed and not running:
        stop_tracking = _denied("Tracking is not running.")
    simulate = _needs_feature(state, "tracking_simulation") or _ALLOWED
    if simulate.allowed and not running:
        simulate = _denied("Start tracking with the simulated camera first.")
    elif simulate.allowed and (state.tracking_document or {}).get("simulation") is None:
        simulate = _denied("A recorded sequence cannot be changed.")
    planning = _needs_feature(state, "robot_plan") or _ALLOWED
    refused = state.errors.get("approach")
    if planning.allowed and state.selected_target_id is None:
        planning = _denied("Select a navigation target first.")
    elif planning.allowed and state.active_jobs("robot_plan"):
        planning = _denied("A plan is already being computed.")
    elif planning.allowed and refused is not None:
        planning = _denied(f"The service refuses this approach. {refused.message}")
    selected_point = (
        _ALLOWED if (target or pair) else _denied("Select a target or a fiducial first.")
    )
    return {
        "reconnect": _ALLOWED,
        "create_project": connected,
        "open_project": connected,
        "save_project": project,
        "check_integrity": project,
        "show_volume": project if volumes else _denied("The project has no volume yet."),
        "import_volume": _needs_feature(state, "volume_import") or _ALLOWED,
        "place_target": place,
        "place_fiducial": place,
        "edit_point": selected_point if project.allowed else project,
        "delete_point": selected_point if project.allowed else project,
        "register_points": registration,
        "register_images": _needs_feature(state, "image_registration") or _ALLOWED,
        "install_setup": setup,
        "start_tracking": start,
        "stop_tracking": stop_tracking,
        "simulate": simulate,
        "plan": planning,
        "execute": execute,
        "stop_robot": _needs_feature(state, "robot_stop") or _ALLOWED,
        "generate_report": _needs_feature(state, "report") or _ALLOWED,
        "cancel_job": cancel if project.allowed else project,
        "rerun_job": rerun if project.allowed else project,
    }


# --------------------------------------------------------------------------------------
# Project
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class IntegrityRow:
    """One artifact problem: the file, what is wrong with it and what depends on it."""

    artifact_id: str
    problem: str
    message: str
    dependants: tuple[str, ...]


@dataclass(frozen=True)
class ProjectView:
    """The open project as the Project section shows it."""

    project_id: str
    name: str
    directory: str
    artifact_directory: str
    saved: str
    generation: int
    counts: tuple[tuple[str, int], ...]
    integrity_level: str
    integrity_word: str
    integrity_detail: str
    invalid: tuple[tuple[str, str], ...]
    recovered_from_backup: bool


def integrity_rows(state: AppState) -> tuple[IntegrityRow, ...]:
    """The artifact problems of the last integrity check of the open project."""
    if state.project is None:
        return ()
    issues = state.project.get("integrity", {}).get("issues", [])
    return tuple(
        IntegrityRow(
            artifact_id=str(issue.get("artifact_id", "")),
            problem=str(issue.get("problem", "")),
            message=str(issue.get("message", "")),
            dependants=tuple(str(item) for item in issue.get("dependants", [])),
        )
        for issue in issues
    )


_COUNT_LABELS = (
    ("volumes", "Volumes"),
    ("targets", "Targets"),
    ("fiducials", "Fiducial pairs"),
    ("point_registrations", "Fiducial registrations"),
    ("image_registrations", "Image registrations"),
    ("robot_plans", "Motion plans"),
    ("reports", "Reports"),
    ("artifacts", "Files"),
)


def project_view(state: AppState) -> ProjectView | None:
    """Describe the open project, or return ``None`` without one."""
    project = state.project
    if project is None:
        return None
    integrity = project.get("integrity", {})
    issues = integrity.get("issues", [])
    checked = formatting.utc_display(integrity.get("checked_utc"))
    mode = integrity.get("mode", "")
    if issues:
        level, word = LEVEL_FAILED, _count(len(issues), "problem")
        detail = (
            f"{len(issues)} of {_count(int(integrity.get('artifact_count', 0)), 'file')} missing "
            "or damaged. The objects that need them cannot be used."
        )
    else:
        level, word = LEVEL_VALID, "intact"
        detail = (
            f"{_count(int(integrity.get('artifact_count', 0)), 'file')} checked by {mode} at "
            f"{checked}; none is missing or damaged."
        )
    invalid = tuple(
        (str(key), str(mark.get("reason", "")))
        for key, mark in sorted(project.get("invalidations", {}).items())
    )
    counts = project.get("counts", {})
    directory = str(project.get("path", ""))
    return ProjectView(
        project_id=str(project["id"]),
        name=str(project.get("name", "")),
        directory=directory,
        artifact_directory=f"{directory}/artifacts" if directory else "",
        saved=formatting.utc_display(project.get("updated_utc")),
        generation=int(project.get("generation", 0)),
        counts=tuple((label, int(counts[key])) for key, label in _COUNT_LABELS if key in counts),
        integrity_level=level,
        integrity_word=word,
        integrity_detail=detail,
        invalid=invalid,
        recovered_from_backup=bool(integrity.get("recovered_from_backup", False)),
    )


# --------------------------------------------------------------------------------------
# Volumes
# --------------------------------------------------------------------------------------


_ORIGIN_LABELS = {
    "synthetic_phantom": "Generated phantom",
    "public_sample": "Public sample image",
    "imported": "Imported image",
}


@dataclass(frozen=True)
class VolumeRow:
    """One volume of the project. Spacing is shown in millimetres."""

    volume_id: str
    label: str
    role: str
    origin: str
    frame: str
    shape: str
    spacing_mm: str
    artifact_id: str
    available: bool
    shown: bool
    active: bool


def volume_rows(state: AppState) -> tuple[VolumeRow, ...]:
    """The volumes of the open project, the reference image first."""
    rows = []
    unavailable = set((state.project or {}).get("status", {}).get("unavailable_objects", []))
    for volume_id, volume in state.manifest.get("volumes", {}).items():
        affine = volume["affine_ras_m_from_voxel"]
        spacing_m = [
            sum(affine[row][column] ** 2 for row in range(3)) ** 0.5 for column in range(3)
        ]
        reference = volume.get("frame") == "image_reference"
        rows.append(
            VolumeRow(
                volume_id=str(volume_id),
                label=str(volume.get("label", volume_id)),
                role="Reference image" if reference else "Moving image",
                origin=_ORIGIN_LABELS.get(str(volume.get("data_origin")), "Imported image"),
                frame=str(volume.get("frame", "")),
                shape=" x ".join(str(size) for size in volume.get("shape_ijk", [])),
                spacing_mm=" x ".join(formatting.length_mm(value) for value in spacing_m),
                artifact_id=str(volume.get("artifact", {}).get("id", "")),
                available=f"volume:{volume_id}" not in unavailable,
                shown=str(volume_id) in state.shown_volume_ids,
                active=str(volume_id) == state.active_volume_id,
            )
        )
    return tuple(sorted(rows, key=lambda row: (row.role != "Reference image", row.label)))


# --------------------------------------------------------------------------------------
# Targets and fiducials
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetRow:
    """One target. ``position_mm`` holds R, A and S in millimetres in ``frame``."""

    target_id: str
    label: str
    role: str
    position_mm: tuple[str, str, str]
    frame: str
    volume_id: str
    revision: int
    selected: bool
    valid: bool


def target_rows(state: AppState) -> tuple[TargetRow, ...]:
    """The targets of the open project, navigation targets first, then by label."""
    invalid = (state.project or {}).get("invalidations", {})
    rows = [
        TargetRow(
            target_id=str(target["id"]),
            label=str(target.get("label", "")),
            role=str(target.get("role", "navigation")),
            position_mm=formatting.point_mm(target["position_m"]),
            frame=str(target.get("frame", "")),
            volume_id=str(target.get("source_volume_id") or ""),
            revision=int(target.get("revision", 0)),
            selected=target["id"] == state.selected_target_id,
            valid=f"target:{target['id']}" not in invalid,
        )
        for target in state.targets
    ]
    return tuple(sorted(rows, key=lambda row: (row.role != "navigation", row.label, row.target_id)))


def fiducial_use(pair: Mapping[str, Any]) -> str:
    """How a fiducial pair is used: in the fit, for evaluation only, or not at all.

    A pair marked ``evaluation_only`` is held out of every fit and only measures error at
    an independent point. Otherwise it takes part in the fit when it and both of its
    points are included, and is left out entirely when not.
    """
    included = (
        pair.get("included", True)
        and pair.get("image_point", {}).get("included", True)
        and pair.get("phantom_point", {}).get("included", True)
    )
    if not included:
        return USE_EXCLUDED
    return USE_EVALUATION if pair.get("evaluation_only", False) else USE_FIT


@dataclass(frozen=True)
class FiducialRow:
    """One fiducial pair.

    ``image_mm`` is R, A, S in millimetres in the image frame; ``phantom_mm`` is x, y, z in
    millimetres in ``phantom``. ``residual_mm`` is the pair's residual after the newest
    valid registration, when there is one.
    """

    pair_id: str
    label: str
    use: str
    image_mm: tuple[str, str, str]
    image_frame: str
    phantom_mm: tuple[str, str, str]
    revision: int
    selected: bool
    residual_mm: str
    outlier: bool


def _current_registration(state: AppState) -> Mapping[str, Any] | None:
    return newest(state.manifest.get("point_registrations", {}).values())


def fiducial_rows(state: AppState) -> tuple[FiducialRow, ...]:
    """The fiducial pairs of the open project, in stored order."""
    registration = _current_registration(state)
    residuals = {
        residual["pair_id"]: residual for residual in (registration or {}).get("residuals", [])
    }
    rows = []
    for pair in state.fiducials:
        residual = residuals.get(pair["id"])
        rows.append(
            FiducialRow(
                pair_id=str(pair["id"]),
                label=str(pair.get("label", "")),
                use=fiducial_use(pair),
                image_mm=formatting.point_mm(pair["image_point"]["position_m"]),
                image_frame=str(pair["image_point"].get("frame", "")),
                phantom_mm=formatting.point_mm(pair["phantom_point"]["position_m"]),
                revision=int(pair.get("revision", 0)),
                selected=pair["id"] == state.selected_fiducial_id,
                residual_mm=formatting.length_mm(
                    None if residual is None else residual["residual_m"]
                ),
                outlier=bool(
                    residual is not None
                    and residual.get("used_in_fit", True)
                    and not residual.get("inlier", True)
                ),
            )
        )
    return tuple(rows)


@dataclass(frozen=True)
class PointDetail:
    """Coordinates of the selected point, each space on its own line.

    ``image_mm`` is the image physical position (R, A, S in millimetres) in ``frame``.
    ``voxel`` is the continuous voxel index (i, j, k, no unit) in ``volume_id``, or ``None``
    when the volume is not in the project. ``phantom_mm`` is set for a fiducial pair only.
    """

    title: str
    kind: str
    frame: str
    volume_id: str
    image_mm: tuple[str, str, str]
    voxel: tuple[str, str, str] | None
    phantom_mm: tuple[str, str, str] | None
    revision: int


def _voxel_texts(
    state: AppState, volume_id: str | None, position_m: Any
) -> tuple[str, str, str] | None:
    volume = state.manifest.get("volumes", {}).get(volume_id or "")
    if volume is None:
        return None
    try:
        index = voxel_index_from_position_m(volume["affine_ras_m_from_voxel"], position_m)
    except ValueError:
        return None
    i, j, k = formatting.align([formatting.index(value) for value in index])
    return (i, j, k)


def point_detail(state: AppState) -> PointDetail | None:
    """Describe the selected target or, failing that, the selected fiducial pair."""
    target = state.target(state.selected_target_id or "")
    if target is not None:
        role = "Evaluation target" if target.get("role") == "evaluation" else "Navigation target"
        return PointDetail(
            title=f"{target.get('label', target['id'])}",
            kind=role,
            frame=str(target.get("frame", "")),
            volume_id=str(target.get("source_volume_id") or ""),
            image_mm=formatting.point_mm(target["position_m"]),
            voxel=_voxel_texts(state, target.get("source_volume_id"), target["position_m"]),
            phantom_mm=None,
            revision=int(target.get("revision", 0)),
        )
    pair = state.fiducial(state.selected_fiducial_id or "")
    if pair is None:
        return None
    image = pair["image_point"]
    kinds = {
        USE_FIT: "Fiducial used in the fit",
        USE_EVALUATION: "Fiducial for evaluation only",
        USE_EXCLUDED: "Fiducial excluded",
    }
    return PointDetail(
        title=f"{pair.get('label', pair['id'])}",
        kind=kinds[fiducial_use(pair)],
        frame=str(image.get("frame", "")),
        volume_id=str(image.get("source_volume_id") or ""),
        image_mm=formatting.point_mm(image["position_m"]),
        voxel=_voxel_texts(state, image.get("source_volume_id"), image["position_m"]),
        phantom_mm=formatting.point_mm(pair["phantom_point"]["position_m"]),
        revision=int(pair.get("revision", 0)),
    )


def target_body(target: Mapping[str, Any], **changes: Any) -> dict[str, Any]:
    """Return the request body that stores ``target`` with ``changes`` applied.

    The service replaces a target as a whole, so every field is sent. Positions stay in
    metres.
    """
    body = {
        "label": target["label"],
        "frame": target["frame"],
        "position_m": list(target["position_m"]),
        "source_volume_id": target["source_volume_id"],
        "source_markup_id": target.get("source_markup_id"),
        "role": target.get("role", "navigation"),
    }
    body.update(changes)
    return body


def _point_body(point: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "frame": point["frame"],
        "position_m": list(point["position_m"]),
        "covariance_m2": point.get("covariance_m2"),
        "provenance": point.get("provenance", "slicer_markup"),
        "included": point.get("included", True),
        "source_volume_id": point.get("source_volume_id"),
        "source_markup_id": point.get("source_markup_id"),
    }


def fiducial_pair_body(pair: Mapping[str, Any], *, use: str | None = None) -> dict[str, Any]:
    """Return the request body of one stored fiducial pair, optionally with a new use.

    The phantom side is sent the way it was stored: as the id of a fiducial of the phantom
    design when the pair names one, otherwise as explicit coordinates in metres.

    ``use`` is ``fit``, ``evaluation`` or ``excluded``. Changing it sets the pair's
    inclusion and its evaluation mark and leaves both points included, so the pair alone
    says how it is used.
    """
    body: dict[str, Any] = {
        "id": pair["id"],
        "label": pair["label"],
        "image_point": _point_body(pair["image_point"]),
        "included": pair.get("included", True),
        "evaluation_only": pair.get("evaluation_only", False),
        "weight": pair.get("weight", 1.0),
        "measurement": dict(pair.get("measurement", {})),
    }
    if pair.get("phantom_fiducial_id"):
        body["phantom_fiducial_id"] = pair["phantom_fiducial_id"]
    else:
        body["phantom_point"] = _point_body(pair["phantom_point"])
    if use is not None:
        body["included"] = use != USE_EXCLUDED
        body["evaluation_only"] = use == USE_EVALUATION
        body["image_point"]["included"] = True
        if "phantom_point" in body:
            body["phantom_point"]["included"] = True
    return body


# --------------------------------------------------------------------------------------
# Registration results
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ResidualRow:
    """Residual of one fiducial pair, in millimetres, in the phantom frame."""

    pair_id: str
    label: str
    residual_mm: str
    used: bool
    inlier: bool


@dataclass(frozen=True)
class RegistrationView:
    """The newest fiducial registration as the Register section shows it."""

    registration_id: str
    status: Status
    method: str
    created: str
    fre_mm: str
    residuals: tuple[ResidualRow, ...]
    transform_id: str
    matrix_lines: tuple[str, ...]


def registration_view(state: AppState, now_ns: int) -> RegistrationView | None:
    """Describe the newest fiducial registration, or return ``None`` without one."""
    result = _current_registration(state)
    if result is None:
        return None
    labels = {pair["id"]: str(pair.get("label", pair["id"])) for pair in state.fiducials}
    rows = tuple(
        ResidualRow(
            pair_id=str(residual["pair_id"]),
            label=labels.get(residual["pair_id"], str(residual["pair_id"])),
            residual_mm=formatting.length_mm(residual.get("residual_m")),
            used=bool(residual.get("used_in_fit")),
            inlier=bool(residual.get("inlier")),
        )
        for residual in result.get("residuals", [])
    )
    transform_id = str(result.get("T_phantom_from_image_id") or "")
    transform = state.manifest.get("transforms", {}).get(transform_id)
    lines = () if transform is None else tuple(formatting.matrix_lines(transform["matrix"]))
    return RegistrationView(
        registration_id=str(result["id"]),
        status=registration_status(state, now_ns),
        method=str(result.get("parameters", {}).get("method", "")).replace("_", " "),
        created=formatting.utc_display(result.get("created_utc")),
        fre_mm=formatting.length_mm(result.get("fre_rms_m")),
        residuals=rows,
        transform_id=transform_id,
        matrix_lines=lines,
    )


def residual_segments(state: AppState) -> list[tuple[Any, Any, bool]]:
    """Residual of every fitted pair as a segment in the image frame, in metres.

    Each segment runs from the marked image point to where the pair's phantom point lies
    in the image under the newest registration, with whether the pair is an inlier. Its
    length is the pair's residual. Empty without a registration transform.
    """
    view = state.point_registration
    transform = None if view is None else view.get("T_phantom_from_image")
    if view is None or transform is None:
        return []
    rows = transform["matrix"]
    rotation = [[float(rows[r][c]) for c in range(3)] for r in range(3)]
    offset = [float(rows[r][3]) for r in range(3)]
    inliers = {
        residual["pair_id"]: bool(residual.get("inlier", True))
        for residual in view["registration"].get("residuals", [])
        if residual.get("used_in_fit")
    }
    segments = []
    for pair in state.fiducials:
        if pair["id"] not in inliers:
            continue
        phantom = pair["phantom_point"]["position_m"]
        shifted = [float(phantom[r]) - offset[r] for r in range(3)]
        # The rotation is orthonormal, so its inverse is its transpose.
        in_image = [sum(rotation[r][c] * shifted[r] for r in range(3)) for c in range(3)]
        segments.append((list(pair["image_point"]["position_m"]), in_image, inliers[pair["id"]]))
    return segments


@dataclass(frozen=True)
class IndependentErrorView:
    """Error at points that took no part in the fit, in millimetres; not FRE."""

    count: int
    rms_mm: str
    median_mm: str
    p95_mm: str
    max_mm: str
    absent_reason: str


def independent_error_view(state: AppState) -> IndependentErrorView | None:
    """Independent error of the newest fiducial registration, when it has been read."""
    view = state.point_registration
    if view is None:
        return None
    error = view.get("independent_error")
    if error is None:
        reason = str(view.get("independent_error_absent_reason") or "")
        return IndependentErrorView(0, *([formatting.MISSING] * 4), absent_reason=reason)
    return IndependentErrorView(
        count=int(error.get("count", 0)),
        rms_mm=formatting.length_mm(error.get("rms_m")),
        median_mm=formatting.length_mm(error.get("median_m")),
        p95_mm=formatting.length_mm(error.get("p95_m")),
        max_mm=formatting.length_mm(error.get("max_m")),
        absent_reason="",
    )


@dataclass(frozen=True)
class ComparisonRow:
    """One stored registration in the comparison table of the Results section."""

    key: str
    kind: str
    name: str
    level: str
    word: str
    fre_mm: str
    independent_rms_mm: str
    detail: str
    seconds: str


def _comparison_status(row: Mapping[str, Any]) -> tuple[str, str]:
    if row.get("stale"):
        return LEVEL_STALE, "no longer valid"
    if row.get("usable"):
        return LEVEL_VALID, "valid"
    return LEVEL_FAILED, _REGISTRATION_WORDS.get(str(row.get("status")), "failed")


def comparison_rows(state: AppState) -> tuple[ComparisonRow, ...]:
    """Every stored registration side by side, newest first, from the service's listing."""
    listing = state.registrations
    if listing is None:
        return ()
    rows = []
    for row in listing.get("point_registrations", []):
        level, word = _comparison_status(row)
        independent = row.get("independent_error") or {}
        rows.append(
            (
                str(row.get("created_utc", "")),
                ComparisonRow(
                    key=f"point:{row['id']}",
                    kind="Fiducials",
                    name=f"{str(row.get('method', '')).replace('_', ' ')} v{row.get('version')}",
                    level=level,
                    word=word,
                    fre_mm=formatting.length_mm(row.get("fre_rms_m")),
                    independent_rms_mm=formatting.length_mm(independent.get("rms_m")),
                    detail=f"{_count(int(row.get('fitted_pair_count', 0)), 'pair')}, "
                    f"{_count(int(row.get('outlier_count', 0)), 'outlier')}",
                    seconds=formatting.fixed(row.get("elapsed_s"), 2),
                ),
            )
        )
    for row in listing.get("image_registrations", []):
        level, word = _comparison_status(row)
        flags = ", ".join(row.get("quality_flags", [])).replace("_", " ") or "no quality flag"
        rows.append(
            (
                str(row.get("created_utc", "")),
                ComparisonRow(
                    key=f"image:{row['id']}",
                    kind="Images",
                    name=f"{row.get('moving_volume_id')} v{row.get('version')}",
                    level=level,
                    word=word,
                    fre_mm=formatting.MISSING,
                    independent_rms_mm=formatting.MISSING,
                    detail=f"{row.get('iterations', 0)} iterations, {flags}",
                    seconds=formatting.fixed(row.get("elapsed_s"), 2),
                ),
            )
        )
    rows.sort(key=lambda item: (item[0], item[1].key), reverse=True)
    return tuple(row for _, row in rows)


@dataclass(frozen=True)
class ReportRow:
    """One stored report. ``state`` says whether its inputs have changed since it was made."""

    report_id: str
    title: str
    created: str
    state: str
    export_artifact_id: str
    export_extension: str


_REPORT_EXTENSIONS = {"html": "html", "markdown": "md"}


def report_rows(state: AppState) -> tuple[ReportRow, ...]:
    """The stored reports, newest first. The file offered for export is the HTML page."""
    listed = {item["report"]["id"]: item for item in (state.report_list or {}).get("reports", [])}
    rows = []
    for report in state.manifest.get("reports", {}).values():
        artifact_ids = report.get("artifact_ids", {})
        role = "html" if "html" in artifact_ids else next(iter(artifact_ids), "")
        view = listed.get(report["id"])
        word = ""
        if view is not None and view["report"].get("revision") == report.get("revision"):
            word = "current" if view.get("current") else "inputs changed"
        rows.append(
            ReportRow(
                report_id=str(report["id"]),
                title=str(report.get("title", "")),
                created=formatting.utc_display(report.get("created_utc")),
                state=word,
                export_artifact_id=str(artifact_ids.get(role, "")),
                export_extension=_REPORT_EXTENSIONS.get(role, role),
            )
        )
    rows.sort(key=lambda row: (row.created, row.report_id), reverse=True)
    return tuple(rows)


@dataclass(frozen=True)
class DesignChoice:
    """A fiducial of the phantom design that a new pair can name."""

    fiducial_id: str
    label: str
    position_mm: tuple[str, str, str]
    used: bool


def design_choices(state: AppState) -> tuple[DesignChoice, ...]:
    """The fiducials of the phantom design, with whether a stored pair already names each."""
    design = state.phantom_design
    if design is None:
        return ()
    used = {pair.get("phantom_fiducial_id") for pair in state.fiducials}
    return tuple(
        DesignChoice(
            fiducial_id=str(item["id"]),
            label=str(item.get("label", item["id"])),
            position_mm=formatting.point_mm(item["position_m"]),
            used=item["id"] in used,
        )
        for item in design.get("fiducials", [])
    )


@dataclass(frozen=True)
class SeriesRow:
    """One DICOM series found under a folder, by technical attributes only."""

    series_key: str
    description: str
    size: str
    supported: bool
    reason: str


def series_rows(state: AppState) -> tuple[SeriesRow, ...]:
    """The DICOM series of the last folder listing."""
    listing = state.series
    if listing is None:
        return ()
    rows = []
    for item in listing.get("series", []):
        number = item.get("series_number")
        name = f"Series {number}" if number is not None else "Series"
        shape = item.get("shape_ijk")
        rows.append(
            SeriesRow(
                series_key=str(item["series_key"]),
                description=f"{name}, {item.get('file_count', 0)} files, "
                f"{item.get('transfer_syntax_name', '')}",
                size=formatting.MISSING if not shape else " x ".join(str(n) for n in shape),
                supported=bool(item.get("supported")),
                reason=str(item.get("unsupported_reason") or ""),
            )
        )
    return tuple(rows)


def image_registration_summary(
    state: AppState, now_ns: int
) -> tuple[Status, tuple[str, ...]] | None:
    """Status and facts of the newest image registration, or ``None`` without one."""
    title = "Image registration"
    running = state.active_jobs("image_registration")
    if running:
        message = running[0].get("progress_message") or "The registration job is running."
        status = Status("image_registration", title, LEVEL_WORKING, "registering", str(message))
        return status, ()
    failure = failed_attempt(state, "image_registration", "image_registrations")
    if failure:
        status = Status("image_registration", title, LEVEL_FAILED, "failed", failure)
        return _unconfirmed(state, now_ns, status), ()
    result = newest(state.manifest.get("image_registrations", {}).values())
    if result is None:
        return None
    key = f"image_registration:{result['id']}"
    mark = (state.project or {}).get("invalidations", {}).get(key)
    if mark is not None:
        reason = _sentence(mark.get("reason") or "An input changed")
        detail = f"{reason} Register the images again."
        status = Status(key, title, LEVEL_STALE, "no longer valid", detail)
    elif result.get("status") != "valid":
        detail = str(result.get("status_detail") or "The registration did not pass its checks.")
        status = Status(key, title, LEVEL_FAILED, "failed", detail)
    else:
        status = Status(key, title, LEVEL_VALID, "valid", "The registration passed its checks.")
    volumes = state.manifest.get("volumes", {})
    names = [
        str(volumes.get(result.get(name), {}).get("label") or result.get(name))
        for name in ("moving_volume_id", "fixed_volume_id")
    ]
    stopped = str(result.get("stop_reason") or "").replace("_", " ")
    facts = [
        f"{names[0]} onto {names[1]}",
        _count(int(result.get("iterations", 0)), "iteration")
        + (f". {_sentence(stopped)}" if stopped else ""),
        f"Final metric {formatting.fixed(result.get('final_metric'), 4)}",
    ]
    return status, tuple(facts)


# --------------------------------------------------------------------------------------
# Frame chain
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ChainRowView:
    """One transform of the frame chain. ``age`` is empty for a transform that does not age."""

    name: str
    source: str
    version: str
    age: str
    level: str
    word: str
    reason: str
    matrix_lines: tuple[str, ...]

    @property
    def description(self) -> str:
        """The whole row in words, with the full name of the transform on its own line."""
        facts = [f"source {self.source}", f"version {self.version}"]
        if self.age:
            facts.append(f"age {self.age}")
        lines = [self.name, f"{self.word.capitalize()}: {', '.join(facts)}"]
        if self.reason:
            lines.append(self.reason)
        return "\n".join(lines)


def chain_rows(navigation: Mapping[str, Any] | None) -> tuple[ChainRowView, ...]:
    """The rows of the frame-chain table, from the service's navigation state.

    Every expected link is a row, also a missing one. A link that breaks the chain carries
    the service's reason in words.
    """
    if navigation is None:
        return ()
    rows = []
    for link in navigation.get("chain", []):
        transform = link.get("transform")
        valid = bool(link.get("valid"))
        if valid:
            level, word = LEVEL_VALID, "valid"
        elif transform is None:
            level, word = LEVEL_UNAVAILABLE, "missing"
        else:
            level, word = LEVEL_FAILED, "invalid"
        age_s = link.get("age_s")
        voxel = transform is not None and transform.get("kind") == "affine"
        rows.append(
            ChainRowView(
                name=str(link.get("name", "")),
                source=str(link.get("source") or formatting.MISSING).replace("_", " "),
                version=formatting.MISSING if link.get("version") is None else str(link["version"]),
                age="" if age_s is None else formatting.age(age_s),
                level=level,
                word=word,
                reason=str(link.get("reason") or ""),
                matrix_lines=()
                if transform is None
                else tuple(formatting.matrix_lines(transform["matrix"], voxel_affine=voxel)),
            )
        )
    return tuple(rows)


# --------------------------------------------------------------------------------------
# Tracking, navigation and robot documents
# --------------------------------------------------------------------------------------


def _multiply(first: Any, second: Any) -> list[list[float]]:
    return [
        [sum(float(first[r][k]) * float(second[k][c]) for k in range(4)) for c in range(4)]
        for r in range(4)
    ]


def _invert_rigid(matrix: Any) -> list[list[float]]:
    """Invert a rigid 4x4 transform: transpose the rotation, rotate the offset back."""
    rotation = [[float(matrix[c][r]) for c in range(3)] for r in range(3)]
    offset = [-sum(rotation[r][c] * float(matrix[c][3]) for c in range(3)) for r in range(3)]
    return [[*rotation[r], offset[r]] for r in range(3)] + [[0.0, 0.0, 0.0, 1.0]]


def image_from_base_link(
    navigation: Mapping[str, Any] | None, tracked_pose: Mapping[str, Any] | None = None
) -> list[list[float]] | None:
    """``T_image_reference_from_base_link`` in metres, from a complete, valid frame chain.

    The chain runs from ``base_link`` to the image through the tracked phantom pose and the
    registration. Returns ``None`` while any link is missing or must not be used, so that
    nothing is drawn as aligned with the image when it is not.

    ``tracked_pose`` is a newer ``T_base_link_from_phantom`` than the one the chain was
    evaluated with. The image is fixed to the phantom, so the answer is then the chain's
    ``T_image_reference_from_phantom`` times the inverse of the newer pose.
    """
    if navigation is None or not navigation.get("chain_complete"):
        return None
    links = {row["parent_frame"]: row for row in navigation.get("chain", [])}
    product = [[1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]
    frame = "base_link"
    for _ in range(len(links) + 1):
        if frame == "image_reference":
            break
        row = links.get(frame)
        if row is None or not row.get("valid") or row.get("transform") is None:
            return None
        product = _multiply(product, row["transform"]["matrix"])
        frame = row["child_frame"]
    if frame != "image_reference":
        return None
    image_from_base = _invert_rigid(product)
    evaluated = navigation.get("T_base_link_from_phantom")
    if tracked_pose is None or evaluated is None:
        return image_from_base
    image_from_phantom = _multiply(image_from_base, evaluated["matrix"])
    return _multiply(image_from_phantom, _invert_rigid(tracked_pose["matrix"]))


@dataclass(frozen=True)
class ApproachGeometry:
    """What to draw for the approach, in ``base_link``, in metres."""

    standoff_m: tuple[float, float, float]
    surface_m: tuple[float, float, float]
    ray_start_m: tuple[float, float, float]
    ray_end_m: tuple[float, float, float]


def approach_query(state: AppState) -> dict[str, Any]:
    """The query of a navigation read: the selected target and what the user chose for it."""
    query: dict[str, Any] = {}
    if state.selected_target_id:
        query["target_id"] = state.selected_target_id
        if state.plan_options.standoff_m is not None:
            query["standoff_m"] = state.plan_options.standoff_m
        if state.plan_options.direction is not None:
            query["approach_direction"] = list(state.plan_options.direction)
    return query


def plan_body(state: AppState) -> dict[str, Any]:
    """The body of a planning request for the selected target with the user's choices."""
    body = approach_query(state)
    if state.plan_options.speed is not None:
        body["velocity_scaling"] = state.plan_options.speed
    return body


def approach_geometry(navigation: Mapping[str, Any] | None) -> ApproachGeometry | None:
    """The standoff pose, the surface point and the pointer ray up to the target."""
    pose = ((navigation or {}).get("approach") or {}).get("pose")
    if pose is None:
        return None
    matrix = pose["tcp_pose"]["matrix"]
    ray = pose["pointing_ray"]
    return ApproachGeometry(
        standoff_m=(float(matrix[0][3]), float(matrix[1][3]), float(matrix[2][3])),
        surface_m=tuple(float(value) for value in pose["surface_point_m"]),  # type: ignore[arg-type]
        ray_start_m=tuple(float(value) for value in ray["origin_m"]),  # type: ignore[arg-type]
        ray_end_m=tuple(float(value) for value in pose["target_position_m"]),  # type: ignore[arg-type]
    )


def tracking_readouts(state: AppState, now_ns: int) -> tuple[tuple[str, str, str], ...]:
    """Name, value and unit of each number of the newest accepted camera frame."""
    document = state.tracking_document or {}
    accepted = document.get("accepted") or {}
    acquired = accepted.get("acquisition_monotonic_ns")
    limit_s = DEFAULT_MAX_AGE_S if state.tracking is None else state.tracking.max_age_s
    age = (
        formatting.MISSING
        if acquired is None
        else formatting.age_ms(seconds_between(acquired, now_ns), limit_s)
    )
    markers = accepted.get("visible_marker_count")
    return (
        ("Frame age", age, "ms"),
        ("Age limit", formatting.limit_ms(limit_s), "ms"),
        ("Reprojection error", formatting.fixed(accepted.get("reprojection_error_px"), 2), "px"),
        ("Markers seen", formatting.MISSING if markers is None else str(markers), ""),
        ("Quality", formatting.fixed(accepted.get("quality"), 2), ""),
        ("Position spread", formatting.length_mm(accepted.get("phantom_position_std_m")), "mm"),
    )


@dataclass(frozen=True)
class NavigationFacts:
    """The navigation state of the selected target, as the Plan section shows it.

    Positions are R, A, S or x, y, z in millimetres in the frame each name gives.
    """

    valid: bool
    reasons: tuple[str, ...]
    target_phantom_mm: tuple[str, str, str] | None
    target_base_mm: tuple[str, str, str] | None
    standoff_mm: str
    direction: str
    workspace: str
    standoff_m: float | None = None
    direction_phantom: tuple[float, float, float] | None = None


_DIRECTION_WORDS = {
    "nearest_surface_point": "through the nearest point of the surface",
    "default": "through the nearest point of the surface",
    "user": "as entered",
}


def navigation_facts(state: AppState) -> NavigationFacts | None:
    """Describe the last navigation document, or return ``None`` before the first."""
    navigation = state.navigation
    if navigation is None:
        return None
    target = navigation.get("target") or {}
    approach = navigation.get("approach") or {}
    phantom, base = target.get("phantom"), target.get("base_link")
    workspace = approach.get("workspace") or {}
    findings = "; ".join(str(item) for item in workspace.get("findings", []))
    source = str(approach.get("direction_source", ""))
    direction = approach.get("approach_direction_phantom")
    return NavigationFacts(
        valid=bool(navigation.get("valid")),
        reasons=tuple(
            " ".join(part for part in (item.get("message", ""), item.get("action", "")) if part)
            for item in navigation.get("reasons", [])
        ),
        target_phantom_mm=None if phantom is None else formatting.point_mm(phantom["position_m"]),
        target_base_mm=None if base is None else formatting.point_mm(base["position_m"]),
        standoff_mm=formatting.length_mm(approach.get("standoff_m")),
        direction=_DIRECTION_WORDS.get(source, source.replace("_", " ")),
        workspace=findings,
        standoff_m=approach.get("standoff_m"),
        direction_phantom=None
        if direction is None
        else (float(direction[0]), float(direction[1]), float(direction[2])),
    )


def _planning_line(plan: Mapping[str, Any]) -> str:
    """How long planning took and how the goal was found; the planner's answer is JSON."""
    line = f"Planned in {formatting.fixed(plan['planning_time_s'], 2)} s"
    try:
        outcome = json.loads(str(plan.get("planning_outcome") or "{}"))
    except ValueError:
        return line
    strategy = outcome.get("goal_strategy") if isinstance(outcome, dict) else None
    return f"{line}, {str(strategy).replace('_', ' ')}" if strategy else line


_PLAN_STATES_AFTER_START = frozenset(
    {"EXECUTING", "STOPPING", "STOPPED", "SUCCEEDED", "ABORTED", "UNKNOWN"}
)


def plan_facts(state: AppState) -> tuple[str, ...]:
    """Sentences about the newest plan: what was planned and what speaks against running it.

    Once a plan's motion has started, the checks for starting it say nothing useful: the
    robot has left the start state because it followed the plan. How the motion goes is
    told by the execution, not here.
    """
    plans = list(state.manifest.get("robot_plans", {}).values())
    if not plans:
        return ()
    plan = max(plans, key=lambda item: (str(item.get("updated_utc", "")), str(item.get("id"))))
    target_id = str((plan.get("approach_pose") or {}).get("target_id", ""))
    target = state.target(target_id)
    name = target_id if target is None else str(target.get("label", target_id))
    lines = [f"Plan for {name}, made {formatting.utc_display(plan.get('created_utc'))}"]
    if plan.get("planning_time_s") is not None:
        lines.append(_planning_line(plan))
    validity = (state.navigation or {}).get("plan") or {}
    started = str(plan.get("state", "")) in _PLAN_STATES_AFTER_START
    if validity.get("plan_id") == plan["id"] and not started:
        for item in [*validity.get("invalidations", []), *validity.get("blocks", [])]:
            lines.append(str(item.get("message", "")))
        if validity.get("phantom_translation_m") is not None:
            moved = formatting.length_mm(validity["phantom_translation_m"])
            lines.append(f"Phantom moved {moved} mm since planning")
    return tuple(lines)


_EXECUTION_WORDS = {
    "EXECUTING": "Motion running",
    "STOPPING": "Stop requested, not yet acknowledged",
    "STOPPED": "Motion stopped before its goal",
    "SUCCEEDED": "Motion completed",
    "ABORTED": "Motion ended before its goal",
    "UNKNOWN": "End of the motion not known",
}
_STOP_CAUSES = {
    "tracking_lost": "tracking was lost",
    "phantom_moved": "the phantom moved",
    "user_request": "stop requested by the user",
    "input_changed": "an input of the plan changed",
    "service_shutdown": "the service was shutting down",
}


def execution_facts(state: AppState) -> tuple[str, ...]:
    """Sentences about the newest motion, from the record the service keeps of it.

    The record holds what the robot bridge acknowledged. While its end is not confirmed
    the first sentence says so.
    """
    records = [
        view["execution"]
        for view in (state.plan_list or {}).get("plans", [])
        if view.get("execution")
    ]
    if not records:
        return ()
    return tuple(_execution_lines(max(records, key=lambda item: str(item.get("started_utc", "")))))


def _execution_lines(execution: Mapping[str, Any]) -> list[str]:
    """Sentences about one execution record: how it ended, how long it took, why it stopped."""
    word = _EXECUTION_WORDS.get(str(execution.get("state")), str(execution.get("state")))
    running = execution.get("state") in ("EXECUTING", "STOPPING")
    confirmed = "" if execution.get("confirmed") or running else ", not confirmed by the robot"
    lines = [f"{word}{confirmed}"]
    if execution.get("execution_duration_s") is not None:
        lines.append(f"Motion took {formatting.fixed(execution['execution_duration_s'], 2)} s")
    stop = execution.get("stop")
    if stop:
        kind = str((stop.get("cause") or {}).get("kind", ""))
        lines.append(f"Reason: {_STOP_CAUSES.get(kind, kind.replace('_', ' '))}")
        for name, text in (
            ("request_to_acknowledge_s", "Acknowledged"),
            ("request_to_rest_s", "At rest"),
        ):
            if stop.get(name) is not None:
                after_ms = formatting.fixed(stop[name] * 1000.0, 0)
                lines.append(f"{text} {after_ms} ms after the request")
    if execution.get("explanation"):
        lines.append(str(execution["explanation"]))
    return lines


def simulated_pose_body(
    state: AppState, shift_mm: Sequence[float], duration_s: float
) -> dict[str, Any] | None:
    """The request that moves the simulated phantom by ``shift_mm`` along ``base_link``.

    The shift is x, y, z in millimetres from the pose the simulation was last commanded
    to; ``duration_s`` is the duration of the move. ``None`` without simulation controls.
    """
    simulation = (state.tracking_document or {}).get("simulation")
    if simulation is None:
        return None
    pose = simulation["commanded_phantom_pose"]
    matrix = [[float(value) for value in row] for row in pose["matrix"]]
    for axis in range(3):
        matrix[axis][3] += mm_to_m(float(shift_mm[axis]))
    return {
        "phantom_pose": {
            "parent_frame": pose["parent_frame"],
            "child_frame": pose["child_frame"],
            "matrix": matrix,
        },
        "duration_s": float(duration_s),
    }


def markers_covered(state: AppState) -> bool:
    """Whether the simulated marker plate is covered at the moment."""
    simulation = (state.tracking_document or {}).get("simulation") or {}
    return simulation.get("cover") is not None


def robot_readouts(state: AppState) -> tuple[tuple[str, str, str], ...]:
    """Name, value and unit of the robot's joint angles (degrees) and tool position (mm)."""
    document = state.robot_document or {}
    joints = document.get("joints") or {}
    rows = [
        (str(name), formatting.angle_deg(value), "deg")
        for name, value in zip(
            joints.get("joint_names", []), joints.get("positions_rad", []), strict=False
        )
    ]
    tcp = document.get("tcp")
    if tcp is not None:
        x, y, z = formatting.point_mm([tcp["matrix"][row][3] for row in range(3)])
        rows += [("Tool x", x, "mm"), ("Tool y", y, "mm"), ("Tool z", z, "mm")]
    return tuple(rows)


# --------------------------------------------------------------------------------------
# Jobs
# --------------------------------------------------------------------------------------


_JOB_LEVELS = {
    "QUEUED": (LEVEL_WORKING, "queued"),
    "RUNNING": (LEVEL_WORKING, "running"),
    "CANCEL_REQUESTED": (LEVEL_WORKING, "cancelling"),
    "SUCCEEDED": (LEVEL_VALID, "succeeded"),
    "FAILED": (LEVEL_FAILED, "failed"),
    "CANCELLED": (LEVEL_UNAVAILABLE, "cancelled"),
    "INTERRUPTED": (LEVEL_STALE, "interrupted"),
}


@dataclass(frozen=True)
class JobRow:
    """One job. ``progress`` runs from 0 to 1."""

    job_id: str
    kind: str
    level: str
    word: str
    progress: float
    message: str
    updated: str
    active: bool
    error: ErrorView | None


def job_rows(state: AppState) -> tuple[JobRow, ...]:
    """The jobs of the open project, newest first."""
    rows = []
    for job in state.jobs.values():
        level, word = _JOB_LEVELS.get(str(job.get("state")), (LEVEL_UNAVAILABLE, "unknown"))
        error = job.get("error")
        message = str(job.get("progress_message") or "")
        if job.get("state") == "INTERRUPTED":
            message = "The service stopped while this job ran. Run it again."
        view = None
        if isinstance(error, dict):
            view = ErrorView(
                message=str(error.get("message", "")),
                affected=str(error.get("affected", "")),
                action=str(error.get("action", "")),
                code=str(error.get("code", "")),
                trace_id=str(error.get("trace_id") or job.get("trace_id") or ""),
                recoverable=bool(error.get("recoverable", False)),
            )
        rows.append(
            (
                str(job.get("created_utc", "")),
                JobRow(
                    job_id=str(job["id"]),
                    kind=_job_label(job),
                    level=level,
                    word=word,
                    progress=float(job.get("progress") or 0.0),
                    message=message,
                    updated=formatting.utc_display(job.get("updated_utc")),
                    active=job.get("state") in ACTIVE_JOB_STATES,
                    error=view,
                ),
            )
        )
    rows.sort(key=lambda item: (item[0], item[1].job_id), reverse=True)
    return tuple(row for _, row in rows)
