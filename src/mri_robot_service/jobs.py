"""Job states, the handler registry, and what a handler receives and returns.

A job kind is implemented by two importable functions, named by ``"package.module:function"``:

* the **handler** runs in the job's own worker process. It receives a :class:`JobContext`
  and returns a :class:`JobResult` (or ``None``). It reads the project, writes files only
  under ``context.temp_dir``, reports progress and checks for cancellation.
* the optional **committer** runs in the service after the worker has exited cleanly. It
  receives a :class:`CommitContext` whose editor belongs to one atomic manifest save, turns
  the result into stored objects, and returns the ids of what it stored.

Nothing a handler writes is visible in the project until the service has committed it.
"""

from __future__ import annotations

import importlib
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, Final, Protocol

from pydantic import AfterValidator, Field, JsonValue
from pydantic_core import to_json

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import (
    ArtifactRef,
    CoreModel,
    Identifier,
    Job,
    JobKind,
    JobState,
    Label,
)
from mri_robot_core.project import ManifestEditor, ProjectSnapshot

__all__ = [
    "ALLOWED_TRANSITIONS",
    "RESULT_FILE",
    "SUMMARY_MAX_BYTES",
    "UNFINISHED_STATES",
    "CommitContext",
    "Committer",
    "Handler",
    "JobContext",
    "JobKindSpec",
    "JobRegistry",
    "JobResult",
    "OutputFile",
    "default_registry",
    "require_transition",
    "resolve_callable",
]

ALLOWED_TRANSITIONS: Final[Mapping[JobState, frozenset[JobState]]] = MappingProxyType(
    {
        JobState.QUEUED: frozenset(
            {JobState.RUNNING, JobState.CANCELLED, JobState.FAILED, JobState.INTERRUPTED}
        ),
        JobState.RUNNING: frozenset(
            {
                JobState.CANCEL_REQUESTED,
                JobState.SUCCEEDED,
                JobState.FAILED,
                JobState.INTERRUPTED,
            }
        ),
        JobState.CANCEL_REQUESTED: frozenset(
            {JobState.CANCELLED, JobState.FAILED, JobState.INTERRUPTED}
        ),
        JobState.CANCELLED: frozenset(),
        JobState.SUCCEEDED: frozenset(),
        JobState.FAILED: frozenset(),
        JobState.INTERRUPTED: frozenset(),
    }
)
"""Every allowed state change. A finished job never changes again.

* ``QUEUED`` to ``CANCELLED``: a queued job is cancelled without ever starting.
* ``QUEUED`` to ``FAILED``: the worker process could not be started.
* ``CANCEL_REQUESTED`` to ``CANCELLED``: only once the worker process is gone and its
  temporary outputs are removed.
* ``CANCEL_REQUESTED`` to ``FAILED``: the stop could not be confirmed or cleaned up; the
  failure is reported instead of a cancellation that did not fully happen.
* Any unfinished state to ``INTERRUPTED``: the service stopped or restarted.
"""

UNFINISHED_STATES: Final = (JobState.QUEUED, JobState.RUNNING, JobState.CANCEL_REQUESTED)
"""The states a restart turns into ``INTERRUPTED``."""

RESULT_FILE: Final = ".job-result.json"
"""Name of the file, in the job's temporary directory, that carries the handler's result."""

SUMMARY_MAX_BYTES: Final = 16384
"""Largest JSON size of a result summary; it travels in an event."""


def require_transition(job_id: str, current: JobState, new: JobState) -> None:
    """Raise ``CortexNavError(INVALID_STATE)`` unless ``current`` may change to ``new``."""
    if new not in ALLOWED_TRANSITIONS[current]:
        raise CortexNavError(
            ErrorCode.INVALID_STATE,
            f"Job {job_id} is {current.value}; it cannot become {new.value}.",
            f"job:{job_id}",
            details={"state": current.value, "requested_state": new.value},
        )


# --------------------------------------------------------------------------------------
# What a handler returns
# --------------------------------------------------------------------------------------


def _require_inside(path: str) -> str:
    parts = path.split("/")
    if not path or path.startswith("/") or "\\" in path or any(p in ("", ".", "..") for p in parts):
        raise ValueError(
            f"{path!r} must be a relative path inside the job's temporary directory, with "
            "forward slashes and no '.' or '..' segments"
        )
    return path


def _require_small_summary(summary: dict[str, Any]) -> dict[str, Any]:
    size = len(to_json(summary))
    if size > SUMMARY_MAX_BYTES:
        raise ValueError(
            f"the summary is {size} bytes of JSON; the limit is {SUMMARY_MAX_BYTES}. Put bulk "
            "results in an output file or in data"
        )
    return summary


class OutputFile(CoreModel):
    """A finished file a handler wants stored as an artifact.

    ``role`` names what the file is within the result (for example ``resampled_volume``).
    ``relative_path`` is relative to the job's temporary directory. ``extension`` has no
    leading dot (``nii.gz``).
    """

    role: Identifier
    relative_path: Annotated[str, AfterValidator(_require_inside)]
    media_type: Label
    extension: str


class JobResult(CoreModel):
    """What a handler produced.

    ``files`` become artifacts. ``data`` is handed to the kind's committer and may be as
    large as the result needs. ``summary`` is small and is sent with the job's final event.
    """

    files: tuple[OutputFile, ...] = ()
    data: dict[str, JsonValue] = Field(default_factory=dict)
    summary: Annotated[dict[str, JsonValue], AfterValidator(_require_small_summary)] = Field(
        default_factory=dict
    )


# --------------------------------------------------------------------------------------
# What a handler and a committer receive
# --------------------------------------------------------------------------------------


class _Reporter(Protocol):
    def progress(self, fraction: float, message: str) -> None: ...

    def log(self, message: str) -> None: ...


class JobContext:
    """Everything a handler may use.

    ``project`` is a read-only snapshot taken when the worker started. ``temp_dir`` is the
    only place the handler may write. Call :meth:`report_progress` as work advances and
    :meth:`raise_if_cancelled` (or :meth:`cancel_requested`) between steps, so that a
    cancellation stops the work promptly and cleanly; a handler that never checks is
    terminated after the grace period.
    """

    def __init__(
        self,
        *,
        job: Job,
        project: ProjectSnapshot,
        temp_dir: Path,
        reporter: _Reporter,
        cancel_event: threading.Event,
    ) -> None:
        self.job = job
        self.project = project
        self.temp_dir = temp_dir
        self._reporter = reporter
        self._cancel_event = cancel_event

    @property
    def job_id(self) -> str:
        """Identifier of this job."""
        return self.job.id

    @property
    def project_id(self) -> str:
        """Identifier of the project the job belongs to."""
        return self.job.project_id

    @property
    def kind(self) -> JobKind:
        """What this job does."""
        return self.job.kind

    @property
    def inputs(self) -> Mapping[str, int]:
        """The input keys and the revisions the job was submitted against."""
        return MappingProxyType(self.job.input_revisions)

    @property
    def parameters(self) -> Mapping[str, JsonValue]:
        """The stored configuration of the job."""
        return MappingProxyType(self.job.parameters)

    @property
    def trace_id(self) -> str | None:
        """Trace identifier of the request that submitted the job."""
        return self.job.trace_id

    def report_progress(self, fraction: float, message: str = "") -> None:
        """Report progress as a fraction from 0 to 1, with an optional short message."""
        self._reporter.progress(min(1.0, max(0.0, float(fraction))), message)

    def log(self, message: str) -> None:
        """Send a short message to the job's event stream and its log."""
        self._reporter.log(message)

    def cancel_requested(self) -> bool:
        """True once the job has been asked to stop."""
        return self._cancel_event.is_set()

    def raise_if_cancelled(self) -> None:
        """Raise ``CortexNavError(JOB_CANCELLED)`` once the job has been asked to stop."""
        if self._cancel_event.is_set():
            raise CortexNavError(
                ErrorCode.JOB_CANCELLED,
                f"Job {self.job.id} was cancelled before it finished.",
                f"job:{self.job.id}",
            )

    def output_file(
        self, role: str, relative_path: str, *, media_type: str, extension: str
    ) -> OutputFile:
        """Describe a file written under :attr:`temp_dir` for the result."""
        return OutputFile(
            role=role, relative_path=relative_path, media_type=media_type, extension=extension
        )


@dataclass(frozen=True)
class CommitContext:
    """What a committer receives, inside one atomic manifest save.

    ``artifacts`` maps each output file's role to its committed artifact. ``editor`` is the
    editor of the save; objects stored through it appear together with the artifacts or not
    at all. ``data`` and ``summary`` are the handler's.
    """

    job: Job
    editor: ManifestEditor
    artifacts: Mapping[str, ArtifactRef]
    data: Mapping[str, JsonValue]
    summary: Mapping[str, JsonValue]


Handler = Callable[[JobContext], "JobResult | None"]
"""Runs the work of one job in its worker process."""

Committer = Callable[[CommitContext], Mapping[str, str]]
"""Stores a finished job's result; returns a mapping of role to stored object id."""


# --------------------------------------------------------------------------------------
# The registry
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class JobKindSpec:
    """How one job kind is carried out: import paths of its handler and committer."""

    kind: JobKind
    handler: str
    committer: str | None = None


def resolve_callable(path: str) -> Callable[..., Any]:
    """Import ``"package.module:function"`` and return the function.

    Raises ``CortexNavError(INTERNAL)`` when the path is malformed, the module cannot be
    imported, or the name is not callable.
    """
    module_name, separator, attribute = path.partition(":")
    problem: str | None = None
    target: Any = None
    if not separator or not module_name or not attribute:
        problem = "it must have the form 'package.module:function'"
    else:
        try:
            target = importlib.import_module(module_name)
            for part in attribute.split("."):
                target = getattr(target, part)
        except ImportError as exc:
            problem = f"its module cannot be imported ({exc})"
        except AttributeError:
            problem = f"the module has no attribute {attribute!r}"
        else:
            if not callable(target):
                problem = "it does not name a function"
    if problem is not None:
        raise CortexNavError(
            ErrorCode.INTERNAL,
            f"The job function {path!r} cannot be used: {problem}.",
            "job_registry",
            details={"path": path},
        )
    resolved: Callable[..., Any] = target
    return resolved


class JobRegistry:
    """Maps each job kind to the functions that carry it out."""

    def __init__(self) -> None:
        self._specs: dict[JobKind, JobKindSpec] = {}

    def register(
        self, kind: JobKind, handler: str, *, committer: str | None = None, replace: bool = False
    ) -> JobKindSpec:
        """Register the handler (and committer) of a kind, by import path.

        Raises ``CortexNavError(INVALID_STATE)`` when the kind is already registered and
        ``replace`` is false, and ``CortexNavError(INTERNAL)`` for a malformed path.
        """
        for path in (handler, committer):
            if path is not None and (path.count(":") != 1 or not all(path.split(":"))):
                raise CortexNavError(
                    ErrorCode.INTERNAL,
                    f"The job function {path!r} must have the form 'package.module:function'.",
                    "job_registry",
                    details={"path": path},
                )
        if kind in self._specs and not replace:
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"A handler is already registered for the job kind {kind.value}.",
                "job_registry",
                recoverable=False,
            )
        spec = JobKindSpec(kind=kind, handler=handler, committer=committer)
        self._specs[kind] = spec
        return spec

    def get(self, kind: JobKind) -> JobKindSpec:
        """Return the functions of a kind.

        Raises ``CortexNavError(INVALID_INPUT)`` when this service has no handler for it.
        """
        spec = self._specs.get(kind)
        if spec is None:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                f"This service cannot run jobs of kind {kind.value}; no handler is registered.",
                "job.kind",
                recoverable=False,
                action="Check GET /capabilities for the job kinds this service supports.",
            )
        return spec

    def has(self, kind: JobKind) -> bool:
        """True when a handler is registered for ``kind``."""
        return kind in self._specs

    def kinds(self) -> tuple[JobKind, ...]:
        """The registered kinds, in the order of :class:`JobKind`."""
        return tuple(kind for kind in JobKind if kind in self._specs)


def default_registry() -> JobRegistry:
    """Return the registry of the job kinds built into the service.

    Handlers and committers are named by import path, so building the registry imports none
    of the scientific libraries; a worker imports its own handler when it starts.
    """
    registry = JobRegistry()
    registry.register(
        JobKind.VOLUME_IMPORT,
        "mri_robot_service.imaging_jobs:run_import",
        committer="mri_robot_service.imaging_jobs:commit_import",
    )
    registry.register(
        JobKind.POINT_REGISTRATION,
        "mri_robot_service.registration_jobs:run_point_registration",
        committer="mri_robot_service.registration_jobs:commit_point_registration",
    )
    registry.register(
        JobKind.IMAGE_REGISTRATION,
        "mri_robot_service.registration_jobs:run_image_registration",
        committer="mri_robot_service.registration_jobs:commit_image_registration",
    )
    registry.register(
        JobKind.REPORT,
        "mri_robot_service.report_jobs:run_report",
        committer="mri_robot_service.report_jobs:commit_report",
    )
    return registry
