"""The module's actions: what a click does, without Qt and without the scene.

A :class:`Controller` owns the state, the service client, the worker threads and the event
stream reader. Every action returns at once: the request runs on a worker thread, and its
answer is applied to the state when the owner calls :meth:`Controller.tick` on the main
thread (the module does so from a Qt timer). The scene is reached only through the small
:class:`Scene` interface, on the main thread, so the same controller runs in tests without
Slicer.

Edits carry the revision they were made against. Edits of one object are sent one at a
time, each against the revision the previous answer returned, so quick successive edits
never conflict with each other. When the service refuses a stale edit, the stored state is
read again and shown, with the service's message.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from . import view_model as vm
from .api_client import (
    CODE_INVALID_SERVICE_URL,
    CODE_REQUEST_ABORTED,
    CODE_SERVICE_BAD_ANSWER,
    CODE_SERVICE_NO_ANSWER,
    CODE_SERVICE_UNREACHABLE,
    DEFAULT_SERVICE_URL,
    ApiClient,
    ApiError,
)
from .clock import monotonic_ns, seconds_between
from .event_stream import Backoff, EventStreamReader, StreamEvent, StreamStatus
from .tasks import MainThreadQueue, TaskRunner
from .units import array_ijk_to_kji

__all__ = ["Controller", "Scene"]

Position = tuple[float, float, float]
TRANSPORT_CODES = (
    CODE_INVALID_SERVICE_URL,
    CODE_SERVICE_BAD_ANSWER,
    CODE_SERVICE_NO_ANSWER,
    CODE_SERVICE_UNREACHABLE,
)


SAMPLE_EVENTS_HZ = 10
"""How often the service is asked to publish tracking samples, per second: its maximum."""
SAMPLE_GAP_S = 0.15
"""Without a sample event for this long, in seconds, the tracking status is read instead."""
MOVING_ACTIONS = ("EXECUTING", "STOPPING")


DRAIN_BUDGET_S = 0.03
"""Longest time one tick applies queued answers and events, seconds."""
DRAW_INTERVAL_S = 0.1
"""Shortest time between two updates of the live objects in the views, seconds."""
REDRAW_WAIT_S = 2.0
"""How long an update waits for views that do not draw at all, seconds."""


class Scene(Protocol):
    """What the controller needs from the MRML adapter. Called on the main thread only."""

    def sync_points(
        self,
        targets: list[dict[str, Any]],
        fiducials: list[dict[str, Any]],
        selected_target_id: str | None,
        held: frozenset[str],
    ) -> None:
        """Make the markups show these targets and fiducial pairs (positions in metres).

        Objects whose key is in ``held`` have an edit of the user on its way to the service
        and keep what the user set.
        """

    def show_volume(self, volume: dict[str, Any], array_kji: Any) -> None:
        """Show a volume: its record (affine in metres) and its voxels indexed ``[k, j, i]``."""

    def set_world_from_frame(self, frame: str, T_world_from_frame_m: Any | None) -> None:
        """Set or remove the transform (metres) that maps an image frame into the reference."""

    def show_residuals(self, segments_m: list[tuple[Any, Any, bool]]) -> None:
        """Show fiducial residuals: start, end (metres, image frame) and inlier flag."""

    def show_display(self, document: dict[str, Any]) -> None:
        """Draw the workcell: the objects of a display document, each in its own frame."""

    def place_frames(
        self, T_image_from_base_m: Any | None, transforms: list[dict[str, Any]]
    ) -> None:
        """Place ``base_link`` in the image (or leave it unaligned) and the frames under it."""

    def show_approach(self, geometry: vm.ApproachGeometry | None) -> None:
        """Draw the standoff pose, the surface point and the pointer ray, in ``base_link``."""

    def frame_scene(self, *, asked: bool) -> bool:
        """Point the 3D camera at the phantom and the approach. Unless the user asked for it
        the camera is left alone once the user has moved it. Returns whether it moved."""

    def last_redraw_s(self) -> float | None:
        """Seconds the views took to draw the last :meth:`place_frames`; ``None`` while they
        have not drawn it yet."""

    def clear(self) -> None:
        """Remove everything the module put into the scene."""


class Controller:
    """State, client, worker threads and event stream of one module instance.

    ``health_interval_s`` is the time between liveness checks and ``health_timeout_s`` the
    longest wait for one, both in seconds. ``on_change`` is called from :meth:`tick` when
    something the interface shows may have changed.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_SERVICE_URL,
        *,
        scene: Scene | None = None,
        on_change: Callable[[], None] | None = None,
        clock: Callable[[], int] = monotonic_ns,
        health_interval_s: float = 2.0,
        health_timeout_s: float = 2.0,
        request_timeout_s: float = 10.0,
        stream_backoff: Callable[[], Backoff] = Backoff,
    ) -> None:
        self.state = vm.AppState(base_url=base_url)
        self.scene = scene
        self.queue = MainThreadQueue()
        self._on_change = on_change
        self._clock = clock
        self._health_interval_s = health_interval_s
        self._health_timeout_s = health_timeout_s
        self._request_timeout_s = request_timeout_s
        self._stream_backoff = stream_backoff
        self._runner = TaskRunner(self.queue.put)
        self._client: ApiClient | None = None
        self._stream: EventStreamReader | None = None
        self._last_health_ns: int | None = None
        self._last_notify_ns = 0
        self._changed = True
        self._closed = False
        self._pending: dict[str, list[Any]] = {}
        self._in_flight: set[str] = set()
        self._dirty: set[str] = set()
        self._show_after: set[str] = set()
        self._polled: dict[str, int] = {}
        self._last_sample_ns: int | None = None
        self._framed = 0
        self._draw_wanted = False
        self._drawn_ns: int | None = None
        self._drawn_aligned = False
        self._draw_cost_s = 0.0
        self._panel_cost_s = 0.0
        self.camera_wanted = False

    # ------------------------------------------------------------------ main-thread loop

    def tick(self) -> None:
        """Apply queued answers, keep the liveness check going and report changes.

        Call this on the main thread, several times a second.
        """
        if self._closed:
            return
        self.queue.drain(budget_s=DRAIN_BUDGET_S)
        now = self._clock()
        due = (
            self._last_health_ns is None
            or seconds_between(self._last_health_ns, now) >= self._health_interval_s
        )
        if self._client is not None and due:
            self._check_health()
        if self.state.connected and self.state.project is not None:
            self._poll_live(now)
            self._draw_live()
            now = self._clock()
        # Ages shown in the interface grow by themselves, so it is refreshed twice a second.
        # Changes are reported at most ten times a second: live tracking changes the state
        # more often than a redraw of the whole panel is worth. On a machine where a redraw is
        # slow they are reported less often, so that it takes a fifth of the time at most. The
        # moment at which the last frame becomes too old is reported at once.
        since_s = seconds_between(self._last_notify_ns, now)
        stale_ns = vm.tracking_turns_stale_ns(self.state)
        turned_stale = stale_ns is not None and self._last_notify_ns < stale_ns <= now
        pause_s = max(0.1, 4.0 * self._panel_cost_s)
        if (self._changed and since_s >= pause_s) or since_s >= max(0.5, pause_s) or turned_stale:
            self._changed = False
            self._last_notify_ns = now
            if self._on_change is not None:
                self._on_change()
                self._panel_cost_s = seconds_between(now, self._clock())

    def changed(self) -> None:
        """Mark the interface as out of date; :meth:`tick` then reports the change."""
        self._changed = True

    def scene_reset(self) -> None:
        """The scene was emptied by the user: nothing is shown any more, so show the
        points again and let the images be shown again on request."""
        self.state.shown_volume_ids = ()
        self.state.display = None
        self._framed = 0
        self._polled.pop("display", None)
        self._sync_scene()
        self._show_registration()
        self.changed()

    def shutdown(self) -> dict[str, bool]:
        """Stop the event stream, end requests in flight and stop the worker threads.

        Returns whether the stream reader and the workers have ended.
        """
        self._closed = True
        stream_ended = True if self._stream is None else self._stream.stop()
        self._stream = None
        if self._client is not None:
            self._client.abort()
        return {"stream_ended": stream_ended, "workers_ended": self._runner.stop()}

    # ------------------------------------------------------------------ plumbing

    def _run(
        self,
        work: Callable[[ApiClient], Any],
        on_result: Callable[[Any], None],
        *,
        section: str,
        key: str | None = None,
        busy: str | None = None,
        on_error: Callable[[ApiError], bool] | None = None,
        background: bool = False,
    ) -> bool:
        """Run ``work`` on a worker thread and apply its answer on the main thread.

        An answer that belongs to an earlier connection or an earlier project is dropped.
        ``on_error`` may handle an error itself by returning true; otherwise the error is
        shown in ``section``. A success removes the section's earlier error, unless the
        request is a ``background`` read that the user did not ask for.
        """
        client = self._client
        if client is None or self._closed:
            return False
        project_id = self.state.project_id
        scoped = section != "project"

        def current() -> bool:
            if self._closed or client is not self._client:
                return False
            return not scoped or project_id == self.state.project_id

        def succeeded(value: Any) -> None:
            if busy is not None:
                self.state.busy.discard(busy)
            if current():
                if not background:
                    self.state.clear_error(section)
                on_result(value)
            self.changed()

        def failed(error: ApiError) -> None:
            if busy is not None:
                self.state.busy.discard(busy)
            shown = current() and error.code != CODE_REQUEST_ABORTED
            if shown and (on_error is None or not on_error(error)):
                self._show_error(section, error)
            self.changed()

        accepted = self._runner.submit(lambda: work(client), succeeded, failed, key=key)
        if accepted and busy is not None:
            self.state.busy.add(busy)
            self.changed()
        return accepted

    def _show_error(self, section: str, error: ApiError) -> None:
        self.state.set_error(section, error)
        if error.is_transport:
            self._connection_lost(error)

    def _refresh(self, name: str) -> None:
        """Read one document again. A request that arrives while the same read is in
        flight is remembered and run afterwards, so the newest state is never missed."""
        project_id = self.state.project_id
        if project_id is None:
            return
        key = f"refresh:{name}"
        if self._runner.busy(key):
            self._dirty.add(name)
            return

        def after(apply: Callable[[Any], None]) -> Callable[[Any], None]:
            def done(value: Any) -> None:
                apply(value)
                self._sync_scene()
                if name in self._dirty:
                    self._dirty.discard(name)
                    self._refresh(name)

            return done

        section = "points" if name in ("targets", "fiducials") else "jobs"
        if name == "frames":
            self._place_frames()
            return
        if name in ("tracking", "robot", "setup"):
            self._polled.pop(name, None)  # read again at the next tick
            if name == "setup":
                self._polled.pop("display", None)
                self.state.display = None
            return
        if name == "project":

            def project_read(document: dict[str, Any]) -> None:
                self.state.set_project(document)
                self._after_project()

            self._run(
                lambda c: c.get_project(project_id),
                after(project_read),
                section="open",
                background=True,
            )
        elif name == "targets":
            self._run(
                lambda c: c.list_targets(project_id),
                after(self.state.set_targets),
                section=section,
                background=True,
            )
        elif name == "fiducials":
            self._run(
                lambda c: c.get_fiducials(project_id),
                after(self.state.set_fiducials),
                section=section,
                key=key,
                background=True,
            )
        elif name == "jobs":
            self._run(
                lambda c: c.list_jobs(project_id),
                after(self.state.set_jobs),
                section=section,
                background=True,
            )
        elif name.startswith("job:"):
            job_id = name.split(":", 1)[1]
            self._run(
                lambda c: c.get_job(job_id),
                after(self._job_read),
                section=section,
                background=True,
            )

    def _sync_scene(self) -> None:
        if self.scene is None:
            return
        held = frozenset(self._in_flight | {key for key, ops in self._pending.items() if ops})
        self.scene.sync_points(
            self.state.targets, self.state.fiducials, self.state.selected_target_id, held
        )

    # ------------------------------------------------------------------ connection

    def connect(self, base_url: str | None = None) -> None:
        """Connect to the service at ``base_url`` (or again to the current address).

        An address that cannot be used is shown as an error and no request is made.
        """
        address = (base_url or self.state.base_url or DEFAULT_SERVICE_URL).strip()
        try:
            client = ApiClient(address, timeout_s=self._request_timeout_s)
        except ApiError as error:
            self.state.base_url = address
            self.state.health_failed(error)
            self.state.set_error("project", error)
            self.changed()
            return
        if self._client is not None and client.base_url != self._client.base_url:
            self._close_project()
        if self._client is not None:
            self._client.abort()
        self._client = client
        self.state.connecting(client.base_url)
        self.state.clear_error("project")
        self._check_health()
        if self._stream is not None:
            self._stream.reconnect_now()
        self.changed()

    def _check_health(self) -> None:
        self._last_health_ns = self._clock()
        timeout_s = self._health_timeout_s

        def answered(document: dict[str, Any]) -> None:
            if self.state.health_ok(document, self._clock()):
                self.state.add_log("info", "module", f"Connected to {self.state.base_url}")
                for section, shown in list(self.state.errors.items()):
                    if shown.code in TRANSPORT_CODES:
                        self.state.clear_error(section)
                self._on_connected()

        def unanswered(error: ApiError) -> bool:
            self._connection_lost(error)
            return True

        self._run(
            lambda c: c.health(timeout_s=timeout_s),
            answered,
            section="project",
            key="health",
            on_error=unanswered,
            background=True,
        )

    def _connection_lost(self, error: ApiError) -> None:
        if self.state.health_failed(error):
            self.state.add_log("warning", "module", error.message, code=error.code)

    def _on_connected(self) -> None:
        self._run(
            lambda c: c.capabilities(),
            self.state.set_capabilities,
            section="project",
            background=True,
        )
        self._run(lambda c: c.openapi(), self.state.set_openapi, section="project", background=True)
        self.refresh_projects()
        if self.state.project_id is not None:
            for name in ("project", "targets", "fiducials", "jobs"):
                self._refresh(name)
            if self._stream is not None:
                self._stream.reconnect_now()

    # ------------------------------------------------------------------ projects

    def refresh_projects(self) -> None:
        """Read the list of projects the service knows."""
        self._run(
            lambda c: c.list_projects(),
            self.state.set_projects,
            section="project",
            background=True,
        )

    def create_project(self, name: str) -> None:
        """Create an empty project and open it."""
        self._run(
            lambda c: c.create_project(name.strip()),
            self._project_opened,
            section="project",
            busy="project",
        )

    def open_project(self, project_id: str) -> None:
        """Open a project the service already knows."""
        self._run(
            lambda c: c.get_project(project_id),
            self._project_opened,
            section="project",
            busy="project",
        )

    def open_project_directory(self, path: str) -> None:
        """Open a project directory, for example one copied from another machine."""
        self._run(
            lambda c: c.open_project(path.strip()),
            self._project_opened,
            section="project",
            busy="project",
        )

    def _close_project(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream = None
        self._pending.clear()
        self._in_flight.clear()
        self._dirty.clear()
        self._show_after.clear()
        self._polled.clear()
        self._last_sample_ns = None
        self._framed = 0
        self.state.clear_project()
        if self.scene is not None:
            self.scene.clear()

    def _project_opened(self, document: dict[str, Any]) -> None:
        self._close_project()
        self.state.set_project(document)
        self.state.add_log("info", "module", f"Opened project {document.get('name')}")
        for name in ("targets", "fiducials", "jobs"):
            self._refresh(name)
        self.refresh_projects()
        self._refresh_registrations()
        if self.state.phantom_design is None:
            self.load_phantom_design()
        project_id = str(document["id"])
        self._stream = EventStreamReader(
            self.state.base_url,
            project_id,
            on_event=lambda event: self.receive_event(project_id, event),
            on_status=lambda status: self.queue.put(lambda: self._on_stream(project_id, status)),
            last_event_id=int(document.get("latest_event_sequence", 0)),
            backoff=self._stream_backoff(),
        )
        self._stream.start()

    def save_project(self) -> None:
        """Write a checkpoint of the open project."""
        project_id = self.state.project_id
        if project_id is None:
            return

        def saved(report: dict[str, Any]) -> None:
            self.state.add_log(
                "info",
                "module",
                f"Checkpoint written: generation {report.get('generation')}, "
                f"{report.get('manifest_size_bytes')} bytes",
            )
            self._refresh("project")

        self._run(lambda c: c.save_project(project_id), saved, section="open", busy="save")

    def check_integrity(self) -> None:
        """Check every file of the open project against its recorded hash."""
        project_id = self.state.project_id
        if project_id is None:
            return
        self._run(
            lambda c: c.check_integrity(project_id, "hash"),
            lambda report: self._refresh("project"),
            section="open",
            busy="integrity",
        )

    # ------------------------------------------------------------------ events

    def _on_stream(self, project_id: str, status: StreamStatus) -> None:
        if project_id != self.state.project_id:
            return
        was_open = self.state.stream_phase == "open"
        self.state.set_stream(status.phase, status.attempt, status.error, self._clock())
        if status.phase == "open" and not was_open and self.state.stream_attempt == 0:
            for name in ("project", "targets", "fiducials", "jobs"):
                self._refresh(name)
        self.changed()

    def receive_event(self, project_id: str, event: StreamEvent) -> None:
        """Take over an event of the stream, on any thread, for the next :meth:`tick`.

        Of the tracked poses only the newest waits: an older one would be out of date
        before it could be drawn.
        """

        def apply() -> None:
            self._on_event(project_id, event)

        if event.type == "tracking.sample":
            self.queue.put_latest(event.type, apply)
        else:
            self.queue.put(apply)

    def _on_event(self, project_id: str, event: StreamEvent) -> None:
        if project_id != self.state.project_id:
            return
        if event.type == "tracking.sample":
            self._last_sample_ns = self._clock()
        for name in sorted(self.state.apply_event(event.type, event.data)):
            self._refresh(name)
        self.changed()

    # ------------------------------------------------------------------ selection

    def select_target(self, target_id: str | None) -> None:
        """Make a target the selected one (shown in the accent colour)."""
        if target_id != self.state.selected_target_id:
            self.state.selected_target_id = target_id
            self.state.clear_error("approach")
            self._polled.pop("navigation", None)
            if target_id is not None:
                self.state.selected_fiducial_id = None
            self._sync_scene()
            self.changed()

    def select_fiducial(self, pair_id: str | None) -> None:
        """Make a fiducial pair the selected one."""
        if pair_id != self.state.selected_fiducial_id:
            self.state.selected_fiducial_id = pair_id
            if pair_id is not None:
                self.state.selected_target_id = None
            self._sync_scene()
            self.changed()

    def set_active_volume(self, volume_id: str) -> None:
        """Choose the image that new points are marked in."""
        if volume_id in self.state.manifest.get("volumes", {}):
            self.state.active_volume_id = volume_id
            self.changed()

    # ------------------------------------------------------------------ targets

    def _active_volume(self) -> dict[str, Any] | None:
        found = self.state.manifest.get("volumes", {}).get(self.state.active_volume_id or "")
        return found if isinstance(found, dict) else None

    def add_target(self, position_m: Position, role: str = "navigation") -> None:
        """Store a new target at ``position_m`` (metres, in the active image's frame)."""
        project_id, volume = self.state.project_id, self._active_volume()
        if project_id is None or volume is None:
            return
        word = "Evaluation" if role == "evaluation" else "Target"
        count = sum(1 for item in self.state.targets if item.get("role", "navigation") == role)
        body = {
            "label": f"{word} {count + 1}",
            "frame": volume["frame"],
            "position_m": [float(value) for value in position_m],
            "source_volume_id": volume["id"],
            "role": role,
        }

        def created(envelope: dict[str, Any]) -> None:
            self.state.apply_target(envelope)
            if role == "navigation":
                self.state.selected_target_id = envelope["target"]["id"]
                self.state.selected_fiducial_id = None
            self._sync_scene()

        self._run(
            lambda c: c.create_target(project_id, body),
            created,
            section="points",
            on_error=self._point_edit_failed("targets"),
        )

    def _point_edit_failed(self, collection: str) -> Callable[[ApiError], bool]:
        """After a refused edit the stored state is read again and shown, with the error."""

        def failed(error: ApiError) -> bool:
            self._show_error("points", error)
            self._refresh(collection)
            self._sync_scene()
            return True

        return failed

    def _queue_target_edit(self, target_id: str, operation: Any) -> None:
        self._pending.setdefault(f"target:{target_id}", []).append(operation)
        self._send_target_edits(target_id)

    def _send_target_edits(self, target_id: str) -> None:
        key = f"target:{target_id}"
        project_id = self.state.project_id
        stored = self.state.target(target_id)
        operations = self._pending.get(key)
        if key in self._in_flight or not operations or project_id is None:
            return
        self._pending[key] = []
        if stored is None:
            return
        revision = int(stored["revision"])
        body = vm.target_body(stored)
        delete = False
        for operation in operations:
            if operation == "delete":
                delete = True
                break
            body = operation(body)

        def done(answer: dict[str, Any]) -> None:
            self._in_flight.discard(key)
            if delete:
                self.state.remove_target(answer)
            else:
                self.state.apply_target(answer)
            self._send_target_edits(target_id)
            self._sync_scene()

        def failed(error: ApiError) -> bool:
            self._in_flight.discard(key)
            self._pending[key] = []
            return self._point_edit_failed("targets")(error)

        self._in_flight.add(key)
        if delete:
            started = self._run(
                lambda c: c.delete_target(project_id, target_id, revision),
                done,
                section="points",
                on_error=failed,
            )
        else:
            started = self._run(
                lambda c: c.update_target(project_id, target_id, body, revision),
                done,
                section="points",
                on_error=failed,
            )
        if not started:
            self._in_flight.discard(key)

    def move_target(self, target_id: str, position_m: Position) -> None:
        """Move a target to ``position_m`` (metres, in the target's own frame)."""
        position = [float(value) for value in position_m]
        self._queue_target_edit(target_id, lambda body: {**body, "position_m": position})

    def rename_target(self, target_id: str, label: str) -> None:
        """Give a target another label."""
        text = label.strip()
        stored = self.state.target(target_id)
        if text and stored is not None and text != stored.get("label"):
            self._queue_target_edit(target_id, lambda body: {**body, "label": text})

    def set_target_role(self, target_id: str, role: str) -> None:
        """Make a target a navigation target or an evaluation target."""
        stored = self.state.target(target_id)
        if stored is not None and role != stored.get("role", "navigation"):
            self._queue_target_edit(target_id, lambda body: {**body, "role": role})

    def delete_target(self, target_id: str) -> None:
        """Delete a target."""
        self._queue_target_edit(target_id, "delete")

    # ------------------------------------------------------------------ fiducials

    def _queue_fiducial_edit(
        self, change: Callable[[list[dict[str, Any]]], list[dict[str, Any]]]
    ) -> None:
        self._pending.setdefault("fiducials", []).append(change)
        self._send_fiducial_edits()

    def _send_fiducial_edits(self) -> None:
        key = "fiducials"
        project_id = self.state.project_id
        changes = self._pending.get(key)
        if key in self._in_flight or not changes or project_id is None:
            return
        self._pending[key] = []
        pairs = [vm.fiducial_pair_body(pair) for pair in self.state.fiducials]
        for change in changes:
            pairs = change(pairs)
        revision = self.state.fiducials_revision

        def done(answer: dict[str, Any]) -> None:
            self._in_flight.discard(key)
            self.state.set_fiducials(answer)
            self._send_fiducial_edits()
            self._sync_scene()

        def failed(error: ApiError) -> bool:
            self._in_flight.discard(key)
            self._pending[key] = []
            return self._point_edit_failed("fiducials")(error)

        self._in_flight.add(key)
        started = self._run(
            lambda c: c.replace_fiducials(project_id, pairs, revision),
            done,
            section="points",
            on_error=failed,
        )
        if not started:
            self._in_flight.discard(key)

    def _new_pair_id(self, pairs: list[dict[str, Any]], wanted: str | None) -> str:
        taken = {pair["id"] for pair in pairs}
        if wanted and wanted not in taken:
            return wanted
        number = len(taken) + 1
        while f"F{number}" in taken:
            number += 1
        return f"F{number}"

    def add_fiducial(
        self,
        image_position_m: Position,
        *,
        phantom_position_m: Position | None = None,
        phantom_fiducial_id: str | None = None,
        label: str = "",
        refine: bool = False,
    ) -> None:
        """Store a new fiducial pair.

        ``image_position_m`` is in metres in the active image's frame. The phantom side is
        either ``phantom_fiducial_id``, a fiducial of the phantom design whose position the
        service fills in, or ``phantom_position_m`` in metres in the ``phantom`` frame.
        With ``refine`` the service first moves the click to the centre of the marker it
        finds there; when it finds none, nothing is stored and its answer is shown.
        """
        project_id, volume = self.state.project_id, self._active_volume()
        if project_id is None or volume is None:
            return
        if (phantom_position_m is None) == (phantom_fiducial_id is None):
            return
        clicked = [float(value) for value in image_position_m]

        def store(position_m: list[float], measurement: dict[str, Any]) -> None:
            image = {
                "frame": volume["frame"],
                "position_m": position_m,
                "provenance": "slicer_markup",
                "source_volume_id": volume["id"],
            }

            def add(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
                pair_id = self._new_pair_id(pairs, phantom_fiducial_id)
                pair: dict[str, Any] = {
                    "id": pair_id,
                    "label": label.strip() or f"Fiducial {pair_id}",
                    "image_point": image,
                    "measurement": measurement,
                }
                if phantom_fiducial_id is not None:
                    pair["phantom_fiducial_id"] = phantom_fiducial_id
                elif phantom_position_m is not None:
                    pair["phantom_point"] = {
                        "frame": "phantom",
                        "position_m": [float(value) for value in phantom_position_m],
                        "provenance": "entered_in_module",
                    }
                return [*pairs, pair]

            self._queue_fiducial_edit(add)

        if not refine:
            store(clicked, {})
            return

        def refined(view: dict[str, Any]) -> None:
            found = view["localization"]
            store(
                [float(value) for value in found["point"]["position_m"]],
                {
                    "refined_from_click_m": clicked,
                    "shift_m": found["shift_m"],
                    "contrast_to_noise": found["contrast_to_noise"],
                    "quality": found["quality"],
                },
            )

        self.call_feature(
            "fiducial_localize",
            "POST",
            f"/projects/{project_id}/fiducials/localize",
            section="points",
            body={"volume_id": volume["id"], "position_m": clicked, "frame": volume["frame"]},
            on_result=refined,
        )

    def _change_pair(
        self, pair_id: str, change: Callable[[dict[str, Any]], dict[str, Any]]
    ) -> None:
        self._queue_fiducial_edit(
            lambda pairs: [change(pair) if pair["id"] == pair_id else pair for pair in pairs]
        )

    def move_fiducial(self, pair_id: str, image_position_m: Position) -> None:
        """Move the image point of a pair to ``image_position_m`` (metres, its own frame)."""
        position = [float(value) for value in image_position_m]
        self._change_pair(
            pair_id,
            lambda pair: {**pair, "image_point": {**pair["image_point"], "position_m": position}},
        )

    def set_fiducial_phantom_position(self, pair_id: str, phantom_position_m: Position) -> None:
        """Set the phantom point of a pair to explicit coordinates (metres, ``phantom``).

        The pair then no longer names a fiducial of the phantom design.
        """
        position = [float(value) for value in phantom_position_m]

        def change(pair: dict[str, Any]) -> dict[str, Any]:
            changed = {key: value for key, value in pair.items() if key != "phantom_fiducial_id"}
            changed["phantom_point"] = {
                "frame": "phantom",
                "position_m": position,
                "provenance": "entered_in_module",
            }
            return changed

        self._change_pair(pair_id, change)

    def rename_fiducial(self, pair_id: str, label: str) -> None:
        """Give a fiducial pair another label."""
        text = label.strip()
        stored = self.state.fiducial(pair_id)
        if text and stored is not None and text != stored.get("label"):
            self._change_pair(pair_id, lambda pair: {**pair, "label": text})

    def set_fiducial_use(self, pair_id: str, use: str) -> None:
        """Use a pair in the fit, keep it for evaluation only, or exclude it."""
        stored = self.state.fiducial(pair_id)
        if stored is None or vm.fiducial_use(stored) == use:
            return

        def change(pair: dict[str, Any]) -> dict[str, Any]:
            changed = dict(pair)
            changed["included"] = use != vm.USE_EXCLUDED
            changed["evaluation_only"] = use == vm.USE_EVALUATION
            changed["image_point"] = {**pair["image_point"], "included": True}
            if "phantom_point" in pair:
                changed["phantom_point"] = {**pair["phantom_point"], "included": True}
            return changed

        self._change_pair(pair_id, change)

    def delete_fiducial(self, pair_id: str) -> None:
        """Delete a fiducial pair."""
        self._queue_fiducial_edit(lambda pairs: [pair for pair in pairs if pair["id"] != pair_id])

    # ------------------------------------------------------------------ jobs

    def cancel_job(self, job_id: str) -> None:
        """Ask the service to cancel a job. The job shows as cancelling until it has stopped."""
        self._run(lambda c: c.cancel_job(job_id), self.state.upsert_job, section="jobs")

    def rerun_job(self, job_id: str, *, use_current_inputs: bool = False) -> None:
        """Run a finished job again as a new job."""
        self._run(
            lambda c: c.rerun_job(job_id, use_current_inputs=use_current_inputs),
            self.state.upsert_job,
            section="jobs",
        )

    # ------------------------------------------------------------------ volumes and files

    def show_volume(self, volume_id: str) -> None:
        """Load a volume's voxels from its artifact file and show it in the views.

        The file is read on a worker thread; only handing the array to Slicer happens on
        the main thread.
        """
        project_id = self.state.project_id
        volume = self.state.manifest.get("volumes", {}).get(volume_id)
        if project_id is None or volume is None:
            return
        artifact_id = volume["artifact"]["id"]

        def load(client: ApiClient) -> Any:
            view = client.get_artifact(project_id, artifact_id)
            if not view.get("available", False):
                raise ApiError(
                    "ARTIFACT_MISSING",
                    f"The voxel file of {volume.get('label', volume_id)} cannot be used: "
                    f"{view.get('problem') or 'it is missing or damaged'}.",
                    affected=f"volume:{volume_id}",
                    recoverable=False,
                    action="Restore the file into the project's artifact directory, or "
                    "import the image again.",
                    origin="client",
                )
            try:
                array_ijk = np.load(view["path"], allow_pickle=False)
            except (OSError, ValueError) as exc:
                raise ApiError(
                    "ARTIFACT_CORRUPTED",
                    f"The voxel file of {volume.get('label', volume_id)} cannot be read: {exc}.",
                    affected=f"volume:{volume_id}",
                    recoverable=False,
                    action="Check the project's files in the Project section.",
                    origin="client",
                ) from exc
            return array_ijk_to_kji(array_ijk)

        def loaded(array_kji: Any) -> None:
            if self.scene is not None:
                self.scene.show_volume(volume, array_kji)
            if volume_id not in self.state.shown_volume_ids:
                self.state.shown_volume_ids = (*self.state.shown_volume_ids, volume_id)
            self.state.active_volume_id = volume_id
            self._sync_scene()

        self._run(load, loaded, section="import", busy=f"volume:{volume_id}")

    def export_artifact(self, artifact_id: str, destination: str) -> None:
        """Copy an artifact of the open project to ``destination`` on this machine."""
        project_id = self.state.project_id
        if project_id is None:
            return

        def copy(client: ApiClient) -> str:
            view = client.get_artifact(project_id, artifact_id)
            if view.get("inline_download", False):
                Path(destination).write_bytes(client.download_artifact(project_id, artifact_id))
            else:
                shutil.copyfile(view["path"], destination)
            return destination

        self._run(
            copy,
            lambda path: self.state.add_log("info", "module", f"Exported to {path}"),
            section="results",
            busy="export",
        )

    # ------------------------------------------------------------------ service features

    def call_feature(
        self,
        feature_key: str,
        method: str,
        path: str,
        *,
        section: str,
        body: Any = None,
        query: dict[str, Any] | None = None,
        on_result: Callable[[Any], None] | None = None,
        timeout_s: float | None = None,
        key: str | None = None,
        quiet: bool = False,
        on_refused: Callable[[ApiError], None] | None = None,
    ) -> None:
        """Send a request that belongs to a feature the service may not offer.

        When the service answers that it has no such route, that is remembered and the
        section states it; it is not shown as a failure of the action. A ``quiet`` request
        is a periodic read: a refusal is not shown, because the documents it reads already
        say why something is not available. ``on_refused`` is told of such a refusal.
        """

        def missing(error: ApiError) -> bool:
            if error.is_route_missing:
                self.state.note_route_missing(feature_key, error)
                return True
            if quiet and not error.is_transport:
                if on_refused is not None:
                    on_refused(error)
                return True
            return False

        def received(value: Any) -> None:
            if on_result is not None:
                on_result(value)

        self._run(
            lambda c: c.request(method, path, body=body, query=query, timeout_s=timeout_s),
            received,
            section=section,
            busy=feature_key if key is None else None,
            key=key,
            on_error=missing,
            background=key is not None,
        )

    # ------------------------------------------------------------------ imaging

    def load_phantom_design(self) -> None:
        """Read the phantom design, whose fiducials a new pair can name."""
        self.call_feature(
            "phantom_design",
            "GET",
            "/phantom/design",
            section="points",
            on_result=lambda design: setattr(self.state, "phantom_design", design),
            key="phantom_design",
        )

    def list_series(self, folder: str) -> None:
        """List the DICOM series under a folder inside the service's data roots."""
        project_id = self.state.project_id
        if project_id is None:
            return
        self.call_feature(
            "dicom_series",
            "GET",
            f"/projects/{project_id}/volumes/series",
            section="import",
            query={"path": folder.strip()},
            on_result=lambda listing: setattr(self.state, "series", listing),
            timeout_s=60.0,
        )

    def import_volume(
        self,
        path: str,
        role: str,
        *,
        series_key: str | None = None,
        affine_selection: str | None = None,
        unit_override: str | None = None,
    ) -> None:
        """Ask the service to import a NIfTI file or a DICOM series folder as a volume.

        ``role`` is ``fixed`` for the reference image and ``moving`` for a further
        sequence. The import runs as a job; the volume is shown when the job has succeeded.
        """
        project_id = self.state.project_id
        if project_id is None:
            return
        body: dict[str, Any] = {"path": path.strip(), "role": role}
        for name, value in (
            ("series_key", series_key),
            ("affine_selection", affine_selection),
            ("unit_override", unit_override),
        ):
            if value:
                body[name] = value

        def queued(job: dict[str, Any]) -> None:
            self.state.upsert_job(job)
            self._show_after.add(str(job["id"]))

        self.call_feature(
            "volume_import",
            "POST",
            f"/projects/{project_id}/volumes/import",
            section="import",
            body=body,
            on_result=queued,
        )

    def register_points(self, method: str | None = None) -> None:
        """Ask the service to register the fiducial pairs to the phantom, as a job."""
        project_id = self.state.project_id
        if project_id is None:
            return
        body: dict[str, Any] = {"expected_fiducials_revision": self.state.fiducials_revision}
        if method:
            body["method"] = method
        self.call_feature(
            "point_registration",
            "POST",
            f"/projects/{project_id}/registrations/points",
            section="register",
            body=body,
            on_result=self.state.upsert_job,
        )

    def register_images(self, moving_volume_id: str) -> None:
        """Ask the service to register a moving image onto the reference image, as a job."""
        project_id = self.state.project_id
        if project_id is None:
            return
        self.call_feature(
            "image_registration",
            "POST",
            f"/projects/{project_id}/registrations/images",
            section="register",
            body={"moving_volume_id": moving_volume_id},
            on_result=self.state.upsert_job,
        )

    def generate_report(self) -> None:
        """Ask the service to render a report of the project's stored results, as a job."""
        project_id = self.state.project_id
        if project_id is None:
            return
        self.call_feature(
            "report",
            "POST",
            f"/projects/{project_id}/reports",
            section="results",
            body={},
            on_result=self.state.upsert_job,
        )

    def load_job_log(self, job_id: str) -> None:
        """Read the end of a job's log."""
        self.call_feature(
            "job_log",
            "GET",
            f"/jobs/{job_id}/log",
            section="jobs",
            on_result=lambda log: setattr(self.state, "job_log", log),
            key="job_log",
        )

    def _job_read(self, job: dict[str, Any]) -> None:
        self.state.upsert_job(job)
        self._show_imported()

    def _show_imported(self) -> None:
        """Show the volume of every import job of this session that has succeeded.

        The job document (which names the volume) and the project document (which holds
        it) arrive in either order, so this runs after each and acts once both are there.
        """
        for job_id in list(self._show_after):
            job = self.state.jobs.get(job_id)
            if job is None or job.get("state") in vm.ACTIVE_JOB_STATES:
                continue
            if job.get("state") != "SUCCEEDED":
                self._show_after.discard(job_id)
                continue
            volume_id = (job.get("output_ids") or {}).get("volume")
            if volume_id is not None and volume_id in self.state.manifest.get("volumes", {}):
                self._show_after.discard(job_id)
                self.show_volume(str(volume_id))

    def _after_project(self) -> None:
        """Follow up a fresh project document: imported volumes, registrations, lists."""
        self._show_imported()
        self._refresh_registrations()
        if self.state.manifest.get("robot_plans") and self._offered("plan_list"):
            self.call_feature(
                "plan_list",
                "GET",
                f"/projects/{self.state.project_id}/robot/plans",
                section="plan",
                on_result=lambda listing: setattr(self.state, "plan_list", listing),
                key="plan_list",
                quiet=True,
            )
        if self.state.manifest.get("reports") and self._offered("report_list"):
            self.call_feature(
                "report_list",
                "GET",
                f"/projects/{self.state.project_id}/reports",
                section="results",
                on_result=lambda listing: setattr(self.state, "report_list", listing),
                key="report_list",
                quiet=True,
            )

    def _refresh_registrations(self) -> None:
        project_id = self.state.project_id
        manifest = self.state.manifest
        if project_id is None:
            return
        if vm.availability(self.state, "registrations").offered is False:
            return
        self.call_feature(
            "registrations",
            "GET",
            f"/projects/{project_id}/registrations",
            section="register",
            on_result=lambda listing: setattr(self.state, "registrations", listing),
            key="registrations",
        )
        newest_points = vm.newest(manifest.get("point_registrations", {}).values())
        if newest_points is None:
            self.state.point_registration = None
            self._show_registration()
        else:
            self.call_feature(
                "registrations",
                "GET",
                f"/projects/{project_id}/registrations/points/{newest_points['id']}",
                section="register",
                on_result=self._point_registration_read,
                key="registration:points",
            )
        newest_images = vm.newest(manifest.get("image_registrations", {}).values())
        if newest_images is None:
            self._image_registration_read(None)
        else:
            self.call_feature(
                "registrations",
                "GET",
                f"/projects/{project_id}/registrations/images/{newest_images['id']}",
                section="register",
                on_result=self._image_registration_read,
                key="registration:images",
            )

    def _point_registration_read(self, view: dict[str, Any]) -> None:
        self.state.point_registration = view
        self._show_registration()

    def _show_registration(self) -> None:
        if self.scene is not None:
            self.scene.show_residuals(vm.residual_segments(self.state))

    def _image_registration_read(self, view: dict[str, Any] | None) -> None:
        """Place the moving image by a usable image registration; without one it stays at
        its own coordinates."""
        previous = self.state.image_registration
        self.state.image_registration = view
        if self.scene is None:
            return
        if previous is not None:
            old_frame = f"image_moving:{previous['registration']['moving_volume_id']}"
            self.scene.set_world_from_frame(old_frame, None)
        transform = None if view is None else view.get("T_image_reference_from_image_moving")
        if view is not None and view.get("usable") and transform is not None:
            self.scene.set_world_from_frame(str(transform["child_frame"]), transform["matrix"])
        self._sync_scene()

    # ------------------------------------------------------------------ tracking, navigation, robot

    def _due(self, name: str, now_ns: int, interval_s: float) -> bool:
        last = self._polled.get(name)
        if last is not None and seconds_between(last, now_ns) < interval_s:
            return False
        self._polled[name] = now_ns
        return True

    def _offered(self, feature_key: str) -> bool:
        return vm.availability(self.state, feature_key).offered is True

    def _poll_live(self, now_ns: int) -> None:
        """Read the documents that change by themselves: tracking, navigation, robot.

        Each read is keyed, so a slow answer is never asked for twice. While tracking runs
        its newest frame arrives with the sample events; whenever those pause, the status is
        read ten times a second instead, so that a frame is never called too old for want
        of news. Navigation is read twice a second then and every two seconds otherwise.
        The robot is read twice a second, and ten times while it moves.
        """
        project_id = self.state.project_id
        base = f"/projects/{project_id}"
        running = self.state.tracking is not None and self.state.tracking.running
        tracking_s, navigation_s = (0.5, 0.5) if running else (1.0, 2.0)
        if running and (
            self._last_sample_ns is None
            or seconds_between(self._last_sample_ns, now_ns) > SAMPLE_GAP_S
        ):
            tracking_s = 0.1
        moving = self.state.robot is not None and self.state.robot.action_state in MOVING_ACTIONS

        def read(
            feature: str, name: str, path: str, apply: Callable[[Any], None], **more: Any
        ) -> None:
            self.call_feature(
                feature,
                "GET",
                path,
                section="track",
                on_result=apply,
                key=f"poll:{name}",
                quiet=True,
                **more,
            )

        if self._offered("navigation_setup") and self._due("setup", now_ns, 5.0):
            read("navigation_setup", "setup", f"{base}/navigation/setup", self._setup_read)
        if self._offered("tracking") and self._due("tracking", now_ns, tracking_s):
            read("tracking", "tracking", f"{base}/tracking", self.state.set_tracking)
        if self._offered("robot") and self._due("robot", now_ns, 0.1 if moving else 0.5):
            read("robot", "robot", f"{base}/robot", self._robot_read)
        if self._offered("navigation") and self._due("navigation", now_ns, navigation_s):
            query = vm.approach_query(self.state)
            read(
                "navigation",
                "navigation",
                f"{base}/navigation",
                lambda document: self._navigation_read(document, query),
                query=query or None,
                on_refused=lambda error: self._navigation_refused(error, query),
            )
        usable = bool((self.state.setup or {}).get("usable"))
        wanted = usable and self.state.display is None and self._offered("navigation_display")
        if wanted and self._due("display", now_ns, 2.0):
            read(
                "navigation_display",
                "display",
                f"{base}/navigation/display",
                self._display_read,
                query={"mesh_max_deviation_m": 0.001},
                timeout_s=30.0,
            )
        camera = running and self.camera_wanted and self._offered("camera_frame")
        if camera and self._due("camera", now_ns, 0.5):
            self._read_camera(base)

    def _setup_read(self, document: dict[str, Any]) -> None:
        changed = (self.state.setup or {}).get("tracking_revision") != document.get(
            "tracking_revision"
        )
        self.state.setup = document
        if changed:
            self.state.display = None
            self._polled.pop("display", None)

    def _robot_read(self, document: dict[str, Any]) -> None:
        self.state.set_robot(document, self._clock())
        self._place_frames()

    def _navigation_read(self, document: dict[str, Any], query: dict[str, Any]) -> None:
        if query != vm.approach_query(self.state):
            self._polled.pop("navigation", None)  # asked before the user's last choice
            return
        self.state.clear_error("approach")
        self.state.navigation = document
        self._place_frames()

    def _navigation_refused(self, error: ApiError, query: dict[str, Any]) -> None:
        """Show the refusal of an approach the user entered, and nothing drawn for it."""
        entered = {"standoff_m", "approach_direction"} & set(query)
        if query != vm.approach_query(self.state):
            self._polled.pop("navigation", None)
            return
        if not entered:
            return
        shown = self.state.errors.get("approach")
        if shown is None or (shown.code, shown.message) != (error.code, error.message):
            self.state.set_error("approach", error)
        if self.state.navigation is not None:
            self.state.navigation = {**self.state.navigation, "approach": None}
        self._place_frames()

    def _frame_scene_when_new(self) -> None:
        """Point the 3D camera when more of the scene has become known for the first time.

        First the workcell, then the workcell in the image, then the approach. Each happens
        once in a project, and only while the user has not moved the camera.
        """
        if self.scene is None or self.state.display is None:
            return
        level = 1
        if vm.image_from_base_link(self.state.navigation, self.state.tracked_pose) is not None:
            level = 3 if vm.approach_geometry(self.state.navigation) is not None else 2
        if level > self._framed:
            self._framed = level
            self.scene.frame_scene(asked=False)

    def frame_scene(self) -> None:
        """Point the 3D camera at the phantom, the approach and the tool, on request."""
        if self.scene is not None:
            self.scene.frame_scene(asked=True)

    def _display_read(self, document: dict[str, Any]) -> None:
        self.state.display = document
        if self.scene is not None:
            self.scene.show_display(document)
        self._drawn_ns = None
        self._place_frames()

    def _place_frames(self) -> None:
        """Have the scene brought up to date by :meth:`_draw_live` when it is due."""
        self._draw_wanted = True

    def _draw_live(self) -> None:
        """Give the scene the newest frames and approach, as often as the views can draw them.

        Moving the frames and drawing the views happen on the interface thread. So one
        update waits until the views have drawn the one before it, and then until twice the
        time that both took has passed. Whatever happened meanwhile is drawn in one step
        from the newest state, and two thirds of the thread's time stay free for input.
        Only the end of a valid alignment does not wait: what is no longer true is taken out
        of the image at once, and that happens once per loss.
        """
        if not self._draw_wanted or self.scene is None or self.state.display is None:
            return
        started_ns = self._clock()
        if self._drawn_ns is not None and not self._alignment_was_lost():
            since_s = seconds_between(self._drawn_ns, started_ns)
            redraw_s = self.scene.last_redraw_s()
            if redraw_s is None:
                # A view that is not on the screen never draws.
                if since_s < REDRAW_WAIT_S:
                    return
                redraw_s = 0.0
            pause_s = redraw_s + max(DRAW_INTERVAL_S, 2.0 * (self._draw_cost_s + redraw_s))
            if since_s < pause_s:
                return
        self._draw_wanted = False
        self._draw_frames()
        self.scene.show_approach(vm.approach_geometry(self.state.navigation))
        self._frame_scene_when_new()
        self._drawn_ns = self._clock()
        self._draw_cost_s = seconds_between(started_ns, self._drawn_ns)

    def _alignment_was_lost(self) -> bool:
        """Whether the scene still shows an alignment with the image that no longer holds."""
        return self._drawn_aligned and (
            vm.image_from_base_link(self.state.navigation or {}, self.state.tracked_pose) is None
        )

    def _draw_frames(self) -> None:
        """Give the scene the newest transform of every frame the workcell is drawn in."""
        if self.scene is None or self.state.display is None:
            return
        transforms = {
            frame["child_frame"]: frame["transform"]
            for frame in self.state.display.get("frames", [])
            if frame.get("transform") is not None and frame.get("valid")
        }
        navigation = self.state.navigation or {}
        tracked = self.state.tracked_pose or navigation.get("T_base_link_from_phantom")
        if tracked is not None:
            transforms[tracked["child_frame"]] = tracked
        tool = (self.state.robot_document or {}).get("tcp")
        if tool is not None:
            transforms[tool["child_frame"]] = tool
        image_from_base = vm.image_from_base_link(navigation, self.state.tracked_pose)
        self._drawn_aligned = image_from_base is not None
        self.scene.place_frames(image_from_base, list(transforms.values()))

    def _read_camera(self, base: str) -> None:
        def fetch(client: ApiClient) -> dict[str, Any]:
            png, _headers = client.request_raw(
                "GET", f"{base}/tracking/frame", accept="image/png", retries=0
            )
            markers = client.request("GET", f"{base}/tracking/frame/markers", retries=0)
            return {"png": png, "markers": markers}

        def unavailable(error: ApiError) -> bool:
            if error.is_route_missing:
                self.state.note_route_missing("camera_frame", error)
            return not error.is_transport

        self._run(
            fetch,
            lambda camera: setattr(self.state, "camera", camera),
            section="track",
            key="poll:camera",
            on_error=unavailable,
            background=True,
        )

    def install_default_setup(self) -> None:
        """Store the installation's default workcell, phantom design and tracking
        calibration as this project's navigation setup."""
        project_id = self.state.project_id
        self.call_feature(
            "navigation_setup",
            "PUT",
            f"/projects/{project_id}/navigation/setup",
            section="track",
            body={},
            on_result=self._setup_read,
            timeout_s=30.0,
        )

    def start_tracking(self, source: str, sequence_directory: str = "") -> None:
        """Start camera tracking: ``synthetic`` (a simulated camera) or ``replay`` of a
        recorded sequence directory."""
        project_id = self.state.project_id
        body: dict[str, Any] = {"source": source, "sample_event_rate_hz": SAMPLE_EVENTS_HZ}
        if source == "replay":
            body["sequence_directory"] = sequence_directory.strip()
        self.call_feature(
            "tracking",
            "POST",
            f"/projects/{project_id}/tracking/start",
            section="track",
            body=body,
            on_result=self.state.set_tracking,
            timeout_s=30.0,
        )

    def stop_tracking(self) -> None:
        """Stop camera tracking."""
        project_id = self.state.project_id
        self.call_feature(
            "tracking",
            "POST",
            f"/projects/{project_id}/tracking/stop",
            section="track",
            on_result=self.state.set_tracking,
        )

    def _simulate(self, body: dict[str, Any]) -> None:
        self.call_feature(
            "tracking_simulation",
            "POST",
            f"/projects/{self.state.project_id}/tracking/simulation",
            section="track",
            body=body,
            on_result=self.state.set_tracking,
        )

    def move_phantom(self, shift_mm: Position, duration_s: float = 1.0) -> None:
        """Move the simulated phantom by ``shift_mm`` (x, y, z along ``base_link``, in
        millimetres) over ``duration_s`` seconds."""
        body = vm.simulated_pose_body(self.state, shift_mm, duration_s)
        if body is not None:
            self._simulate(body)

    def cover_markers(self, covered: bool) -> None:
        """Cover the whole simulated marker plate, or uncover it."""
        whole = {"u_min": 0.0, "v_min": 0.0, "u_max": 1.0, "v_max": 1.0}
        self._simulate({"cover": whole} if covered else {"clear_cover": True})

    def set_plan_options(self, options: vm.PlanOptions) -> None:
        """Take over the standoff, approach direction and speed the user chose.

        Navigation is read again at once, so that the approach is drawn as entered or the
        service's refusal is shown beside it.
        """
        if options != self.state.plan_options:
            self.state.plan_options = options
            self.state.clear_error("approach")
            self._polled.pop("navigation", None)
            self.changed()

    def plan_approach(self) -> None:
        """Ask for a motion plan to the standoff pose of the selected target, as a job."""
        project_id = self.state.project_id
        if self.state.selected_target_id is None:
            return
        self.call_feature(
            "robot_plan",
            "POST",
            f"/projects/{project_id}/robot/plans",
            section="plan",
            body=vm.plan_body(self.state),
            on_result=lambda submitted: self.state.upsert_job(submitted["job"]),
        )

    def execute_plan(self) -> None:
        """Ask the service to run the newest plan. The service checks it against the
        present state first and refuses with the reason when it may not run."""
        project_id, plan = self.state.project_id, self.state.plan
        if plan is None:
            return
        self.call_feature(
            "robot_execution",
            "POST",
            f"/projects/{project_id}/robot/plans/{plan.plan_id}/execute",
            section="execute",
            on_result=lambda started: self._refresh("project"),
        )

    def stop_robot(self) -> None:
        """Send a stop request to the robot now. The stop is complete only when the robot
        reports that it has stopped, which the robot status then shows."""
        project_id = self.state.project_id

        def answered(view: dict[str, Any]) -> None:
            self.state.add_log("warning", "module", f"Stop requested: {view.get('message', '')}")
            self._polled.pop("robot", None)

        self._run(
            lambda c: c.request("POST", f"/projects/{project_id}/robot/stop", timeout_s=5.0),
            answered,
            section="execute",
            on_error=None,
        )
