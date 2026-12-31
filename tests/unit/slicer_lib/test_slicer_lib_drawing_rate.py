"""How often the scene is updated: once per draw, and with time left for everything else.

The clock is advanced by the test, so an update and a draw take exactly as long as stated.
"""

from __future__ import annotations

from typing import Any

import pytest
from MRIRobotWorkbenchLib import view_model as vm
from MRIRobotWorkbenchLib.controller import REDRAW_WAIT_S, Controller

MS = 1_000_000


class SlowScene:
    """A scene whose updates take ``update_ms`` and whose views draw when told to."""

    def __init__(self, clock: list[int], update_ms: int) -> None:
        self.clock, self.update_ms = clock, update_ms
        self.updates: list[int] = []
        self.redraw_s: float | None = None

    def place_frames(self, _image_from_base: Any, _transforms: Any) -> None:
        self.updates.append(self.clock[0])
        self.clock[0] += self.update_ms * MS
        self.redraw_s = None

    def last_redraw_s(self) -> float | None:
        return self.redraw_s

    def show_approach(self, _geometry: Any) -> None: ...

    def frame_scene(self, *, asked: bool) -> bool:
        return asked


def session(update_ms: int) -> tuple[Controller, SlowScene, list[int]]:
    clock = [1_000 * MS]
    scene = SlowScene(clock, update_ms)
    controller = Controller(scene=scene, clock=lambda: clock[0])  # type: ignore[arg-type]
    controller.state = vm.AppState()
    controller.state.display = {"frames": []}
    return controller, scene, clock


@pytest.mark.parametrize(("update_ms", "draw_ms"), [(5, 10), (90, 60), (200, 800)])
def test_updates_follow_the_views_and_leave_two_thirds_of_the_time(
    update_ms: int, draw_ms: int
) -> None:
    controller, scene, clock = session(update_ms)
    end = clock[0] + 30_000 * MS
    drawn_at = None
    while clock[0] < end:
        controller._place_frames()  # news every turn, far more than can be drawn
        before = len(scene.updates)
        controller._draw_live()
        if len(scene.updates) > before:
            drawn_at = clock[0] + 20 * MS
        clock[0] += 5 * MS
        if drawn_at is not None and clock[0] >= drawn_at:
            clock[0] += draw_ms * MS  # the views draw on the same thread
            scene.redraw_s = draw_ms / 1000.0
            drawn_at = None
    busy = len(scene.updates) * (update_ms + draw_ms) * MS / (30_000 * MS)
    assert len(scene.updates) >= 5
    assert busy <= 0.36


def test_the_next_update_waits_for_the_draw_but_not_for_a_view_that_never_draws() -> None:
    controller, scene, clock = session(10)
    controller._place_frames()
    controller._draw_live()
    controller._place_frames()
    clock[0] += 1_000 * MS
    controller._draw_live()
    assert len(scene.updates) == 1
    clock[0] += round(REDRAW_WAIT_S * 1000) * MS
    controller._draw_live()
    assert len(scene.updates) == 2
    clock[0] += 10_000 * MS
    controller._draw_live()  # nothing new: nothing is moved
    assert len(scene.updates) == 2


def test_an_alignment_that_no_longer_holds_is_taken_out_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, scene, _clock = session(10)
    alignment: list[Any] = [[[1.0]]]
    monkeypatch.setattr(vm, "image_from_base_link", lambda *_: alignment[0])
    controller._place_frames()
    controller._draw_live()
    controller._place_frames()
    controller._draw_live()  # no view has drawn yet: a mere movement waits
    assert len(scene.updates) == 1
    alignment[0] = None
    controller._draw_live()
    assert len(scene.updates) == 2
    controller._place_frames()
    controller._draw_live()  # once per loss
    assert len(scene.updates) == 2
