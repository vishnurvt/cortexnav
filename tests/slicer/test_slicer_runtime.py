"""The real 3D Slicer runs, renders and can be driven under a virtual display."""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import nibabel
import numpy as np
import pytest
from loopback_server import EVENT_COUNT, SLOW_RESPONSE_S, LoopbackServer
from PIL import Image

pytestmark = pytest.mark.slicer

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts" / "slicer_run_script.sh"
HARNESS = Path(__file__).resolve().parent / "harness"
RunSlicer = Callable[..., Any]
PROBE_MODULE = HARNESS / "modules" / "CortexNavProbe"


def _read(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return result


def _pixels(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB")).astype(np.int16)


def _processes_mentioning(text: str) -> list[int]:
    found = []
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                environment = (entry / "environ").read_bytes()
            except OSError:
                continue
            if text.encode() in environment:
                found.append(int(entry.name))
    return found


# Versions, rendering, theme ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def runtime(run_slicer: RunSlicer, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Results and screenshots of ``check_runtime.py``, run with a polluted environment."""
    out = tmp_path_factory.mktemp("runtime")
    poison = tmp_path_factory.mktemp("poison")
    (poison / "numpy.py").write_text("raise RuntimeError('foreign package reached Slicer')\n")
    run = run_slicer("check_runtime.py", out, environment={"PYTHONPATH": str(poison)})
    assert run.status == 0, run.output
    return out


def test_slicer_starts_and_reports_its_versions(runtime: Path) -> None:
    result = _read(runtime / "runtime.json")
    assert result["slicer"].startswith("5.")
    assert result["python"].startswith("3.")
    assert result["qt"].startswith("5.")
    assert result["vtk"].startswith("9.")
    assert result["standard_library"] == dict.fromkeys(result["standard_library"], True)
    assert result["window_size"] == [1920, 1080]


def test_virtual_display_uses_software_rendering(runtime: Path) -> None:
    assert "llvmpipe" in _read(runtime / "runtime.json")["opengl"]["renderer"]


def test_3d_view_renders_a_lit_sphere(runtime: Path) -> None:
    pixels = _pixels(runtime / "view_3d.png")
    assert pixels.std() > 10
    red, blue = pixels[..., 0], pixels[..., 2]
    # The sphere is orange on Slicer's blue background, and it is shaded, not flat.
    sphere = red > blue + 40
    assert 0.02 < sphere.mean() < 0.6
    assert (blue > red + 20).mean() > 0.3
    assert red[sphere].std() > 10


def test_slice_view_renders_the_volume(runtime: Path) -> None:
    grey = _pixels(runtime / "slice_red.png").mean(axis=2)
    assert (grey < 10).mean() > 0.3
    assert (grey > 60).mean() > 0.1


def test_window_screenshot_is_complete_and_repeatable(runtime: Path) -> None:
    first, second = _pixels(runtime / "window.png"), _pixels(runtime / "window_again.png")
    assert first.shape == (1080, 1920, 3)
    assert np.array_equal(first, second)
    assert first[:, :500].std() > 10  # module panel
    assert first[:, 540:].std() > 10  # views


def test_theme_follows_the_palette(runtime: Path) -> None:
    styles = _read(runtime / "runtime.json")["styles"]
    assert styles["Dark Slicer"]["dark"] is True
    assert styles["Light Slicer"]["dark"] is False
    panel_dark = _pixels(runtime / "dark.png")[:, :500].mean()
    panel_light = _pixels(runtime / "light.png")[:, :500].mean()
    assert panel_dark < 100 < 180 < panel_light


# Geometry ----------------------------------------------------------------------------------------


def test_volume_geometry_matches_the_affine(run_slicer: RunSlicer, tmp_path: Path) -> None:
    run = run_slicer("check_volume_geometry.py", tmp_path)
    assert run.status == 0, run.output
    result = _read(tmp_path / "geometry.json")
    index = result["bright_ijk"]
    affine = np.array(result["affine"])
    expected = (affine @ [*index, 1.0])[:3]

    assert result["shape_slicer_array"] == result["shape_ijk"][::-1]
    assert result["bright_ijk_in_slicer"] == index
    np.testing.assert_allclose(result["slicer_ras_mm"], expected, rtol=0, atol=1e-9)
    np.testing.assert_allclose(result["bright_ijk_under_slice_view"], index, rtol=0, atol=1e-6)

    # An independent reader agrees about the file that Slicer saved (NIfTI stores float32).
    image = nibabel.load(result["saved"])
    data = np.asarray(image.dataobj)
    assert list(np.unravel_index(np.argmax(data), data.shape)) == index
    np.testing.assert_allclose((image.affine @ [*index, 1.0])[:3], expected, rtol=0, atol=1e-4)

    # The fixture can tell a swapped index order apart.
    swapped = (affine @ [*index[::-1], 1.0])[:3]
    assert np.linalg.norm(swapped - expected) > 5


def test_markups_models_and_mouse_placement(run_slicer: RunSlicer, tmp_path: Path) -> None:
    run = run_slicer("check_markups.py", tmp_path)
    assert run.status == 0, run.output
    result = _read(tmp_path / "markups.json")
    np.testing.assert_allclose(result["point_world"], result["point_world_expected"], atol=1e-9)
    assert result["point_world"] != result["point_local"]
    assert result["line_length_mm"] == pytest.approx(50.0)
    # The pose turns the ellipsoid by 90 degrees about z, so its x and y extents trade places.
    np.testing.assert_allclose(
        result["ellipsoid_ras_bounds"],
        [12 - 95, 12 + 95, -34 - 75, -34 + 75, 5.5 - 85, 5.5 + 85],
        atol=0.5,
    )
    original = [10, 30, 40, 80, 5, 15]
    assert result["stl_bounds_loaded_by_default"] == [-30, -10, -80, -40, 5, 15]
    assert result["stl_bounds_loaded_as_ras"] == original
    assert result["stl_bounds_read_directly"] == original
    np.testing.assert_allclose(
        result["clicked_point_ras"], result["ras_under_mouse"], atol=result["mm_per_pixel"]
    )


# Module and background work ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def probe(run_slicer: RunSlicer, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Results of ``check_probe_module.py`` against a loopback server in this process."""
    out = tmp_path_factory.mktemp("probe")
    with LoopbackServer() as server:
        run = run_slicer(
            "check_probe_module.py", out, str(server.port), module_paths=[PROBE_MODULE]
        )
    assert run.status == 0, run.output
    return out


def test_probe_module_loads_and_its_widget_responds(probe: Path) -> None:
    result = _read(probe / "probe.json")
    assert Path(result["module_path"]) == PROBE_MODULE / "CortexNavProbe.py"
    assert result["selected_module"] == "CortexNavProbe"
    assert result["count"] == "2"


def test_status_area_stays_visible_while_sections_scroll(probe: Path) -> None:
    result = _read(probe / "probe.json")
    assert result["inner_scroll_range"] > 0
    assert result["outer_scroll_range"] == 0
    assert result["status_top_after_scroll"] == result["status_top_before_scroll"]
    assert result["panel_height_without_furniture"] > result["panel_height_with_furniture"]


def test_background_request_leaves_the_window_responsive(probe: Path) -> None:
    result = _read(probe / "probe.json")
    assert result["request_s"] >= SLOW_RESPONSE_S
    assert result["read_off_main_thread"] is True
    assert result["applied_on_main_thread"] is True
    assert result["translation_mm"] == [11.0, -7.5, 3.25]
    # Without the thread the gap would be the whole request.
    assert result["largest_gap_ms"] < 200


def test_event_stream_arrives_live_and_stops_when_slicer_exits(probe: Path) -> None:
    result = _read(probe / "probe.json")
    assert result["event_numbers"] == list(range(1, EVENT_COUNT + 1))
    assert max(result["event_delays_ms"]) < 200
    stopped = _read(probe / "cleanup.json")
    assert stopped["running_before"] == ["_read_stream"]
    assert stopped["running_after"] == []
    assert stopped["seconds"] < 1


# The runner --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("script", "message"),
    [
        ("fail_in_body.py", "ValueError: deliberate failure in the script body"),
        ("fail_in_callback.py", "ValueError: deliberate failure in a Qt callback"),
        ("fail_in_thread.py", "ValueError: deliberate failure on a thread"),
    ],
)
def test_an_exception_fails_the_run(run_slicer: RunSlicer, script: str, message: str) -> None:
    run = run_slicer(script)
    assert run.status == 1
    assert "Traceback (most recent call last)" in run.log
    assert message in run.log


def test_exit_status_is_passed_through(run_slicer: RunSlicer) -> None:
    assert run_slicer("exit_with_status.py", "7").status == 7


def test_closing_slicer_without_finishing_fails_the_run(run_slicer: RunSlicer) -> None:
    run = run_slicer("quit_without_finish.py")
    assert run.status == 1
    assert "never called finish()" in run.output


def test_a_hanging_script_is_killed(run_slicer: RunSlicer) -> None:
    marker = f"hang-{os.getpid()}-{time.monotonic_ns()}"
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        begin = time.monotonic()
        run = run_slicer("hang.py", timeout_s=25, environment={"CORTEXNAV_TEST_MARKER": marker})
        elapsed = time.monotonic() - begin
        assert run.status == 124
        assert "hanging now" in run.log
        assert "did not finish within 25 s" in run.output
        assert 25 <= elapsed < 45
        # Slicer and the virtual display are gone; a process it did not start is not.
        assert _processes_mentioning(marker) == []
        assert bystander.poll() is None
    finally:
        bystander.kill()
        bystander.wait()


def test_a_missing_slicer_is_reported_as_blocked(tmp_path: Path) -> None:
    run = subprocess.run(
        ["bash", str(RUNNER), str(HARNESS / "scripts" / "exit_with_status.py"), "--", "0"],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "SLICER_BIN": str(tmp_path / "Slicer")},
    )
    assert run.returncode == 69
    assert "blocked: Slicer not found" in run.stderr


def test_interactive_start_and_stop(slicer_binary: Path, tmp_path: Path) -> None:
    environment = {**os.environ, "SLICER_BIN": str(slicer_binary), "CORTEXNAV_HOME": str(tmp_path)}

    def up(*args: str) -> subprocess.CompletedProcess[str]:
        # Output goes to a file: Slicer would keep a pipe open after the script has returned.
        with (tmp_path / "output").open("w+", encoding="utf-8") as output:
            done = subprocess.run(
                ["bash", str(ROOT / "scripts" / "slicer_up.sh"), *args],
                stdout=output,
                stderr=subprocess.STDOUT,
                check=False,
                env=environment,
            )
            output.seek(0)
            return subprocess.CompletedProcess(done.args, done.returncode, output.read())

    try:
        started = up(
            "--display", "xvfb", "--module-path", str(PROBE_MODULE), "--module", "CortexNavProbe"
        )
        assert started.returncode == 0, started.stdout
        record = (tmp_path / "run" / "slicer.pid").read_text(encoding="utf-8")
        pids = {name: int(pid) for name, pid, _ in map(str.split, record.splitlines())}
        assert up("--status").returncode == 0
        assert up("--display", "xvfb").returncode == 1  # one managed instance at a time
        assert Path(f"/proc/{pids['slicer']}").exists()
    finally:
        stopped = up("--stop")
    assert "Slicer stopped" in stopped.stdout
    assert not any(Path(f"/proc/{pid}").exists() for pid in pids.values())
    assert up("--status").returncode == 3
    assert list((tmp_path / "logs").glob("slicer-*.log"))


def test_a_recording_that_never_started_fails(tmp_path: Path) -> None:
    video = tmp_path / "nothing.mp4"
    script = str(ROOT / "scripts" / "slicer_capture_recording.sh")
    for command, status in ((["true"], 1), (["bash", "-c", "exit 5"], 5)):
        done = subprocess.run(
            ["bash", script, str(video), "--on-signal", "--", *command],
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == status
        assert "nothing was recorded" in done.stderr
        assert not video.exists()


def test_recording_is_a_playable_moving_video(slicer_binary: Path, tmp_path: Path) -> None:
    video = tmp_path / "rotation.mp4"
    done = subprocess.run(
        [
            *("bash", str(ROOT / "scripts" / "slicer_capture_recording.sh"), str(video)),
            *("--size", "1280x720", "--on-signal", "--"),
            *("bash", str(RUNNER), str(HARNESS / "scripts" / "demo_rotation.py")),
            *("--log", str(tmp_path / "slicer.log")),
        ],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "SLICER_BIN": str(slicer_binary)},
    )
    assert done.returncode == 0, done.stderr
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(video)],
        capture_output=True,
        check=True,
    )
    description = json.loads(probe.stdout)
    stream = description["streams"][0]
    assert (stream["codec_name"], stream["pix_fmt"]) == ("h264", "yuv420p")
    assert (stream["width"], stream["height"]) == (1280, 720)
    # The scene turns for 7 s; the clock steps of a WSL machine must not lengthen the video.
    assert 6.5 <= float(description["format"]["duration"]) <= 9

    # Over any second the turning view changes far more than compression noise does. A blank
    # screen fails this, and so does a freeze.
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True,
        check=True,
    ).stdout
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 720, 1280)[::15]
    assert len(frames) >= 5
    changed = [
        int((np.abs(a.astype(np.int16) - b) > 12).sum()) for a, b in itertools.pairwise(frames)
    ]
    assert min(changed) > 1000, changed
