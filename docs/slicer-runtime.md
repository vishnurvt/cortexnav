# 3D Slicer runtime

How CortexNav starts, tests and records the real 3D Slicer, and what a module author can rely on. Every statement here was observed on 2026-12-30 with the versions below. The tests in `tests/slicer/` check most of it again on each run; observations made by hand are marked as such.

| Item | Value |
|---|---|
| Host | Ubuntu 22.04 under WSL2 (kernel 5.15.153.1), WSLg, Mesa 23.2.1 |
| Slicer | 5.12.4, revision 34645 |
| Slicer's Python | 3.12.10, with NumPy 2.4.6 |
| Qt, VTK | 5.15.2, 9.6.2 |

## Display modes

Slicer runs in both modes. The main window appears, and the 3D and slice views render.

| | Xvfb | WSLg |
|---|---|---|
| Used for | Tests, CI, recordings | A person at the machine |
| OpenGL renderer | `llvmpipe (LLVM 15.0.7, 256 bits)` | `D3D12 (NVIDIA GeForce RTX 3070 Laptop GPU)` |
| OpenGL version | 4.5 core profile | 4.2 core profile |
| Launch to script running, three runs | 6.3 to 6.4 s | 7.0 to 7.2 s |
| Slicer warnings at start | None | None |

- Under WSL, Mesa picks the D3D12 driver even inside Xvfb. The scripts set `LIBGL_ALWAYS_SOFTWARE=1` and `GALLIUM_DRIVER=llvmpipe` for Xvfb, so that images do not depend on the host's graphics card.
- WSLg mounts `/tmp/.X11-unix` read-only. `Xvfb -displayfd` then fails for every display number. The scripts choose a free number themselves, which works. Xvfb still prints socket warnings in its own log; they are harmless.
- There is no window manager under Xvfb. The harness places the window at (0, 0) with an exact size.
- No `QT_QPA_PLATFORM` setting or `--disable-cli-modules` flag was needed.

### The WSL clock

Observed by hand on the development machine:

- The wall clock jumps forward by about 2.6 s roughly every 32 s.
- The monotonic clock runs slow: it counted 55.8 s in 60.1 s of Windows time.

Durations and ages must therefore come from a monotonic clock (`time.monotonic()`, `/proc/uptime`), never from `time.time()`. The seconds in this document are WSL monotonic seconds. The recorder compensates for the jumps, which otherwise appear as freezes in the video.

## Scripts

All of them find Slicer through `scripts/slicer_env.sh`: `SLICER_BIN` from the environment, then from `.env.local`, then `Slicer` on `PATH`, then the newest `~/opt/Slicer-*/Slicer`. A wrong `SLICER_BIN` is an error. If nothing is found they print `blocked: Slicer not found` and exit with 69. They clear `PYTHONPATH`, `LD_LIBRARY_PATH` and similar variables, so a sourced ROS workspace does not reach Slicer.

### Run a script inside Slicer

```bash
scripts/slicer_run_script.sh my_check.py --timeout 60 --module-path slicer/MRIRobotWorkbench -- out_dir
```

| Exit status | Meaning |
|---|---|
| The script's own | It called `slicer_harness.finish(status)` |
| 1 | An uncaught exception, or Slicer closed without `finish()` |
| 64 | Wrong usage |
| 69 | Blocked: a prerequisite is missing |
| 124 | Timed out; the Slicer it started was killed |

A script that ends without calling `finish()` leaves Slicer running until the timeout. That is deliberate: its timers may still have work to do. Exceptions in Qt callbacks and on threads fail the run too, and their tracebacks are at the end of the log. Runs use `--testing`, which starts from fresh temporary settings and ignores the user's.

### `slicer_harness`

`tests/slicer/harness/slicer_harness.py` is importable in every script started this way.

| Function | Purpose |
|---|---|
| `finish(status=0)`, `fail(message)`, `check(condition, message)` | End the run, or fail it |
| `process_events(seconds)`, `wait_until(predicate, timeout_s, what)`, `wait_for_render()` | Wait with the event loop running |
| `select_module(name)` | Open a module and return its widget; fail if it did not open |
| `set_window_size(width, height)`, `set_panel_width(width)` | Fix the layout before a screenshot |
| `screenshot_window(path)`, `screenshot_3d(path)`, `screenshot_slice(path, "Red")` | Save a PNG |
| `write_result(path, dict)` | Write JSON in one step |
| `start_recording()`, `stop_recording()` | Mark the part to record; no effect without a recorder |

### Start Slicer for a person

```bash
scripts/slicer_up.sh --module-path slicer/MRIRobotWorkbench --module MRIRobotWorkbench
scripts/slicer_up.sh --status
scripts/slicer_up.sh --stop
```

The process record is `$CORTEXNAV_HOME/run/slicer.pid` and logs go to `$CORTEXNAV_HOME/logs/`. `--stop` sends SIGTERM to that instance only, so unsaved work in it is lost.

### Record a video

```bash
scripts/slicer_capture_recording.sh demo.mp4 --size 1280x720 --on-signal -- \
  scripts/slicer_run_script.sh tests/slicer/harness/scripts/demo_rotation.py
```

The output is H.264, yuv420p, 15 frames per second by default. With `--on-signal`, only the part between `start_recording()` and `stop_recording()` is kept. The example gives a video of about 7.3 s.

## Facts for the module author

The working examples are `tests/slicer/harness/modules/CortexNavProbe/CortexNavProbe.py` and the `check_*.py` scripts in `tests/slicer/harness/scripts/`.

### Discovering and driving a module

- `--additional-module-paths` takes the directory that contains `<Name>.py`. The module is then `slicer.modules.<name in lower case>`.
- `slicer.util.selectModule(name)` does not raise when it fails. The probe module could not be opened while its category was `Testing`; changing only the category fixed it. Use `harness.select_module(name)`, which checks.
- `slicer.util.getModuleWidget(name)` returns the Python widget. Call its methods, or `button.click()`.
- `cleanup()` runs when the module is reloaded with `slicer.util.reloadScriptedModule(name)`, and when Slicer exits normally. It does not run when Slicer is killed.

### HTTP on a thread

`http.client`, `urllib.request`, `json`, `threading`, `queue`, `socket` and `ssl` all import.

- A `threading.Thread` makes the request and puts the result on a `queue.Queue`. A `qt.QTimer` (20 ms in the probe) drains the queue on the main thread, which is the only one to touch MRML or widgets.
- During a request that took 2.0 s, a 5 ms timer on the main thread ticked 407 times. The largest gap was 12 ms.
- Events from an open stream reached the main thread 20 to 22 ms after the server sent them.
- To stop a stream, call `shutdown(socket.SHUT_RDWR)` on its socket and join the thread. A thread blocked in a read ended in less than 1 ms, on reload and on exit.
- Keep the socket yourself: call `connection.connect()` and save `connection.sock` before the request. For a stream without a length, `connection.sock` is `None` after `getresponse()`.

### Volumes

`slicer.util.addVolumeFromArray(array_kji, ijkToRAS=affine)` takes the array indexed `[k, j, i]` and a 4x4 NumPy matrix in millimetres. From an array indexed `[i, j, k]`, pass `np.ascontiguousarray(array_ijk.transpose(2, 1, 0))`.

Checked with a 24 x 30 x 17 volume, spacing 0.9 x 1.3 x 2.4 mm, rotated about all three axes, with one bright voxel at IJK (5, 21, 12):

| Source | Result |
|---|---|
| Affine applied to the index | RAS (19.994171, -17.698966, 35.046889) mm |
| Slicer's IJK-to-RAS matrix applied to the voxel Slicer holds | The same, within 1e-9 mm |
| Voxel under that RAS point in the red slice view | IJK (5, 21, 12), within 1e-6 |
| NiBabel reading the NIfTI file that Slicer saved | The same voxel and position, within 1e-4 mm |

### Markups, models and transforms

- Points: `AddControlPoint(vtk.vtkVector3d(r, a, s), label)`. `GetNthControlPointPositionWorld` includes the parent transform; `GetNthControlPointPosition` does not.
- Colours: `SetSelectedColor` on the display node colours points whose selected flag is on, which is the default, and `SetColor` those whose flag is off. This suits included and excluded fiducials.
- Lines: `vtkMRMLMarkupsLineNode` with two points; `GetLineLengthWorld()` gives millimetres. The label in the views shows the name and length.
- Models: `slicer.modules.models.logic().AddModel(polydata)` takes the output of any VTK source.
- Transforms: `slicer.util.updateTransformMatrixFromArray(node, matrix)`, then `model.SetAndObserveTransformNodeID(node.GetID())`. `GetRASBounds` includes the transform.
- **Mesh files are read as LPS by default.** `slicer.util.loadModel` flipped the x and y of an STL file. Read robot meshes with `vtkSTLReader` and `AddModel`, or pass `{"coordinateSystem": slicer.vtkMRMLStorageNode.CoordinateSystemRAS}` to `slicer.util.loadNodeFromFile`. Both kept the coordinates.
- Mouse placement works under Xvfb. In place mode, an `xdotool` click in the red slice view put a point at the RAS position under the pointer, within one pixel. Start `xdotool` with `env=slicer.util.startupEnvironment()`.

### Theme and fonts

- The theme is dark when `slicer.app.palette().color(qt.QPalette.Window).lightness() < 128`.

| Style | Window | Text | Base | Disabled text |
|---|---|---|---|---|
| `Slicer` (default here) | `#efefef` | `#000000` | `#ffffff` | `#bebebe` |
| `Light Slicer` | `#ffffff` | `#000000` | `#ffffff` | `#bebebe` |
| `Dark Slicer` | `#323232` | `#ffffff` | `#1e1e1e` | `#6d6d6d` |

- To switch in a test, call `slicer.app.setStyle("Dark Slicer")` and then `slicer.app.setPalette(slicer.app.style().standardPalette())`. The first call alone does not change the palette.
- `slicer.app.connect("paletteChanged(QPalette)", callback)` reports changes. It also fires on `setStyle()`, before the new palette is in place, so handle repeated calls.
- `qt.QFontDatabase.systemFont(qt.QFontDatabase.FixedFont)` gives the fixed-width font: DejaVu Sans Mono here. The interface font is DejaVu Sans.

### A status area that stays visible

Slicer puts the whole module inside a scroll area, so a plain layout scrolls the status away. Put the status frame first in `self.layout`, then a `qt.QScrollArea` with stretch 1 that holds the `ctk.ctkCollapsibleButton` sections. With every section open, the inner area scrolled, the outer one had nothing to scroll, and the status area did not move.

In a 1920 x 1080 window the module panel is 723 px high. Hiding Slicer's data probe, logo and help section with `slicer.util.setDataProbeVisible(False)`, `setApplicationLogoVisible(False)` and `setModuleHelpSectionVisible(False)` gives 967 px.

### Repeatable screenshots

Set the window size and panel width, then use the harness functions, which draw every view first. Under Xvfb, two consecutive window screenshots were identical in every pixel. Under WSLg the real mouse pointer can hover over a view and change the data probe text, so take reference images under Xvfb.

## Tests

```bash
python -m pytest tests/slicer -q
```

The tests start the real Slicer under Xvfb and take about two minutes. Without Slicer they fail with `blocked: Slicer not found`; they are never skipped.
