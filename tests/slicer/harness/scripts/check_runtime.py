"""Report versions, renderer, theme and fonts, and take one screenshot of each kind.

Arguments: the output directory.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import numpy as np
import qt
import slicer_harness as harness
import vtk

import slicer

uptime_s = float(Path("/proc/uptime").read_text().split()[0])
startup_s = uptime_s - float(os.environ["CORTEXNAV_SLICER_LAUNCH_UPTIME"])
out = Path(sys.argv[1])

modules = {}
for name in ("http.client", "urllib.request", "json", "threading", "queue", "socket", "ssl"):
    try:
        importlib.import_module(name)
        modules[name] = True
    except ImportError:
        modules[name] = False


def theme() -> dict[str, object]:
    palette = slicer.app.palette()
    return {
        "dark": palette.color(qt.QPalette.Window).lightness() < 128,
        "window": palette.color(qt.QPalette.Window).name(),
        "text": palette.color(qt.QPalette.WindowText).name(),
        "base": palette.color(qt.QPalette.Base).name(),
        "disabled_text": palette.color(qt.QPalette.Disabled, qt.QPalette.WindowText).name(),
    }


# A solid block, so that the slice views have something to show.
array = np.zeros((40, 50, 60), dtype=np.int16)
array[8:30, 10:45, 15:40] = 400
array[14:20, 15:25, 20:35] = 900
affine = np.diag([2.0, 2.0, 2.5, 1.0])
affine[:3, 3] = [-60.0, -50.0, -50.0]
volume = slicer.util.addVolumeFromArray(array, ijkToRAS=affine, name="Block")
slicer.util.setSliceViewerLayers(background=volume, fit=True)

ball = vtk.vtkSphereSource()
ball.SetRadius(40)
ball.SetThetaResolution(48)
ball.SetPhiResolution(48)
ball.Update()
model = slicer.modules.models.logic().AddModel(ball.GetOutput())
model.GetDisplayNode().SetColor(0.9, 0.5, 0.2)
slicer.util.resetThreeDViews()

harness.set_panel_width(520)
harness.screenshot_window(out / "window.png")
harness.screenshot_window(out / "window_again.png")
harness.screenshot_3d(out / "view_3d.png")
harness.screenshot_slice(out / "slice_red.png", "Red")

render_window = slicer.app.layoutManager().threeDWidget(0).threeDView().renderWindow()
capabilities = {}
for line in render_window.ReportCapabilities().splitlines():
    for key in ("vendor", "renderer", "version"):
        if line.startswith(f"OpenGL {key} string:"):
            capabilities[key] = line.split(":", 1)[1].strip()

default_theme = theme()
palette_changes: list[int] = []
slicer.app.connect("paletteChanged(QPalette)", lambda _palette: palette_changes.append(1))
styles = {}
for style in ("Dark Slicer", "Light Slicer"):
    slicer.app.setStyle(style)
    slicer.app.setPalette(slicer.app.style().standardPalette())  # setStyle() alone leaves it
    harness.process_events(0.3)
    styles[style] = theme()
    harness.screenshot_window(out / f"{style.split()[0].lower()}.png")

fixed = qt.QFontDatabase.systemFont(qt.QFontDatabase.FixedFont)
window = slicer.util.mainWindow()
harness.write_result(
    out / "runtime.json",
    {
        "slicer": slicer.app.applicationVersion,
        "revision": slicer.app.revision,
        "python": sys.version.split()[0],
        "qt": qt.qVersion(),
        "vtk": vtk.vtkVersion.GetVTKVersion(),
        "numpy": np.__version__,
        "startup_s": startup_s,
        "opengl": capabilities,
        "standard_library": modules,
        "window_size": [window.width, window.height],
        "device_pixel_ratio": window.devicePixelRatioF(),
        "configured_style": slicer.app.settings().value("Styles/Style"),
        "default_theme": default_theme,
        "styles": styles,
        "palette_change_signals": len(palette_changes),
        "fixed_font": qt.QFontInfo(fixed).family(),
        "fixed_font_is_fixed_pitch": qt.QFontInfo(fixed).fixedPitch(),
        "interface_font": qt.QFontInfo(slicer.app.font()).family(),
        "sys_path": sys.path,
    },
)
harness.finish(0)
