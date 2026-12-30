"""Show a small volume and turn the 3D view through one full circle, for a recording."""

from __future__ import annotations

import time

import numpy as np
import slicer_harness as harness

import slicer

SECONDS = 7.0

k, j, i = np.mgrid[0:60, 0:70, 0:64].astype(float)
body = ((i - 32) / 26) ** 2 + ((j - 35) / 31) ** 2 + ((k - 30) / 25) ** 2 < 1
lump = ((i - 42) / 7) ** 2 + ((j - 28) / 10) ** 2 + ((k - 36) / 6) ** 2 < 1
array = np.where(lump, 900, np.where(body, 300, 0)).astype(np.int16)
affine = np.diag([2.5, 2.5, 2.5, 1.0])
affine[:3, 3] = [-80.0, -87.5, -75.0]
volume = slicer.util.addVolumeFromArray(array, ijkToRAS=affine, name="Generated volume")
slicer.util.setSliceViewerLayers(background=volume, fit=True)

rendering = slicer.modules.volumerendering.logic()
display = rendering.CreateDefaultVolumeRenderingNodes(volume)
display.GetVolumePropertyNode().Copy(rendering.GetPresetByName("MR-Default"))
display.SetVisibility(True)
slicer.util.resetThreeDViews()
harness.set_panel_width(420)
harness.wait_for_render()

harness.start_recording()
view = slicer.app.layoutManager().threeDWidget(0).threeDView()
camera = slicer.modules.cameras.logic().GetViewActiveCameraNode(view.mrmlViewNode())
offset = slicer.app.layoutManager().sliceWidget("Red").sliceController()
begin, turned = time.monotonic(), 0.0
while (elapsed := time.monotonic() - begin) < SECONDS:
    angle = 360.0 * elapsed / SECONDS
    camera.GetCamera().Azimuth(angle - turned)
    turned = angle
    camera.ResetClippingRange()
    offset.setSliceOffsetValue(-55.0 + 110.0 * elapsed / SECONDS)
    harness.process_events(0.02)
harness.stop_recording()
harness.finish(0)
