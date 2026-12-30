"""Create markups and models, transform one, and read positions back in RAS millimetres.

Arguments: the output directory.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import qt
import slicer_harness as harness
import vtk

import slicer

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
scene = slicer.mrmlScene

transform = scene.AddNewNodeByClass("vtkMRMLLinearTransformNode", "Pose")
pose = np.array(
    [[0.0, -1.0, 0.0, 12.0], [1.0, 0.0, 0.0, -34.0], [0.0, 0.0, 1.0, 5.5], [0.0, 0.0, 0.0, 1.0]]
)
slicer.util.updateTransformMatrixFromArray(transform, pose)

# Point list.
POINT = (10.0, 20.0, -5.0)
points = scene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "Fiducials")
points.CreateDefaultDisplayNodes()
points.AddControlPoint(vtk.vtkVector3d(*POINT), "F1")
points.AddControlPoint(vtk.vtkVector3d(-30.0, 5.0, 25.0), "F2")
points.SetNthControlPointSelected(1, False)
display = points.GetDisplayNode()
display.SetSelectedColor(0.91, 0.77, 0.28)  # points whose "selected" flag is on, the default
display.SetColor(0.54, 0.54, 0.54)  # points whose "selected" flag is off
display.SetTextScale(3.0)
local, world = [0.0] * 3, [0.0] * 3
points.SetAndObserveTransformNodeID(transform.GetID())
points.GetNthControlPointPosition(0, local)
points.GetNthControlPointPositionWorld(0, world)

# Line.
line = scene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", "Pointer ray")
line.CreateDefaultDisplayNodes()
line.AddControlPoint(vtk.vtkVector3d(0.0, 0.0, 0.0))
line.AddControlPoint(vtk.vtkVector3d(30.0, 40.0, 0.0))
line.GetDisplayNode().SetSelectedColor(0.09, 0.72, 0.83)

# Model from a VTK source: an ellipsoid with different semi-axes.
sphere = vtk.vtkSphereSource()
sphere.SetRadius(1.0)
sphere.SetThetaResolution(64)
sphere.SetPhiResolution(65)
scale = vtk.vtkTransform()
scale.Scale(75.0, 95.0, 85.0)
ellipsoid = vtk.vtkTransformPolyDataFilter()
ellipsoid.SetTransform(scale)
ellipsoid.SetInputConnection(sphere.GetOutputPort())
ellipsoid.Update()
phantom = slicer.modules.models.logic().AddModel(ellipsoid.GetOutput())
phantom.SetName("Phantom")
phantom.GetDisplayNode().SetColor(0.60, 0.65, 0.69)
phantom.GetDisplayNode().SetOpacity(0.3)
phantom.SetAndObserveTransformNodeID(transform.GetID())
bounds = [0.0] * 6
phantom.GetRASBounds(bounds)

# Model from a mesh file: an off-centre box, so that an axis flip shows.
box = vtk.vtkCubeSource()
box.SetBounds(10, 30, 40, 80, 5, 15)
writer = vtk.vtkSTLWriter()
writer.SetFileName(str(out / "box.stl"))
writer.SetInputConnection(box.GetOutputPort())
writer.SetFileTypeToBinary()
writer.Write()


def local_bounds(node: vtk.vtkObject) -> list[float]:
    return list(node.GetPolyData().GetBounds())


loaded_default = slicer.util.loadModel(str(out / "box.stl"))
loaded_ras = slicer.util.loadNodeFromFile(
    str(out / "box.stl"),
    "ModelFile",
    {"coordinateSystem": slicer.vtkMRMLStorageNode.CoordinateSystemRAS},
)
reader = vtk.vtkSTLReader()
reader.SetFileName(str(out / "box.stl"))
reader.Update()
read_directly = slicer.modules.models.logic().AddModel(reader.GetOutput())

# Place a point with a real mouse click in the red slice view.
target = scene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "Target")
target.CreateDefaultDisplayNodes()
slicer.modules.markups.logic().SetActiveList(target)
interaction = slicer.app.applicationLogic().GetInteractionNode()
interaction.SetPlaceModePersistence(0)
interaction.SetCurrentInteractionMode(interaction.Place)
harness.wait_for_render()
view = slicer.app.layoutManager().sliceWidget("Red").sliceView()
corner = view.mapToGlobal(qt.QPoint(0, 0))
click_xy = (200, 150)
environment = slicer.util.startupEnvironment()
for offset, extra in ((-20, []), (0, ["click", "1"])):
    x, y = corner.x() + click_xy[0] + offset, corner.y() + click_xy[1] + offset
    subprocess.run(["xdotool", "mousemove", str(x), str(y), *extra], check=True, env=environment)
    harness.process_events(0.3)
harness.wait_until(
    lambda: target.GetNumberOfDefinedControlPoints() == 1, 5, "the click to place a point"
)
placed = [0.0] * 3
target.GetNthControlPointPositionWorld(0, placed)
xy_to_ras = slicer.app.layoutManager().sliceWidget("Red").mrmlSliceNode().GetXYToRAS()
# Slice XY counts up from the bottom of the view; Qt counts down from the top.
under_mouse = xy_to_ras.MultiplyPoint((click_xy[0], view.height - 1 - click_xy[1], 0.0, 1.0))[:3]

slicer.util.resetThreeDViews()
harness.screenshot_window(out / "markups.png")
harness.write_result(
    out / "markups.json",
    {
        "point_local": local,
        "point_world": world,
        "point_world_expected": (pose @ [*POINT, 1.0])[:3].tolist(),
        "line_length_mm": line.GetLineLengthWorld(),
        "ellipsoid_ras_bounds": bounds,
        "stl_bounds_loaded_by_default": local_bounds(loaded_default),
        "stl_bounds_loaded_as_ras": local_bounds(loaded_ras),
        "stl_bounds_read_directly": local_bounds(read_directly),
        "clicked_point_ras": placed,
        "ras_under_mouse": under_mouse,
        "mm_per_pixel": abs(xy_to_ras.GetElement(0, 0)),
    },
)
harness.finish(0)
