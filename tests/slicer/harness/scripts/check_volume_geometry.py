"""Place one bright voxel at a known IJK index and ask Slicer where it is in RAS millimetres.

Arguments: the output directory.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import slicer_harness as harness
import vtk

import slicer

out = Path(sys.argv[1])
SHAPE_IJK = (24, 30, 17)
BRIGHT_IJK = (5, 21, 12)


def rotation(axis: int, degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    a, b = [n for n in range(3) if n != axis]
    matrix = np.eye(3)
    matrix[a, a] = matrix[b, b] = c
    matrix[a, b], matrix[b, a] = -s, s
    return matrix


affine = np.eye(4)
affine[:3, :3] = rotation(2, 17) @ rotation(0, -23) @ rotation(1, 11) @ np.diag([0.9, 1.3, 2.4])
affine[:3, 3] = [31.7, -52.3, 18.9]
expected_ras = (affine @ [*BRIGHT_IJK, 1.0])[:3]

array_ijk = np.zeros(SHAPE_IJK, dtype=np.int16)
array_ijk[BRIGHT_IJK] = 1000
# Slicer's arrays are indexed [k, j, i]. The copy makes the memory contiguous in that order.
array_kji = np.ascontiguousarray(array_ijk.transpose(2, 1, 0))
volume = slicer.util.addVolumeFromArray(array_kji, ijkToRAS=affine, name="Oblique")

# 1. The matrix Slicer stores, applied to the index at which VTK holds the bright voxel.
image = volume.GetImageData()
dimensions = image.GetDimensions()
found = [
    (i, j, k)
    for k in range(dimensions[2])
    for j in range(dimensions[1])
    for i in range(dimensions[0])
    if image.GetScalarComponentAsDouble(i, j, k, 0) > 500
]
harness.check(len(found) == 1, f"expected one bright voxel, found {found}")
ijk_to_ras = vtk.vtkMatrix4x4()
volume.GetIJKToRASMatrix(ijk_to_ras)
slicer_ras = ijk_to_ras.MultiplyPoint((*found[0], 1.0))[:3]

# 2. The slice view: put the red slice through the expected point and read the voxel under it.
slicer.util.setSliceViewerLayers(background=volume, fit=True)
slice_node = slicer.app.layoutManager().sliceWidget("Red").mrmlSliceNode()
slice_node.JumpSliceByCentering(*expected_ras)
harness.wait_for_render()
ras_to_xy = vtk.vtkMatrix4x4()
vtk.vtkMatrix4x4.Invert(slice_node.GetXYToRAS(), ras_to_xy)
xy = ras_to_xy.MultiplyPoint((*expected_ras, 1.0))[:3]
layer = slicer.app.layoutManager().sliceWidget("Red").sliceLogic().GetBackgroundLayer()
view_ijk = layer.GetXYToIJKTransform().TransformDoublePoint(xy)

path = out / "oblique.nii.gz"
harness.check(slicer.util.saveNode(volume, str(path)), "Slicer could not save the volume")
harness.write_result(
    out / "geometry.json",
    {
        "shape_ijk": SHAPE_IJK,
        "shape_slicer_array": slicer.util.arrayFromVolume(volume).shape,
        "bright_ijk": BRIGHT_IJK,
        "bright_ijk_in_slicer": found[0],
        "bright_ijk_under_slice_view": view_ijk,
        "affine": affine.tolist(),
        "expected_ras_mm": expected_ras.tolist(),
        "slicer_ras_mm": slicer_ras,
        "spacing_mm": volume.GetSpacing(),
        "saved": str(path),
    },
)
harness.finish(0)
