#!/usr/bin/env python3
# Copyright 2026 CortexNav contributors
# SPDX-License-Identifier: Apache-2.0
"""Generate the pointer tool mesh from the tool definition.

The body is a solid of revolution about ``tool0`` +z, written as a binary STL in metres in
the ``tool0`` frame. The profile is a flange disc, a straight shaft and a cone that ends at
the calibrated tip position, so the mesh and the ``tool0`` to ``pointer_tip`` transform are
derived from the same numbers.
"""

from __future__ import annotations

import argparse
import itertools
import math
import struct
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml

Vec3 = tuple[float, float, float]
Triangle = tuple[Vec3, Vec3, Vec3]


def profile_from_tool(tool: dict) -> list[tuple[float, float]]:
    """Return the (radius_m, z_m) profile of the pointer body, base to tip, in tool0."""
    translation = tool["translation_m"]
    rpy = tool["rotation_rpy_rad"]
    if (
        abs(translation[0]) > 1e-12
        or abs(translation[1]) > 1e-12
        or any(abs(a) > 1e-12 for a in rpy)
    ):
        raise ValueError(
            "the pointer body is a solid of revolution about tool0 +z; "
            "translation_m must be [0, 0, length] and rotation_rpy_rad must be zero"
        )
    tip_z = float(translation[2])
    body = tool["body"]
    flange_r = float(body["flange_radius_m"])
    flange_h = float(body["flange_height_m"])
    shaft_r = float(body["shaft_radius_m"])
    cone_z = float(body["cone_start_z_m"])
    tip_r = float(body["tip_radius_m"])
    if not 0.0 < flange_h < cone_z < tip_z:
        raise ValueError("expected 0 < flange_height_m < cone_start_z_m < tip z")
    if not 0.0 < tip_r < shaft_r < flange_r:
        raise ValueError("expected 0 < tip_radius_m < shaft_radius_m < flange_radius_m")
    return [
        (flange_r, 0.0),
        (flange_r, flange_h),
        (shaft_r, flange_h),
        (shaft_r, cone_z),
        (tip_r, tip_z),
    ]


def revolve(profile: Sequence[tuple[float, float]], segments: int) -> list[Triangle]:
    """Revolve a (radius, z) profile about +z and close both ends. Outward-facing triangles."""
    if segments < 8:
        raise ValueError("segments must be at least 8")
    angles = [2.0 * math.pi * k / segments for k in range(segments)]

    def ring(radius: float, z: float) -> list[Vec3]:
        return [(radius * math.cos(a), radius * math.sin(a), z) for a in angles]

    rings = [ring(r, z) for r, z in profile]
    triangles: list[Triangle] = []
    bottom_centre: Vec3 = (0.0, 0.0, profile[0][1])
    top_centre: Vec3 = (0.0, 0.0, profile[-1][1])
    for k in range(segments):
        n = (k + 1) % segments
        triangles.append((bottom_centre, rings[0][n], rings[0][k]))
        for lower, upper in itertools.pairwise(rings):
            triangles.append((lower[k], lower[n], upper[n]))
            triangles.append((lower[k], upper[n], upper[k]))
        triangles.append((top_centre, rings[-1][k], rings[-1][n]))
    return triangles


def normal(tri: Triangle) -> Vec3:
    """Unit normal of a triangle, or zero for a degenerate one."""
    (ax, ay, az), (bx, by, bz), (cx, cy, cz) = tri
    ux, uy, uz = bx - ax, by - ay, bz - az
    vx, vy, vz = cx - ax, cy - ay, cz - az
    nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    if length == 0.0:
        return (0.0, 0.0, 0.0)
    return (nx / length, ny / length, nz / length)


def write_binary_stl(path: Path, triangles: Sequence[Triangle]) -> None:
    """Write triangles (metres) as a binary STL with a fixed header, so output is reproducible."""
    header = b"CortexNav pointer tool, metres, frame tool0".ljust(80, b" ")
    with path.open("wb") as handle:
        handle.write(header)
        handle.write(struct.pack("<I", len(triangles)))
        for tri in triangles:
            handle.write(struct.pack("<3f", *normal(tri)))
            for vertex in tri:
                handle.write(struct.pack("<3f", *vertex))
            handle.write(struct.pack("<H", 0))


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tool", required=True, type=Path, help="pointer_tool.yaml")
    parser.add_argument("--output", required=True, type=Path, help="STL file to write")
    args = parser.parse_args(argv)

    tool = yaml.safe_load(args.tool.read_text(encoding="utf-8"))
    triangles = revolve(profile_from_tool(tool), int(tool["body"]["segments"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_binary_stl(args.output, triangles)
    print(f"wrote {args.output} ({len(triangles)} triangles)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
