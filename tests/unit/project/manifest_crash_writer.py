"""Save a project in a tight loop until killed. Run by the atomic-save tests.

Usage: ``python manifest_crash_writer.py <project directory>``. Each save adds one transform
named ``X<generation>``, so a whole manifest of generation ``g`` holds exactly ``X1`` to
``X<g>``. The script prints ``ready`` once the project is open and then never returns.
"""

from __future__ import annotations

import sys

from mri_robot_core.models import FRAME_IMAGE_REFERENCE, FRAME_PHANTOM, Transform
from mri_robot_core.project import ProjectStore, VerifyMode

# A rigid transform with a rational rotation (a quarter turn about (-1, 2, 2) / 3).
MATRIX = (
    (1 / 9, -8 / 9, 4 / 9, 0.031),
    (4 / 9, 4 / 9, 7 / 9, -0.118),
    (-8 / 9, 1 / 9, 4 / 9, 0.064),
    (0.0, 0.0, 0.0, 1.0),
)


def main() -> None:
    store = ProjectStore.open(sys.argv[1], verify=VerifyMode.NONE)
    print("ready", flush=True)
    while True:
        number = store.manifest.generation + 1
        store.put(
            Transform(
                id=f"X{number}",
                parent_frame=FRAME_PHANTOM,
                child_frame=FRAME_IMAGE_REFERENCE,
                matrix=MATRIX,
                source="crash_writer",
            ),
            expected_revision=0,
        )


if __name__ == "__main__":
    main()
