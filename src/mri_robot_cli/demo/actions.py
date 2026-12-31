"""What a user does in the demonstration, apart from what is measured and checked.

A step prepares the inputs, has the action carried out through ``ctx.actions`` and then
checks what the service stored. :class:`ServiceActions` asks the service directly, for a run
without a window. :class:`~mri_robot_cli.demo.window.WindowActions` has the same work done
with the controls of the 3D Slicer module. Lengths are metres.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol

from mri_robot_cli.demo.manifest import shifted_pose
from mri_robot_core.models import FRAME_BASE_LINK, FRAME_PHANTOM

if TYPE_CHECKING:
    from mri_robot_cli.demo.context import DemoContext, Matrix
    from mri_robot_cli.demo.manifest import MotionSpeed
    from mri_robot_cli.demo.results import StepRecorder

__all__ = ["DemoActions", "ServiceActions", "pose_body"]

IMPORT_TIMEOUT_S: Final = 180.0
REGISTRATION_TIMEOUT_S: Final = 600.0
PLAN_TIMEOUT_S: Final = 120.0
_REPORT_ID: Final = "demo_report"


def pose_body(T_base_link_from_phantom: Matrix) -> dict[str, Any]:
    """The request body of a phantom pose, metres."""
    return {
        "parent_frame": FRAME_BASE_LINK,
        "child_frame": FRAME_PHANTOM,
        "matrix": [[float(value) for value in row] for row in T_base_link_from_phantom],
    }


class DemoActions(Protocol):
    """The user's part of the workflow. Ids are those the service stores."""

    def create_project(self, ctx: DemoContext, name: str) -> dict[str, Any]:
        """Create the project; returns its document with ``id`` and ``path``."""

    def import_volume(
        self, ctx: DemoContext, role: str, name: str, path: Path, entry: dict[str, Any]
    ) -> tuple[str, str]:
        """Import an image and return the ids of the volume and of its job."""

    def mark_fiducials(
        self, ctx: DemoContext, volume_id: str, clicks: list[dict[str, Any]], held_out: list[str]
    ) -> None:
        """Mark, refine and pair every fiducial of the reference image."""

    def register_points(self, ctx: DemoContext) -> str:
        """Register the image to the phantom; returns the registration's id."""

    def register_images(self, ctx: DemoContext, moving_volume_id: str) -> str:
        """Register the second image to the first; returns the registration's id."""

    def place_target(
        self, ctx: DemoContext, name: str, label: str, marked: dict[str, Any], volume_id: str
    ) -> str:
        """Store a navigation target at a marked position and return its id."""

    def start_tracking(self, ctx: DemoContext, nominal: Matrix) -> Matrix:
        """Start the simulated camera; returns the declared ``T_base_link_from_phantom``."""

    def move_phantom(self, ctx: DemoContext) -> Matrix:
        """Move the simulated phantom; returns its declared pose afterwards."""

    def plan(self, ctx: DemoContext, target_id: str, speed: MotionSpeed) -> str:
        """Plan a motion to a target's standoff pose and return the plan's id."""

    def execute(self, ctx: DemoContext, plan_id: str) -> None:
        """Start a planned motion; a refusal raises its reason."""

    def stop(self, ctx: DemoContext) -> None:
        """Ask for the running motion to be stopped."""

    def show_stale_plan(self, ctx: DemoContext, rec: StepRecorder) -> None:
        """Record what the user is told about a plan that no longer holds."""

    def show_restart(self, ctx: DemoContext, rec: StepRecorder) -> None:
        """Record what the user is told after the service was started again."""

    def make_report(self, ctx: DemoContext) -> str:
        """Render the report and return its id."""


class ServiceActions:
    """Every action as a request to the service, with the ids of the manifest."""

    def create_project(self, ctx: DemoContext, name: str) -> dict[str, Any]:
        """See :class:`DemoActions`."""
        project: dict[str, Any] = ctx.api.post("/projects", {"name": name})
        return project

    def import_volume(
        self, ctx: DemoContext, role: str, name: str, path: Path, entry: dict[str, Any]
    ) -> tuple[str, str]:
        """See :class:`DemoActions`."""
        body = {
            "path": str(path),
            "role": role,
            "volume_id": name,
            "label": entry["label"],
            "data_origin": entry["data_origin"],
        }
        job = ctx.api.post(ctx.project_path("/volumes/import"), body)
        done = ctx.api.wait_for_job(job, timeout_s=IMPORT_TIMEOUT_S)
        return name, str(done["id"])

    def mark_fiducials(
        self, ctx: DemoContext, volume_id: str, clicks: list[dict[str, Any]], held_out: list[str]
    ) -> None:
        """See :class:`DemoActions`."""
        pairs = []
        for click in clicks:
            found = ctx.localize(volume_id, click)
            pairs.append(
                {
                    "id": click["id"],
                    "label": found["point"]["label"],
                    "image_point": {
                        "frame": found["point"]["frame"],
                        "position_m": found["point"]["position_m"],
                        "provenance": "simulated_annotation_refined",
                        "source_volume_id": volume_id,
                    },
                    "phantom_fiducial_id": click["id"],
                    "evaluation_only": click["id"] in held_out,
                    "measurement": {
                        "shift_m": found["shift_m"],
                        "contrast_to_noise": found["contrast_to_noise"],
                        "quality": found["quality"],
                    },
                }
            )
        path = ctx.project_path("/fiducials")
        revision = ctx.api.get(path)["collection_revision"]
        ctx.api.put(path, {"expected_revision": revision, "pairs": pairs})

    def register_points(self, ctx: DemoContext) -> str:
        """See :class:`DemoActions`."""
        body = ctx.manifest.point_registration.model_dump()
        job = ctx.api.post(ctx.project_path("/registrations/points"), body)
        ctx.api.wait_for_job(job, timeout_s=REGISTRATION_TIMEOUT_S)
        return str(body["registration_id"])

    def register_images(self, ctx: DemoContext, moving_volume_id: str) -> str:
        """See :class:`DemoActions`."""
        body = {
            **ctx.manifest.image_registration.model_dump(),
            "moving_volume_id": moving_volume_id,
        }
        job = ctx.api.post(ctx.project_path("/registrations/images"), body)
        ctx.api.wait_for_job(job, timeout_s=REGISTRATION_TIMEOUT_S)
        return str(body["registration_id"])

    def place_target(
        self, ctx: DemoContext, name: str, label: str, marked: dict[str, Any], volume_id: str
    ) -> str:
        """See :class:`DemoActions`."""
        body = {
            "id": name,
            "label": label,
            "frame": marked["frame"],
            "position_m": marked["position_m"],
            "source_volume_id": volume_id,
            "role": "navigation",
        }
        return str(ctx.api.post(ctx.project_path("/targets"), body)["target"]["id"])

    def start_tracking(self, ctx: DemoContext, nominal: Matrix) -> Matrix:
        """See :class:`DemoActions`."""
        choice = ctx.manifest.tracking
        pose = shifted_pose(nominal, choice.phantom_translation_m, choice.phantom_rotation_z_rad)
        ctx.api.post(
            ctx.project_path("/tracking/start"),
            {"source": "synthetic", "seed": choice.seed, "phantom_pose": pose_body(pose)},
        )
        return pose

    def move_phantom(self, ctx: DemoContext) -> Matrix:
        """See :class:`DemoActions`."""
        move = ctx.manifest.phantom_move
        pose = shifted_pose(ctx.phantom_pose, move.translation_m, move.rotation_z_rad)
        ctx.api.post(
            ctx.project_path("/tracking/simulation"),
            {"phantom_pose": pose_body(pose), "duration_s": move.duration_s},
        )
        return pose

    def plan(self, ctx: DemoContext, target_id: str, speed: MotionSpeed) -> str:
        """See :class:`DemoActions`."""
        submitted = ctx.api.post(
            ctx.project_path("/robot/plans"), {"target_id": target_id, **speed.model_dump()}
        )
        ctx.api.wait_for_job(submitted["job"], timeout_s=PLAN_TIMEOUT_S)
        return str(submitted["plan_id"])

    def execute(self, ctx: DemoContext, plan_id: str) -> None:
        """See :class:`DemoActions`."""
        ctx.api.post(ctx.project_path(f"/robot/plans/{plan_id}/execute"))

    def stop(self, ctx: DemoContext) -> None:
        """See :class:`DemoActions`."""
        ctx.api.post(
            ctx.project_path("/robot/stop"), {"reason": "stop requested by the demonstration"}
        )

    def show_stale_plan(self, ctx: DemoContext, rec: StepRecorder) -> None:
        """Nothing is shown to anyone without a window."""

    def show_restart(self, ctx: DemoContext, rec: StepRecorder) -> None:
        """Nothing is shown to anyone without a window."""

    def make_report(self, ctx: DemoContext) -> str:
        """See :class:`DemoActions`."""
        job = ctx.api.post(ctx.project_path("/reports"), {"report_id": _REPORT_ID})
        ctx.api.wait_for_job(job, timeout_s=REGISTRATION_TIMEOUT_S)
        return _REPORT_ID
