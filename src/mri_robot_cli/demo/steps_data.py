"""Steps from the prerequisites to the registered images and the stored targets.

A step takes the shared context and its recorder, and returns the line that says what it
found. It raises when something is not as it must be. Lengths are metres.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Final

import numpy as np

from mri_robot_cli.demo.context import (
    IMPORT_TIMEOUT_S,
    REGISTRATION_TIMEOUT_S,
    DemoBlockedError,
    DemoContext,
    Matrix,
)
from mri_robot_cli.demo.kinematics import UrdfChain
from mri_robot_cli.demo.processes import HOST, choose_domain, choose_port, port_in_use
from mri_robot_cli.demo.results import StepRecorder
from mri_robot_cli.doctor import DoctorContext, run_checks
from mri_robot_cli.fixtures_cmd import run_fixtures
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.reporting.environment import collect_environment_manifest
from mri_robot_service.bridge_client import BridgeClient

__all__ = [
    "check_prerequisites",
    "import_volumes",
    "place_targets",
    "prepare_fixtures",
    "refine_fiducials",
    "register_images",
    "register_points",
    "start_robot_stack",
    "start_service",
]

_PYTHON_NEEDS: Final = ("python", "python_environment", "python_packages")
_ROBOT_NEEDS: Final = (
    "ros2_humble",
    "moveit",
    "ur_description",
    "ros2_control",
    "robot_workspace",
)
_CAPTURE_NEEDS: Final = ("xvfb", "capture_tools")
_OBSERVATION: Final = Path("phantom_default") / "observation"


def mm(value_m: float) -> str:
    """A length for a progress line, in millimetres."""
    return f"{value_m * 1000:.3f} mm"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inside(path: Path, folder: Path) -> bool:
    """True when ``path`` lies in ``folder``, also when the folder is mounted twice."""
    existing = path.absolute()
    while not existing.exists():
        existing = existing.parent
    return any(parent.samefile(folder) for parent in (existing, *existing.parents))


# --------------------------------------------------------------------------------------
# Readiness
# --------------------------------------------------------------------------------------


def check_prerequisites(ctx: DemoContext, rec: StepRecorder) -> str:
    """Look for everything the demonstration needs, with the checks of ``doctor``."""
    options = ctx.options
    if _inside(options.home, options.checkout):
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            "The state directory lies inside the source checkout, where databases and logs "
            "do not belong.",
            "option:--home",
            action="Choose a folder outside the repository.",
        )
    needed = _PYTHON_NEEDS + (() if options.bridge_url is not None else _ROBOT_NEEDS)
    if options.form == "interactive":
        needed += ("slicer",)
    checks = {check.id: check for check in run_checks(DoctorContext(checkout=options.checkout))}
    missing = [checks[name] for name in needed if checks[name].status == "missing"]
    for name in needed:
        rec.fact(name, checks[name].status)
    if missing:
        raise DemoBlockedError(
            [
                f"{check.title}: {check.detail}" + (f"; fix: {check.fix}" if check.fix else "")
                for check in missing
            ]
        )
    absent = [checks[name].detail for name in _CAPTURE_NEEDS if checks[name].status != "present"]
    ctx.capture_problem = "; ".join(absent) or None
    environment = collect_environment_manifest(options.checkout)
    ctx.versions = {
        "os": environment["os"]["distribution"],
        "python": environment["python"],
        "ros": environment["ros"],
        "slicer": environment["slicer"]["version"],
        "source": environment["source"],
        "clock": environment["clock"],
    }
    for name in ("phantom_default.json", "workcell_default.json", "tracking_default.json"):
        ctx.input_sha256[f"manifests/{name}"] = _sha256(options.manifests_dir / name)
    return f"{len(needed)} prerequisites present"


def start_service(ctx: DemoContext, rec: StepRecorder) -> str:
    """Use the service that runs on the state directory, or start one."""
    options, choice = ctx.options, ctx.manifest.service
    options.home.mkdir(parents=True, exist_ok=True)
    stack_runs = options.bridge_url is None and ctx.stack.find_running()
    found = ctx.service.find_running()
    if found:
        if options.service_port not in (None, ctx.service.port):
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"A service already runs on this state directory at port {ctx.service.port}.",
                "service",
                action="Leave --service-port out to use it, or choose another --home.",
            )
    else:
        port = choose_port(choice.preferred_port, requested=options.service_port, what="service")
        if options.bridge_url is not None:
            bridge_url = options.bridge_url
        elif stack_runs and ctx.stack.record is not None:
            bridge_url = f"http://{HOST}:{ctx.stack.record.port}"
        else:
            bridge_port = choose_port(
                choice.preferred_bridge_port,
                requested=options.bridge_port,
                what="robot bridge",
                taken=port,
            )
            bridge_url = f"http://{HOST}:{bridge_port}"
        ctx.service.start(port=port, data_roots=[options.data_dir], bridge_url=bridge_url)
    ctx.connect()
    health = ctx.api.get("/health")
    rec.require("service is healthy", health["status"] == "ok", f"status {health['status']}")
    capabilities = ctx.api.get("/capabilities")
    ctx.versions["service"] = capabilities["version"]
    ctx.versions["service_runtime"] = capabilities["runtime_versions"]
    ctx.bridge = BridgeClient(health["robot"]["bridge_url"])
    rec.fact("service_version", capabilities["version"])
    rec.reference("already_running", found)
    rec.reference("port", ctx.service.port)
    return f"service {'found' if found else 'started'} on port {ctx.service.port}"


def start_robot_stack(ctx: DemoContext, rec: StepRecorder) -> str:
    """Use the robot stack that runs, or start one, and read the robot's description."""
    options, choice = ctx.options, ctx.manifest.service
    port = int(ctx.robot.base_url.rsplit(":", 1)[1])
    own = options.bridge_url is None
    found = own and ctx.stack.find_running()
    if own and not found:
        if port_in_use(port):
            raise CortexNavError(
                ErrorCode.INVALID_STATE,
                f"The service expects the robot bridge on port {port}, which another process "
                "uses, and no robot stack is recorded in this state directory.",
                f"port:{port}",
                action="Choose another --home, or stop the process on that port.",
            )
        domain = choose_domain(choice.preferred_ros_domain, requested=options.ros_domain)
        ctx.stack.start(
            domain=domain,
            port=port,
            timeout_s=choice.robot_start_timeout_s,
            display=None if ctx.capture_problem else "--headless-display",
        )
    record = ctx.stack.record
    if own and record is not None and record.port != port:
        raise CortexNavError(
            ErrorCode.INVALID_STATE,
            f"The robot stack of this state directory uses port {record.port}, but the service "
            f"expects it on port {port}.",
            "robot_stack",
            action="Stop both with 'make down', then run the demonstration again.",
        )
    health = ctx.robot.health()
    ctx.ros_domain = health.ros.domain_id
    rec.require("robot is ready", health.ready, "; ".join(health.not_ready_reasons) or "ready")
    rec.require(
        "robot is simulated",
        health.backend.verified and not health.backend.violation,
        f"hardware plugin {health.backend.hardware_plugin}",
    )
    model = ctx.robot.robot_model()
    urdf = ctx.stack.urdf()
    digest = hashlib.sha256(urdf.encode("utf-8")).hexdigest()
    rec.require(
        "robot description matches the running robot",
        digest == model.urdf_sha256,
        f"SHA-256 {digest[:12]} and {model.urdf_sha256[:12]}",
    )
    ctx.chain = UrdfChain(urdf, model.base_frame, model.tip_frame)
    ctx.input_sha256["robot_description"] = digest
    rec.fact("hardware_plugin", health.backend.hardware_plugin)
    rec.number("moving_joints", len(ctx.chain.movable_joint_names), "count", "exact")
    rec.reference("already_running", found or not own)
    rec.reference("port", port)
    rec.reference("ros_domain_id", ctx.ros_domain)
    how = "found" if found or not own else "started"
    return f"robot stack {how} on port {port}, ROS domain {ctx.ros_domain}, simulated hardware"


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------


def prepare_fixtures(ctx: DemoContext, rec: StepRecorder) -> str:
    """Generate the phantom images, or verify the ones that are there."""
    report = run_fixtures(
        ctx.options.data_dir, ctx.options.manifests_dir, tracking=False, progress=ctx.note
    )
    images = next(part for part in report.parts if part.kind == "images")
    path = ctx.options.data_dir / _OBSERVATION / "image_manifest.json"
    ctx.image_manifest = json.loads(path.read_text(encoding="utf-8"))
    ctx.input_sha256["image_manifest.json"] = _sha256(path)
    rec.fact("image_manifest_sha256", ctx.input_sha256["image_manifest.json"])
    rec.fact("data_origin", ctx.image_manifest["data_origin"])
    rec.reference("action", images.action)
    rec.number("observation_files", images.observation_files, "count", "exact")
    return f"phantom images {images.action}, {images.observation_files} files"


def _volume_entry(ctx: DemoContext, volume_id: str) -> dict[str, Any]:
    for entry in ctx.image_manifest["volumes"]:
        if entry["volume_id"] == volume_id:
            found: dict[str, Any] = entry
            return found
    raise CortexNavError(
        ErrorCode.NOT_FOUND,
        f"The generated images hold no volume {volume_id!r}.",
        f"volume:{volume_id}",
        action="Correct the volume id in the demonstration manifest.",
    )


def _corners(affine: Any, shape: Any) -> Matrix:
    """The centres of the eight corner voxels, in metres."""
    steps = np.array(
        [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=np.float64
    ) * (np.asarray(shape, dtype=np.float64) - 1.0)
    matrix = np.asarray(affine, dtype=np.float64)
    corners: Matrix = steps @ matrix[:3, :3].T + matrix[:3, 3]
    return corners


def import_volumes(ctx: DemoContext, rec: StepRecorder) -> str:
    """Create the project and import both volumes, each from its own file format."""
    project = ctx.api.post("/projects", {"name": ctx.manifest.project_name})
    ctx.project_id, ctx.project_dir = project["id"], Path(project["path"])
    rec.reference("project_id", ctx.project_id)
    folder = ctx.options.data_dir / _OBSERVATION
    choices = ctx.manifest.volumes
    for role, choice in (("fixed", choices.fixed), ("moving", choices.moving)):
        entry = _volume_entry(ctx, choice.volume_id)
        source = entry[choice.source_format]
        job = ctx.api.post(
            ctx.project_path("/volumes/import"),
            {
                "path": str(
                    folder / source["directory" if choice.source_format == "dicom" else "path"]
                ),
                "role": role,
                "volume_id": choice.volume_id,
                "label": entry["label"],
                "data_origin": entry["data_origin"],
            },
        )
        done = ctx.api.wait_for_job(job, timeout_s=IMPORT_TIMEOUT_S)
        rec.reference(f"{role}_job_id", done["id"])
        view = ctx.api.get(ctx.project_path(f"/volumes/{choice.volume_id}"))
        volume = view["volume"]
        rec.fact(f"{role}_source_format", volume["source_format"])
        rec.fact(f"{role}_shape_ijk", volume["shape_ijk"])
        rec.fact(f"{role}_content_hash", volume["content_hash"])
        ctx.input_sha256[f"volume:{choice.volume_id}"] = volume["content_hash"]
        rec.require(
            f"{role} voxels are the generated ones",
            volume["content_hash"] == entry["content_hash"],
            f"content hash {volume['content_hash'][:12]}",
        )
        difference = _corners(volume["affine_ras_m_from_voxel"], volume["shape_ijk"]) - _corners(
            entry["affine_ras_m_from_voxel"], entry["shape_ijk"]
        )
        rec.at_most(
            f"{role}_corner_error",
            float(np.linalg.norm(difference, axis=1).max()),
            ctx.manifest.limits.import_corner_error_m,
            "m",
            "computed_m",
        )
    return (
        f"{choices.fixed.volume_id} from {choices.fixed.source_format.upper()} and "
        f"{choices.moving.volume_id} from {choices.moving.source_format.upper()}, corners "
        f"within {rec.result.numbers['fixed_corner_error'].value * 1000:.1e} mm"
    )


# --------------------------------------------------------------------------------------
# Fiducials, registration and targets
# --------------------------------------------------------------------------------------


def _annotations(ctx: DemoContext, volume_id: str) -> dict[str, Any]:
    """The simulated clicks made in one volume. They are marked as simulated."""
    path = ctx.options.data_dir / _OBSERVATION / _volume_entry(ctx, volume_id)["annotations"]
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    ctx.input_sha256[f"annotations:{volume_id}"] = _sha256(path)
    return document


def refine_fiducials(ctx: DemoContext, rec: StepRecorder) -> str:
    """Refine every click in the image and pair it with the phantom's design."""
    settings = ctx.manifest.fiducials
    choices = ctx.manifest.volumes
    refined: dict[str, dict[str, Any]] = {}
    shifts: list[float] = []
    contrasts: list[float] = []
    for volume_id in (choices.fixed.volume_id, choices.moving.volume_id):
        refined[volume_id] = {}
        for click in _annotations(ctx, volume_id)["fiducials"]:
            found = ctx.api.post(
                ctx.project_path("/fiducials/localize"),
                {
                    "volume_id": volume_id,
                    "frame": click["frame"],
                    "position_m": click["position_m"],
                    "id": click["id"],
                    "label": click["label"],
                    "radius_m": settings.search_radius_m,
                },
            )["localization"]
            refined[volume_id][click["id"]] = found
            shifts.append(found["shift_m"])
            contrasts.append(found["contrast_to_noise"])
        ctx.refined_m[volume_id] = {
            name: np.array(found["point"]["position_m"], dtype=np.float64)
            for name, found in refined[volume_id].items()
        }
        rec.require(
            f"every fiducial of {volume_id} converged",
            all(found["converged"] for found in refined[volume_id].values()),
            f"{len(refined[volume_id])} fiducials",
        )
    fixed = refined[choices.fixed.volume_id]
    pairs = [
        {
            "id": name,
            "label": found["point"]["label"],
            "image_point": {
                "frame": found["point"]["frame"],
                "position_m": found["point"]["position_m"],
                "provenance": "simulated_annotation_refined",
                "source_volume_id": choices.fixed.volume_id,
            },
            "phantom_fiducial_id": name,
            "evaluation_only": name in settings.evaluation_only,
            "measurement": {
                "shift_m": found["shift_m"],
                "contrast_to_noise": found["contrast_to_noise"],
                "quality": found["quality"],
            },
        }
        for name, found in fixed.items()
    ]
    revision = ctx.api.get(ctx.project_path("/fiducials"))["collection_revision"]
    stored = ctx.api.put(
        ctx.project_path("/fiducials"), {"expected_revision": revision, "pairs": pairs}
    )["pairs"]
    held_out = sorted(pair["id"] for pair in stored if pair["evaluation_only"])
    rec.fact("held_out_pairs", held_out)
    rec.require(
        "the chosen pairs are held out",
        held_out == sorted(settings.evaluation_only),
        ", ".join(held_out),
    )
    rec.number("pairs", len(stored), "count", "exact")
    rec.number("localisations", len(shifts), "count", "exact")
    rec.number("largest_shift", max(shifts), "m", "computed_m")
    rec.number("lowest_contrast_to_noise", min(contrasts), "1")
    return f"{len(stored)} pairs, {len(held_out)} held out, clicks moved by up to {mm(max(shifts))}"


def register_points(ctx: DemoContext, rec: StepRecorder) -> str:
    """Register the reference image to the phantom and measure it at the held-out pairs."""
    body = ctx.manifest.point_registration.model_dump()
    job = ctx.api.post(ctx.project_path("/registrations/points"), body)
    ctx.api.wait_for_job(job, timeout_s=REGISTRATION_TIMEOUT_S)
    view = ctx.api.get(ctx.project_path(f"/registrations/points/{body['registration_id']}"))
    result, error = view["registration"], view["independent_error"]
    rec.fact("status", result["status"])
    rec.fact("inliers", sorted(result["inlier_ids"]))
    rec.fact("outliers", sorted(result["outlier_ids"]))
    rec.require("registration is usable", view["usable"], f"status {result['status']}")
    held_out = sorted(ctx.manifest.fiducials.evaluation_only)
    rec.require(
        "error was measured at the held-out pairs",
        error is not None and sorted(view["evaluation_pair_ids"]) == held_out,
        view["independent_error_absent_reason"] or ", ".join(view["evaluation_pair_ids"]),
    )
    rec.require(
        "held-out pairs took no part in the fit",
        not set(held_out) & {*result["inlier_ids"], *result["outlier_ids"]},
        ", ".join(held_out),
    )
    rec.number("fiducial_registration_error_rms", result["fre_rms_m"], "m", "computed_m")
    rec.number("held_out_error_rms", error["rms_m"], "m", "computed_m")
    rec.at_most(
        "held_out_error_max",
        error["max_m"],
        ctx.manifest.limits.held_out_fiducial_error_m,
        "m",
        "computed_m",
    )
    return (
        f"FRE {mm(result['fre_rms_m'])} RMS over {len(result['inlier_ids'])} pairs; "
        f"{error['count']} held-out points {mm(error['rms_m'])} RMS, {mm(error['max_m'])} max"
    )


def register_images(ctx: DemoContext, rec: StepRecorder) -> str:
    """Align the second image and check it at the fiducials found in both images."""
    choices = ctx.manifest.volumes
    body = {
        **ctx.manifest.image_registration.model_dump(),
        "moving_volume_id": choices.moving.volume_id,
    }
    job = ctx.api.post(ctx.project_path("/registrations/images"), body)
    ctx.api.wait_for_job(job, timeout_s=REGISTRATION_TIMEOUT_S)
    view = ctx.api.get(ctx.project_path(f"/registrations/images/{body['registration_id']}"))
    result = view["registration"]
    rec.fact("status", result["status"])
    rec.require("registration is usable", view["usable"], f"status {result['status']}")
    transform = np.array(view["T_image_reference_from_image_moving"]["matrix"], dtype=np.float64)
    fixed, moving = (
        ctx.refined_m[choices.fixed.volume_id],
        ctx.refined_m[choices.moving.volume_id],
    )
    names = sorted(set(fixed) & set(moving))
    errors = [
        float(np.linalg.norm(transform[:3, :3] @ moving[n] + transform[:3, 3] - fixed[n]))
        for n in names
    ]
    rms = float(np.sqrt(np.mean(np.square(errors))))
    rec.number("iterations", result["iterations"], "count")
    rec.number("final_metric", result["final_metric"], "1")
    rec.reference("stop_reason", result["stop_reason"])
    rec.number("fiducials_compared", len(names), "count", "exact")
    rec.at_most(
        "fiducial_error_rms", rms, ctx.manifest.limits.image_landmark_rms_m, "m", "computed_m"
    )
    rec.number("fiducial_error_max", max(errors), "m", "computed_m")
    if view["elapsed_s"] is not None:
        rec.number("elapsed", view["elapsed_s"], "s")
    return (
        f"status {result['status']}, {result['iterations']} iterations; {len(names)} fiducials "
        f"found in both images agree to {mm(rms)} RMS"
    )


def place_targets(ctx: DemoContext, rec: StepRecorder) -> str:
    """Store one target marked in the reference image and one marked in the second."""
    choices = ctx.manifest.volumes
    targets = ctx.manifest.targets
    design = {item["id"]: item for item in ctx.api.get("/phantom/design")["targets"]}
    for role, target, volume_id in (
        ("reference", targets.reference, choices.fixed.volume_id),
        ("moving", targets.moving, choices.moving.volume_id),
    ):
        marked = {item["id"]: item for item in _annotations(ctx, volume_id)["targets"]}
        if target.id not in marked or target.id not in design:
            raise CortexNavError(
                ErrorCode.NOT_FOUND,
                f"There is no target {target.id!r} in {volume_id} or in the phantom's design.",
                f"target:{target.id}",
                action="Correct the target id in the demonstration manifest.",
            )
        stored = ctx.api.post(
            ctx.project_path("/targets"),
            {
                "id": target.id,
                "label": target.label,
                "frame": marked[target.id]["frame"],
                "position_m": marked[target.id]["position_m"],
                "source_volume_id": volume_id,
                "role": "navigation",
            },
        )["target"]
        ctx.design_target_m[target.id] = np.array(design[target.id]["position_m"], dtype=np.float64)
        rec.fact(f"{role}_target", {"id": stored["id"], "frame": stored["frame"]})
    return (
        f"{targets.reference.id} in {choices.fixed.volume_id}, "
        f"{targets.moving.id} in {choices.moving.volume_id}"
    )
