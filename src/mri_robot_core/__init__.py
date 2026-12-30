"""CortexNav headless core: models, coordinates, image I/O, registration, geometry, persistence."""

from mri_robot_core.errors import ERROR_SPECS, CortexNavError, ErrorCode, ErrorSpec, error_spec
from mri_robot_core.frames import (
    ChainLink,
    CycleReport,
    FrameGraph,
    ResolvedTransform,
    StandardChain,
    build_standard_chain,
    standard_chain_frames,
)
from mri_robot_core.models import (
    FRAME_BASE_LINK,
    FRAME_CAMERA,
    FRAME_IMAGE_REFERENCE,
    FRAME_MARKER_BOARD,
    FRAME_PHANTOM,
    FRAME_POINTER_TIP,
    FRAME_TOOL0,
    Point,
    Transform,
    TransformKind,
    TransformLifetime,
    image_moving_frame,
    voxel_frame,
)

__version__ = "0.1.0"

__all__ = [
    "ERROR_SPECS",
    "FRAME_BASE_LINK",
    "FRAME_CAMERA",
    "FRAME_IMAGE_REFERENCE",
    "FRAME_MARKER_BOARD",
    "FRAME_PHANTOM",
    "FRAME_POINTER_TIP",
    "FRAME_TOOL0",
    "ChainLink",
    "CortexNavError",
    "CycleReport",
    "ErrorCode",
    "ErrorSpec",
    "FrameGraph",
    "Point",
    "ResolvedTransform",
    "StandardChain",
    "Transform",
    "TransformKind",
    "TransformLifetime",
    "__version__",
    "build_standard_chain",
    "error_spec",
    "image_moving_frame",
    "standard_chain_frames",
    "voxel_frame",
]
