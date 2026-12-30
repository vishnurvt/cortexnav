"""Registration: fiducial (point) registration and rigid image-to-image registration.

Point registration (``points``, ``rigid``, ``uncertainty``, ``coverage``, ``evaluation``,
``localizer``) estimates ``T_phantom_from_image`` from paired fiducials with a weighted
rigid least-squares fit, optionally inside a RANSAC consensus search, and reports residuals,
conditioning, suspected unit, mirror and identity errors, and a bootstrap dispersion of
target positions. Target registration error is measured only at independent points.

Image registration (``images``, ``sitk_adapter``, ``overlays``, ``field_of_view``) rigidly
aligns a moving volume to the fixed reference with SimpleITK and returns both transform
directions under explicit names, the moving image resampled on the fixed grid, the optimiser
trace and inspection overlays. A result is ``valid`` only when no declared check fired,
including the check that neither field of view cuts the object.

Everything is in metres and radians, in RAS image frames, with ``T_parent_from_child``
transforms. Millimetres and LPS appear only inside ``sitk_adapter``. The methods, every
threshold and the measured capture range are described in ``docs/registration.md``.
"""

from mri_robot_core.registration.coverage import BootstrapCoverage, measure_bootstrap_coverage
from mri_robot_core.registration.evaluation import (
    INDEPENDENCE_DISTANCE_M,
    LandmarkErrorSummary,
    TargetRegistrationError,
    evaluate_landmark_error,
    evaluate_target_registration_error,
)
from mri_robot_core.registration.field_of_view import (
    FIELD_OF_VIEW_FACES,
    FOREGROUND_RULE,
    FieldOfViewReport,
    foreground_mask,
    measure_field_of_view,
)
from mri_robot_core.registration.images import (
    METRIC_MATTES,
    OPTIMIZER_REGULAR_STEP,
    QUALITY_FLAGS,
    ImageFitSettings,
    ImageRegistrationOutcome,
    ImageRegistrationProgress,
    default_image_registration_parameters,
    register_images_rigid,
    resample_moving_to_fixed_grid,
)
from mri_robot_core.registration.localizer import (
    DEFAULT_LOCALIZER_RADIUS_M,
    FiducialLocalization,
    localize_fiducial,
)
from mri_robot_core.registration.overlays import (
    InspectionOverlays,
    build_inspection_overlays,
    checkerboard,
)
from mri_robot_core.registration.pairing import build_fiducial_pairs
from mri_robot_core.registration.points import (
    DEFAULT_MAX_FRE_M,
    DEFAULT_MIN_PAIRS,
    DEFAULT_MIN_POINT_SEPARATION_M,
    DEFAULT_RANSAC_ITERATIONS,
    DEFAULT_RANSAC_THRESHOLD_M,
    PointFitSettings,
    PointRegistrationOutcome,
    default_point_registration_parameters,
    register_points,
)
from mri_robot_core.registration.rigid import (
    GeometryCriteria,
    PointSetConditioning,
    RigidFit,
    fit_rigid_weighted,
    pair_weights,
    point_set_conditioning,
)
from mri_robot_core.registration.sitk_adapter import (
    GridImage,
    grid_image_from_sitk,
    itk_transform_text,
    rigid_ras_m_from_itk_transform_text,
    rigid_ras_m_from_sitk_transform,
    sitk_image_from_grid,
    sitk_transform_from_rigid_ras_m,
)
from mri_robot_core.registration.uncertainty import BOOTSTRAP_METHOD, bootstrap_target_dispersion

__all__ = [
    "BOOTSTRAP_METHOD",
    "DEFAULT_LOCALIZER_RADIUS_M",
    "DEFAULT_MAX_FRE_M",
    "DEFAULT_MIN_PAIRS",
    "DEFAULT_MIN_POINT_SEPARATION_M",
    "DEFAULT_RANSAC_ITERATIONS",
    "DEFAULT_RANSAC_THRESHOLD_M",
    "FIELD_OF_VIEW_FACES",
    "FOREGROUND_RULE",
    "INDEPENDENCE_DISTANCE_M",
    "METRIC_MATTES",
    "OPTIMIZER_REGULAR_STEP",
    "QUALITY_FLAGS",
    "BootstrapCoverage",
    "FiducialLocalization",
    "FieldOfViewReport",
    "GeometryCriteria",
    "GridImage",
    "ImageFitSettings",
    "ImageRegistrationOutcome",
    "ImageRegistrationProgress",
    "InspectionOverlays",
    "LandmarkErrorSummary",
    "PointFitSettings",
    "PointRegistrationOutcome",
    "PointSetConditioning",
    "RigidFit",
    "TargetRegistrationError",
    "bootstrap_target_dispersion",
    "build_fiducial_pairs",
    "build_inspection_overlays",
    "checkerboard",
    "default_image_registration_parameters",
    "default_point_registration_parameters",
    "evaluate_landmark_error",
    "evaluate_target_registration_error",
    "fit_rigid_weighted",
    "foreground_mask",
    "grid_image_from_sitk",
    "itk_transform_text",
    "localize_fiducial",
    "measure_bootstrap_coverage",
    "measure_field_of_view",
    "pair_weights",
    "point_set_conditioning",
    "register_images_rigid",
    "register_points",
    "resample_moving_to_fixed_grid",
    "rigid_ras_m_from_itk_transform_text",
    "rigid_ras_m_from_sitk_transform",
    "sitk_image_from_grid",
    "sitk_transform_from_rigid_ras_m",
]
