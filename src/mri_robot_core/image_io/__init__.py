"""Image import: NIfTI volumes and classic DICOM MR series in one canonical form.

Every import returns an :class:`ImportedVolume`: the voxel array in core order
(``data_ijk[i, j, k]``), the voxel affine to RAS metres, the original geometry with its
convention and unit, the decisions taken, technical source metadata and a content hash.
The supported subsets and the policies are stated in :mod:`.nifti` and :mod:`.dicom`, and in
``docs/data-provenance.md``.

SimpleITK images are reached only through the explicit adapters in :mod:`.sitk_adapter`.
"""

from mri_robot_core.image_io.canonical import (
    DEFAULT_MAX_SPACING_M,
    DEFAULT_MIN_SPACING_M,
    DEFAULT_SHEAR_TOLERANCE,
)
from mri_robot_core.image_io.dicom import (
    DICOM_SETTING_DEFAULTS,
    SERIES_KEY_SETTING,
    SUPPORTED_TRANSFER_SYNTAXES,
    DicomSeriesInfo,
    list_dicom_series,
    read_dicom_series,
    series_key_for_uid,
)
from mri_robot_core.image_io.dicom_writer import (
    SYNTHETIC_PATIENT_ID,
    SYNTHETIC_PATIENT_NAME,
    SyntheticSeries,
    write_synthetic_mr_series,
)
from mri_robot_core.image_io.importer import import_volume
from mri_robot_core.image_io.nifti import (
    NIFTI_SETTING_DEFAULTS,
    is_nifti_path,
    nifti_bytes,
    read_nifti,
    write_nifti,
)
from mri_robot_core.image_io.sitk_adapter import (
    array_from_sitk_image,
    sitk_image_from_array,
    to_sitk_image,
)
from mri_robot_core.image_io.volume import (
    SUPPORTED_DTYPES,
    ImportedVolume,
    VolumeData,
    canonical_voxels,
    content_hash,
    load_data_ijk,
    max_corner_distance_m,
    save_data_ijk,
)

__all__ = [
    "DEFAULT_MAX_SPACING_M",
    "DEFAULT_MIN_SPACING_M",
    "DEFAULT_SHEAR_TOLERANCE",
    "DICOM_SETTING_DEFAULTS",
    "NIFTI_SETTING_DEFAULTS",
    "SERIES_KEY_SETTING",
    "SUPPORTED_DTYPES",
    "SUPPORTED_TRANSFER_SYNTAXES",
    "SYNTHETIC_PATIENT_ID",
    "SYNTHETIC_PATIENT_NAME",
    "DicomSeriesInfo",
    "ImportedVolume",
    "SyntheticSeries",
    "VolumeData",
    "array_from_sitk_image",
    "canonical_voxels",
    "content_hash",
    "import_volume",
    "is_nifti_path",
    "list_dicom_series",
    "load_data_ijk",
    "max_corner_distance_m",
    "nifti_bytes",
    "read_dicom_series",
    "read_nifti",
    "save_data_ijk",
    "series_key_for_uid",
    "sitk_image_from_array",
    "to_sitk_image",
    "write_nifti",
    "write_synthetic_mr_series",
]
