"""One entry point for importing a volume from a path, whatever its supported format."""

from __future__ import annotations

from pathlib import Path

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io.dicom import read_dicom_series
from mri_robot_core.image_io.nifti import is_nifti_path, read_nifti
from mri_robot_core.image_io.volume import ImportedVolume
from mri_robot_core.models import ImportPolicy

__all__ = ["import_volume"]


def import_volume(
    path: str | Path,
    policy: ImportPolicy | None = None,
    *,
    series_key: str | None = None,
) -> ImportedVolume:
    """Import a volume from ``path`` and return it in canonical form.

    * A folder is read as a DICOM series with
      :func:`~mri_robot_core.image_io.dicom.read_dicom_series`; ``series_key`` selects the
      series when the folder holds more than one.
    * A file whose name ends in ``.nii`` or ``.nii.gz`` is read with
      :func:`~mri_robot_core.image_io.nifti.read_nifti`.

    The format is decided by what the path is, never by inspecting or guessing content.

    Raises ``CortexNavError``: ``NOT_FOUND`` when the path does not exist,
    ``UNSUPPORTED_IMAGE`` for any other kind of file, ``INVALID_INPUT`` when a series key is
    given for a NIfTI file, and whatever the format's importer raises.
    """
    source = Path(path)
    if source.is_dir():
        return read_dicom_series(source, policy, series_key=series_key)
    if not source.exists():
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            "The path to import does not exist.",
            "import_path",
            action="Check the path of the image file or DICOM folder.",
        )
    if is_nifti_path(source):
        if series_key is not None:
            raise CortexNavError(
                ErrorCode.INVALID_INPUT,
                "A series key selects a DICOM series; it does not apply to a NIfTI file.",
                "series_key",
            )
        return read_nifti(source, policy)
    raise CortexNavError(
        ErrorCode.UNSUPPORTED_IMAGE,
        "The file is neither a NIfTI image (.nii, .nii.gz) nor a folder holding a DICOM "
        "series. Those are the two supported inputs.",
        "import_path",
        action="Pass a .nii or .nii.gz file, or the folder that contains a classic MR series.",
    )
