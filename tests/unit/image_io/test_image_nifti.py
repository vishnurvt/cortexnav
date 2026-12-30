"""NIfTI import: geometry, the affine and unit policies, intensity scaling, and what is kept."""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io import (
    NIFTI_SETTING_DEFAULTS,
    import_volume,
    is_nifti_path,
    max_corner_distance_m,
    nifti_bytes,
    read_nifti,
    write_nifti,
)
from mri_robot_core.models import (
    AffineSelection,
    AnatomicalConvention,
    ImportPolicy,
    SpatialUnit,
    VolumeFormat,
)


def _mm(affine_m: np.ndarray) -> np.ndarray:
    scaled = affine_m.copy()
    scaled[:3] *= 1000.0
    return scaled


def _decision(imported: Any, topic: str) -> Any:
    (decision,) = [item for item in imported.import_decisions if item.topic == topic]
    return decision


def _landmark_error_m(imported: Any, volume: Any, locate: Any) -> float:
    errors = np.linalg.norm(locate(imported, volume) - volume.landmark_positions_m(), axis=1)
    return float(errors.max())


# --------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------


def test_oblique_anisotropic_volume_imports_at_its_analytic_position(
    tmp_path: Path, landmark_volume: Any, located_landmarks_m: Any
) -> None:
    path = tmp_path / "volume.nii.gz"
    write_nifti(path, landmark_volume.data_ijk, landmark_volume.affine_ras_m_from_voxel)
    imported = read_nifti(path)
    assert imported.shape_ijk == (12, 17, 9)
    assert imported.dtype == "int16"
    assert imported.source_format is VolumeFormat.NIFTI
    assert imported.original_convention is AnatomicalConvention.RAS
    assert imported.original_units is SpatialUnit.MILLIMETRE
    assert np.array_equal(imported.data_ijk, landmark_volume.data_ijk)
    assert _landmark_error_m(imported, landmark_volume, located_landmarks_m) < 1e-6
    # Unequal spacings stay on their own axes.
    assert imported.spacing_m == pytest.approx((0.0011, 0.0019, 0.0027), abs=1e-8)
    # The grid is oblique: no axis is aligned with an anatomical axis.
    directions = imported.affine_ras_m_from_voxel[:3, :3] / np.array(imported.spacing_m)
    assert np.abs(directions).max() < 0.99


def test_original_and_canonical_geometry_are_both_returned(
    tmp_path: Path, landmark_volume: Any
) -> None:
    path = tmp_path / "volume.nii"
    write_nifti(path, landmark_volume.data_ijk, landmark_volume.affine_ras_m_from_voxel)
    imported = read_nifti(path)
    original = imported.original_affine_from_voxel
    canonical = imported.affine_ras_m_from_voxel
    assert np.allclose(original[:3], canonical[:3] * 1000.0, atol=1e-9)
    assert np.array_equal(original[3], [0.0, 0.0, 0.0, 1.0])
    assert np.array_equal(canonical[3], [0.0, 0.0, 0.0, 1.0])
    assert not original.flags.writeable
    assert not canonical.flags.writeable
    assert not imported.data_ijk.flags.writeable


def test_header_facts_are_kept_as_metadata(tmp_path: Path, landmark_volume: Any) -> None:
    path = tmp_path / "volume.nii"
    write_nifti(
        path, landmark_volume.data_ijk, landmark_volume.affine_ras_m_from_voxel, form_code="aligned"
    )
    metadata = read_nifti(path).metadata
    assert metadata["format"] == "NIfTI-1"
    assert metadata["qform_code"] == 2
    assert metadata["sform_code"] == 2
    assert metadata["affine_used"] == "sform"
    assert metadata["declared_spatial_unit"] == "mm"
    assert metadata["stored_dtype"] == "int16"
    assert metadata["stored_shape"] == [12, 17, 9]
    assert metadata["intensity_scaling_applied"] is False
    assert metadata["pixdim_file_units"] == pytest.approx([1.1, 1.9, 2.7], abs=1e-5)
    stored_sform = np.array(metadata["sform_from_voxel_file_units"])
    assert np.allclose(stored_sform, _mm(landmark_volume.affine_ras_m_from_voxel), atol=1e-4)
    assert metadata["qform_sform_max_difference_m"] < 1e-7


def test_nifti2_files_are_read_the_same_way(
    tmp_path: Path, landmark_volume: Any, located_landmarks_m: Any
) -> None:
    affine_mm = _mm(landmark_volume.affine_ras_m_from_voxel)
    image = nib.Nifti2Image(landmark_volume.data_ijk, affine_mm)
    image.header.set_xyzt_units(xyz="mm")
    image.header.set_sform(affine_mm, code=1)
    image.header.set_qform(affine_mm, code=1)
    path = tmp_path / "second_format.nii"
    image.to_filename(str(path))
    imported = read_nifti(path)
    assert imported.metadata["format"] == "NIfTI-2"
    assert np.array_equal(imported.data_ijk, landmark_volume.data_ijk)
    # NIfTI-2 stores its affines in double precision.
    assert _landmark_error_m(imported, landmark_volume, located_landmarks_m) < 1e-12


def test_left_handed_index_space_is_kept_as_stored(
    tmp_path: Path, make_landmark_volume: Any, located_landmarks_m: Any
) -> None:
    volume = make_landmark_volume(base=np.diag([1.0, 1.0, -1.0]))
    path = tmp_path / "left_handed.nii.gz"
    write_nifti(path, volume.data_ijk, volume.affine_ras_m_from_voxel)
    imported = read_nifti(path)
    assert np.linalg.det(imported.affine_ras_m_from_voxel[:3, :3]) < 0
    assert np.array_equal(imported.data_ijk, volume.data_ijk)
    assert _landmark_error_m(imported, volume, located_landmarks_m) < 1e-6
    assert _decision(imported, "index_order").choice == "file order"


def test_compressed_and_plain_files_have_the_same_content_hash(
    tmp_path: Path, landmark_volume: Any
) -> None:
    affine = landmark_volume.affine_ras_m_from_voxel
    write_nifti(tmp_path / "a.nii", landmark_volume.data_ijk, affine)
    write_nifti(tmp_path / "a.nii.gz", landmark_volume.data_ijk, affine)
    plain, packed = read_nifti(tmp_path / "a.nii"), read_nifti(tmp_path / "a.nii.gz")
    assert plain.content_hash == packed.content_hash
    assert (tmp_path / "a.nii").read_bytes() == nifti_bytes(landmark_volume.data_ijk, affine)
    assert (
        gzip.decompress((tmp_path / "a.nii.gz").read_bytes()) == (tmp_path / "a.nii").read_bytes()
    )


def test_written_files_are_byte_identical_for_equal_input(
    tmp_path: Path, landmark_volume: Any
) -> None:
    affine = landmark_volume.affine_ras_m_from_voxel
    write_nifti(tmp_path / "first.nii.gz", landmark_volume.data_ijk, affine)
    write_nifti(tmp_path / "second.nii.gz", np.asfortranarray(landmark_volume.data_ijk), affine)
    assert (tmp_path / "first.nii.gz").read_bytes() == (tmp_path / "second.nii.gz").read_bytes()


@pytest.mark.parametrize(
    "dtype", ["uint8", "int8", "uint16", "int16", "int32", "uint32", "int64", "float32", "float64"]
)
def test_stored_voxel_type_is_kept_without_scaling(
    tmp_path: Path, landmark_volume: Any, dtype: str
) -> None:
    data = (landmark_volume.data_ijk % 100).astype(dtype)
    path = tmp_path / f"{dtype}.nii"
    write_nifti(path, data, landmark_volume.affine_ras_m_from_voxel)
    imported = read_nifti(path)
    assert imported.dtype == dtype
    assert np.array_equal(imported.data_ijk, data)
    assert _decision(imported, "intensity_scaling").choice == "none"


def test_trailing_singleton_axes_are_dropped_and_recorded(
    tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any
) -> None:
    affine_mm = _mm(landmark_volume.affine_ras_m_from_voxel)
    path = write_raw_nifti(
        tmp_path / "single.nii",
        landmark_volume.data_ijk[..., np.newaxis],
        sform=affine_mm,
        qform=affine_mm,
    )
    imported = read_nifti(path)
    assert imported.shape_ijk == landmark_volume.shape_ijk
    assert np.array_equal(imported.data_ijk, landmark_volume.data_ijk)
    assert "(12, 17, 9, 1)" in _decision(imported, "dimensions").reason
    assert imported.metadata["stored_shape"] == [12, 17, 9, 1]


# --------------------------------------------------------------------------------------
# Intensity scaling
# --------------------------------------------------------------------------------------


def test_scaling_slope_and_intercept_are_applied(
    tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any
) -> None:
    affine_mm = _mm(landmark_volume.affine_ras_m_from_voxel)
    path = write_raw_nifti(
        tmp_path / "scaled.nii",
        landmark_volume.data_ijk,
        sform=affine_mm,
        qform=affine_mm,
        slope=2.5,
        intercept=-100.0,
    )
    imported = read_nifti(path)
    assert imported.dtype == "float64"
    expected = landmark_volume.data_ijk.astype(np.float64) * 2.5 - 100.0
    assert np.array_equal(imported.data_ijk, expected)
    decision = _decision(imported, "intensity_scaling")
    assert decision.choice == "applied"
    assert "2.5" in decision.reason
    assert imported.metadata["scl_slope"] == 2.5
    assert imported.metadata["scl_inter"] == -100.0
    assert imported.metadata["stored_dtype"] == "int16"
    assert imported.metadata["intensity_scaling_applied"] is True


def test_scaled_and_unscaled_files_of_the_same_values_differ_only_in_type(
    tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any
) -> None:
    affine_mm = _mm(landmark_volume.affine_ras_m_from_voxel)
    scaled = write_raw_nifti(
        tmp_path / "scaled.nii", landmark_volume.data_ijk, sform=affine_mm, slope=2.0, intercept=0.0
    )
    plain = write_raw_nifti(
        tmp_path / "plain.nii", (landmark_volume.data_ijk * 2).astype(np.float64), sform=affine_mm
    )
    assert read_nifti(scaled).content_hash == read_nifti(plain).content_hash


# --------------------------------------------------------------------------------------
# Affine policy
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("which", ["sform", "qform"])
def test_the_only_valid_affine_is_used(
    tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any, located_landmarks_m: Any, which: str
) -> None:
    affine_mm = _mm(landmark_volume.affine_ras_m_from_voxel)
    path = write_raw_nifti(tmp_path / "one.nii", landmark_volume.data_ijk, **{which: affine_mm})
    imported = read_nifti(path)
    decision = _decision(imported, "affine")
    assert decision.choice == which
    assert decision.automatic is True
    assert "Only the" in decision.reason
    assert imported.metadata["affine_used"] == which
    assert _landmark_error_m(imported, landmark_volume, located_landmarks_m) < 1e-6


def test_agreeing_affines_use_the_sform(
    tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any
) -> None:
    affine_mm = _mm(landmark_volume.affine_ras_m_from_voxel)
    path = write_raw_nifti(
        tmp_path / "both.nii", landmark_volume.data_ijk, sform=affine_mm, qform=affine_mm
    )
    imported = read_nifti(path)
    decision = _decision(imported, "affine")
    assert (decision.choice, decision.automatic) == ("sform", True)
    assert "agree" in decision.reason


@pytest.mark.failure_scenario
def test_disagreeing_qform_and_sform_are_ambiguous(
    tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any
) -> None:
    sform = _mm(landmark_volume.affine_ras_m_from_voxel)
    qform = sform.copy()
    qform[:3, 3] += [3.0, 0.0, -4.0]
    path = write_raw_nifti(
        tmp_path / "ambiguous.nii", landmark_volume.data_ijk, sform=sform, qform=qform
    )
    with pytest.raises(CortexNavError) as caught:
        read_nifti(path)
    error = caught.value
    assert error.code is ErrorCode.AMBIGUOUS_AFFINE
    assert error.recoverable is True
    assert error.details["max_difference_m"] == pytest.approx(0.005, abs=1e-6)
    assert error.details["tolerance_m"] == NIFTI_SETTING_DEFAULTS["affine_agreement_tolerance_m"]
    assert "5 mm" in error.message
    assert error.affected == "nifti_file"


@pytest.mark.parametrize("selection", [AffineSelection.SFORM, AffineSelection.QFORM])
def test_an_explicit_affine_selection_resolves_the_ambiguity_and_is_recorded(
    tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any, selection: AffineSelection
) -> None:
    sform = _mm(landmark_volume.affine_ras_m_from_voxel)
    qform = sform.copy()
    qform[:3, 3] += [3.0, 0.0, -4.0]
    path = write_raw_nifti(
        tmp_path / "ambiguous.nii", landmark_volume.data_ijk, sform=sform, qform=qform
    )
    imported = read_nifti(path, ImportPolicy(affine_selection=selection))
    chosen = sform if selection is AffineSelection.SFORM else qform
    chosen_m = chosen.copy()
    chosen_m[:3] /= 1000.0
    assert (
        max_corner_distance_m(imported.affine_ras_m_from_voxel, chosen_m, imported.shape_ijk) < 1e-6
    )
    decision = _decision(imported, "affine")
    assert decision.choice == selection.value
    assert decision.automatic is False
    assert "differ by up to 5 mm" in decision.reason
    assert imported.import_policy.affine_selection is selection
    assert imported.metadata["affine_used"] == selection.value
    assert imported.metadata["qform_sform_max_difference_m"] == pytest.approx(0.005, abs=1e-6)


def test_a_looser_agreement_tolerance_is_an_explicit_persisted_setting(
    tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any
) -> None:
    sform = _mm(landmark_volume.affine_ras_m_from_voxel)
    qform = sform.copy()
    qform[:3, 3] += [0.05, 0.0, 0.0]
    path = write_raw_nifti(
        tmp_path / "close.nii", landmark_volume.data_ijk, sform=sform, qform=qform
    )
    with pytest.raises(CortexNavError) as caught:
        read_nifti(path)
    assert caught.value.code is ErrorCode.AMBIGUOUS_AFFINE
    imported = read_nifti(path, ImportPolicy(settings={"affine_agreement_tolerance_m": 1e-4}))
    assert imported.import_policy.settings["affine_agreement_tolerance_m"] == 1e-4
    assert set(imported.import_policy.settings) == set(NIFTI_SETTING_DEFAULTS)


@pytest.mark.failure_scenario
def test_selecting_an_affine_the_file_does_not_have_is_an_input_error(
    tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any
) -> None:
    sform = _mm(landmark_volume.affine_ras_m_from_voxel)
    path = write_raw_nifti(tmp_path / "sform_only.nii", landmark_volume.data_ijk, sform=sform)
    with pytest.raises(CortexNavError) as caught:
        read_nifti(path, ImportPolicy(affine_selection=AffineSelection.QFORM))
    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert caught.value.affected.endswith("affine_selection")


@pytest.mark.failure_scenario
def test_a_file_without_any_affine_is_refused_and_orientation_is_not_guessed(
    tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any
) -> None:
    path = write_raw_nifti(tmp_path / "bare.nii", landmark_volume.data_ijk)
    with pytest.raises(CortexNavError) as caught:
        read_nifti(path)
    error = caught.value
    assert error.code is ErrorCode.UNSUPPORTED_IMAGE
    assert "never guessed" in error.message
    assert error.details == {"qform_code": 0, "sform_code": 0}


# --------------------------------------------------------------------------------------
# Units
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("units", "per_metre", "expected"),
    [
        ("meter", 1.0, SpatialUnit.METRE),
        ("mm", 1e3, SpatialUnit.MILLIMETRE),
        ("micron", 1e6, SpatialUnit.MICROMETRE),
    ],
)
def test_declared_units_are_converted_to_metres(
    tmp_path: Path,
    landmark_volume: Any,
    write_raw_nifti: Any,
    located_landmarks_m: Any,
    units: str,
    per_metre: float,
    expected: SpatialUnit,
) -> None:
    affine = landmark_volume.affine_ras_m_from_voxel.copy()
    affine[:3] *= per_metre
    path = write_raw_nifti(
        tmp_path / "units.nii", landmark_volume.data_ijk, sform=affine, units=units
    )
    imported = read_nifti(path)
    assert imported.original_units is expected
    assert np.allclose(
        imported.original_affine_from_voxel, affine, rtol=1e-6, atol=1e-6 * per_metre
    )
    # float32 header values limit the agreement to about 1e-8 of the largest coordinate.
    assert _landmark_error_m(imported, landmark_volume, located_landmarks_m) < 1e-6
    assert _decision(imported, "units").automatic is True


@pytest.mark.failure_scenario
def test_unknown_spatial_units_are_detected(
    tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any
) -> None:
    affine_mm = _mm(landmark_volume.affine_ras_m_from_voxel)
    path = write_raw_nifti(
        tmp_path / "unitless.nii", landmark_volume.data_ijk, sform=affine_mm, units="unknown"
    )
    with pytest.raises(CortexNavError) as caught:
        read_nifti(path)
    error = caught.value
    assert error.code is ErrorCode.UNKNOWN_SPATIAL_UNITS
    assert error.recoverable is True
    assert error.details == {"declared": "unknown"}


def test_a_unit_override_imports_a_unitless_file_and_is_persisted(
    tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any, located_landmarks_m: Any
) -> None:
    affine_mm = _mm(landmark_volume.affine_ras_m_from_voxel)
    path = write_raw_nifti(
        tmp_path / "unitless.nii", landmark_volume.data_ijk, sform=affine_mm, units="unknown"
    )
    imported = read_nifti(path, ImportPolicy(unit_override=SpatialUnit.MILLIMETRE))
    assert _landmark_error_m(imported, landmark_volume, located_landmarks_m) < 1e-6
    assert imported.original_units is SpatialUnit.UNKNOWN
    assert imported.import_policy.unit_override is SpatialUnit.MILLIMETRE
    decision = _decision(imported, "units")
    assert (decision.choice, decision.automatic) == ("mm", False)
    assert "'unknown'" in decision.reason


@pytest.mark.failure_scenario
@pytest.mark.parametrize(
    ("units", "scale", "why"),
    [
        ("meter", 1e3, "millimetre numbers declared as metres"),
        ("mm", 1.0, "metre numbers declared as millimetres"),
        ("micron", 1e3, "millimetre numbers declared as micrometres"),
    ],
)
def test_a_factor_1000_unit_error_is_detected(
    tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any, units: str, scale: float, why: str
) -> None:
    affine = landmark_volume.affine_ras_m_from_voxel.copy()
    affine[:3] *= scale
    path = write_raw_nifti(
        tmp_path / "wrong_unit.nii", landmark_volume.data_ijk, sform=affine, units=units
    )
    with pytest.raises(CortexNavError) as caught:
        read_nifti(path)
    error = caught.value
    assert error.code is ErrorCode.UNIT_MISMATCH, why
    assert "factor of 1000" in error.message
    assert "unit override" in error.action
    spacing = error.details["spacing_m"]
    assert (
        min(spacing) < error.details["min_spacing_m"]
        or max(spacing) > error.details["max_spacing_m"]
    )


def test_a_unit_override_corrects_a_factor_1000_error(
    tmp_path: Path, landmark_volume: Any, write_raw_nifti: Any, located_landmarks_m: Any
) -> None:
    affine_mm = _mm(landmark_volume.affine_ras_m_from_voxel)
    path = write_raw_nifti(
        tmp_path / "wrong_unit.nii", landmark_volume.data_ijk, sform=affine_mm, units="meter"
    )
    imported = read_nifti(path, ImportPolicy(unit_override=SpatialUnit.MILLIMETRE))
    assert _landmark_error_m(imported, landmark_volume, located_landmarks_m) < 1e-6
    assert imported.original_units is SpatialUnit.METRE
    assert _decision(imported, "units").automatic is False


def test_an_uncorrected_factor_1000_error_would_move_landmarks_by_metres(
    landmark_volume: Any,
) -> None:
    """The size of the mistake the unit guard exists for, computed on the fixture."""
    positions = landmark_volume.landmark_positions_m()
    assert np.linalg.norm(positions * 1000.0 - positions, axis=1).min() > 50.0


@pytest.mark.failure_scenario
def test_a_left_right_flipped_file_fails_the_landmark_check(
    tmp_path: Path, landmark_volume: Any, located_landmarks_m: Any
) -> None:
    """A file whose x axis has the wrong sign imports without complaint, because nothing in
    it says so. The landmark comparison is what catches it."""
    flipped = landmark_volume.affine_ras_m_from_voxel.copy()
    flipped[0, :] *= -1.0
    path = tmp_path / "flipped.nii.gz"
    write_nifti(path, landmark_volume.data_ijk, flipped)
    imported = read_nifti(path)
    located = located_landmarks_m(imported, landmark_volume)
    expected = landmark_volume.landmark_positions_m()
    errors = np.linalg.norm(located - expected, axis=1)
    assert errors.min() > 0.03  # every landmark is tens of millimetres from where it belongs
    assert np.allclose(errors, 2.0 * np.abs(expected[:, 0]), atol=1e-6)
    mirrored = expected * np.array([-1.0, 1.0, 1.0])
    assert np.linalg.norm(located - mirrored, axis=1).max() < 1e-6


# --------------------------------------------------------------------------------------
# Settings and dispatch
# --------------------------------------------------------------------------------------


def test_every_default_setting_is_recorded_with_the_import(
    tmp_path: Path, landmark_volume: Any
) -> None:
    path = tmp_path / "volume.nii.gz"
    write_nifti(path, landmark_volume.data_ijk, landmark_volume.affine_ras_m_from_voxel)
    imported = read_nifti(path)
    assert imported.import_policy.settings == dict(NIFTI_SETTING_DEFAULTS)
    assert imported.import_policy.affine_selection is AffineSelection.AUTOMATIC
    assert imported.import_policy.unit_override is None


@pytest.mark.failure_scenario
@pytest.mark.parametrize(
    "settings",
    [{"affine_tolerance": 1e-5}, {"shear_tolerance": -1.0}, {"max_spacing_m": "large"}],
    ids=["unknown-key", "negative", "text"],
)
def test_bad_settings_are_rejected(
    tmp_path: Path, landmark_volume: Any, settings: dict[str, Any]
) -> None:
    path = tmp_path / "volume.nii.gz"
    write_nifti(path, landmark_volume.data_ijk, landmark_volume.affine_ras_m_from_voxel)
    with pytest.raises(CortexNavError) as caught:
        read_nifti(path, ImportPolicy(settings=settings))
    assert caught.value.code is ErrorCode.INVALID_INPUT


def test_import_volume_reads_a_nifti_file_by_its_name(tmp_path: Path, landmark_volume: Any) -> None:
    path = tmp_path / "Volume.NII.GZ"
    write_nifti(path, landmark_volume.data_ijk, landmark_volume.affine_ras_m_from_voxel)
    assert is_nifti_path(path)
    assert import_volume(path).content_hash == read_nifti(path).content_hash
    with pytest.raises(CortexNavError) as caught:
        import_volume(path, series_key="0123456789abcdef")
    assert caught.value.code is ErrorCode.INVALID_INPUT


@pytest.mark.failure_scenario
def test_import_volume_refuses_missing_paths_and_other_files(tmp_path: Path) -> None:
    with pytest.raises(CortexNavError) as caught:
        import_volume(tmp_path / "absent.nii")
    assert caught.value.code is ErrorCode.NOT_FOUND
    other = tmp_path / "image.nrrd"
    other.write_bytes(b"NRRD0004\n")
    with pytest.raises(CortexNavError) as caught:
        import_volume(other)
    assert caught.value.code is ErrorCode.UNSUPPORTED_IMAGE


def test_writer_refuses_other_file_names(tmp_path: Path, landmark_volume: Any) -> None:
    with pytest.raises(CortexNavError) as caught:
        write_nifti(tmp_path / "volume.img", landmark_volume.data_ijk, np.eye(4) * 0.001)
    assert caught.value.code is ErrorCode.INVALID_INPUT


def test_written_header_declares_millimetres_and_both_forms(
    tmp_path: Path, landmark_volume: Any
) -> None:
    path = tmp_path / "volume.nii"
    write_nifti(path, landmark_volume.data_ijk, landmark_volume.affine_ras_m_from_voxel)
    header = nib.load(str(path)).header
    assert header.get_xyzt_units()[0] == "mm"
    assert int(header["qform_code"]) == 1
    assert int(header["sform_code"]) == 1
    assert np.allclose(header.get_sform(), _mm(landmark_volume.affine_ras_m_from_voxel), atol=1e-4)
    assert np.allclose(header.get_qform(), header.get_sform(), atol=1e-4)
