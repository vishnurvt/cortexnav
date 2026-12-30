"""Canonical voxel arrays, the content hash, and the volume record paired with its voxels."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io import (
    ImportedVolume,
    VolumeData,
    canonical_voxels,
    content_hash,
    load_data_ijk,
    max_corner_distance_m,
    read_nifti,
    save_data_ijk,
    write_nifti,
)
from mri_robot_core.models import (
    FRAME_IMAGE_REFERENCE,
    ArtifactRef,
    DataOrigin,
    SpatialUnit,
    VolumeFormat,
)


def _imported(tmp_path: Path, volume: Any) -> ImportedVolume:
    path = tmp_path / "volume.nii.gz"
    write_nifti(path, volume.data_ijk, volume.affine_ras_m_from_voxel)
    return read_nifti(path)


def _artifact(sha256: str) -> ArtifactRef:
    return ArtifactRef(
        id="art-volume",
        sha256=sha256,
        relative_path="artifacts/volume.npy",
        size_bytes=1,
        media_type="application/x-npy",
        created_utc="2026-01-02T03:04:05Z",
    )


def test_content_hash_follows_its_written_definition() -> None:
    data = np.arange(24, dtype=np.int16).reshape(2, 3, 4) - 7
    expected = hashlib.sha256(
        b"cortexnav.volume.v1|int16|2,3,4\n" + data.astype("<i2").tobytes(order="C")
    ).hexdigest()
    assert content_hash(data) == expected


def test_content_hash_ignores_memory_layout_and_byte_order() -> None:
    data = (np.arange(60, dtype=np.float32).reshape(3, 4, 5) * 0.37).astype(np.float32)
    reference = content_hash(data)
    assert content_hash(np.asfortranarray(data)) == reference
    assert content_hash(data.astype(">f4")) == reference
    assert content_hash(data[::1, ::1, ::1].copy()) == reference


def test_content_hash_depends_on_values_shape_and_type() -> None:
    data = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    changed = data.copy()
    changed[1, 2, 3] += 1
    hashes = {
        content_hash(data),
        content_hash(changed),
        content_hash(data.reshape(4, 3, 2)),
        content_hash(data.astype(np.int32)),
        content_hash(np.transpose(data, (2, 1, 0))),
    }
    assert len(hashes) == 5


def test_canonical_voxels_copies_and_protects_the_array() -> None:
    data = np.arange(24, dtype=">i2").reshape(2, 3, 4)
    canonical = canonical_voxels(data)
    assert canonical.dtype == np.dtype("int16").newbyteorder("=")
    assert canonical.flags.c_contiguous
    assert not canonical.flags.writeable
    assert not np.shares_memory(canonical, data)
    assert np.array_equal(canonical, data)


@pytest.mark.failure_scenario
def test_non_finite_voxels_are_rejected_with_count_and_position() -> None:
    data = np.zeros((3, 4, 5), dtype=np.float32)
    data[1, 2, 3] = np.nan
    data[2, 0, 4] = np.inf
    with pytest.raises(CortexNavError) as caught:
        canonical_voxels(data)
    error = caught.value
    assert error.code is ErrorCode.NON_FINITE_VALUE
    assert error.details["count"] == 2
    assert error.details["first_index_ijk"] == [1, 2, 3]
    assert "2 non-finite" in error.message
    assert "Replace NaN" in error.action


@pytest.mark.parametrize(
    "data",
    [
        np.zeros((3, 4), dtype=np.int16),
        np.zeros((2, 3, 4, 2), dtype=np.int16),
        np.zeros((2, 3, 4), dtype=np.complex64),
        np.zeros((2, 3, 4), dtype=bool),
        np.zeros((2, 3, 4), dtype=np.float16),
    ],
    ids=["2d", "4d", "complex", "bool", "float16"],
)
def test_arrays_that_are_not_scalar_volumes_are_refused(data: np.ndarray) -> None:
    with pytest.raises(CortexNavError) as caught:
        canonical_voxels(data)
    assert caught.value.code is ErrorCode.UNSUPPORTED_IMAGE


def test_max_corner_distance_is_the_largest_disagreement(landmark_volume: Any) -> None:
    affine = landmark_volume.affine_ras_m_from_voxel
    shifted = affine.copy()
    shifted[:3, 3] += [0.003, 0.0, 0.004]
    assert max_corner_distance_m(affine, shifted, landmark_volume.shape_ijk) == pytest.approx(0.005)
    stretched = affine.copy()
    stretched[:3, 2] *= 1.1
    expected = 0.1 * landmark_volume.spacing_m[2] * (landmark_volume.shape_ijk[2] - 1)
    assert max_corner_distance_m(affine, stretched, landmark_volume.shape_ijk) == pytest.approx(
        expected
    )


def test_voxel_and_physical_mappings_are_inverse(tmp_path: Path, landmark_volume: Any) -> None:
    imported = _imported(tmp_path, landmark_volume)
    indices = np.array([[0.0, 0.0, 0.0], [3.25, 7.5, 1.75], [11.0, 16.0, 8.0]])
    points = imported.voxel_to_physical(indices)
    assert np.allclose(imported.physical_to_voxel(points), indices, atol=1e-9)
    assert imported.spacing_m == pytest.approx(tuple(landmark_volume.spacing_m), abs=1e-9)


def test_imported_volume_becomes_a_volume_record(tmp_path: Path, landmark_volume: Any) -> None:
    imported = _imported(tmp_path, landmark_volume)
    record = imported.to_volume(
        id="vol-fixed",
        label="Fixed volume",
        frame=FRAME_IMAGE_REFERENCE,
        data_origin=DataOrigin.SYNTHETIC_PHANTOM,
        artifact=_artifact(imported.content_hash),
        created_utc="2026-01-02T03:04:05Z",
    )
    assert record.shape_ijk == landmark_volume.shape_ijk
    assert record.dtype == "int16"
    assert record.content_hash == imported.content_hash
    assert record.source_format is VolumeFormat.NIFTI
    assert record.original_units is SpatialUnit.MILLIMETRE
    assert record.import_policy == imported.import_policy
    assert record.import_decisions == imported.import_decisions
    # The original geometry is kept beside the canonical one: same matrix, in millimetres.
    original = np.array(record.original_affine_from_voxel)
    canonical = np.array(record.affine_ras_m_from_voxel)
    assert np.allclose(original[:3] / 1000.0, canonical[:3], atol=1e-12)


def test_volume_data_checks_the_array_against_its_record(
    tmp_path: Path, landmark_volume: Any
) -> None:
    imported = _imported(tmp_path, landmark_volume)
    paired = imported.to_volume_data(
        id="vol-fixed",
        label="Fixed volume",
        frame=FRAME_IMAGE_REFERENCE,
        data_origin=DataOrigin.SYNTHETIC_PHANTOM,
        artifact=_artifact(imported.content_hash),
        created_utc="2026-01-02T03:04:05Z",
    )
    assert paired.id == "vol-fixed"
    assert paired.frame == FRAME_IMAGE_REFERENCE
    assert np.allclose(paired.affine_ras_m_from_voxel, imported.affine_ras_m_from_voxel)

    damaged = np.array(imported.data_ijk)
    damaged[4, 5, 6] += 1
    with pytest.raises(CortexNavError) as caught:
        VolumeData(volume=paired.volume, data_ijk=damaged)
    assert caught.value.code is ErrorCode.ARTIFACT_CORRUPTED

    with pytest.raises(CortexNavError) as caught:
        VolumeData(volume=paired.volume, data_ijk=np.transpose(imported.data_ijk, (1, 0, 2)))
    assert caught.value.code is ErrorCode.ARTIFACT_CORRUPTED


def test_voxel_array_storage_round_trips_exactly(tmp_path: Path, landmark_volume: Any) -> None:
    path = tmp_path / "voxels.npy"
    save_data_ijk(path, landmark_volume.data_ijk)
    loaded = load_data_ijk(path)
    assert content_hash(loaded) == content_hash(landmark_volume.data_ijk)
    assert not loaded.flags.writeable
    first = path.read_bytes()
    save_data_ijk(path, np.asfortranarray(landmark_volume.data_ijk))
    assert path.read_bytes() == first


@pytest.mark.failure_scenario
def test_missing_or_damaged_voxel_storage_is_reported(tmp_path: Path) -> None:
    with pytest.raises(CortexNavError) as caught:
        load_data_ijk(tmp_path / "absent.npy")
    assert caught.value.code is ErrorCode.ARTIFACT_MISSING
    broken = tmp_path / "broken.npy"
    broken.write_bytes(b"not an array file")
    with pytest.raises(CortexNavError) as caught:
        load_data_ijk(broken)
    assert caught.value.code is ErrorCode.ARTIFACT_CORRUPTED
