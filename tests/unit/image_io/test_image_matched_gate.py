"""Acceptance gate: the NIfTI and DICOM forms of one synthetic volume put every landmark at
the same physical place, and at the place the analytic fixture definition gives."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mri_robot_core.coordinates import apply_to_points
from mri_robot_core.image_io import (
    max_corner_distance_m,
    read_dicom_series,
    read_nifti,
    to_sitk_image,
    write_nifti,
)

GATE_M = 1e-6
"""Largest allowed disagreement in landmark position, in metres."""


def _marker_centroid_m(imported: Any, guess_m: np.ndarray, radius_m: float) -> np.ndarray:
    """Intensity-weighted centroid of a bright marker near ``guess_m``, in RAS metres.

    The background is the median intensity of a shell around the marker, and the weights
    are the intensities above it inside a sphere of ``radius_m``.
    """
    centre = np.floor(imported.physical_to_voxel(guess_m)).astype(int)
    span = np.ceil(0.0075 / np.array(imported.spacing_m)).astype(int) + 1
    low = np.maximum(centre - span, 0)
    high = np.minimum(centre + span + 1, np.array(imported.shape_ijk))
    axes = [np.arange(a, b) for a, b in zip(low, high, strict=True)]
    index = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    position = imported.voxel_to_physical(index.astype(np.float64))
    value = imported.data_ijk[index[:, 0], index[:, 1], index[:, 2]].astype(np.float64)
    distance = np.linalg.norm(position - guess_m, axis=1)
    background = np.median(value[(distance > 0.0055) & (distance < 0.0075)])
    inside = distance < radius_m
    weight = np.clip(value[inside] - background, 0.0, None)
    centroid: np.ndarray = (position[inside] * weight[:, None]).sum(axis=0) / weight.sum()
    return centroid


@pytest.mark.gate
def test_matched_nifti_and_dicom_agree_on_every_landmark(
    tmp_path: Path, landmark_volume: Any, write_series: Any, located_landmarks_m: Any
) -> None:
    write_nifti(
        tmp_path / "volume.nii.gz",
        landmark_volume.data_ijk,
        landmark_volume.affine_ras_m_from_voxel,
    )
    series = write_series(
        landmark_volume,
        instance_number_by_k=[4, 9, 2, 7, 1, 6, 3, 8, 5],
        file_index_by_k=[6, 0, 3, 8, 2, 5, 7, 1, 4],
    )
    from_nifti = read_nifti(tmp_path / "volume.nii.gz")
    from_dicom = read_dicom_series(series.directory)
    analytic = landmark_volume.landmark_positions_m()
    in_nifti = located_landmarks_m(from_nifti, landmark_volume)
    in_dicom = located_landmarks_m(from_dicom, landmark_volume)

    assert np.linalg.norm(in_nifti - in_dicom, axis=1).max() < GATE_M
    assert np.linalg.norm(in_nifti - analytic, axis=1).max() < GATE_M
    assert np.linalg.norm(in_dicom - analytic, axis=1).max() < GATE_M
    # The voxels are identical, so the two forms have one content hash.
    assert from_nifti.content_hash == from_dicom.content_hash
    assert from_nifti.shape_ijk == from_dicom.shape_ijk
    assert (
        max_corner_distance_m(
            from_nifti.affine_ras_m_from_voxel,
            from_dicom.affine_ras_m_from_voxel,
            from_nifti.shape_ijk,
        )
        < GATE_M
    )


@pytest.mark.gate
def test_matched_forms_agree_in_simpleitk_physical_space(
    tmp_path: Path, landmark_volume: Any, write_series: Any
) -> None:
    write_nifti(
        tmp_path / "volume.nii.gz",
        landmark_volume.data_ijk,
        landmark_volume.affine_ras_m_from_voxel,
    )
    from_nifti = to_sitk_image(read_nifti(tmp_path / "volume.nii.gz"))
    from_dicom = to_sitk_image(read_dicom_series(write_series(landmark_volume).directory))
    analytic_lps_mm = landmark_volume.landmark_positions_m() * [-1000.0, -1000.0, 1000.0]
    for index, expected in zip(landmark_volume.landmarks_ijk, analytic_lps_mm, strict=True):
        position = [int(n) for n in index]
        a = np.array(from_nifti.TransformIndexToPhysicalPoint(position))
        b = np.array(from_dicom.TransformIndexToPhysicalPoint(position))
        assert np.linalg.norm(a - b) < GATE_M * 1000.0
        assert np.linalg.norm(a - expected) < GATE_M * 1000.0
        assert from_nifti.GetPixel(*position) == from_dicom.GetPixel(*position)


@pytest.mark.gate
@pytest.mark.parametrize("role", ["fixed", "moving"])
def test_phantom_fixture_forms_agree_with_each_other_and_with_the_definition(
    phantom_dataset: Any, image_config: Any, oracle: dict[str, Any], role: str
) -> None:
    (entry,) = [item for item in phantom_dataset.image_manifest["volumes"] if item["role"] == role]
    observation = phantom_dataset.observation_dir
    from_nifti = read_nifti(observation / entry["nifti"]["path"])
    from_dicom = read_dicom_series(observation / entry["dicom"]["directory"])
    acquisition = getattr(image_config, role)
    defined = acquisition.affine_ras_m_from_voxel()
    shape = acquisition.shape_ijk

    assert from_nifti.shape_ijk == from_dicom.shape_ijk == shape
    assert from_nifti.content_hash == from_dicom.content_hash == entry["content_hash"]
    assert np.array_equal(from_nifti.data_ijk, from_dicom.data_ijk)
    for imported in (from_nifti, from_dicom):
        assert max_corner_distance_m(imported.affine_ras_m_from_voxel, defined, shape) < GATE_M

    # Landmarks: the voxel nearest to each true fiducial and target centre, located through
    # each import and through the analytic grid definition.
    truth = oracle["volumes"][entry["volume_id"]]
    centres = np.array(
        [*truth["fiducial_positions_m"].values(), *truth["target_positions_m"].values()]
    )
    assert len(centres) == 36
    voxels = np.rint(apply_to_points(np.linalg.inv(defined), centres))
    analytic = apply_to_points(defined, voxels)
    in_nifti = from_nifti.voxel_to_physical(voxels)
    in_dicom = from_dicom.voxel_to_physical(voxels)
    assert np.linalg.norm(in_nifti - in_dicom, axis=1).max() < GATE_M
    assert np.linalg.norm(in_nifti - analytic, axis=1).max() < GATE_M
    assert np.linalg.norm(in_dicom - analytic, axis=1).max() < GATE_M


@pytest.mark.gate
@pytest.mark.parametrize("role", ["fixed", "moving"])
def test_phantom_markers_are_found_where_the_design_puts_them(
    phantom_dataset: Any, phantom_spec: Any, oracle: dict[str, Any], role: str
) -> None:
    """Measured from the images: starting at each simulated annotation, the centroid of the
    bright marker lands on the true centre, the same in both file forms."""
    (entry,) = [item for item in phantom_dataset.image_manifest["volumes"] if item["role"] == role]
    observation = phantom_dataset.observation_dir
    from_nifti = read_nifti(observation / entry["nifti"]["path"])
    from_dicom = read_dicom_series(observation / entry["dicom"]["directory"])
    import json

    annotations = json.loads((observation / entry["annotations"]).read_text("utf-8"))
    truth = oracle["volumes"][entry["volume_id"]]["fiducial_positions_m"]
    radius = phantom_spec.fiducial_marker.radius_m + 0.0015
    errors = []
    for fiducial in annotations["fiducials"]:
        guess = np.array(fiducial["position_m"])
        measured = {}
        for name, imported in (("nifti", from_nifti), ("dicom", from_dicom)):
            centroid = _marker_centroid_m(imported, guess, radius)
            measured[name] = _marker_centroid_m(imported, centroid, radius)
        assert np.linalg.norm(measured["nifti"] - measured["dicom"]) < GATE_M
        errors.append(np.linalg.norm(measured["nifti"] - np.array(truth[fiducial["id"]])))
    # Noise, bias and partial volume limit a centroid on these grids (voxels of 1.6 to
    # 2.5 mm). 0.3 mm is about a seventh of a voxel.
    assert max(errors) < 0.0003
