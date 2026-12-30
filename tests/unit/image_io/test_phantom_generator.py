"""The phantom image generator: rendering accuracy, reproducibility and what it writes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
import pytest

from mri_robot_core.coordinates import (
    apply_to_points,
    compose,
    invert_rigid,
    make_rigid,
    rotation_from_euler_xyz,
)
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io import content_hash, read_dicom_series, read_nifti
from mri_robot_core.models import Fiducial, Target, TargetRole, Transform
from mri_robot_core.phantom import (
    GENERATION_VERSION,
    PhantomImageConfig,
    default_image_config_path,
    generate_phantom_dataset,
    load_image_config,
    render_acquisition,
    render_signal,
    shape_coverage,
)


def _file_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _small(config: PhantomImageConfig, **changes: Any) -> PhantomImageConfig:
    """The default configuration on coarser grids, for tests that generate several sets."""
    document = config.model_dump(mode="json", by_alias=True)
    for role in ("fixed", "moving"):
        acquisition = document[role]
        acquisition["spacing_m"] = [2.0 * value for value in acquisition["spacing_m"]]
        acquisition["shape_ijk"] = [size // 2 + 2 for size in acquisition["shape_ijk"]]
    document["supersampling"] = 3
    document.update(changes)
    return PhantomImageConfig.model_validate(document)


def _coverage_grid(block: tuple[slice, slice, slice]) -> np.ndarray:
    axes = [np.arange(s.start, s.stop, dtype=np.float64) for s in block]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------


@pytest.mark.gate
@pytest.mark.parametrize("role", ["fixed", "moving"])
def test_rendered_marker_centroid_lands_on_its_analytic_position(
    phantom_spec: Any, image_config: Any, oracle: dict[str, Any], role: str
) -> None:
    """Partial-volume rendering: the coverage-weighted centroid of each fiducial marker and
    each target bead is its designed centre, and the covered volume is the sphere's.

    A centroid computed from voxel centres has a small sampling error of its own that grows
    as the sphere gets smaller against the voxel, whatever the rendering accuracy. The
    bounds are 0.05 mm for the 8 mm fiducial markers and 0.1 mm for the 5 mm target beads:
    about 1/34 and 1/17 of the smallest voxel edge of these grids.
    """
    acquisition = getattr(image_config, role)
    affine = acquisition.affine_ras_m_from_voxel()
    voxel_volume = abs(np.linalg.det(affine[:3, :3]))
    truth = oracle["volumes"][acquisition.volume_id]
    half_diagonal = 0.5 * np.linalg.norm(acquisition.spacing_m)
    for marker, positions, bound_m in (
        (phantom_spec.fiducial_marker, truth["fiducial_positions_m"], 5e-5),
        (phantom_spec.target_marker, truth["target_positions_m"], 1e-4),
    ):
        errors, volume_errors = [], []
        for centre in positions.values():
            rendered = shape_coverage(
                "ellipsoid",
                np.array(centre),
                np.eye(3),
                np.full(3, marker.radius_m),
                affine,
                acquisition.shape_ijk,
                image_config.supersampling,
            )
            assert rendered is not None
            block, coverage = rendered
            weights = coverage.reshape(-1)
            assert weights.min() >= 0.0
            assert weights.max() <= 1.0
            if marker.radius_m >= 2.0 * half_diagonal:
                # A sphere this large always contains the voxel nearest to its centre.
                assert weights.max() == 1.0
            centroid_index = (_coverage_grid(block) * weights[:, None]).sum(axis=0) / weights.sum()
            centroid = apply_to_points(affine, centroid_index)
            errors.append(np.linalg.norm(centroid - np.array(centre)))
            exact = 4.0 / 3.0 * np.pi * marker.radius_m**3
            volume_errors.append(abs(weights.sum() * voxel_volume - exact) / exact)
        assert max(errors) < bound_m
        assert max(volume_errors) < 0.02


def test_coverage_of_each_voxel_matches_a_much_finer_rendering(image_config: Any) -> None:
    """Voxel by voxel, the default supersampling agrees with 15 samples per axis."""
    affine = image_config.moving.affine_ras_m_from_voxel()
    shape = image_config.moving.shape_ijk
    centre = apply_to_points(affine, np.array([50.37, 61.81, 33.42]))
    arguments = ("ellipsoid", centre, np.eye(3), np.full(3, 0.004), affine, shape)
    coarse = shape_coverage(*arguments, image_config.supersampling)
    fine = shape_coverage(*arguments, 15)
    assert coarse is not None
    assert fine is not None
    assert coarse[0] == fine[0]
    difference = np.abs(coarse[1] - fine[1])
    assert difference.max() < 0.03
    assert difference.mean() < 0.003
    # Voxels far from the boundary are exact, not sampled.
    assert np.count_nonzero(fine[1] == 1.0) >= 1
    assert np.count_nonzero(fine[1] == 0.0) >= 1


def test_coverage_converges_with_supersampling(image_config: Any) -> None:
    affine = image_config.fixed.affine_ras_m_from_voxel()
    centre = apply_to_points(affine, np.array([40.3, 51.7, 30.4]))
    exact = 4.0 / 3.0 * np.pi * 0.004**3
    voxel_volume = abs(np.linalg.det(affine[:3, :3]))
    errors = []
    for samples in (1, 3, 7):
        rendered = shape_coverage(
            "ellipsoid",
            centre,
            np.eye(3),
            np.full(3, 0.004),
            affine,
            image_config.fixed.shape_ijk,
            samples,
        )
        assert rendered is not None
        errors.append(abs(rendered[1].sum() * voxel_volume - exact) / exact)
    assert errors[2] < errors[0]
    assert errors[2] < 0.005


@pytest.mark.parametrize(
    ("kind", "half", "exact"),
    [
        ("box", (0.012, 0.016, 0.010), 8 * 0.012 * 0.016 * 0.010),
        ("cylinder", (0.007, 0.007, 0.028), np.pi * 0.007**2 * 0.056),
        ("ellipsoid", (0.018, 0.030, 0.022), 4.0 / 3.0 * np.pi * 0.018 * 0.030 * 0.022),
    ],
)
def test_rotated_shapes_cover_their_exact_volume(
    image_config: Any, kind: Any, half: tuple[float, float, float], exact: float
) -> None:
    affine = image_config.moving.affine_ras_m_from_voxel()
    shape = image_config.moving.shape_ijk
    centre = apply_to_points(affine, (np.array(shape) - 1.0) / 2.0 + [0.3, -0.2, 0.4])
    rotation = rotation_from_euler_xyz(0.4, -0.3, 0.9)
    rendered = shape_coverage(kind, centre, rotation, np.array(half), affine, shape, 5)
    assert rendered is not None
    block, coverage = rendered
    volume = coverage.sum() * abs(np.linalg.det(affine[:3, :3]))
    assert volume == pytest.approx(exact, rel=0.01)
    weights = coverage.reshape(-1)
    centroid_index = (_coverage_grid(block) * weights[:, None]).sum(axis=0) / weights.sum()
    assert np.linalg.norm(apply_to_points(affine, centroid_index) - centre) < 1e-4


def test_shape_outside_the_grid_renders_nothing(image_config: Any) -> None:
    affine = image_config.fixed.affine_ras_m_from_voxel()
    far = apply_to_points(affine, np.array([-80.0, -80.0, -80.0]))
    assert (
        shape_coverage(
            "ellipsoid", far, np.eye(3), np.full(3, 0.004), affine, image_config.fixed.shape_ijk, 3
        )
        is None
    )


def test_noise_free_signal_has_the_design_values(phantom_spec: Any, image_config: Any) -> None:
    acquisition = image_config.fixed
    affine = acquisition.affine_ras_m_from_voxel()
    T = image_config.T_image_reference_from_phantom.matrix()
    signal = render_signal(phantom_spec, "t1", affine, acquisition.shape_ijk, T, 3)
    assert signal.min() == 0.0  # air
    assert signal.max() == pytest.approx(phantom_spec.fiducial_marker.signal.t1)

    def at(point_phantom_m: Any) -> float:
        index = apply_to_points(
            np.linalg.inv(affine), apply_to_points(T, np.array(point_phantom_m))
        )
        i, j, k = np.rint(index).astype(int)
        return float(signal[i, j, k])

    assert at([0.0, 0.07, -0.05]) == pytest.approx(phantom_spec.body.signal.t1)
    for structure in phantom_spec.structures:
        assert at(structure.center_m) == pytest.approx(structure.signal.t1)
    assert at(phantom_spec.fiducials[0].position_m) == pytest.approx(1.0)
    # Target beads are several voxels across: the voxel at a bead's centre is all bead.
    assert at(phantom_spec.targets[0].position_m) == pytest.approx(
        phantom_spec.target_marker.signal.t1
    )
    # Partial volume: some voxels at the body surface hold a mix of body and air.
    body = phantom_spec.body.signal.t1
    assert np.count_nonzero((signal > 0.05 * body) & (signal < 0.95 * body)) > 1000


def test_default_grids_are_anisotropic_oblique_and_resolve_the_markers(
    phantom_spec: Any, image_config: Any
) -> None:
    for acquisition in (image_config.fixed, image_config.moving):
        spacing = np.array(acquisition.spacing_m)
        assert len(set(acquisition.spacing_m)) == 3  # anisotropic
        affine = acquisition.affine_ras_m_from_voxel()
        directions = affine[:3, :3] / spacing
        assert np.abs(directions).max() < 0.999  # oblique: no axis along an anatomical axis
        assert np.allclose(directions.T @ directions, np.eye(3), atol=1e-12)
        assert np.linalg.det(directions) == pytest.approx(1.0)
        # Structures are several voxels across on every axis.
        assert 2.0 * phantom_spec.fiducial_marker.radius_m / spacing.max() > 3.0
        assert 2.0 * phantom_spec.target_marker.radius_m / spacing.max() >= 2.0
    assert image_config.fixed.shape_ijk == (108, 116, 88)
    assert image_config.moving.shape_ijk == (108, 112, 72)
    assert image_config.fixed.spacing_m == (0.0016, 0.0018, 0.0022)
    assert image_config.moving.spacing_m == (0.0019, 0.0017, 0.0025)
    assert image_config.fixed.axis_codes != image_config.moving.axis_codes


def test_render_acquisition_is_seeded(phantom_spec: Any, image_config: Any) -> None:
    config = _small(image_config)
    T = config.T_image_reference_from_phantom.matrix()
    first, affine = render_acquisition(phantom_spec, config.fixed, T, seed=5, supersampling=3)
    again, _ = render_acquisition(phantom_spec, config.fixed, T, seed=5, supersampling=3)
    other, _ = render_acquisition(phantom_spec, config.fixed, T, seed=6, supersampling=3)
    stream, _ = render_acquisition(phantom_spec, config.fixed, T, seed=5, stream=2, supersampling=3)
    assert first.dtype == np.int16
    assert first.shape == config.fixed.shape_ijk
    assert np.array_equal(affine, config.fixed.affine_ras_m_from_voxel())
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)
    assert not np.array_equal(first, stream)


def test_noise_and_bias_are_configurable(phantom_spec: Any, image_config: Any) -> None:
    config = _small(image_config)
    T = config.T_image_reference_from_phantom.matrix()
    clean_fixed = config.fixed.model_copy(update={"noise_sigma": 0.0, "bias_amplitude": 0.0})
    clean, _ = render_acquisition(phantom_spec, clean_fixed, T, seed=1, supersampling=3)
    signal = render_signal(
        phantom_spec, "t1", clean_fixed.affine_ras_m_from_voxel(), clean_fixed.shape_ijk, T, 3
    )
    assert np.array_equal(clean, np.rint(signal * 1000.0).astype(np.int16))

    noisy_fixed = config.fixed.model_copy(update={"noise_sigma": 0.05, "bias_amplitude": 0.0})
    noisy, _ = render_acquisition(phantom_spec, noisy_fixed, T, seed=1, supersampling=3)
    air = signal == 0.0
    # Rician noise in air has mean sigma * sqrt(pi / 2).
    assert noisy[air].mean() == pytest.approx(50.0 * np.sqrt(np.pi / 2.0), rel=0.03)
    assert noisy.min() >= 0

    biased_fixed = config.fixed.model_copy(update={"noise_sigma": 0.0, "bias_amplitude": 0.2})
    biased, _ = render_acquisition(phantom_spec, biased_fixed, T, seed=1, supersampling=3)
    inside = signal == phantom_spec.body.signal.t1
    ratio = biased[inside] / clean[inside]
    assert ratio.min() >= np.exp(-0.2) - 0.01
    assert ratio.max() <= np.exp(0.2) + 0.01
    assert ratio.max() - ratio.min() > 0.1  # the field really varies across the body


# --------------------------------------------------------------------------------------
# The generated set
# --------------------------------------------------------------------------------------


def test_default_set_has_the_documented_layout(phantom_dataset: Any) -> None:
    files = sorted(_file_hashes(phantom_dataset.root))
    slices = {"phantom_t1": 88, "phantom_t2": 72}
    expected = [
        "observation/annotations/phantom_t1.json",
        "observation/annotations/phantom_t2.json",
        "observation/image_manifest.json",
        "observation/images/phantom_t1.nii.gz",
        "observation/images/phantom_t2.nii.gz",
        "observation/phantom_design.json",
        "oracle/truth.json",
        *(
            f"observation/images/dicom/{volume}/IM{n:04d}.dcm"
            for volume, count in slices.items()
            for n in range(1, count + 1)
        ),
    ]
    assert files == sorted(expected)
    assert phantom_dataset.observation_dir == phantom_dataset.root / "observation"
    assert phantom_dataset.oracle_dir == phantom_dataset.root / "oracle"
    on_disk = json.loads(phantom_dataset.image_manifest_path.read_text("utf-8"))
    assert on_disk == phantom_dataset.image_manifest


def test_image_manifest_records_seed_version_units_conventions_and_hashes(
    phantom_dataset: Any, image_config: Any
) -> None:
    manifest = phantom_dataset.image_manifest
    observation = phantom_dataset.observation_dir
    assert manifest["schema"] == "cortexnav.image_manifest"
    assert manifest["data_origin"] == "synthetic_phantom"
    assert "not patient images" in manifest["statement"]
    assert manifest["generator"]["seed"] == image_config.seed == 20261230
    assert manifest["generator"]["generation_version"] == GENERATION_VERSION
    assert manifest["units"] == {"length": "m", "angle": "rad", "nifti_header": "mm", "dicom": "mm"}
    assert manifest["conventions"]["world"] == "RAS, metres"
    assert manifest["conventions"]["transform"] == "column_vector_T_parent_from_child"
    assert manifest["annotation"] == {"kind": "simulated", "localisation_sigma_m": 0.00025}
    design = observation / manifest["phantom_design"]["path"]
    assert hashlib.sha256(design.read_bytes()).hexdigest() == manifest["phantom_design"]["sha256"]

    roles = {entry["role"]: entry for entry in manifest["volumes"]}
    assert set(roles) == {"fixed", "moving"}
    assert roles["fixed"]["frame"] == "image_reference"
    assert roles["moving"]["frame"] == "image_moving:phantom_t2"
    assert (roles["fixed"]["modality"], roles["moving"]["modality"]) == ("t1", "t2")
    for entry in manifest["volumes"]:
        nifti = observation / entry["nifti"]["path"]
        assert hashlib.sha256(nifti.read_bytes()).hexdigest() == entry["nifti"]["sha256"]
        assert nifti.stat().st_size == entry["nifti"]["size_bytes"]
        imported = read_nifti(nifti)
        assert imported.content_hash == entry["content_hash"]
        assert list(imported.shape_ijk) == entry["shape_ijk"]
        assert imported.dtype == entry["dtype"] == "int16"
        expected = entry["nifti"]["expected_metadata"]
        assert imported.metadata["qform_code"] == expected["qform_code"]
        assert imported.metadata["sform_code"] == expected["sform_code"]
        assert imported.metadata["declared_spatial_unit"] == expected["spatial_unit"]

        series = read_dicom_series(observation / entry["dicom"]["directory"])
        expected = entry["dicom"]["expected_metadata"]
        assert series.metadata["series_key"] == entry["dicom"]["series_key"]
        for key in (
            "modality",
            "sop_class_uid",
            "transfer_syntax_uid",
            "rows",
            "columns",
            "number_of_slices",
            "bits_allocated",
            "pixel_representation",
        ):
            assert series.metadata[key] == expected[key], key
        for key in (
            "pixel_spacing_between_rows_mm",
            "pixel_spacing_between_columns_mm",
            "slice_spacing_mm",
        ):
            assert series.metadata[key] == pytest.approx(expected[key], abs=1e-9), key
        first = pydicom.dcmread(
            observation / entry["dicom"]["directory"] / "IM0001.dcm", stop_before_pixels=True
        )
        assert str(first.PatientName) == expected["patient_name"] == "PHANTOM^SYNTHETIC"
        assert first.PatientID == expected["patient_id"]
        annotations = observation / entry["annotations"]
        assert hashlib.sha256(annotations.read_bytes()).hexdigest() == entry["annotations_sha256"]


def test_generated_images_have_plausible_content(phantom_dataset: Any) -> None:
    for entry in phantom_dataset.image_manifest["volumes"]:
        data = read_nifti(phantom_dataset.observation_dir / entry["nifti"]["path"]).data_ijk
        assert data.min() >= 0
        assert 900 < data.max() < 1300  # full signal is 1000; bias and noise move it a little
        occupied = np.count_nonzero(data > 250) / data.size
        assert 0.25 < occupied < 0.6  # the body fills a good part of the field of view
        corner = data[:4, :4, :4]
        assert corner.mean() < 60  # air: noise only


@pytest.mark.gate
def test_same_seed_gives_identical_files(
    tmp_path: Path, phantom_spec: Any, image_config: Any
) -> None:
    config = _small(image_config)
    first = generate_phantom_dataset(tmp_path / "first", config, spec=phantom_spec)
    second = generate_phantom_dataset(tmp_path / "second", config, spec=phantom_spec)
    assert _file_hashes(first.root) == _file_hashes(second.root)
    assert first.image_manifest == second.image_manifest
    assert len(_file_hashes(first.root)) > 80


@pytest.mark.gate
def test_default_fixture_is_reproducible(tmp_path: Path, phantom_dataset: Any) -> None:
    again = generate_phantom_dataset(tmp_path / "again")
    assert _file_hashes(again.root) == _file_hashes(phantom_dataset.root)


def test_another_seed_changes_noise_and_annotations_only(
    tmp_path: Path, phantom_spec: Any, image_config: Any, read_oracle: Any
) -> None:
    base = generate_phantom_dataset(tmp_path / "a", _small(image_config), spec=phantom_spec)
    other = generate_phantom_dataset(
        tmp_path / "b", _small(image_config, seed=image_config.seed + 1), spec=phantom_spec
    )
    for one, two in zip(
        base.image_manifest["volumes"], other.image_manifest["volumes"], strict=True
    ):
        assert one["content_hash"] != two["content_hash"]
        assert one["annotations_sha256"] != two["annotations_sha256"]
        assert one["affine_ras_m_from_voxel"] == two["affine_ras_m_from_voxel"]
    truth_a, truth_b = read_oracle(base.root), read_oracle(other.root)
    assert truth_a["transforms"] == truth_b["transforms"]
    assert (
        truth_a["volumes"]["phantom_t1"]["fiducial_positions_m"]
        == truth_b["volumes"]["phantom_t1"]["fiducial_positions_m"]
    )


def test_images_can_be_generated_without_dicom(
    tmp_path: Path, phantom_spec: Any, image_config: Any
) -> None:
    dataset = generate_phantom_dataset(
        tmp_path / "nifti_only", _small(image_config, write_dicom=False), spec=phantom_spec
    )
    assert not (dataset.observation_dir / "images" / "dicom").exists()
    assert all("dicom" not in entry for entry in dataset.image_manifest["volumes"])


# --------------------------------------------------------------------------------------
# Oracle content
# --------------------------------------------------------------------------------------


def test_oracle_transforms_are_consistent_core_transforms(
    oracle: dict[str, Any], image_config: Any
) -> None:
    transforms = {
        name: Transform.model_validate(record) for name, record in oracle["transforms"].items()
    }
    moving = "image_moving:phantom_t2"
    frames = {
        "T_image_reference_from_phantom": ("image_reference", "phantom"),
        "T_phantom_from_image_reference": ("phantom", "image_reference"),
        "T_image_moving_from_phantom": (moving, "phantom"),
        "T_image_moving_from_image_reference": (moving, "image_reference"),
        "T_image_reference_from_image_moving": ("image_reference", moving),
    }
    assert set(transforms) == set(frames)
    for name, transform in transforms.items():
        assert (transform.parent_frame, transform.child_frame) == frames[name]
        assert transform.source == "phantom_generator_oracle"
    reference_from_phantom = transforms["T_image_reference_from_phantom"].as_array()
    moving_from_reference = transforms["T_image_moving_from_image_reference"].as_array()
    assert np.allclose(
        reference_from_phantom, image_config.T_image_reference_from_phantom.matrix(), atol=1e-15
    )
    assert np.allclose(
        transforms["T_image_moving_from_phantom"].as_array(),
        compose(moving_from_reference, reference_from_phantom),
        atol=1e-15,
    )
    assert np.allclose(
        transforms["T_image_reference_from_image_moving"].as_array(),
        invert_rigid(moving_from_reference),
        atol=1e-15,
    )
    assert np.allclose(
        transforms["T_phantom_from_image_reference"].as_array(),
        invert_rigid(reference_from_phantom),
        atol=1e-15,
    )
    assert transforms["T_image_moving_from_phantom"].parent_frame == "image_moving:phantom_t2"
    # The controlled offset of the moving volume is the configured one.
    expected = make_rigid(
        rotation_from_euler_xyz(
            *image_config.T_image_moving_from_image_reference.rotation_euler_xyz_rad
        ),
        image_config.T_image_moving_from_image_reference.translation_m,
    )
    assert np.allclose(moving_from_reference, expected, atol=1e-15)
    assert oracle["generation_config"] == image_config.model_dump(mode="json", by_alias=True)


def test_oracle_positions_are_the_design_points_moved_by_the_true_transforms(
    oracle: dict[str, Any], phantom_spec: Any
) -> None:
    for volume_id, name in (
        ("phantom_t1", "T_image_reference_from_phantom"),
        ("phantom_t2", "T_image_moving_from_phantom"),
    ):
        T = np.array(oracle["transforms"][name]["matrix"])
        truth = oracle["volumes"][volume_id]
        fiducials = np.array([truth["fiducial_positions_m"][f.id] for f in phantom_spec.fiducials])
        targets = np.array([truth["target_positions_m"][t.id] for t in phantom_spec.targets])
        assert np.allclose(
            fiducials, apply_to_points(T, phantom_spec.fiducial_positions_m()), atol=1e-15
        )
        assert np.allclose(
            targets, apply_to_points(T, phantom_spec.target_positions_m()), atol=1e-15
        )


def test_annotations_are_simulated_and_carry_the_declared_error(
    phantom_dataset: Any, oracle: dict[str, Any]
) -> None:
    all_errors = []
    for entry in phantom_dataset.image_manifest["volumes"]:
        document = json.loads(
            (phantom_dataset.observation_dir / entry["annotations"]).read_text("utf-8")
        )
        assert document["simulated"] is True
        assert "Simulated annotations" in document["statement"]
        assert "not placed by a person" in document["statement"]
        assert document["localisation_sigma_m"] == 0.00025
        assert document["frame"] == entry["frame"]
        truth = oracle["volumes"][entry["volume_id"]]
        fiducials = [Fiducial.model_validate(item) for item in document["fiducials"]]
        targets = [Target.model_validate(item) for item in document["targets"]]
        assert len(fiducials) == 12
        assert len(targets) == 24
        for fiducial in fiducials:
            assert fiducial.provenance == "simulated_annotation"
            assert fiducial.frame == entry["frame"]
            assert fiducial.source_volume_id == entry["volume_id"]
            assert np.allclose(np.array(fiducial.covariance_m2), np.eye(3) * 0.00025**2)
            error = fiducial.as_array() - np.array(truth["fiducial_positions_m"][fiducial.id])
            assert np.allclose(
                error, truth["fiducial_annotation_errors_m"][fiducial.id], atol=1e-15
            )
            all_errors.append(error)
        for target in targets:
            assert target.role is TargetRole.EVALUATION
            error = target.as_array() - np.array(truth["target_positions_m"][target.id])
            assert np.allclose(error, truth["target_annotation_errors_m"][target.id], atol=1e-15)
            all_errors.append(error)
    errors = np.array(all_errors)
    assert errors.shape == (72, 3)
    assert np.abs(errors).max() > 1e-5  # the annotations are not the truth
    # 216 samples of a zero-mean Gaussian with sigma 0.25 mm.
    assert errors.std() == pytest.approx(0.00025, rel=0.2)
    assert abs(errors.mean()) < 0.00006


def test_zero_localisation_error_gives_exact_annotations(
    tmp_path: Path, phantom_spec: Any, image_config: Any, read_oracle: Any
) -> None:
    config = _small(image_config, annotation={"localisation_sigma_m": 0.0}, write_dicom=False)
    dataset = generate_phantom_dataset(tmp_path / "exact", config, spec=phantom_spec)
    truth = read_oracle(dataset.root)["volumes"]["phantom_t1"]
    document = json.loads(
        (dataset.observation_dir / "annotations" / "phantom_t1.json").read_text("utf-8")
    )
    for item in document["fiducials"]:
        assert item["position_m"] == truth["fiducial_positions_m"][item["id"]]
        assert item["covariance_m2"] is None


# --------------------------------------------------------------------------------------
# Failures
# --------------------------------------------------------------------------------------


@pytest.mark.failure_scenario
def test_phantom_outside_the_field_of_view_is_refused_and_leaves_nothing(
    tmp_path: Path, phantom_spec: Any, image_config: Any
) -> None:
    document = image_config.model_dump(mode="json", by_alias=True)
    document["moving"]["fov_centre_m"] = [0.08, -0.024, 0.026]
    config = PhantomImageConfig.model_validate(document)
    with pytest.raises(CortexNavError) as caught:
        generate_phantom_dataset(tmp_path / "clipped", config, spec=phantom_spec)
    error = caught.value
    assert error.code is ErrorCode.INVALID_INPUT
    assert "does not fit in the field of view of 'phantom_t2'" in error.message
    assert "Enlarge shape_ijk" in error.action
    # The fixed volume had already been written when the moving one failed: nothing remains.
    assert list(tmp_path.iterdir()) == []


@pytest.mark.failure_scenario
def test_existing_output_is_protected(tmp_path: Path, phantom_spec: Any, image_config: Any) -> None:
    config = _small(image_config, write_dicom=False)
    foreign = tmp_path / "notes"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("unrelated", encoding="utf-8")
    with pytest.raises(CortexNavError) as caught:
        generate_phantom_dataset(foreign, config, spec=phantom_spec, overwrite=True)
    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert (foreign / "keep.txt").read_text("utf-8") == "unrelated"

    target = tmp_path / "set"
    first = generate_phantom_dataset(target, config, spec=phantom_spec)
    before = _file_hashes(first.root)
    with pytest.raises(CortexNavError) as caught:
        generate_phantom_dataset(target, config, spec=phantom_spec)
    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert "overwrite=True" in caught.value.action
    assert _file_hashes(target) == before

    replaced = generate_phantom_dataset(
        target, _small(image_config, write_dicom=False, seed=7), spec=phantom_spec, overwrite=True
    )
    assert replaced.image_manifest["generator"]["seed"] == 7
    assert _file_hashes(target) != before
    empty = tmp_path / "empty"
    empty.mkdir()
    assert generate_phantom_dataset(empty, config, spec=phantom_spec).root == empty


@pytest.mark.failure_scenario
@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda d: d["fixed"].update(axis_codes="RAS"), None),
        (lambda d: d["fixed"].update(axis_codes="LAS"), "right-handed"),
        (lambda d: d["fixed"].update(axis_codes="RRS"), "right-handed"),
        (lambda d: d["moving"].update(volume_id="phantom_t1"), "different volume ids"),
        (lambda d: d.update(generation_version=2), "generation_version"),
        (lambda d: d["fixed"].update(noise_sigma=-0.1), "noise_sigma"),
        (lambda d: d.update(supersampling=0), "supersampling"),
    ],
    ids=["valid-ras", "left-handed", "repeated-axis", "same-id", "version", "noise", "samples"],
)
def test_generation_manifest_is_validated(
    tmp_path: Path, change: Any, expected: str | None
) -> None:
    document = json.loads(default_image_config_path().read_text("utf-8"))
    change(document)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    if expected is None:
        assert load_image_config(path).fixed.axis_codes == "RAS"
        return
    with pytest.raises(CortexNavError) as caught:
        load_image_config(path)
    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert expected in caught.value.message


@pytest.mark.failure_scenario
def test_missing_generation_manifest_is_reported(tmp_path: Path) -> None:
    with pytest.raises(CortexNavError) as caught:
        load_image_config(tmp_path / "absent.json")
    assert caught.value.code is ErrorCode.NOT_FOUND


def test_content_hash_in_manifest_is_of_the_stored_voxels(phantom_dataset: Any) -> None:
    for entry in phantom_dataset.image_manifest["volumes"]:
        data = read_nifti(phantom_dataset.observation_dir / entry["nifti"]["path"]).data_ijk
        assert content_hash(data) == entry["content_hash"]
