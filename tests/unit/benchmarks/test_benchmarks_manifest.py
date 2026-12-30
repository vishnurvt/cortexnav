"""The frozen benchmark manifest: what it declares and what the loader refuses."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from benchmarks.manifest import (
    DEFAULT_MANIFEST_PATH,
    REPOSITORY_ROOT,
    BenchmarkManifest,
    LoadedManifest,
    load_manifest,
)
from benchmarks.runner import fixture_summary

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_tracking.manifest import load_sequence_specs


def write(tmp_path: Path, document: dict[str, Any]) -> Path:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_the_default_manifest_is_the_repository_file_with_its_hash(loaded: LoadedManifest) -> None:
    assert Path(loaded.path) == DEFAULT_MANIFEST_PATH
    assert DEFAULT_MANIFEST_PATH == REPOSITORY_ROOT / "fixtures/manifests/benchmark_default.json"
    assert loaded.sha256 == hashlib.sha256(DEFAULT_MANIFEST_PATH.read_bytes()).hexdigest()
    assert loaded.document["schema"] == "cortexnav.benchmark_manifest"
    assert loaded.manifest.id == "benchmark-default"


def test_point_registration_declares_the_required_cases(loaded: LoadedManifest) -> None:
    points = loaded.manifest.point_registration

    assert len(points.seeds) == 20
    assert len(set(points.seeds)) == 20
    assert set(points.quick_seeds) <= set(points.seeds)
    assert points.noise_sigma_m == 0.00025
    assert points.outliers.fraction == 0.2
    assert points.outliers.min_offset_m >= 40 * points.noise_sigma_m
    shapes = {case.shape for case in points.degenerate}
    assert shapes == {"line", "plane", "three_points", "one_point", "line_with_outliers"}
    assert len({case.id for case in points.degenerate}) == len(points.degenerate)


def test_the_true_transforms_are_oblique_rigid_and_asymmetric(loaded: LoadedManifest) -> None:
    for pose in (
        loaded.manifest.point_registration.T_phantom_from_image,
        loaded.manifest.image_registration.T_image_reference_from_phantom,
    ):
        matrix = pose.matrix()
        rotation = matrix[:3, :3]
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-15)
        assert np.linalg.det(rotation) == pytest.approx(1.0)
        assert np.abs(rotation).max() < 0.999  # no axis is left in place
        assert len({round(abs(value), 6) for value in pose.axis}) == 3
        np.testing.assert_array_equal(matrix[3], [0.0, 0.0, 0.0, 1.0])


def test_image_registration_spans_the_capture_range_and_steps_outside_once(
    loaded: LoadedManifest,
) -> None:
    images = loaded.manifest.image_registration
    limits = images.capture_range
    inside = [case for case in images.cases if case.group == "capture_range"]
    outside = [case for case in images.cases if case.group == "outside_capture_range"]

    assert len(inside) == 10
    assert len(outside) == 1
    assert {case.moving_modality for case in inside} == {"t1", "t2"}
    assert any(case.moving_noise_sigma > 0 for case in inside)
    assert any(case.moving_noise_sigma == 0 for case in inside)
    assert max(case.angle_rad for case in inside) > 0.8 * limits.same_contrast_max_rotation_rad
    assert min(case.angle_rad for case in inside) < 0.2 * limits.same_contrast_max_rotation_rad
    assert max(math.hypot(*case.translation_m) for case in inside) > 0.02
    assert outside[0].angle_rad >= math.pi / 2
    assert "docs/registration.md" in limits.source
    assert len({case.seed for case in images.cases}) == len(images.cases)
    assert {"quick", "full"} == set(images.grids)
    assert any(case.quick and case.group == "capture_range" for case in images.cases)


def test_grids_are_anisotropic_and_differ_between_fixed_and_moving(loaded: LoadedManifest) -> None:
    for pair in loaded.manifest.image_registration.grids.values():
        for grid in (pair.fixed, pair.moving):
            assert len(set(grid.spacing_m)) > 1
            assert any(angle != 0.0 for angle in grid.tilt_euler_xyz_rad)
        assert pair.fixed.shape_ijk != pair.moving.shape_ijk
        assert pair.fixed.spacing_m != pair.moving.spacing_m


def test_import_grids_are_oblique_anisotropic_and_include_a_left_handed_one(
    loaded: LoadedManifest,
) -> None:
    grids = loaded.manifest.image_import.grids

    for grid in grids:
        assert len(set(grid.spacing_m)) == 3
        assert len(set(grid.shape_ijk)) == 3
        assert grid.tilt_angle_rad != 0.0
    assert any(not grid.dicom for grid in grids)
    assert sum(grid.dicom and grid.quick for grid in grids) >= 1


def test_tracking_names_declared_sequences_with_stress_and_dropped_frames(
    loaded: LoadedManifest,
) -> None:
    tracking = loaded.manifest.tracking
    specs = load_sequence_specs()

    assert len(tracking.sequences) >= 10
    assert set(tracking.sequences) <= set(specs)
    assert {"occlusion", "dropped-frames"} <= set(tracking.sequences)
    assert set(tracking.quick_sequences) <= set(tracking.sequences)
    assert set(tracking.realtime_sequences) <= set(tracking.sequences)
    assert set(tracking.quick_realtime_sequences) <= set(tracking.realtime_sequences)
    assert any(specs[name].clean for name in tracking.quick_sequences)
    assert any(not specs[name].clean for name in tracking.quick_sequences)


def test_performance_declares_repetitions_and_the_warmup_policy(loaded: LoadedManifest) -> None:
    timing = loaded.manifest.performance

    assert timing.point_registration.count("full") >= 20
    assert timing.image_import.count("full") >= 20
    assert timing.image_import.count("quick") < timing.image_import.count("full")
    assert timing.image_import.warmup >= 1
    assert "warm-up" in timing.warmup_policy
    assert timing.image_registration_case in {
        case.id for case in loaded.manifest.image_registration.cases
    }
    assert timing.tracking_realtime_sequence in loaded.manifest.tracking.sequences


def test_the_fixture_summary_states_seeds_and_counts_from_the_manifest(
    loaded: LoadedManifest,
) -> None:
    summary = fixture_summary(loaded.manifest)

    assert "Seeds 101 to 120 (20 seeds)" in summary["Point registration fixtures"]
    assert "9 degenerate fixtures" in summary["Point registration fixtures"]
    assert "10 pairs inside the capture range" in summary["Image registration fixtures"]
    assert "1 outside" in summary["Image registration fixtures"]
    assert "12 declared sequences" in summary["Tracking fixtures"]
    assert summary["Timing policy"] == loaded.manifest.performance.warmup_policy


def test_a_missing_manifest_is_reported_as_not_found(tmp_path: Path) -> None:
    with pytest.raises(CortexNavError) as raised:
        load_manifest(tmp_path / "absent.json")

    assert raised.value.code is ErrorCode.NOT_FOUND


def test_text_that_is_not_json_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("{ not json", encoding="utf-8")

    with pytest.raises(CortexNavError) as raised:
        load_manifest(path)

    assert raised.value.code is ErrorCode.INVALID_INPUT
    assert "is not JSON" in raised.value.message


def test_a_case_declared_inside_the_capture_range_but_beyond_it_is_refused(
    loaded: LoadedManifest, tmp_path: Path
) -> None:
    document = json.loads(json.dumps(loaded.document))
    case = document["image_registration"]["cases"][0]
    case["angle_rad"] = 1.2

    with pytest.raises(CortexNavError) as raised:
        load_manifest(write(tmp_path, document))

    assert raised.value.code is ErrorCode.INVALID_INPUT
    assert case["id"] in raised.value.message
    assert raised.value.affected == "benchmark_manifest.image_registration"


def test_the_outside_case_cannot_be_moved_into_the_gate(
    loaded: LoadedManifest, tmp_path: Path
) -> None:
    document = json.loads(json.dumps(loaded.document))
    case = next(
        item
        for item in document["image_registration"]["cases"]
        if item["group"] == "outside_capture_range"
    )
    case["group"] = "capture_range"

    with pytest.raises(CortexNavError, match=case["id"]):
        load_manifest(write(tmp_path, document))


@pytest.mark.parametrize(
    ("change", "where"),
    [
        (lambda d: d["point_registration"].update(quick_seeds=[999]), "point_registration"),
        (lambda d: d["point_registration"].update(seeds=[]), "point_registration.seeds"),
        (lambda d: d.update(schema="something.else"), "schema"),
        (lambda d: d.update(unexpected=1), "unexpected"),
        (lambda d: d["tracking"].pop("sequences"), "tracking.sequences"),
        (
            lambda d: d["performance"]["image_import"].update(repetitions=0),
            "performance.image_import.repetitions",
        ),
    ],
)
def test_an_invalid_manifest_names_the_field_at_fault(
    loaded: LoadedManifest, tmp_path: Path, change: Any, where: str
) -> None:
    document = json.loads(json.dumps(loaded.document))
    change(document)

    with pytest.raises(CortexNavError) as raised:
        load_manifest(write(tmp_path, document))

    assert raised.value.code is ErrorCode.INVALID_INPUT
    assert raised.value.affected == f"benchmark_manifest.{where}"


def test_the_reduced_manifest_of_these_tests_is_itself_valid(
    reduced: BenchmarkManifest, reduced_file: Path
) -> None:
    again = load_manifest(reduced_file)

    assert again.manifest == reduced
    assert again.manifest.point_registration.noise_sigma_m == 0.00025
