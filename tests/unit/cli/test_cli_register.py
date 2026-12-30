"""``cortexnav register points`` and ``cortexnav register images`` on real small inputs."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mri_robot_cli.register_cmd import read_image_fiducials, read_phantom_fiducials
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io import import_volume
from mri_robot_core.models import Transform

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _annotation(observation: Path) -> Path:
    return observation / "annotations" / "phantom_t1.json"


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _apply(matrix: Any, point: Any) -> Any:
    return (np.asarray(matrix) @ np.append(np.asarray(point, dtype=float), 1.0))[:3]


def test_points_are_registered_and_the_transform_maps_image_to_phantom(
    observation: Path, manifests_dir: Path, tmp_path: Path, cli: Callable[..., Any]
) -> None:
    out = tmp_path / "points"
    design = manifests_dir / "phantom_default.json"
    outcome = cli(
        "register", "points", str(_annotation(observation)), str(design), "--out", str(out)
    )
    assert outcome.code == 0, outcome.stderr
    assert "status:     valid" in outcome.stdout
    assert "T_phantom_from_image_reference" in outcome.stdout
    result = _load(out / "result.json")
    transform = Transform.model_validate(_load(out / "T_phantom_from_image.json"))
    assert result["status"] == "valid"
    assert (transform.parent_frame, transform.child_frame) == ("phantom", "image_reference")
    assert result["T_phantom_from_image_id"] == transform.id
    # The written transform, applied to the image fiducials, lands on the designed ones to
    # within the simulated marking error (0.25 mm per axis).
    designed = {item.label: item.position_m for item in read_phantom_fiducials(design)}
    marked = read_image_fiducials(_annotation(observation))
    assert len(marked) == len(designed) == 12
    distances = [
        np.linalg.norm(_apply(transform.matrix, item.position_m) - designed[item.label])
        for item in marked
    ]
    assert max(distances) < 1.5e-3
    assert result["fre_rms_m"] == pytest.approx(np.sqrt(np.mean(np.square(distances))), rel=1e-6)


def test_points_json_output_names_what_was_written(
    observation: Path, manifests_dir: Path, tmp_path: Path, cli: Callable[..., Any]
) -> None:
    out = tmp_path / "points"
    outcome = cli(
        "register",
        "points",
        str(_annotation(observation)),
        str(manifests_dir / "phantom_default.json"),
        "--out",
        str(out),
        "--method",
        "ransac_weighted_refinement",
        "--seed",
        "7",
        "--json",
    )
    assert outcome.code == 0, outcome.stderr
    document = outcome.json()
    assert document["valid"] is True
    assert document["pair_count"] == 12
    assert document["result"]["parameters"]["method"] == "ransac_weighted_refinement"
    assert document["result"]["parameters"]["ransac_seed"] == 7
    assert sorted(Path(path).name for path in document["written"].values()) == [
        "T_phantom_from_image.json",
        "result.json",
    ]
    assert document["T_phantom_from_image"] == _load(out / "T_phantom_from_image.json")


def test_too_few_points_end_with_exit_code_three_and_a_written_record(
    observation: Path, manifests_dir: Path, tmp_path: Path, cli: Callable[..., Any]
) -> None:
    annotation = _load(_annotation(observation))
    annotation["fiducials"] = annotation["fiducials"][:2]
    few = tmp_path / "few.json"
    few.write_text(json.dumps(annotation), encoding="utf-8")
    out = tmp_path / "points"
    outcome = cli(
        "register", "points", str(few), str(manifests_dir / "phantom_default.json"),
        "--out", str(out),
    )  # fmt: skip
    assert outcome.code == 3
    assert "status:     insufficient_data" in outcome.stdout
    first, second = outcome.stderr.splitlines()
    assert first.startswith("error: [")
    assert second.startswith("action: ")
    assert _load(out / "result.json")["status"] == "insufficient_data"
    assert not (out / "T_phantom_from_image.json").exists()


def test_a_tight_error_limit_is_reported_as_not_valid_in_json(
    observation: Path, manifests_dir: Path, tmp_path: Path, cli: Callable[..., Any]
) -> None:
    outcome = cli(
        "register", "points", str(_annotation(observation)),
        str(manifests_dir / "phantom_default.json"),
        "--out", str(tmp_path / "points"), "--max-fre-m", "0.00001", "--json",
    )  # fmt: skip
    assert outcome.code == 3
    document = outcome.json()
    assert document["valid"] is False
    assert document["status"] == "excessive_residual"
    assert document["error"]["code"] == "REGISTRATION_QUALITY_FAILED"
    assert document["T_phantom_from_image"]["valid"] is False


def test_a_points_file_without_fiducials_is_an_input_error(
    manifests_dir: Path, tmp_path: Path, cli: Callable[..., Any]
) -> None:
    empty = tmp_path / "empty.json"
    empty.write_text("{}", encoding="utf-8")
    outcome = cli("register", "points", str(empty), str(manifests_dir / "phantom_default.json"))
    assert outcome.code == 1
    assert outcome.stderr.startswith("error: [INVALID_INPUT]")
    assert "fiducials" in outcome.stderr


def test_unreadable_point_files_are_reported(tmp_path: Path) -> None:
    with pytest.raises(CortexNavError) as missing:
        read_image_fiducials(tmp_path / "absent.json")
    assert missing.value.code is ErrorCode.NOT_FOUND
    broken = tmp_path / "broken.json"
    broken.write_text("{ not json", encoding="utf-8")
    with pytest.raises(CortexNavError) as invalid:
        read_phantom_fiducials(broken)
    assert invalid.value.code is ErrorCode.INVALID_INPUT


def test_a_fiducial_with_a_bad_field_names_the_field(
    observation: Path, manifests_dir: Path, tmp_path: Path, cli: Callable[..., Any]
) -> None:
    annotation = _load(_annotation(observation))
    annotation["fiducials"][0]["position_m"] = [0.0, 1.0]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(annotation), encoding="utf-8")
    outcome = cli("register", "points", str(bad), str(manifests_dir / "phantom_default.json"))
    assert outcome.code == 1
    assert outcome.stderr.startswith("error: [INVALID_INPUT]")
    assert "position_m" in outcome.stderr


@pytest.mark.slow
def test_images_are_registered_and_every_output_is_written(
    observation: Path, tmp_path: Path, cli: Callable[..., Any]
) -> None:
    fixed = observation / "images" / "phantom_t1.nii.gz"
    moving = observation / "images" / "phantom_t2.nii.gz"
    out = tmp_path / "images"
    outcome = cli("register", "images", str(fixed), str(moving), "--out", str(out), "--json")
    assert outcome.code == 0, outcome.stderr + outcome.stdout
    document = outcome.json()
    assert document["valid"] is True
    assert sorted(path.name for path in out.iterdir()) == [
        "T_image_moving_from_image_reference.json",
        "T_image_moving_from_image_reference_lps_mm.tfm",
        "T_image_reference_from_image_moving.json",
        "moving_on_fixed_grid.nii.gz",
        "overlay_checkerboard.png",
        "overlay_difference.png",
        "processing_configuration.json",
        "result.json",
    ]
    forward = Transform.model_validate(_load(out / "T_image_moving_from_image_reference.json"))
    backward = Transform.model_validate(_load(out / "T_image_reference_from_image_moving.json"))
    assert (forward.parent_frame, forward.child_frame) == ("image_moving:moving", "image_reference")
    assert (backward.parent_frame, backward.child_frame) == (
        "image_reference",
        "image_moving:moving",
    )
    np.testing.assert_allclose(
        np.asarray(forward.matrix) @ np.asarray(backward.matrix), np.eye(4), atol=1e-9
    )
    # The phantom was displaced by a few millimetres and degrees between the two images, so
    # the estimate is a real motion, and registering reduces the image difference.
    assert np.linalg.norm(np.asarray(forward.matrix)[:3, 3]) > 0.003
    overlays = document["overlays"]
    assert overlays["mean_abs_difference_after"] < overlays["mean_abs_difference_before"]
    for name in ("overlay_checkerboard.png", "overlay_difference.png"):
        assert (out / name).read_bytes().startswith(PNG_SIGNATURE)
    resampled = import_volume(out / "moving_on_fixed_grid.nii.gz")
    reference = import_volume(fixed)
    assert resampled.shape_ijk == reference.shape_ijk
    np.testing.assert_allclose(
        resampled.affine_ras_m_from_voxel, reference.affine_ras_m_from_voxel, atol=1e-7
    )
    assert document["fixed_content_hash"] == reference.content_hash
    assert (
        (out / "T_image_moving_from_image_reference_lps_mm.tfm")
        .read_text(encoding="utf-8")
        .startswith("#Insight Transform File")
    )


def test_images_with_a_missing_file_fail_before_anything_is_written(
    observation: Path, tmp_path: Path, cli: Callable[..., Any]
) -> None:
    out = tmp_path / "images"
    outcome = cli(
        "register", "images", str(observation / "images" / "phantom_t1.nii.gz"),
        str(tmp_path / "absent.nii.gz"), "--out", str(out),
    )  # fmt: skip
    assert outcome.code == 1
    assert outcome.stderr.startswith("error: [NOT_FOUND]")
    assert not out.exists()


def test_images_reject_levels_that_are_not_numbers(
    observation: Path, tmp_path: Path, cli: Callable[..., Any]
) -> None:
    image = str(observation / "images" / "phantom_t1.nii.gz")
    outcome = cli(
        "register", "images", image, image, "--out", str(tmp_path / "images"),
        "--shrink-factors", "four,two",
    )  # fmt: skip
    assert outcome.code == 1
    assert outcome.stderr.startswith("error: [INVALID_INPUT]")
    assert "--shrink-factors" in outcome.stderr
