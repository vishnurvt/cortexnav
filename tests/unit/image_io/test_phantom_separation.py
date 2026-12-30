"""Observation and oracle stay apart: nothing the application may read contains truth, and
no application code reads the oracle."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
import pytest

import mri_robot_core
from mri_robot_core.phantom import default_image_config_path
from mri_robot_core.phantom_spec import default_phantom_spec_path

REPOSITORY = Path(mri_robot_core.__file__).resolve().parents[2]


def _numbers(value: Any) -> list[float]:
    """Every number in a JSON document, in order."""
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, dict):
        return [number for item in value.values() for number in _numbers(item)]
    if isinstance(value, list):
        return [number for item in value for number in _numbers(item)]
    return []


def _contains_run(haystack: list[float], needle: list[float], tolerance: float) -> bool:
    """True when ``needle`` occurs in ``haystack`` as consecutive numbers."""
    stack, wanted = np.array(haystack), np.array(needle)
    if len(stack) < len(wanted):
        return False
    windows = np.lib.stride_tricks.sliding_window_view(stack, len(wanted))
    return bool(np.any(np.all(np.abs(windows - wanted) <= tolerance, axis=1)))


def _truth_vectors(oracle: dict[str, Any]) -> dict[str, list[float]]:
    """The oracle's secrets as runs of numbers: rotations, translations, true positions and
    the errors added to the annotations."""
    vectors: dict[str, list[float]] = {}
    for name, record in oracle["transforms"].items():
        matrix = np.array(record["matrix"])
        for row in range(3):
            vectors[f"{name} rotation row {row}"] = list(matrix[row, :3])
        vectors[f"{name} translation"] = list(matrix[:3, 3])
    for volume_id, truth in oracle["volumes"].items():
        for key in ("fiducial_positions_m", "target_positions_m"):
            for point_id, position in truth[key].items():
                vectors[f"{volume_id} {key} {point_id}"] = position
        for key in ("fiducial_annotation_errors_m", "target_annotation_errors_m"):
            for point_id, error in truth[key].items():
                vectors[f"{volume_id} {key} {point_id}"] = error
    config = oracle["generation_config"]
    for name in ("T_image_reference_from_phantom", "T_image_moving_from_image_reference"):
        vectors[f"config {name} angles"] = config[name]["rotation_euler_xyz_rad"]
        vectors[f"config {name} translation"] = config[name]["translation_m"]
    return vectors


def test_observation_and_oracle_are_separate_folders(phantom_dataset: Any) -> None:
    root = phantom_dataset.root
    assert sorted(path.name for path in root.iterdir()) == ["observation", "oracle"]
    assert [path.name for path in (root / "oracle").iterdir()] == ["truth.json"]
    assert not list((root / "observation").rglob("*truth*"))
    assert not list((root / "observation").rglob("*oracle*"))


def test_truth_vectors_cover_what_must_stay_secret(oracle: dict[str, Any]) -> None:
    vectors = _truth_vectors(oracle)
    assert len(vectors) == 5 * 4 + 2 * 36 * 2 + 4
    # The detector finds a secret when it is there.
    text = json.dumps({"a": [1.0, *vectors["T_image_reference_from_phantom translation"], 2.0]})
    assert _contains_run(
        _numbers(json.loads(text)), vectors["T_image_reference_from_phantom translation"], 1e-9
    )


@pytest.mark.gate
def test_observation_json_holds_no_truth(phantom_dataset: Any, oracle: dict[str, Any]) -> None:
    vectors = _truth_vectors(oracle)
    documents = sorted(phantom_dataset.observation_dir.rglob("*.json"))
    assert len(documents) == 4
    for path in documents:
        text = path.read_text("utf-8")
        numbers = _numbers(json.loads(text))
        for name, vector in vectors.items():
            assert not _contains_run(numbers, vector, 1e-7), f"{path.name} contains {name}"
        for word in ("oracle", "truth", "T_image_reference_from_phantom", "T_image_moving_from"):
            assert word not in text, f"{path.name} mentions {word}"


@pytest.mark.gate
def test_observation_images_hold_no_truth_in_their_headers(
    phantom_dataset: Any, oracle: dict[str, Any]
) -> None:
    """Image headers hold the grid geometry, which is observable, and nothing else."""
    vectors = _truth_vectors(oracle)
    for path in sorted(phantom_dataset.observation_dir.rglob("IM0001.dcm")):
        dataset = pydicom.dcmread(path, stop_before_pixels=True)
        numbers = []
        for element in dataset:
            if element.VR in ("DS", "FD", "FL", "IS"):
                values = element.value if element.VM > 1 else [element.value]
                numbers.extend(float(v) for v in values)
        scaled = [*numbers, *(n / 1000.0 for n in numbers), *(-n / 1000.0 for n in numbers)]
        for name, vector in vectors.items():
            assert not _contains_run(scaled, vector, 1e-7), f"{path} contains {name}"
        text = " ".join(
            str(element.value) for element in dataset if element.VR in ("LO", "LT", "SH")
        )
        assert "oracle" not in text.lower()


def test_annotations_differ_from_the_truth(phantom_dataset: Any, oracle: dict[str, Any]) -> None:
    for entry in phantom_dataset.image_manifest["volumes"]:
        document = json.loads(
            (phantom_dataset.observation_dir / entry["annotations"]).read_text("utf-8")
        )
        truth = oracle["volumes"][entry["volume_id"]]["fiducial_positions_m"]
        for item in document["fiducials"]:
            distance = np.linalg.norm(np.array(item["position_m"]) - np.array(truth[item["id"]]))
            assert 1e-5 < distance < 0.002


def test_phantom_design_in_the_observation_is_the_plain_design(phantom_dataset: Any) -> None:
    written = json.loads(
        (phantom_dataset.observation_dir / "phantom_design.json").read_text("utf-8")
    )
    source = json.loads(default_phantom_spec_path().read_text("utf-8"))
    assert written == source


def test_generator_returns_no_truth(phantom_dataset: Any, oracle: dict[str, Any]) -> None:
    vectors = _truth_vectors(oracle)
    numbers = _numbers(phantom_dataset.image_manifest)
    for name, vector in vectors.items():
        assert not _contains_run(numbers, vector, 1e-7), name
    fields = set(vars(phantom_dataset))
    assert fields == {
        "root",
        "observation_dir",
        "oracle_dir",
        "image_manifest_path",
        "image_manifest",
    }


# --------------------------------------------------------------------------------------
# Who may read ground truth
# --------------------------------------------------------------------------------------

_ORACLE_WORDS = re.compile(
    r"truth\.json|ORACLE_DIRNAME|ORACLE_SCHEMA|oracle_dir|load_image_config|"
    r"default_image_config_path|image_phantom_default|PhantomImageConfig"
)
"""Names through which ground truth can be reached: the oracle folder and file, and the
generation manifest that holds the true poses."""


def _python_files(folder: Path) -> list[Path]:
    return sorted(path for path in folder.rglob("*.py") if "__pycache__" not in path.parts)


def test_only_the_generator_touches_the_oracle_in_application_code() -> None:
    package = REPOSITORY / "src" / "mri_robot_core"
    files = _python_files(package)
    assert package / "phantom.py" in files
    offenders = [
        path.relative_to(REPOSITORY).as_posix()
        for path in files
        if path.name != "phantom.py" and _ORACLE_WORDS.search(path.read_text("utf-8"))
    ]
    assert offenders == []


def test_slicer_module_does_not_touch_the_oracle() -> None:
    slicer = REPOSITORY / "slicer"
    files = _python_files(slicer) if slicer.is_dir() else []
    offenders = [
        path.relative_to(REPOSITORY).as_posix()
        for path in files
        if _ORACLE_WORDS.search(path.read_text("utf-8"))
    ]
    assert offenders == []


def test_generator_writes_the_oracle_and_never_reads_it() -> None:
    source = (REPOSITORY / "src" / "mri_robot_core" / "phantom.py").read_text("utf-8")
    assert 'oracle / "truth.json"' in source
    for reading in ("read_text", "json.load(", "open("):
        for line in source.splitlines():
            if reading in line:
                assert "oracle" not in line.lower(), line
                assert "truth" not in line.lower(), line


def test_generation_manifest_is_an_oracle_document() -> None:
    """The manifest that drives generation holds the true poses, and says so."""
    document = json.loads(default_image_config_path().read_text("utf-8"))
    assert "T_image_reference_from_phantom" in document
    assert "ground truth" in document["description"]
    assert "application code never reads this file" in document["description"]
