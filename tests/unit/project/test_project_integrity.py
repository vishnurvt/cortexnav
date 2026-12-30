"""Opening a project whose artifacts are missing or damaged, and opening a moved project."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.project import (
    MANIFEST_FILE,
    ArtifactProblem,
    ProjectStore,
    VerifyMode,
)


def _flip_last_byte(path: Path) -> None:
    """Damage a file without changing its size."""
    os.chmod(path, 0o644)
    data = bytearray(path.read_bytes())
    data[-1] ^= 0x5A
    path.write_bytes(bytes(data))


@pytest.mark.failure_scenario
class TestMissingAndCorruptedArtifacts:
    def test_a_missing_artifact_is_reported_with_its_dependants(self, populated: Any) -> None:
        directory = populated.store.directory
        (directory / populated.volume_artifact.relative_path).unlink()

        store = ProjectStore.open(directory)

        report = store.integrity
        assert not report.ok
        assert report.artifact_count == 5
        assert len(report.issues) == 1
        issue = report.issues[0]
        assert issue.artifact_id == populated.volume_artifact.id
        assert issue.relative_path == populated.volume_artifact.relative_path
        assert issue.problem is ArtifactProblem.MISSING
        assert issue.code is ErrorCode.ARTIFACT_MISSING
        assert issue.dependants == ("volume:vol_fixed",)
        assert issue.expected_sha256 == populated.volume_artifact.sha256
        assert issue.actual_sha256 is None
        assert populated.volume_artifact.relative_path in issue.message
        assert report.unavailable_objects == ("volume:vol_fixed",)

        # The project opened as a whole; everything else is intact and usable.
        assert store.manifest == populated.store.manifest
        assert not store.is_available("volume:vol_fixed")
        assert store.is_available("volume:vol_moving")
        assert store.is_available("target:T-left")
        assert store.artifact_path(populated.moving_artifact.id).is_file()
        assert not store.lineage("volume:vol_fixed").available
        with pytest.raises(CortexNavError) as raised:
            store.artifact_path(populated.volume_artifact.id)
        assert raised.value.code is ErrorCode.ARTIFACT_MISSING
        assert raised.value.affected == f"artifact:{populated.volume_artifact.id}"

    def test_a_corrupted_artifact_is_found_by_its_hash(self, populated: Any) -> None:
        directory = populated.store.directory
        path = directory / populated.resampled_artifact.relative_path
        _flip_last_byte(path)

        store = ProjectStore.open(directory, verify=VerifyMode.HASH)

        assert len(store.integrity.issues) == 1
        issue = store.integrity.issues[0]
        assert issue.problem is ArtifactProblem.HASH_MISMATCH
        assert issue.code is ErrorCode.ARTIFACT_CORRUPTED
        assert issue.dependants == ("image_registration:reg-images",)
        assert issue.actual_sha256 is not None
        assert issue.actual_sha256 != issue.expected_sha256
        assert issue.actual_size_bytes == issue.expected_size_bytes
        assert store.integrity.unavailable_objects == ("image_registration:reg-images",)
        with pytest.raises(CortexNavError) as raised:
            store.read_artifact(populated.resampled_artifact.id)
        assert raised.value.code is ErrorCode.ARTIFACT_CORRUPTED
        assert raised.value.details["actual_sha256"] == issue.actual_sha256

    def test_a_presence_check_does_not_read_content_but_sees_a_wrong_size(
        self, populated: Any
    ) -> None:
        directory = populated.store.directory
        same_size = directory / populated.resampled_artifact.relative_path
        _flip_last_byte(same_size)
        truncated = directory / populated.report_artifact.relative_path
        os.chmod(truncated, 0o644)
        truncated.write_bytes(truncated.read_bytes()[:-3])

        store = ProjectStore.open(directory, verify=VerifyMode.PRESENCE)

        assert [issue.artifact_id for issue in store.integrity.issues] == [
            populated.report_artifact.id
        ]
        issue = store.integrity.issues[0]
        assert issue.problem is ArtifactProblem.SIZE_MISMATCH
        assert issue.code is ErrorCode.ARTIFACT_CORRUPTED
        assert issue.actual_size_bytes == issue.expected_size_bytes - 3
        assert issue.dependants == ("report:report-1",)
        full = store.verify(VerifyMode.HASH)
        assert {item.artifact_id for item in full.issues} == {
            populated.report_artifact.id,
            populated.resampled_artifact.id,
        }
        assert store.integrity is full

    def test_every_problem_is_listed_individually(self, populated: Any) -> None:
        directory = populated.store.directory
        (directory / populated.trajectory_artifact.relative_path).unlink()
        (directory / populated.moving_artifact.relative_path).unlink()
        _flip_last_byte(directory / populated.volume_artifact.relative_path)

        store = ProjectStore.open(directory)

        by_artifact = {issue.artifact_id: issue for issue in store.integrity.issues}
        assert set(by_artifact) == {
            populated.trajectory_artifact.id,
            populated.moving_artifact.id,
            populated.volume_artifact.id,
        }
        assert by_artifact[populated.trajectory_artifact.id].problem is ArtifactProblem.MISSING
        assert by_artifact[populated.trajectory_artifact.id].dependants == ("robot_plan:plan-1",)
        assert by_artifact[populated.moving_artifact.id].problem is ArtifactProblem.MISSING
        assert by_artifact[populated.moving_artifact.id].dependants == ("volume:vol_moving",)
        assert by_artifact[populated.volume_artifact.id].problem is ArtifactProblem.HASH_MISMATCH
        assert by_artifact[populated.volume_artifact.id].dependants == ("volume:vol_fixed",)
        assert set(store.integrity.unavailable_objects) == {
            "robot_plan:plan-1",
            "volume:vol_moving",
            "volume:vol_fixed",
        }
        assert store.is_available("report:report-1")
        assert store.is_available("image_registration:reg-images")

    def test_an_artifact_named_in_recorded_lineage_makes_that_object_unavailable(
        self, populated: Any
    ) -> None:
        store: ProjectStore = populated.store
        store.apply(
            lambda editor: editor.record_lineage(
                "transform:T-phantom-from-image",
                input_revisions={"fiducials": 1},
                parameters={"method": "weighted_least_squares"},
                job_id="job_pointreg",
                artifact_ids=[populated.report_artifact.id],
            )
        )
        (store.directory / populated.report_artifact.relative_path).unlink()
        reopened = ProjectStore.open(store.directory)
        assert reopened.integrity.issues[0].dependants == (
            "report:report-1",
            "transform:T-phantom-from-image",
        )
        assert not reopened.is_available("transform:T-phantom-from-image")

    def test_no_check_reports_nothing(self, populated: Any) -> None:
        directory = populated.store.directory
        (directory / populated.volume_artifact.relative_path).unlink()
        store = ProjectStore.open(directory, verify=VerifyMode.NONE)
        assert store.integrity.ok
        assert store.integrity.mode is VerifyMode.NONE
        assert not store.verify(VerifyMode.PRESENCE).ok

    def test_a_sound_project_reports_no_issues(self, populated: Any) -> None:
        store = ProjectStore.open(populated.store.directory)
        assert store.integrity.ok
        assert store.integrity.issues == ()
        assert store.integrity.unavailable_objects == ()
        assert store.integrity.artifact_count == len(store.manifest.artifacts) == 5


class TestRelocation:
    def test_a_copied_project_opens_somewhere_else(self, populated: Any, tmp_path: Path) -> None:
        original = populated.store.directory
        manifest = populated.store.manifest
        destination = tmp_path / "another machine" / "copied study"
        shutil.copytree(original, destination)
        shutil.rmtree(original)

        moved = ProjectStore.open(destination)

        assert moved.integrity.ok
        assert moved.manifest == manifest
        path = moved.artifact_path(populated.volume_artifact.id)
        assert destination in path.parents
        assert moved.read_artifact(populated.volume_artifact.id) == path.read_bytes()
        # Edits keep working in the new place.
        moved.apply(lambda editor: editor.rename("Moved study"))
        assert ProjectStore.open(destination).manifest.name == "Moved study"

    def test_the_manifest_holds_no_absolute_path(self, populated: Any) -> None:
        text = (populated.store.directory / MANIFEST_FILE).read_text(encoding="utf-8")
        assert str(populated.store.directory) not in text
        assert str(populated.store.directory.parent) not in text
        for ref in populated.store.manifest.artifacts.values():
            assert not ref.relative_path.startswith("/")
            assert "\\" not in ref.relative_path

    def test_a_copy_that_lost_a_file_says_exactly_which(
        self, populated: Any, tmp_path: Path
    ) -> None:
        destination = tmp_path / "partial copy"
        lost = populated.report_artifact.relative_path
        shutil.copytree(
            populated.store.directory,
            destination,
            ignore=lambda folder, names: [name for name in names if lost.endswith(name)],
        )
        moved = ProjectStore.open(destination)
        assert [issue.relative_path for issue in moved.integrity.issues] == [lost]
        assert moved.integrity.issues[0].dependants == ("report:report-1",)
