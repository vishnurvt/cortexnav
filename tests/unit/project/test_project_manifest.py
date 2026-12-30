"""The manifest: creation, round trip, structural rules and schema migration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import mri_robot_core.project as project_module
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import ArtifactRef
from mri_robot_core.project import (
    COLLECTION_NAMES,
    MANIFEST_BACKUP_FILE,
    MANIFEST_FILE,
    MANIFEST_SCHEMA_VERSION,
    TRACKING_KEY,
    ProjectManifest,
    ProjectStore,
    VerifyMode,
    migrate_manifest,
    read_project,
)

UTC = "2026-03-01T12:00:00.250000Z"
SHA = "3f" + "a1" * 31


def _empty_manifest(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "project_id": "prj_unit",
        "name": "Phantom study",
        "created_utc": UTC,
        "updated_utc": UTC,
        "collection_revisions": dict.fromkeys((*COLLECTION_NAMES, TRACKING_KEY), 0),
    }
    base.update(overrides)
    return base


class TestCreateAndOpen:
    def test_create_writes_the_layout(self, store: ProjectStore) -> None:
        directory = store.directory
        assert (directory / MANIFEST_FILE).is_file()
        assert (directory / "artifacts").is_dir()
        assert (directory / "tmp").is_dir()
        on_disk = json.loads((directory / MANIFEST_FILE).read_text(encoding="utf-8"))
        assert on_disk["schema_version"] == MANIFEST_SCHEMA_VERSION
        assert on_disk["project_id"] == "prj_unit"
        assert on_disk["generation"] == 0
        assert set(on_disk["collection_revisions"]) == {*COLLECTION_NAMES, TRACKING_KEY}

    def test_an_assigned_project_id_is_a_valid_identifier(self, tmp_path: Path) -> None:
        first = ProjectStore.create(tmp_path / "a", name="One")
        second = ProjectStore.create(tmp_path / "b", name="Two")
        assert first.project_id.startswith("prj_")
        assert first.project_id != second.project_id

    def test_create_refuses_a_directory_with_files(self, tmp_path: Path) -> None:
        (tmp_path / "notes.txt").write_text("keep me")
        with pytest.raises(CortexNavError) as raised:
            ProjectStore.create(tmp_path, name="Study")
        assert raised.value.code is ErrorCode.INVALID_STATE
        assert (tmp_path / "notes.txt").read_text() == "keep me"
        assert not (tmp_path / MANIFEST_FILE).exists()

    def test_create_rejects_an_invalid_id(self, tmp_path: Path) -> None:
        with pytest.raises(CortexNavError) as raised:
            ProjectStore.create(tmp_path / "x", name="Study", project_id="has space")
        assert raised.value.code is ErrorCode.INVALID_INPUT
        assert not (tmp_path / "x").exists()

    def test_open_of_a_directory_without_a_manifest_is_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(CortexNavError) as raised:
            ProjectStore.open(tmp_path)
        assert raised.value.code is ErrorCode.NOT_FOUND
        assert raised.value.affected == "project_directory"

    def test_round_trip_of_a_full_project(self, populated: Any) -> None:
        manifest = populated.store.manifest
        assert all(count >= 1 for name, count in manifest.counts().items()), manifest.counts()
        reopened = ProjectStore.open(populated.store.directory)
        assert reopened.manifest == manifest
        assert reopened.integrity.ok
        assert reopened.integrity.mode is VerifyMode.HASH
        again = ProjectManifest.model_validate_json(manifest.model_dump_json())
        assert again == manifest

    def test_read_project_gives_the_same_manifest_and_writes_nothing(self, populated: Any) -> None:
        directory = populated.store.directory
        before = {path: path.stat().st_mtime_ns for path in directory.rglob("*")}
        snapshot = read_project(directory)
        assert snapshot.manifest == populated.store.manifest
        assert {path: path.stat().st_mtime_ns for path in directory.rglob("*")} == before
        path = snapshot.artifact_path(populated.volume_artifact.id)
        assert path == directory / populated.volume_artifact.relative_path


class TestStructuralRules:
    def test_a_path_under_tmp_can_never_be_referenced(self) -> None:
        reference = ArtifactRef(
            id="art_partial",
            sha256=SHA,
            relative_path="tmp/jobs/job_1/partial.npy",
            size_bytes=10,
            media_type="application/x-npy",
            created_utc=UTC,
        )
        with pytest.raises(ValidationError, match="a committed artifact lives at"):
            ProjectManifest.model_validate(
                _empty_manifest(artifacts={"art_partial": reference.model_dump()})
            )

    def test_an_artifact_path_must_carry_its_own_hash(self) -> None:
        other = "7c" + "0b" * 31
        reference = {
            "id": "art_1",
            "sha256": SHA,
            "relative_path": f"artifacts/7c/{other}.npy",
            "size_bytes": 10,
            "media_type": "application/x-npy",
            "created_utc": UTC,
        }
        with pytest.raises(ValidationError, match="for its own hash"):
            ProjectManifest.model_validate(_empty_manifest(artifacts={"art_1": reference}))

    def test_a_reference_to_an_unindexed_artifact_is_rejected(self, populated: Any) -> None:
        data = populated.store.manifest.model_dump(mode="json")
        del data["artifacts"][populated.report_artifact.id]
        with pytest.raises(ValidationError, match="not in the artifact index"):
            ProjectManifest.model_validate_json(json.dumps(data))

    def test_object_revisions_must_match_the_objects(self, populated: Any) -> None:
        data = populated.store.manifest.model_dump(mode="json")
        data["object_revisions"]["target:T-left"] = 4
        with pytest.raises(ValidationError, match="object_revisions says 4"):
            ProjectManifest.model_validate_json(json.dumps(data))

    def test_collection_revision_keys_are_fixed(self) -> None:
        revisions = dict.fromkeys(COLLECTION_NAMES, 0)
        with pytest.raises(ValidationError, match="collection_revisions must have exactly"):
            ProjectManifest.model_validate(_empty_manifest(collection_revisions=revisions))

    def test_unknown_fields_are_rejected(self) -> None:
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            ProjectManifest.model_validate(_empty_manifest(surprise=1))


class TestMigration:
    def test_a_current_manifest_passes_through(self) -> None:
        raw = _empty_manifest()
        migrated, applied = migrate_manifest(raw)
        assert migrated == raw
        assert applied == ()

    def test_a_newer_schema_is_refused_with_both_versions(self) -> None:
        with pytest.raises(CortexNavError) as raised:
            migrate_manifest(_empty_manifest(schema_version=MANIFEST_SCHEMA_VERSION + 3))
        error = raised.value
        assert error.code is ErrorCode.INVALID_INPUT
        assert not error.recoverable
        assert "newer CortexNav" in error.message
        assert error.details == {
            "schema_version": MANIFEST_SCHEMA_VERSION + 3,
            "supported_schema_version": MANIFEST_SCHEMA_VERSION,
        }

    @pytest.mark.parametrize("version", [None, "1", 0, -2, True, 1.0])
    def test_a_missing_or_malformed_version_is_refused(self, version: object) -> None:
        raw = _empty_manifest()
        if version is None:
            del raw["schema_version"]
        else:
            raw["schema_version"] = version
        with pytest.raises(CortexNavError, match="does not state a schema version"):
            migrate_manifest(raw)

    def test_steps_run_in_order_one_version_at_a_time(self) -> None:
        calls: list[int] = []

        def one_to_two(manifest: dict[str, Any]) -> dict[str, Any]:
            calls.append(1)
            manifest["title"] = manifest.pop("name")
            manifest["schema_version"] = 2
            return manifest

        def two_to_three(manifest: dict[str, Any]) -> dict[str, Any]:
            calls.append(2)
            manifest["title"] = manifest["title"].upper()
            manifest["schema_version"] = 3
            return manifest

        raw = {"schema_version": 1, "name": "Phantom study"}
        migrated, applied = migrate_manifest(
            raw, target_version=3, steps={1: one_to_two, 2: two_to_three}
        )
        assert calls == [1, 2]
        assert applied == (1, 2)
        assert migrated == {"schema_version": 3, "title": "PHANTOM STUDY"}
        assert raw == {"schema_version": 1, "name": "Phantom study"}, "the input is not mutated"

    def test_a_missing_step_is_reported(self) -> None:
        with pytest.raises(CortexNavError, match="no migration step from it"):
            migrate_manifest({"schema_version": 1}, target_version=3, steps={2: dict})

    def test_a_step_that_does_not_advance_is_reported(self) -> None:
        with pytest.raises(CortexNavError, match="must produce schema 2"):
            migrate_manifest({"schema_version": 1}, target_version=2, steps={1: dict})

    def test_open_refuses_a_newer_project_and_leaves_it_untouched(
        self, store: ProjectStore
    ) -> None:
        path = store.directory / MANIFEST_FILE
        data = json.loads(path.read_text(encoding="utf-8"))
        data["schema_version"] = MANIFEST_SCHEMA_VERSION + 1
        data["field_from_the_future"] = {"x": 1}
        text = json.dumps(data)
        path.write_text(text, encoding="utf-8")
        with pytest.raises(CortexNavError) as raised:
            ProjectStore.open(store.directory)
        assert raised.value.code is ErrorCode.INVALID_INPUT
        assert f"schema {MANIFEST_SCHEMA_VERSION + 1}" in raised.value.message
        assert path.read_text(encoding="utf-8") == text

    def test_open_migrates_an_older_project_and_keeps_the_original(
        self, populated: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Today's schema, opened by an installation whose schema is one step newer."""
        directory = populated.store.directory
        original_text = (directory / MANIFEST_FILE).read_text(encoding="utf-8")
        original = populated.store.manifest
        newer = MANIFEST_SCHEMA_VERSION + 1

        def step(manifest: dict[str, Any]) -> dict[str, Any]:
            manifest["schema_version"] = newer
            manifest["name"] = manifest["name"] + " (migrated)"
            return manifest

        monkeypatch.setattr(project_module, "MANIFEST_SCHEMA_VERSION", newer)
        monkeypatch.setattr(project_module, "_MIGRATIONS", {MANIFEST_SCHEMA_VERSION: step})
        opened = ProjectStore.open(directory)

        assert opened.manifest.schema_version == newer
        assert opened.manifest.name == "Phantom study (migrated)"
        assert opened.manifest.targets == original.targets
        assert opened.integrity.migrated_from_schema == MANIFEST_SCHEMA_VERSION
        assert opened.integrity.ok
        kept = directory / f"manifest.schema-{MANIFEST_SCHEMA_VERSION}.json"
        assert kept.read_text(encoding="utf-8") == original_text
        on_disk = json.loads((directory / MANIFEST_FILE).read_text(encoding="utf-8"))
        assert on_disk["schema_version"] == newer
        again = ProjectStore.open(directory)
        assert again.integrity.migrated_from_schema is None
        assert again.manifest == opened.manifest


class TestUnreadableManifest:
    def test_the_previous_generation_is_restored_and_reported(self, store: ProjectStore) -> None:
        store.apply(lambda editor: editor.rename("Second name"))
        previous = json.loads((store.directory / MANIFEST_BACKUP_FILE).read_text(encoding="utf-8"))
        assert previous["name"] == "Phantom study"
        (store.directory / MANIFEST_FILE).write_bytes(b'{"schema_version": 1, "proj')

        opened = ProjectStore.open(store.directory)

        assert opened.integrity.recovered_from_backup
        assert opened.manifest.name == "Phantom study"
        assert opened.manifest.generation == 0
        kept = store.directory / f"{MANIFEST_FILE}.unreadable"
        assert kept.read_bytes() == b'{"schema_version": 1, "proj'
        assert json.loads((store.directory / MANIFEST_FILE).read_text(encoding="utf-8")) == previous
        assert (
            json.loads((store.directory / MANIFEST_BACKUP_FILE).read_text(encoding="utf-8"))
            == previous
        ), "the only good copy is not replaced by the unreadable file"
        assert not ProjectStore.open(store.directory).integrity.recovered_from_backup

    def test_a_missing_manifest_falls_back_to_the_backup(self, store: ProjectStore) -> None:
        store.apply(lambda editor: editor.rename("Second name"))
        (store.directory / MANIFEST_FILE).unlink()
        opened = ProjectStore.open(store.directory)
        assert opened.integrity.recovered_from_backup
        assert opened.manifest.name == "Phantom study"

    def test_without_a_backup_the_error_says_so(self, store: ProjectStore) -> None:
        (store.directory / MANIFEST_FILE).write_bytes(b"\x00\xff not json")
        with pytest.raises(CortexNavError, match="no usable backup"):
            ProjectStore.open(store.directory)

    def test_a_decodable_but_invalid_manifest_is_an_error_not_a_rollback(
        self, store: ProjectStore
    ) -> None:
        store.apply(lambda editor: editor.rename("Second name"))
        path = store.directory / MANIFEST_FILE
        data = json.loads(path.read_text(encoding="utf-8"))
        data["generation"] = -5
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(CortexNavError) as raised:
            ProjectStore.open(store.directory)
        assert raised.value.code is ErrorCode.INVALID_INPUT
        assert "generation" in raised.value.message
