"""Artifacts: content addressing, hashing while writing, immutability and commit rules."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path
from typing import Any

import pytest

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.project import (
    ProjectStore,
    VerifyMode,
    artifact_relative_path,
    job_temp_dir,
    stage_file,
)

PAYLOAD = bytes(range(256)) * 37 + b"asymmetric tail"


def _files_under(directory: Path) -> list[str]:
    return sorted(
        str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file()
    )


class TestCommit:
    def test_an_artifact_lands_at_its_content_address(self, store: ProjectStore) -> None:
        expected = hashlib.sha256(PAYLOAD).hexdigest()
        ref = store.add_artifact(
            PAYLOAD, extension="nii.gz", media_type="application/gzip", produced_by_job_id="job_7"
        )
        assert ref.sha256 == expected
        assert ref.relative_path == f"artifacts/{expected[:2]}/{expected}.nii.gz"
        assert ref.relative_path == artifact_relative_path(expected, "nii.gz")
        assert ref.size_bytes == len(PAYLOAD)
        assert ref.media_type == "application/gzip"
        assert ref.produced_by_job_id == "job_7"
        assert ref.id == f"art_{expected[:16]}"
        path = store.directory / ref.relative_path
        assert path.read_bytes() == PAYLOAD
        assert store.manifest.artifacts[ref.id] == ref
        assert store.artifact_path(ref.id) == path
        assert store.read_artifact(ref.id) == PAYLOAD
        assert _files_under(store.temp_root) == [], "nothing is left in tmp/"

    def test_a_committed_artifact_is_read_only(self, store: ProjectStore) -> None:
        ref = store.add_artifact(PAYLOAD, extension="bin", media_type="application/octet-stream")
        mode = stat.S_IMODE((store.directory / ref.relative_path).stat().st_mode)
        assert mode & 0o222 == 0, f"mode is {oct(mode)}"
        assert mode & 0o444 == 0o444

    def test_the_writer_hashes_while_it_writes(self, store: ProjectStore) -> None:
        chunks = [PAYLOAD[:1000], PAYLOAD[1000:1003], b"", PAYLOAD[1003:]]
        with store.artifact_writer(
            extension="bin", media_type="application/octet-stream"
        ) as writer:
            for chunk in chunks:
                assert writer.write(chunk) == len(chunk)
        staged = writer.finish()
        assert staged.sha256 == hashlib.sha256(PAYLOAD).hexdigest()
        assert staged.size_bytes == len(PAYLOAD)
        assert staged.path.parent.parent == store.temp_root
        assert staged.path.read_bytes() == PAYLOAD
        assert store.manifest.artifacts == {}, "staging alone references nothing"

    def test_a_writer_left_through_an_exception_deletes_its_partial_file(
        self, store: ProjectStore
    ) -> None:
        writer = store.artifact_writer(extension="bin", media_type="application/octet-stream")

        def write_half_then_die() -> None:
            with writer:
                writer.write(PAYLOAD[:500])
                raise RuntimeError("worker died")

        with pytest.raises(RuntimeError, match="worker died"):
            write_half_then_die()
        assert _files_under(store.temp_root) == []
        assert _files_under(store.directory / "artifacts") == []
        with pytest.raises(CortexNavError) as raised:
            writer.write(b"more")
        assert raised.value.code is ErrorCode.INVALID_STATE
        with pytest.raises(CortexNavError, match="was aborted"):
            writer.finish()

    def test_a_job_output_file_is_hashed_and_moved_with_one_rename(
        self, store: ProjectStore
    ) -> None:
        output_dir = job_temp_dir(store.directory, "job_42")
        output_dir.mkdir(parents=True)
        output = output_dir / "result.npy"
        output.write_bytes(PAYLOAD)
        inode = output.stat().st_ino
        staged = stage_file(output, extension="npy", media_type="application/x-npy")
        ref = store.apply(
            lambda editor: editor.commit_artifact(staged, produced_by_job_id="job_42")
        )
        final = store.directory / ref.relative_path
        assert not output.exists()
        assert final.stat().st_ino == inode, "the file was renamed, not copied"
        assert ref.sha256 == hashlib.sha256(PAYLOAD).hexdigest()


class TestImmutability:
    def test_the_same_content_is_stored_once_and_never_rewritten(self, store: ProjectStore) -> None:
        first = store.add_artifact(PAYLOAD, extension="bin", media_type="application/octet-stream")
        path = store.directory / first.relative_path
        before = path.stat()
        generation = store.manifest.generation
        second = store.add_artifact(
            PAYLOAD, extension="bin", media_type="text/plain", produced_by_job_id="job_later"
        )
        after = path.stat()
        assert second == first, "the first reference stands"
        assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
        assert len(store.manifest.artifacts) == 1
        assert store.manifest.generation == generation, "nothing changed, nothing saved"
        assert _files_under(store.temp_root) == []

    def test_the_same_content_with_another_extension_is_a_second_artifact(
        self, store: ProjectStore
    ) -> None:
        first = store.add_artifact(PAYLOAD, extension="bin", media_type="application/octet-stream")
        second = store.add_artifact(PAYLOAD, extension="dat", media_type="application/octet-stream")
        assert first.sha256 == second.sha256
        assert first.relative_path != second.relative_path
        assert first.id != second.id
        assert set(store.manifest.artifacts) == {first.id, second.id}

    def test_a_damaged_file_is_set_aside_and_restored_not_overwritten(
        self, store: ProjectStore
    ) -> None:
        ref = store.add_artifact(PAYLOAD, extension="bin", media_type="application/octet-stream")
        path = store.directory / ref.relative_path
        os.chmod(path, 0o644)
        damaged = PAYLOAD[:-1] + b"X"
        path.write_bytes(damaged)
        assert not store.verify(VerifyMode.HASH).ok

        again = store.add_artifact(PAYLOAD, extension="bin", media_type="application/octet-stream")

        assert again == ref
        assert path.read_bytes() == PAYLOAD
        set_aside = [item for item in path.parent.iterdir() if ".corrupt-" in item.name]
        assert len(set_aside) == 1
        assert set_aside[0].read_bytes() == damaged, "the damaged bytes were kept, not overwritten"
        assert store.verify(VerifyMode.HASH).ok

    def test_a_missing_file_is_restored_by_committing_the_content_again(
        self, store: ProjectStore
    ) -> None:
        ref = store.add_artifact(PAYLOAD, extension="bin", media_type="application/octet-stream")
        (store.directory / ref.relative_path).unlink()
        assert not store.verify(VerifyMode.PRESENCE).ok
        assert store.add_artifact(PAYLOAD, extension="bin", media_type="x/y") == ref
        assert store.verify(VerifyMode.HASH).ok


class TestRules:
    def test_a_file_outside_tmp_cannot_be_committed(
        self, store: ProjectStore, tmp_path: Path
    ) -> None:
        outside = tmp_path / "elsewhere.bin"
        outside.write_bytes(PAYLOAD)
        staged = stage_file(outside, extension="bin", media_type="application/octet-stream")
        with pytest.raises(CortexNavError) as raised:
            store.apply(lambda editor: editor.commit_artifact(staged))
        assert raised.value.code is ErrorCode.INVALID_INPUT
        assert outside.read_bytes() == PAYLOAD
        assert store.manifest.artifacts == {}

    def test_a_symbolic_link_is_not_staged(self, store: ProjectStore, tmp_path: Path) -> None:
        real = tmp_path / "real.bin"
        real.write_bytes(PAYLOAD)
        link = store.temp_root / "link.bin"
        link.symlink_to(real)
        with pytest.raises(CortexNavError) as raised:
            stage_file(link, extension="bin", media_type="application/octet-stream")
        assert raised.value.code is ErrorCode.INVALID_INPUT

    @pytest.mark.parametrize("extension", ["", ".json", "JSON", "a/b", "../x", "a..b", "x" * 17])
    def test_an_unusable_extension_is_rejected(self, store: ProjectStore, extension: str) -> None:
        with pytest.raises(CortexNavError) as raised:
            store.artifact_writer(extension=extension, media_type="application/json")
        assert raised.value.code is ErrorCode.INVALID_INPUT
        assert _files_under(store.temp_root) == []

    def test_a_failed_edit_removes_the_artifact_it_committed(self, store: ProjectStore) -> None:
        with store.artifact_writer(
            extension="bin", media_type="application/octet-stream"
        ) as writer:
            writer.write(PAYLOAD)
        staged = writer.finish()

        def commit_then_fail(editor: Any) -> None:
            editor.commit_artifact(staged)
            raise CortexNavError(ErrorCode.REGISTRATION_FAILED, "The fit diverged.", "job:job_9")

        with pytest.raises(CortexNavError, match="diverged"):
            store.apply(commit_then_fail)
        assert store.manifest.artifacts == {}
        assert _files_under(store.directory / "artifacts") == []

    def test_a_failed_edit_keeps_an_artifact_that_was_already_stored(
        self, store: ProjectStore
    ) -> None:
        ref = store.add_artifact(PAYLOAD, extension="bin", media_type="application/octet-stream")
        with store.artifact_writer(
            extension="bin", media_type="application/octet-stream"
        ) as writer:
            writer.write(PAYLOAD)
        staged = writer.finish()

        def commit_then_fail(editor: Any) -> None:
            assert editor.commit_artifact(staged) == ref
            raise RuntimeError("later step failed")

        with pytest.raises(RuntimeError):
            store.apply(commit_then_fail)
        assert (store.directory / ref.relative_path).read_bytes() == PAYLOAD
        assert store.manifest.artifacts == {ref.id: ref}

    def test_reading_an_unknown_artifact_is_not_found(self, store: ProjectStore) -> None:
        for call in (store.artifact_ref, store.artifact_path, store.read_artifact):
            with pytest.raises(CortexNavError) as raised:
                call("art_0000000000000000")
            assert raised.value.code is ErrorCode.NOT_FOUND
            assert raised.value.affected == "artifact:art_0000000000000000"

    def test_reading_more_than_the_limit_points_to_the_file(self, store: ProjectStore) -> None:
        ref = store.add_artifact(PAYLOAD, extension="bin", media_type="application/octet-stream")
        with pytest.raises(CortexNavError) as raised:
            store.read_artifact(ref.id, max_bytes=len(PAYLOAD) - 1)
        assert raised.value.code is ErrorCode.INVALID_INPUT
        assert raised.value.details == {"size_bytes": len(PAYLOAD), "max_bytes": len(PAYLOAD) - 1}
        assert store.read_artifact(ref.id, max_bytes=len(PAYLOAD)) == PAYLOAD

    def test_remove_temp_stays_inside_tmp(self, store: ProjectStore) -> None:
        job_dir = job_temp_dir(store.directory, "job_1")
        job_dir.mkdir(parents=True)
        (job_dir / "partial.npy").write_bytes(b"half")
        os.chmod(job_dir / "partial.npy", 0o444)
        other = job_temp_dir(store.directory, "job_2")
        other.mkdir(parents=True)
        (other / "keep.npy").write_bytes(b"other job")

        store.remove_temp("jobs/job_1")
        assert not job_dir.exists()
        assert (other / "keep.npy").exists()
        for escape in ("..", "../artifacts", "jobs/../..", "."):
            with pytest.raises(CortexNavError) as raised:
                store.remove_temp(escape)
            assert raised.value.code is ErrorCode.INVALID_INPUT
        store.remove_temp()
        assert list(store.temp_root.iterdir()) == []
        assert (store.directory / "manifest.json").is_file()
