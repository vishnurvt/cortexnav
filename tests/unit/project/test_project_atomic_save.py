"""Atomic saves: injected failures between the steps, a killed writer, and concurrent use."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import mri_robot_core.project as project_module
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.project import (
    MANIFEST_BACKUP_FILE,
    MANIFEST_FILE,
    ProjectManifest,
    ProjectStore,
    VerifyMode,
)

WRITER_SCRIPT = Path(__file__).with_name("manifest_crash_writer.py")


def _disk_manifest(directory: Path) -> ProjectManifest:
    return ProjectManifest.model_validate_json((directory / MANIFEST_FILE).read_bytes())


def _temporaries(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir() if path.name.endswith(".tmp"))


def _fail(step: str, *, after: bool, partial: bool = False) -> Callable[[pytest.MonkeyPatch], None]:
    """Build an installer that makes one save step raise ``ENOSPC``.

    With ``after`` the real step runs first and then fails, as if the process had been
    interrupted just behind it. With ``partial`` the temporary file is left half written.
    """

    def install(monkeypatch: pytest.MonkeyPatch) -> None:
        real = getattr(project_module, step)

        def failing(*args: Any) -> None:
            if partial:
                path, data = args
                Path(path).write_bytes(data[: len(data) // 2])
            elif after:
                real(*args)
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(project_module, step, failing)

    return install


# Each case: the step that fails, and whether the new manifest is in place afterwards.
FAILURES = [
    pytest.param(_fail("_write_synced", after=False), False, id="before-temporary-written"),
    pytest.param(
        _fail("_write_synced", after=False, partial=True), False, id="temporary-half-written"
    ),
    pytest.param(_fail("_write_synced", after=True), False, id="after-temporary-synced"),
    pytest.param(_fail("_snapshot_backup", after=False), False, id="before-backup"),
    pytest.param(_fail("_snapshot_backup", after=True), False, id="after-backup"),
    pytest.param(_fail("_replace", after=False), False, id="before-rename"),
    pytest.param(_fail("_replace", after=True), True, id="after-rename"),
    pytest.param(_fail("_fsync_directory", after=False), True, id="before-directory-sync"),
]


class TestInjectedFailures:
    @pytest.mark.parametrize(("install", "new_in_place"), FAILURES)
    def test_disk_holds_the_old_or_the_new_manifest_never_a_partial_one(
        self,
        populated: Any,
        builders: Any,
        monkeypatch: pytest.MonkeyPatch,
        install: Callable[[pytest.MonkeyPatch], None],
        new_in_place: bool,
    ) -> None:
        store: ProjectStore = populated.store
        directory = store.directory
        old = store.manifest
        staged_target = builders.target("T-new", position_m=(-0.058, -0.36625, 0.1))

        with monkeypatch.context() as patch:
            install(patch)
            with pytest.raises(CortexNavError) as raised:
                store.put(staged_target, expected_revision=0)
        error = raised.value
        assert error.code is ErrorCode.INTERNAL
        assert error.recoverable
        assert error.details["errno"] == errno.ENOSPC

        on_disk = _disk_manifest(directory)
        if new_in_place:
            assert on_disk.generation == old.generation + 1
            assert "T-new" in on_disk.targets
        else:
            assert on_disk == old
        assert store.manifest == on_disk, "memory and disk agree after a failed save"
        assert _temporaries(directory) == []

        reopened = ProjectStore.open(directory)
        assert reopened.manifest == on_disk
        assert reopened.integrity.ok
        assert not reopened.integrity.recovered_from_backup

        # The store keeps working: the same edit goes through, or is already there.
        if new_in_place:
            with pytest.raises(CortexNavError, match="already exists"):
                store.put(staged_target, expected_revision=0)
        else:
            stored = store.put(staged_target, expected_revision=0)
            assert stored.revision == 1
            assert _disk_manifest(directory).generation == old.generation + 1

    def test_a_failed_save_never_damages_the_backup(
        self, populated: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store: ProjectStore = populated.store
        backup = store.directory / MANIFEST_BACKUP_FILE
        before = backup.read_bytes()
        with monkeypatch.context() as patch:
            _fail("_snapshot_backup", after=False)(patch)
            with pytest.raises(CortexNavError):
                store.apply(lambda editor: editor.rename("Renamed"))
        assert backup.read_bytes() == before
        assert (
            ProjectManifest.model_validate_json(before).generation == store.manifest.generation - 1
        )

    def test_an_exception_that_is_not_an_os_error_also_leaves_the_old_manifest(
        self, populated: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store: ProjectStore = populated.store
        old = store.manifest

        def interrupted(*_args: Any) -> None:
            raise KeyboardInterrupt

        with monkeypatch.context() as patch:
            patch.setattr(project_module, "_replace", interrupted)
            with pytest.raises(KeyboardInterrupt):
                store.apply(lambda editor: editor.rename("Renamed"))
        assert store.manifest == old
        assert _disk_manifest(store.directory) == old
        assert _temporaries(store.directory) == []

    def test_a_stale_temporary_from_a_killed_save_is_removed_on_open(
        self, store: ProjectStore
    ) -> None:
        leftover = store.directory / f".{MANIFEST_FILE}.4242.deadbeef.tmp"
        leftover.write_bytes(b'{"schema_version": 1, "half')
        reopened = ProjectStore.open(store.directory)
        assert not leftover.exists()
        assert reopened.manifest == store.manifest


class TestSuccessfulSave:
    def test_the_backup_is_the_previous_generation(self, store: ProjectStore) -> None:
        for index in range(1, 4):
            store.apply(lambda editor, n=index: editor.rename(f"Name {n}"))
            backup = ProjectManifest.model_validate_json(
                (store.directory / MANIFEST_BACKUP_FILE).read_bytes()
            )
            assert backup.generation == index - 1
            assert _disk_manifest(store.directory).generation == index

    def test_an_edit_that_changes_nothing_writes_nothing(self, store: ProjectStore) -> None:
        path = store.directory / MANIFEST_FILE
        before = (path.stat().st_ino, path.read_bytes())
        store.apply(lambda editor: editor.rename("Phantom study"))
        store.apply(lambda editor: None)
        assert (path.stat().st_ino, path.read_bytes()) == before
        assert store.manifest.generation == 0

    def test_a_checkpoint_rewrites_the_same_manifest_and_reports_it(self, populated: Any) -> None:
        store: ProjectStore = populated.store
        before = store.manifest
        inode = (store.directory / MANIFEST_FILE).stat().st_ino
        report = store.checkpoint()
        data = (store.directory / MANIFEST_FILE).read_bytes()
        assert (store.directory / MANIFEST_FILE).stat().st_ino != inode
        assert report.generation == before.generation
        assert report.manifest_size_bytes == len(data)
        assert report.manifest_sha256 == hashlib.sha256(data).hexdigest()
        assert report.duration_s > 0.0
        assert store.manifest == before
        assert _disk_manifest(store.directory) == before

    def test_edits_in_one_apply_are_saved_together_or_not_at_all(
        self, populated: Any, builders: Any
    ) -> None:
        store: ProjectStore = populated.store
        old = store.manifest

        def two_edits_then_a_conflict(editor: Any) -> None:
            editor.put(builders.target("T-a", position_m=(0.01, 0.02, 0.03)), expected_revision=0)
            editor.rename("Half done")
            editor.put(builders.target("T-left"), expected_revision=7)

        with pytest.raises(CortexNavError) as raised:
            store.apply(two_edits_then_a_conflict)
        assert raised.value.code is ErrorCode.REVISION_CONFLICT
        assert store.manifest == old
        assert _disk_manifest(store.directory) == old

        def two_edits(editor: Any) -> None:
            editor.put(builders.target("T-a", position_m=(0.01, 0.02, 0.03)), expected_revision=0)
            editor.rename("Done")

        store.apply(two_edits)
        assert store.manifest.generation == old.generation + 1, "one save for both edits"
        assert store.manifest.name == "Done"
        assert "T-a" in store.manifest.targets


class TestKilledWriter:
    @pytest.mark.slow
    def test_a_writer_killed_at_arbitrary_moments_never_leaves_a_partial_manifest(
        self, tmp_path: Path
    ) -> None:
        """Kill a process that saves in a tight loop; every survivor state must be whole.

        The writer adds one transform per save, so a whole manifest of generation ``g``
        holds exactly ``g`` transforms named ``X1`` to ``X<g>``.
        """
        directory = tmp_path / "study"
        ProjectStore.create(directory, name="Kill test", project_id="prj_kill")
        delays_s = [0.05, 0.11, 0.02, 0.17, 0.08, 0.03, 0.13, 0.06, 0.09, 0.04]
        last_generation = 0
        for round_index, delay_s in enumerate(delays_s):
            process = subprocess.Popen(
                [sys.executable, str(WRITER_SCRIPT), str(directory)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            assert process.stdout is not None
            assert process.stdout.readline().strip() == b"ready", process.stderr
            time.sleep(delay_s)
            process.send_signal(signal.SIGKILL)
            process.wait(timeout=30)
            assert process.returncode == -signal.SIGKILL

            raw = json.loads((directory / MANIFEST_FILE).read_text(encoding="utf-8"))
            assert raw["generation"] >= last_generation, f"round {round_index} lost saves"
            store = ProjectStore.open(directory, verify=VerifyMode.NONE)
            assert not store.integrity.recovered_from_backup
            manifest = store.manifest
            assert manifest.generation == raw["generation"]
            assert list(manifest.transforms) == [f"X{n}" for n in range(1, manifest.generation + 1)]
            assert manifest.collection_revisions["transforms"] == manifest.generation
            assert _temporaries(directory) == []
            last_generation = manifest.generation
        assert last_generation > len(delays_s), "the writer made progress in every round"


class TestConcurrency:
    def test_threads_editing_one_store_lose_nothing(self, populated: Any, builders: Any) -> None:
        store: ProjectStore = populated.store
        base = store.manifest
        count = 24
        failures: list[BaseException] = []
        start = threading.Barrier(count)

        def worker(index: int) -> None:
            try:
                start.wait(timeout=30)
                store.put(
                    builders.target(f"T-thread-{index}", position_m=(0.001 * index, -0.02, 0.03)),
                    expected_revision=0,
                )
            except BaseException as exc:
                failures.append(exc)

        threads = [threading.Thread(target=worker, args=(index,)) for index in range(count)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
        assert failures == []
        manifest = store.manifest
        assert manifest.generation == base.generation + count
        assert (
            manifest.collection_revisions["targets"] == base.collection_revisions["targets"] + count
        )
        assert {f"T-thread-{index}" for index in range(count)} <= set(manifest.targets)
        assert _disk_manifest(store.directory) == manifest

    def test_a_save_by_another_process_is_detected_not_overwritten(
        self, populated: Any, builders: Any
    ) -> None:
        first: ProjectStore = populated.store
        second = ProjectStore.open(first.directory, verify=VerifyMode.NONE)
        first.put(builders.target("T-first", position_m=(0.01, 0.02, 0.03)), expected_revision=0)

        with pytest.raises(CortexNavError) as raised:
            second.put(
                builders.target("T-second", position_m=(0.04, 0.05, 0.06)), expected_revision=0
            )
        assert raised.value.code is ErrorCode.REVISION_CONFLICT
        assert raised.value.affected == "project:prj_unit"
        on_disk = _disk_manifest(first.directory)
        assert "T-first" in on_disk.targets
        assert "T-second" not in on_disk.targets
        reopened = ProjectStore.open(first.directory, verify=VerifyMode.NONE)
        reopened.put(
            builders.target("T-second", position_m=(0.04, 0.05, 0.06)), expected_revision=0
        )
        assert {"T-first", "T-second"} <= set(_disk_manifest(first.directory).targets)

    def test_the_save_lock_file_is_not_a_project_file(self, store: ProjectStore) -> None:
        store.apply(lambda editor: editor.rename("Locked once"))
        names = {path.name for path in store.directory.iterdir()}
        assert {MANIFEST_FILE, MANIFEST_BACKUP_FILE, "artifacts", "tmp"} <= names
        assert os.path.getsize(store.directory / ".manifest.lock") == 0
