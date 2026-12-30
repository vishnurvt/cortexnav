"""Expected-revision edits, per-object and per-collection counters, and reference checks."""

from __future__ import annotations

from typing import Any

import pytest

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import (
    FRAME_IMAGE_REFERENCE,
    FRAME_PHANTOM,
    FiducialPair,
    Point,
    Target,
    image_moving_frame,
)
from mri_robot_core.project import (
    COLLECTION_NAMES,
    TRACKING_KEY,
    ChangeKind,
    ProjectStore,
    TrackingConfiguration,
    object_key,
    split_object_key,
)

UTC = "2026-03-01T12:00:00.250000Z"


def _conflict(call: Any) -> CortexNavError:
    with pytest.raises(CortexNavError) as raised:
        call()
    assert raised.value.code is ErrorCode.REVISION_CONFLICT
    assert raised.value.http_status == 409
    return raised.value


@pytest.fixture
def with_volume(store: ProjectStore, builders: Any) -> ProjectStore:
    store.put(builders.volume(store, "vol_fixed", seed=11), expected_revision=0)
    return store


class TestTargets:
    def test_create_update_delete_follow_the_revisions(
        self, with_volume: ProjectStore, builders: Any
    ) -> None:
        store = with_volume
        created = store.put(builders.target("T1"), expected_revision=0)
        assert created.revision == 1
        assert store.manifest.collection_revisions["targets"] == 1
        assert store.manifest.revision_of("target:T1") == 1

        moved = created.updated(position_m=(0.222, -0.23625, 0.0), label="Right marker")
        updated = store.put(moved, expected_revision=1)
        assert updated.revision == 2
        assert updated.position_m == (0.222, -0.23625, 0.0)
        assert store.manifest.targets["T1"] == updated
        assert store.manifest.collection_revisions["targets"] == 2

        store.remove("target:T1", expected_revision=2)
        assert "T1" not in store.manifest.targets
        assert store.manifest.collection_revisions["targets"] == 3
        assert store.manifest.revision_of("target:T1") == 0

    def test_the_stored_revision_is_set_by_the_project_not_the_caller(
        self, with_volume: ProjectStore, builders: Any
    ) -> None:
        claimed = builders.target("T1").updated(revision=41)
        stored = with_volume.put(claimed, expected_revision=0)
        assert stored.revision == 1

    def test_a_stale_update_is_a_conflict_and_changes_nothing(
        self, with_volume: ProjectStore, builders: Any
    ) -> None:
        store = with_volume
        store.put(builders.target("T1"), expected_revision=0)
        store.put(builders.target("T1", position_m=(0.01, 0.02, 0.03)), expected_revision=1)
        before = store.manifest

        error = _conflict(
            lambda: store.put(
                builders.target("T1", position_m=(0.9, 0.9, 0.9)), expected_revision=1
            )
        )
        assert error.affected == "target:T1"
        assert error.details == {"expected_revision": 1, "current_revision": 2}
        assert "revision 2" in error.message
        assert "revision 1" in error.message
        assert error.recoverable
        assert store.manifest == before

    def test_creating_an_existing_target_is_a_conflict(
        self, with_volume: ProjectStore, builders: Any
    ) -> None:
        with_volume.put(builders.target("T1"), expected_revision=0)
        error = _conflict(lambda: with_volume.put(builders.target("T1"), expected_revision=0))
        assert "already exists at revision 1" in error.message

    def test_updating_a_missing_target_is_a_conflict(
        self, with_volume: ProjectStore, builders: Any
    ) -> None:
        error = _conflict(lambda: with_volume.put(builders.target("T-ghost"), expected_revision=3))
        assert "does not exist" in error.message
        assert error.details == {"expected_revision": 3, "current_revision": 0}

    def test_delete_checks_the_revision_and_the_id(
        self, with_volume: ProjectStore, builders: Any
    ) -> None:
        with_volume.put(builders.target("T1"), expected_revision=0)
        _conflict(lambda: with_volume.remove("target:T1", expected_revision=5))
        assert "T1" in with_volume.manifest.targets
        with pytest.raises(CortexNavError) as raised:
            with_volume.remove("target:T-ghost", expected_revision=1)
        assert raised.value.code is ErrorCode.NOT_FOUND
        assert raised.value.affected == "target:T-ghost"

    def test_a_deleted_id_continues_from_its_old_revision(
        self, with_volume: ProjectStore, builders: Any
    ) -> None:
        """A reference to revision 1 of the old object must never match the new one."""
        store = with_volume
        store.put(builders.target("T1"), expected_revision=0)
        store.put(builders.target("T1", position_m=(0.01, 0.02, 0.03)), expected_revision=1)
        store.remove("target:T1", expected_revision=2)
        assert store.manifest.object_revisions["target:T1"] == 2, "the last revision is kept"

        recreated = store.put(
            builders.target("T1", position_m=(-0.058, -0.36625, 0.1)), expected_revision=0
        )
        assert recreated.revision == 3
        _conflict(lambda: store.put(builders.target("T1"), expected_revision=1))

    def test_a_target_must_name_a_volume_in_the_project(
        self, with_volume: ProjectStore, builders: Any
    ) -> None:
        orphan = builders.target("T1", volume_id="vol_other", frame=FRAME_IMAGE_REFERENCE)
        with pytest.raises(CortexNavError) as raised:
            with_volume.put(orphan, expected_revision=0)
        assert raised.value.code is ErrorCode.INVALID_INPUT
        assert raised.value.affected == "volume:vol_other"
        assert with_volume.manifest.targets == {}

    def test_a_target_must_be_in_its_volumes_frame(
        self, with_volume: ProjectStore, builders: Any
    ) -> None:
        store = with_volume
        store.put(builders.volume(store, "vol_moving", seed=12), expected_revision=0)
        wrong = Target(
            id="T1",
            label="In the wrong frame",
            frame=FRAME_IMAGE_REFERENCE,
            position_m=(0.01, 0.02, 0.03),
            source_volume_id="vol_moving",
        )
        with pytest.raises(CortexNavError) as raised:
            store.put(wrong, expected_revision=0)
        assert raised.value.code is ErrorCode.FRAME_MISMATCH
        right = wrong.updated(frame=image_moving_frame("vol_moving"))
        assert store.put(right, expected_revision=0).revision == 1


class TestFiducials:
    def test_replace_requires_the_collection_revision(
        self, with_volume: ProjectStore, builders: Any
    ) -> None:
        store = with_volume
        stored = store.replace_fiducials(builders.pairs(), expected_revision=0)
        assert [pair.id for pair in stored] == ["F1", "F2", "F3", "F4", "F5"]
        assert all(pair.revision == 1 for pair in stored)
        assert store.manifest.collection_revisions["fiducials"] == 1

        error = _conflict(
            lambda: store.replace_fiducials(builders.pairs()[:4], expected_revision=0)
        )
        assert error.affected == "fiducials"
        assert error.details == {"expected_revision": 0, "current_revision": 1}
        assert len(store.manifest.fiducials) == 5

    def test_only_changed_pairs_advance(self, with_volume: ProjectStore, builders: Any) -> None:
        store = with_volume
        pairs = builders.pairs()
        store.replace_fiducials(pairs, expected_revision=0)

        edited = list(pairs)
        edited[1] = builders.pair(
            "F2", image_m=(0.0817, -0.1951, -0.0083), phantom_m=(-0.055, 0.071, 0.019)
        )
        edited[3] = pairs[3].updated(included=False)
        del edited[4]
        edited.append(builders.pair("F6", image_m=(0.03, -0.2, 0.05), phantom_m=(0.02, 0.03, 0.04)))
        stored = {pair.id: pair for pair in store.replace_fiducials(edited, expected_revision=1)}

        assert store.manifest.collection_revisions["fiducials"] == 2
        assert list(store.manifest.fiducials) == ["F1", "F2", "F3", "F4", "F6"]
        assert stored["F1"].revision == 1
        assert stored["F3"].revision == 1
        assert stored["F2"].revision == 2
        assert stored["F2"].image_point.revision == 2, "the moved point advanced"
        assert stored["F2"].phantom_point.revision == 1, "the untouched point did not"
        assert stored["F4"].revision == 2
        assert stored["F4"].included is False
        assert stored["F4"].image_point.revision == 1
        assert stored["F6"].revision == 1
        assert store.manifest.revision_of("fiducial_pair:F5") == 0
        assert store.manifest.object_revisions["fiducial_pair:F5"] == 1

    def test_sending_the_stored_set_again_changes_nothing(
        self, with_volume: ProjectStore, builders: Any
    ) -> None:
        store = with_volume
        store.replace_fiducials(builders.pairs(), expected_revision=0)
        before = store.manifest
        again = store.replace_fiducials(builders.pairs(), expected_revision=1)
        assert store.manifest == before
        assert store.manifest.generation == before.generation
        assert all(pair.revision == 1 for pair in again)

    def test_a_reordering_is_a_change_of_the_collection_only(
        self, with_volume: ProjectStore, builders: Any
    ) -> None:
        store = with_volume
        pairs = builders.pairs()
        store.replace_fiducials(pairs, expected_revision=0)
        stored = store.replace_fiducials(list(reversed(pairs)), expected_revision=1)
        assert list(store.manifest.fiducials) == ["F5", "F4", "F3", "F2", "F1"]
        assert store.manifest.collection_revisions["fiducials"] == 2
        assert all(pair.revision == 1 for pair in stored)

    def test_duplicate_ids_are_rejected(self, with_volume: ProjectStore, builders: Any) -> None:
        pairs = builders.pairs()
        with pytest.raises(CortexNavError) as raised:
            with_volume.replace_fiducials([*pairs, pairs[2]], expected_revision=0)
        assert raised.value.code is ErrorCode.INVALID_INPUT
        assert raised.value.affected == "fiducial_pair:F3"
        assert with_volume.manifest.fiducials == {}

    def test_an_image_point_must_name_a_volume_in_the_project(
        self, with_volume: ProjectStore, builders: Any
    ) -> None:
        stray = builders.pair(
            "F1", image_m=(0.01, 0.02, 0.03), phantom_m=(0.04, 0.05, 0.06), volume_id="vol_other"
        )
        with pytest.raises(CortexNavError) as raised:
            with_volume.replace_fiducials([stray], expected_revision=0)
        assert raised.value.code is ErrorCode.INVALID_INPUT
        assert raised.value.affected == "volume:vol_other"

    def test_a_pair_measured_before_any_volume_needs_no_volume(
        self, store: ProjectStore, builders: Any
    ) -> None:
        pair = builders.pair(
            "F1", image_m=(0.01, 0.02, 0.03), phantom_m=(0.04, 0.05, 0.06), volume_id=None
        )
        assert store.replace_fiducials([pair], expected_revision=0)[0].revision == 1

    def test_a_single_pair_can_be_put_with_its_own_revision(
        self, with_volume: ProjectStore, builders: Any
    ) -> None:
        store = with_volume
        store.replace_fiducials(builders.pairs(), expected_revision=0)
        heavier = builders.pairs()[0].updated(weight=2.5)
        stored = store.put(heavier, expected_revision=1)
        assert isinstance(stored, FiducialPair)
        assert stored.revision == 2
        assert stored.weight == 2.5
        assert stored.image_point.revision == 1
        assert store.manifest.collection_revisions["fiducials"] == 2
        _conflict(lambda: store.put(heavier, expected_revision=1))


class TestEveryCollection:
    def test_each_stored_object_carries_the_projects_revision(self, populated: Any) -> None:
        manifest = populated.store.manifest
        assert manifest.volumes["vol_fixed"].revision == 1
        assert manifest.transforms["T-phantom-from-image"].version == 1
        assert manifest.camera_calibrations["camera-cal"].version == 1
        assert manifest.board_calibrations["board-cal"].version == 1
        assert manifest.point_registrations["reg-points"].version == 1
        assert manifest.image_registrations["reg-images"].version == 1
        assert manifest.reports["report-1"].revision == 1
        assert manifest.revision_of("robot_plan:plan-1") == 1
        assert manifest.collection_revisions == {
            "volumes": 2,
            "targets": 2,
            "fiducials": 1,
            "transforms": 5,
            "camera_calibrations": 1,
            "board_calibrations": 1,
            "point_registrations": 1,
            "image_registrations": 1,
            "robot_plans": 1,
            "reports": 1,
            TRACKING_KEY: 0,
        }
        assert set(manifest.collection_revisions) == {*COLLECTION_NAMES, TRACKING_KEY}

    def test_a_replaced_transform_gets_the_next_version(
        self, populated: Any, builders: Any
    ) -> None:
        store: ProjectStore = populated.store
        replacement = builders.transform(
            "T-phantom-from-image", FRAME_PHANTOM, FRAME_IMAGE_REFERENCE, source="registration"
        )
        stored = store.put(replacement, expected_revision=1)
        assert stored.version == 2
        assert store.manifest.transforms["T-phantom-from-image"].matrix == replacement.matrix
        _conflict(lambda: store.put(replacement, expected_revision=1))

    def test_a_plan_without_a_revision_field_is_still_revision_checked(
        self, populated: Any
    ) -> None:
        store: ProjectStore = populated.store
        plan = store.manifest.robot_plans["plan-1"]
        executing = plan.updated(state="EXECUTING", updated_utc="2026-03-01T12:09:00.000000Z")
        store.put(executing, expected_revision=1)
        assert store.manifest.revision_of("robot_plan:plan-1") == 2
        assert store.manifest.robot_plans["plan-1"].state.value == "EXECUTING"
        _conflict(lambda: store.put(plan, expected_revision=1))

    def test_the_tracking_configuration_has_its_own_revision(self, populated: Any) -> None:
        store: ProjectStore = populated.store
        configuration = TrackingConfiguration(
            camera_calibration_id="camera-cal",
            board_calibration_id="board-cal",
            source={"kind": "replay", "sequence": "clean-01"},
            settings={"max_age_s": 0.25, "max_reprojection_error_px": 1.5},
            updated_utc=UTC,
        )
        stored = store.apply(lambda editor: editor.set_tracking(configuration, expected_revision=0))
        assert stored is not None
        assert stored.revision == 1
        assert store.manifest.tracking == stored
        assert store.manifest.revision_of(TRACKING_KEY) == 1
        _conflict(
            lambda: store.apply(
                lambda editor: editor.set_tracking(configuration, expected_revision=0)
            )
        )
        cleared = store.apply(lambda editor: editor.set_tracking(None, expected_revision=1))
        assert cleared is None
        assert store.manifest.tracking is None
        assert store.manifest.revision_of(TRACKING_KEY) == 2

    def test_an_object_of_an_unknown_type_is_rejected(self, store: ProjectStore) -> None:
        point = Point(
            id="P1", label="A bare point", frame=FRAME_PHANTOM, position_m=(0.01, 0.02, 0.03)
        )
        with pytest.raises(CortexNavError) as raised:
            store.put(point, expected_revision=0)
        assert raised.value.code is ErrorCode.INVALID_INPUT
        assert "Point" in raised.value.message

    def test_changes_are_reported_to_the_edit(
        self, with_volume: ProjectStore, builders: Any
    ) -> None:
        store = with_volume
        store.put(builders.target("T1"), expected_revision=0)

        def edit(editor: Any) -> tuple[Any, ...]:
            editor.put(builders.target("T2", position_m=(0.01, 0.02, 0.03)), expected_revision=0)
            editor.put(builders.target("T1", position_m=(0.04, 0.05, 0.06)), expected_revision=1)
            editor.remove("target:T2", expected_revision=1)
            assert editor.revision_of("target:T1") == 2
            assert editor.revision_of("target:T2") == 0
            assert editor.revision_of("targets") == 4
            assert editor.get("target:T1").position_m == (0.04, 0.05, 0.06)
            return editor.changes

        changes = store.apply(edit)
        assert [(c.key, c.kind, c.old_revision, c.new_revision) for c in changes] == [
            ("target:T2", ChangeKind.CREATED, 0, 1),
            ("target:T1", ChangeKind.UPDATED, 1, 2),
            ("target:T2", ChangeKind.REMOVED, 1, 1),
        ]


class TestKeys:
    def test_object_keys_round_trip(self) -> None:
        key = object_key("fiducial_pair", "F-1.a")
        assert key == "fiducial_pair:F-1.a"
        assert split_object_key(key) == ("fiducial_pair", "F-1.a")

    @pytest.mark.parametrize("key", ["", "target", "target:", ":T1"])
    def test_a_malformed_key_is_rejected(self, key: str) -> None:
        with pytest.raises(CortexNavError) as raised:
            split_object_key(key)
        assert raised.value.code is ErrorCode.INVALID_INPUT

    def test_removing_an_unknown_kind_is_rejected(self, store: ProjectStore) -> None:
        with pytest.raises(CortexNavError) as raised:
            store.remove("widget:W1", expected_revision=1)
        assert raised.value.code is ErrorCode.INVALID_INPUT
