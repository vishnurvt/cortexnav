"""Lineage of stored results, invalidation marks and the pluggable invalidation rule."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import FRAME_IMAGE_REFERENCE, FRAME_PHANTOM
from mri_robot_core.project import (
    Change,
    InvalidationRequest,
    ProjectManifest,
    ProjectStore,
)


class TestLineage:
    def test_a_registration_links_to_its_inputs_and_configuration(self, populated: Any) -> None:
        report = populated.store.lineage("point_registration:reg-points")
        assert report.revision == 1
        assert report.job_id == "job_pointreg"
        assert report.parameters["method"] == "weighted_least_squares"
        assert report.parameters["max_fre_m"] == 0.002
        assert {
            (item.key, item.used_revision, item.current_revision) for item in report.inputs
        } == {
            ("fiducials", 1, 1),
            ("volume:vol_fixed", 1, 1),
        }
        assert not report.inputs_changed
        assert report.valid
        assert report.available

    def test_every_kind_of_result_has_lineage(self, populated: Any) -> None:
        store: ProjectStore = populated.store
        volume = store.lineage("volume:vol_fixed")
        assert volume.artifact_ids == (populated.volume_artifact.id,)
        assert volume.parameters["source_format"] == "nifti"
        assert volume.parameters["import_policy"]["affine_selection"] == "automatic"

        images = store.lineage("image_registration:reg-images")
        assert images.artifact_ids == (populated.resampled_artifact.id,)
        assert images.parameters["shrink_factors"] == [4, 2, 1]
        assert {item.key for item in images.inputs} == {"volume:vol_fixed", "volume:vol_moving"}

        plan = store.lineage("robot_plan:plan-1")
        used = {item.key: item.used_revision for item in plan.inputs}
        assert used == {
            "target:T-left": 1,
            "volume:vol_fixed": 1,
            "point_registration:reg-points": 1,
            "camera_calibration:camera-cal": 1,
            "board_calibration:board-cal": 1,
            "tool_calibration:pointer-tool": 1,
        }
        tool = next(item for item in plan.inputs if item.key == "tool_calibration:pointer-tool")
        assert tool.current_revision is None, "the project keeps no revision for this key"
        assert not tool.changed
        assert plan.parameters["scene_revision"] == 3
        assert plan.artifact_ids == (populated.trajectory_artifact.id,)

        report = store.lineage("report:report-1")
        assert report.parameters == {"seeds": [1, 2, 3]}
        assert report.job_id == "job_report"

    def test_an_edited_input_shows_as_changed(self, populated: Any, builders: Any) -> None:
        store: ProjectStore = populated.store
        pairs = builders.pairs()
        pairs[0] = pairs[0].updated(included=False)
        store.replace_fiducials(pairs, expected_revision=1)

        report = store.lineage("point_registration:reg-points")
        by_key = {item.key: item for item in report.inputs}
        assert by_key["fiducials"].used_revision == 1
        assert by_key["fiducials"].current_revision == 2
        assert by_key["fiducials"].changed
        assert not by_key["volume:vol_fixed"].changed
        assert report.inputs_changed
        assert report.valid, "staleness is reported; marking invalid is the rule's decision"

    def test_a_deleted_input_shows_revision_zero(self, populated: Any) -> None:
        store: ProjectStore = populated.store
        store.remove("target:T-left", expected_revision=1)
        plan = store.lineage("robot_plan:plan-1")
        target = next(item for item in plan.inputs if item.key == "target:T-left")
        assert target.current_revision == 0
        assert target.changed

    def test_lineage_can_be_recorded_for_a_transform_and_survives_reopen(
        self, populated: Any
    ) -> None:
        store: ProjectStore = populated.store
        store.apply(
            lambda editor: editor.record_lineage(
                "transform:T-phantom-from-image",
                input_revisions={"point_registration:reg-points": 1, "fiducials": 1},
                parameters={"direction": "phantom_from_image"},
                job_id="job_pointreg",
            )
        )
        reopened = ProjectStore.open(store.directory)
        report = reopened.lineage("transform:T-phantom-from-image")
        assert report.job_id == "job_pointreg"
        assert report.parameters == {"direction": "phantom_from_image"}
        assert {item.key for item in report.inputs} == {
            "point_registration:reg-points",
            "fiducials",
        }

    def test_replacing_an_object_drops_lineage_recorded_for_the_old_revision(
        self, populated: Any, builders: Any
    ) -> None:
        store: ProjectStore = populated.store
        store.apply(
            lambda editor: editor.record_lineage(
                "transform:T-phantom-from-image",
                input_revisions={"fiducials": 1},
                parameters={},
            )
        )
        store.put(
            builders.transform("T-phantom-from-image", FRAME_PHANTOM, FRAME_IMAGE_REFERENCE),
            expected_revision=1,
        )
        report = store.lineage("transform:T-phantom-from-image")
        assert report.revision == 2
        assert report.inputs == ()
        assert report.job_id is None

    def test_an_object_without_recorded_lineage_still_reports(self, populated: Any) -> None:
        report = populated.store.lineage("target:T-right")
        assert report.revision == 1
        assert report.inputs == ()
        assert report.parameters == {}
        assert report.valid

    @pytest.mark.parametrize("key", ["target:T-ghost", "widget:W1", "artifact:art_missing"])
    def test_lineage_of_nothing_is_not_found(self, populated: Any, key: str) -> None:
        with pytest.raises(CortexNavError) as raised:
            populated.store.lineage(key)
        assert raised.value.code is ErrorCode.NOT_FOUND
        with pytest.raises(CortexNavError) as raised:
            populated.store.apply(
                lambda editor: editor.record_lineage(key, input_revisions={}, parameters={})
            )
        assert raised.value.code is ErrorCode.NOT_FOUND


class TestMarkInvalid:
    def test_a_marked_registration_keeps_its_reason_across_reopen(self, populated: Any) -> None:
        store: ProjectStore = populated.store
        mark = store.mark_invalid(
            "point_registration:reg-points",
            "Fiducial F2 was moved after this registration was computed.",
            caused_by="fiducial_pair:F2",
        )
        assert mark.object_revision == 1
        reopened = ProjectStore.open(store.directory)
        assert not reopened.manifest.is_valid("point_registration:reg-points")
        assert reopened.manifest.is_valid("image_registration:reg-images")
        report = reopened.lineage("point_registration:reg-points")
        assert not report.valid
        assert (
            report.invalid_reason == "Fiducial F2 was moved after this registration was computed."
        )
        stored = reopened.manifest.invalidations["point_registration:reg-points"]
        assert stored.caused_by == "fiducial_pair:F2"

    def test_a_marked_transform_is_itself_stored_as_invalid(self, populated: Any) -> None:
        store: ProjectStore = populated.store
        before = store.manifest.transforms["T-phantom-from-image"]
        assert before.valid
        store.mark_invalid("transform:T-phantom-from-image", "Its registration is stale.")
        after = store.manifest.transforms["T-phantom-from-image"]
        assert not after.valid
        assert after.invalid_reason == "Its registration is stale."
        assert after.matrix == before.matrix
        assert after.version == before.version, "marking is not a new revision"
        assert store.manifest.collection_revisions["transforms"] == 5

    def test_a_marked_plan_carries_its_reason(self, populated: Any) -> None:
        store: ProjectStore = populated.store
        store.mark_invalid("robot_plan:plan-1", "Target T-left changed after planning.")
        plan = store.manifest.robot_plans["plan-1"]
        assert plan.is_invalidated
        assert plan.invalidated_reason == "Target T-left changed after planning."

    def test_the_first_reason_stands(self, populated: Any) -> None:
        store: ProjectStore = populated.store
        first = store.mark_invalid("report:report-1", "Inputs changed.")
        generation = store.manifest.generation
        second = store.mark_invalid("report:report-1", "A later, different reason.")
        assert second == first
        assert store.manifest.generation == generation

    def test_a_new_revision_clears_the_mark(self, populated: Any, builders: Any) -> None:
        store: ProjectStore = populated.store
        store.mark_invalid("transform:T-phantom-from-image", "Stale.")
        fresh = builders.transform("T-phantom-from-image", FRAME_PHANTOM, FRAME_IMAGE_REFERENCE)
        stored = store.put(fresh, expected_revision=1)
        assert stored.valid
        assert store.manifest.is_valid("transform:T-phantom-from-image")
        assert store.manifest.invalidations == {}

    def test_marking_something_that_is_not_stored_is_not_found(self, populated: Any) -> None:
        for key in ("point_registration:reg-ghost", "target:T-ghost"):
            with pytest.raises(CortexNavError) as raised:
                populated.store.mark_invalid(key, "Reason.")
            assert raised.value.code is ErrorCode.NOT_FOUND
            assert raised.value.affected == key

    def test_deleting_a_marked_object_drops_its_mark(self, populated: Any) -> None:
        store: ProjectStore = populated.store
        store.mark_invalid("target:T-right", "Placed outside the phantom.")
        store.remove("target:T-right", expected_revision=1)
        assert store.manifest.invalidations == {}
        ProjectManifest.model_validate_json(store.manifest.model_dump_json())


def _stale_registrations(
    manifest: ProjectManifest, changes: Sequence[Change]
) -> list[InvalidationRequest]:
    """A rule for these tests: an edit of the fiducials makes point registrations stale."""
    edited = [change.key for change in changes if change.key.startswith("fiducial_pair:")]
    if not edited:
        return []
    requests = []
    for registration in manifest.point_registrations.values():
        if registration.input_revisions.get("fiducials") == manifest.revision_of("fiducials"):
            continue
        reason = f"The fiducials changed ({', '.join(edited)}) after this registration."
        requests.append(
            InvalidationRequest(f"point_registration:{registration.id}", reason, edited[0])
        )
        for transform_id in registration.output_transform_ids:
            requests.append(InvalidationRequest(f"transform:{transform_id}", reason, edited[0]))
    requests.append(InvalidationRequest("report:does-not-exist", reason="ignored", caused_by=None))
    return requests


class TestInvalidationRule:
    def test_dependants_are_marked_in_the_same_save_as_the_edit(
        self, populated: Any, builders: Any
    ) -> None:
        store = ProjectStore.open(populated.store.directory, invalidation_rule=_stale_registrations)
        generation = store.manifest.generation
        pairs = builders.pairs()
        pairs[2] = pairs[2].updated(weight=0.5)

        store.replace_fiducials(pairs, expected_revision=1)

        manifest = store.manifest
        assert manifest.generation == generation + 1, "the edit and its marks are one save"
        assert set(manifest.invalidations) == {
            "point_registration:reg-points",
            "transform:T-phantom-from-image",
        }
        mark = manifest.invalidations["point_registration:reg-points"]
        assert mark.caused_by == "fiducial_pair:F3"
        assert "fiducial_pair:F3" in mark.reason
        assert not manifest.transforms["T-phantom-from-image"].valid
        assert manifest.is_valid("image_registration:reg-images")
        assert manifest.transforms["T-fixed-from-moving"].valid
        assert ProjectStore.open(store.directory).manifest == manifest

    def test_the_rule_sees_the_changes_and_unrelated_edits_mark_nothing(
        self, populated: Any, builders: Any
    ) -> None:
        seen: list[list[str]] = []

        def recording_rule(
            manifest: ProjectManifest, changes: Sequence[Change]
        ) -> list[InvalidationRequest]:
            seen.append([f"{change.kind.value} {change.key}" for change in changes])
            return _stale_registrations(manifest, changes)

        store = ProjectStore.open(populated.store.directory, invalidation_rule=recording_rule)
        store.put(builders.target("T-extra", position_m=(0.01, 0.02, 0.03)), expected_revision=0)
        store.apply(lambda editor: editor.rename("Renamed"))
        assert seen == [["created target:T-extra"]], "no object changed in the rename"
        assert store.manifest.invalidations == {}

    def test_a_failing_rule_leaves_the_project_unchanged(
        self, populated: Any, builders: Any
    ) -> None:
        def broken_rule(
            manifest: ProjectManifest, changes: Sequence[Change]
        ) -> list[InvalidationRequest]:
            raise CortexNavError(ErrorCode.INTERNAL, "The rule set failed.", "invalidation_rule")

        store = ProjectStore.open(populated.store.directory, invalidation_rule=broken_rule)
        before = store.manifest
        with pytest.raises(CortexNavError, match="rule set failed"):
            store.put(
                builders.target("T-extra", position_m=(0.01, 0.02, 0.03)), expected_revision=0
            )
        assert store.manifest == before
        assert ProjectStore.open(store.directory).manifest == before
