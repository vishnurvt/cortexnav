"""The service's invalidation rule, applied by the project store to real edits.

The populated project holds a point registration of the fixed volume, an image registration
of the moving onto the fixed volume, and a plan to target ``T-left`` that used the point
registration, the fixed volume, both calibrations and the tool transform ``pointer-tool``.
"""

from __future__ import annotations

from typing import Any

import pytest

from mri_robot_core.models import (
    FRAME_IMAGE_REFERENCE,
    FRAME_PHANTOM,
    FRAME_POINTER_TIP,
    FRAME_TOOL0,
)
from mri_robot_core.navigation import ObjectKind, ObjectRef
from mri_robot_core.project import Change, ChangeKind, ProjectStore
from mri_robot_service.invalidation import dependency_invalidation_rule, edited_object

POINTS = "point_registration:reg-points"
IMAGES = "image_registration:reg-images"
PLAN = "robot_plan:plan-1"
POINT_TRANSFORM = "transform:T-phantom-from-image"
IMAGE_TRANSFORMS = {"transform:T-fixed-from-moving", "transform:T-moving-from-fixed"}


@pytest.fixture
def ruled(populated: Any) -> ProjectStore:
    """The populated project, opened with the rule the service uses."""
    return ProjectStore.open(
        populated.store.directory, invalidation_rule=dependency_invalidation_rule
    )


def marked(store: ProjectStore) -> set[str]:
    return set(store.manifest.invalidations)


class TestEditedObject:
    @pytest.mark.parametrize(
        ("key", "expected"),
        [
            ("fiducial_pair:F3", ObjectRef(kind=ObjectKind.FIDUCIALS)),
            ("volume:vol_fixed", ObjectRef(kind=ObjectKind.VOLUME, id="vol_fixed")),
            ("target:T-left", ObjectRef(kind=ObjectKind.TARGET, id="T-left")),
            (
                "camera_calibration:camera-cal",
                ObjectRef(kind=ObjectKind.CAMERA_CALIBRATION, id="camera-cal"),
            ),
            (
                "board_calibration:board-cal",
                ObjectRef(kind=ObjectKind.BOARD_CALIBRATION, id="board-cal"),
            ),
            (
                "transform:pointer-tool",
                ObjectRef(kind=ObjectKind.TOOL_CALIBRATION, id="pointer-tool"),
            ),
            (POINTS, ObjectRef(kind=ObjectKind.POINT_REGISTRATION, id="reg-points")),
            (IMAGES, ObjectRef(kind=ObjectKind.IMAGE_REGISTRATION, id="reg-images")),
        ],
    )
    def test_an_edited_key_names_the_dependency_it_stands_for(
        self, key: str, expected: ObjectRef
    ) -> None:
        assert edited_object(key) == expected

    @pytest.mark.parametrize("key", ["report:report-1", PLAN, "fiducials", "volume:", "unknown:x"])
    def test_nothing_depends_on_the_other_keys(self, key: str) -> None:
        assert edited_object(key) is None


class TestFiducials:
    def test_a_changed_pair_marks_the_point_registration_its_transform_and_the_plan(
        self, ruled: ProjectStore, builders: Any
    ) -> None:
        pairs = builders.pairs()
        pairs[1] = pairs[1].updated(weight=0.25)
        pairs[3] = pairs[3].updated(included=False)
        generation = ruled.manifest.generation

        ruled.replace_fiducials(pairs, expected_revision=1)

        manifest = ruled.manifest
        assert manifest.generation == generation + 1, "the edit and its marks are one save"
        assert marked(ruled) == {POINTS, POINT_TRANSFORM, PLAN}
        registration = manifest.invalidations[POINTS]
        assert registration.reason == f"{POINTS} is out of date because fiducials changed."
        # Each result is named once, for the first change that reaches it.
        assert registration.caused_by == "fiducial_pair:F2"
        assert manifest.invalidations[POINT_TRANSFORM].reason == (
            f"{POINT_TRANSFORM} is out of date because {POINTS} is: "
            f"{POINTS} is out of date because fiducials changed."
        )
        assert manifest.invalidations[PLAN].reason == (
            f"{PLAN} is out of date because fiducials -> {POINTS} changed."
        )
        assert not manifest.transforms["T-phantom-from-image"].valid
        assert manifest.robot_plans["plan-1"].is_invalidated
        # The image registration never used the fiducials.
        assert manifest.is_valid(IMAGES)
        assert manifest.transforms["T-fixed-from-moving"].valid
        assert ProjectStore.open(ruled.directory).manifest == manifest

    def test_a_removed_pair_counts_as_an_edit(self, ruled: ProjectStore, builders: Any) -> None:
        ruled.replace_fiducials(builders.pairs()[:4], expected_revision=1)

        assert marked(ruled) == {POINTS, POINT_TRANSFORM, PLAN}
        assert ruled.manifest.invalidations[POINTS].caused_by == "fiducial_pair:F5"

    def test_storing_the_same_pairs_again_marks_nothing(
        self, ruled: ProjectStore, builders: Any
    ) -> None:
        ruled.replace_fiducials(builders.pairs(), expected_revision=1)

        assert marked(ruled) == set()


class TestVolumes:
    def test_replacing_the_fixed_volume_marks_everything_computed_from_it(
        self, ruled: ProjectStore, builders: Any
    ) -> None:
        ruled.put(builders.volume(ruled, "vol_fixed", seed=21), expected_revision=1)

        assert marked(ruled) == {POINTS, POINT_TRANSFORM, IMAGES, *IMAGE_TRANSFORMS, PLAN}
        manifest = ruled.manifest
        for key in (POINTS, IMAGES, PLAN):
            assert manifest.invalidations[key].reason == (
                f"{key} is out of date because volume:vol_fixed changed."
            ), "the shortest chain is given: all three used the volume directly"
            assert manifest.invalidations[key].caused_by == "volume:vol_fixed"
        assert manifest.is_valid("volume:vol_fixed"), "the edited object itself stays valid"

    def test_replacing_the_moving_volume_leaves_what_never_used_it(
        self, ruled: ProjectStore, builders: Any
    ) -> None:
        ruled.put(builders.volume(ruled, "vol_moving", seed=22), expected_revision=1)

        assert marked(ruled) == {IMAGES, *IMAGE_TRANSFORMS}
        assert ruled.manifest.is_valid(POINTS)
        assert ruled.manifest.is_valid(PLAN)

    def test_a_new_volume_marks_nothing(self, ruled: ProjectStore, builders: Any) -> None:
        ruled.put(builders.volume(ruled, "vol_third", seed=23), expected_revision=0)

        assert marked(ruled) == set()


class TestTargetsAndCalibrations:
    def test_only_the_plan_to_the_edited_target_is_marked(
        self, ruled: ProjectStore, builders: Any
    ) -> None:
        ruled.put(builders.target("T-right", position_m=(0.2, -0.2, 0.01)), expected_revision=1)
        assert marked(ruled) == set()

        ruled.put(builders.target("T-left", position_m=(0.08, -0.19, -0.01)), expected_revision=1)
        assert marked(ruled) == {PLAN}
        mark = ruled.manifest.invalidations[PLAN]
        assert mark.reason == f"{PLAN} is out of date because target:T-left changed."
        assert mark.caused_by == "target:T-left"
        assert ruled.manifest.is_valid(POINTS)

    def test_a_removed_target_marks_its_plan(self, ruled: ProjectStore) -> None:
        ruled.remove("target:T-left", expected_revision=1)

        assert marked(ruled) == {PLAN}

    @pytest.mark.parametrize(
        ("builder", "key"),
        [
            ("camera_calibration", "camera_calibration:camera-cal"),
            ("board_calibration", "board_calibration:board-cal"),
        ],
    )
    def test_a_replaced_calibration_marks_the_plans_that_used_it(
        self, ruled: ProjectStore, builders: Any, builder: str, key: str
    ) -> None:
        ruled.put(getattr(builders, builder)(), expected_revision=1)

        assert marked(ruled) == {PLAN}
        assert ruled.manifest.invalidations[PLAN].reason == (
            f"{PLAN} is out of date because {key} changed."
        )

    def test_another_calibration_marks_nothing(self, ruled: ProjectStore, builders: Any) -> None:
        ruled.put(builders.camera_calibration("camera-spare"), expected_revision=0)

        assert marked(ruled) == set()

    def test_the_tool_transform_a_plan_used_is_its_tool_calibration(
        self, populated: Any, builders: Any
    ) -> None:
        tool = builders.transform("pointer-tool", FRAME_TOOL0, FRAME_POINTER_TIP)
        populated.store.put(tool, expected_revision=0)
        store = ProjectStore.open(
            populated.store.directory, invalidation_rule=dependency_invalidation_rule
        )

        # A transform no plan names is not anyone's input.
        store.put(
            builders.transform("spare-tool", FRAME_TOOL0, FRAME_POINTER_TIP), expected_revision=0
        )
        assert marked(store) == set()

        store.put(
            builders.transform("pointer-tool", FRAME_TOOL0, FRAME_POINTER_TIP), expected_revision=1
        )
        assert marked(store) == {PLAN}
        assert store.manifest.invalidations[PLAN].reason == (
            f"{PLAN} is out of date because tool_calibration:pointer-tool changed."
        )


class TestRegistrations:
    def test_a_registration_stored_again_marks_the_plan_and_not_itself(
        self, ruled: ProjectStore, builders: Any
    ) -> None:
        again = builders.point_registration(
            "reg-points", transform_id="T-phantom-from-image", fiducials_revision=1
        )

        def rerun(editor: Any) -> None:
            editor.put(
                builders.transform("T-phantom-from-image", FRAME_PHANTOM, FRAME_IMAGE_REFERENCE),
                expected_revision=1,
            )
            editor.put(again, expected_revision=1)

        ruled.apply(rerun)

        assert marked(ruled) == {PLAN}
        assert ruled.manifest.invalidations[PLAN].reason == (
            f"{PLAN} is out of date because {POINTS} changed."
        )
        assert ruled.manifest.revision_of(POINTS) == 2
        assert ruled.manifest.transforms["T-phantom-from-image"].valid

    def test_a_rerun_after_an_edit_is_stored_valid_in_the_save_that_marks_the_plan(
        self, ruled: ProjectStore, builders: Any
    ) -> None:
        """The new version and the fiducial edit in one save: the rule never marks what the
        edit itself stored."""
        pairs = builders.pairs()
        pairs[0] = pairs[0].updated(weight=2.0)

        def edit_and_rerun(editor: Any) -> None:
            editor.replace_fiducials(pairs, expected_revision=1)
            editor.put(
                builders.transform("T-phantom-from-image", FRAME_PHANTOM, FRAME_IMAGE_REFERENCE),
                expected_revision=1,
            )
            editor.put(
                builders.point_registration(
                    "reg-points", transform_id="T-phantom-from-image", fiducials_revision=2
                ),
                expected_revision=1,
            )

        ruled.apply(edit_and_rerun)

        assert marked(ruled) == {PLAN}
        assert ruled.manifest.is_valid(POINTS)
        assert ruled.manifest.transforms["T-phantom-from-image"].valid

    def test_a_removed_registration_marks_the_plan(self, ruled: ProjectStore) -> None:
        ruled.remove(POINTS, expected_revision=1)

        assert marked(ruled) == {PLAN}

    def test_an_image_registration_no_plan_used_marks_nothing_when_stored_again(
        self, ruled: ProjectStore, builders: Any, populated: Any
    ) -> None:
        ruled.put(
            builders.image_registration("reg-images", artifact_id=populated.resampled_artifact.id),
            expected_revision=1,
        )

        assert marked(ruled) == set()


class TestTheRuleItself:
    def test_it_reads_the_manifest_and_returns_requests_without_changing_anything(
        self, populated: Any
    ) -> None:
        manifest = populated.store.manifest
        changes = [
            Change(key="fiducial_pair:F1", kind=ChangeKind.UPDATED, old_revision=1, new_revision=2),
            Change(key="fiducial_pair:F2", kind=ChangeKind.UPDATED, old_revision=1, new_revision=2),
            Change(key="report:report-1", kind=ChangeKind.UPDATED, old_revision=1, new_revision=2),
        ]

        requests = list(dependency_invalidation_rule(manifest, changes))

        assert [request.key for request in requests] == [POINTS, POINT_TRANSFORM, PLAN]
        assert {request.caused_by for request in requests} == {"fiducial_pair:F1"}
        assert populated.store.manifest == manifest

    def test_no_change_and_unrelated_changes_request_nothing(self, populated: Any) -> None:
        manifest = populated.store.manifest
        unrelated = [
            Change(key="report:report-2", kind=ChangeKind.CREATED, old_revision=0, new_revision=1)
        ]

        assert list(dependency_invalidation_rule(manifest, [])) == []
        assert list(dependency_invalidation_rule(manifest, unrelated)) == []
