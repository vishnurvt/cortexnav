"""The navigation state, tracking assessment and planning preconditions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from mri_robot_core import models as m
from mri_robot_core import navigation as n
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.geometry import ApproachDirection


def codes(reasons: Any) -> set[ErrorCode]:
    return {item.code for item in reasons}


@pytest.fixture(params=["fixed", "moving"])
def state(request: Any) -> n.NavigationInputs:
    return request.getfixturevalue(f"{request.param}_state")


class TestValidState:
    def test_target_and_approach(self, state: n.NavigationInputs, kit: Any) -> None:
        nav = n.evaluate_navigation(state, kit.now)
        assert nav.valid, nav.reasons
        assert nav.chain_complete
        assert nav.target_in_phantom is not None
        np.testing.assert_allclose(nav.target_in_phantom.position_m, kit.target_phantom, atol=1e-12)
        expected = kit.T_base_from_phantom @ [*kit.target_phantom, 1.0]
        assert nav.target_in_base_link is not None
        np.testing.assert_allclose(nav.target_in_base_link.position_m, expected[:3], atol=1e-12)
        assert nav.approach is not None
        assert nav.approach_in_base_link is not None
        assert nav.approach_in_base_link.frame == "base_link"
        assert nav.approach_in_base_link.target_revision == 4
        np.testing.assert_allclose(
            nav.approach_in_base_link.tcp_pose.as_array(),
            kit.T_base_from_phantom @ nav.approach.approach.tcp_pose.as_array(),
            atol=1e-12,
        )
        assert nav.workspace is not None
        assert nav.workspace.passed

    def test_chain_table(self, moving_state: n.NavigationInputs, kit: Any) -> None:
        rows = n.evaluate_navigation(moving_state, kit.now).chain
        assert [row.name for row in rows] == [
            "T_base_link_from_camera",
            "T_camera_from_marker_board",
            "T_marker_board_from_phantom",
            "T_phantom_from_image_reference",
            "T_image_reference_from_image_moving:mov",
            "T_image_moving:mov_from_voxel:mov",
        ]
        tracked = rows[1]
        assert tracked.source == "tracking"
        assert tracked.age_s == pytest.approx(0.060)
        assert tracked.version is None
        assert [row.version for row in rows if row is not tracked] == [1, 1, 3, 2, 1]
        assert all(row.age_s is None for row in rows if row is not tracked)
        assert all(row.valid and row.reason is None for row in rows)

    def test_state_serialises(self, state: n.NavigationInputs, kit: Any) -> None:
        nav = n.evaluate_navigation(state, kit.now)
        assert n.NavigationState.model_validate_json(nav.model_dump_json()) == nav

    def test_user_choices(self, fixed_state: n.NavigationInputs, kit: Any) -> None:
        chosen = fixed_state.updated(
            approach_direction=ApproachDirection(vector=(0, 0, 1)), standoff_m=0.08
        )
        nav = n.evaluate_navigation(chosen, kit.now)
        assert nav.approach is not None
        assert nav.approach.direction_source == "user"
        assert nav.approach.approach.standoff_m == 0.08


class TestBrokenState:
    @pytest.mark.failure_scenario
    def test_moving_target_needs_its_image_registration(
        self, moving_state: n.NavigationInputs, kit: Any
    ) -> None:
        for change in (
            {"T_image_reference_from_image_moving": None},
            {"image_registration": None},
            {
                "image_registration": moving_state.image_registration.updated(
                    moving_volume_id="other"
                )
            },
        ):
            nav = n.evaluate_navigation(moving_state.updated(**change), kit.now)
            assert not nav.valid
            assert not nav.chain_complete
            assert ErrorCode.FRAME_CHAIN_INCOMPLETE in codes(nav.reasons)
            assert any("T_image_reference_from_image_moving:mov" in r.message for r in nav.reasons)
            assert nav.target_in_phantom is None
            assert nav.approach_in_base_link is None
            assert nav.T_base_link_from_phantom is not None  # tracking itself still works

    @pytest.mark.parametrize(
        ("change", "code"),
        [
            ({"target": None}, ErrorCode.NOT_FOUND),
            ({"volume": None}, ErrorCode.FRAME_CHAIN_INCOMPLETE),
            ({"point_registration": None}, ErrorCode.FRAME_CHAIN_INCOMPLETE),
            ({"T_phantom_from_image_reference": None}, ErrorCode.FRAME_CHAIN_INCOMPLETE),
            ({"camera_calibration": None}, ErrorCode.CALIBRATION_MISSING),
            ({"T_base_link_from_camera": None}, ErrorCode.CALIBRATION_MISSING),
            ({"board_calibration": None}, ErrorCode.CALIBRATION_MISSING),
            ({"T_marker_board_from_phantom": None}, ErrorCode.CALIBRATION_MISSING),
            ({"tracking": None}, ErrorCode.TRACKING_UNAVAILABLE),
            ({"standoff_m": 0.0}, ErrorCode.INVALID_INPUT),
            (
                {"approach_direction": ApproachDirection(vector=(0, 0, -1))},
                ErrorCode.INVALID_INPUT,
            ),
        ],
    )
    def test_missing_or_bad_part(
        self, fixed_state: n.NavigationInputs, kit: Any, change: dict[str, Any], code: ErrorCode
    ) -> None:
        nav = n.evaluate_navigation(fixed_state.updated(**change), kit.now)
        assert not nav.valid
        assert code in codes(nav.reasons)
        assert all(item.message and item.action for item in nav.reasons)

    def test_registration_status_and_staleness(
        self, fixed_state: n.NavigationInputs, kit: Any
    ) -> None:
        failed = fixed_state.point_registration.updated(
            status=m.RegistrationStatus.EXCESSIVE_RESIDUAL, status_detail="FRE 4.1 mm"
        )
        nav = n.evaluate_navigation(fixed_state.updated(point_registration=failed), kit.now)
        assert codes(nav.reasons) == {ErrorCode.REGISTRATION_QUALITY_FAILED}
        assert "FRE 4.1 mm" in nav.reasons[0].message
        row = nav.chain[3]
        assert not row.valid
        assert "FRE 4.1 mm" in (row.reason or "")

        edited = fixed_state.updated(current_revisions={"fiducials": 6, "volume:fix": 1})
        nav = n.evaluate_navigation(edited, kit.now)
        assert codes(nav.reasons) == {ErrorCode.REGISTRATION_QUALITY_FAILED}
        assert "fiducials revision 5 to 6" in nav.reasons[0].message
        assert nav.approach_in_base_link is not None  # shown, but marked as unusable
        assert not nav.valid

    def test_failed_image_registration_says_so(
        self, moving_state: n.NavigationInputs, kit: Any
    ) -> None:
        failed = moving_state.image_registration.updated(
            status=m.RegistrationStatus.FAILED_COMPUTATION,
            T_image_moving_from_image_reference_id=None,
            T_image_reference_from_image_moving_id=None,
        )
        nav = n.evaluate_navigation(
            moving_state.updated(
                image_registration=failed, T_image_reference_from_image_moving=None
            ),
            kit.now,
        )
        assert codes(nav.reasons) == {
            ErrorCode.REGISTRATION_QUALITY_FAILED,
            ErrorCode.FRAME_CHAIN_INCOMPLETE,
        }

    def test_mismatched_records(self, fixed_state: n.NavigationInputs, kit: Any) -> None:
        T = fixed_state.T_phantom_from_image_reference
        cases = [
            (
                {"T_phantom_from_image_reference": T.updated(id="other")},
                ErrorCode.INVALID_TRANSFORM,
            ),
            ({"T_phantom_from_image_reference": T.inverse()}, ErrorCode.FRAME_MISMATCH),
            (
                {"T_phantom_from_image_reference": T.invalidated("edited")},
                ErrorCode.INVALID_TRANSFORM,
            ),
            (
                {"camera_calibration": fixed_state.camera_calibration.updated(id="cam-2")},
                ErrorCode.CALIBRATION_INVALID,
            ),
            (
                {
                    "T_base_link_from_camera": fixed_state.T_base_link_from_camera.updated(
                        id="unrecorded"
                    )
                },
                ErrorCode.CALIBRATION_INVALID,
            ),
            (
                {"target": fixed_state.target.updated(source_volume_id="other")},
                ErrorCode.FRAME_MISMATCH,
            ),
        ]
        for change, code in cases:
            nav = n.evaluate_navigation(fixed_state.updated(**change), kit.now)
            assert not nav.valid
            assert code in codes(nav.reasons)

    def test_target_outside_image_and_phantom(
        self, fixed_state: n.NavigationInputs, kit: Any
    ) -> None:
        target = fixed_state.target
        far = target.updated(position_m=target.as_array() + np.array([0.5, 0, 0]))
        nav = n.evaluate_navigation(fixed_state.updated(target=far), kit.now)
        assert codes(nav.reasons) == {ErrorCode.INVALID_INPUT, ErrorCode.TARGET_OUTSIDE_PHANTOM}

    def test_every_failure_is_listed(self, fixed_state: n.NavigationInputs, kit: Any) -> None:
        broken = fixed_state.updated(
            target=None,
            point_registration=None,
            board_calibration=None,
            tracking=kit.sample(acquired_ns=kit.now - 900 * kit.ms),
            robot=None,
            scene=None,
        )
        ready = n.check_planning(broken, kit.now)
        assert codes(ready.reasons) == {
            ErrorCode.NOT_FOUND,
            ErrorCode.FRAME_CHAIN_INCOMPLETE,
            ErrorCode.CALIBRATION_MISSING,
            ErrorCode.TRACKING_STALE,
            ErrorCode.BRIDGE_UNAVAILABLE,
            ErrorCode.SCENE_NOT_LOADED,
        }
        with pytest.raises(CortexNavError) as info:
            ready.require_allowed()
        assert len(info.value.details["reasons"]) == len(ready.reasons)

    def test_empty_project(self, fixed_state: n.NavigationInputs, kit: Any) -> None:
        empty = n.NavigationInputs(workcell=fixed_state.workcell, phantom=fixed_state.phantom)
        nav = n.evaluate_navigation(empty, kit.now)
        assert not nav.valid
        assert len(nav.chain) == 4
        assert not any(row.valid for row in nav.chain)

    def test_duplicate_transform_ids_are_a_reason(
        self, fixed_state: n.NavigationInputs, kit: Any
    ) -> None:
        clash = fixed_state.updated(
            T_base_link_from_camera=fixed_state.T_base_link_from_camera.updated(id="T-board-ph"),
            camera_calibration=fixed_state.camera_calibration.updated(
                T_base_link_from_camera_id="T-board-ph"
            ),
        )
        nav = n.evaluate_navigation(clash, kit.now)
        assert not nav.valid


class TestTrackingAge:
    @pytest.mark.gate
    def test_timeout_gate(self, fixed_state: n.NavigationInputs, kit: Any) -> None:
        """Gate: invalidity is raised after the age limit and before execution can proceed."""
        snapshot = n.build_plan_snapshot(
            fixed_state, n.check_planning(fixed_state, kit.now), kit.utc
        )
        acquired = fixed_state.tracking.acquisition_monotonic_ns
        at_limit = acquired + 250 * kit.ms
        assert n.evaluate_navigation(fixed_state, at_limit).valid
        n.begin_execution(snapshot, fixed_state, at_limit)
        for late in (at_limit + 1, at_limit + 5000 * kit.ms):
            nav = n.evaluate_navigation(fixed_state, late)
            assert codes(nav.reasons) == {ErrorCode.TRACKING_STALE}
            assert nav.T_base_link_from_phantom is not None
            assert not nav.T_base_link_from_phantom.valid
            with pytest.raises(CortexNavError) as info:
                n.begin_execution(snapshot, fixed_state, late)
            assert info.value.code is ErrorCode.TRACKING_STALE

    def test_reprocessing_does_not_refresh(self, kit: Any) -> None:
        old = kit.sample(acquired_ns=kit.now - 400 * kit.ms, processed_ns=kit.now - kit.ms)
        result = n.assess_tracking(old, None, kit.now, 0.25)
        assert not result.usable
        assert result.reason.code is ErrorCode.TRACKING_STALE
        assert result.onset_monotonic_ns == kit.now - 150 * kit.ms

    def test_a_missed_frame_keeps_a_recent_pose(self, kit: Any) -> None:
        accepted = kit.sample()
        missed = kit.rejected(m.TrackingValidity.DROPPED_FRAME)
        assert n.assess_tracking(missed, accepted, kit.now, 0.25).usable
        later = n.assess_tracking(missed, accepted, kit.now + 200 * kit.ms, 0.25)
        assert later.reason.code is ErrorCode.TRACKING_STALE
        alone = n.assess_tracking(missed, None, kit.now, 0.25)
        assert alone.reason.code is ErrorCode.TRACKING_UNAVAILABLE

    @pytest.mark.parametrize(
        ("why", "code"),
        [
            (m.TrackingValidity.AMBIGUOUS_POSE, ErrorCode.TRACKING_AMBIGUOUS),
            (m.TrackingValidity.CALIBRATION_MISSING, ErrorCode.CALIBRATION_MISSING),
            (m.TrackingValidity.HIGH_REPROJECTION_ERROR, ErrorCode.TRACKING_UNAVAILABLE),
            (m.TrackingValidity.INCONSISTENT_MOTION, ErrorCode.TRACKING_UNAVAILABLE),
        ],
    )
    def test_evidence_against_the_pose_blocks_at_once(
        self, kit: Any, why: m.TrackingValidity, code: ErrorCode
    ) -> None:
        result = n.assess_tracking(kit.rejected(why), kit.sample(), kit.now, 0.25)
        assert not result.usable
        assert result.reason.code is code
        recovered = kit.sample(sequence=42, acquired_ns=kit.now - kit.ms, processed_ns=kit.now)
        assert n.assess_tracking(recovered, kit.sample(), kit.now, 0.25).usable
        # An older rejected frame that arrives late does not displace a newer accepted one.
        stray = kit.rejected(why, acquired_ns=kit.now - 200 * kit.ms)
        assert n.assess_tracking(stray, kit.sample(), kit.now, 0.25).usable

    def test_future_sample_is_refused(self, kit: Any) -> None:
        slightly = kit.sample(acquired_ns=kit.now + 10 * kit.ms)
        assert n.assess_tracking(slightly, None, kit.now, 0.25).usable
        far = kit.sample(acquired_ns=kit.now + 500 * kit.ms)
        result = n.assess_tracking(far, None, kit.now, 0.25)
        assert not result.usable
        assert "different clocks" in result.reason.action


class TestPlanningPreconditions:
    def test_allowed(self, state: n.NavigationInputs, kit: Any) -> None:
        ready = n.check_planning(state, kit.now)
        assert ready.allowed, ready.reasons
        assert ready.require_allowed() is ready

    @pytest.mark.parametrize(
        ("change", "code"),
        [
            ({"connected": False}, ErrorCode.BRIDGE_UNAVAILABLE),
            ({"ready": False}, ErrorCode.ROBOT_NOT_READY),
            ({"joint_state": None}, ErrorCode.ROBOT_NOT_READY),
            ({"action_state": m.RobotActionState.EXECUTING}, ErrorCode.ROBOT_NOT_READY),
            ({"action_state": m.RobotActionState.UNKNOWN}, ErrorCode.ROBOT_NOT_READY),
            ({"observed_monotonic_ns": 1}, ErrorCode.ROBOT_NOT_READY),
            ({"scene_label": None}, ErrorCode.SCENE_NOT_LOADED),
            ({"scene_label": "builtin-default-workcell-1"}, ErrorCode.SCENE_NOT_LOADED),
        ],
    )
    @pytest.mark.failure_scenario
    def test_robot_and_scene(
        self, fixed_state: n.NavigationInputs, kit: Any, change: dict[str, Any], code: ErrorCode
    ) -> None:
        robot = fixed_state.robot.updated(**change)
        ready = n.check_planning(fixed_state.updated(robot=robot), kit.now)
        assert codes(ready.reasons) == {code}

    def test_finished_action_does_not_block(
        self, fixed_state: n.NavigationInputs, kit: Any
    ) -> None:
        robot = fixed_state.robot.updated(action_state=m.RobotActionState.SUCCEEDED)
        assert n.check_planning(fixed_state.updated(robot=robot), kit.now).allowed

    def test_scene_must_match_the_phantom_pose(
        self, fixed_state: n.NavigationInputs, kit: Any
    ) -> None:
        shifted = fixed_state.updated(tracking=kit.sample(kit.moved(0.03)))
        ready = n.check_planning(shifted, kit.now)
        assert codes(ready.reasons) == {ErrorCode.SCENE_NOT_LOADED}
        assert "30.00 mm" in ready.reasons[0].message
