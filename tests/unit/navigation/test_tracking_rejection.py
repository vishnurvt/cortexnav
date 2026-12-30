"""A rejected pose stays rejected until a later acquisition is accepted."""

from __future__ import annotations

from typing import Any

import pytest

from mri_robot_core import models as m
from mri_robot_core import navigation as n
from mri_robot_core.errors import ErrorCode


def _three_frames(kit: Any) -> tuple[m.TrackingSample, m.TrackingSample, m.TrackingSample]:
    """An accepted pose, then a rejected jump, then a frame in which the board was not seen."""
    accepted = kit.sample(sequence=40, acquired_ns=kit.now - 150 * kit.ms)
    jump = kit.rejected(
        m.TrackingValidity.INCONSISTENT_MOTION, sequence=41, acquired_ns=kit.now - 100 * kit.ms
    )
    unseen = kit.rejected(
        m.TrackingValidity.NO_DETECTION, sequence=42, acquired_ns=kit.now - 50 * kit.ms
    )
    return accepted, jump, unseen


class TestRejectionPersists:
    def test_an_unseen_frame_does_not_bring_back_a_pose_rejected_before_it(self, kit: Any) -> None:
        accepted, jump, unseen = _three_frames(kit)
        # Judged on the newest sample alone, the earlier pose would look usable again.
        assert n.assess_tracking(unseen, accepted, kit.now, 0.25).usable
        result = n.assess_tracking(unseen, accepted, kit.now, 0.25, jump)
        assert not result.usable
        assert result.reason.code is ErrorCode.TRACKING_UNAVAILABLE
        assert result.reason.details["validity_reason"] == "inconsistent_motion"
        assert result.onset_monotonic_ns == jump.processing_monotonic_ns
        assert result.sample == accepted

    def test_a_later_acceptance_lifts_the_rejection(self, kit: Any) -> None:
        accepted, jump, _ = _three_frames(kit)
        recovered = kit.sample(sequence=43, acquired_ns=kit.now - 20 * kit.ms)
        result = n.assess_tracking(recovered, accepted, kit.now, 0.25, jump)
        assert result.usable
        assert result.sample == recovered

    def test_a_rejection_older_than_the_accepted_pose_is_ignored(self, kit: Any) -> None:
        accepted = kit.sample(sequence=44, acquired_ns=kit.now - 30 * kit.ms)
        stale_rejection = kit.rejected(
            m.TrackingValidity.AMBIGUOUS_POSE, sequence=39, acquired_ns=kit.now - 200 * kit.ms
        )
        assert n.assess_tracking(accepted, accepted, kit.now, 0.25, stale_rejection).usable

    def test_an_unobserved_frame_passed_as_last_rejected_has_no_effect(self, kit: Any) -> None:
        accepted, _, unseen = _three_frames(kit)
        assert n.assess_tracking(unseen, accepted, kit.now, 0.25, unseen).usable

    def test_only_a_rejection_and_no_newest_sample_is_still_reported(self, kit: Any) -> None:
        _, jump, _ = _three_frames(kit)
        result = n.assess_tracking(None, None, kit.now, 0.25, jump)
        assert not result.usable
        assert result.reason.details["validity_reason"] == "inconsistent_motion"

    @pytest.mark.parametrize(
        ("reason", "expected"),
        [
            (m.TrackingValidity.AMBIGUOUS_POSE, True),
            (m.TrackingValidity.HIGH_REPROJECTION_ERROR, True),
            (m.TrackingValidity.INCONSISTENT_MOTION, True),
            (m.TrackingValidity.UNCERTAIN_POSE, True),
            (m.TrackingValidity.NO_DETECTION, False),
            (m.TrackingValidity.INSUFFICIENT_MARKERS, False),
            (m.TrackingValidity.DROPPED_FRAME, False),
        ],
    )
    def test_which_rejections_speak_against_the_pose(
        self, kit: Any, reason: m.TrackingValidity, expected: bool
    ) -> None:
        assert n.speaks_against_pose(kit.rejected(reason)) is expected

    def test_accepted_and_missing_samples_do_not_speak_against_the_pose(self, kit: Any) -> None:
        assert not n.speaks_against_pose(kit.sample())
        assert not n.speaks_against_pose(None)

    def test_navigation_state_keeps_the_rejection_in_force(
        self, kit: Any, fixed_state: n.NavigationInputs
    ) -> None:
        accepted, jump, unseen = _three_frames(kit)
        state = fixed_state.updated(
            tracking=unseen, last_accepted_tracking=accepted, last_rejected_tracking=jump
        )
        nav = n.evaluate_navigation(state, kit.now)
        assert ErrorCode.TRACKING_UNAVAILABLE in {reason.code for reason in nav.reasons}
        without = fixed_state.updated(tracking=unseen, last_accepted_tracking=accepted)
        assert ErrorCode.TRACKING_UNAVAILABLE not in {
            reason.code for reason in n.evaluate_navigation(without, kit.now).reasons
        }
