"""The frame graph: chains, inverses, ambiguity, cycles, validity and the standard chain.

Expected matrices are plain NumPy products of the stored matrices and NumPy's general
inverse; expected landmark positions are the hand-derived literals from ``conftest.py``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.frames import (
    DEFAULT_CYCLE_ROTATION_TOLERANCE_RAD,
    DEFAULT_CYCLE_TRANSLATION_TOLERANCE_M,
    ChainLink,
    CycleReport,
    FrameGraph,
    ResolvedTransform,
    StandardChain,
    build_standard_chain,
    standard_chain_frames,
)
from mri_robot_core.models import (
    Point,
    Target,
    Transform,
    TransformKind,
    TransformLifetime,
)

Array = NDArray[np.float64]
MakeTransform = Callable[..., Transform]

VOXEL = "voxel:vol_fixed"
MOVING = "image_moving:vol_moving"
MOVING_VOXEL = "voxel:vol_moving"


@contextmanager
def raises(code: ErrorCode, *fragments: str) -> Iterator[pytest.ExceptionInfo[CortexNavError]]:
    """Expect a ``CortexNavError`` with this code whose message contains every fragment."""
    with pytest.raises(CortexNavError) as caught:
        yield caught
    error = caught.value
    assert error.code is code, f"expected {code}, got {error.code}: {error.message}"
    for fragment in fragments:
        assert fragment in error.message, f"{fragment!r} not in {error.message!r}"


def fixed_graph(parts: Any) -> FrameGraph:
    """The five transforms of the fixed-image chain, added in a scrambled order."""
    return FrameGraph(
        [
            parts.T_marker_board_from_phantom,
            parts.A_image_reference_from_voxel,
            parts.T_base_link_from_camera,
            parts.T_phantom_from_image_reference,
            parts.T_camera_from_marker_board,
        ]
    )


def fixed_product(parts: Any) -> Array:
    """``T_base_link_from_voxel`` as a plain product of the stored matrices."""
    return (
        parts.T_base_link_from_camera.as_array()
        @ parts.T_camera_from_marker_board.as_array()
        @ parts.T_marker_board_from_phantom.as_array()
        @ parts.T_phantom_from_image_reference.as_array()
        @ parts.A_image_reference_from_voxel.as_array()
    )


def base_from_phantom(parts: Any) -> Array:
    return (
        parts.T_base_link_from_camera.as_array()
        @ parts.T_camera_from_marker_board.as_array()
        @ parts.T_marker_board_from_phantom.as_array()
    )


# --------------------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------------------


class TestResolve:
    def test_chain_equals_the_hand_written_product(self, chain_parts) -> None:
        resolved = fixed_graph(chain_parts).resolve("base_link", VOXEL)
        assert np.allclose(resolved.as_array(), fixed_product(chain_parts), rtol=0, atol=1e-15)
        assert resolved.name == f"T_base_link_from_{VOXEL}"
        assert (resolved.parent_frame, resolved.child_frame) == ("base_link", VOXEL)
        assert resolved.kind is TransformKind.AFFINE
        assert resolved.valid
        assert resolved.invalid_reasons == ()
        assert resolved.matrix[3] == (0.0, 0.0, 0.0, 1.0)

    def test_every_link_is_listed_in_order_with_its_provenance(self, chain_parts) -> None:
        resolved = fixed_graph(chain_parts).resolve("base_link", VOXEL)
        assert [link.name for link in resolved.links] == [
            "T_base_link_from_camera",
            "T_camera_from_marker_board",
            "T_marker_board_from_phantom",
            "T_phantom_from_image_reference",
            f"T_image_reference_from_{VOXEL}",
        ]
        assert resolved.transform_ids == (
            "camera-calibration",
            "tracking-41",
            "board-calibration",
            "point-registration",
            "affine-fixed",
        )
        assert [link.transform.source for link in resolved.links] == [
            "camera_calibration",
            "tracking",
            "board_calibration",
            "fiducial_registration",
            "image_geometry",
        ]
        assert [link.transform.version for link in resolved.links] == [1, 1, 2, 3, 1]
        assert not any(link.inverted for link in resolved.links)
        assert resolved.links[1].transform.timestamp_utc == "2026-03-01T12:00:00.250000Z"
        assert all(link.transform.valid for link in resolved.links)

    def test_matrix_is_the_product_of_the_link_matrices(self, chain_parts) -> None:
        resolved = fixed_graph(chain_parts).resolve("phantom", "base_link")
        product = np.eye(4)
        for link in resolved.links:
            product = product @ np.array(link.matrix)
        assert np.allclose(resolved.as_array(), product, rtol=0, atol=1e-15)

    def test_landmarks_reach_the_robot_base(self, chain_parts, oblique_image) -> None:
        # Independent route: start from the hand-derived RAS-metre positions and apply the
        # three rigid steps one at a time.
        expected = oblique_image.ras_m
        for transform in (
            chain_parts.T_phantom_from_image_reference,
            chain_parts.T_marker_board_from_phantom,
            chain_parts.T_camera_from_marker_board,
            chain_parts.T_base_link_from_camera,
        ):
            matrix = transform.as_array()
            expected = expected @ matrix[:3, :3].T + matrix[:3, 3]
        resolved = fixed_graph(chain_parts).resolve("base_link", VOXEL).as_array()
        positions = oblique_image.indices @ resolved[:3, :3].T + resolved[:3, 3]
        assert np.max(np.linalg.norm(positions - expected, axis=1)) < 1e-12

    def test_inverse_direction_uses_inverted_links(self, chain_parts) -> None:
        graph = fixed_graph(chain_parts)
        resolved = graph.resolve(VOXEL, "base_link")
        expected = np.linalg.inv(fixed_product(chain_parts))
        assert np.allclose(resolved.as_array(), expected, rtol=1e-12, atol=1e-9)
        assert all(link.inverted for link in resolved.links)
        assert resolved.links[0].name == f"T_{VOXEL}_from_image_reference"
        assert resolved.links[-1].name == "T_camera_from_base_link"
        assert resolved.transform_ids == graph.resolve("base_link", VOXEL).transform_ids[::-1]
        first = resolved.links[-1]
        assert np.allclose(
            np.array(first.matrix),
            np.linalg.inv(chain_parts.T_base_link_from_camera.as_array()),
            rtol=0,
            atol=1e-15,
        )
        assert first.transform == chain_parts.T_base_link_from_camera

    def test_forward_and_backward_cancel(self, chain_parts) -> None:
        graph = fixed_graph(chain_parts)
        forward = graph.resolve("base_link", "image_reference").as_array()
        backward = graph.resolve("image_reference", "base_link").as_array()
        assert np.max(np.abs(forward @ backward - np.eye(4))) < 1e-14

    def test_a_transform_stored_backwards_is_inverted_once(self, chain_parts) -> None:
        stored_backwards = chain_parts.T_base_link_from_camera.inverse(id="camera-from-base")
        graph = FrameGraph(
            [
                stored_backwards,
                chain_parts.T_camera_from_marker_board,
                chain_parts.T_marker_board_from_phantom,
            ]
        )
        resolved = graph.resolve("base_link", "phantom")
        assert np.allclose(resolved.as_array(), base_from_phantom(chain_parts), rtol=0, atol=1e-14)
        assert [link.inverted for link in resolved.links] == [True, False, False]
        assert resolved.links[0].name == "T_base_link_from_camera"
        assert resolved.links[0].transform.name == "T_camera_from_base_link"
        assert resolved.kind is TransformKind.RIGID

    def test_mixed_direction_path(self, chain_parts) -> None:
        graph = fixed_graph(chain_parts)
        resolved = graph.resolve("camera", "image_reference")
        expected = (
            chain_parts.T_camera_from_marker_board.as_array()
            @ chain_parts.T_marker_board_from_phantom.as_array()
            @ chain_parts.T_phantom_from_image_reference.as_array()
        )
        assert np.allclose(resolved.as_array(), expected, rtol=0, atol=1e-15)
        sideways = graph.resolve("marker_board", "base_link")
        assert np.allclose(
            sideways.as_array(),
            np.linalg.inv(
                chain_parts.T_base_link_from_camera.as_array()
                @ chain_parts.T_camera_from_marker_board.as_array()
            ),
            rtol=0,
            atol=1e-14,
        )

    def test_resolving_a_frame_to_itself_is_the_identity(self, chain_parts) -> None:
        resolved = fixed_graph(chain_parts).resolve("phantom", "phantom")
        assert np.array_equal(resolved.as_array(), np.eye(4))
        assert resolved.links == ()
        assert resolved.valid

    def test_frame_names_are_checked(self, chain_parts) -> None:
        graph = fixed_graph(chain_parts)
        with raises(ErrorCode.INVALID_INPUT, "parent_frame", "unknown frame 'robot'"):
            graph.resolve("robot", "phantom")
        with raises(ErrorCode.INVALID_INPUT, "child_frame", "'Phantom'"):
            graph.resolve("base_link", "Phantom")

    def test_only_transform_records_can_be_added(self, chain_parts) -> None:
        with raises(ErrorCode.INVALID_INPUT, "bare matrix"):
            FrameGraph().add(np.eye(4))  # type: ignore[arg-type]
        with raises(ErrorCode.INVALID_INPUT, "bare matrix"):
            FrameGraph([chain_parts.T_base_link_from_camera.as_array()])  # type: ignore[list-item]


# --------------------------------------------------------------------------------------
# Missing links
# --------------------------------------------------------------------------------------


class TestIncompleteChain:
    def test_missing_tracking_names_the_two_disconnected_groups(self, chain_parts) -> None:
        graph = FrameGraph(
            [
                chain_parts.T_base_link_from_camera,
                chain_parts.T_marker_board_from_phantom,
                chain_parts.T_phantom_from_image_reference,
                chain_parts.A_image_reference_from_voxel,
            ]
        )
        with raises(
            ErrorCode.FRAME_CHAIN_INCOMPLETE,
            f"T_base_link_from_{VOXEL} cannot be resolved",
            "'base_link' is connected only to 'camera'",
            f"'{VOXEL}' is connected only to 'image_reference', 'marker_board', 'phantom'",
        ) as caught:
            graph.resolve("base_link", VOXEL)
        assert caught.value.details == {
            "parent_frame": "base_link",
            "child_frame": VOXEL,
            "parent_group": ["base_link", "camera"],
            "child_group": ["image_reference", "marker_board", "phantom", VOXEL],
        }
        assert caught.value.affected == f"T_base_link_from_{VOXEL}"
        assert caught.value.recoverable

    def test_frame_without_any_transform(self, chain_parts) -> None:
        graph = FrameGraph([chain_parts.T_base_link_from_camera])
        with raises(ErrorCode.FRAME_CHAIN_INCOMPLETE, "'tool0' has no transform in the graph"):
            graph.resolve("base_link", "tool0")
        with raises(ErrorCode.FRAME_CHAIN_INCOMPLETE, "'phantom' has no transform in the graph"):
            FrameGraph().resolve("phantom", "camera")

    def test_missing_links_names_the_absent_steps(self, chain_parts) -> None:
        graph = FrameGraph(
            [
                chain_parts.T_base_link_from_camera,
                chain_parts.T_phantom_from_image_reference,
                chain_parts.A_image_reference_from_voxel,
            ]
        )
        frames = standard_chain_frames("image_reference", VOXEL)
        assert graph.missing_links(frames) == (
            "T_camera_from_marker_board",
            "T_marker_board_from_phantom",
        )
        assert fixed_graph(chain_parts).missing_links(frames) == ()

    def test_connectivity_queries(self, chain_parts) -> None:
        graph = FrameGraph(
            [chain_parts.T_base_link_from_camera, chain_parts.T_marker_board_from_phantom]
        )
        assert graph.is_connected("camera", "base_link")
        assert not graph.is_connected("camera", "phantom")
        assert graph.connected_frames("phantom") == {"phantom", "marker_board"}
        assert graph.connected_frames("tool0") == {"tool0"}
        assert graph.has_frame("camera")
        assert not graph.has_frame("tool0")
        assert graph.frames == ("base_link", "camera", "marker_board", "phantom")


# --------------------------------------------------------------------------------------
# Ambiguity and redundancy
# --------------------------------------------------------------------------------------


class TestAmbiguousPaths:
    def test_duplicate_edge_is_refused(self, chain_parts, make_transform: MakeTransform) -> None:
        graph = fixed_graph(chain_parts)
        duplicate = make_transform("base_link", "camera", id="second-camera-calibration")
        with raises(
            ErrorCode.AMBIGUOUS_FRAME_PATH,
            "second-camera-calibration",
            "would create a second path between 'base_link' and 'camera'",
            "T_base_link_from_camera",
        ) as caught:
            graph.add(duplicate)
        assert caught.value.details["existing_transform_ids"] == ["camera-calibration"]
        assert len(graph) == 5
        assert "second-camera-calibration" not in graph

    def test_reversed_duplicate_is_refused(
        self, chain_parts, make_transform: MakeTransform
    ) -> None:
        graph = fixed_graph(chain_parts)
        with raises(ErrorCode.AMBIGUOUS_FRAME_PATH, "T_camera_from_base_link"):
            graph.add(make_transform("camera", "base_link", id="reversed"))

    def test_shortcut_across_an_existing_chain_is_refused(
        self, chain_parts, make_transform: MakeTransform
    ) -> None:
        graph = fixed_graph(chain_parts)
        shortcut = make_transform(
            "base_link", "phantom", base_from_phantom(chain_parts), id="shortcut"
        )
        with raises(
            ErrorCode.AMBIGUOUS_FRAME_PATH,
            "T_base_link_from_camera @ T_camera_from_marker_board @ T_marker_board_from_phantom",
        ):
            graph.add(shortcut)
        assert graph.resolve("base_link", "phantom").transform_ids == (
            "camera-calibration",
            "tracking-41",
            "board-calibration",
        )

    def test_duplicate_id_is_refused(self, chain_parts, make_transform: MakeTransform) -> None:
        graph = fixed_graph(chain_parts)
        with raises(ErrorCode.INVALID_INPUT, "already holds a transform with id 'tracking-41'"):
            graph.add(make_transform("base_link", "tool0", id="tracking-41"))

    def test_a_voxel_grid_has_one_affine(self, chain_parts) -> None:
        graph = fixed_graph(chain_parts)
        second = chain_parts.A_image_reference_from_voxel.updated(
            id="another-affine", parent_frame="image_moving:vol_fixed"
        )
        with raises(ErrorCode.AMBIGUOUS_FRAME_PATH, "already has its voxel affine", "affine-fixed"):
            graph.add(second)


class TestRedundantPaths:
    def test_consistent_redundant_path_is_accepted_and_reported(
        self, chain_parts, make_transform: MakeTransform
    ) -> None:
        graph = fixed_graph(chain_parts)
        redundant = make_transform(
            "base_link",
            "phantom",
            base_from_phantom(chain_parts),
            id="hand-eye-check",
            calibration_id="hand-eye-1",
        )
        report = graph.add(redundant, redundant=True)
        assert isinstance(report, CycleReport)
        assert report.consistent
        assert report.transform_id == "hand-eye-check"
        assert (report.parent_frame, report.child_frame) == ("base_link", "phantom")
        assert report.path_transform_ids == (
            "camera-calibration",
            "tracking-41",
            "board-calibration",
        )
        assert report.translation_error_m < 1e-14
        assert report.rotation_error_rad < 1e-14
        assert report.translation_tolerance_m == DEFAULT_CYCLE_TRANSLATION_TOLERANCE_M == 1e-6
        assert report.rotation_tolerance_rad == DEFAULT_CYCLE_ROTATION_TOLERANCE_RAD == 1e-6
        assert graph.redundant_transforms() == (redundant,)
        assert graph.get("hand-eye-check") == redundant
        assert len(graph) == 6

    def test_redundant_path_is_never_used_to_resolve(
        self, chain_parts, make_transform: MakeTransform
    ) -> None:
        graph = fixed_graph(chain_parts)
        graph.add(
            make_transform("base_link", "phantom", base_from_phantom(chain_parts), id="check"),
            redundant=True,
        )
        resolved = graph.resolve("base_link", "phantom")
        assert resolved.transform_ids == ("camera-calibration", "tracking-41", "board-calibration")
        assert "check" not in [t.id for t in graph.transforms()]

    def test_inconsistent_cycle_reports_metres_and_degrees(
        self, chain_parts, make_transform: MakeTransform
    ) -> None:
        graph = fixed_graph(chain_parts)
        off = base_from_phantom(chain_parts)
        off[:3, 3] += [0.0003, 0.0, 0.0004]  # 0.5 mm
        off[:3, :3] = off[:3, :3] @ Rotation.from_euler("y", 0.2, degrees=True).as_matrix()
        with raises(
            ErrorCode.FRAME_CYCLE_INCONSISTENT,
            "T_base_link_from_phantom",
            "'drifted'",
            "0.0005 m and 0.2 degrees",
            "camera-calibration, tracking-41, board-calibration",
        ) as caught:
            graph.add(make_transform("base_link", "phantom", off, id="drifted"), redundant=True)
        details = caught.value.details
        assert details["translation_error_m"] == pytest.approx(0.0005, abs=1e-12)
        assert details["rotation_error_deg"] == pytest.approx(0.2, abs=1e-10)
        assert details["rotation_error_rad"] == pytest.approx(math.radians(0.2), abs=1e-12)
        assert details["consistent"] is False
        assert "drifted" not in graph

    def test_a_stated_looser_tolerance_accepts_measured_redundancy(
        self, chain_parts, make_transform: MakeTransform
    ) -> None:
        graph = fixed_graph(chain_parts)
        off = base_from_phantom(chain_parts)
        off[:3, 3] += [0.0003, 0.0, 0.0004]
        report = graph.add(
            make_transform("base_link", "phantom", off, id="second-measurement"),
            redundant=True,
            translation_tolerance_m=0.001,
            rotation_tolerance_rad=math.radians(0.1),
        )
        assert report is not None
        assert report.consistent
        assert report.translation_error_m == pytest.approx(0.0005, abs=1e-12)
        assert report.translation_tolerance_m == 0.001

    def test_graph_level_tolerances(self, chain_parts, make_transform: MakeTransform) -> None:
        loose = FrameGraph(
            [chain_parts.T_base_link_from_camera],
            cycle_translation_tolerance_m=0.01,
            cycle_rotation_tolerance_rad=0.01,
        )
        off = chain_parts.T_base_link_from_camera.as_array()
        off[:3, 3] += [0.004, 0.0, 0.0]
        report = loose.add(make_transform("base_link", "camera", off, id="second"), redundant=True)
        assert report is not None
        assert report.consistent
        for bad in (0.0, -1.0, math.nan, math.inf, "1e-6"):
            with raises(ErrorCode.INVALID_INPUT, "positive finite number"):
                FrameGraph(cycle_translation_tolerance_m=bad)  # type: ignore[arg-type]
        with raises(ErrorCode.INVALID_INPUT, "rotation_tolerance_rad"):
            loose.add(
                make_transform("camera", "base_link", id="third"),
                redundant=True,
                rotation_tolerance_rad=0.0,
            )

    def test_factor_1000_unit_error_is_detected_by_the_cycle(
        self, chain_parts, make_transform: MakeTransform
    ) -> None:
        graph = fixed_graph(chain_parts)
        in_millimetres = base_from_phantom(chain_parts)
        in_millimetres[:3, 3] *= 1000.0  # still a rigid matrix, so only the cycle can tell
        with raises(ErrorCode.FRAME_CYCLE_INCONSISTENT) as caught:
            graph.add(
                make_transform("base_link", "phantom", in_millimetres, id="mm"), redundant=True
            )
        true_distance = float(np.linalg.norm(base_from_phantom(chain_parts)[:3, 3]))
        assert caught.value.details["translation_error_m"] == pytest.approx(999.0 * true_distance)
        assert caught.value.details["rotation_error_rad"] < 1e-14

    def test_left_right_flip_is_detected_by_the_cycle(
        self, chain_parts, make_transform: MakeTransform
    ) -> None:
        # The same registration left in LPS axes: a valid rigid matrix, but a different one.
        graph = fixed_graph(chain_parts)
        correct = chain_parts.T_phantom_from_image_reference.as_array()
        flip = np.diag([-1.0, -1.0, 1.0, 1.0])
        left_in_lps = flip @ correct @ flip
        with raises(ErrorCode.FRAME_CYCLE_INCONSISTENT) as caught:
            graph.add(
                make_transform("phantom", "image_reference", left_in_lps, id="lps"), redundant=True
            )
        assert caught.value.details["translation_error_m"] > 1e-3
        assert caught.value.details["rotation_error_deg"] > 1.0

    def test_both_directions_of_one_registration_form_a_checked_cycle(self, chain_parts) -> None:
        forward = chain_parts.T_image_reference_from_image_moving
        graph = FrameGraph([forward])
        report = graph.add(forward.inverse(id="moving-from-reference"), redundant=True)
        assert report is not None
        assert report.consistent
        assert report.translation_error_m < 1e-14
        not_inverse = forward.updated(
            id="wrong-direction", parent_frame=MOVING, child_frame="image_reference"
        )
        with raises(ErrorCode.FRAME_CYCLE_INCONSISTENT):
            graph.add(not_inverse, redundant=True)

    def test_redundant_needs_an_existing_path(
        self, chain_parts, make_transform: MakeTransform
    ) -> None:
        graph = FrameGraph([chain_parts.T_base_link_from_camera])
        with raises(ErrorCode.INVALID_INPUT, "are not connected yet"):
            graph.add(make_transform("base_link", "phantom", id="early"), redundant=True)

    def test_cycles_are_rechecked_after_a_link_is_replaced(
        self, chain_parts, make_transform: MakeTransform
    ) -> None:
        graph = fixed_graph(chain_parts)
        graph.add(
            make_transform("base_link", "phantom", base_from_phantom(chain_parts), id="check"),
            redundant=True,
        )
        assert [report.consistent for report in graph.require_consistent_cycles()] == [True]
        moved = chain_parts.T_camera_from_marker_board.as_array()
        moved[:3, 3] += [0.0, 0.01, 0.0]
        graph.replace(
            make_transform(
                "camera",
                "marker_board",
                moved,
                id="tracking-42",
                lifetime=TransformLifetime.TRANSIENT,
                acquisition_monotonic_ns=5_033_000_000,
            )
        )
        (report,) = graph.check_cycles()
        assert not report.consistent
        assert report.translation_error_m == pytest.approx(0.01, abs=1e-12)
        assert report.path_transform_ids == (
            "camera-calibration",
            "tracking-42",
            "board-calibration",
        )
        with raises(ErrorCode.FRAME_CYCLE_INCONSISTENT, "0.01 m"):
            graph.require_consistent_cycles()

    def test_no_cycles_means_no_reports(self, chain_parts) -> None:
        assert fixed_graph(chain_parts).check_cycles() == ()
        assert fixed_graph(chain_parts).require_consistent_cycles() == ()


# --------------------------------------------------------------------------------------
# Validity, calibration and transient samples
# --------------------------------------------------------------------------------------


class TestValidity:
    def test_one_invalid_link_invalidates_the_chain_and_says_why(self, chain_parts) -> None:
        stale = chain_parts.T_camera_from_marker_board.invalidated("newest frame is 412 ms old")
        graph = fixed_graph(chain_parts)
        graph.replace(stale)
        resolved = graph.resolve("base_link", VOXEL)
        assert not resolved.valid
        assert resolved.invalid_reasons == (
            "T_camera_from_marker_board (id tracking-41): newest frame is 412 ms old",
        )
        assert np.allclose(resolved.as_array(), fixed_product(chain_parts), rtol=0, atol=1e-15)
        assert [link.transform.valid for link in resolved.links] == [True, False, True, True, True]

    def test_chains_that_avoid_the_invalid_link_stay_valid(self, chain_parts) -> None:
        graph = fixed_graph(chain_parts)
        graph.replace(chain_parts.T_camera_from_marker_board.invalidated("occluded"))
        assert graph.resolve("phantom", VOXEL).valid
        assert graph.resolve("phantom", VOXEL).require_valid().valid
        assert not graph.resolve("base_link", "marker_board").valid

    def test_every_invalid_link_is_reported(self, chain_parts) -> None:
        graph = FrameGraph(
            [
                chain_parts.T_base_link_from_camera.invalidated("calibration expired"),
                chain_parts.T_camera_from_marker_board.invalidated("pose ambiguous"),
                chain_parts.T_marker_board_from_phantom,
            ]
        )
        resolved = graph.resolve("phantom", "base_link")
        assert resolved.invalid_reasons == (
            "T_camera_from_marker_board (id tracking-41): pose ambiguous",
            "T_base_link_from_camera (id camera-calibration): calibration expired",
        )

    def test_require_valid_raises_with_the_invalid_links(self, chain_parts) -> None:
        graph = fixed_graph(chain_parts)
        graph.replace(chain_parts.T_camera_from_marker_board.invalidated("occluded"))
        with raises(
            ErrorCode.INVALID_TRANSFORM, "1 of its 5 link(s) is invalid", "occluded"
        ) as caught:
            graph.resolve("base_link", VOXEL).require_valid()
        assert caught.value.affected == "transform:tracking-41"
        assert caught.value.details["invalid_links"] == [
            {"id": "tracking-41", "name": "T_camera_from_marker_board", "reason": "occluded"}
        ]

    def test_age_comes_from_the_oldest_transient_link(
        self, chain_parts, make_transform: MakeTransform
    ) -> None:
        graph = fixed_graph(chain_parts)
        graph.add(
            make_transform(
                "base_link",
                "tool0",
                id="robot-state-9",
                lifetime=TransformLifetime.TRANSIENT,
                acquisition_monotonic_ns=5_100_000_000,
            )
        )
        resolved = graph.resolve("tool0", "phantom")
        assert resolved.oldest_acquisition_monotonic_ns == 5_000_000_000
        assert resolved.age_s(5_250_000_000) == pytest.approx(0.25)
        assert graph.resolve("tool0", "base_link").age_s(5_250_000_000) == pytest.approx(0.15)
        versioned_only = graph.resolve("phantom", VOXEL)
        assert versioned_only.oldest_acquisition_monotonic_ns is None
        assert versioned_only.age_s(5_250_000_000) is None


class TestCalibrationAndSamples:
    def test_listing_keeps_calibration_and_samples_apart(self, chain_parts) -> None:
        graph = fixed_graph(chain_parts)
        assert {t.id for t in graph.calibrations()} == {"camera-calibration", "board-calibration"}
        assert [t.id for t in graph.samples()] == ["tracking-41"]
        assert {t.id for t in graph.transforms(TransformLifetime.VERSIONED)} == {
            "camera-calibration",
            "board-calibration",
            "point-registration",
            "affine-fixed",
        }
        assert len(graph.transforms()) == 5

    def test_new_tracking_sample_replaces_the_old_one(
        self, chain_parts, make_transform: MakeTransform
    ) -> None:
        graph = fixed_graph(chain_parts)
        newer = make_transform(
            "camera",
            "marker_board",
            id="tracking-42",
            lifetime=TransformLifetime.TRANSIENT,
            acquisition_monotonic_ns=5_033_000_000,
        )
        old = graph.replace(newer)
        assert old == chain_parts.T_camera_from_marker_board
        assert "tracking-41" not in graph
        assert graph.get("tracking-42") == newer
        assert len(graph) == 5
        expected = (
            chain_parts.T_base_link_from_camera.as_array()
            @ newer.as_array()
            @ chain_parts.T_marker_board_from_phantom.as_array()
        )
        assert np.allclose(
            graph.resolve("base_link", "phantom").as_array(), expected, rtol=0, atol=1e-15
        )

    def test_an_older_sample_never_replaces_a_newer_one(
        self, chain_parts, make_transform: MakeTransform
    ) -> None:
        graph = fixed_graph(chain_parts)
        older = make_transform(
            "camera",
            "marker_board",
            id="tracking-40",
            lifetime=TransformLifetime.TRANSIENT,
            acquisition_monotonic_ns=4_967_000_000,
        )
        with raises(ErrorCode.INVALID_INPUT, "33.000 ms before", "older sample never replaces"):
            graph.replace(older)
        assert "tracking-41" in graph

    def test_a_sample_cannot_replace_a_calibration_or_the_reverse(
        self, chain_parts, make_transform: MakeTransform
    ) -> None:
        graph = fixed_graph(chain_parts)
        sample_as_calibration = make_transform(
            "base_link", "camera", id="sample", lifetime=TransformLifetime.TRANSIENT
        )
        with raises(ErrorCode.INVALID_INPUT, "versioned", "transient", "kept separate"):
            graph.replace(sample_as_calibration)
        calibration_as_sample = make_transform("camera", "marker_board", id="fixed-pose")
        with raises(ErrorCode.INVALID_INPUT, "transient", "versioned", "kept separate"):
            graph.replace(calibration_as_sample)
        assert graph.get("camera-calibration") == chain_parts.T_base_link_from_camera

    def test_a_new_calibration_version_replaces_the_old(self, chain_parts) -> None:
        graph = fixed_graph(chain_parts)
        recalibrated = chain_parts.T_base_link_from_camera.updated(version=2)
        assert graph.replace(recalibrated).version == 1
        assert graph.get("camera-calibration").version == 2
        assert graph.resolve("base_link", "camera").links[0].transform.version == 2

    def test_replace_checks_direction_presence_and_ids(
        self, chain_parts, make_transform: MakeTransform
    ) -> None:
        graph = fixed_graph(chain_parts)
        with raises(ErrorCode.FRAME_MISMATCH, "opposite direction"):
            graph.replace(make_transform("camera", "base_link", id="reversed"))
        with raises(ErrorCode.NOT_FOUND, "no transform between 'base_link' and 'tool0'"):
            graph.replace(make_transform("base_link", "tool0", id="robot"))
        with raises(ErrorCode.INVALID_INPUT, "already belongs to T_marker_board_from_phantom"):
            graph.replace(make_transform("base_link", "camera", id="board-calibration"))

    def test_resolved_chain_as_one_transform_keeps_the_oldest_time(self, chain_parts) -> None:
        graph = fixed_graph(chain_parts)
        pose = graph.resolve("base_link", "phantom").to_transform(id="phantom-pose-41")
        assert pose.name == "T_base_link_from_phantom"
        assert pose.lifetime is TransformLifetime.TRANSIENT
        assert pose.acquisition_monotonic_ns == 5_000_000_000
        assert pose.timestamp_utc == "2026-03-01T12:00:00.250000Z"
        assert pose.source == "frame_graph"
        assert np.allclose(pose.as_array(), base_from_phantom(chain_parts), rtol=0, atol=1e-15)
        versioned = graph.resolve("marker_board", "image_reference").to_transform(
            id="board-from-image", source="composition", version=4
        )
        assert versioned.lifetime is TransformLifetime.VERSIONED
        assert (versioned.version, versioned.source) == (4, "composition")
        assert versioned.acquisition_monotonic_ns is None

    def test_resolved_chain_as_one_transform_keeps_invalidity(self, chain_parts) -> None:
        graph = fixed_graph(chain_parts)
        graph.replace(chain_parts.T_camera_from_marker_board.invalidated("occluded"))
        pose = graph.resolve("base_link", "phantom").to_transform(id="pose")
        assert not pose.valid
        assert pose.invalid_reason == "T_camera_from_marker_board (id tracking-41): occluded"

    def test_an_affine_chain_is_not_one_transform_record(self, chain_parts) -> None:
        graph = fixed_graph(chain_parts)
        with raises(ErrorCode.INVALID_TRANSFORM, "not a rigid transform between two different"):
            graph.resolve("base_link", VOXEL).to_transform(id="no")
        with raises(ErrorCode.INVALID_TRANSFORM):
            graph.resolve("phantom", "phantom").to_transform(id="identity")


class TestRemove:
    def test_remove_disconnects_the_chain(self, chain_parts) -> None:
        graph = fixed_graph(chain_parts)
        removed = graph.remove("tracking-41")
        assert removed == chain_parts.T_camera_from_marker_board
        assert len(graph) == 4
        with raises(ErrorCode.FRAME_CHAIN_INCOMPLETE):
            graph.resolve("base_link", "phantom")
        graph.add(removed)
        assert graph.resolve("base_link", "phantom").valid

    def test_frames_disappear_with_their_last_transform(self, chain_parts) -> None:
        graph = FrameGraph([chain_parts.T_base_link_from_camera])
        graph.remove("camera-calibration")
        assert graph.frames == ()
        assert len(graph) == 0

    def test_unknown_id(self, chain_parts) -> None:
        with raises(ErrorCode.NOT_FOUND, "'nothing'"):
            fixed_graph(chain_parts).remove("nothing")
        with raises(ErrorCode.NOT_FOUND, "'nothing'"):
            fixed_graph(chain_parts).get("nothing")

    def test_a_checked_primary_link_cannot_be_removed_first(
        self, chain_parts, make_transform: MakeTransform
    ) -> None:
        graph = fixed_graph(chain_parts)
        graph.add(
            make_transform("base_link", "phantom", base_from_phantom(chain_parts), id="check"),
            redundant=True,
        )
        with raises(ErrorCode.INVALID_INPUT, "redundant transform(s) check") as caught:
            graph.remove("board-calibration")
        assert caught.value.details == {"redundant_transform_ids": ["check"]}
        assert graph.remove("point-registration").id == "point-registration"
        assert graph.remove("check").id == "check"
        assert graph.remove("board-calibration").id == "board-calibration"
        assert graph.redundant_transforms() == ()


# --------------------------------------------------------------------------------------
# Points
# --------------------------------------------------------------------------------------


class TestTransformPoint:
    def test_point_moves_between_frames_with_its_identity(self, chain_parts, oblique_image) -> None:
        graph = fixed_graph(chain_parts)
        left = oblique_image.landmark("left_marker")
        source = Point(
            id="P-left",
            label="Left marker",
            frame="image_reference",
            position_m=left.ras_m,
            source_volume_id="vol_fixed",
            source_markup_id="markup-3",
            revision=2,
        )
        moved = graph.transform_point(source, "base_link")
        matrix = (
            base_from_phantom(chain_parts) @ chain_parts.T_phantom_from_image_reference.as_array()
        )
        expected = matrix[:3, :3] @ np.array(left.ras_m) + matrix[:3, 3]
        assert moved.frame == "base_link"
        assert np.allclose(moved.as_array(), expected, rtol=0, atol=1e-14)
        assert (moved.id, moved.label, moved.revision) == ("P-left", "Left marker", 2)
        assert (moved.source_volume_id, moved.source_markup_id) == ("vol_fixed", "markup-3")
        assert source.frame == "image_reference"

    def test_round_trip_returns_the_point(self, chain_parts, oblique_image) -> None:
        graph = fixed_graph(chain_parts)
        source = Point(
            id="P",
            label="deep",
            frame="image_reference",
            position_m=oblique_image.landmark("deep").ras_m,
        )
        back = graph.transform_point(graph.transform_point(source, "camera"), "image_reference")
        assert np.linalg.norm(back.as_array() - source.as_array()) < 1e-12

    def test_left_and_right_stay_distinct(self, chain_parts, oblique_image) -> None:
        graph = fixed_graph(chain_parts)
        points = {
            name: graph.transform_point(
                Point(
                    id=name,
                    label=name,
                    frame="image_reference",
                    position_m=oblique_image.landmark(name).ras_m,
                ),
                "phantom",
            ).as_array()
            for name in ("left_marker", "right_marker")
        }
        original = np.linalg.norm(
            np.array(oblique_image.landmark("left_marker").ras_m)
            - np.array(oblique_image.landmark("right_marker").ras_m)
        )
        assert np.linalg.norm(points["left_marker"] - points["right_marker"]) == pytest.approx(
            original, abs=1e-13
        )
        assert original > 0.25

    def test_a_target_becomes_a_plain_point_in_the_new_frame(self, chain_parts) -> None:
        graph = fixed_graph(chain_parts)
        annotated = Target(
            id="T1",
            label="Deep target",
            frame="image_reference",
            position_m=(0.0815, -0.19525, -0.008),
            source_volume_id="vol_fixed",
        )
        moved = graph.transform_point(annotated, "phantom")
        assert type(moved) is Point
        assert moved.frame == "phantom"

    def test_same_frame_is_unchanged(self, chain_parts) -> None:
        source = Point(id="P", label="p", frame="phantom", position_m=(0.01, -0.02, 0.03))
        assert fixed_graph(chain_parts).transform_point(source, "phantom") == source

    def test_invalid_chain_is_refused_unless_allowed(self, chain_parts) -> None:
        graph = fixed_graph(chain_parts)
        graph.replace(chain_parts.T_camera_from_marker_board.invalidated("occluded"))
        source = Point(id="P", label="p", frame="phantom", position_m=(0.01, -0.02, 0.03))
        with raises(ErrorCode.INVALID_TRANSFORM, "occluded"):
            graph.transform_point(source, "base_link")
        shown = graph.transform_point(source, "base_link", allow_invalid=True)
        matrix = base_from_phantom(chain_parts)
        assert np.allclose(
            shown.as_array(), matrix[:3, :3] @ source.as_array() + matrix[:3, 3], rtol=0, atol=1e-15
        )

    def test_points_do_not_live_in_voxel_space(self, chain_parts) -> None:
        source = Point(id="P", label="p", frame="phantom", position_m=(0.01, -0.02, 0.03))
        with raises(ErrorCode.FRAME_MISMATCH, VOXEL):
            fixed_graph(chain_parts).transform_point(source, VOXEL)

    def test_disconnected_frame(self, chain_parts) -> None:
        source = Point(id="P", label="p", frame="phantom", position_m=(0.01, -0.02, 0.03))
        with raises(ErrorCode.FRAME_CHAIN_INCOMPLETE, "'tool0' has no transform"):
            fixed_graph(chain_parts).transform_point(source, "tool0")


# --------------------------------------------------------------------------------------
# The standard chain
# --------------------------------------------------------------------------------------


class TestStandardChain:
    def test_frames_of_the_two_chains(self) -> None:
        assert standard_chain_frames("image_reference", VOXEL) == (
            "base_link",
            "camera",
            "marker_board",
            "phantom",
            "image_reference",
            VOXEL,
        )
        assert standard_chain_frames(MOVING, MOVING_VOXEL) == (
            "base_link",
            "camera",
            "marker_board",
            "phantom",
            "image_reference",
            MOVING,
            MOVING_VOXEL,
        )

    def test_fixed_image_chain(self, chain_parts, oblique_image) -> None:
        chain = build_standard_chain(**chain_parts.fixed_kwargs())
        assert isinstance(chain, StandardChain)
        assert (chain.image_frame, chain.voxel_frame) == ("image_reference", VOXEL)
        assert chain.frames == standard_chain_frames("image_reference", VOXEL)
        resolved = chain.base_link_from_voxel()
        assert np.allclose(resolved.as_array(), fixed_product(chain_parts), rtol=0, atol=1e-15)
        assert len(resolved.links) == 5
        assert np.allclose(
            chain.base_link_from_phantom().as_array(),
            base_from_phantom(chain_parts),
            rtol=0,
            atol=1e-15,
        )
        assert np.allclose(
            chain.phantom_from_image().as_array(),
            chain_parts.T_phantom_from_image_reference.as_array(),
            rtol=0,
            atol=0,
        )
        assert np.allclose(
            chain.phantom_from_voxel().as_array(),
            chain_parts.T_phantom_from_image_reference.as_array()
            @ oblique_image.A_ras_m_from_voxel,
            rtol=0,
            atol=1e-16,
        )
        assert np.allclose(
            chain.base_link_from_image().as_array(),
            base_from_phantom(chain_parts) @ chain_parts.T_phantom_from_image_reference.as_array(),
            rtol=0,
            atol=1e-15,
        )

    def test_moving_image_chain_includes_the_image_registration(self, chain_parts) -> None:
        chain = build_standard_chain(**chain_parts.moving_kwargs())
        assert (chain.image_frame, chain.voxel_frame) == (MOVING, MOVING_VOXEL)
        resolved = chain.base_link_from_voxel()
        expected = (
            base_from_phantom(chain_parts)
            @ chain_parts.T_phantom_from_image_reference.as_array()
            @ chain_parts.T_image_reference_from_image_moving.as_array()
            @ chain_parts.A_image_moving_from_voxel.as_array()
        )
        assert np.allclose(resolved.as_array(), expected, rtol=0, atol=1e-15)
        assert resolved.transform_ids == (
            "camera-calibration",
            "tracking-41",
            "board-calibration",
            "point-registration",
            "image-registration",
            "affine-moving",
        )
        assert chain.phantom_from_image().transform_ids == (
            "point-registration",
            "image-registration",
        )

    def test_skipping_the_image_registration_would_change_the_answer(self, chain_parts) -> None:
        # Guard against a silent bug: the two results differ by far more than any tolerance.
        chain = build_standard_chain(**chain_parts.moving_kwargs())
        without_registration = (
            base_from_phantom(chain_parts)
            @ chain_parts.T_phantom_from_image_reference.as_array()
            @ chain_parts.A_image_moving_from_voxel.as_array()
        )
        index = np.array([12.0, 40.0, 9.0, 1.0])
        with_registration = chain.base_link_from_voxel().as_array() @ index
        assert np.linalg.norm(with_registration - without_registration @ index) > 0.01

    def test_moving_image_without_its_registration_cannot_be_built(self, chain_parts) -> None:
        kwargs = chain_parts.moving_kwargs()
        kwargs["T_image_reference_from_image_moving"] = None
        with raises(
            ErrorCode.FRAME_CHAIN_INCOMPLETE,
            f"T_image_reference_from_{MOVING}",
            "missing 1 transform(s)",
        ) as caught:
            build_standard_chain(**kwargs)
        assert caught.value.details == {"missing": [f"T_image_reference_from_{MOVING}"]}
        del kwargs["T_image_reference_from_image_moving"]
        with raises(ErrorCode.FRAME_CHAIN_INCOMPLETE, f"T_image_reference_from_{MOVING}"):
            build_standard_chain(**kwargs)

    def test_the_graph_itself_cannot_skip_the_registration(self, chain_parts) -> None:
        graph = fixed_graph(chain_parts)
        graph.add(chain_parts.A_image_moving_from_voxel)
        with raises(
            ErrorCode.FRAME_CHAIN_INCOMPLETE,
            f"'{MOVING_VOXEL}' is connected only to '{MOVING}'",
        ):
            graph.resolve("phantom", MOVING_VOXEL)
        graph.add(chain_parts.T_image_reference_from_image_moving)
        assert len(graph.resolve("phantom", MOVING_VOXEL).links) == 3

    def test_every_missing_part_is_named(self, chain_parts) -> None:
        kwargs = chain_parts.fixed_kwargs()
        kwargs["T_camera_from_marker_board"] = None
        kwargs["T_phantom_from_image_reference"] = None
        with raises(ErrorCode.FRAME_CHAIN_INCOMPLETE, "missing 2 transform(s)") as caught:
            build_standard_chain(**kwargs)
        assert caught.value.details == {
            "missing": ["T_camera_from_marker_board", "T_phantom_from_image_reference"]
        }
        assert caught.value.affected == f"T_base_link_from_{VOXEL}"

    def test_registration_for_another_volume_is_refused(
        self, chain_parts, make_transform: MakeTransform
    ) -> None:
        kwargs = chain_parts.moving_kwargs()
        kwargs["T_image_reference_from_image_moving"] = make_transform(
            "image_reference", "image_moving:another_volume", id="other-registration"
        )
        with raises(
            ErrorCode.FRAME_MISMATCH,
            f"must be T_image_reference_from_{MOVING}",
            "T_image_reference_from_image_moving:another_volume",
        ):
            build_standard_chain(**kwargs)

    def test_fixed_image_with_a_moving_registration_is_refused(self, chain_parts) -> None:
        kwargs = chain_parts.fixed_kwargs()
        kwargs["T_image_reference_from_image_moving"] = (
            chain_parts.T_image_reference_from_image_moving
        )
        with raises(ErrorCode.FRAME_MISMATCH, "belongs to the fixed image"):
            build_standard_chain(**kwargs)

    @pytest.mark.parametrize(
        "name",
        [
            "T_phantom_from_image_reference",
            "T_marker_board_from_phantom",
            "T_camera_from_marker_board",
            "T_base_link_from_camera",
        ],
    )
    def test_a_reversed_part_is_refused_with_a_hint(self, chain_parts, name: str) -> None:
        kwargs = chain_parts.fixed_kwargs()
        kwargs[name] = kwargs[name].inverse()
        with raises(ErrorCode.FRAME_MISMATCH, f"{name} must be {name}", "pass its inverse()"):
            build_standard_chain(**kwargs)

    def test_parts_in_the_wrong_slot_are_refused(self, chain_parts) -> None:
        kwargs = chain_parts.fixed_kwargs()
        kwargs["T_base_link_from_camera"], kwargs["T_marker_board_from_phantom"] = (
            kwargs["T_marker_board_from_phantom"],
            kwargs["T_base_link_from_camera"],
        )
        with raises(ErrorCode.FRAME_MISMATCH, "T_base_link_from_camera must be"):
            build_standard_chain(**kwargs)

    def test_the_affine_slot_needs_a_voxel_affine(self, chain_parts) -> None:
        kwargs = chain_parts.fixed_kwargs()
        kwargs["A_image_from_voxel"] = chain_parts.T_phantom_from_image_reference
        with raises(ErrorCode.FRAME_MISMATCH, "must be a volume's voxel affine"):
            build_standard_chain(**kwargs)
        kwargs["A_image_from_voxel"] = np.eye(4)
        with raises(ErrorCode.INVALID_INPUT, "bare matrix"):
            build_standard_chain(**kwargs)

    def test_stale_tracking_makes_the_whole_chain_invalid(self, chain_parts) -> None:
        kwargs = chain_parts.fixed_kwargs()
        kwargs["T_camera_from_marker_board"] = kwargs["T_camera_from_marker_board"].invalidated(
            "newest frame is 412 ms old"
        )
        chain = build_standard_chain(**kwargs)
        assert not chain.base_link_from_voxel().valid
        assert not chain.base_link_from_phantom().valid
        assert chain.phantom_from_voxel().valid


# --------------------------------------------------------------------------------------
# Serialisation and properties
# --------------------------------------------------------------------------------------


class TestSerialisation:
    def test_resolved_transform_round_trips_through_json(self, chain_parts) -> None:
        graph = fixed_graph(chain_parts)
        graph.replace(chain_parts.T_camera_from_marker_board.invalidated("occluded"))
        resolved = graph.resolve("base_link", VOXEL)
        rebuilt = ResolvedTransform.model_validate_json(resolved.model_dump_json())
        assert rebuilt == resolved
        link = resolved.links[1]
        assert ChainLink.model_validate_json(link.model_dump_json()) == link

    def test_cycle_report_round_trips_through_json(
        self, chain_parts, make_transform: MakeTransform
    ) -> None:
        graph = fixed_graph(chain_parts)
        report = graph.add(
            make_transform("base_link", "phantom", base_from_phantom(chain_parts), id="check"),
            redundant=True,
        )
        assert report is not None
        assert CycleReport.model_validate_json(report.model_dump_json()) == report

    def test_link_frames_must_match_the_stored_transform(self, chain_parts) -> None:
        stored = chain_parts.T_base_link_from_camera
        with pytest.raises(ValueError, match="do not match"):
            ChainLink(
                parent_frame="base_link",
                child_frame="camera",
                inverted=True,
                matrix=stored.as_array(),
                transform=stored,
            )


rotation_vector = st.tuples(*[st.floats(-3.0, 3.0, allow_nan=False, allow_infinity=False)] * 3)
translation_m = st.tuples(*[st.floats(-2.0, 2.0, allow_nan=False, allow_infinity=False)] * 3)
CHAIN_FRAMES = (
    "base_link",
    "camera",
    "marker_board",
    "phantom",
    "image_reference",
    "tool0",
    "pointer_tip",
)


@st.composite
def random_chains(draw: st.DrawFn) -> tuple[list[Transform], list[Array]]:
    """A chain over the physical frames with each link stored in a random direction.

    Returns the stored transforms and, for each link, the matrix in chain direction.
    """
    length = draw(st.integers(min_value=1, max_value=len(CHAIN_FRAMES) - 1))
    transforms, forward = [], []
    for index in range(length):
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_rotvec(draw(rotation_vector)).as_matrix()
        matrix[:3, 3] = draw(translation_m)
        forward.append(matrix)
        parent, child = CHAIN_FRAMES[index], CHAIN_FRAMES[index + 1]
        if draw(st.booleans()):
            transforms.append(
                Transform(
                    id=f"link-{index}",
                    parent_frame=parent,
                    child_frame=child,
                    matrix=matrix,
                    source="test",
                )
            )
        else:
            transforms.append(
                Transform(
                    id=f"link-{index}",
                    parent_frame=child,
                    child_frame=parent,
                    matrix=np.linalg.inv(matrix),
                    source="test",
                )
            )
    return draw(st.permutations(transforms)), forward


class TestProperties:
    @given(chain=random_chains())
    @settings(max_examples=100)
    def test_any_storage_direction_and_order_gives_the_same_product(
        self, chain: tuple[list[Transform], list[Array]]
    ) -> None:
        transforms, forward = chain
        graph = FrameGraph(transforms)
        first, last = CHAIN_FRAMES[0], CHAIN_FRAMES[len(forward)]
        expected = np.eye(4)
        for matrix in forward:
            expected = expected @ matrix
        resolved = graph.resolve(first, last)
        assert np.max(np.abs(resolved.as_array() - expected)) < 1e-9
        assert len(resolved.links) == len(forward)
        back = graph.resolve(last, first)
        assert np.max(np.abs(resolved.as_array() @ back.as_array() - np.eye(4))) < 1e-9

    @given(chain=random_chains())
    @settings(max_examples=50)
    def test_closing_any_chain_with_its_own_product_is_consistent(
        self, chain: tuple[list[Transform], list[Array]]
    ) -> None:
        transforms, forward = chain
        graph = FrameGraph(transforms)
        first, last = CHAIN_FRAMES[0], CHAIN_FRAMES[len(forward)]
        closing = graph.resolve(first, last).to_transform(id="closing")
        report = graph.add(closing, redundant=True)
        assert report is not None
        assert report.consistent
        assert report.translation_error_m < 1e-9
