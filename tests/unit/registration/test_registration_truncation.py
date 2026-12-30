"""Image registration when a field of view cuts the object.

A result is reported ``valid`` only when neither grid cuts the object and neither image
shows a part of it that the other lacks. The first three cases are the ones that an earlier
version reported valid with errors above 2 mm.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import RegistrationStatus
from mri_robot_core.registration import (
    FIELD_OF_VIEW_FACES,
    QUALITY_FLAGS,
    default_image_registration_parameters,
    evaluate_landmark_error,
    register_images_rigid,
)

NOISY_OTHER = {"modality": "B", "noise_sigma": 0.02, "bias": 0.15, "seed": 11}
WIDE_MOVING_SHAPE = (62, 78, 72)
"""A moving grid that still holds the whole object after a 60 mm translation."""
WITHOUT_PROBE = {"probe_rotation_deg": 0.0}
FLAG = "field_of_view_cuts_object"


def _error_mm(case, outcome) -> float:
    reference, moving = case.landmarks()
    summary = evaluate_landmark_error(
        outcome.T_image_moving_from_image_reference, reference, moving
    )
    return 1000.0 * summary.median_m


@pytest.mark.failure_scenario
@pytest.mark.parametrize("translation_y_mm", [40.0, 50.0, 60.0])
def test_an_object_pushed_out_of_the_moving_grid_is_not_reported_valid(
    image_case_factory, translation_y_mm
):
    case = image_case_factory(
        f"pushed-out-{translation_y_mm:g}",
        translation_mm=(0.0, translation_y_mm, 0.0),
        **NOISY_OTHER,
    )

    outcome = register_images_rigid(case.fixed, case.moving)

    diagnostics = outcome.result.diagnostics
    field_of_view = diagnostics["field_of_view"]
    print(
        f"{translation_y_mm:g} mm along y: landmark error {_error_mm(case, outcome):.2f} mm, "
        f"{100.0 * field_of_view['worst_face']['share']:.0f} % of a grid face is foreground, "
        f"{100.0 * field_of_view['worst_unmatched']['share']:.1f} % of the foreground has no "
        f"counterpart, flags {diagnostics['quality_flags']}"
    )
    assert not outcome.is_valid
    assert outcome.status is RegistrationStatus.EXCESSIVE_RESIDUAL
    assert diagnostics["quality_flags"] == [FLAG]
    assert diagnostics["error_code"] == "FIELD_OF_VIEW_TRUNCATED"
    assert field_of_view["worst_unmatched"]["image"] == "fixed"
    assert field_of_view["worst_unmatched"]["beyond_face_of_other_grid"] == "j_high"
    assert field_of_view["worst_unmatched"]["share"] > 0.05
    assert field_of_view["worst_face"]["image"] == "moving"
    assert field_of_view["worst_face"]["face"] == "j_high"
    assert field_of_view["worst_face"]["share"] > 0.2
    assert not outcome.T_image_moving_from_image_reference.valid
    assert not outcome.T_image_reference_from_image_moving.valid
    assert QUALITY_FLAGS[FLAG] in outcome.result.status_detail
    assert "face j_high of the moving image's grid is foreground" in outcome.result.status_detail
    assert "whole object with a margin" in outcome.result.status_detail
    with pytest.raises(CortexNavError) as caught:
        outcome.raise_for_status()
    assert caught.value.code is ErrorCode.FIELD_OF_VIEW_TRUNCATED
    assert caught.value.details["quality_flags"] == [FLAG]
    assert "whole object" in caught.value.action


@pytest.mark.failure_scenario
def test_the_check_is_what_rejects_the_wrong_result(image_case_factory):
    # With both limits lifted the same run is accepted, and it is wrong by more than 2 mm.
    case = image_case_factory("limits-lifted", translation_mm=(0.0, 50.0, 0.0), **NOISY_OTHER)
    lifted = default_image_registration_parameters(
        additional={
            **WITHOUT_PROBE,
            "max_face_foreground_share": 1.0,
            "max_foreground_beyond_face": 1.0,
        }
    )

    outcome = register_images_rigid(case.fixed, case.moving, lifted)

    assert outcome.is_valid
    assert _error_mm(case, outcome) > 2.0
    assert outcome.result.diagnostics["field_of_view"]["worst_unmatched"]["share"] > 0.1


@pytest.mark.parametrize("translation_y_mm", [40.0, 60.0])
def test_the_same_displacement_is_valid_when_the_grid_holds_the_object(
    image_case_factory, translation_y_mm
):
    case = image_case_factory(
        f"room-{translation_y_mm:g}",
        translation_mm=(0.0, translation_y_mm, 0.0),
        moving_shape=WIDE_MOVING_SHAPE,
        **NOISY_OTHER,
    )
    parameters = default_image_registration_parameters(additional=WITHOUT_PROBE)

    outcome = register_images_rigid(case.fixed, case.moving, parameters)

    field_of_view = outcome.result.diagnostics["field_of_view"]
    assert outcome.is_valid, outcome.result.status_detail
    assert _error_mm(case, outcome) < 2.0
    assert field_of_view["worst_face"]["share"] == 0.0
    assert field_of_view["worst_unmatched"]["share"] == 0.0


def test_an_untruncated_pair_measures_zero_and_records_the_limits(image_case_factory):
    case = image_case_factory(
        "inside", rotation_deg=(4, -3, 5), translation_mm=(3, -4, 2), **NOISY_OTHER
    )
    parameters = default_image_registration_parameters(additional=WITHOUT_PROBE)

    outcome = register_images_rigid(case.fixed, case.moving, parameters)

    field_of_view = outcome.result.diagnostics["field_of_view"]
    assert outcome.is_valid, outcome.result.status_detail
    assert outcome.result.diagnostics["error_code"] is None
    assert outcome.error() is None
    for measure in (
        "fixed_face_foreground_share",
        "moving_face_foreground_share",
        "fixed_foreground_beyond_moving_face",
        "moving_foreground_beyond_fixed_face",
    ):
        assert tuple(field_of_view[measure]) == FIELD_OF_VIEW_FACES
        assert set(field_of_view[measure].values()) == {0.0}, measure
    assert field_of_view["max_face_foreground_share"] == 0.01
    assert field_of_view["max_foreground_beyond_face"] == 0.01
    assert field_of_view["fixed_foreground_voxels"] > 10000
    assert "Otsu" in field_of_view["foreground_rule"]


@pytest.mark.failure_scenario
def test_a_fixed_image_that_cuts_the_object_is_rejected(image_case_factory):
    # The fixed grid is moved 35 mm towards -y and loses the +y end of the object; the
    # moving image shows all of it.
    case = image_case_factory(
        "fixed-cut",
        rotation_deg=(3, -2, 4),
        translation_mm=(2, 1, -3),
        fixed_grid_shift_mm=(0.0, -35.0, 0.0),
    )
    parameters = default_image_registration_parameters(additional=WITHOUT_PROBE)

    outcome = register_images_rigid(case.fixed, case.moving, parameters)

    field_of_view = outcome.result.diagnostics["field_of_view"]
    assert outcome.result.diagnostics["quality_flags"] == [FLAG]
    assert field_of_view["worst_face"]["image"] == "fixed"
    assert field_of_view["worst_face"]["share"] > 0.1
    assert field_of_view["worst_unmatched"]["image"] == "moving"
    assert field_of_view["worst_unmatched"]["share"] > 0.03
    assert set(field_of_view["moving_face_foreground_share"].values()) == {0.0}
    assert outcome.error().code is ErrorCode.FIELD_OF_VIEW_TRUNCATED


@pytest.mark.failure_scenario
def test_a_cut_shared_by_both_images_is_rejected_by_the_face_measure(image_case_factory):
    # Both grids are moved 30 mm towards +x and lose the object's -x end, as two scans that
    # stop at the same place do. Almost nothing is unmatched, so only the measure on each
    # image catches it.
    case = image_case_factory(
        "shared-cut",
        translation_mm=(0.0, 10.0, 0.0),
        fixed_grid_shift_mm=(30.0, 0.0, 0.0),
        moving_grid_shift_mm=(30.0, 10.0, 0.0),
    )
    parameters = default_image_registration_parameters(additional=WITHOUT_PROBE)

    outcome = register_images_rigid(case.fixed, case.moving, parameters)

    field_of_view = outcome.result.diagnostics["field_of_view"]
    assert field_of_view["worst_unmatched"]["share"] < 0.01
    assert max(field_of_view["fixed_face_foreground_share"].values()) > 0.05
    assert max(field_of_view["moving_face_foreground_share"].values()) > 0.05
    assert outcome.result.diagnostics["quality_flags"] == [FLAG]
    assert not outcome.is_valid


@pytest.mark.failure_scenario
def test_a_cut_together_with_another_failure_keeps_the_general_error_code(image_case_factory):
    case = image_case_factory(
        "cut-and-more", rotation_deg=(9, -7, 11), fixed_grid_shift_mm=(0.0, -35.0, 0.0)
    )
    parameters = default_image_registration_parameters(
        additional={**WITHOUT_PROBE, "max_plausible_rotation_rad": 0.05}
    )

    outcome = register_images_rigid(case.fixed, case.moving, parameters)

    flags = outcome.result.diagnostics["quality_flags"]
    assert set(flags) == {"outside_plausible_range", FLAG}
    assert outcome.error().code is ErrorCode.REGISTRATION_QUALITY_FAILED
    assert "failed its quality checks" in outcome.result.status_detail
    assert "whole object with a margin" in outcome.result.status_detail


@pytest.mark.parametrize("name", ["max_face_foreground_share", "max_foreground_beyond_face"])
@pytest.mark.parametrize("value", [-0.01, 1.5])
def test_field_of_view_limits_must_be_shares(image_case_factory, name, value):
    case = image_case_factory("limits")
    parameters = default_image_registration_parameters(additional={name: value})

    with pytest.raises(CortexNavError) as caught:
        register_images_rigid(case.fixed, case.moving, parameters)

    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert name in str(caught.value)


def test_a_stored_result_without_an_error_code_still_maps_to_an_error(image_case_factory):
    case = image_case_factory("stored", fixed_grid_shift_mm=(0.0, -35.0, 0.0))
    parameters = default_image_registration_parameters(additional=WITHOUT_PROBE)
    outcome = register_images_rigid(case.fixed, case.moving, parameters)
    older = {key: value for key, value in outcome.result.diagnostics.items() if key != "error_code"}

    stored = replace(outcome, result=outcome.result.model_copy(update={"diagnostics": older}))

    assert stored.error().code is ErrorCode.REGISTRATION_QUALITY_FAILED
