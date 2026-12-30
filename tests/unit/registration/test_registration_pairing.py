"""Explicit fiducial correspondences: a fiducial without a partner is reported."""

from __future__ import annotations

import numpy as np
import pytest

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import FRAME_PHANTOM, Fiducial, RegistrationStatus
from mri_robot_core.registration import build_fiducial_pairs, register_points

LABELS = ("nasion", "left ear", "right ear", "vertex", "inion", "chin")


def _fiducials(frame, positions_m, prefix, labels=LABELS):
    return [
        Fiducial(
            id=f"{prefix}{index}",
            label=label,
            frame=frame,
            position_m=tuple(float(value) for value in position),
            provenance="test_layout",
        )
        for index, (label, position) in enumerate(zip(labels, positions_m, strict=False))
    ]


@pytest.fixture
def fiducial_sets(point_scene):
    image = _fiducials("image_reference", point_scene.image_fiducials_m, "img")
    phantom = _fiducials(FRAME_PHANTOM, point_scene.phantom_fiducials_m, "ph")
    return image, phantom


def test_fiducials_are_paired_by_label_whatever_their_order(point_scene, fiducial_sets):
    image, phantom = fiducial_sets
    shuffled = [phantom[index] for index in (3, 0, 5, 1, 4, 2)]

    pairs = build_fiducial_pairs(image, shuffled)

    assert [pair.id for pair in pairs] == [point.id for point in image]
    assert [pair.label for pair in pairs] == list(LABELS)
    assert [pair.phantom_point.id for pair in pairs] == [f"ph{i}" for i in range(6)]
    outcome = register_points(pairs)
    assert outcome.status is RegistrationStatus.VALID
    np.testing.assert_allclose(
        outcome.T_phantom_from_image.as_array(), point_scene.T_phantom_from_image, atol=1e-12
    )


def test_an_explicit_mapping_overrides_the_labels(fiducial_sets):
    image, phantom = fiducial_sets
    relabelled = [point.updated(label=f"marker {index}") for index, point in enumerate(phantom)]
    mapping = {f"img{index}": f"ph{index}" for index in range(6)}

    pairs = build_fiducial_pairs(image, relabelled, correspondences=mapping)

    assert [(pair.image_point.id, pair.phantom_point.id) for pair in pairs] == list(mapping.items())


@pytest.mark.failure_scenario
def test_missing_correspondences_are_listed_on_both_sides(fiducial_sets):
    image, phantom = fiducial_sets
    image[1] = image[1].updated(label="left mastoid")
    image[4] = image[4].updated(label="occiput")

    with pytest.raises(CortexNavError) as caught:
        build_fiducial_pairs(image, phantom)

    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert caught.value.details["image_without_partner"] == ["img1", "img4"]
    assert caught.value.details["phantom_without_partner"] == ["ph1", "ph4"]
    assert "img1" in str(caught.value)
    assert "ph4" in str(caught.value)


def test_a_subset_of_the_phantom_fiducials_may_be_marked(fiducial_sets):
    image, phantom = fiducial_sets

    with pytest.raises(CortexNavError) as caught:
        build_fiducial_pairs(image[:4], phantom)
    assert caught.value.details["phantom_without_partner"] == ["ph4", "ph5"]

    pairs = build_fiducial_pairs(image[:4], phantom, require_all_phantom=False)
    assert len(pairs) == 4


@pytest.mark.failure_scenario
def test_an_unknown_partner_in_the_mapping_is_reported(fiducial_sets):
    image, phantom = fiducial_sets
    mapping = {f"img{index}": f"ph{index}" for index in range(6)}
    mapping["img2"] = "ph9"
    del mapping["img5"]

    with pytest.raises(CortexNavError) as caught:
        build_fiducial_pairs(image, phantom, correspondences=mapping)

    assert caught.value.details["image_without_partner"] == ["img2", "img5"]
    assert caught.value.details["phantom_without_partner"] == ["ph2", "ph5"]


@pytest.mark.failure_scenario
def test_a_phantom_fiducial_claimed_twice_is_reported(fiducial_sets):
    image, phantom = fiducial_sets
    mapping = {f"img{index}": f"ph{index}" for index in range(6)}
    mapping["img3"] = "ph0"

    with pytest.raises(CortexNavError) as caught:
        build_fiducial_pairs(image, phantom, correspondences=mapping)

    assert caught.value.details["phantom_claimed_twice"] == ["ph0"]
    assert caught.value.details["phantom_without_partner"] == ["ph3"]


@pytest.mark.failure_scenario
@pytest.mark.parametrize("side", ["image", "phantom"])
def test_repeated_labels_cannot_decide_a_correspondence(fiducial_sets, side):
    image, phantom = fiducial_sets
    points = image if side == "image" else phantom
    points[2] = points[2].updated(label=LABELS[1])

    with pytest.raises(CortexNavError) as caught:
        build_fiducial_pairs(image, phantom)

    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert caught.value.details == {"duplicate_labels": ["left ear"], "set": side}


@pytest.mark.failure_scenario
@pytest.mark.parametrize("side", ["image", "phantom"])
def test_repeated_identifiers_are_refused(fiducial_sets, side):
    image, phantom = fiducial_sets
    points = image if side == "image" else phantom
    points[2] = points[2].updated(id=points[0].id)

    with pytest.raises(CortexNavError) as caught:
        build_fiducial_pairs(image, phantom)

    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert caught.value.details["duplicate_ids"] == [points[0].id]


@pytest.mark.failure_scenario
def test_fiducials_in_the_wrong_frames_are_refused(point_scene, fiducial_sets):
    image, phantom = fiducial_sets
    mixed = [*image[:5], image[5].updated(frame="image_moving:vol_b")]

    for image_set, phantom_set in ((phantom, phantom), (mixed, phantom), (image, image)):
        with pytest.raises(CortexNavError) as caught:
            build_fiducial_pairs(image_set, phantom_set)
        assert caught.value.code is ErrorCode.FRAME_MISMATCH


def test_no_fiducials_give_no_pairs():
    assert build_fiducial_pairs([], []) == []
