"""What a project report says about stored registrations and about where the data came from.

The populated project holds a valid point registration and a valid image registration that
were stored without the measurement files a job writes beside them, so these tests cover
what a report row says when a quantity was never measured.
"""

from __future__ import annotations

from typing import Any

import pytest

from mri_robot_core.models import DataOrigin, RegistrationStatus
from mri_robot_core.project import ProjectStore
from mri_robot_service.report_jobs import project_data_origin, registration_rows


class TestDataOrigin:
    @pytest.mark.parametrize(
        ("origins", "expected"),
        [
            ((), "imported"),
            ((DataOrigin.SYNTHETIC_PHANTOM,), "synthetic"),
            ((DataOrigin.SYNTHETIC_PHANTOM, DataOrigin.SYNTHETIC_PHANTOM), "synthetic"),
            ((DataOrigin.IMPORTED,), "imported"),
            ((DataOrigin.PUBLIC_SAMPLE,), "imported"),
            ((DataOrigin.PUBLIC_SAMPLE, DataOrigin.IMPORTED), "imported"),
            ((DataOrigin.SYNTHETIC_PHANTOM, DataOrigin.IMPORTED), "mixed"),
            ((DataOrigin.PUBLIC_SAMPLE, DataOrigin.SYNTHETIC_PHANTOM), "mixed"),
        ],
    )
    def test_data_is_called_synthetic_only_when_every_volume_is_generated(
        self, store: ProjectStore, builders: Any, origins: tuple[DataOrigin, ...], expected: str
    ) -> None:
        volumes = [
            builders.volume(store, f"vol_{index}", seed=30 + index).updated(data_origin=origin)
            for index, origin in enumerate(origins)
        ]

        assert project_data_origin(volumes) == expected


class TestRows:
    def test_there_is_one_row_per_registration_with_the_stored_figures(
        self, populated: Any
    ) -> None:
        store: ProjectStore = populated.store

        rows = registration_rows(store.directory, store.manifest)

        assert [(row.kind, row.group, row.case_id) for row in rows] == [
            ("point", "project", "reg-points v1"),
            ("image", "project", "reg-images v1"),
        ]
        point, image = rows
        assert point.status == "valid"
        assert point.failure_code == ""
        assert point.method == "weighted_least_squares"
        assert point.modality == "image_reference"
        assert point.transform_returned is True
        assert point.inlier_count == 5
        assert point.outlier_count == 0
        assert point.fre_rms_m == 0.00031
        assert image.status == "valid"
        assert image.failure_code == ""
        assert image.method == "mattes_mutual_information, regular_step_gradient_descent"
        assert image.modality == "vol_moving onto vol_fixed"
        assert image.transform_returned is True
        assert image.detail == "57 iteration(s); quality checks that fired: none."

    def test_a_quantity_that_was_never_measured_stays_empty(self, populated: Any) -> None:
        store: ProjectStore = populated.store

        point, image = registration_rows(store.directory, store.manifest)

        # No measurement file was stored with these registrations.
        assert point.wall_time_s is None
        assert (point.tre_count, point.tre_rms_m, point.tre_median_m, point.tre_max_m) == (
            None,
            None,
            None,
            None,
        )
        assert point.detail == "No independent point was available, so no error is given."
        assert image.wall_time_s is None
        # A project holds no true transform, and an image registration no landmark error.
        for row in (point, image):
            assert row.rotation_error_rad is None
            assert row.translation_error_m is None
            assert row.applied_rotation_rad is None
            assert row.noise_sigma_m is None
        assert image.fre_rms_m is None
        assert image.pair_count is None

    def test_a_registration_on_an_imported_image_gets_no_error_and_says_why(
        self, populated: Any
    ) -> None:
        store: ProjectStore = populated.store
        fixed = store.manifest.volumes["vol_fixed"]
        store.put(fixed.updated(data_origin=DataOrigin.IMPORTED), expected_revision=1)

        point, _ = registration_rows(store.directory, store.manifest)

        assert point.tre_rms_m is None
        assert point.detail == "Not a generated phantom image, so no error is given."

    def test_a_result_marked_invalid_says_so_with_the_reason(self, populated: Any) -> None:
        store: ProjectStore = populated.store
        store.mark_invalid("point_registration:reg-points", "Fiducial F2 was moved.")
        store.mark_invalid("image_registration:reg-images", "The moving volume was replaced.")

        point, image = registration_rows(store.directory, store.manifest)

        assert point.detail.endswith(" Out of date: Fiducial F2 was moved.")
        assert image.detail.endswith(" Out of date: The moving volume was replaced.")
        # The stored status is reported as stored; the note carries the staleness.
        assert point.status == "valid"

    def test_a_failed_status_without_a_stored_code_gets_the_code_of_the_status(
        self, populated: Any, builders: Any
    ) -> None:
        store: ProjectStore = populated.store
        stored = store.manifest.image_registrations["reg-images"]
        failed = stored.updated(
            status=RegistrationStatus.EXCESSIVE_RESIDUAL,
            diagnostics={"quality_flags": ["not_converged", "low_overlap"]},
        )
        store.put(failed, expected_revision=1)

        _, image = registration_rows(store.directory, store.manifest)

        assert image.status == "excessive_residual"
        assert image.failure_code == "REGISTRATION_QUALITY_FAILED"
        assert image.detail == (
            "57 iteration(s); quality checks that fired: not_converged, low_overlap."
        )

    def test_a_project_without_registrations_has_no_rows(self, store: ProjectStore) -> None:
        assert registration_rows(store.directory, store.manifest) == []
