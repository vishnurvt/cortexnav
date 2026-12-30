"""Small result sets with hand-chosen values, shared by the reporting tests.

Every value below is written out so a test can state exactly what a report must show.
Lengths are metres, angles radians and durations seconds, as in the tables.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from html.parser import HTMLParser

import pytest

from mri_robot_core.reporting import (
    GuardRow,
    NumericalRow,
    PerformanceRow,
    RegistrationRow,
    ResultTables,
    TrackingRow,
    ValidityLapseRow,
)

VOID_ELEMENTS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"}
)


class PageCheck(HTMLParser):
    """Parses a page and records what a standalone, well-formed report must satisfy."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []
        self.problems: list[str] = []
        self.references: list[str] = []
        self.tags: list[str] = []
        self.text: list[str] = []
        self.sections: dict[str, list[str]] = {}
        self._section: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        attributes = dict(attrs)
        if tag == "section":
            self._section = attributes.get("id") or ""
            self.sections[self._section] = []
        for name in ("href", "src", "xlink:href", "data", "action", "poster"):
            value = attributes.get(name)
            if value is not None:
                self.references.append(value)
        if tag not in VOID_ELEMENTS:
            self.stack.append(tag)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in VOID_ELEMENTS:
            self.stack.pop()

    def handle_endtag(self, tag: str) -> None:
        if tag in VOID_ELEMENTS:
            return
        if not self.stack or self.stack[-1] != tag:
            self.problems.append(f"</{tag}> closes {self.stack[-1] if self.stack else 'nothing'}")
            return
        self.stack.pop()
        if tag == "section":
            self._section = None

    def handle_data(self, data: str) -> None:
        if self.stack and self.stack[-1] in ("style", "script"):
            return
        self.text.append(data)
        if self._section is not None:
            self.sections[self._section].append(data)

    def section_text(self, section_id: str) -> str:
        """Visible text of one section, with whitespace collapsed."""
        return " ".join(" ".join(self.sections[section_id]).split())


def check_page(html: str) -> PageCheck:
    """Parse ``html`` and assert that it is well formed and refers to nothing outside."""
    page = PageCheck()
    page.feed(html)
    page.close()
    assert html.lstrip().lower().startswith("<!doctype html>")
    assert page.problems == []
    assert page.stack == []
    assert all(reference.startswith("#") for reference in page.references), page.references
    for forbidden in ("http://", "https://", "//cdn", "@import", "<link", "<img", "<iframe"):
        assert forbidden not in html, forbidden
    # Charts refer to their own clip paths by fragment; nothing else may be fetched by style.
    assert not re.search(r"url\((?!#)", html)
    return page


@pytest.fixture
def page_check() -> Callable[[str], PageCheck]:
    """The page checker, as a fixture so that test modules need not import this file."""
    return check_page


def _registration(**values: object) -> RegistrationRow:
    base: dict[str, object] = {
        "kind": "point",
        "group": "noisy",
        "case_id": "case",
        "method": "weighted_least_squares",
        "status": "valid",
        "transform_returned": True,
    }
    return RegistrationRow.model_validate({**base, **values})


def _tracking(index: int, **values: object) -> TrackingRow:
    base: dict[str, object] = {
        "sequence_id": "clean-a",
        "clean": True,
        "frame_index": index,
        "t_s": 0.05 * index,
        "dropped": False,
        "declared_visible": True,
        "true_visible_marker_count": 20,
        "detected_marker_count": 20,
        "accepted": True,
        "validity_reason": "valid",
        "translation_error_m": 0.0004,
        "rotation_error_rad": 0.002,
        "phantom_error_m": 0.0005,
        "predicted_phantom_std_m": 0.0004,
        "quality": 0.9,
        "reprojection_error_px": 0.1,
        "tracking_usable": True,
        "accepted_age_s": 0.05,
        "processing_latency_s": 0.01,
    }
    return TrackingRow.model_validate({**base, **values})


@pytest.fixture
def registration_rows() -> list[RegistrationRow]:
    """Point and image registration rows covering every group, with one invalid image case."""
    noisy = [
        _registration(
            case_id=f"noisy-{seed}",
            seed=seed,
            pair_count=12,
            inlier_count=12,
            fre_rms_m=0.0003,
            tre_count=24,
            tre_rms_m=value,
            tre_median_m=0.8 * value,
            tre_max_m=1.5 * value,
            rotation_error_rad=0.001,
            noise_sigma_m=0.00025,
            wall_time_s=0.005,
        )
        for seed, value in ((1, 0.0002), (2, 0.0004), (3, 0.0003))
    ]
    return [
        _registration(
            group="noiseless",
            case_id="noiseless",
            tre_count=24,
            tre_rms_m=2.0e-16,
            tre_median_m=1.0e-16,
            tre_max_m=4.0e-16,
            fre_rms_m=1.0e-16,
        ),
        *noisy,
        _registration(
            group="outlier_ordinary",
            case_id="ordinary-1",
            seed=1,
            status="excessive_residual",
            failure_code="REGISTRATION_QUALITY_FAILED",
            tre_count=24,
            tre_rms_m=0.004,
            tre_median_m=0.0035,
            tre_max_m=0.006,
        ),
        _registration(
            group="outlier_robust",
            case_id="robust-1",
            seed=1,
            method="ransac_weighted_refinement",
            tre_count=24,
            tre_rms_m=0.00025,
            tre_median_m=0.0002,
            tre_max_m=0.0004,
        ),
        _registration(
            group="degenerate",
            case_id="collinear",
            status="degenerate_geometry",
            failure_code="DEGENERATE_FIDUCIALS",
            transform_returned=False,
        ),
        _registration(
            kind="image",
            group="capture_range",
            case_id="pair-a",
            modality="t1 to t1",
            tre_count=36,
            tre_rms_m=0.00031,
            tre_median_m=0.00029,
            tre_max_m=0.00047,
            applied_rotation_rad=0.1,
            applied_translation_m=0.005,
            wall_time_s=7.25,
        ),
        _registration(
            kind="image",
            group="capture_range",
            case_id="pair-b",
            modality="t1 to t2",
            status="excessive_residual",
            failure_code="REGISTRATION_QUALITY_FAILED",
            tre_count=36,
            tre_rms_m=0.0052,
            tre_median_m=0.0049,
            tre_max_m=0.0071,
            applied_rotation_rad=0.3,
            applied_translation_m=0.02,
            wall_time_s=9.5,
        ),
        _registration(
            kind="image",
            group="outside_capture_range",
            case_id="pair-far",
            modality="t1 to t1",
            status="excessive_residual",
            failure_code="REGISTRATION_QUALITY_FAILED",
            tre_count=36,
            tre_rms_m=0.045,
            tre_median_m=0.044,
            tre_max_m=0.068,
            applied_rotation_rad=1.57,
            applied_translation_m=0.009,
            wall_time_s=12.0,
        ),
    ]


@pytest.fixture
def tracking_rows() -> list[TrackingRow]:
    """A clean sequence of four frames and a stressed one that loses the board."""
    clean = [
        _tracking(index, translation_error_m=value)
        for index, value in enumerate((0.0002, 0.0004, 0.0006, 0.0008))
    ]
    hidden = {
        "sequence_id": "stress-a",
        "clean": False,
        "declared_visible": False,
        "true_visible_marker_count": 0,
        "detected_marker_count": 0,
        "accepted": False,
        "validity_reason": "no_detection",
        "translation_error_m": None,
        "rotation_error_rad": None,
        "phantom_error_m": None,
        "predicted_phantom_std_m": None,
        "reprojection_error_px": None,
        "quality": 0.0,
    }
    stressed = [
        _tracking(0, sequence_id="stress-a", clean=False),
        _tracking(1, **hidden, tracking_usable=True, accepted_age_s=0.10),
        _tracking(2, **hidden, tracking_usable=True, accepted_age_s=0.20),
        _tracking(
            3,
            **{**hidden, "dropped": True, "validity_reason": "dropped_frame"},
            tracking_usable=False,
            accepted_age_s=0.30,
        ),
    ]
    return [*clean, *stressed]


@pytest.fixture
def tables(
    registration_rows: list[RegistrationRow], tracking_rows: list[TrackingRow]
) -> ResultTables:
    """Every table the benchmark suites fill; the robot and full-stack tables are absent."""
    numerical = [
        NumericalRow(
            suite="coordinate_algebra",
            check="composition",
            case_id="batch-1",
            sample_count=320,
            max_error_m=4.0e-15,
            scale_m=3.0,
        ),
        NumericalRow(
            suite="import_equivalence",
            check="nifti_import_vs_dicom_import",
            case_id="grid-a",
            sample_count=24,
            max_error_m=2.5e-9,
            scale_m=0.08,
        ),
    ]
    guards = [
        GuardRow(
            category=category,
            case_id=f"{category}-case",
            subsystem="image import",
            injected="A deliberately wrong input",
            expected="Refused",
            observed_status="refused",
            observed_code="UNIT_MISMATCH",
            detected=True,
        )
        for category in (
            "left_right_flip",
            "factor_1000",
            "non_rigid_calibration",
            "unknown_unit",
        )
    ]
    validity = [
        ValidityLapseRow(
            sequence_id="stress-a",
            lapse_index=0,
            reason_code="TRACKING_STALE",
            max_age_s=0.25,
            last_usable_age_s=0.2496,
            first_unusable_age_s=0.2507,
            require_valid_code="TRACKING_STALE",
            poll_interval_s=0.001,
        )
    ]
    performance = [
        PerformanceRow(
            metric="image import",
            case_id="volume NIfTI",
            repetition=index,
            warmup=index == 0,
            duration_s=0.5 if index == 0 else 0.010 + 0.001 * index,
        )
        for index in range(4)
    ] + [
        PerformanceRow(
            metric="project size on disk",
            case_id="manifest",
            repetition=0,
            warmup=False,
            size_bytes=2048,
        ),
        PerformanceRow(
            metric="tracking update rate",
            case_id="clean-a",
            repetition=0,
            warmup=False,
            rate_hz=19.98,
        ),
    ]
    return ResultTables(
        registration=registration_rows,
        tracking=tracking_rows,
        numerical=numerical,
        guards=guards,
        validity=validity,
        performance=performance,
    )
