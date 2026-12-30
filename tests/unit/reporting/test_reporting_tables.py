"""Result tables: CSV round trips, empty cells and files that must be refused."""

from __future__ import annotations

from pathlib import Path

import pytest

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.reporting import (
    TABLE_FILES,
    PerformanceRow,
    RegistrationRow,
    ResultTables,
    RobotRow,
    TrackingRow,
    read_rows,
    write_rows,
)
from mri_robot_core.reporting.tables import rows_from_csv_text, rows_to_csv_text


def test_every_table_round_trips_unchanged(tables: ResultTables, tmp_path: Path) -> None:
    by_file = {
        "registration_results.csv": tables.registration,
        "tracking_results.csv": tables.tracking,
        "numerical_results.csv": tables.numerical,
        "guard_results.csv": tables.guards,
        "tracking_validity_results.csv": tables.validity,
        "performance_results.csv": tables.performance,
    }

    for name, rows in by_file.items():
        assert rows, name
        model = TABLE_FILES[name]
        path = write_rows(tmp_path / name, rows, model)
        assert read_rows(path, model) == list(rows)


def test_floats_keep_every_digit() -> None:
    row = PerformanceRow(metric="m", case_id="c", repetition=0, warmup=False, duration_s=0.1 + 0.2)

    (back,) = rows_from_csv_text(rows_to_csv_text([row], PerformanceRow), PerformanceRow)

    assert back.duration_s == 0.30000000000000004


def test_columns_carry_their_units() -> None:
    suffixes = ("_m", "_rad", "_s", "_px", "_hz", "_bytes")
    plain_numbers = ("quality", "load_average_1m")
    for model in (RegistrationRow, TrackingRow, RobotRow, PerformanceRow):
        for name, field in model.model_fields.items():
            if "float" in str(field.annotation) and name not in plain_numbers:
                assert name.endswith(suffixes), f"{model.__name__}.{name} states no unit"


def test_a_value_that_does_not_apply_is_an_empty_cell_and_not_zero(
    registration_rows: list[RegistrationRow],
) -> None:
    degenerate = next(row for row in registration_rows if row.group == "degenerate")

    text = rows_to_csv_text([degenerate], RegistrationRow)
    header, line = text.splitlines()
    cells = dict(zip(header.split(","), line.split(","), strict=True))

    assert cells["tre_rms_m"] == ""
    assert cells["fre_rms_m"] == ""
    assert cells["transform_returned"] == "false"
    (back,) = rows_from_csv_text(text, RegistrationRow)
    assert back.tre_rms_m is None
    assert back.failure_code == "DEGENERATE_FIDUCIALS"
    assert back.detail == ""


def test_an_empty_table_is_a_header_and_reads_back_empty(tmp_path: Path) -> None:
    path = write_rows(tmp_path / "tracking_results.csv", [], TrackingRow)

    assert path.read_text(encoding="utf-8").count("\n") == 1
    assert read_rows(path, TrackingRow) == []


def test_text_with_commas_quotes_and_line_breaks_survives() -> None:
    row = PerformanceRow(
        metric='say "hello", twice',
        case_id="line one\nline two",
        repetition=1,
        warmup=True,
        size_bytes=7,
    )

    assert rows_from_csv_text(rows_to_csv_text([row], PerformanceRow), PerformanceRow) == [row]


def test_a_missing_table_is_reported_as_missing(tmp_path: Path) -> None:
    with pytest.raises(CortexNavError) as raised:
        read_rows(tmp_path / "robot_results.csv", RobotRow)

    assert raised.value.code is ErrorCode.ARTIFACT_MISSING


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("", "empty"),
        ("metric,case_id\nm,c\n", "header"),
        (
            "metric,case_id,repetition,warmup,duration_s,size_bytes,rate_hz,detail\nm,c,0\n",
            "line 2 has 3 cells",
        ),
        (
            "metric,case_id,repetition,warmup,duration_s,size_bytes,rate_hz,detail\n"
            "m,c,zero,false,,,,\n",
            "line 2, column repetition",
        ),
        (
            "metric,case_id,repetition,warmup,duration_s,size_bytes,rate_hz,detail\n"
            "m,c,0,false,nan,,,\n",
            "line 2, column duration_s",
        ),
    ],
)
def test_a_damaged_table_is_refused_with_the_place_named(text: str, problem: str) -> None:
    with pytest.raises(CortexNavError) as raised:
        rows_from_csv_text(text, PerformanceRow, name="performance_results.csv")

    assert raised.value.code is ErrorCode.ARTIFACT_CORRUPTED
    assert problem in raised.value.message
    assert raised.value.affected == "file:performance_results.csv"


def test_a_row_of_another_table_cannot_be_written(tables: ResultTables) -> None:
    assert tables.guards is not None
    with pytest.raises(CortexNavError) as raised:
        rows_to_csv_text(tables.guards, PerformanceRow)

    assert raised.value.code is ErrorCode.INVALID_INPUT
