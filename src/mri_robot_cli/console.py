"""Output, errors and exit codes shared by every ``cortexnav`` command.

A command prints either text for a person or, with ``--json``, exactly one JSON document on
standard output. A failure is a :class:`~mri_robot_core.errors.CortexNavError`: in text mode
it is printed on standard error as one line with the code, the explanation and the affected
object, followed by one line with the corrective action; in JSON mode it is the document
``{"error": {...}}`` on standard output. The exit code is non-zero in both cases.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
from collections.abc import Iterable, Iterator, Mapping
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Final, NoReturn

import typer
from pydantic import BaseModel, ValidationError

from mri_robot_core.errors import CortexNavError, ErrorCode

__all__ = [
    "EXIT_ERROR",
    "EXIT_NOT_OK",
    "EXIT_OK",
    "EXIT_USAGE",
    "TRACEBACK_VARIABLE",
    "JsonOption",
    "emit",
    "error_lines",
    "fail",
    "format_matrix",
    "handled",
    "jsonable",
    "note",
    "report_error",
]

EXIT_OK: Final = 0
"""The command did what was asked."""
EXIT_ERROR: Final = 1
"""The command failed with a structured error."""
EXIT_USAGE: Final = 2
"""The command line itself was wrong (reported by the argument parser)."""
EXIT_NOT_OK: Final = 3
"""The command ran to the end, but what it found is not usable: a registration that is not
valid, or a required prerequisite that ``doctor`` did not find."""

TRACEBACK_VARIABLE: Final = "CORTEXNAV_TRACEBACK"
"""Set to ``1`` to let an unexpected exception through with its traceback."""

JsonOption = Annotated[
    bool,
    typer.Option(
        "--json",
        help="Print one JSON document on standard output instead of text.",
    ),
]


def jsonable(value: Any) -> Any:
    """Convert ``value`` into what strict JSON can carry.

    Models become their JSON dump, paths their text, arrays nested lists, enumerations
    their values. A float that is not finite becomes ``None``.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, Enum):
        return jsonable(value.value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [jsonable(item) for item in value]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return jsonable(tolist())
    return str(value)


def emit(json_mode: bool, document: Mapping[str, Any], lines: Iterable[str]) -> None:
    """Print a command's result: ``document`` as JSON, or ``lines`` as text."""
    if json_mode:
        typer.echo(json.dumps(jsonable(document), indent=2))
        return
    for line in lines:
        typer.echo(line)


def note(json_mode: bool, message: str) -> None:
    """Print a progress message on standard error; nothing in JSON mode."""
    if not json_mode:
        typer.echo(message, err=True)


def format_matrix(matrix: Any, *, indent: str = "  ") -> list[str]:
    """Format a 4x4 matrix as four aligned text rows."""
    rows = jsonable(matrix)
    return [indent + "  ".join(f"{float(value): .9f}" for value in row) for row in rows]


def error_lines(error: CortexNavError) -> tuple[str, str]:
    """Return the two text lines of an error: what happened, and what to do about it."""
    return (
        f"error: [{error.code.value}] {error.message} (affected: {error.affected})",
        f"action: {error.action}",
    )


def report_error(
    error: CortexNavError, json_mode: bool, extra: Mapping[str, Any] | None = None
) -> None:
    """Print a structured error in the mode the command was asked for.

    ``extra`` adds further members beside ``error`` to the JSON document.
    """
    if json_mode:
        typer.echo(json.dumps(jsonable({"error": error.to_dict(), **(extra or {})}), indent=2))
        return
    for line in error_lines(error):
        typer.echo(line, err=True)


def fail(
    error: CortexNavError,
    json_mode: bool,
    *,
    exit_code: int = EXIT_ERROR,
    extra: Mapping[str, Any] | None = None,
) -> NoReturn:
    """Report ``error`` and end the command with ``exit_code``."""
    report_error(error, json_mode, extra)
    raise typer.Exit(exit_code)


def _from_validation(exc: ValidationError) -> CortexNavError:
    first = exc.errors(include_url=False, include_input=False)[0]
    where = ".".join(str(part) for part in first["loc"]) or "input"
    return CortexNavError(
        ErrorCode.INVALID_INPUT,
        f"A value read from the input is not valid: {where}: {first['msg']} "
        f"({exc.error_count()} problem(s) in total).",
        where,
    )


@contextlib.contextmanager
def handled(json_mode: bool) -> Iterator[None]:
    """Turn every failure inside the block into a reported error and a non-zero exit.

    A :class:`CortexNavError` is reported as it is. A model validation error becomes
    ``INVALID_INPUT`` naming the first bad field. Anything else becomes ``INTERNAL`` with
    the exception type, unless ``CORTEXNAV_TRACEBACK=1`` asks for the traceback.
    """
    try:
        yield
    except (typer.Exit, typer.Abort, typer.exceptions.TyperException):
        raise  # the command line library's own signals: an exit code or a usage error
    except CortexNavError as error:
        fail(error, json_mode)
    except ValidationError as exc:
        fail(_from_validation(exc), json_mode)
    except Exception as exc:
        if os.environ.get(TRACEBACK_VARIABLE) == "1":
            raise
        detail = str(exc).strip().splitlines()
        fail(
            CortexNavError(
                ErrorCode.INTERNAL,
                f"Unexpected {type(exc).__name__}" + (f": {detail[0]}" if detail else "."),
                "cortexnav",
                action=f"Run the command again with {TRACEBACK_VARIABLE}=1 and report the "
                "traceback it prints.",
            ),
            json_mode,
        )
