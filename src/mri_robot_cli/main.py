"""The ``cortexnav`` command line.

Every command prints text for a person or, with ``--json``, one JSON document. A failure
is printed as one line that says what happened and one line that says what to do, and the
exit code is non-zero:

* 0: done;
* 1: failed with a structured error;
* 2: the command line was wrong;
* 3: ran to the end, but the result is not usable (a registration that is not valid, a
  required prerequisite that ``doctor`` did not find, a service that could not start);
* 69: ``demo`` did not start because a prerequisite is missing.

``benchmark`` and ``report`` pass on the exit code of the benchmarks package instead.
"""

from __future__ import annotations

import importlib.metadata
from typing import Annotated

import typer

from mri_robot_cli.benchmark_cmd import benchmark_command, report_command
from mri_robot_cli.demo_cmd import demo_command
from mri_robot_cli.doctor import doctor_command
from mri_robot_cli.fixtures_cmd import fixtures_command
from mri_robot_cli.import_cmd import import_command
from mri_robot_cli.register_cmd import register_app
from mri_robot_cli.sample_cmd import fetch_sample_command
from mri_robot_cli.serve_cmd import serve_command
from mri_robot_cli.tracking_cmd import tracking_app

__all__ = ["app"]

app = typer.Typer(
    name="cortexnav",
    help="CortexNav: image-guided navigation research software. Not a medical device and "
    "not for clinical use.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
    rich_markup_mode=None,
)


def _print_version(requested: bool) -> None:
    if requested:
        typer.echo(f"cortexnav {importlib.metadata.version('cortexnav')}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_print_version,
            is_eager=True,
            help="Print the version and stop.",
        ),
    ] = False,
) -> None:
    """Commands exit with 0 when done, 1 on an error, 2 for a wrong command line and 3
    when a result is not usable. Add --json to a command for machine-readable output."""


app.command("doctor")(doctor_command)
app.command("fixtures")(fixtures_command)
app.command("fetch-sample")(fetch_sample_command)
app.command("import")(import_command)
app.add_typer(register_app, name="register")
app.add_typer(tracking_app, name="tracking")
app.command("serve")(serve_command)
app.command("demo")(demo_command)
app.command("benchmark")(benchmark_command)
app.command("report")(report_command)
