"""The service's HTTP interface as an OpenAPI document, and its export to a file.

``interfaces/service_v1.json`` in the source tree is the description clients are written
against. It is the document the running service serves at ``/openapi.json``, written with
sorted keys so that a change of the interface shows as a small diff. Write it again after
changing a route or a schema::

    python -m mri_robot_service.interface interfaces/service_v1.json

A test compares the file with what the service serves and fails when they differ.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mri_robot_service.app import create_app
from mri_robot_service.config import Settings

__all__ = ["main", "openapi_document", "openapi_text"]


def openapi_document() -> dict[str, Any]:
    """Return the OpenAPI document of the service as built with its default job kinds.

    The application is built and described but never started: no home directory is opened
    or created and no port is bound. The document does not depend on the settings, so the
    home named here only satisfies their validation.
    """
    home = Path(tempfile.gettempdir()).resolve() / "cortexnav-interface-export"
    application = create_app(Settings.build(home=home))
    document: dict[str, Any] = application.openapi()
    return document


def openapi_text(document: dict[str, Any]) -> str:
    """Serialise an OpenAPI document the way it is kept in the source tree."""
    return json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Write the OpenAPI document to the given path, or to standard output without one."""
    parser = argparse.ArgumentParser(
        prog="python -m mri_robot_service.interface",
        description="Write the OpenAPI description of the CortexNav service.",
    )
    parser.add_argument("path", nargs="?", type=Path, help="File to write; default: stdout.")
    arguments = parser.parse_args(argv)
    text = openapi_text(openapi_document())
    if arguments.path is None:
        # Bytes, so the output is UTF-8 with plain line feeds whatever the terminal's settings.
        sys.stdout.buffer.write(text.encode("utf-8"))
        return 0
    target: Path = arguments.path
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
