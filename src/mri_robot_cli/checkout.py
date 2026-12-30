"""Where the source checkout is, and where the development environment lives.

Two things are only present in a source checkout: the ``benchmarks`` package at the
repository root, and the fixture manifests under ``fixtures/manifests``. The functions here
find the checkout and say plainly when there is none.

The environment locations are the ones the scripts use: a value from the process
environment wins, then the untracked ``.env.local`` at the checkout root, then the default.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from mri_robot_core.errors import CortexNavError, ErrorCode

__all__ = [
    "ENV_LOCAL_NAME",
    "LOCATION_DEFAULTS",
    "Location",
    "find_checkout",
    "installed_checkout",
    "is_checkout",
    "location",
    "read_env_local",
    "require_checkout",
    "resolve_location",
]

ENV_LOCAL_NAME: Final = ".env.local"

LOCATION_DEFAULTS: Final[Mapping[str, str]] = {
    "CORTEXNAV_VENV": "~/.venvs/cortexnav",
    "CORTEXNAV_ROS_PREFIX": "~/.cache/cortexnav/ros",
    "CORTEXNAV_HOME": "~/.local/share/cortexnav",
}
"""Defaults of the environment locations; the same values as ``scripts/verify/env.sh``."""


def is_checkout(directory: Path) -> bool:
    """True when ``directory`` is the root of a CortexNav source checkout."""
    return (
        (directory / "pyproject.toml").is_file()
        and (directory / "benchmarks" / "__main__.py").is_file()
        and (directory / "fixtures" / "manifests").is_dir()
    )


def find_checkout(start: Path | None = None) -> Path | None:
    """Return the checkout that contains ``start`` (by default the working directory)."""
    origin = (Path.cwd() if start is None else Path(start)).resolve()
    for directory in (origin, *origin.parents):
        if is_checkout(directory):
            return directory
    return None


def installed_checkout() -> Path | None:
    """Return the checkout this package was installed from in editable mode, if any."""
    root = Path(__file__).resolve().parents[2]
    return root if is_checkout(root) else None


def require_checkout(what: str, start: Path | None = None) -> Path:
    """Return the checkout that contains ``start``, or fail saying why ``what`` needs one.

    Raises ``CortexNavError(NOT_FOUND)``.
    """
    root = find_checkout(start)
    if root is None:
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"{what} needs a CortexNav source checkout, and the working directory is not "
            "inside one. The benchmarks package lives at the repository root and is not "
            "installed with the product.",
            "checkout",
            recoverable=True,
            action="Change to the root of the CortexNav repository (the folder that holds "
            "pyproject.toml and benchmarks/) and run the command again.",
        )
    return root


def read_env_local(root: Path | None) -> dict[str, str]:
    """Read ``KEY=VALUE`` lines of ``.env.local`` at ``root``; empty when there is none.

    Blank lines and lines starting with ``#`` are ignored, a trailing carriage return and
    one pair of surrounding quotes are removed, and the last assignment of a key wins.
    """
    if root is None:
        return {}
    try:
        text = (root / ENV_LOCAL_NAME).read_text(encoding="utf-8")
    except OSError:
        return {}
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


@dataclass(frozen=True)
class Location:
    """One environment location: its value and where the value came from.

    ``source`` is ``environment``, ``.env.local``, ``default`` or ``unset``.
    """

    name: str
    value: str | None
    source: str

    @property
    def path(self) -> Path | None:
        """The value as a path with ``~`` expanded, or ``None`` when it is unset."""
        return None if self.value is None else Path(self.value).expanduser()


def resolve_location(name: str, environ: Mapping[str, str], local: Mapping[str, str]) -> Location:
    """Resolve a location from an environment and the values of an ``.env.local``."""
    if environ.get(name):
        return Location(name, environ[name], "environment")
    if local.get(name):
        return Location(name, local[name], ENV_LOCAL_NAME)
    default = LOCATION_DEFAULTS.get(name)
    if default is not None:
        return Location(name, default, "default")
    return Location(name, None, "unset")


def location(
    name: str,
    environ: Mapping[str, str] | None = None,
    root: Path | None = None,
) -> Location:
    """Resolve an environment location such as ``CORTEXNAV_HOME`` or ``SLICER_BIN``.

    ``environ`` defaults to the process environment and ``root`` to the checkout that
    contains the working directory or that the package was installed from.
    """
    checkout = root if root is not None else (find_checkout() or installed_checkout())
    return resolve_location(
        name, os.environ if environ is None else environ, read_env_local(checkout)
    )
