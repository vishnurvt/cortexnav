"""Path safety for anything a client names on the local filesystem.

A client may only name files and directories inside the configured roots. The path is
resolved first, so ``..`` segments and symbolic links are followed before the check: a link
that sits inside a root but points outside it is refused. The resolved path is returned and
is the only one that should be opened. Paths are passed to library calls as arguments and
never interpolated into a shell command.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from mri_robot_core.errors import CortexNavError, ErrorCode

__all__ = ["resolve_allowed_path", "resolve_import_path"]


def _refuse(message: str, *, action: str | None = None) -> CortexNavError:
    return CortexNavError(ErrorCode.PATH_NOT_ALLOWED, message, "path", action=action)


def resolve_allowed_path(
    candidate: str,
    roots: Sequence[Path],
    *,
    purpose: str,
    no_roots_action: str,
) -> Path:
    """Resolve ``candidate`` and require it to lie inside one of ``roots``.

    ``candidate`` must be an absolute path to something that exists. ``purpose`` says what
    the path is for in messages (for example ``"image import"``). Returns the resolved
    path, with every symbolic link followed.

    Raises ``CortexNavError(PATH_NOT_ALLOWED)`` when the path is empty, relative, contains
    a NUL byte, resolves outside every root, or no root is configured, and
    ``CortexNavError(NOT_FOUND)`` when nothing exists at a path inside a root.
    """
    if not isinstance(candidate, str) or not candidate.strip():
        raise _refuse(f"The {purpose} needs a path; an empty one was given.")
    if "\x00" in candidate:
        raise _refuse(f"The path given for the {purpose} contains a NUL byte.")
    if not roots:
        raise _refuse(
            f"No directory is configured from which the {purpose} is allowed.",
            action=no_roots_action,
        )
    path = Path(candidate)
    if not path.is_absolute():
        raise _refuse(
            f"The path given for the {purpose} must be absolute; {candidate!r} is relative.",
            action="Give the full path of a location inside one of the configured roots.",
        )
    try:
        resolved = path.resolve(strict=False)
        resolved_roots = [root.resolve(strict=False) for root in roots]
    except (OSError, RuntimeError) as exc:
        raise _refuse(
            f"The path given for the {purpose} cannot be resolved ({type(exc).__name__}); it "
            "may contain a loop of symbolic links."
        ) from exc
    if not any(resolved == root or root in resolved.parents for root in resolved_roots):
        raise _refuse(
            f"The path given for the {purpose} resolves to a location outside the configured "
            f"roots ({', '.join(str(root) for root in resolved_roots)}).",
        )
    if not resolved.exists():
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"Nothing exists at {str(resolved)!r}, the path given for the {purpose}.",
            "path",
            action="Check the path; it must name an existing file or directory.",
        )
    return resolved


def resolve_import_path(candidate: str, data_roots: Sequence[Path]) -> Path:
    """Resolve a path named for an image import and require it inside a data root.

    Returns the resolved path of an existing file or directory. See
    :func:`resolve_allowed_path` for the failures.
    """
    return resolve_allowed_path(
        candidate,
        data_roots,
        purpose="image import",
        no_roots_action="Set CORTEXNAV_DATA_ROOTS to the directories that hold your images and "
        "start the service again.",
    )
