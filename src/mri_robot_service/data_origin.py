"""Where an imported image comes from, established from evidence beside the file.

A volume's ``data_origin`` is shown next to it everywhere, so it must not depend on what a
client says. The service looks for a manifest that accompanies the file:

* A generated phantom image set carries ``image_manifest.json`` (schema
  ``cortexnav.image_manifest``), which lists the content hash of every volume it holds. A
  volume whose canonical content hash is listed there is ``synthetic_phantom``. The hash is
  taken from the imported voxels, so the NIfTI file and the DICOM series of one generated
  volume are both recognised.
* A fetched public sample carries ``source.json`` (schema ``cortexnav.sample_source``) with
  the SHA-256 of its NIfTI file. A file with that hash is ``public_sample``.
* Anything else is ``imported``.

The manifest is searched for in the folder of the file and in every folder above it, up to
the data root. A client may declare an origin; a declaration that the evidence does not
support is refused, in either direction, so a generated image cannot be recorded as an
imported one and an imported image cannot be recorded as generated.

Limit: a generated file that was copied away from its image set has no manifest beside it
and is recorded as ``imported``. The record then says that no manifest was found.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from pydantic import JsonValue

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.models import DataOrigin, ImportDecision

__all__ = [
    "IMAGE_MANIFEST_NAME",
    "OriginFinding",
    "establish_data_origin",
    "require_declared_origin",
]

IMAGE_MANIFEST_NAME: Final = "image_manifest.json"
_IMAGE_MANIFEST_SCHEMA: Final = "cortexnav.image_manifest"
_SAMPLE_MANIFEST_NAME: Final = "source.json"
_SAMPLE_MANIFEST_SCHEMA: Final = "cortexnav.sample_source"
_MANIFEST_MAX_BYTES: Final = 4 * 1024 * 1024
_HASH_CHUNK_BYTES: Final = 1024 * 1024


@dataclass(frozen=True)
class OriginFinding:
    """The established origin, the reason in a sentence, and the evidence behind it."""

    origin: DataOrigin
    reason: str
    evidence: dict[str, JsonValue]

    def decision(self, declared: DataOrigin | None) -> ImportDecision:
        """The import decision to keep with the volume."""
        suffix = "" if declared is None else " The client declared the same origin."
        return ImportDecision(
            topic="data_origin",
            choice=self.origin.value,
            reason=self.reason + suffix,
            automatic=True,
        )


def _folders(path: Path, roots: Sequence[Path]) -> Iterator[Path]:
    """The folder of ``path`` and each folder above it, up to the data root that holds it."""
    start = path if path.is_dir() else path.parent
    root = next((item for item in roots if item == start or item in start.parents), None)
    current = start
    while True:
        yield current
        if root is None or current == root or current.parent == current:
            return
        current = current.parent


def _read_document(path: Path) -> dict[str, Any] | None:
    """Read a small JSON object; ``None`` when the file is absent, large or not an object."""
    try:
        if not path.is_file() or path.stat().st_size > _MANIFEST_MAX_BYTES:
            return None
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_HASH_CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def _from_image_manifest(
    manifest_path: Path, document: dict[str, Any], content_hash: str
) -> OriginFinding | None:
    if document.get("schema") != _IMAGE_MANIFEST_SCHEMA:
        return None
    if document.get("data_origin") != DataOrigin.SYNTHETIC_PHANTOM.value:
        return None
    volumes = document.get("volumes")
    for entry in volumes if isinstance(volumes, list) else []:
        if isinstance(entry, dict) and entry.get("content_hash") == content_hash:
            generator = document.get("generator")
            return OriginFinding(
                origin=DataOrigin.SYNTHETIC_PHANTOM,
                reason=(
                    f"The image set manifest {manifest_path.name} beside the data lists these "
                    f"voxels as its generated volume {entry.get('volume_id')!r}."
                ),
                evidence={
                    "kind": "image_manifest",
                    "manifest_sha256": _sha256_file(manifest_path),
                    "image_set_id": document.get("id"),
                    "listed_volume_id": entry.get("volume_id"),
                    "listed_role": entry.get("role"),
                    "statement": document.get("statement"),
                    "generator": generator if isinstance(generator, dict) else None,
                },
            )
    return None


def _from_sample_manifest(
    manifest_path: Path, document: dict[str, Any], import_path: Path
) -> OriginFinding | None:
    if document.get("schema") != _SAMPLE_MANIFEST_SCHEMA or not import_path.is_file():
        return None
    derived = document.get("derived")
    source = document.get("source")
    if not isinstance(derived, dict) or not isinstance(source, dict):
        return None
    if derived.get("sha256") != _sha256_file(import_path):
        return None
    return OriginFinding(
        origin=DataOrigin.PUBLIC_SAMPLE,
        reason=(
            f"The sample manifest {manifest_path.name} beside the file records it as the "
            f"public sample {source.get('name')!r}."
        ),
        evidence={
            "kind": "sample_manifest",
            "manifest_sha256": _sha256_file(manifest_path),
            "sample_name": source.get("name"),
            "source_url": source.get("url"),
            "terms": source.get("terms"),
            "attribution": source.get("attribution"),
        },
    )


def establish_data_origin(
    import_path: Path, content_hash: str, data_roots: Sequence[Path]
) -> OriginFinding:
    """Establish the origin of an imported volume from the manifests beside ``import_path``.

    ``import_path`` is the resolved file or series folder that was imported, ``content_hash``
    the canonical content hash of the imported voxels and ``data_roots`` the resolved data
    roots; the search stops at the root that holds the path.
    """
    seen_image_manifest = False
    for folder in _folders(import_path, data_roots):
        image_manifest = _read_document(folder / IMAGE_MANIFEST_NAME)
        if image_manifest is not None:
            seen_image_manifest = True
            found = _from_image_manifest(folder / IMAGE_MANIFEST_NAME, image_manifest, content_hash)
            if found is not None:
                return found
        sample_manifest = _read_document(folder / _SAMPLE_MANIFEST_NAME)
        if sample_manifest is not None:
            found = _from_sample_manifest(
                folder / _SAMPLE_MANIFEST_NAME, sample_manifest, import_path
            )
            if found is not None:
                return found
    if seen_image_manifest:
        reason = (
            "An image set manifest was found above the data, but it lists no volume with these "
            "voxels, so the data is not recorded as generated."
        )
    else:
        reason = "No image set manifest or sample manifest accompanies the data."
    return OriginFinding(
        origin=DataOrigin.IMPORTED,
        reason=reason,
        evidence={"kind": "none", "image_manifest_found": seen_image_manifest},
    )


def require_declared_origin(declared: DataOrigin | None, finding: OriginFinding) -> None:
    """Refuse a declared origin that the evidence does not support.

    Raises ``CortexNavError(INVALID_INPUT)`` stating both origins and the evidence.
    """
    if declared is None or declared is finding.origin:
        return
    if finding.origin is DataOrigin.IMPORTED:
        action = (
            "Import the data from inside its generated image set or sample folder, where its "
            "manifest is, or declare it as imported."
        )
    else:
        action = (
            f"Leave data_origin out, or declare {finding.origin.value}; the origin of this "
            "data is fixed by the manifest beside it."
        )
    raise CortexNavError(
        ErrorCode.INVALID_INPUT,
        f"The import declares the data origin {declared.value}, but the evidence establishes "
        f"{finding.origin.value}: {finding.reason}",
        "data_origin",
        action=action,
        details={
            "declared": declared.value,
            "established": finding.origin.value,
            "evidence": finding.evidence,
        },
    )
