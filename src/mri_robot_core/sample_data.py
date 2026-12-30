"""Fetching one public sample MRI, with its source, checksum and terms on record.

The synthetic phantom is the project's main test image and needs no network. This module
adds one optional real image for looking at the import and display path with real data:
``MRHead`` from the Sample Data module of 3D Slicer. It is a head MRI of a real person who
donated it to the 3D Slicer project. It is never stored in the repository; it is downloaded
on request into a cache folder that the caller chooses.

What a fetch does
-----------------
1. Checks that the source URL has the documented form: the 3D Slicer testing-data release
   address followed by ``SHA256/<checksum>``, the same checksum the entry declares.
2. Reuses the cached file when its SHA-256 matches. Otherwise downloads it over HTTPS,
   following redirects only to GitHub hosts, and keeps it only when the SHA-256 matches.
3. Converts the NRRD file to NIfTI, because NIfTI is what the importer reads. The geometry
   is taken from SimpleITK through the explicit adapter and checked against the NRRD header
   read here; a disagreement stops the conversion.
4. Writes ``source.json`` beside the files: where the image came from, its checksum, its
   terms and attribution, and what was derived from it.

Nothing here is a statement about accuracy. The sample has no ground truth, so no
registration or navigation error can be measured on it.

The only network access is the download in step 2, made only when a fetch is asked for and
the file is not already cached.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final
from urllib.parse import urlsplit

import numpy as np
import SimpleITK as sitk  # noqa: N813
from pydantic import model_validator
from typing_extensions import Self

from mri_robot_core.clock import utc_now_iso
from mri_robot_core.coordinates import Matrix, affine_lps_mm_to_ras_m, affine_ras_mm_to_ras_m
from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_core.image_io.nifti import write_nifti
from mri_robot_core.image_io.sitk_adapter import array_from_sitk_image
from mri_robot_core.image_io.volume import canonical_voxels, content_hash, max_corner_distance_m
from mri_robot_core.models import CoreModel, Identifier, Label, Sha256Hex, Text

__all__ = [
    "SAMPLE_MANIFEST_NAME",
    "SAMPLE_MANIFEST_SCHEMA",
    "SLICER_TESTING_DATA_URL",
    "Downloader",
    "FetchedSample",
    "SampleSource",
    "download_https",
    "fetch_sample",
    "sample_source",
    "sample_sources",
    "verify_source_url",
]

SLICER_TESTING_DATA_URL: Final = "https://github.com/Slicer/SlicerTestingData/releases/download/"
"""Release address of the 3D Slicer testing data, as defined in 3D Slicer (``slicer.util``)."""

SAMPLE_MANIFEST_NAME: Final = "source.json"
SAMPLE_MANIFEST_SCHEMA: Final = "cortexnav.sample_source"

_ALLOWED_REDIRECT_HOSTS: Final = ("github.com", "githubusercontent.com")
_DOWNLOAD_TIMEOUT_S: Final = 60.0
_NRRD_GEOMETRY_TOLERANCE_M: Final = 1e-9
_NRRD_HEADER_LIMIT: Final = 65536

Downloader = Callable[[str, Path, int], None]
"""``downloader(url, destination, max_bytes)`` writes the body of ``url`` to ``destination``
and raises ``CortexNavError(SAMPLE_UNAVAILABLE)`` when it cannot."""


class SampleSource(CoreModel):
    """Where a public sample comes from and on what terms.

    ``url`` and ``sha256`` are the values published by the upstream project named in
    ``documented_in``. ``terms`` and ``attribution`` restate what that project says about
    the data; they are recorded with every fetched copy.
    """

    name: Identifier
    title: Label
    url: Text
    file_name: Label
    sha256: Sha256Hex
    nifti_file_name: Label
    description: Text
    terms: Text
    attribution: Text
    documented_in: Text

    @model_validator(mode="after")
    def _check(self) -> Self:
        for name in (self.file_name, self.nifti_file_name):
            if Path(name).name != name or name in (".", ".."):
                raise ValueError(f"{name!r} must be a plain file name without folders")
        return self


_MRHEAD: Final = SampleSource(
    name="MRHead",
    title="MRHead (3D Slicer sample data)",
    url=SLICER_TESTING_DATA_URL
    + "SHA256/cc211f0dfd9a05ca3841ce1141b292898b2dd2d3f08286affadf823a7e58df93",
    file_name="MR-head.nrrd",
    sha256="cc211f0dfd9a05ca3841ce1141b292898b2dd2d3f08286affadf823a7e58df93",
    nifti_file_name="MRHead.nii.gz",
    description=(
        "Head MRI of a real person, distributed as the MRHead data set of the 3D Slicer "
        "Sample Data module. It is a public sample, not a synthetic phantom."
    ),
    terms=(
        "The 3D Slicer Sample Data module states that the MRHead data set was donated to "
        "the 3D Slicer project by the person visible in the images, to be used without any "
        "restrictions."
    ),
    attribution="3D Slicer project, Sample Data module (https://www.slicer.org).",
    documented_in=(
        "3D Slicer 5.12.4, Sample Data module (SampleData.py): entry MRHead, file "
        "MR-head.nrrd, with this address and SHA-256 checksum."
    ),
)

_SOURCES: Final[dict[str, SampleSource]] = {_MRHEAD.name: _MRHEAD}


def sample_sources() -> tuple[SampleSource, ...]:
    """The public samples that can be fetched."""
    return tuple(_SOURCES.values())


def sample_source(name: str) -> SampleSource:
    """Return the sample with this name; ``CortexNavError(NOT_FOUND)`` when there is none."""
    try:
        return _SOURCES[name]
    except KeyError:
        raise CortexNavError(
            ErrorCode.NOT_FOUND,
            f"There is no public sample named {name!r}. Available: {', '.join(_SOURCES)}.",
            f"sample:{name}",
        ) from None


def verify_source_url(source: SampleSource) -> None:
    """Check that the source address is the documented one for its checksum.

    The address must be :data:`SLICER_TESTING_DATA_URL` followed by ``SHA256/`` and the
    entry's own checksum. Raises ``CortexNavError(INVALID_INPUT)`` otherwise, before
    anything is downloaded.
    """
    expected = f"{SLICER_TESTING_DATA_URL}SHA256/{source.sha256}"
    if source.url != expected:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"The address of sample {source.name!r} is not the documented 3D Slicer "
            "testing-data address for its checksum; nothing was downloaded.",
            f"sample:{source.name}",
            action="Use a sample entry whose address and checksum come from 3D Slicer.",
        )


# --------------------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------------------


def _unavailable(message: str, name: str) -> CortexNavError:
    return CortexNavError(ErrorCode.SAMPLE_UNAVAILABLE, message, f"sample:{name}")


def _host_allowed(url: str) -> bool:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and any(
        host == allowed or host.endswith("." + allowed) for allowed in _ALLOWED_REDIRECT_HOSTS
    )


class _GitHubOnlyRedirects(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to an HTTPS address on a GitHub host."""

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> urllib.request.Request | None:
        if not _host_allowed(newurl):
            raise urllib.error.URLError("redirect to a host that is not allowed")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_https(url: str, destination: Path, max_bytes: int) -> None:
    """Download ``url`` to ``destination`` over HTTPS, reading at most ``max_bytes``.

    Only GitHub hosts are contacted, also after redirects, and the request identifies
    itself with a generic client name. Raises ``CortexNavError(SAMPLE_UNAVAILABLE)`` when
    the host is not allowed, the network fails, the server answers with an error, or the
    body is larger than ``max_bytes``.
    """
    name = "download"
    if not _host_allowed(url):
        raise _unavailable("The sample address is not an HTTPS address on a GitHub host.", name)
    opener = urllib.request.build_opener(_GitHubOnlyRedirects)
    request = urllib.request.Request(url, headers={"User-Agent": "sample-data-fetch"})
    try:
        with (
            opener.open(request, timeout=_DOWNLOAD_TIMEOUT_S) as response,
            destination.open("wb") as handle,
        ):
            received = 0
            while block := response.read(1 << 16):
                received += len(block)
                if received > max_bytes:
                    raise _unavailable(
                        f"The server sent more than the {max_bytes} bytes allowed for this "
                        "sample; the download was stopped.",
                        name,
                    )
                handle.write(block)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", None) or getattr(exc, "code", None) or type(exc).__name__
        raise _unavailable(f"The sample could not be downloaded: {reason}.", name) from exc


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------------------
# NRRD to NIfTI
# --------------------------------------------------------------------------------------


def _unsupported(message: str, name: str) -> CortexNavError:
    return CortexNavError(
        ErrorCode.UNSUPPORTED_IMAGE,
        message,
        f"sample:{name}",
        recoverable=False,
        action="Report this sample file; it cannot be converted safely.",
    )


def _nrrd_fields(path: Path, name: str) -> dict[str, str]:
    """Read the ``field: value`` lines of an NRRD header (the text before the blank line)."""
    with path.open("rb") as handle:
        head = handle.read(_NRRD_HEADER_LIMIT)
    text = head.split(b"\n\n", 1)[0].decode("ascii", errors="replace")
    lines = text.splitlines()
    if not lines or not lines[0].startswith("NRRD"):
        raise _unsupported("The sample file is not an NRRD file.", name)
    fields: dict[str, str] = {}
    for line in lines[1:]:
        if line.startswith("#") or ":=" in line or ": " not in line:
            continue
        key, value = line.split(": ", 1)
        fields[key.strip().lower()] = value.strip()
    return fields


def _vector(text: str) -> list[float]:
    return [float(part) for part in text.strip("()").split(",")]


def _nrrd_affine_ras_m(path: Path, name: str) -> Matrix:
    """Voxel affine to RAS metres as the NRRD header states it.

    Supports the two patient spaces that carry an explicit orientation,
    ``left-posterior-superior`` and ``right-anterior-superior``, with three spatial axes.
    Lengths are millimetres: NRRD files written by 3D Slicer use millimetres, and a
    ``space units`` field, when present, must say so.
    """
    fields = _nrrd_fields(path, name)
    space = fields.get("space", "").lower()
    directions = fields.get("space directions", "").split()
    if space not in ("left-posterior-superior", "right-anterior-superior") or len(directions) != 3:
        raise _unsupported(
            "The NRRD header does not state a patient space with three spatial axes "
            f"(space: {space or 'missing'}).",
            name,
        )
    units = fields.get("space units")
    if units is not None and [unit.strip('"') for unit in units.split()] != ["mm"] * 3:
        raise _unsupported(f"The NRRD header states space units {units}; expected mm.", name)
    affine = np.eye(4)
    try:
        affine[:3, :3] = np.array([_vector(direction) for direction in directions]).T
        affine[:3, 3] = _vector(fields["space origin"])
    except (KeyError, ValueError) as exc:
        raise _unsupported("The geometry in the NRRD header cannot be read.", name) from exc
    if space == "left-posterior-superior":
        return affine_lps_mm_to_ras_m(affine, name="nrrd_affine")
    return affine_ras_mm_to_ras_m(affine, name="nrrd_affine")


def _convert_to_nifti(original: Path, nifti_path: Path, name: str) -> dict[str, Any]:
    """Convert the NRRD sample to NIfTI and return a description of the result."""
    try:
        image = sitk.ReadImage(str(original))
    except RuntimeError as exc:
        raise _unsupported("The sample file could not be read as an image.", name) from exc
    data_ijk, affine = array_from_sitk_image(image)
    data = canonical_voxels(data_ijk, affected=f"sample:{name}")
    shape = (int(data.shape[0]), int(data.shape[1]), int(data.shape[2]))
    difference = max_corner_distance_m(affine, _nrrd_affine_ras_m(original, name), shape)
    if difference > _NRRD_GEOMETRY_TOLERANCE_M:
        raise _unsupported(
            "The geometry read by the image library differs from the geometry stated in the "
            f"NRRD header by {difference * 1000:.3g} mm at a corner of the volume.",
            name,
        )
    partial = nifti_path.with_name("partial-" + nifti_path.name)
    write_nifti(partial, data, affine)
    os.replace(partial, nifti_path)
    return {
        "file_name": nifti_path.name,
        "sha256": _sha256_file(nifti_path),
        "content_hash": content_hash(data),
        "shape_ijk": list(shape),
        "dtype": data.dtype.name,
        "spacing_m": [float(value) for value in np.linalg.norm(affine[:3, :3], axis=0)],
        "affine_ras_m_from_voxel": affine.tolist(),
        "conversion": (
            "NRRD read with SimpleITK; geometry converted from LPS millimetres to RAS metres "
            "and checked against the NRRD header; voxels unchanged; written as NIfTI-1 with "
            "millimetre units and identical sform and qform."
        ),
        "header_geometry_difference_m": difference,
    }


# --------------------------------------------------------------------------------------
# Fetch
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FetchedSample:
    """A sample that is present, verified and converted.

    ``original_path`` is the file as published, ``nifti_path`` the NIfTI conversion to
    import, and ``manifest_path`` the ``source.json`` beside them, whose content is
    ``manifest``. ``downloaded`` is true when this call used the network and false when the
    cached copy was reused.
    """

    source: SampleSource
    directory: Path
    original_path: Path
    nifti_path: Path
    manifest_path: Path
    manifest: dict[str, Any]
    downloaded: bool


def _corrupted(message: str, name: str, action: str) -> CortexNavError:
    return CortexNavError(ErrorCode.ARTIFACT_CORRUPTED, message, f"sample:{name}", action=action)


def _obtain(
    source: SampleSource,
    original: Path,
    downloader: Downloader,
    allow_download: bool,
    max_bytes: int,
) -> bool:
    """Make sure the verified original file is present; return whether it was downloaded."""
    if original.exists():
        if _sha256_file(original) != source.sha256:
            raise _corrupted(
                f"The cached copy of sample {source.name!r} does not match its published "
                "SHA-256 checksum.",
                source.name,
                "Delete the cached sample folder and fetch the sample again.",
            )
        return False
    if not allow_download:
        raise _unavailable(
            f"Sample {source.name!r} is not in the cache and downloading is turned off.",
            source.name,
        )
    partial = original.with_name(original.name + ".partial")
    try:
        downloader(source.url, partial, max_bytes)
        if not partial.exists():
            raise _unavailable("The download produced no file.", source.name)
        if _sha256_file(partial) != source.sha256:
            raise _corrupted(
                f"The downloaded file for sample {source.name!r} does not match its published "
                "SHA-256 checksum and was discarded.",
                source.name,
                "Try again later. If it keeps failing, the published file has changed.",
            )
        os.replace(partial, original)
    finally:
        partial.unlink(missing_ok=True)
    return True


def _read_manifest(path: Path) -> dict[str, Any] | None:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


def _manifest_is_current(
    manifest: dict[str, Any] | None, source: SampleSource, nifti_path: Path
) -> bool:
    if manifest is None or not nifti_path.exists():
        return False
    derived = manifest.get("derived")
    return (
        manifest.get("schema") == SAMPLE_MANIFEST_SCHEMA
        and manifest.get("source") == source.model_dump(mode="json")
        and isinstance(derived, dict)
        and derived.get("sha256") == _sha256_file(nifti_path)
    )


def fetch_sample(
    cache_dir: str | Path,
    source: SampleSource | str = "MRHead",
    *,
    downloader: Downloader | None = None,
    allow_download: bool = True,
    max_bytes: int = 64 * 1024 * 1024,
) -> FetchedSample:
    """Make a public sample available under ``cache_dir`` and return where it is.

    The files are kept in ``<cache_dir>/<name>/``: the original as published, its NIfTI
    conversion and ``source.json``. ``cache_dir`` belongs outside version control.

    ``source`` is a sample name or a :class:`SampleSource`. ``downloader`` replaces the
    HTTPS download (:func:`download_https`), ``allow_download=False`` restricts the call to
    the cache, and ``max_bytes`` bounds the size of a download.

    Raises ``CortexNavError``:

    * ``INVALID_INPUT`` when the source address is not the documented one;
    * ``SAMPLE_UNAVAILABLE`` when the file is not cached and cannot be downloaded;
    * ``ARTIFACT_CORRUPTED`` when a cached or downloaded file fails its checksum (a failed
      download is discarded);
    * ``UNSUPPORTED_IMAGE`` when the file cannot be converted without doubt about its
      geometry.

    Everything else in the project works without this function and without a network.
    """
    entry = sample_source(source) if isinstance(source, str) else source
    verify_source_url(entry)
    directory = Path(cache_dir) / entry.name
    directory.mkdir(parents=True, exist_ok=True)
    original = directory / entry.file_name
    nifti_path = directory / entry.nifti_file_name
    manifest_path = directory / SAMPLE_MANIFEST_NAME
    downloaded = _obtain(
        entry,
        original,
        download_https if downloader is None else downloader,
        allow_download,
        max_bytes,
    )
    manifest = None if downloaded else _read_manifest(manifest_path)
    if manifest is None or not _manifest_is_current(manifest, entry, nifti_path):
        manifest = {
            "schema": SAMPLE_MANIFEST_SCHEMA,
            "schema_version": 1,
            "data_origin": "public_sample",
            "source": entry.model_dump(mode="json"),
            "original": {
                "file_name": original.name,
                "sha256": entry.sha256,
                "size_bytes": original.stat().st_size,
                "checksum_verified": True,
            },
            "derived": _convert_to_nifti(original, nifti_path, entry.name),
            "recorded_utc": utc_now_iso(),
            "statement": (
                "Public sample image of a real person. It has no ground truth, so no accuracy "
                "is measured or claimed with it. Keep it out of version control."
            ),
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
    return FetchedSample(
        source=entry,
        directory=directory,
        original_path=original,
        nifti_path=nifti_path,
        manifest_path=manifest_path,
        manifest=manifest,
        downloaded=downloaded,
    )
