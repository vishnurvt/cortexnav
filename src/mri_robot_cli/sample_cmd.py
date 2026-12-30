"""``cortexnav fetch-sample``: make the documented public sample image available.

A front end to :func:`mri_robot_core.sample_data.fetch_sample`. The sample is fetched over
HTTPS from the address recorded in the source catalogue, verified against its published
SHA-256 and converted to NIfTI. It is the only command that uses the network, and only
when the file is not cached. Without a network it fails with ``SAMPLE_UNAVAILABLE``; nothing
else in the project needs the sample.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import typer

from mri_robot_cli.checkout import location
from mri_robot_cli.console import JsonOption, emit, handled
from mri_robot_core.sample_data import FetchedSample, fetch_sample, sample_sources

__all__ = ["default_sample_cache", "fetch_sample_command", "sample_document"]


def default_sample_cache() -> Path:
    """Return ``samples`` under the state directory (``CORTEXNAV_HOME``)."""
    home = location("CORTEXNAV_HOME").path
    return (home if home is not None else Path.home() / ".local" / "share" / "cortexnav") / (
        "samples"
    )


def sample_document(sample: FetchedSample) -> dict[str, Any]:
    """Return where a fetched sample is, its checksum and its provenance, JSON-ready."""
    return {
        "name": sample.source.name,
        "downloaded": sample.downloaded,
        "directory": str(sample.directory),
        "original_path": str(sample.original_path),
        "nifti_path": str(sample.nifti_path),
        "manifest_path": str(sample.manifest_path),
        "sha256": sample.source.sha256,
        "provenance": sample.manifest,
    }


def _lines(sample: FetchedSample) -> list[str]:
    source = sample.source
    original = sample.manifest["original"]
    how = "downloaded now" if sample.downloaded else "already cached; no network was used"
    return [
        f"sample:        {source.name} ({source.title}); {how}",
        f"original:      {sample.original_path} ({original['size_bytes']} bytes)",
        f"sha256:        {source.sha256} (matches the published checksum)",
        f"NIfTI copy:    {sample.nifti_path}",
        f"provenance:    {sample.manifest_path}",
        f"source:        {source.url}",
        f"documented in: {source.documented_in}",
        f"terms:         {source.terms}",
        f"attribution:   {source.attribution}",
        f"note:          {sample.manifest['statement']}",
    ]


def fetch_sample_command(
    name: Annotated[
        str, typer.Option("--name", help="Which sample of the catalogue to fetch.")
    ] = "MRHead",
    cache_dir: Annotated[
        Path | None,
        typer.Option(
            "--cache-dir",
            help="Where samples are kept. Default: samples/ under the state directory "
            "(CORTEXNAV_HOME), outside version control.",
        ),
    ] = None,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Use the cached copy only; never open a connection."),
    ] = False,
    list_sources: Annotated[
        bool, typer.Option("--list", help="List the samples of the catalogue and stop.")
    ] = False,
    json_mode: JsonOption = False,
) -> None:
    """Fetch the public sample image, verify its checksum and print its provenance.

    The file is downloaded once from its documented address, checked against the published
    SHA-256 and converted to NIfTI; later runs reuse the cached copy. Without a network the
    command fails with SAMPLE_UNAVAILABLE and names what to do. The sample has no ground
    truth: it shows that real data imports, and no accuracy is claimed with it.
    """
    with handled(json_mode):
        if list_sources:
            sources = sample_sources()
            lines = [f"{entry.name}: {entry.title}. {entry.description}" for entry in sources]
            emit(json_mode, {"sources": list(sources)}, lines)
            return
        target = default_sample_cache() if cache_dir is None else cache_dir
        sample = fetch_sample(target, name, allow_download=not offline)
        emit(json_mode, sample_document(sample), _lines(sample))
