"""A small PNG writer for greyscale previews, and the slice layout of an overlay preview.

Only what the previews need is written: 8-bit greyscale, no interlacing, one ``IDAT``
chunk. The bytes depend only on the pixels, so equal images give equal files.
"""

from __future__ import annotations

import struct
import zlib
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mri_robot_core.errors import CortexNavError, ErrorCode

__all__ = ["encode_gray_png", "orthogonal_slices", "preview_rows"]

_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _chunk(kind: bytes, payload: bytes) -> bytes:
    checksum = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", checksum)


def encode_gray_png(pixels: NDArray[Any]) -> bytes:
    """Encode a 2D ``uint8`` array (rows first) as an 8-bit greyscale PNG.

    Raises ``CortexNavError(INVALID_INPUT)`` for an array that is not 2D ``uint8`` or is
    empty.
    """
    image = np.asarray(pixels)
    if image.ndim != 2 or image.dtype != np.uint8 or image.size == 0:
        raise CortexNavError(
            ErrorCode.INVALID_INPUT,
            f"A greyscale PNG needs a non-empty 2D uint8 array; got shape {image.shape} and "
            f"type {image.dtype}.",
            "pixels",
        )
    height, width = image.shape
    rows = np.zeros((height, width + 1), dtype=np.uint8)  # each row starts with filter type 0
    rows[:, 1:] = image
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return (
        _SIGNATURE
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
        + _chunk(b"IEND", b"")
    )


def orthogonal_slices(volume_ijk: NDArray[Any]) -> NDArray[np.uint8]:
    """Lay the three central slices of a volume with values in 0 to 1 side by side.

    From left to right: the slice at the middle ``k`` (axes ``i`` across, ``j`` down), at
    the middle ``j`` (``i`` across, ``k`` down) and at the middle ``i`` (``j`` across, ``k``
    down). The slices are index slices of the grid: they are not resampled to square pixels
    and carry no anatomical orientation. Shorter slices are padded with black at the bottom,
    and a black column separates neighbours.
    """
    data = np.clip(np.asarray(volume_ijk, dtype=np.float64), 0.0, 1.0)
    ni, nj, nk = data.shape
    slices = (data[:, :, nk // 2].T, data[:, nj // 2, :].T, data[ni // 2, :, :].T)
    height = max(item.shape[0] for item in slices)
    columns: list[NDArray[np.uint8]] = []
    for index, item in enumerate(slices):
        tile = np.zeros((height, item.shape[1]), dtype=np.uint8)
        tile[: item.shape[0], :] = np.rint(item * 255.0).astype(np.uint8)
        if index:
            columns.append(np.zeros((height, 1), dtype=np.uint8))
        columns.append(tile)
    return np.concatenate(columns, axis=1)


def preview_rows(*volumes_ijk: NDArray[Any]) -> NDArray[np.uint8]:
    """Stack the :func:`orthogonal_slices` layouts of several volumes of one shape, top down.

    A black row separates neighbours.
    """
    rows: list[NDArray[np.uint8]] = []
    for index, volume in enumerate(volumes_ijk):
        layout = orthogonal_slices(volume)
        if index:
            rows.append(np.zeros((1, layout.shape[1]), dtype=np.uint8))
        rows.append(layout)
    return np.concatenate(rows, axis=0)
