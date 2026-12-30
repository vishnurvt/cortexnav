# Copyright 2026 CortexNav contributors
# SPDX-License-Identifier: Apache-2.0
"""Rules for HTTP bodies that need nothing from ROS.

How long a request body may be, and what a response may contain. The HTTP server applies
them; they live here so that they can be checked without a running robot stack.
"""

from __future__ import annotations

import math
from typing import Any

from . import errors
from .errors import ApiError
from .validation import MAX_BODY_BYTES


def declared_body_length(content_length: str | None) -> int:
    """Number of body bytes a request declares in its ``Content-Length`` header.

    A request without the header has no body. Raises :class:`ApiError` with
    ``INVALID_INPUT`` for a value that is not a non-negative integer and with
    ``PAYLOAD_TOO_LARGE`` for more than ``MAX_BODY_BYTES`` bytes.
    """
    if content_length is None:
        return 0
    text = content_length.strip()
    if not text.isascii() or not text.isdigit():
        if text.startswith("-") and text[1:].isascii() and text[1:].isdigit():
            raise ApiError(errors.INVALID_INPUT, "Content-Length is negative", "body")
        raise ApiError(errors.INVALID_INPUT, "Content-Length is not a number", "body")
    length = int(text)
    if length > MAX_BODY_BYTES:
        raise ApiError(
            errors.PAYLOAD_TOO_LARGE,
            f"the request body is {length} bytes; the limit is {MAX_BODY_BYTES}",
            "body",
        )
    return length


def finite_json(value: Any) -> Any:
    """Copy of a JSON-like value with every non-finite number replaced by ``None``.

    JSON has no NaN or infinity. A response never carries one; a value that cannot be
    expressed is reported as null.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    return value
