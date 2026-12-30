"""Library of the CortexNav module for 3D Slicer.

The module is a thin client of the local CortexNav service. Everything in this package
except ``scene``, ``widgets`` and ``panels`` is plain Python on the standard library (plus NumPy in
``units``) and is tested outside Slicer:

``clock``
    The raw monotonic clock used for every age and timeout decision.
``api_client``
    HTTP client of the service, with the service's structured errors.
``event_stream``
    Reader of the project event stream; reconnects with ``Last-Event-ID``.
``tasks``
    Worker threads whose results are handed to the main thread through a queue.
``units``
    Conversions between the API (RAS metres, radians) and Slicer (RAS millimetres).
``formatting``
    Numbers as people read them: millimetres and degrees, fixed decimals, aligned.
``styles``
    Colour and spacing constants shared by the panel, the views and the legend.
``view_model``
    Reduces service documents and events to what the interface shows and allows.

``controller``
    What a click does: requests on worker threads, answers applied on the main thread.

``scene`` is the only code that touches the MRML scene; ``widgets`` and ``panels`` build
the Qt interface. These three import Slicer and are loaded only inside it.
"""

from __future__ import annotations

__all__ = [
    "api_client",
    "clock",
    "controller",
    "event_stream",
    "formatting",
    "styles",
    "tasks",
    "units",
    "view_model",
]
