"""Colour and spacing constants of the module.

One place holds every colour so that the panel, the 3D and slice views and the legend
agree. The module never sets window colours: neutral surfaces and ordinary text come from
the active Slicer theme. Only the colours below are the module's own.

Colours are ``#RRGGBB`` strings here. :func:`rgb_unit` gives the 0 to 1 triple that MRML
display nodes take.
"""

from __future__ import annotations

__all__ = [
    "ACCENT_ON_DARK",
    "ACCENT_ON_LIGHT",
    "COLOR_EVALUATION",
    "COLOR_FAILED",
    "COLOR_FIDUCIAL_EXCLUDED",
    "COLOR_FIDUCIAL_INCLUDED",
    "COLOR_PHANTOM",
    "COLOR_ROBOT",
    "COLOR_STALE",
    "COLOR_STANDOFF",
    "COLOR_SURFACE_POINT",
    "COLOR_TARGET_UNSELECTED",
    "COLOR_VALID",
    "COLOR_VIEW_BACKGROUND",
    "COLOR_WORKCELL",
    "ICON_CONTRAST",
    "ICON_SIZE_PX",
    "ICON_STROKE_PX",
    "LEGEND",
    "OPACITY_PHANTOM",
    "OPACITY_WORKCELL",
    "SPACE_1",
    "SPACE_2",
    "SPACE_3",
    "SPACE_4",
    "SPACE_6",
    "TEXT_CONTRAST",
    "accent",
    "contrast_ratio",
    "ensure_contrast",
    "is_dark",
    "relative_luminance",
    "rgb_unit",
    "status_color",
]

# Spacing: a 4 px grid.
SPACE_1 = 4
SPACE_2 = 8
SPACE_3 = 12
SPACE_4 = 16
SPACE_6 = 24

ICON_SIZE_PX = 16
ICON_STROKE_PX = 1.5

# The one accent: the selected target and the pointer ray, nothing else.
ACCENT_ON_DARK = "#16B8D4"
ACCENT_ON_LIGHT = "#0E7C91"

# Validity only.
COLOR_VALID = "#2E9E6B"
COLOR_STALE = "#C98A1B"
COLOR_FAILED = "#D1453B"

# Scene colours, fixed so that the legend, the views and the report agree.
COLOR_FIDUCIAL_INCLUDED = "#E8C547"
COLOR_FIDUCIAL_EXCLUDED = "#8A8A8A"
COLOR_EVALUATION = "#B07CD8"
COLOR_TARGET_UNSELECTED = "#DADFE4"
COLOR_SURFACE_POINT = "#F2F2F2"
COLOR_STANDOFF = "#F08A3C"
COLOR_PHANTOM = "#9AA7B1"
COLOR_ROBOT = "#C9CED3"
OPACITY_PHANTOM = 0.3
# The bench around the phantom: there for orientation, never competing with it.
COLOR_WORKCELL = "#6E747C"
OPACITY_WORKCELL = 0.35
COLOR_VIEW_BACKGROUND = "#1E2126"
"""Background of the 3D view while the workcell is drawn; the robot's own view uses it too."""

LEGEND: tuple[tuple[str, str], ...] = (
    ("Selected target, pointer ray", ACCENT_ON_DARK),
    ("Target, not selected", COLOR_TARGET_UNSELECTED),
    ("Fiducial used in the fit", COLOR_FIDUCIAL_INCLUDED),
    ("Fiducial excluded", COLOR_FIDUCIAL_EXCLUDED),
    ("Evaluation only (never fitted)", COLOR_EVALUATION),
    ("Surface point", COLOR_SURFACE_POINT),
    ("Standoff pose (commanded tool tip)", COLOR_STANDOFF),
    ("Phantom surface", COLOR_PHANTOM),
    ("Robot tool and its axis", COLOR_ROBOT),
    ("Workcell", COLOR_WORKCELL),
)
"""What each scene colour means, in the order the legend lists them.

The slice and 3D views have a dark background in both Slicer themes, so the accent shown
there is the dark-background variant.
"""

# Smallest contrast against the surface behind it (WCAG): text, and icons or boundaries.
TEXT_CONTRAST = 4.5
ICON_CONTRAST = 3.0


def _channels(color: str) -> tuple[int, int, int]:
    text = color.lstrip("#")
    if len(text) != 6:
        raise ValueError(f"{color!r} is not a #RRGGBB colour")
    return (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))


def _hex(channels: tuple[float, float, float]) -> str:
    return "#" + "".join(f"{max(0, min(255, round(value))):02X}" for value in channels)


def rgb_unit(color: str) -> tuple[float, float, float]:
    """Return ``#RRGGBB`` as a red, green, blue triple between 0 and 1."""
    red, green, blue = _channels(color)
    return (red / 255.0, green / 255.0, blue / 255.0)


def relative_luminance(color: str) -> float:
    """Return the WCAG relative luminance of a colour, between 0 (black) and 1 (white)."""

    def linear(channel: int) -> float:
        value = channel / 255.0
        return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4

    red, green, blue = _channels(color)
    return 0.2126 * linear(red) + 0.7152 * linear(green) + 0.0722 * linear(blue)


def contrast_ratio(first: str, second: str) -> float:
    """Return the WCAG contrast ratio of two colours, between 1 and 21."""
    lighter, darker = sorted((relative_luminance(first), relative_luminance(second)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def is_dark(background: str) -> bool:
    """True when a surface colour is dark enough to need light text."""
    return relative_luminance(background) < 0.18


def ensure_contrast(color: str, background: str, minimum: float) -> str:
    """Return ``color``, moved towards black or white until it reaches ``minimum`` contrast.

    The hue is kept: the colour is mixed in small steps with black on a light background
    and with white on a dark one. A colour that already passes is returned unchanged.
    """
    if contrast_ratio(color, background) >= minimum:
        return _hex(_channels(color))
    goal = (255.0, 255.0, 255.0) if is_dark(background) else (0.0, 0.0, 0.0)
    start = _channels(color)
    for step in range(1, 101):
        share = step / 100.0
        mixed = _hex(
            (
                start[0] + (goal[0] - start[0]) * share,
                start[1] + (goal[1] - start[1]) * share,
                start[2] + (goal[2] - start[2]) * share,
            )
        )
        if contrast_ratio(mixed, background) >= minimum:
            return mixed
    return _hex(goal)


def accent(background: str) -> str:
    """Return the accent for a surface: the lighter variant on dark, the darker on light."""
    return ACCENT_ON_DARK if is_dark(background) else ACCENT_ON_LIGHT


def status_color(level: str, background: str, neutral: str, minimum: float) -> str:
    """Return the colour of a validity level on ``background`` with at least ``minimum`` contrast.

    ``valid``, ``stale`` and ``failed`` use the validity colours. ``unavailable`` and
    ``working`` have no colour of their own and use ``neutral``: the theme's disabled text
    colour for "unavailable", its ordinary text colour for "working".
    """
    base = {"valid": COLOR_VALID, "stale": COLOR_STALE, "failed": COLOR_FAILED}.get(level, neutral)
    return ensure_contrast(base, background, minimum)
