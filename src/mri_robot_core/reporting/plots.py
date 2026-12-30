"""Charts for the benchmark report, drawn with Matplotlib and returned as inline SVG.

Every function takes plain numbers and returns one ``<svg>`` element as text, ready to be
placed in an HTML page. The SVG refers to nothing outside itself: no fonts, images, style
sheets or namespaces with addresses. Text stays text, in the page's own font.

Conventions, following the report's design rules:

* One neutral ink for marks and one accent for the series the chart is about.
* Meaning is never carried by colour alone: series differ in marker shape or hatching and
  are named in a legend, so a chart reads the same printed in grey.
* Axes name their unit. Gridlines are faint. A gate is a dashed line with its value.
* The sample count is part of the chart: each row or legend entry states its ``n``.

The values behind every chart are also in a table beside it in the report, so each number
can be read without a pointer.
"""

from __future__ import annotations

import io
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import matplotlib

matplotlib.use("Agg")

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

__all__ = [
    "ACCENT",
    "CaseErrors",
    "PairedErrors",
    "SequenceBars",
    "TimingSamples",
    "case_error_chart",
    "paired_error_chart",
    "timing_chart",
    "tracking_sequence_chart",
    "uncertainty_chart",
]

ACCENT: Final = "#0E7C91"
"""The accent of the light report, from the design tokens."""

_INK: Final = "#1F2933"
_SECONDARY: Final = "#52606D"
_MUTED: Final = "#6B7785"
_GRID: Final = "#E4E7EB"
_LIGHT: Final = "#C5CCD3"
_WIDTH_IN: Final = 9.2
_FONT_STACK: Final = (
    "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
)
_RC: Final[dict[str, Any]] = {
    "svg.fonttype": "none",
    "svg.hashsalt": "cortexnav-report",
    "font.family": ["DejaVu Sans"],
    "font.size": 9.5,
    "axes.edgecolor": _MUTED,
    "axes.labelcolor": _INK,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": _SECONDARY,
    "ytick.color": _SECONDARY,
    "text.color": _INK,
    "grid.color": _GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "legend.fontsize": 9.0,
    "hatch.linewidth": 0.6,
    "figure.facecolor": "none",
    "axes.facecolor": "none",
    "savefig.facecolor": "none",
}


# --------------------------------------------------------------------------------------
# Data handed to the charts
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CaseErrors:
    """One row of :func:`case_error_chart`.

    ``central`` is drawn as the mark and ``low`` to ``high`` as a line through it; all in
    the chart's unit. A case without a value (``central`` is ``None``) is drawn as a cross
    at the right edge with ``note``. ``highlighted`` rows use the accent.
    """

    label: str
    central: float | None
    low: float | None = None
    high: float | None = None
    highlighted: bool = True
    note: str = ""


@dataclass(frozen=True)
class PairedErrors:
    """One row of :func:`paired_error_chart`: two values for the same case."""

    label: str
    reference: float | None
    improved: float | None


@dataclass(frozen=True)
class SequenceBars:
    """One tracking sequence of :func:`tracking_sequence_chart`.

    Errors are in the chart's unit, over the accepted frames; ``p95`` is ``None`` when the
    sample is too small for one. The three frame counts add up to the sequence's frames.
    """

    label: str
    clean: bool
    median: float | None
    p95: float | None
    maximum: float | None
    accepted: int
    rejected: int
    dropped: int


@dataclass(frozen=True)
class TimingSamples:
    """One row of :func:`timing_chart`: the measured durations of one operation, in seconds."""

    label: str
    durations_s: Sequence[float]
    p95_s: float | None = None


# --------------------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------------------


def _figure(height_in: float) -> Figure:
    return Figure(figsize=(_WIDTH_IN, height_in), dpi=100)


def _plain(value: float, _position: int = 0) -> str:
    """Tick text without exponents: 0.01, 0.1, 1, 10, 1000."""
    if value <= 0.0 or not math.isfinite(value):
        return ""
    return f"{value:g}"


def _log_axis(axis: Any) -> None:
    axis.set_major_locator(LogLocator(base=10.0, numticks=12))
    axis.set_major_formatter(FuncFormatter(_plain))
    axis.set_minor_formatter(NullFormatter())


def _log_limits(values: Sequence[float]) -> tuple[float, float]:
    positive = [value for value in values if value > 0.0 and math.isfinite(value)]
    if not positive:
        return 0.1, 10.0
    low = 10.0 ** math.floor(math.log10(min(positive)) - 0.05)
    high = 10.0 ** math.ceil(math.log10(max(positive)) + 0.05)
    return low, max(high, low * 10.0)


def _gate_line(axes: Axes, value: float, text: str, *, vertical: bool = True) -> None:
    if vertical:
        axes.axvline(value, color=_INK, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
        axes.annotate(
            text,
            xy=(value, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.0,
            color=_INK,
        )
    else:
        axes.axhline(value, color=_INK, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)


def _rows_axis(axes: Axes, labels: Sequence[str]) -> None:
    axes.set_yticks(range(len(labels)))
    axes.set_yticklabels(list(labels))
    axes.set_ylim(len(labels) - 0.5, -0.5)
    axes.tick_params(axis="y", length=0)
    axes.grid(axis="x", zorder=0)
    axes.set_axisbelow(True)


def _to_svg(figure: Figure, description: str) -> str:
    """Render ``figure`` as one self-contained ``<svg>`` element described for readers."""
    buffer = io.StringIO()
    with matplotlib.rc_context(_RC):
        figure.savefig(buffer, format="svg", metadata={"Date": None, "Creator": None})
    text = buffer.getvalue()
    text = text[text.index("<svg") :]
    text = re.sub(r"<metadata>.*?</metadata>\s*", "", text, flags=re.DOTALL)
    text = re.sub(r'\s+xmlns(:\w+)?="[^"]*"', "", text)
    text = text.replace("'DejaVu Sans'", _FONT_STACK).replace("DejaVu Sans", _FONT_STACK)
    label = (
        description.replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return text.replace("<svg", f'<svg role="img" aria-label="{label}"', 1).strip()


def _draw(height_in: float) -> tuple[Figure, Any]:
    """A figure made under the report's style. Call inside ``matplotlib.rc_context``."""
    figure = _figure(height_in)
    return figure, figure.subplots()


# --------------------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------------------


def case_error_chart(
    cases: Sequence[CaseErrors],
    *,
    unit: str,
    quantity: str,
    mark_name: str,
    range_name: str,
    gate: float | None = None,
    gate_text: str = "",
    description: str,
    log: bool = False,
) -> str:
    """Error of each case as a mark with a line from ``low`` to ``high``, one row per case.

    ``unit`` and ``quantity`` label the value axis (for example ``mm`` and ``Error at 24
    held-out targets``). ``mark_name`` and ``range_name`` say in the legend what the mark
    and the line are. ``gate`` draws the acceptance limit. With ``log`` the axis is
    logarithmic, for cases that differ by orders of magnitude.
    """
    with matplotlib.rc_context(_RC):
        figure, axes = _draw(0.9 + 0.27 * max(len(cases), 1))
        values = [
            value
            for case in cases
            for value in (case.central, case.low, case.high)
            if value is not None
        ]
        if gate is not None:
            values.append(gate)
        if log:
            low, high = _log_limits(values)
            axes.set_xscale("log")
            axes.set_xlim(low, high)
            _log_axis(axes.xaxis)
        else:
            high = 1.12 * max(values) if values else 1.0
            axes.set_xlim(0.0, high)
        for row, case in enumerate(cases):
            colour = ACCENT if case.highlighted else _INK
            if case.central is None:
                axes.plot(
                    [high], [row], marker="x", color=_INK, markersize=7, clip_on=False, zorder=4
                )
                axes.annotate(
                    case.note or "no value",
                    xy=(high, row),
                    xytext=(-8, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize=9.0,
                    color=_INK,
                )
                continue
            if case.low is not None and case.high is not None:
                axes.plot([case.low, case.high], [row, row], color=colour, linewidth=1.4, zorder=2)
                axes.plot([case.high], [row], marker="|", color=colour, markersize=8, zorder=3)
            axes.plot(
                [case.central],
                [row],
                marker="o" if case.highlighted else "s",
                color=colour,
                markerfacecolor=colour if case.highlighted else "white",
                markersize=6,
                zorder=4,
            )
            if case.note:
                axes.annotate(
                    case.note,
                    xy=(case.high if case.high is not None else case.central, row),
                    xytext=(8, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=9.0,
                    color=_SECONDARY,
                )
        _rows_axis(axes, [case.label for case in cases])
        if gate is not None:
            _gate_line(axes, gate, gate_text)
        axes.set_xlabel(f"{quantity} ({unit}); n = {len(cases)} cases")
        handles = [
            axes.plot([], [], marker="o", color=ACCENT, linestyle="none", markersize=6)[0],
            axes.plot([], [], marker="|", color=ACCENT, linestyle="-", markersize=8)[0],
        ]
        figure.legend(
            handles,
            [mark_name, range_name],
            loc="upper left",
            ncols=2,
            bbox_to_anchor=(0.0, 1.0),
            handletextpad=0.4,
            columnspacing=1.6,
        )
        figure.tight_layout(rect=(0.0, 0.0, 1.0, 1.0 - 0.34 / figure.get_figheight()))
        return _to_svg(figure, description)


def paired_error_chart(
    cases: Sequence[PairedErrors],
    *,
    unit: str,
    quantity: str,
    reference_name: str,
    improved_name: str,
    description: str,
) -> str:
    """Two values per case on a logarithmic axis, joined by a line.

    The reference value is a hollow square in the neutral ink and the improved value a
    filled circle in the accent, so the two are told apart without colour.
    """
    with matplotlib.rc_context(_RC):
        figure, axes = _draw(0.9 + 0.25 * max(len(cases), 1))
        values = [
            value
            for case in cases
            for value in (case.reference, case.improved)
            if value is not None
        ]
        low, high = _log_limits(values)
        axes.set_xscale("log")
        axes.set_xlim(low, high)
        _log_axis(axes.xaxis)
        for row, case in enumerate(cases):
            if case.reference is not None and case.improved is not None:
                axes.plot([case.improved, case.reference], [row, row], color=_LIGHT, linewidth=1.4)
            if case.reference is not None:
                axes.plot(
                    [case.reference],
                    [row],
                    marker="s",
                    color=_INK,
                    markerfacecolor="white",
                    markersize=6,
                    zorder=3,
                )
            if case.improved is not None:
                axes.plot([case.improved], [row], marker="o", color=ACCENT, markersize=6, zorder=4)
        _rows_axis(axes, [case.label for case in cases])
        axes.set_xlabel(f"{quantity} ({unit}, logarithmic); n = {len(cases)} cases")
        handles = [
            axes.plot([], [], marker="o", color=ACCENT, linestyle="none", markersize=6)[0],
            axes.plot([], [], marker="s", color=_INK, markerfacecolor="white", linestyle="none")[0],
        ]
        figure.legend(
            handles,
            [improved_name, reference_name],
            loc="upper left",
            ncols=2,
            bbox_to_anchor=(0.0, 1.0),
            handletextpad=0.4,
            columnspacing=1.6,
        )
        figure.tight_layout(rect=(0.0, 0.0, 1.0, 1.0 - 0.34 / figure.get_figheight()))
        return _to_svg(figure, description)


def tracking_sequence_chart(
    sequences: Sequence[SequenceBars],
    *,
    unit: str,
    quantity: str,
    gate: float | None,
    gate_text: str,
    description: str,
) -> str:
    """Per sequence: the error of accepted frames, and what became of every frame.

    The left panel shows the median as a mark with a line to the maximum and a tick at the
    95th percentile where the sample supports one, on a logarithmic axis. Clean sequences,
    to which the accuracy gate applies, are filled circles in the accent; stressed ones are
    hollow squares. The right panel splits each sequence's frames into accepted, rejected
    and dropped, told apart by tone and hatching, with the counts written beside the bar.
    """
    with matplotlib.rc_context(_RC):
        figure = _figure(1.0 + 0.3 * max(len(sequences), 1))
        left, right = figure.subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": (3, 2)})
        values = [
            value
            for item in sequences
            for value in (item.median, item.p95, item.maximum)
            if value is not None
        ]
        if gate is not None:
            values.append(gate)
        low, high = _log_limits(values)
        left.set_xscale("log")
        left.set_xlim(low, high)
        _log_axis(left.xaxis)
        for row, item in enumerate(sequences):
            total = item.accepted + item.rejected + item.dropped
            colour = ACCENT if item.clean else _INK
            if item.median is not None:
                top = item.maximum if item.maximum is not None else item.median
                left.plot([item.median, top], [row, row], color=colour, linewidth=1.4, zorder=2)
                left.plot([top], [row], marker="|", color=colour, markersize=8, zorder=3)
                if item.p95 is not None:
                    left.plot([item.p95], [row], marker="|", color=colour, markersize=5, zorder=3)
                left.plot(
                    [item.median],
                    [row],
                    marker="o" if item.clean else "s",
                    color=colour,
                    markerfacecolor=colour if item.clean else "white",
                    markersize=6,
                    zorder=4,
                )
            else:
                left.annotate(
                    "no accepted frame",
                    xy=(low, row),
                    xytext=(6, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9.0,
                    color=_SECONDARY,
                )
            if total:
                start = 0.0
                for count, face, hatch in (
                    (item.accepted, _SECONDARY, None),
                    (item.rejected, "white", "////"),
                    (item.dropped, "white", None),
                ):
                    share = count / total
                    right.barh(
                        row,
                        share,
                        left=start,
                        height=0.62,
                        color=face,
                        edgecolor=_SECONDARY,
                        hatch=hatch,
                        linewidth=0.8,
                        zorder=2,
                    )
                    start += share
            right.annotate(
                f"{item.accepted} / {total}",
                xy=(1.0, row),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=9.0,
                color=_INK,
            )
        _rows_axis(left, [item.label for item in sequences])
        right.tick_params(axis="y", length=0)
        right.set_xlim(0.0, 1.0)
        right.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        right.set_xticklabels(["0", "25", "50", "75", "100"])
        right.spines["left"].set_visible(False)
        right.grid(axis="x", zorder=0)
        right.set_axisbelow(True)
        if gate is not None:
            _gate_line(left, gate, gate_text)
        left.set_xlabel(f"{quantity} ({unit}, logarithmic)")
        right.set_xlabel("Share of frames (%); accepted / all frames")
        handles = [
            left.plot([], [], marker="o", color=ACCENT, linestyle="none", markersize=6)[0],
            left.plot([], [], marker="s", color=_INK, markerfacecolor="white", linestyle="none")[0],
            left.plot([], [], marker="|", color=_INK, linestyle="-", markersize=8)[0],
            right.barh([0], [0], color=_SECONDARY, edgecolor=_SECONDARY),
            right.barh([0], [0], color="white", edgecolor=_SECONDARY, hatch="////"),
            right.barh([0], [0], color="white", edgecolor=_SECONDARY),
        ]
        figure.legend(
            handles,
            [
                "median, clean sequence",
                "median, stressed sequence",
                "to the maximum (short tick: p95)",
                "accepted",
                "rejected",
                "dropped",
            ],
            loc="upper left",
            ncols=6,
            bbox_to_anchor=(0.0, 1.0),
            handletextpad=0.4,
            columnspacing=1.2,
            fontsize=8.5,
        )
        figure.tight_layout(rect=(0.0, 0.0, 0.97, 1.0 - 0.4 / figure.get_figheight()))
        return _to_svg(figure, description)


def uncertainty_chart(
    predicted: Sequence[float],
    observed: Sequence[float],
    accepted: Sequence[bool],
    *,
    unit: str,
    limit: float | None,
    limit_text: str,
    description: str,
) -> str:
    """Observed error against the tracker's predicted standard deviation, one point a frame.

    Both axes are logarithmic, in ``unit``. Accepted frames are filled circles in the
    accent and rejected ones grey crosses. The solid line is observed = predicted and the
    dashed one observed = twice the prediction; an honest prediction keeps most points
    under the dashed line. ``limit`` marks the prediction above which a frame is rejected.
    """
    if not len(predicted) == len(observed) == len(accepted):
        raise ValueError("predicted, observed and accepted must have the same length")
    with matplotlib.rc_context(_RC):
        figure, axes = _draw(4.4)
        low, high = _log_limits([*predicted, *observed, *([limit] if limit else [])])
        axes.set_xscale("log")
        axes.set_yscale("log")
        axes.set_xlim(low, high)
        axes.set_ylim(low, high)
        _log_axis(axes.xaxis)
        _log_axis(axes.yaxis)
        axes.grid(zorder=0)
        axes.set_axisbelow(True)
        axes.plot([low, high], [low, high], color=_INK, linewidth=1.0, zorder=2)
        axes.plot(
            [low, high / 2.0],
            [2.0 * low, high],
            color=_INK,
            linewidth=1.0,
            linestyle=(0, (4, 3)),
            zorder=2,
        )
        kept = [index for index, flag in enumerate(accepted) if flag]
        refused = [index for index, flag in enumerate(accepted) if not flag]
        axes.plot(
            [predicted[index] for index in refused],
            [observed[index] for index in refused],
            marker="x",
            linestyle="none",
            color=_SECONDARY,
            markersize=5.5,
            zorder=3,
        )
        axes.plot(
            [predicted[index] for index in kept],
            [observed[index] for index in kept],
            marker="o",
            linestyle="none",
            color=ACCENT,
            markersize=3.2,
            alpha=0.75,
            zorder=4,
        )
        if limit:
            axes.axvline(limit, color=_MUTED, linewidth=0.9, linestyle=(0, (1, 2)), zorder=1)
            axes.annotate(
                limit_text,
                xy=(limit, low),
                xytext=(-4, 6),
                textcoords="offset points",
                rotation=90,
                ha="right",
                va="bottom",
                fontsize=8.5,
                color=_SECONDARY,
            )
        axes.set_xlabel(f"Predicted standard deviation at the phantom origin ({unit})")
        axes.set_ylabel(f"Observed error at the phantom origin ({unit})")
        handles = [
            axes.plot([], [], marker="o", color=ACCENT, linestyle="none", markersize=4)[0],
            axes.plot([], [], marker="x", color=_SECONDARY, linestyle="none", markersize=5.5)[0],
            axes.plot([], [], color=_INK, linewidth=1.0)[0],
            axes.plot([], [], color=_INK, linewidth=1.0, linestyle=(0, (4, 3)))[0],
        ]
        figure.legend(
            handles,
            [
                f"accepted frame (n = {len(kept)})",
                f"rejected frame with a pose (n = {len(refused)})",
                "observed = predicted",
                "observed = 2 x predicted",
            ],
            loc="upper left",
            ncols=4,
            bbox_to_anchor=(0.0, 1.0),
            handletextpad=0.4,
            columnspacing=1.4,
        )
        figure.tight_layout(rect=(0.0, 0.0, 1.0, 1.0 - 0.34 / figure.get_figheight()))
        return _to_svg(figure, description)


def timing_chart(groups: Sequence[TimingSamples], *, description: str) -> str:
    """Every measured duration of each operation as a tick, with the median marked.

    One row per operation, on a logarithmic axis in milliseconds. Each grey tick is one
    repetition, the accent bar is the median, and the short ink bar the 95th percentile
    where one was supplied. The number of repetitions is written at the end of the row.
    """
    with matplotlib.rc_context(_RC):
        figure, axes = _draw(0.95 + 0.34 * max(len(groups), 1))
        every = [1000.0 * value for group in groups for value in group.durations_s]
        low, high = _log_limits(every)
        axes.set_xscale("log")
        axes.set_xlim(low, high)
        _log_axis(axes.xaxis)
        for row, group in enumerate(groups):
            values = sorted(1000.0 * value for value in group.durations_s)
            axes.plot(
                values,
                [row] * len(values),
                marker="|",
                linestyle="none",
                color=_MUTED,
                markersize=9,
                markeredgewidth=0.7,
                alpha=0.55,
                zorder=2,
            )
            if values:
                middle = len(values) // 2
                median = (
                    values[middle]
                    if len(values) % 2
                    else (values[middle - 1] + values[middle]) / 2.0
                )
                axes.plot(
                    [median],
                    [row],
                    marker="|",
                    color=ACCENT,
                    markersize=17,
                    markeredgewidth=2.6,
                    zorder=4,
                )
            if group.p95_s is not None:
                axes.plot(
                    [1000.0 * group.p95_s],
                    [row],
                    marker="|",
                    color=_INK,
                    markersize=13,
                    markeredgewidth=1.6,
                    zorder=3,
                )
            axes.annotate(
                f"n = {len(values)}",
                xy=(1.0, row),
                xycoords=("axes fraction", "data"),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=9.0,
                color=_INK,
            )
        _rows_axis(axes, [group.label for group in groups])
        axes.set_xlabel("Duration (ms, logarithmic)")
        handles = [
            axes.plot([], [], marker="|", color=_MUTED, linestyle="none", markersize=9)[0],
            axes.plot(
                [],
                [],
                marker="|",
                color=ACCENT,
                linestyle="none",
                markersize=13,
                markeredgewidth=2.6,
            )[0],
            axes.plot(
                [],
                [],
                marker="|",
                color=_INK,
                linestyle="none",
                markersize=11,
                markeredgewidth=1.6,
            )[0],
        ]
        figure.legend(
            handles,
            ["one repetition", "median (p50)", "p95, from 20 repetitions on"],
            loc="upper left",
            ncols=3,
            bbox_to_anchor=(0.0, 1.0),
            handletextpad=0.4,
            columnspacing=1.6,
        )
        figure.tight_layout(rect=(0.0, 0.0, 0.94, 1.0 - 0.34 / figure.get_figheight()))
        return _to_svg(figure, description)
