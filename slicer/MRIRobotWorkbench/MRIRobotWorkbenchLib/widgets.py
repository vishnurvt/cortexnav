"""Small Qt widgets shared by the panel: status icons, the status strip, error boxes,
numeric readouts and tables.

Everything takes its colours from the current Slicer palette, so the panel follows the
light and dark themes. Icons are drawn here, one set at one size and one stroke. Numbers
use the platform's monospaced font, right-aligned, with their unit written out. This
module needs Qt and is imported only inside Slicer.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import qt

import slicer

from . import formatting, styles
from . import view_model as vm

__all__ = [
    "Disclosure",
    "ErrorBox",
    "ReadoutGrid",
    "StatusLabel",
    "StatusStrip",
    "Theme",
    "button_row",
    "current_theme",
    "fill_table",
    "make_note",
    "make_table",
    "mono_font",
    "selected_row_key",
    "set_enabled",
    "set_text",
    "status_pixmap",
]


@dataclass(frozen=True)
class Theme:
    """Colours of the current palette, as ``#rrggbb``: one neutral ramp and three text roles."""

    window: str
    text: str
    secondary: str
    disabled: str
    accent: str
    dark: bool


def current_theme() -> Theme:
    """Read the theme from the application palette."""
    palette = slicer.app.palette()
    window = palette.color(qt.QPalette.Window)
    text = palette.color(qt.QPalette.WindowText)
    disabled = palette.color(qt.QPalette.Disabled, qt.QPalette.WindowText)
    mixed = qt.QColor(
        round(0.7 * text.red() + 0.3 * window.red()),
        round(0.7 * text.green() + 0.3 * window.green()),
        round(0.7 * text.blue() + 0.3 * window.blue()),
    )
    background = window.name()
    return Theme(
        window=background,
        text=text.name(),
        secondary=styles.ensure_contrast(mixed.name(), background, styles.TEXT_CONTRAST),
        disabled=disabled.name(),
        accent=styles.accent(background),
        dark=window.lightness() < 128,
    )


def mono_font() -> Any:
    """The platform's monospaced font, used for every number."""
    return qt.QFontDatabase.systemFont(qt.QFontDatabase.FixedFont)


def status_pixmap(level: str, color: str) -> Any:
    """Draw the icon of a validity level: check, clock, cross, dash or three dots."""
    size = styles.ICON_SIZE_PX
    pixmap = qt.QPixmap(size, size)
    pixmap.fill(qt.QColor(0, 0, 0, 0))
    painter = qt.QPainter(pixmap)
    painter.setRenderHint(qt.QPainter.Antialiasing, True)
    pen = qt.QPen(qt.QColor(color))
    pen.setWidthF(styles.ICON_STROKE_PX)
    pen.setCapStyle(qt.Qt.RoundCap)
    pen.setJoinStyle(qt.Qt.RoundJoin)
    painter.setPen(pen)

    def line(x1: float, y1: float, x2: float, y2: float) -> None:
        painter.drawLine(qt.QPointF(x1, y1), qt.QPointF(x2, y2))

    if level == vm.LEVEL_VALID:
        line(3.5, 8.5, 6.8, 11.6)
        line(6.8, 11.6, 12.5, 4.8)
    elif level == vm.LEVEL_STALE:
        painter.drawEllipse(qt.QPointF(8.0, 8.0), 5.75, 5.75)
        line(8.0, 4.8, 8.0, 8.0)
        line(8.0, 8.0, 10.4, 9.5)
    elif level == vm.LEVEL_FAILED:
        line(4.5, 4.5, 11.5, 11.5)
        line(11.5, 4.5, 4.5, 11.5)
    elif level == vm.LEVEL_WORKING:
        painter.setBrush(qt.QBrush(qt.QColor(color)))
        for x in (3.5, 8.0, 12.5):
            painter.drawEllipse(qt.QPointF(x, 8.0), 0.9, 0.9)
    else:
        line(4.0, 8.0, 12.0, 8.0)
    painter.end()
    return pixmap


def set_text(label: Any, text: str) -> None:
    """Set a label's text only when it differs, so that an unchanged panel is not redrawn."""
    if label.text != text:
        label.setText(text)


def set_enabled(control: Any, permission: vm.Permission, tip: str = "") -> None:
    """Enable or disable a control; a disabled one says why in its tooltip.

    The sentence is also kept in the control's ``reason`` property, because Slicer rewrites
    tooltips as rich text.
    """
    if control.enabled != permission.allowed:
        control.setEnabled(permission.allowed)
    wanted = tip if permission.allowed else permission.reason
    if control.property("reason") != wanted:
        control.setProperty("reason", wanted)
        control.setToolTip(wanted)


def make_note(text: str = "") -> Any:
    """A wrapped label for empty states and explanations."""
    label = qt.QLabel(text)
    label.setWordWrap(True)
    label.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)
    label.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
    return label


def wrapped_height(label: Any) -> int:
    """The height a wrapped label's text needs at the label's present width.

    Qt never answers with less than the label's minimum height, so a height fixed for an
    earlier, longer text would be reported for every later one; it is lifted to ask.
    """
    fixed = label.minimumHeight
    if fixed:
        label.setMinimumHeight(0)
    needed = int(label.heightForWidth(label.width))
    if fixed:
        label.setMinimumHeight(fixed)
    return needed


def fit_wrapped_label(label: Any) -> None:
    """Give a wrapped label exactly the height its text needs, taller or shorter."""
    if label.width <= 0:
        return
    fitted = f"{label.width}|{label.text}"
    if label.property("fitted") == fitted:
        return
    label.setProperty("fitted", fitted)
    needed = wrapped_height(label)
    if needed > 0 and (label.height != needed or label.minimumHeight != needed):
        label.setFixedHeight(needed)


def button_row(*buttons: Any) -> Any:
    """Lay buttons out in one row of equal widths."""
    row = qt.QHBoxLayout()
    row.setSpacing(styles.SPACE_2)
    for button in buttons:
        button.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
        row.addWidget(button, 1)
    return row


class StatusLabel(qt.QWidget):
    """An icon and a word in the colour of a validity level."""

    def __init__(self, title: str = "") -> None:
        super().__init__()
        self._icon = qt.QLabel()
        self._icon.setFixedSize(styles.ICON_SIZE_PX, styles.ICON_SIZE_PX)
        self._title = qt.QLabel(title)
        self._word = qt.QLabel()
        self._word.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)
        text = qt.QVBoxLayout()
        text.setContentsMargins(0, 0, 0, 0)
        text.setSpacing(0)
        if title:
            self._title.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)
            text.addWidget(self._title)
        text.addWidget(self._word)
        row = qt.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(styles.SPACE_2)
        row.addWidget(self._icon, 0, qt.Qt.AlignTop if title else qt.Qt.AlignVCenter)
        row.addLayout(text, 1)
        self._shown: tuple[str, str, str, str] | None = None

    def set_status(self, level: str, word: str, detail: str, theme: Theme) -> None:
        """Show a level with its word; ``detail`` becomes the tooltip."""
        key = (level, word, detail, theme.window)
        if key == self._shown:
            return
        self._shown = key
        icon = styles.status_color(level, theme.window, theme.disabled, styles.ICON_CONTRAST)
        text = styles.status_color(level, theme.window, theme.disabled, styles.TEXT_CONTRAST)
        self._icon.setPixmap(status_pixmap(level, icon))
        self._word.setText(word)
        self._word.setStyleSheet(f"color: {text};")
        self._title.setStyleSheet(f"color: {theme.secondary};")
        self.setToolTip(detail)

    @property
    def word(self) -> str:
        """The word currently shown."""
        return str(self._word.text)


class Disclosure(qt.QWidget):
    """A titled group that opens and closes: only its title takes space while closed."""

    def __init__(self, title: str) -> None:
        super().__init__()
        self._toggle = qt.QToolButton()
        self._toggle.setText(title)
        self._toggle.setCheckable(True)
        self._toggle.setAutoRaise(True)
        self._toggle.setToolButtonStyle(qt.Qt.ToolButtonTextBesideIcon)
        self._toggle.setSizePolicy(qt.QSizePolicy.Preferred, qt.QSizePolicy.Fixed)
        self._content = qt.QWidget()
        self.content_layout = qt.QVBoxLayout(self._content)
        self.content_layout.setContentsMargins(styles.SPACE_4, 0, 0, styles.SPACE_1)
        self.content_layout.setSpacing(styles.SPACE_2)
        layout = qt.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(styles.SPACE_1)
        layout.addWidget(self._toggle, 0, qt.Qt.AlignLeft)
        layout.addWidget(self._content)
        self._toggle.connect("toggled(bool)", self._show)
        self._show(False)

    def _show(self, opened: bool) -> None:
        self._toggle.setArrowType(qt.Qt.DownArrow if opened else qt.Qt.RightArrow)
        self._content.setVisible(opened)

    def set_open(self, opened: bool) -> None:
        """Open or close the group."""
        self._toggle.setChecked(opened)

    def is_open(self) -> bool:
        """Whether the content is shown."""
        return bool(self._toggle.checked)


class ErrorBox(qt.QFrame):
    """What went wrong, how to recover, and the code and trace id in small type."""

    def __init__(self, on_dismiss: Callable[[], None]) -> None:
        super().__init__()
        self._icon = qt.QLabel()
        self._icon.setFixedSize(styles.ICON_SIZE_PX, styles.ICON_SIZE_PX)
        self._message = make_note()
        self._action = make_note()
        self._support = make_note()
        self._dismiss = qt.QPushButton("Dismiss")
        self._dismiss.setToolTip("Hide this message")
        self._dismiss.clicked.connect(lambda *_: on_dismiss())
        text = qt.QVBoxLayout()
        text.setContentsMargins(0, 0, 0, 0)
        text.setSpacing(styles.SPACE_1)
        text.addWidget(self._message)
        text.addWidget(self._action)
        text.addWidget(self._support)
        text.addWidget(self._dismiss, 0, qt.Qt.AlignRight)
        layout = qt.QHBoxLayout(self)
        layout.setContentsMargins(0, styles.SPACE_1, 0, styles.SPACE_2)
        layout.setSpacing(styles.SPACE_2)
        layout.addWidget(self._icon, 0, qt.Qt.AlignTop)
        layout.addLayout(text, 1)
        self.hide()
        self._shown: tuple[Any, str] | None = None

    def show_error(self, error: vm.ErrorView | None, theme: Theme) -> None:
        """Show ``error``, or hide the box when there is none."""
        key = (error, theme.window)
        if key == self._shown:
            return
        self._shown = key
        if error is None:
            self.hide()
            return
        failed = styles.status_color(
            vm.LEVEL_FAILED, theme.window, theme.disabled, styles.ICON_CONTRAST
        )
        self._icon.setPixmap(status_pixmap(vm.LEVEL_FAILED, failed))
        self._message.setText(error.message)
        self._action.setText(error.action)
        self._action.setVisible(bool(error.action))
        self._support.setText(error.support_line.replace(" \u00b7 ", "\n"))
        self._support.setStyleSheet(f"color: {theme.secondary};")
        self.show()

    @property
    def message(self) -> str:
        """The message currently shown; empty while the box is hidden."""
        return "" if self.isHidden() else str(self._message.text)

    @property
    def action(self) -> str:
        """The recovery sentence currently shown."""
        return "" if self.isHidden() else str(self._action.text)

    @property
    def support(self) -> str:
        """The error code and trace id currently shown, on two lines."""
        return "" if self.isHidden() else str(self._support.text)

    def dismiss(self) -> None:
        """Press the box's own Dismiss button."""
        self._dismiss.click()


class ReadoutGrid(qt.QWidget):
    """Named numbers with units: values monospaced and right-aligned, units beside them."""

    def __init__(self, names: Sequence[str], unit: str) -> None:
        super().__init__()
        grid = qt.QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(styles.SPACE_2)
        grid.setVerticalSpacing(0)
        self._values = []
        self._units = []
        for row, name in enumerate(names):
            value = qt.QLabel(formatting.MISSING)
            value.setFont(mono_font())
            value.setAlignment(qt.Qt.AlignRight | qt.Qt.AlignVCenter)
            value.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
            unit_label = qt.QLabel(unit)
            grid.addWidget(qt.QLabel(name), row, 0)
            grid.addWidget(value, row, 1)
            grid.addWidget(unit_label, row, 2)
            self._values.append(value)
            self._units.append(unit_label)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 2)

    def set_values(self, values: Sequence[str] | None) -> None:
        """Show already formatted values; ``None`` shows the missing mark in every row."""
        for index, label in enumerate(self._values):
            set_text(label, formatting.MISSING if values is None else values[index])

    def values(self) -> list[str]:
        """The values currently shown."""
        return [str(label.text) for label in self._values]


def make_table(headers: Sequence[str], numeric_columns: Sequence[int] = ()) -> Any:
    """A read-only table that selects whole rows and stretches its first column."""
    table = qt.QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(list(headers))
    table.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
    table.setSelectionMode(qt.QAbstractItemView.SingleSelection)
    table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
    table.verticalHeader().hide()
    table.setHorizontalScrollBarPolicy(qt.Qt.ScrollBarAsNeeded)
    table.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)
    table.setProperty("numericColumns", list(numeric_columns))
    header = table.horizontalHeader()
    header.setSectionResizeMode(0, qt.QHeaderView.Stretch)
    for column in range(1, len(headers)):
        header.setSectionResizeMode(column, qt.QHeaderView.ResizeToContents)
    header.setMinimumSectionSize(styles.SPACE_6)
    header.setHighlightSections(False)
    return table


def fill_table(
    table: Any,
    rows: Sequence[tuple[str, Sequence[str]]],
    selected_key: str | None = None,
    colors: dict[tuple[int, int], str] | None = None,
) -> None:
    """Fill a table made by :func:`make_table`.

    Each row is a key and its cell texts. The row whose key is ``selected_key`` is
    selected. ``colors`` gives text colours by (row, column). Signals are blocked while
    filling, so a refresh is never taken for a choice of the user.
    """
    numeric = set(table.property("numericColumns") or [])
    blocked = table.blockSignals(True)
    table.setRowCount(len(rows))
    font = mono_font()
    selected = -1
    for row, (key, cells) in enumerate(rows):
        for column, text in enumerate(cells):
            item = qt.QTableWidgetItem(text)
            item.setData(qt.Qt.UserRole, key)
            if column in numeric:
                item.setFont(font)
                item.setTextAlignment(qt.Qt.AlignRight | qt.Qt.AlignVCenter)
            color = None if colors is None else colors.get((row, column))
            if color is not None:
                item.setForeground(qt.QBrush(qt.QColor(color)))
            table.setItem(row, column, item)
        if key == selected_key:
            selected = row
    if selected >= 0:
        table.selectRow(selected)
    else:
        table.clearSelection()
    height = table.horizontalHeader().height + 2 * table.frameWidth
    for row in range(len(rows)):
        height += table.rowHeight(row)
    table.setFixedHeight(min(max(height, 0), 220))
    table.blockSignals(blocked)


def selected_row_key(table: Any) -> str | None:
    """The key of the selected row of a table filled by :func:`fill_table`."""
    items = table.selectedItems()
    return None if not items else str(items[0].data(qt.Qt.UserRole))


class StatusStrip(qt.QFrame):
    """The compact strip at the top of the panel: four statuses, the connection and the
    running job. It is always visible."""

    def __init__(self, on_reconnect: Callable[[], None], on_cancel: Callable[[str], None]) -> None:
        super().__init__()
        self.setObjectName("CortexNavStatusStrip")
        self.cells = {
            key: StatusLabel(title)
            for key, title in (
                ("registration", "Registration"),
                ("tracking", "Tracking"),
                ("robot", "Robot"),
                ("plan", "Plan"),
            )
        }
        grid = qt.QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(styles.SPACE_3)
        grid.setVerticalSpacing(styles.SPACE_2)
        for index, cell in enumerate(self.cells.values()):
            grid.addWidget(cell, index // 2, index % 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        self.notice_icon = qt.QLabel()
        self.notice_icon.setFixedSize(styles.ICON_SIZE_PX, styles.ICON_SIZE_PX)
        self.notice_text = make_note()
        self.notice = qt.QWidget()
        notice_row = qt.QHBoxLayout(self.notice)
        notice_row.setContentsMargins(0, 0, 0, 0)
        notice_row.setSpacing(styles.SPACE_2)
        notice_row.addWidget(self.notice_icon, 0, qt.Qt.AlignTop)
        notice_row.addWidget(self.notice_text, 1)
        self.notice.hide()

        self.connection = StatusLabel()
        self.reconnect = qt.QPushButton("Reconnect")
        self.reconnect.setToolTip("Try to reach the service again now")
        self.reconnect.clicked.connect(lambda *_: on_reconnect())
        connection_row = qt.QHBoxLayout()
        connection_row.setSpacing(styles.SPACE_2)
        connection_row.addWidget(self.connection, 1)
        connection_row.addWidget(self.reconnect, 0)

        self.job_label = qt.QLabel()
        self.job_label.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)
        self.job_progress = qt.QProgressBar()
        self.job_progress.setRange(0, 100)
        self.job_progress.setTextVisible(False)
        self.job_progress.setFixedHeight(styles.SPACE_2)
        self.job_cancel = qt.QPushButton("Cancel")
        self.job_cancel.clicked.connect(lambda *_: on_cancel(self._job_id))
        self._job_id = ""
        self.job_row = qt.QWidget()
        job_layout = qt.QHBoxLayout(self.job_row)
        job_layout.setContentsMargins(0, 0, 0, 0)
        job_layout.setSpacing(styles.SPACE_2)
        job_layout.addWidget(self.job_label, 2)
        job_layout.addWidget(self.job_progress, 2)
        job_layout.addWidget(self.job_cancel, 0)
        self.job_row.hide()

        layout = qt.QVBoxLayout(self)
        layout.setContentsMargins(styles.SPACE_2, styles.SPACE_2, styles.SPACE_2, styles.SPACE_2)
        layout.setSpacing(styles.SPACE_2)
        layout.addLayout(grid)
        layout.addWidget(self.notice)
        layout.addLayout(connection_row)
        layout.addWidget(self.job_row)

    def _show_notice(self, notice: vm.Status | None, theme: Theme) -> None:
        if notice is None:
            self.notice.hide()
            return
        text = f"{notice.headline}. {notice.detail}"
        if self.notice_text.text != text or self.notice.isHidden():
            color = styles.status_color(
                notice.level, theme.window, theme.disabled, styles.ICON_CONTRAST
            )
            self.notice_icon.setPixmap(status_pixmap(notice.level, color))
            set_text(self.notice_text, text)
            self.notice.show()
        # A wrapped label guesses its height; it gets what its text needs at its width.
        fit_wrapped_label(self.notice_text)

    def show_state(
        self,
        statuses: Sequence[vm.Status],
        connection: vm.ConnectionView,
        job: vm.JobRow | None,
        cancel: vm.Permission,
        theme: Theme,
        notice: vm.Status | None = None,
    ) -> None:
        """Show the four statuses, the connection and the newest running job.

        ``notice`` is a result that is no longer valid; its reason is written out.
        """
        self._show_notice(notice, theme)
        for status in statuses:
            self.cells[status.key].set_status(status.level, status.word, status.detail, theme)
        text = f"Service {connection.word}"
        if connection.live_updates:
            text += f" \u00b7 {connection.live_updates.lower()}"
        detail = (
            connection.detail
            if not connection.action
            else (f"{connection.detail} {connection.action}")
        )
        self.connection.set_status(connection.level, text, detail, theme)
        self.reconnect.setVisible(connection.can_reconnect)
        if job is None:
            self.job_row.hide()
            return
        self._job_id = job.job_id
        set_text(self.job_label, f"{job.kind}: {job.message or job.word}")
        self.job_label.setToolTip(job.message)
        self.job_progress.setValue(round(job.progress * 100))
        set_enabled(self.job_cancel, cancel, "Ask the service to cancel this job")
        self.job_row.show()
