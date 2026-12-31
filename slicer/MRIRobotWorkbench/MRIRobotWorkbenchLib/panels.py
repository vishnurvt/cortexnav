"""The sections of the module panel: Project, Import, Register, Track, Plan, Execute and
Results.

Each section is a collapsible button with native controls. A section never asks the
service anything itself: it shows what the view-model derives from the last documents and
hands every click to the controller. Whether a control may be used, and the sentence that
says why not, come from :func:`view_model.controls`; whether the installed service offers
a feature comes from :func:`view_model.availability`. Lengths are shown in millimetres.
This module needs Qt and is imported only inside Slicer.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import ctk
import qt

from . import formatting, scene, styles
from . import view_model as vm
from .units import mm_to_m
from .widgets import (
    Disclosure,
    ErrorBox,
    ReadoutGrid,
    StatusLabel,
    Theme,
    button_row,
    fill_table,
    make_note,
    make_table,
    mono_font,
    selected_row_key,
    set_enabled,
    set_text,
)

__all__ = [
    "ExecuteSection",
    "ImportSection",
    "PanelView",
    "PlanSection",
    "ProjectSection",
    "RegisterSection",
    "ResultsSection",
    "Section",
    "TrackSection",
]

ROBOT_LABEL = "Kinematic simulation (mock hardware)"
ENTER_COORDINATES = "Enter coordinates"


@dataclass(frozen=True)
class PanelView:
    """What a refresh of the panel is drawn from."""

    state: vm.AppState
    permissions: dict[str, vm.Permission]
    theme: Theme
    now_ns: int


def _connect(widget: Any, signal: str, handler: Callable[..., None]) -> None:
    widget.connect(signal, handler)


def _button(text: str, handler: Callable[[], None]) -> Any:
    button = qt.QPushButton(text)
    _connect(button, "clicked()", handler)
    return button


def _set_items(combo: Any, items: Sequence[tuple[str, str]]) -> None:
    """Fill a combo box with (text, key) items, keeping the current choice when it remains."""
    current = [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count)]
    if current == [(text, key) for text, key in items]:
        return
    chosen = combo.itemData(combo.currentIndex) if combo.count else None
    blocked = combo.blockSignals(True)
    combo.clear()
    for text, key in items:
        combo.addItem(text, key)
    for index, (_text, key) in enumerate(items):
        if key == chosen:
            combo.setCurrentIndex(index)
    combo.blockSignals(blocked)


def _combo_key(combo: Any) -> str:
    return "" if combo.count == 0 else str(combo.itemData(combo.currentIndex) or "")


def _group(title: str) -> tuple[Any, Any]:
    """A closed group for detail on demand, and the layout of its content."""
    box = Disclosure(title)
    return box, box.content_layout


def _axis_spin(axis: str, tip: str, limit: float, decimals: int, suffix: str = "") -> Any:
    """A spin box for one component of a vector, named by its axis."""
    spin = qt.QDoubleSpinBox()
    spin.setRange(-limit, limit)
    spin.setDecimals(decimals)
    spin.setSuffix(suffix)
    spin.setPrefix(f"{axis} ")
    spin.setFont(mono_font())
    spin.setAlignment(qt.Qt.AlignRight)
    spin.setToolTip(tip)
    spin.setKeyboardTracking(False)
    spin.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
    return spin


def _set_silently(spin: Any, value: float) -> None:
    """Show a value in a spin box without taking it for a choice of the user."""
    if abs(float(spin.value) - value) > 0.5 * 10.0 ** -int(spin.decimals):
        blocked = spin.blockSignals(True)
        spin.setValue(value)
        spin.blockSignals(blocked)


def _mono_text() -> Any:
    label = make_note()
    label.setFont(mono_font())
    label.setWordWrap(False)
    return label


class Section:
    """A collapsible section of the panel with its error boxes at the top."""

    title = ""
    error_keys: tuple[str, ...] = ()

    def __init__(self, controller: Any, adapter: Any) -> None:
        self.controller = controller
        self.adapter = adapter
        self.button = ctk.ctkCollapsibleButton()
        self.button.text = self.title
        self.button.collapsedHeight = 0
        self.layout = qt.QVBoxLayout(self.button)
        self.layout.setContentsMargins(
            styles.SPACE_2, styles.SPACE_2, styles.SPACE_2, styles.SPACE_3
        )
        self.layout.setSpacing(styles.SPACE_2)
        self.errors = {key: ErrorBox(lambda key=key: self._dismiss(key)) for key in self.error_keys}
        for box in self.errors.values():
            self.layout.addWidget(box)
        self.note = make_note()
        self.layout.addWidget(self.note)
        self.build()
        self._wrapped = [label for label in self.button.findChildren("QLabel") if label.wordWrap]

    def _dismiss(self, key: str) -> None:
        self.controller.state.clear_error(key)
        self.controller.changed()

    def build(self) -> None:
        """Create the section's widgets."""
        raise NotImplementedError

    def update(self, view: PanelView) -> None:
        """Show the current state in the section's widgets."""
        raise NotImplementedError

    def refresh(self, view: PanelView) -> None:
        """Redraw the section from ``view``."""
        for key, box in self.errors.items():
            box.show_error(view.state.errors.get(key), view.theme)
        self.update(view)
        self._fit_wrapped_labels()

    def _fit_wrapped_labels(self) -> None:
        """Give every wrapped label exactly the height its text needs at its width.

        A wrapped label reports a size for a width it guesses, so a column of them ends up
        with uneven gaps; fixing the height to the real need keeps the spacing even.
        """
        if self.button.collapsed:
            return
        for label in self._wrapped:
            if label.isVisible() and label.width > 0:
                needed = label.heightForWidth(label.width)
                if needed > 0 and label.height != needed:
                    label.setFixedHeight(needed)

    def show_note(self, text: str) -> None:
        """Show the section's explanatory sentence, or hide it when there is none."""
        set_text(self.note, text)
        self.note.setVisible(bool(text))


# --------------------------------------------------------------------------------------
# Project
# --------------------------------------------------------------------------------------


class ProjectSection(Section):
    """Connection and dependencies, and the project: create, open, save, files, findings."""

    title = "Project"
    error_keys = ("project", "open")

    def build(self) -> None:
        self.address = qt.QLineEdit(self.controller.state.base_url)
        self.address.setToolTip("Address of the CortexNav service on this machine")
        self.connect_button = _button("Connect", self._connect_clicked)
        address_row = qt.QHBoxLayout()
        address_row.addWidget(self.address, 1)
        address_row.addWidget(self.connect_button, 0)
        form = qt.QFormLayout()
        form.setRowWrapPolicy(qt.QFormLayout.WrapLongRows)
        form.addRow("Address", address_row)
        self.layout.insertLayout(len(self.errors), form)

        self.dependencies = [StatusLabel() for _ in range(4)]
        self.dependency_names = [qt.QLabel() for _ in range(4)]
        grid = qt.QGridLayout()
        grid.setHorizontalSpacing(styles.SPACE_3)
        grid.setVerticalSpacing(styles.SPACE_1)
        for row in range(4):
            grid.addWidget(self.dependency_names[row], row, 0)
            grid.addWidget(self.dependencies[row], row, 1)
        grid.setColumnStretch(1, 1)
        self.layout.insertLayout(len(self.errors) + 1, grid)

        self.name = qt.QLineEdit()
        self.name.setPlaceholderText("Name of the new project")
        self.create = _button("Create project", self._create_clicked)
        self.layout.addWidget(self.name)
        self.layout.addWidget(self.create)

        self.known = qt.QComboBox()
        self.known.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.open = _button("Open project", self._open_clicked)
        self.layout.addWidget(self.known)
        self.layout.addWidget(self.open)

        box, layout = _group("Open a project directory")
        self.directory = qt.QLineEdit()
        self.directory.setPlaceholderText("Directory under a data root of the service")
        self.open_directory = _button("Open directory", self._open_directory_clicked)
        layout.addWidget(self.directory)
        layout.addWidget(self.open_directory)
        self.layout.addWidget(box)

        self.details = qt.QWidget()
        details = qt.QVBoxLayout(self.details)
        details.setContentsMargins(0, 0, 0, 0)
        details.setSpacing(styles.SPACE_2)
        self.facts = qt.QFormLayout()
        self.facts.setRowWrapPolicy(qt.QFormLayout.WrapLongRows)
        self.fact_labels = {}
        for key in ("Name", "Identifier", "Directory", "Files", "Saved", "Contents"):
            if key in ("Directory", "Files"):
                # A path does not wrap; a read-only field scrolls and can be copied whole.
                self.fact_labels[key] = qt.QLineEdit()
                self.fact_labels[key].setReadOnly(True)
            else:
                self.fact_labels[key] = make_note()
            self.facts.addRow(key, self.fact_labels[key])
        details.addLayout(self.facts)
        self.integrity = StatusLabel()
        self.integrity_detail = make_note()
        details.addWidget(self.integrity)
        details.addWidget(self.integrity_detail)
        self.save = _button("Save checkpoint", self.controller.save_project)
        self.check = _button("Check files", self.controller.check_integrity)
        details.addLayout(button_row(self.save, self.check))
        self.findings = make_table(("File", "Problem", "Affects"))
        details.addWidget(self.findings)
        self.invalid = make_note()
        details.addWidget(self.invalid)
        self.layout.addWidget(self.details)
        self._shown: Any = None

    def _connect_clicked(self) -> None:
        self.controller.connect(self.address.text)

    def _create_clicked(self) -> None:
        self.controller.create_project(self.name.text)

    def _open_clicked(self) -> None:
        if _combo_key(self.known):
            self.controller.open_project(_combo_key(self.known))

    def _open_directory_clicked(self) -> None:
        self.controller.open_project_directory(self.directory.text)

    def update(self, view: PanelView) -> None:
        state, allowed = view.state, view.permissions
        rows = vm.dependency_rows(state, view.now_ns)
        for index in range(4):
            visible = index < len(rows)
            self.dependency_names[index].setVisible(visible)
            self.dependencies[index].setVisible(visible)
            if visible:
                row = rows[index]
                set_text(self.dependency_names[index], row.name)
                self.dependencies[index].set_status(row.level, row.word, row.detail, view.theme)
        named = bool(self.name.text.strip())
        create = allowed["create_project"]
        if create.allowed and not named:
            create = vm.Permission(False, "Enter a name for the project first.")
        set_enabled(self.create, create, "Create an empty project and open it")
        _set_items(
            self.known,
            [
                (f"{item.get('name')} ({item.get('id')})", str(item.get("id")))
                for item in state.projects
            ],
        )
        opening = allowed["open_project"]
        if opening.allowed and not state.projects:
            opening = vm.Permission(False, "The service knows no project yet. Create one.")
        set_enabled(self.open, opening, "Open the chosen project")
        self.known.setVisible(bool(state.projects))
        self.open.setVisible(bool(state.projects))
        set_enabled(self.open_directory, allowed["open_project"], "Open this project directory")
        project = vm.project_view(state)
        self.details.setVisible(project is not None)
        if not state.connected:
            # What happened and how to recover, in the words of the failed request.
            connection = vm.connection_view(state, view.now_ns)
            self.show_note(f"{connection.detail} {connection.action}".strip())
        elif project is None:
            self.show_note(
                "No project is open. Create a project, or open one the service already knows."
            )
        else:
            self.show_note("")
        if project is None:
            return
        counts = ", ".join(f"{count} {label.lower()}" for label, count in project.counts if count)
        facts = {
            "Name": project.name,
            "Identifier": project.project_id,
            "Directory": project.directory,
            "Files": project.artifact_directory,
            "Saved": f"{project.saved}, generation {project.generation}",
            "Contents": counts or "Nothing stored yet",
        }
        for key, text in facts.items():
            if self.fact_labels[key].text != text:
                self.fact_labels[key].setText(text)
                self.fact_labels[key].setToolTip(text)
                if key in ("Directory", "Files"):
                    self.fact_labels[key].setCursorPosition(0)
        self.integrity.set_status(
            project.integrity_level,
            f"Project files: {project.integrity_word}",
            project.integrity_detail,
            view.theme,
        )
        set_text(self.integrity_detail, project.integrity_detail)
        set_enabled(self.save, allowed["save_project"], "Write the project to disk now")
        set_enabled(self.check, allowed["check_integrity"], "Compare every file with its hash")
        findings = vm.integrity_rows(state)
        shown = (findings, project.invalid)
        if shown != self._shown:
            self._shown = shown
            fill_table(
                self.findings,
                [
                    (row.artifact_id, (row.artifact_id, row.problem, ", ".join(row.dependants)))
                    for row in findings
                ],
            )
            self.findings.setVisible(bool(findings))
            lines = [f"{key}: {reason}" for key, reason in project.invalid]
            set_text(self.invalid, "No longer valid:\n" + "\n".join(lines) if lines else "")
            self.invalid.setVisible(bool(lines))


# --------------------------------------------------------------------------------------
# Import
# --------------------------------------------------------------------------------------


class ImportSection(Section):
    """Import an image through the service and show the project's volumes in the views."""

    title = "Import"
    error_keys = ("import",)

    def build(self) -> None:
        self.path = qt.QLineEdit()
        self.path.setPlaceholderText("NIfTI file or DICOM series folder")
        self.choose_file = _button("Choose file", self._choose_file)
        self.choose_folder = _button("Choose folder", self._choose_folder)
        self.role = qt.QComboBox()
        self.role.addItem("Reference image", "fixed")
        self.role.addItem("Moving image", "moving")
        self.list_series = _button("List DICOM series", self._list_series)
        self.import_button = _button("Import image", self._import)
        self.layout.addWidget(self.path)
        self.layout.addLayout(button_row(self.choose_file, self.choose_folder))
        self.layout.addWidget(self.role)
        self.series = make_table(("Series", "Size", "Readable"))
        self.series.hide()
        self.layout.addWidget(self.series)
        self.series_detail = make_note()
        self.layout.addWidget(self.series_detail)
        self.layout.addLayout(button_row(self.list_series, self.import_button))
        self.outcome = StatusLabel()
        self.outcome_detail = make_note()
        self.layout.addWidget(self.outcome)
        self.layout.addWidget(self.outcome_detail)
        box, layout = _group("Import options")
        self.affine = qt.QComboBox()
        self.unit = qt.QComboBox()
        options = qt.QFormLayout()
        options.setRowWrapPolicy(qt.QFormLayout.WrapLongRows)
        options.addRow("NIfTI affine", self.affine)
        options.addRow("Unit when undeclared", self.unit)
        layout.addLayout(options)
        self.layout.addWidget(box)

        self.volumes = make_table(("Image", "Origin", "Shown"))
        _connect(self.volumes, "itemSelectionChanged()", self._volume_selected)
        self.layout.addWidget(self.volumes)
        self.volume_detail = make_note()
        self.layout.addWidget(self.volume_detail)
        self.show_button = _button("Show in views", self._show)
        self.mark_button = _button("Mark points here", self._mark)
        self.layout.addLayout(button_row(self.show_button, self.mark_button))
        self._rows: Any = None
        self._series_rows: Any = None
        self._selected: str | None = None

    def _choose_file(self) -> None:
        chosen = qt.QFileDialog.getOpenFileName(
            self.button, "Choose a NIfTI file", self.path.text, "NIfTI (*.nii *.nii.gz)"
        )
        if chosen:
            self.path.setText(chosen)

    def _choose_folder(self) -> None:
        chosen = qt.QFileDialog.getExistingDirectory(
            self.button, "Choose a DICOM series folder", self.path.text
        )
        if chosen:
            self.path.setText(chosen)

    def _list_series(self) -> None:
        self.controller.list_series(self.path.text)

    def _import(self) -> None:
        self.controller.import_volume(
            self.path.text,
            _combo_key(self.role),
            series_key=selected_row_key(self.series) if self.series.visible else None,
            affine_selection=_combo_key(self.affine),
            unit_override=_combo_key(self.unit),
        )

    def _update_outcome(self, view: PanelView) -> None:
        """Say how the newest import goes, or why it failed."""
        running = view.state.active_jobs("volume_import")
        failure = vm.failed_attempt(view.state, "volume_import", "volumes")
        if running:
            message = str(running[0].get("progress_message") or "The import job is running.")
            self.outcome.set_status(vm.LEVEL_WORKING, "Importing the image", message, view.theme)
            set_text(self.outcome_detail, message)
        elif failure:
            self.outcome.set_status(vm.LEVEL_FAILED, "Import failed", failure, view.theme)
            set_text(self.outcome_detail, failure)
        for widget in (self.outcome, self.outcome_detail):
            widget.setVisible(bool(running or failure))

    def _volume_selected(self) -> None:
        self._selected = selected_row_key(self.volumes)
        self.controller.changed()

    def _show(self) -> None:
        if self._selected:
            self.controller.show_volume(self._selected)

    def _mark(self) -> None:
        if self._selected:
            self.controller.set_active_volume(self._selected)

    def update(self, view: PanelView) -> None:
        state, allowed = view.state, view.permissions
        offered = vm.availability(state, "volume_import")
        rows = vm.volume_rows(state)
        if state.project is None:
            self.show_note("Open or create a project first. Images are imported into a project.")
        elif offered.offered is False:
            self.show_note(offered.statement)
        elif not rows:
            roots = ", ".join((state.capabilities or {}).get("data_roots", []))
            where = f" The service reads from: {roots}." if roots else ""
            self.show_note(
                "This project has no image yet. Enter the path of a NIfTI file or a DICOM "
                f"series folder and choose Import image.{where}"
            )
        else:
            self.show_note("")
        imaging = (state.capabilities or {}).get("imaging") or {}
        _set_items(
            self.affine,
            [
                ("Decide automatically", ""),
                *[(v, v) for v in imaging.get("affine_selections", []) if v != "automatic"],
            ],
        )
        _set_items(self.unit, [("None", ""), *[(v, v) for v in imaging.get("unit_overrides", [])]])
        importing = allowed["import_volume"]
        if importing.allowed and not self.path.text.strip():
            importing = vm.Permission(False, "Enter the path of the image first.")
        set_enabled(self.import_button, importing, "Import this image into the project")
        listing = allowed["import_volume"]
        series_offered = vm.availability(state, "dicom_series")
        if listing.allowed and series_offered.offered is False:
            listing = vm.Permission(False, series_offered.statement)
        set_enabled(self.list_series, listing, "List the DICOM series under the folder")
        series = vm.series_rows(state)
        listed = (series, state.series is not None)
        if listed != self._series_rows:
            self._series_rows = listed
            fill_table(
                self.series,
                [
                    (row.series_key, (row.description, row.size, "yes" if row.supported else "no"))
                    for row in series
                ],
            )
            self.series.setVisible(bool(series))
            reasons = [f"{row.description}: {row.reason}" for row in series if row.reason]
            text = "\n".join(reasons)
            if state.series is not None and not series:
                text = "No DICOM series was found under this folder."
            set_text(self.series_detail, text)
        self.series_detail.setVisible(bool(self.series_detail.text) and state.series is not None)
        self._update_outcome(view)
        known = {row.volume_id for row in rows}
        if self._selected not in known:
            self._selected = next((row.volume_id for row in rows if row.active), None)
        shown = (rows, self._selected)
        if shown != self._rows:
            self._rows = shown
            fill_table(
                self.volumes,
                [
                    (
                        row.volume_id,
                        (
                            row.label,
                            row.origin,
                            ("marking" if row.active else "yes") if row.shown else "no",
                        ),
                    )
                    for row in rows
                ],
                self._selected,
            )
        self.volumes.setVisible(bool(rows))
        chosen = next((row for row in rows if row.volume_id == self._selected), None)
        self.volume_detail.setVisible(chosen is not None)
        if chosen is not None:
            set_text(
                self.volume_detail,
                f"{chosen.role}, {chosen.origin.lower()}. Frame {chosen.frame}. "
                f"{chosen.shape} voxels, spacing {chosen.spacing_mm} mm.",
            )
        showing = allowed["show_volume"]
        if showing.allowed and chosen is None:
            showing = vm.Permission(False, "Select an image in the table first.")
        elif showing.allowed and chosen is not None and not chosen.available:
            showing = vm.Permission(False, "The voxel file of this image is missing or damaged.")
        elif showing.allowed and f"volume:{self._selected}" in state.busy:
            showing = vm.Permission(False, "The image is being loaded.")
        set_enabled(self.show_button, showing, "Load the image and show it in the slice views")
        marking = showing
        if chosen is not None and not chosen.shown:
            marking = vm.Permission(False, "Show the image in the views first.")
        set_enabled(self.mark_button, marking, "Mark new points in this image")
        for widget in (self.show_button, self.mark_button):
            widget.setVisible(bool(rows))


# --------------------------------------------------------------------------------------
# Register
# --------------------------------------------------------------------------------------

_TARGET_ROLES = (("Navigation target", "navigation"), ("Evaluation target", "evaluation"))
_FIDUCIAL_USES = (
    ("Used in the fit", vm.USE_FIT),
    ("Evaluation only", vm.USE_EVALUATION),
    ("Excluded", vm.USE_EXCLUDED),
)
_USE_WORDS = {vm.USE_FIT: "fit", vm.USE_EVALUATION: "evaluation", vm.USE_EXCLUDED: "excluded"}


class RegisterSection(Section):
    """Targets and fiducials, fiducial registration and image registration."""

    title = "Register"
    error_keys = ("points", "register")

    def build(self) -> None:
        self.place_target = _button("Place target", lambda: self._place(scene.LIST_TARGETS))
        self.place_evaluation = _button(
            "Place evaluation target", lambda: self._place(scene.LIST_EVALUATION_TARGETS)
        )
        self.layout.addWidget(self.place_target)
        self.layout.addWidget(self.place_evaluation)

        self.landmark = qt.QComboBox()
        self.landmark.setToolTip("The phantom landmark the next fiducial corresponds to")
        _connect(self.landmark, "currentIndexChanged(int)", lambda _i: self.controller.changed())
        self.coordinates = qt.QWidget()
        coordinates = qt.QHBoxLayout(self.coordinates)
        coordinates.setContentsMargins(0, 0, 0, 0)
        coordinates.setSpacing(styles.SPACE_1)
        self.phantom_xyz = []
        for axis in "xyz":
            tip = f"Phantom {axis} coordinate of the landmark, in the phantom frame"
            spin = _axis_spin(axis, tip, 1000.0, 2, " mm")
            coordinates.addWidget(spin, 1)
            self.phantom_xyz.append(spin)
        self.refine = qt.QCheckBox("Refine click to marker centre")
        self.refine.setChecked(True)
        self.refine.setToolTip("Let the service move the click to the centre of the marker")
        self.place_fiducial = _button("Place fiducial", lambda: self._place(scene.LIST_FIDUCIALS))
        self.layout.addWidget(self.landmark)
        self.layout.addWidget(self.coordinates)
        self.layout.addWidget(self.refine)
        self.layout.addWidget(self.place_fiducial)

        self.targets = make_table(("Target", "R mm", "A mm", "S mm"), (1, 2, 3))
        self.fiducials = make_table(("Fiducial", "Use", "Residual mm"), (2,))
        _connect(self.targets, "itemSelectionChanged()", self._target_selected)
        _connect(self.fiducials, "itemSelectionChanged()", self._fiducial_selected)
        self.layout.addWidget(self.targets)
        self.layout.addWidget(self.fiducials)

        self.detail = qt.QWidget()
        detail = qt.QVBoxLayout(self.detail)
        detail.setContentsMargins(0, 0, 0, 0)
        detail.setSpacing(styles.SPACE_2)
        self.detail_title = make_note()
        self.label_edit = qt.QLineEdit()
        self.label_edit.setToolTip("Label of the selected point")
        _connect(self.label_edit, "editingFinished()", self._rename)
        self.use = qt.QComboBox()
        _connect(self.use, "activated(int)", self._use_chosen)
        form = qt.QFormLayout()
        form.setRowWrapPolicy(qt.QFormLayout.WrapLongRows)
        form.addRow("Label", self.label_edit)
        form.addRow("Use", self.use)
        self.image_title = make_note()
        self.image_readout = ReadoutGrid(("R", "A", "S"), "mm")
        self.voxel_title = make_note()
        self.voxel_readout = ReadoutGrid(("i", "j", "k"), "")
        self.phantom_title = make_note("Phantom position, frame phantom")
        self.phantom_readout = ReadoutGrid(("x", "y", "z"), "mm")
        self.delete = _button("Delete point", self._delete)
        detail.addWidget(self.detail_title)
        detail.addLayout(form)
        for widget in (
            self.image_title,
            self.image_readout,
            self.voxel_title,
            self.voxel_readout,
            self.phantom_title,
            self.phantom_readout,
            self.delete,
        ):
            detail.addWidget(widget)
        self.layout.addWidget(self.detail)

        self.legend = qt.QGridLayout()
        self.legend.setHorizontalSpacing(styles.SPACE_2)
        self.legend.setVerticalSpacing(styles.SPACE_1)
        self.legend_swatches = []
        for row, (text, color) in enumerate(styles.LEGEND):
            swatch = qt.QLabel()
            swatch.setFixedSize(styles.SPACE_3, styles.SPACE_3)
            self.legend_swatches.append((swatch, color))
            self.legend.addWidget(swatch, row, 0)
            self.legend.addWidget(make_note(text), row, 1)
        self.legend.setColumnStretch(1, 1)
        box, layout = _group("Colours in the views")
        layout.addLayout(self.legend)
        self.layout.addWidget(box)

        self.method = qt.QComboBox()
        self.method.setToolTip("How the fiducial pairs are fitted")
        self.register_points = _button("Register fiducials", self._register_points)
        self.registration = StatusLabel()
        self.registration_facts = make_note()
        self.matrix_box, matrix_layout = _group("Transform matrix")
        self.matrix = _mono_text()
        matrix_layout.addWidget(self.matrix)
        self.layout.addWidget(self.method)
        self.layout.addWidget(self.register_points)
        self.layout.addWidget(self.registration)
        self.layout.addWidget(self.registration_facts)
        self.layout.addWidget(self.matrix_box)

        self.moving = qt.QComboBox()
        self.moving.setToolTip("The moving image to align with the reference image")
        self.register_images = _button("Register images", self._register_images)
        self.image_registration = StatusLabel()
        self.image_facts = make_note()
        self.blend = qt.QSlider(qt.Qt.Horizontal)
        self.blend.setRange(0, 100)
        self.blend.setValue(50)
        self.blend.setToolTip("How much of the moving image shows over the reference image")
        _connect(self.blend, "valueChanged(int)", lambda value: self.adapter.set_blend(value / 100))
        self.blend_row = qt.QWidget()
        blend = qt.QFormLayout(self.blend_row)
        blend.setContentsMargins(0, 0, 0, 0)
        blend.addRow("Overlay", self.blend)
        for widget in (
            self.moving,
            self.register_images,
            self.image_registration,
            self.image_facts,
            self.blend_row,
        ):
            self.layout.addWidget(widget)
        self._target_rows: Any = None
        self._fiducial_rows: Any = None
        self._detail_key: Any = None
        self._theme: str = ""

    # -------------------------------------------------------------- actions

    def _place(self, list_name: str) -> None:
        if self.adapter.placing():
            self.adapter.stop_placing()
        else:
            self.adapter.start_placing(list_name)
        self.controller.changed()

    def new_fiducial_arguments(self) -> dict[str, Any]:
        """How the next placed fiducial names its phantom landmark, from the controls."""
        chosen = _combo_key(self.landmark)
        arguments: dict[str, Any] = {"refine": bool(self.refine.checked and self.refine.enabled)}
        if chosen and chosen != ENTER_COORDINATES:
            arguments["phantom_fiducial_id"] = chosen
        else:
            arguments["phantom_position_m"] = tuple(
                mm_to_m(spin.value) for spin in self.phantom_xyz
            )
        return arguments

    def _target_selected(self) -> None:
        key = selected_row_key(self.targets)
        if key is not None:
            self.controller.select_target(key)
            self._jump()

    def _fiducial_selected(self) -> None:
        key = selected_row_key(self.fiducials)
        if key is not None:
            self.controller.select_fiducial(key)
            self._jump()

    def _jump(self) -> None:
        state = self.controller.state
        target = state.target(state.selected_target_id or "")
        pair = state.fiducial(state.selected_fiducial_id or "")
        if target is not None:
            self.adapter.jump_to(target["frame"], target["position_m"])
        elif pair is not None:
            self.adapter.jump_to(pair["image_point"]["frame"], pair["image_point"]["position_m"])

    def _rename(self) -> None:
        state = self.controller.state
        if state.selected_target_id:
            self.controller.rename_target(state.selected_target_id, self.label_edit.text)
        elif state.selected_fiducial_id:
            self.controller.rename_fiducial(state.selected_fiducial_id, self.label_edit.text)

    def _use_chosen(self, _index: int) -> None:
        state = self.controller.state
        if state.selected_target_id:
            self.controller.set_target_role(state.selected_target_id, _combo_key(self.use))
        elif state.selected_fiducial_id:
            self.controller.set_fiducial_use(state.selected_fiducial_id, _combo_key(self.use))

    def _delete(self) -> None:
        state = self.controller.state
        if state.selected_target_id:
            self.controller.delete_target(state.selected_target_id)
        elif state.selected_fiducial_id:
            self.controller.delete_fiducial(state.selected_fiducial_id)

    def _register_points(self) -> None:
        self.controller.register_points(_combo_key(self.method) or None)

    def _register_images(self) -> None:
        if _combo_key(self.moving):
            self.controller.register_images(_combo_key(self.moving))

    # -------------------------------------------------------------- drawing

    def update(self, view: PanelView) -> None:
        state, allowed = view.state, view.permissions
        targets, fiducials = vm.target_rows(state), vm.fiducial_rows(state)
        placing = self.adapter.placing()
        if state.project is None:
            self.show_note("Open or create a project first.")
        elif not allowed["place_target"].allowed:
            self.show_note(allowed["place_target"].reason)
        elif placing:
            self.show_note("Click in a slice view to place the point.")
        elif not targets and not fiducials:
            self.show_note(
                "No points yet. Place a target where the pointer should aim. For each "
                "fiducial, choose its phantom landmark, then place it on the marker in the image."
            )
        else:
            self.show_note("")
        self._update_placement(view)
        self._update_tables(view, targets, fiducials)
        self._update_detail(view)
        self._update_registration(view)
        self._update_image_registration(view)
        if view.theme.window != self._theme:
            self._theme = view.theme.window
            for swatch, color in self.legend_swatches:
                swatch.setStyleSheet(f"background-color: {color}; border-radius: 2px;")

    def _update_placement(self, view: PanelView) -> None:
        state, allowed = view.state, view.permissions
        tip = "Then click in a slice view"
        set_enabled(self.place_target, allowed["place_target"], tip)
        set_enabled(self.place_evaluation, allowed["place_target"], tip)
        choices = [
            (f"{choice.label} ({choice.fiducial_id})", choice.fiducial_id)
            for choice in vm.design_choices(state)
            if not choice.used
        ]
        _set_items(self.landmark, [*choices, (ENTER_COORDINATES, ENTER_COORDINATES)])
        self.coordinates.setVisible(_combo_key(self.landmark) == ENTER_COORDINATES)
        refine = vm.availability(state, "fiducial_localize")
        set_enabled(
            self.refine,
            vm.Permission(refine.offered is not False, refine.statement),
            "Let the service move the click to the centre of the marker",
        )
        set_enabled(self.place_fiducial, allowed["place_fiducial"], tip)

    def _update_tables(
        self,
        view: PanelView,
        targets: Sequence[vm.TargetRow],
        fiducials: Sequence[vm.FiducialRow],
    ) -> None:
        state = view.state
        shown = (tuple(targets), state.selected_target_id, view.theme.window)
        if shown != self._target_rows:
            self._target_rows = shown
            purple = styles.ensure_contrast(
                styles.COLOR_EVALUATION, view.theme.window, styles.TEXT_CONTRAST
            )
            colors = {
                (row, 0): purple for row, item in enumerate(targets) if item.role == "evaluation"
            }
            fill_table(
                self.targets,
                [
                    (row.target_id, (row.label, *formatting.align(row.position_mm)))
                    for row in targets
                ],
                state.selected_target_id,
                colors,
            )
            self.targets.setVisible(bool(targets))
        shown = (tuple(fiducials), state.selected_fiducial_id, view.theme.window)
        if shown != self._fiducial_rows:
            self._fiducial_rows = shown
            failed = styles.status_color(
                vm.LEVEL_FAILED, view.theme.window, view.theme.disabled, styles.TEXT_CONTRAST
            )
            colors = {(row, 2): failed for row, item in enumerate(fiducials) if item.outlier}
            fill_table(
                self.fiducials,
                [
                    (row.pair_id, (row.label, _USE_WORDS[row.use], row.residual_mm))
                    for row in fiducials
                ],
                state.selected_fiducial_id,
                colors,
            )
            self.fiducials.setVisible(bool(fiducials))

    def _update_detail(self, view: PanelView) -> None:
        state = view.state
        detail = vm.point_detail(state)
        self.detail.setVisible(detail is not None)
        if detail is None:
            self._detail_key = None
            return
        is_target = state.selected_target_id is not None
        set_text(self.detail_title, f"{detail.kind}, revision {detail.revision}")
        key = (state.selected_target_id, state.selected_fiducial_id)
        editable = key != self._detail_key or not self.label_edit.hasFocus()
        if editable and self.label_edit.text != detail.title:
            self.label_edit.setText(detail.title)
        self._detail_key = key
        _set_items(self.use, _TARGET_ROLES if is_target else _FIDUCIAL_USES)
        if is_target:
            target = state.target(state.selected_target_id or "") or {}
            wanted = target.get("role", "navigation")
        else:
            wanted = vm.fiducial_use(state.fiducial(state.selected_fiducial_id or "") or {})
        for index in range(self.use.count):
            if self.use.itemData(index) == wanted and self.use.currentIndex != index:
                self.use.setCurrentIndex(index)
        set_text(self.image_title, f"Image position, frame {detail.frame}")
        self.image_readout.set_values(formatting.align(detail.image_mm))
        volume = detail.volume_id or "unknown"
        set_text(self.voxel_title, f"Voxel index, volume {volume}")
        self.voxel_readout.set_values(detail.voxel)
        self.phantom_title.setVisible(detail.phantom_mm is not None)
        self.phantom_readout.setVisible(detail.phantom_mm is not None)
        if detail.phantom_mm is not None:
            self.phantom_readout.set_values(formatting.align(detail.phantom_mm))
        for control in (self.label_edit, self.use):
            set_enabled(control, view.permissions["edit_point"])
        set_enabled(self.delete, view.permissions["delete_point"], "Delete the selected point")

    def _update_registration(self, view: PanelView) -> None:
        state = view.state
        methods = ((state.capabilities or {}).get("registration") or {}).get("point_methods", [])
        _set_items(self.method, [(name.replace("_", " ").capitalize(), name) for name in methods])
        self.method.setVisible(bool(methods))
        set_enabled(
            self.register_points,
            view.permissions["register_points"],
            "Fit the phantom to the image from the fiducial pairs",
        )
        offered = vm.availability(state, "point_registration")
        registration = vm.registration_view(state, view.now_ns)
        self.registration.setVisible(registration is not None)
        self.matrix_box.setVisible(registration is not None and bool(registration.matrix_lines))
        status = vm.registration_status(state, view.now_ns)
        if registration is None:
            # Nothing is stored yet, but a job may be running or may have failed.
            attempted = status.level in (vm.LEVEL_WORKING, vm.LEVEL_FAILED)
            statement = offered.statement if offered.offered is False else ""
            text = status.detail if attempted else statement
            self.registration.set_status(status.level, status.headline, status.detail, view.theme)
            self.registration.setVisible(attempted)
            set_text(self.registration_facts, text)
            self.registration_facts.setVisible(bool(text))
            return
        self.registration.set_status(status.level, status.headline, status.detail, view.theme)
        lines = [status.detail]
        if status.level != vm.LEVEL_VALID:
            lines.append(f"Fiducial registration error {registration.fre_mm} mm RMS")
        independent = vm.independent_error_view(state)
        if independent is not None and independent.count:
            lines.append(
                f"Error at {independent.count} independent points: {independent.rms_mm} mm "
                f"RMS, {independent.max_mm} mm at most"
            )
        elif independent is not None and independent.absent_reason:
            lines.append(f"No independent error: {independent.absent_reason}")
        lines.append(f"{registration.method.capitalize()}, {registration.created}")
        set_text(self.registration_facts, "\n".join(lines))
        self.registration_facts.setVisible(True)
        set_text(self.matrix, "\n".join(registration.matrix_lines))

    def _update_image_registration(self, view: PanelView) -> None:
        state = view.state
        moving = [
            (row.label, row.volume_id)
            for row in vm.volume_rows(state)
            if row.role == "Moving image"
        ]
        _set_items(self.moving, moving)
        self.moving.setVisible(bool(moving))
        permission = view.permissions["register_images"]
        if permission.allowed and not moving:
            permission = vm.Permission(False, "Import a moving image first.")
        set_enabled(self.register_images, permission, "Align the moving image with the reference")
        summary = vm.image_registration_summary(state, view.now_ns)
        self.image_registration.setVisible(summary is not None)
        self.image_facts.setVisible(summary is not None)
        self.blend_row.setVisible(len(state.shown_volume_ids) > 1)
        if summary is not None:
            status, facts = summary
            self.image_registration.set_status(
                status.level, status.headline, status.detail, view.theme
            )
            set_text(self.image_facts, "\n".join((status.detail, *facts)))


# --------------------------------------------------------------------------------------
# Track, Plan, Execute
# --------------------------------------------------------------------------------------


def _versioned(row: Any) -> str:
    """The source of a transform with its version; live tracking has no version."""
    return row.source if row.version == formatting.MISSING else f"{row.source} v{row.version}"


class _Readouts(qt.QWidget):
    """A grid of named numbers whose rows are set at every refresh: value monospaced and
    right-aligned, unit beside it."""

    def __init__(self) -> None:
        super().__init__()
        self._grid = qt.QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(styles.SPACE_2)
        self._grid.setVerticalSpacing(0)
        self._grid.setColumnStretch(1, 1)
        self._rows: list[tuple[Any, Any, Any]] = []

    def set_rows(self, rows: Sequence[tuple[str, str, str]]) -> None:
        """Show (name, value, unit) rows; widgets are reused and only texts change."""
        while len(self._rows) < len(rows):
            name, value, unit = qt.QLabel(), qt.QLabel(), qt.QLabel()
            value.setFont(mono_font())
            value.setAlignment(qt.Qt.AlignRight | qt.Qt.AlignVCenter)
            row = len(self._rows)
            for column, label in enumerate((name, value, unit)):
                self._grid.addWidget(label, row, column)
            self._rows.append((name, value, unit))
        width = max((len(value) for _name, value, _unit in rows), default=0)
        for index, labels in enumerate(self._rows):
            visible = index < len(rows)
            for label in labels:
                label.setVisible(visible)
            if visible:
                name, value, unit = rows[index]
                set_text(labels[0], name)
                set_text(labels[1], value.rjust(width))
                set_text(labels[2], unit)
        self.setVisible(bool(rows))

    def texts(self) -> list[tuple[str, str, str]]:
        """The rows currently shown."""
        return [
            (str(name.text), str(value.text), str(unit.text))
            for name, value, unit in self._rows
            if not name.isHidden()
        ]


def _framing(state: vm.AppState) -> vm.Permission:
    """Whether there is a workcell in the 3D view that the camera can be pointed at."""
    if state.display is None:
        return vm.Permission(False, "The workcell is not drawn yet. Start tracking first.")
    return vm.Permission(True)


class TrackSection(Section):
    """Navigation setup, camera tracking, the camera image and the frame chain."""

    title = "Track"
    error_keys = ("track",)

    def build(self) -> None:
        self.setup = _button("Use default setup", self.controller.install_default_setup)
        self.layout.addWidget(self.setup)
        self.source = qt.QComboBox()
        self.source.addItem("Simulated camera", "synthetic")
        self.source.addItem("Recorded sequence", "replay")
        self.source.setToolTip("Where the camera images come from")
        _connect(self.source, "currentIndexChanged(int)", lambda _i: self.controller.changed())
        self.sequence = qt.QLineEdit()
        self.sequence.setPlaceholderText("Directory of the recorded sequence")
        self.layout.addWidget(self.source)
        self.layout.addWidget(self.sequence)
        self.start = _button("Start tracking", self._start)
        self.stop = _button("Stop tracking", self.controller.stop_tracking)
        self.layout.addLayout(button_row(self.start, self.stop))
        self.status = StatusLabel()
        self.layout.addWidget(self.status)
        self.readouts = _Readouts()
        self.layout.addWidget(self.readouts)
        self.camera = qt.QLabel()
        self.camera.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
        self.camera.hide()
        self.layout.addWidget(self.camera)
        self.chain = make_table(("Transform", "Source", "Age", "Validity"), (2,))
        # A name that does not fit keeps both of its frames in sight: T_base…camera.
        self.chain.setTextElideMode(qt.Qt.ElideMiddle)
        _connect(self.chain, "itemSelectionChanged()", self._chain_selected)
        self.layout.addWidget(self.chain)
        # The selected row written out: the whole name, the reason and the matrix.
        self.chain_detail = make_note()
        self.chain_matrix = _mono_text()
        self.layout.addWidget(self.chain_detail)
        self.layout.addWidget(self.chain_matrix)
        self.alignment = make_note()
        self.layout.addWidget(self.alignment)
        self.frame = _button("Frame scene in 3D", self.controller.frame_scene)
        self.layout.addWidget(self.frame)
        self.simulation_box, simulation = _group("Simulated camera")
        simulation.addWidget(make_note("Move the phantom along the robot base axes"))
        shift = qt.QHBoxLayout()
        shift.setSpacing(styles.SPACE_1)
        self.shift_mm = []
        for axis in "xyz":
            tip = f"Shift along the {axis} axis of base_link, in millimetres"
            spin = _axis_spin(axis, tip, 200.0, 1, " mm")
            shift.addWidget(spin, 1)
            self.shift_mm.append(spin)
        simulation.addLayout(shift)
        self.move = _button("Move phantom", self._move)
        self.cover = _button("Cover markers", self._cover)
        simulation.addLayout(button_row(self.move, self.cover))
        self.layout.addWidget(self.simulation_box)
        self.matrix_box, layout = _group("Matrices and configuration")
        self.matrices = _mono_text()
        layout.addWidget(self.matrices)
        self.layout.addWidget(self.matrix_box)
        self._rows: Any = None
        self._chosen_link: str | None = None
        self._camera_shown: Any = None

    def _chain_selected(self) -> None:
        self._chosen_link = selected_row_key(self.chain)
        self.controller.changed()

    def _show_link(self, rows: Sequence[vm.ChainRowView]) -> None:
        """Write out the selected link of the chain; a link that breaks the chain otherwise."""
        chosen = next((row for row in rows if row.name == self._chosen_link), None)
        if chosen is None:
            chosen = next((row for row in rows if row.level != vm.LEVEL_VALID), None)
        self.chain_detail.setVisible(chosen is not None)
        self.chain_matrix.setVisible(chosen is not None and bool(chosen.matrix_lines))
        if chosen is not None:
            set_text(self.chain_detail, chosen.description)
            set_text(self.chain_matrix, "\n".join(chosen.matrix_lines))

    def _start(self) -> None:
        self.controller.start_tracking(_combo_key(self.source), self.sequence.text)

    def _move(self) -> None:
        self.controller.move_phantom([spin.value for spin in self.shift_mm])

    def _cover(self) -> None:
        self.controller.cover_markers(not vm.markers_covered(self.controller.state))

    def _show_camera(self, camera: dict[str, Any] | None, theme: Theme) -> None:
        """Draw the newest camera image with the outline of every detected marker."""
        width = max(self.button.width - 2 * styles.SPACE_2, 64)
        key = (None if camera is None else camera["markers"].get("frame_index"), width)
        if camera is None:
            self.camera.hide()
            self._camera_shown = None
            return
        if key == self._camera_shown:
            return
        self._camera_shown = key
        image = qt.QImage.fromData(qt.QByteArray(camera["png"]))
        pixmap = qt.QPixmap.fromImage(image.convertToFormat(qt.QImage.Format_RGB32))
        painter = qt.QPainter(pixmap)
        painter.setRenderHint(qt.QPainter.Antialiasing, True)
        pen = qt.QPen(qt.QColor(styles.COLOR_VALID))
        pen.setWidthF(max(2.0, pixmap.width() / 320.0))
        painter.setPen(pen)
        for marker in camera["markers"].get("markers", []):
            corners = [qt.QPointF(float(x), float(y)) for x, y in marker["corners_px"]]
            for first, second in zip(corners, corners[1:] + corners[:1], strict=True):
                painter.drawLine(first, second)
        painter.end()
        scaled = pixmap.scaledToWidth(width, qt.Qt.SmoothTransformation)
        self.camera.setPixmap(scaled)
        self.camera.setFixedHeight(scaled.height())
        self.camera.setToolTip("Camera image with the outline of every detected marker")
        self.camera.show()

    def update(self, view: PanelView) -> None:
        state, allowed = view.state, view.permissions
        self.controller.camera_wanted = not self.button.collapsed
        offered = vm.availability(state, "tracking")
        status = vm.tracking_status(state, view.now_ns)
        self.status.set_status(status.level, status.headline, status.detail, view.theme)
        set_enabled(self.frame, _framing(state), "Point the 3D camera at the phantom and the tool")
        self.frame.setVisible(state.display is not None)
        rows = vm.chain_rows(state.navigation)
        setup = state.setup or {}
        running = state.tracking is not None and state.tracking.running
        if state.project is None:
            self.show_note("Open or create a project first.")
        elif offered.offered is False:
            self.show_note(offered.statement)
        elif not setup.get("installed", False):
            self.show_note(
                "Tracking has not been started in this project. Starting it stores the "
                "default workcell, phantom design and tracking calibration with the project; "
                "Use default setup stores them without starting."
            )
        elif not setup.get("usable", False):
            problem = setup.get("problem") or {}
            self.show_note(f"{problem.get('message', '')} {problem.get('action', '')}".strip())
        elif not running:
            self.show_note("Tracking is not running. Start it to follow the phantom.")
        else:
            self.show_note("")
        installing = allowed["install_setup"]
        self.setup.setVisible(not setup.get("usable", False))
        set_enabled(self.setup, installing, "Store the default workcell and calibration")
        self.sequence.setVisible(_combo_key(self.source) == "replay")
        set_enabled(self.start, allowed["start_tracking"], "Start following the phantom")
        set_enabled(self.stop, allowed["stop_tracking"], "Stop following the phantom")
        self.readouts.set_rows(vm.tracking_readouts(state, view.now_ns) if running else ())
        simulated = running and (state.tracking_document or {}).get("simulation") is not None
        self.simulation_box.setVisible(simulated)
        set_text(self.cover, "Uncover markers" if vm.markers_covered(state) else "Cover markers")
        set_enabled(self.move, allowed["simulate"], "Move the simulated phantom by this shift")
        set_enabled(self.cover, allowed["simulate"], "Hide or show the simulated marker plate")
        self._show_camera(state.camera if running else None, view.theme)
        aligned = vm.image_from_base_link(state.navigation) is not None
        set_text(
            self.alignment,
            ""
            if aligned or state.display is None
            else "The chain from the robot base to the image is not valid, so the workcell is "
            "drawn at the scene origin and is not aligned with the image.",
        )
        self.alignment.setVisible(bool(self.alignment.text))
        self._show_link(rows)
        shown = (rows, view.theme.window)
        if shown != self._rows:
            self._rows = shown
            colors = {
                (index, 3): styles.status_color(
                    row.level, view.theme.window, view.theme.disabled, styles.TEXT_CONTRAST
                )
                for index, row in enumerate(rows)
            }
            fill_table(
                self.chain,
                [(row.name, (row.name, _versioned(row), row.age, row.word)) for row in rows],
                self._chosen_link,
                colors,
            )
            for index, row in enumerate(rows):
                for column in range(4):
                    self.chain.item(index, column).setToolTip(row.description)
            self.chain.setVisible(bool(rows))
            blocks = [
                f"{row.name}\n" + "\n".join(row.matrix_lines) for row in rows if row.matrix_lines
            ]
            set_text(self.matrices, "\n\n".join(blocks))
            self.matrix_box.setVisible(bool(blocks))


class PlanSection(Section):
    """The navigation state of the selected target and the plan to its standoff pose."""

    title = "Plan"
    error_keys = ("plan", "approach")

    def build(self) -> None:
        self.target = make_note()
        self.layout.addWidget(self.target)
        self.phantom_title = make_note("Target in the phantom, frame phantom")
        self.phantom = ReadoutGrid(("x", "y", "z"), "mm")
        self.base_title = make_note("Target for the robot, frame base_link")
        self.base = ReadoutGrid(("x", "y", "z"), "mm")
        self.standoff = make_note()
        self.reasons = make_note()
        self._build_approach()
        for widget in (
            self.phantom_title,
            self.phantom,
            self.base_title,
            self.base,
            self.approach,
            self.standoff,
            self.errors["approach"],
            self.reasons,
        ):
            self.layout.addWidget(widget)
        self.plan = _button("Plan approach", self.controller.plan_approach)
        self.layout.addWidget(self.plan)
        self.status = StatusLabel()
        self.layout.addWidget(self.status)
        self.facts = make_note()
        self.layout.addWidget(self.facts)
        self.frame = _button("Frame scene in 3D", self.controller.frame_scene)
        self.layout.addWidget(self.frame)

    def _build_approach(self) -> None:
        """The user's choices for the approach; what is left alone the service decides."""
        self.approach = qt.QWidget()
        form = qt.QFormLayout(self.approach)
        form.setContentsMargins(0, 0, 0, 0)
        form.setRowWrapPolicy(qt.QFormLayout.WrapLongRows)
        form.setFieldGrowthPolicy(qt.QFormLayout.AllNonFixedFieldsGrow)
        self.standoff_mm = qt.QDoubleSpinBox()
        self.standoff_mm.setDecimals(1)
        self.standoff_mm.setSingleStep(5.0)
        self.standoff_mm.setSuffix(" mm")
        self.speed = qt.QDoubleSpinBox()
        self.speed.setDecimals(1)
        self.speed.setSingleStep(5.0)
        self.speed.setSuffix(" %")
        # The lowest value stands for no choice: the robot stack then uses its own speed.
        self.speed.setSpecialValueText("Robot default")
        for spin in (self.standoff_mm, self.speed):
            spin.setFont(mono_font())
            spin.setAlignment(qt.Qt.AlignRight)
            spin.setKeyboardTracking(False)
        self.direction = qt.QComboBox()
        self.direction.addItem("Through nearest surface point", "default")
        self.direction.addItem("Entered below", "user")
        self.direction.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.direction.setToolTip("The line on which the pointer approaches the target")
        self.vector = qt.QWidget()
        row = qt.QHBoxLayout(self.vector)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(styles.SPACE_1)
        self.direction_xyz = []
        for axis in "xyz":
            tip = f"{axis} component of the direction from the target outward, frame phantom"
            spin = _axis_spin(axis, tip, 1.0, 3)
            spin.setSingleStep(0.1)
            row.addWidget(spin, 1)
            self.direction_xyz.append(spin)
        form.addRow("Standoff", self.standoff_mm)
        form.addRow("Direction", self.direction)
        form.addRow(self.vector)
        form.addRow("Speed", self.speed)
        self._standoff_chosen = False
        _connect(self.standoff_mm, "valueChanged(double)", self._standoff_entered)
        _connect(self.speed, "valueChanged(double)", lambda _value: self._choose())
        _connect(self.direction, "activated(int)", self._direction_chosen)
        for spin in self.direction_xyz:
            _connect(spin, "valueChanged(double)", lambda _value: self._choose())

    def _standoff_entered(self, _value: float) -> None:
        self._standoff_chosen = True
        self._choose()

    def _direction_chosen(self, _index: int) -> None:
        facts = vm.navigation_facts(self.controller.state)
        if facts is not None and facts.direction_phantom is not None:
            # Editing starts from the direction the approach has now.
            for spin, value in zip(self.direction_xyz, facts.direction_phantom, strict=True):
                _set_silently(spin, value)
        self._choose()

    def _entered_direction(self) -> tuple[float, float, float] | None:
        """The entered direction as a unit vector, or ``None`` when it is zero."""
        x, y, z = (float(spin.value) for spin in self.direction_xyz)
        length = (x * x + y * y + z * z) ** 0.5
        return None if length < 1e-6 else (x / length, y / length, z / length)

    def _choose(self) -> None:
        """Hand the choices to the controller, which asks the service about them."""
        entered = _combo_key(self.direction) == "user"
        direction = self._entered_direction() if entered else None
        if entered and direction is None:
            self.controller.changed()  # the note under the fields says what is missing
            return
        speed = float(self.speed.value)
        self.controller.set_plan_options(
            vm.PlanOptions(
                standoff_m=mm_to_m(self.standoff_mm.value) if self._standoff_chosen else None,
                direction=direction,
                speed=speed / 100.0 if speed > 0.0 else None,
            )
        )

    def _update_approach(self, view: PanelView, facts: vm.NavigationFacts | None) -> None:
        """Show the limits the service states and the values in force."""
        limits, options = view.state.plan_limits, view.state.plan_options
        if options == vm.PlanOptions() and self._standoff_chosen:
            # Another project was opened: nothing is chosen in it yet.
            self._standoff_chosen = False
            _set_silently(self.speed, 0.0)
            self.direction.setCurrentIndex(0)
        if limits.standoff_max_m is not None:
            most = limits.standoff_max_m * 1000.0
            self.standoff_mm.setRange(0.1, most)
            self.standoff_mm.setToolTip(
                f"Distance of the pointer tip from the phantom surface, up to {most:g} mm"
            )
        most_speed = 100.0 if limits.speed_max is None else limits.speed_max * 100.0
        self.speed.setRange(0.0, most_speed)
        self.speed.setToolTip(
            f"Share of the joint speed limits of the robot, up to {most_speed:g} %"
        )
        if not self._standoff_chosen and facts is not None and facts.standoff_m is not None:
            _set_silently(self.standoff_mm, facts.standoff_m * 1000.0)
        self.vector.setVisible(_combo_key(self.direction) == "user")

    def update(self, view: PanelView) -> None:
        state = view.state
        offered = vm.availability(state, "robot_plan")
        target = state.target(state.selected_target_id or "")
        if state.project is None:
            self.show_note("Open or create a project first.")
        elif offered.offered is False:
            self.show_note(offered.statement)
        elif target is None:
            self.show_note("Select a navigation target in the Register section, then plan.")
        else:
            self.show_note("")
        self.target.setVisible(target is not None)
        if target is not None:
            set_text(self.target, f"Target: {target.get('label')}")
        facts = vm.navigation_facts(state) if target is not None else None
        located = facts is not None and facts.target_phantom_mm is not None
        for widget in (self.phantom_title, self.phantom):
            widget.setVisible(located)
        reachable = facts is not None and facts.target_base_mm is not None
        for widget in (self.base_title, self.base):
            widget.setVisible(reachable)
        if facts is not None and facts.target_phantom_mm is not None:
            self.phantom.set_values(formatting.align(facts.target_phantom_mm))
        if facts is not None and facts.target_base_mm is not None:
            self.base.set_values(formatting.align(facts.target_base_mm))
        self.approach.setVisible(target is not None and offered.offered is not False)
        self._update_approach(view, facts)
        standoff = ""
        if _combo_key(self.direction) == "user" and self._entered_direction() is None:
            standoff = "Enter a direction with at least one component other than zero."
        elif facts is not None and reachable and facts.standoff_m is not None:
            standoff = (
                f"The pointer stops {facts.standoff_mm} mm before the surface, on the line "
                f"{facts.direction}."
            )
            if facts.workspace:
                standoff += f" {facts.workspace}"
        set_text(self.standoff, standoff)
        self.standoff.setVisible(bool(standoff))
        reasons = "" if facts is None or facts.valid else "\n".join(facts.reasons)
        set_text(self.reasons, reasons)
        self.reasons.setVisible(bool(reasons))
        set_enabled(self.plan, view.permissions["plan"], "Plan a motion to the standoff pose")
        status = vm.plan_status(state, view.now_ns)
        self.status.set_status(status.level, status.headline, status.detail, view.theme)
        set_enabled(self.frame, _framing(state), "Point the 3D camera at the phantom and the tool")
        self.frame.setVisible(state.display is not None)
        lines = vm.plan_facts(state)
        if status.level != vm.LEVEL_VALID and status.level != vm.LEVEL_UNAVAILABLE:
            lines = (status.detail, *(line for line in lines if line not in status.detail))
        set_text(self.facts, "\n".join(lines))
        self.facts.setVisible(bool(lines))


class ExecuteSection(Section):
    """Execute the plan on the robot simulation, and stop it."""

    title = "Execute"
    error_keys = ("execute",)

    def build(self) -> None:
        self.backend = qt.QLabel(ROBOT_LABEL)
        self.layout.insertWidget(0, self.backend)
        self.status = StatusLabel()
        self.layout.addWidget(self.status)
        self.reasons = make_note()
        self.layout.addWidget(self.reasons)
        self.readouts = _Readouts()
        self.layout.addWidget(self.readouts)
        self.execute = _button("Execute plan", self.controller.execute_plan)
        self.stop = _button("Stop robot", self.controller.stop_robot)
        self.layout.addLayout(button_row(self.execute, self.stop))
        self.record_title = make_note("Last motion")
        self.record = make_note()
        self.layout.addWidget(self.record_title)
        self.layout.addWidget(self.record)

    def update(self, view: PanelView) -> None:
        state = view.state
        offered = vm.availability(state, "robot_execution")
        status = vm.robot_status(state, view.now_ns)
        self.status.set_status(status.level, status.headline, status.detail, view.theme)
        set_text(self.reasons, status.detail)
        record = vm.execution_facts(state)
        set_text(self.record, "\n".join(record))
        for widget in (self.record_title, self.record):
            widget.setVisible(bool(record))
        if state.project is None:
            self.show_note("Open or create a project first.")
        elif offered.offered is False:
            self.show_note(offered.statement)
        elif not view.permissions["execute"].allowed:
            self.show_note(view.permissions["execute"].reason)
        else:
            self.show_note("The plan is ready. Execute it, and stop it at any time.")
        self.readouts.set_rows(vm.robot_readouts(state))
        set_enabled(self.execute, view.permissions["execute"], "Run the planned motion")
        set_enabled(self.stop, view.permissions["stop_robot"], "Stop the motion now")


# --------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------


class ResultsSection(Section):
    """Comparison of registrations, reports, jobs and the log."""

    title = "Results"
    error_keys = ("results", "jobs")

    def build(self) -> None:
        self.comparison = make_table(("Registration", "Status", "FRE mm", "Indep. mm"), (2, 3))
        self.layout.addWidget(self.comparison)
        self.reports = make_table(("Report", "Created", "State"))
        self.layout.addWidget(self.reports)
        self.generate = _button("Generate report", self.controller.generate_report)
        self.export = _button("Export report", self._export)
        self.layout.addLayout(button_row(self.generate, self.export))
        self.jobs_note = make_note()
        self.layout.addWidget(self.jobs_note)
        self.jobs = make_table(("Job", "State", "Progress"), (2,))
        _connect(self.jobs, "itemSelectionChanged()", self._job_selected)
        self.layout.addWidget(self.jobs)
        self.job_detail = make_note()
        self.layout.addWidget(self.job_detail)
        self.cancel = _button("Cancel job", self._cancel)
        self.rerun = _button("Run again", self._rerun)
        self.layout.addLayout(button_row(self.cancel, self.rerun))
        box, layout = _group("Log")
        self.log = qt.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(mono_font())
        self.log.setLineWrapMode(qt.QPlainTextEdit.NoWrap)
        self.log.setFixedHeight(200)
        self.job_log = _button("Show log of selected job", self._job_log)
        layout.addWidget(self.log)
        layout.addWidget(self.job_log)
        self.layout.addWidget(box)
        self.selected_job: str | None = None
        self._job_rows: Any = None
        self._comparison_rows: Any = None
        self._report_rows: Any = None
        self._log_size = -1

    def _job_selected(self) -> None:
        self.selected_job = selected_row_key(self.jobs)
        self.controller.changed()

    def _cancel(self) -> None:
        if self.selected_job:
            self.controller.cancel_job(self.selected_job)

    def _rerun(self) -> None:
        if self.selected_job:
            self.controller.rerun_job(self.selected_job)

    def _job_log(self) -> None:
        if self.selected_job:
            self.controller.load_job_log(self.selected_job)

    def _export(self) -> None:
        report_id = selected_row_key(self.reports) or ""
        rows = {row.report_id: row for row in vm.report_rows(self.controller.state)}
        report = rows.get(report_id) or next(iter(rows.values()), None)
        if report is None or not report.export_artifact_id:
            return
        destination = qt.QFileDialog.getSaveFileName(
            self.button, "Export the report", f"{report.report_id}.{report.export_extension}"
        )
        if destination:
            self.controller.export_artifact(report.export_artifact_id, destination)

    def update(self, view: PanelView) -> None:
        state, allowed = view.state, view.permissions
        comparison = vm.comparison_rows(state)
        reports = vm.report_rows(state)
        offered = vm.availability(state, "report")
        if state.project is None:
            self.show_note("Open or create a project first.")
        elif not comparison and not reports:
            lead = "No results yet. Registrations are compared here once they exist."
            self.show_note(f"{lead} {offered.statement}" if offered.offered is False else lead)
        else:
            self.show_note(offered.statement if offered.offered is False else "")
        failure = vm.failed_attempt(state, "report", "reports")
        if failure:
            self.show_note(f"The last report could not be made. {failure}")
        shown = (comparison, view.theme.window)
        if shown != self._comparison_rows:
            self._comparison_rows = shown
            colors = {
                (index, 1): styles.status_color(
                    row.level, view.theme.window, view.theme.disabled, styles.TEXT_CONTRAST
                )
                for index, row in enumerate(comparison)
            }
            fill_table(
                self.comparison,
                [
                    (
                        row.key,
                        (f"{row.kind}: {row.name}", row.word, row.fre_mm, row.independent_rms_mm),
                    )
                    for row in comparison
                ],
                None,
                colors,
            )
            for index, row in enumerate(comparison):
                self.comparison.item(index, 0).setToolTip(f"{row.detail}, {row.seconds} s")
            self.comparison.setVisible(bool(comparison))
        if reports != self._report_rows:
            self._report_rows = reports
            fill_table(
                self.reports,
                [(row.report_id, (row.title, row.created, row.state)) for row in reports],
            )
            self.reports.setVisible(bool(reports))
        set_enabled(self.generate, allowed["generate_report"], "Render a report of the results")
        exporting = vm.Permission(bool(reports), "There is no report to export yet.")
        set_enabled(self.export, exporting, "Save the selected report to a file")
        self._update_jobs(view)
        if len(state.log) != self._log_size or state.job_log is not None:
            self._log_size = len(state.log)
            lines = [
                f"{formatting.utc_display(entry.time_utc)}  {entry.level:<7}  {entry.text}"
                + (f"  [{entry.code}]" if entry.code else "")
                for entry in state.log
            ]
            if state.job_log is not None:
                lines.append(f"--- log of {state.job_log.get('job_id')} ---")
                lines.extend(state.job_log.get("lines", []))
                state.job_log = None
            self.log.setPlainText("\n".join(lines))
            self.log.moveCursor(qt.QTextCursor.End)

    def _update_jobs(self, view: PanelView) -> None:
        state = view.state
        rows = vm.job_rows(state)
        if self.selected_job not in {row.job_id for row in rows}:
            self.selected_job = rows[0].job_id if rows else None
        shown = (rows, self.selected_job, view.theme.window)
        if shown != self._job_rows:
            self._job_rows = shown
            colors = {
                (index, 1): styles.status_color(
                    row.level, view.theme.window, view.theme.disabled, styles.TEXT_CONTRAST
                )
                for index, row in enumerate(rows)
            }
            fill_table(
                self.jobs,
                [
                    (row.job_id, (row.kind, row.word, formatting.percent(row.progress)))
                    for row in rows
                ],
                self.selected_job,
                colors,
            )
            self.jobs.setVisible(bool(rows))
        set_text(
            self.jobs_note,
            "" if rows or state.project is None else "No job has run in this project yet.",
        )
        self.jobs_note.setVisible(bool(self.jobs_note.text))
        chosen = next((row for row in rows if row.job_id == self.selected_job), None)
        detail = ""
        if chosen is not None and chosen.error is not None:
            detail = f"{chosen.error.message} {chosen.error.action}\n{chosen.error.support_line}"
        elif chosen is not None:
            detail = chosen.message or f"{chosen.kind} {chosen.word}, updated {chosen.updated}"
        set_text(self.job_detail, detail)
        self.job_detail.setVisible(bool(detail))
        permissions = vm.controls(state, view.now_ns, self.selected_job)
        set_enabled(self.cancel, permissions["cancel_job"], "Ask the service to cancel the job")
        set_enabled(self.rerun, permissions["rerun_job"], "Run the job again as a new job")
        logs = vm.availability(state, "job_log")
        log_permission = permissions["rerun_job"] if chosen is None else vm.Permission(True)
        if logs.offered is False:
            log_permission = vm.Permission(False, logs.statement)
        set_enabled(self.job_log, log_permission, "Read what the job's worker wrote")
        for widget in (self.cancel, self.rerun):
            widget.setVisible(bool(rows))
