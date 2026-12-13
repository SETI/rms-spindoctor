"""Scene panels: each owns the editor's controls for one block of the scene.

A scene panel builds its widgets, loads them from a scene mapping, writes its block
back into a scene mapping, and shows, for each key left out of the scene, the value
used by the renderer.  The window talks to a panel only through :class:`ScenePanel`.

A flat block's controls are generated from the typed scene's field table
(:mod:`spindoctor.sim.scene.declare`).
:func:`~spindoctor.ui.sim_editor.field_control.field_control` reads a field's type,
range, declared default, description, label, and editor hint, and
:class:`BlockControls` builds one :class:`FieldRow` per field.  A row pairs a check box
that says whether the scene sets the key with the control for its value.  An unchecked
row leaves the key out of the scene and shows, disabled, the value used by
the renderer.  Checking the box writes that value, and unchecking it removes the key
again.  A key that is written true or left out has the check box alone, and a key that
holds a fixed number of numbers has one number control per item.  A field that
holds a typed block gets a nested group of rows, and the scene carries the nested block
only while one of its keys is set.  A field that holds a list of typed blocks gets an
:class:`EntryList`: one group of rows per entry, with buttons that add and remove
entries, and the scene carries the list only while it has an entry.  A field whose type
no generated control edits, such as a list of numbers of any length, is listed in
:attr:`BlockControls.exceptions`, and the panel that owns the block hand-writes its
control or documents it as set in YAML only.

A key whose values come from the camera, such as a gain state or a filter, offers a
list of the camera's choices.  A key that the scene does not use, given its camera or
its other keys, is grayed out, with the reason in its tooltip, and a cross-field rule
that refuses the block shows the validator's message in the panel.

:class:`BlockPanel` edits one top-level block, and :class:`TopLevelPanel` edits a few
scalar keys at the top level of the scene.
"""

import dataclasses
import enum
import re
import types
import typing
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any, Protocol

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QStandardItemModel, QValidator
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from spindoctor.sim.scene.declare import declaration_of, editor_label, scene_key
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.truth import Scene
from spindoctor.sim.scene.validate import validate_scene
from spindoctor.ui.sim_editor.field_control import FieldControl, ListBox, NumberBox, field_control
from spindoctor.ui.sim_editor.refusal_marks import REFUSED_STYLE, inner_reasons, refusal_reasons

__all__ = [
    'UNKNOWN',
    'BlockControls',
    'BlockPanel',
    'EntryList',
    'FieldRow',
    'ScenePanel',
    'TopLevelPanel',
    'limit_row',
    'scrolled',
]


def scrolled(contents: QWidget) -> QScrollArea:
    """A scroll area that shows ``contents`` at its width, scrolling only down."""
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setWidget(contents)
    return scroll


def _nested_block(annotation: Any) -> type | None:
    """The typed block a field holds, required or optional, or None for any other field."""
    if dataclasses.is_dataclass(annotation):
        return typing.cast(type, annotation)
    if typing.get_origin(annotation) not in (typing.Union, types.UnionType):
        return None
    members = [member for member in typing.get_args(annotation) if member is not type(None)]
    if len(members) == 1 and dataclasses.is_dataclass(members[0]):
        return typing.cast(type, members[0])
    return None


def _entry_block(annotation: Any) -> type | None:
    """The typed block each entry of an optional list field holds, or None for any other
    field."""
    if typing.get_origin(annotation) not in (typing.Union, types.UnionType):
        return None
    members = [member for member in typing.get_args(annotation) if member is not type(None)]
    if len(members) != 1 or typing.get_origin(members[0]) is not tuple:
        return None
    args = typing.get_args(members[0])
    if len(args) == 2 and args[1] is Ellipsis and dataclasses.is_dataclass(args[0]):
        return typing.cast(type, args[0])
    return None


ValueEditor = QCheckBox | QComboBox | QDoubleSpinBox | QSpinBox | QLineEdit | ListBox


class _Unknown(enum.Enum):
    """The type of :data:`UNKNOWN`."""

    UNKNOWN = 'unknown'


#: Marks, among a panel's renderer values, a key or nested block whose renderer's value
#: the editor cannot know, such as a PSF key while the render does not apply a PSF.  A key
#: whose panel cannot say its renderer's value, and which lacks a declared default, is
#: unknown as well.
UNKNOWN: typing.Final = _Unknown.UNKNOWN

# The tooltip line of an unset row whose renderer's value the editor cannot know, by the
# key's boundary class: an expected-outcome key is read by the navigation test, and every
# other key by the renderer.
_UNKNOWN_NOTES = {
    'test': (
        'The test of the navigated frame works this value out from the rest of the scene, '
        'so the row is blank while the key is unset.'
    ),
    'render': (
        'The renderer works this value out from the rest of the scene, so the row is blank '
        'while the key is unset.'
    ),
}

# The tooltip line of an unset row, while the scene is refused, whose value only the
# renderer knows.
_REFUSED_NOTE = (
    'The scene is refused, so the renderer cannot say what it uses for this key and the row '
    'is blank while the key is unset.  Checking the row lets you type a value; the key is '
    'written once you do.'
)

# The tooltip line of a set row that waits for the operator to type its value.
_AWAITING_NOTE = 'Type a value for {key}; the scene does not set the key until you do.'

# The tooltip line of an unset row whose renderer's value lies outside the values the row
# can write.
_UNWRITABLE_NOTE = (
    'The renderer uses {value} while the key is unset, which is outside the values this '
    'row can write, so the row is blank while the key is unset.'
)

# The range of a value that a spin box can hold: a C int.
_SPIN_BOX_MIN = -(2**31)
_SPIN_BOX_MAX = 2**31 - 1


class FieldRow(QWidget):
    """One scene key's controls: whether the scene sets it, and its value.

    Parameters:
        control: How the key is edited.
    """

    #: Emitted when the operator sets, clears, or changes the key.
    edited = pyqtSignal()

    def __init__(self, control: FieldControl) -> None:
        """Build the label, the check box, and the value control, with the key unset."""
        super().__init__()
        self.control = control
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        #: The row's label, placed beside it by the owning form.
        self.label = QLabel(f'{control.label}:')
        self.set_check = QCheckBox()
        self._set_tooltip = (
            f'Set {control.key} in the scene. Unchecked, the key is left out of the scene, '
            f'which gets {control.absent_text}.'
        )
        if control.declaration.required:
            self._set_tooltip = f'The scene must set {control.key}.'
        # The values offered by a choice control, in the order that it lists them.
        self._choices: list[Any] = list(control.choices)
        # The same values without a loaded value that the control lists only to show it.
        self._offered: list[Any] = list(control.choices)
        self.editor = self._build_editor()
        layout.addWidget(self.set_check)
        layout.addWidget(self.editor, stretch=1)
        # The renderer's value while the key is unset when it lies outside the values the
        # row can write, or None.
        self._unwritable: Any = None
        # The renderer's value while the key is unset, or None when the row is blank.
        self._unset_value: Any = self._renderer_value(None)
        # The value the scene loaded for the key, until the operator edits the row.
        self._loaded: Any = None
        # Why the scene's camera does not use the key, or None when it does.
        self._unavailable: str | None = None
        # Whether the scene is refused, so the renderer cannot say the unset key's value.
        self._refused = False
        # Why the validator refuses the value of the key, or None when it does not.
        self._refusal: str | None = None
        # Why a choice is not offered by the row, keyed by the choice.
        self._choice_reasons: Mapping[Any, str] = {}
        # Whether the box is checked and the row waits for the operator to type a value.
        self._awaiting = False
        #: Called as the operator checks the box, before the row takes the renderer's
        #: value, so the owning panel can bring that value up to date.
        self.before_set: Callable[[], None] | None = None
        self.load(None)
        self.set_check.toggled.connect(self._on_set_toggled)

    def _build_editor(self) -> ValueEditor:
        """Build the value control the field's kind calls for, wired to :attr:`edited`."""
        control = self.control
        editor: ValueEditor
        if control.kind == 'flag':
            # The row's check box alone sets the key, so this one stays hidden.
            editor = QCheckBox('on')
            editor.hide()
        elif control.kind == 'bool':
            editor = QCheckBox('on')
            editor.toggled.connect(self._on_value_edited)
        elif control.kind == 'choice':
            editor = QComboBox()
            editor.addItems([str(choice) for choice in self._choices])
            editor.currentIndexChanged.connect(self._on_value_edited)
        elif control.kind == 'text':
            editor = QLineEdit()
            editor.editingFinished.connect(self._on_value_edited)
        elif control.kind == 'list':
            editor = ListBox(control)
            editor.valueChanged.connect(self._on_value_edited)
        elif control.kind == 'int':
            editor = QSpinBox()
            editor.setRange(int(control.minimum), int(control.maximum))
            if control.step is not None:
                editor.setSingleStep(int(control.step))
            editor.valueChanged.connect(self._on_value_edited)
        else:
            editor = NumberBox()
            editor.setDecimals(control.decimals)
            editor.setRange(control.minimum, control.maximum)
            if control.step is not None:
                editor.setSingleStep(control.step)
            editor.valueChanged.connect(self._on_value_edited)
        if isinstance(editor, QSpinBox | QDoubleSpinBox):
            line = editor.lineEdit()
            if line is not None:
                line.textEdited.connect(self._on_number_typed)
        return editor

    def _on_number_typed(self, text: str) -> None:
        """Take a number typed into a checked blank row as its value.

        A number equal to the one the blank replaced changes no value, so the control
        emits no change, and the typing itself ends the wait.  Text that is not yet a
        number in range leaves the row waiting.

        Parameters:
            text: The text in the number control.
        """
        editor = self.editor
        if not self._awaiting or not isinstance(editor, QSpinBox | QDoubleSpinBox):
            return
        if editor.validate(text, 0)[0] == QValidator.State.Acceptable:
            self._on_value_edited()

    def is_set(self) -> bool:
        """Whether the scene sets the key."""
        return self.set_check.isChecked()

    @property
    def unavailable(self) -> str | None:
        """Why the scene's camera does not use the key, or None when it does."""
        return self._unavailable

    def value(self) -> Any:
        """The value set by the scene, or None when the key is left out.

        A loaded value is kept exactly until the operator edits the row, so a value
        finer than the control shows survives a save.  In a list, only the items the
        operator edited replace the loaded ones.
        """
        if not self.is_set() or self._awaiting:
            return None
        if self._loaded is not None:
            return self._loaded
        return self._shown_value()

    def _shown_value(self) -> Any:
        """The value shown by the value control."""
        editor = self.editor
        if isinstance(editor, QCheckBox):
            return editor.isChecked()
        if isinstance(editor, QComboBox):
            index = editor.currentIndex()
            return None if index < 0 else self._choices[index]
        if isinstance(editor, QLineEdit):
            return editor.text()
        if isinstance(editor, ListBox):
            return editor.value()
        if isinstance(editor, QSpinBox):
            return int(editor.value())
        return float(editor.value())

    def _show(self, value: Any) -> None:
        """Put ``value`` in the value control without emitting :attr:`edited`.

        A choice control shows None as a blank.  It lists a value set by the scene
        outside its choices, so the row shows what the scene says and validation reports
        it, and shows a blank for an unset row whose renderer's value is outside them, so
        checking the row takes one of the row's offers.  An integer control shows a
        blank for a scene's value too large for a spin box to hold, and the row keeps the
        value as loaded.
        """
        editor = self.editor
        editor.blockSignals(True)
        if isinstance(editor, QCheckBox):
            editor.setTristate(False)
            editor.setChecked(bool(value))
        elif isinstance(editor, QComboBox):
            if value is not None and value not in self._choices and not self.is_set():
                value = None
            if value is not None and value not in self._choices:
                if self.is_set():
                    self._choices.append(value)
                    editor.addItem(str(value))
                    self._gray_choices()
                else:
                    value = None
            editor.setCurrentIndex(-1 if value is None else self._choices.index(value))
        elif isinstance(editor, QLineEdit):
            editor.setText(str(value))
        elif isinstance(editor, ListBox):
            editor.setValue(value)
        elif isinstance(editor, QSpinBox):
            if _SPIN_BOX_MIN <= int(value) <= _SPIN_BOX_MAX:
                editor.setValue(int(value))
            else:
                editor.clear()
        else:
            editor.setValue(float(value))
        editor.blockSignals(False)

    def _drop_unselected_extras(self, *, keep_current: bool = True) -> None:
        """Drop a scene's value outside the offers once another choice is picked.

        Parameters:
            keep_current: Whether a value outside the offers stays while it is shown, as
                it does until another choice is picked; a cleared row drops it.
        """
        editor = self.editor
        if not isinstance(editor, QComboBox):
            return
        current = editor.currentIndex() if keep_current else -1
        editor.blockSignals(True)
        for position in reversed(range(len(self._choices))):
            if self._choices[position] not in self._offered and position != current:
                editor.removeItem(position)
                del self._choices[position]
        editor.blockSignals(False)

    def _show_blank(self) -> None:
        """Clear the value control, for an unset row whose renderer's value is unknown.

        A check box shows its third, partly checked state.
        """
        editor = self.editor
        editor.blockSignals(True)
        if isinstance(editor, QCheckBox):
            editor.setTristate(True)
            editor.setCheckState(Qt.CheckState.PartiallyChecked)
        elif isinstance(editor, QComboBox):
            editor.setCurrentIndex(-1)
        else:
            editor.clear()
        editor.blockSignals(False)

    def _show_unset(self) -> None:
        """Show the renderer's value of the unset key, or a blank when it is unknown."""
        if self._unset_value is None:
            self._show_blank()
        else:
            self._show(self._unset_value)

    def show_current(self) -> None:
        """Show the row's value again: the scene's while the key is set, else the
        renderer's or a blank.

        A change of the value control's limits redraws its number, so a caller that
        changes them shows the row's value again.  A row checked while the scene is
        refused stays blank until the operator types its value.
        """
        if self._awaiting:
            self._show_blank()
        elif self.is_set():
            self._show(self.value())
        else:
            self._show_unset()

    def _renderer_value(self, value: Any) -> Any:
        """The value an unset row shows, given the renderer's value from the panel.

        A renderer's number outside the control's range, such as the 0 that turns a
        bloom off where the row writes only a positive length, is kept for the tooltip,
        and the row is blank, since checking the row could not write that number.

        Parameters:
            value: The renderer's value, :data:`UNKNOWN`, or None when the panel cannot
                say it.

        Returns:
            ``value`` itself, the declared default in place of None, False for a flag, or
            None when the row is blank.
        """
        self._unwritable = None
        if self.control.kind == 'flag':
            return False
        if value is UNKNOWN:
            return None
        if value is None:
            return self.control.declaration.default
        control = self.control
        if control.kind in ('int', 'float') and not control.minimum <= value <= control.maximum:
            self._unwritable = value
            return None
        return value

    def _refresh_state(self) -> None:
        """Enable the parts of the row that apply, and say in the tooltips why not.

        The value control is enabled while the key is set and the scene uses it, except
        for a flag, whose check box alone sets it.  A key that the scene does not use is
        grayed out, but its check box stays enabled while the scene sets it, so the
        operator can remove it.  A required key's check box is disabled while the key is
        set and the scene uses it, so the operator cannot remove it.  An unset row whose
        renderer's value is unknown says so first.
        """
        available = self._unavailable is None
        required = self.control.declaration.required and self.is_set() and available
        self.set_check.setEnabled((available or self.is_set()) and not required)
        self.editor.setEnabled(available and self.is_set() and self.control.kind != 'flag')
        self.label.setEnabled(available)
        note = '' if available else f'{self._unavailable}\n\n'
        if self._refusal is not None:
            note = f'Refused: {self._refusal}\n\n{note}'
        if self._awaiting:
            note = f'{_AWAITING_NOTE.format(key=self.control.key)}\n\n{note}'
        elif not self.is_set() and self._unset_value is None:
            if self._refused:
                blank = _REFUSED_NOTE
            elif self._unwritable is not None:
                blank = _UNWRITABLE_NOTE.format(value=self._unwritable)
            else:
                reader = 'test' if self.control.declaration.boundary == 'test' else 'render'
                blank = _UNKNOWN_NOTES[reader]
            note = f'{blank}\n\n{note}'
        self.label.setToolTip(note + self.control.tooltip)
        self.editor.setToolTip(note + self.control.tooltip)
        self.set_check.setToolTip(note + self._set_tooltip)

    def load(self, value: Any) -> None:
        """Show a scene's value for the key, or the unset state for None.

        Parameters:
            value: The value set by the scene, or None when the key is left out.
        """
        self.set_check.blockSignals(True)
        self.set_check.setChecked(value is not None)
        self.set_check.blockSignals(False)
        self._loaded = value
        self._awaiting = False
        if value is None:
            self._show_unset()
        else:
            self._show(value)
        self._refresh_state()

    def show_unset(self, value: Any) -> None:
        """Say what the renderer uses for the key while it is left out of the scene.

        A row whose renderer's value is unknown is blank, and its tooltip says that the
        renderer works the value out.

        Parameters:
            value: The renderer's value; None when the panel cannot say it, which shows
                the declared default, or a blank for a key without one; or
                :data:`UNKNOWN`, which shows a blank.
        """
        self._refused = False
        self._unset_value = self._renderer_value(value)
        if not self.is_set():
            self._show_unset()
        self._refresh_state()

    def show_refused(self) -> None:
        """Show an unset row as a refused scene leaves it.

        The renderer can only work a value out for a scene that passes validation, so an
        unset row shows its declared default, or a blank for a key that has none, and
        never a value worked out for an older scene.  Checking a blank row checks the
        box and enables the blank control, and the row sets the key once the operator
        types a value.
        """
        self.show_unset(None)
        self._refused = True
        self._refresh_state()

    def show_refusal_mark(self, reason: str | None) -> None:
        """Mark the row as holding a value that the validator refuses, or clear the mark.

        The row stays enabled and keeps its value, so the operator can change or clear it.

        Parameters:
            reason: The validator's message, for the tooltips, or None when it does not
                refuse the key.
        """
        if reason == self._refusal:
            return
        self._refusal = reason
        self.label.setStyleSheet('' if reason is None else REFUSED_STYLE)
        self._refresh_state()

    def _gray_choices(self) -> None:
        """Gray each choice that the row cannot use, with the reason in its tooltip.

        A choice is grayed when it is in :attr:`_choice_reasons`, and a listed value that
        the camera does not offer is grayed too.  A grayed choice that the scene sets
        stays shown, so the operator sees the value that the validator refuses.
        """
        editor = self.editor
        if not isinstance(editor, QComboBox):
            return
        model = typing.cast(QStandardItemModel, editor.model())
        for position, choice in enumerate(self._choices):
            reason = self._choice_reasons.get(choice)
            if reason is None and choice not in self._offered:
                reason = 'The scene sets this value, and the camera does not list it.'
            item = model.item(position)
            if item is not None:
                item.setEnabled(reason is None)
                item.setToolTip(reason or '')

    def set_choices(
        self, choices: Sequence[Any], unusable: Mapping[Any, str] | None = None
    ) -> None:
        """Offer ``choices`` in a choice control, keeping the value that it shows.

        A value set by the scene outside the choices stays listed.  An unset row whose
        renderer's value is outside them shows a blank until the renderer's value is
        brought up to date.

        Parameters:
            choices: The values to offer, in order.
            unusable: Why the scene cannot use some of the choices, keyed by the choice;
                the menu grays each one and gives the reason in its tooltip.
        """
        editor = self.editor
        if not isinstance(editor, QComboBox):
            return
        self._choice_reasons = dict(unusable or {})
        shown = self.value()
        self._choices = list(choices)
        self._offered = list(choices)
        editor.blockSignals(True)
        editor.clear()
        editor.addItems([str(choice) for choice in self._choices])
        editor.blockSignals(False)
        if self.is_set():
            self._show(shown)
        else:
            self._show_unset()
        self._gray_choices()

    def show_unavailable(self, reason: str | None) -> None:
        """Gray the row out when the scene's camera does not use the key.

        Parameters:
            reason: Why the camera does not use the key, for the tooltips, or None when
                it does.
        """
        self._unavailable = reason
        self._refresh_state()

    def _on_set_toggled(self, checked: bool) -> None:
        """Set the key to the renderer's value, or leave it out of the scene.

        Checking the box first asks :attr:`before_set` to bring the renderer's value up
        to date, then writes that value exactly, however finely the control rounds it,
        until the operator edits the row.  A key whose renderer's value is unknown takes
        the control's fallback, its declared default or its smallest value.  A choice key
        whose renderer's value is not among its choices, such as an unset filter, takes
        its first choice, and a flag is written true.  While the scene is refused, a key
        whose value only the renderer knows is checked with a blank control, and the key
        is written once the operator types a value.
        """
        if checked:
            if self.before_set is not None:
                self.before_set()
            value = self._unset_value
            if value is None and self._refused and self.control.kind != 'flag':
                # Only the renderer knows the value and the scene is refused: the box is
                # checked and the operator types the value.
                self._awaiting = True
                self._loaded = None
                # The refusal arrived while the box was already checked, so the
                # earlier renderer value is still drawn.
                self._show_blank()
                self._refresh_state()
                self.edited.emit()
                return
            if value is None:
                value = self.control.fallback
            if self.control.kind == 'flag':
                value = True
            elif isinstance(self.editor, QComboBox) and value not in self._offered:
                value = self._offered[0] if self._offered else None
            if value is None:
                self.set_check.blockSignals(True)
                self.set_check.setChecked(False)
                self.set_check.blockSignals(False)
                return
            if isinstance(self.editor, QSpinBox):
                value = int(value)
            self._loaded = value
            self._show(value)
        else:
            self._loaded = None
            self._awaiting = False
            self._drop_unselected_extras(keep_current=False)
            self._show_unset()
        self._refresh_state()
        self.edited.emit()

    @staticmethod
    def _loaded_display(editor: QDoubleSpinBox, value: float) -> float:
        """The value that ``editor`` shows after it loads ``value``."""
        return min(max(round(value, editor.decimals()), editor.minimum()), editor.maximum())

    def _on_value_edited(self, *_args: Any) -> None:
        """Pass an edit of a set key on, which replaces the value loaded for it."""
        if not self.is_set():
            return
        if self._awaiting and isinstance(self.editor, ListBox) and not self.editor.is_complete():
            # A list stays pending until every blank item has its own input, since
            # the items not typed yet still hold the numbers the blank replaced.
            return
        self._awaiting = False
        self._drop_unselected_extras()
        editor = self.editor
        if (
            isinstance(editor, QDoubleSpinBox)
            and isinstance(self._loaded, float | int)
            and editor.value() == self._loaded_display(editor, float(self._loaded))
        ):
            # Return pressed without a change re-emits the value, which must not
            # replace the loaded digits that the control rounds or clamps.
            return
        self._loaded = None
        self.edited.emit()


def _inner_paths(paths: Collection[str], key: str) -> list[str]:
    """The paths under ``key``, each with the ``key.`` prefix removed."""
    prefix = f'{key}.'
    return [path.removeprefix(prefix) for path in paths if path.startswith(prefix)]


class BlockControls(QWidget):
    """The generated controls of one typed scene block: one row per scalar key.

    Parameters:
        block: The typed block's dataclass.
        choice_keys: The key paths whose values come from the scene's camera, each
            edited by a list of choices that the owning panel fills.
        flag_keys: The key paths that are written true or left out, each set by its
            row's check box alone.
        keys: The block's keys that get controls, in the order of their rows, or None for
            every key in the order the block declares them.
    """

    #: Emitted when the operator edits any key of the block.
    edited = pyqtSignal()

    def __init__(
        self,
        block: type,
        *,
        choice_keys: Collection[str] = (),
        flag_keys: Collection[str] = (),
        keys: Collection[str] | None = None,
    ) -> None:
        """Build a row per scalar field, a nested group per typed-block field, and an
        entry list per field that holds a list of typed blocks."""
        super().__init__()
        form = QFormLayout(self)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        # A row too wide for its label and control side by side puts the control below
        # the label, so the panel fits a narrow tab.
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.rows: dict[str, FieldRow] = {}
        self.nested: dict[str, BlockControls] = {}
        #: The entry list of each key that holds a list of typed blocks.
        self.lists: dict[str, EntryList] = {}
        self._groups: dict[str, QGroupBox] = {}
        # Each nested group's tooltip: its key and the key's meaning.
        self._group_tips: dict[str, str] = {}
        exceptions: list[str] = []
        hints = typing.get_type_hints(block, include_extras=True)
        items = [
            item for item in dataclasses.fields(block) if keys is None or scene_key(item) in keys
        ]
        if keys is not None:
            # The rows follow the order of the keys given.
            order = list(keys)
            items.sort(key=lambda item: order.index(scene_key(item)))
        for item in items:
            key = scene_key(item)
            control = field_control(item, hints[item.name])
            if control is None and key in choice_keys:
                # A choice control offers only values that a checked string accepts.
                control = FieldControl(key, 'choice', declaration_of(item), editor_label(item))
            if control is not None:
                if key in choice_keys:
                    control = dataclasses.replace(control, kind='choice', choices=())
                elif key in flag_keys:
                    control = dataclasses.replace(control, kind='flag')
                row = FieldRow(control)
                row.edited.connect(self.edited)
                self.rows[key] = row
                form.addRow(row.label, row)
                continue
            entry = _entry_block(hints[item.name])
            inner = _nested_block(hints[item.name])
            if entry is None and inner is None:
                exceptions.append(key)
                continue
            tip = f'{key}: {declaration_of(item).description}'
            group = QGroupBox(editor_label(item))
            group.setToolTip(tip)
            if entry is not None:
                entries = EntryList(entry)
                entries.edited.connect(self.edited)
                self.lists[key] = entries
                QVBoxLayout(group).addWidget(entries)
                form.addRow(group)
                continue
            controls = BlockControls(
                typing.cast(type, inner),
                choice_keys=_inner_paths(choice_keys, key),
                flag_keys=_inner_paths(flag_keys, key),
            )
            controls.edited.connect(self.edited)
            self.nested[key] = controls
            self._group_tips[key] = tip
            group_layout = QVBoxLayout(group)
            group_layout.addWidget(controls)
            if not dataclasses.is_dataclass(hints[item.name]):
                # A required key of an optional block cannot be unchecked while set, so a
                # button leaves the whole block out of the scene.
                remove = QPushButton('Remove block')
                remove.setToolTip(f'Leave {key} out of the scene, clearing every key in it.')
                remove.clicked.connect(lambda _checked=False, c=controls: self._remove_block(c))
                group_layout.addWidget(remove)
            self._groups[key] = group
            form.addRow(group)
        #: The keys of the block that no generated control edits.
        self.exceptions: tuple[str, ...] = tuple(exceptions)
        # The loaded block's keys that no generated control edits, kept as loaded.
        self._unowned: dict[str, Any] = {}
        # Why the scene's camera does not use each key path, as last shown.
        self._unavailable: dict[str, str] = {}
        # Whether the scene carries the block while it has no key, as a loaded empty block
        # does until the operator edits it.
        self._kept_empty = False
        self.edited.connect(self._forget_kept_empty)

    def load(self, block: Mapping[str, Any] | None) -> None:
        """Show a scene block's values, every key left out of it unset.

        A key no generated control edits is kept as loaded, so a save carries it.

        Parameters:
            block: The scene's block, or None when it is left out of the scene.
        """
        values: Mapping[str, Any] = block or {}
        self._kept_empty = block is not None and not block
        for key, row in self.rows.items():
            row.load(values.get(key))
        for key, controls in self.nested.items():
            inner = values.get(key)
            controls.load(inner if isinstance(inner, Mapping) else None)
        for key, entries in self.lists.items():
            listed = values.get(key)
            listed = None if isinstance(listed, str) else listed
            entries.load(listed if isinstance(listed, Sequence) else None)
        owned = self.rows.keys() | self.nested.keys() | self.lists.keys()
        self._unowned = {key: value for key, value in values.items() if key not in owned}
        self._enable_groups()

    def block(self) -> dict[str, Any]:
        """The block the controls describe: each set key, each nested block that is nonempty or
        was loaded empty, each entry list, and each loaded key that no generated control edits."""
        block = dict(self._unowned)
        for key, row in self.rows.items():
            value = row.value()
            if value is not None:
                block[key] = value
        for key, controls in self.nested.items():
            inner = controls.block()
            if inner or controls._kept_empty:
                block[key] = inner
        for key, entries in self.lists.items():
            listed = entries.entries()
            if listed is not None:
                block[key] = listed
        return block

    def _remove_block(self, controls: 'BlockControls') -> None:
        """Leave a nested block out of the scene, clearing every key in it."""
        controls.load(None)
        self.edited.emit()

    def _forget_kept_empty(self) -> None:
        """Stop carrying a loaded empty block once the operator edits it."""
        self._kept_empty = False

    def show_unset(self, values: Mapping[str, Any] | _Unknown) -> None:
        """Show the renderer's value in each unset row.

        Parameters:
            values: The renderer's value of each key that it can say, with a mapping or
                :data:`UNKNOWN` for a nested block; a key missing here shows its declared
                default, or a blank for a key without one.  :data:`UNKNOWN` in place of
                the mapping blanks every row.
        """
        known: Mapping[str, Any] = {} if values is UNKNOWN else values
        for key, row in self.rows.items():
            row.show_unset(UNKNOWN if values is UNKNOWN else known.get(key))
        for key, controls in self.nested.items():
            inner = UNKNOWN if values is UNKNOWN else known.get(key)
            controls.show_unset(inner if isinstance(inner, Mapping) or inner is UNKNOWN else {})

    def show_refused(self) -> None:
        """Show every unset row as a refused scene leaves it: the declared default, or a
        blank for a key without one."""
        for row in self.rows.values():
            row.show_refused()
        for controls in self.nested.values():
            controls.show_refused()

    def set_choices(
        self,
        choices: Mapping[str, Sequence[Any]],
        unusable: Mapping[str, Mapping[Any, str]] | None = None,
    ) -> None:
        """Offer each choice key the camera's values.

        Parameters:
            choices: The values each choice key offers, keyed by its path in the block.
            unusable: For a choice key, why the scene cannot use some of its choices,
                keyed by the choice.
        """
        rows = self.all_rows()
        for path, values in choices.items():
            rows[path].set_choices(values, (unusable or {}).get(path))

    def mark_refused(self, reasons: Mapping[str, str]) -> None:
        """Mark each row and list entry that the validator refuses, and clear the rest.

        Parameters:
            reasons: The validator's message for each refused key path or list entry,
                such as ``'binning'`` or ``'transits[0]'``, relative to the block.
        """
        for key, row in self.rows.items():
            row.show_refusal_mark(reasons.get(key))
        for key, controls in self.nested.items():
            controls.mark_refused(inner_reasons(dict(reasons), key))
        for key, entries in self.lists.items():
            entries.mark_refused(key, reasons)

    def show_unavailable(self, reasons: Mapping[str, str]) -> None:
        """Gray out each key the scene's camera does not use, and enable the rest.

        A nested group whose keys are all grayed out and unset is grayed out whole.

        Parameters:
            reasons: Why the camera does not use each such key, keyed by its path in
                the block.
        """
        self._unavailable = dict(reasons)
        for path, row in self.all_rows().items():
            row.show_unavailable(reasons.get(path))
        self._enable_groups()

    def _has_lists(self) -> bool:
        """Whether the block or any nested block has an entry list."""
        return bool(self.lists) or any(nested._has_lists() for nested in self.nested.values())

    def _enable_groups(self) -> None:
        """Gray out each nested group whose keys are all unused by the camera and unset."""
        for key, controls in self.nested.items():
            rows = controls.all_rows().values()
            unused = not controls._has_lists() and all(
                row.unavailable is not None and not row.is_set() for row in rows
            )
            group = self._groups[key]
            # A retained empty block keeps its group enabled so that its button can remove it.
            group.setEnabled(not unused or controls._kept_empty)
            reasons = sorted({row.unavailable for row in rows if row.unavailable is not None})
            note = '\n\n'.join(reasons) + '\n\n' if unused else ''
            group.setToolTip(note + self._group_tips[key])
            controls._enable_groups()

    def all_rows(self) -> dict[str, FieldRow]:
        """Every row, nested ones included, keyed by its dotted path within the block."""
        rows = dict(self.rows)
        for key, controls in self.nested.items():
            rows.update({f'{key}.{path}': row for path, row in controls.all_rows().items()})
        return rows


class EntryList(QWidget):
    """The entries of a list of typed blocks: a group of generated rows per entry.

    Each entry has a button that removes it, and the list a button that adds an entry
    with every key unset, or with the values of :attr:`new_entry`.  The scene carries the
    list while it has an entry, and an empty list loaded from a scene is kept until the
    operator edits the list.

    Parameters:
        entry: The typed block of one entry.
    """

    #: Emitted when the operator adds, removes, or edits an entry.
    edited = pyqtSignal()

    def __init__(self, entry: type) -> None:
        """Build the empty list and its add button."""
        super().__init__()
        self._entry = entry
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._entries_layout = QVBoxLayout()
        layout.addLayout(self._entries_layout)
        self.add_button = QPushButton('Add entry')
        self.add_button.clicked.connect(self._on_add)
        layout.addWidget(self.add_button)
        # Each entry's group and controls, in list order.
        self._groups: list[QGroupBox] = []
        #: Each entry's controls, in list order.
        self.entry_controls: list[BlockControls] = []
        #: Each entry's remove button, in list order.
        self.remove_buttons: list[QPushButton] = []
        # Whether the scene carries the list while it is empty.
        self._kept_empty = False
        #: The values of an entry that the add button appends, or None for an entry with
        #: every key unset; a panel sets them for an entry that needs a key to be valid.
        self.new_entry: Mapping[str, Any] | None = None

    def load(self, entries: Sequence[Any] | None) -> None:
        """Show a scene's entries, replacing the ones shown.

        Parameters:
            entries: The scene's list, or None when it is left out of the scene.
        """
        while self._groups:
            self._remove_at(len(self._groups) - 1, renumber=False)
        self._kept_empty = entries is not None
        for entry in entries or ():
            self._append(entry if isinstance(entry, Mapping) else None)

    def entries(self) -> list[dict[str, Any]] | None:
        """The list the entries describe, or None when the scene leaves it out."""
        if not self.entry_controls and not self._kept_empty:
            return None
        return [controls.block() for controls in self.entry_controls]

    def _append(self, values: Mapping[str, Any] | None) -> None:
        """Add an entry showing ``values`` at the end of the list."""
        controls = BlockControls(self._entry)
        controls.load(values)
        controls.edited.connect(self.edited)
        group = QGroupBox()
        layout = QVBoxLayout(group)
        layout.addWidget(controls)
        remove = QPushButton('Remove entry')
        remove.clicked.connect(lambda _checked=False, box=group: self._on_remove(box))
        layout.addWidget(remove)
        self._entries_layout.addWidget(group)
        self._groups.append(group)
        self.entry_controls.append(controls)
        self.remove_buttons.append(remove)
        group.setTitle(f'Entry {len(self._groups)}')

    def _remove_at(self, index: int, *, renumber: bool = True) -> None:
        """Remove and delete the entry at ``index``.

        Parameters:
            index: The entry's position in the list.
            renumber: Whether to number the remaining entries again.
        """
        group = self._groups.pop(index)
        self.entry_controls.pop(index)
        self.remove_buttons.pop(index)
        self._entries_layout.removeWidget(group)
        # Hidden at once: Qt deletes the group only when control returns to its event loop.
        group.hide()
        group.deleteLater()
        if renumber:
            for number, box in enumerate(self._groups, start=1):
                box.setTitle(f'Entry {number}')

    def mark_refused(self, key: str, reasons: Mapping[str, str]) -> None:
        """Mark each entry and row of the list that the validator refuses.

        Parameters:
            key: The list's key in its block.
            reasons: The validator's messages, by key path relative to the block.
        """
        for number, (group, controls) in enumerate(
            zip(self._groups, self.entry_controls, strict=True)
        ):
            entry = f'{key}[{number}]'
            reason = reasons.get(entry)
            group.setStyleSheet('' if reason is None else 'QGroupBox { color: #c62828; }')
            group.setToolTip('' if reason is None else f'Refused: {reason}')
            controls.mark_refused(inner_reasons(dict(reasons), entry))

    def _on_add(self) -> None:
        """Add an entry showing :attr:`new_entry`."""
        self._append(self.new_entry)
        self.edited.emit()

    def _on_remove(self, group: QGroupBox) -> None:
        """Remove an entry; removing the last one leaves the list out of the scene."""
        self._remove_at(self._groups.index(group))
        self._kept_empty = False
        self.edited.emit()


class ScenePanel(Protocol):
    """The editor's controls for one block of the scene."""

    @property
    def widget(self) -> QWidget:
        """The panel's top widget, which the window places."""

    def load(self, scene: Mapping[str, Any]) -> None:
        """Show a scene's values in the panel's controls.

        Parameters:
            scene: The whole scene mapping.
        """

    def save(self, scene: dict[str, Any]) -> None:
        """Write the panel's block into a scene mapping, removing it when empty.

        Parameters:
            scene: The whole scene mapping, changed in place.
        """

    def show_effective(self, scene: Mapping[str, Any]) -> None:
        """Show, for each key left out of the scene, the value used by the renderer.

        Parameters:
            scene: The whole scene mapping, which validation accepts.
        """

    def show_refusal(self, error: SimSceneValidationError | None) -> None:
        """Show the lines of a refusal that concern the panel's block.

        Parameters:
            error: Why validation refuses the scene, or None when it accepts it.
        """


#: Returns the values a choice key offers, for the scene being edited.
ChoiceSource = Callable[[Mapping[str, Any]], Sequence[Any]]


class BlockPanel:
    """A scene panel for one top-level block, its controls generated from the field table.

    Parameters:
        key: The block's scene key, such as ``'noise'``.
        block: The block's typed dataclass.
        effective: Returns, for a scene validation accepts, the renderer's value of
            each key of the block that it can say.
        scene: Returns the scene being edited, read when the operator checks a row so
            the row takes the renderer's value for the scene as it is now.
        on_edit: Called with the panel after each edit of its controls.
        title: The panel's group title; the key when None.
        choices: For each key whose values come from the scene's camera, returns the
            values it offers; the key's row lists them.
        unavailable: Returns, for a scene validation accepts, why the scene does not
            use each such key, given its camera or its other keys, keyed by its path in
            the block.
        flags: The key paths that are written true or left out.
        related_refusals: Whether the panel also shows a refusal line about a key
            outside the block whose reason refers to the block's key, such as a rule that
            makes another block's key required while this block is set.
        unusable_choices: Returns, for a scene, why it cannot use some of the choices of
            a choice key, keyed by the key's path and then by the choice; the key's menu
            grays those choices.
    """

    def __init__(
        self,
        key: str,
        block: type,
        *,
        effective: Callable[[Mapping[str, Any]], Mapping[str, Any]],
        scene: Callable[[], dict[str, Any]],
        on_edit: Callable[['BlockPanel'], None],
        title: str | None = None,
        choices: Mapping[str, ChoiceSource] | None = None,
        unavailable: Callable[[Mapping[str, Any]], Mapping[str, str]] | None = None,
        flags: Collection[str] = (),
        related_refusals: bool = False,
        unusable_choices: Callable[[Mapping[str, Any]], Mapping[str, Mapping[Any, str]]]
        | None = None,
    ) -> None:
        """Build the panel's group, its generated controls, and its refusal line."""
        self.key = key
        self._unusable_choices = unusable_choices
        self._effective = effective
        self._scene = scene
        self._choices = dict(choices or {})
        self._unavailable = unavailable
        self._related_refusals = related_refusals
        self._group = QGroupBox(title or key)
        self.controls = self._build_controls(block, flags)
        #: The lines of a refusal that concern the block, hidden while there are none.
        self.refusal = QLabel()
        self.refusal.setWordWrap(True)
        self.refusal.setStyleSheet('color: #c62828;')
        self.refusal.hide()
        layout = QVBoxLayout(self._group)
        layout.addWidget(self.controls)
        layout.addWidget(self.refusal)
        self.controls.edited.connect(lambda: on_edit(self))
        for row in self.controls.all_rows().values():
            row.before_set = self._refresh

    def _build_controls(self, block: type, flags: Collection[str]) -> BlockControls:
        """The panel's generated controls: a row or group for every key of the block.

        Parameters:
            block: The block's typed dataclass.
            flags: The key paths that are written true or left out.
        """
        return BlockControls(block, choice_keys=self._choices.keys(), flag_keys=flags)

    def _concerns(self, path: str) -> bool:
        """Whether a refused key path lies inside the panel's block."""
        return path == self.key or path.startswith(f'{self.key}.')

    def _refresh(self) -> None:
        """Show the renderer's values for the scene as it is now, if validation accepts it.

        An edit elsewhere, such as turning on the camera's noise, changes those values
        before the debounced redraw would show them.
        """
        scene = self._scene()
        try:
            validate_scene(scene)
        except SimSceneValidationError:
            self.show_refused()
            return
        self.show_effective(scene)

    def show_refused(self) -> None:
        """Show each unset row as a refused scene leaves it."""
        self.controls.show_refused()

    def _offer_choices(self, scene: Mapping[str, Any]) -> None:
        """List, in each choice key's row, the values the scene's camera offers."""
        self.controls.set_choices(
            {path: source(scene) for path, source in self._choices.items()},
            self._unusable_choices(scene) if self._unusable_choices else None,
        )

    @property
    def widget(self) -> QWidget:
        """The panel's group box."""
        return self._group

    def load(self, scene: Mapping[str, Any]) -> None:
        """Show the scene's block in the controls."""
        self._offer_choices(scene)
        block = scene.get(self.key)
        self.controls.load(block if isinstance(block, Mapping) else None)

    def save(self, scene: dict[str, Any]) -> None:
        """Write the block into the scene, or remove it when every key is unset."""
        block = self.controls.block()
        if block:
            scene[self.key] = block
        else:
            scene.pop(self.key, None)

    def show_effective(self, scene: Mapping[str, Any]) -> None:
        """Show the camera's choices, the renderer's value of each unset key, and which
        keys the camera does not use."""
        self._offer_choices(scene)
        self.controls.show_unset(self._effective(scene))
        if self._unavailable is not None:
            self.controls.show_unavailable(self._unavailable(scene))

    def show_refusal(self, error: SimSceneValidationError | None) -> None:
        """Show each line of a refusal about a key of the block.

        A validation line reads ``<source>: <block>.<key>: <reason>``; the panel shows
        the part after the source.  Choice keys follow the scene's camera even while the
        scene is refused, so a camera change lists the new camera's values.
        """
        lines: list[str] = []
        if error is not None:
            self._offer_choices(self._scene())
            self.show_refused()
            for line in str(error).splitlines():
                _, _, rest = line.partition(': ')
                path, _, reason = rest.partition(': ')
                named = self._related_refusals and re.search(rf'\b{self.key}\b', reason)
                if self._concerns(path) or named:
                    lines.append(rest)
        self.refusal.setText('\n'.join(lines))
        self.refusal.setVisible(bool(lines))
        rows = self.controls.all_rows()
        self.controls.mark_refused(refusal_reasons(error, prefix=self.key, rows=rows.keys()))


class TopLevelPanel(BlockPanel):
    """A scene panel for a few scalar keys at the top level of the scene.

    Parameters:
        keys: The top-level keys that the panel edits.
        effective: Returns, for a scene validation accepts, the renderer's value of
            each key that it can say.
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.
        title: The panel's group title.
        choices: For each key whose values the panel offers, returns those values; the
            key's row lists them.
    """

    def __init__(
        self,
        keys: Collection[str],
        *,
        effective: Callable[[Mapping[str, Any]], Mapping[str, Any]],
        scene: Callable[[], dict[str, Any]],
        on_edit: Callable[['BlockPanel'], None],
        title: str,
        choices: Mapping[str, ChoiceSource] | None = None,
    ) -> None:
        """Build the panel's group with a row for each key."""
        self.keys = tuple(keys)
        super().__init__(
            '',
            Scene,
            effective=effective,
            scene=scene,
            on_edit=on_edit,
            title=title,
            choices=choices,
        )

    def _build_controls(self, block: type, flags: Collection[str]) -> BlockControls:
        """A row for each of the panel's keys."""
        return BlockControls(block, keys=self.keys, choice_keys=self._choices.keys())

    def _concerns(self, path: str) -> bool:
        """Whether a refused key path is one of the panel's keys."""
        return path in self.keys

    def load(self, scene: Mapping[str, Any]) -> None:
        """Show the scene's values of the panel's keys."""
        self._offer_choices(scene)
        self.controls.load({key: scene[key] for key in self.keys if key in scene})

    def save(self, scene: dict[str, Any]) -> None:
        """Write each set key into the scene, and remove each unset one."""
        block = self.controls.block()
        for key in self.keys:
            if key in block:
                scene[key] = block[key]
            else:
                scene.pop(key, None)


def limit_row(row: FieldRow, *, low: float | None = None, high: float | None = None) -> None:
    """Narrow a number row's limits to a bound set by another key, as a rule requires.

    The limits keep the value shown by the row, so a value that the rule refuses stays
    shown and validation reports it.  A bound of None restores the row's own limit.

    Parameters:
        row: A row whose value control holds a float.
        low: The smallest value that the rule accepts, or None.
        high: The largest value that the rule accepts, or None.
    """
    box = typing.cast(QDoubleSpinBox, row.editor)
    value = box.value()
    minimum = row.control.minimum if low is None else max(row.control.minimum, min(low, value))
    maximum = row.control.maximum if high is None else min(row.control.maximum, max(high, value))
    # Signals stay blocked: the new limits hold the value, so the box keeps it.
    box.blockSignals(True)
    box.setRange(minimum, maximum)
    box.blockSignals(False)
    row.show_current()
