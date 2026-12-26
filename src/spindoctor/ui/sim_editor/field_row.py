"""One row of a scene panel: the check box that sets a key and the control for its value.

A row pairs a check box that says whether the scene sets the key with the control for the
key's value.  An unchecked row leaves the key out of the scene and shows, disabled, the
value used by the renderer; checking the box writes that value, and unchecking it removes
the key again.  A row also shows why a key is grayed out, why the renderer's value is
unknown, and that the validator refuses the key's value, each in its tooltip.

A refusal carries issues, each with the dotted key path at fault and the dotted key paths
that its rule reads (:class:`~spindoctor.sim.scene.errors.SimSceneValidationError`).  Every
panel marks its rows from those issues with :func:`refusal_reasons`, so a row is marked the
same way in every panel.  A row is marked when its key path is the path at fault or one of
the paths read, and it stays editable while it is marked.
"""

import enum
import math
import re
import typing
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QStandardItemModel, QValidator
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QWidget,
)

from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.support.time import utc_to_et
from spindoctor.ui.sim_editor.field_control import FieldControl, ListBox, NanBox, NumberBox

__all__ = [
    'REFUSAL_PREFIX',
    'REFUSED_STYLE',
    'UNKNOWN',
    'FieldRow',
    'UnknownType',
    'ValueEditor',
    'inner_reasons',
    'refusal_reasons',
]


#: The start of a tooltip that gives the validator's reason for refusing a value.
REFUSAL_PREFIX = 'The scene is refused. '

#: The style of a label or group title that belongs to a refused value.
REFUSED_STYLE = 'color: #c62828; font-weight: bold;'


def _relative(path: str, prefix: str) -> str | None:
    """A key path relative to a block, or None when the path is not inside the block.

    Parameters:
        path: A dotted key path in the scene, such as ``'bodies[0].transits[1]'``.
        prefix: The block's path in the scene, such as ``'bodies[0]'``; empty for the
            scene's own top-level keys.

    Returns:
        The path inside the block, such as ``'transits[1]'``; None for a path outside the
        block, or for the block itself.
    """
    if not prefix:
        return path or None
    if path.startswith(f'{prefix}.'):
        return path[len(prefix) + 1 :]
    if path.startswith(f'{prefix}['):
        return path[len(prefix) :]
    return None


def refusal_reasons(error: SimSceneValidationError | None, *, prefix: str) -> dict[str, str]:
    """The reason for each key path inside a block that a refusal is about.

    A key path is about a refusal when it is the key at fault or a key that the rule
    reads, since the operator can change any of them to clear the refusal.

    Parameters:
        error: Why validation refuses the scene, or None when it accepts it.
        prefix: The block's path in the scene, such as ``'detector'`` or ``'bodies[0]'``;
            empty for the scene's own top-level keys.

    Returns:
        The reason of each refused key path or list entry, relative to the block, such as
        ``'binning'`` or ``'transits[0]'``; empty when ``error`` is None.
    """
    reasons: dict[str, str] = {}
    if error is None:
        return reasons
    for issue in error.issues:
        for path in (issue.path, *issue.reads):
            relative = _relative(path, prefix)
            if relative is not None:
                reasons.setdefault(relative, issue.message)
    return reasons


def inner_reasons(reasons: Mapping[str, str], key: str) -> dict[str, str]:
    """The reasons of the paths inside one nested key, relative to it.

    Parameters:
        reasons: Reasons keyed by path relative to a block.
        key: A nested block's key, or a list entry such as ``'transits[0]'``.

    Returns:
        The reasons whose path starts with ``key`` and a dot, with that start removed.
    """
    start = f'{key}.'
    return {
        path[len(start) :]: reason for path, reason in reasons.items() if path.startswith(start)
    }


def _same_number(shown: float, displayed: float | None) -> bool:
    """Whether a number control shows the number it was given, NaN matching NaN.

    Parameters:
        shown: The number the control shows.
        displayed: The number the row last put in the control, or None.
    """
    if displayed is None:
        return False
    return shown == displayed or (math.isnan(shown) and math.isnan(displayed))


#: Seven or eight digits with an optional fraction: the form of a compact ISO date such
#: as ``2008167`` or ``20080615.5``.
_COMPACT_DATE = re.compile(r'[0-9]{7,8}(?:\.[0-9]*)?')


def _reads_as_date(value: Any) -> bool:
    """Whether a value is text accepted by the scene's date parser.

    Parameters:
        value: A value of a number-or-text row.

    Returns:
        True for text read as a date by the parser, a date too long for it included.
    """
    if not isinstance(value, str):
        return False
    try:
        utc_to_et(value)
    except OverflowError:
        return True
    except ValueError:
        return False
    return True


def _number_or_text(text: str, *, point: str = '.', dates_as_text: bool = False) -> float | str:
    """A typed value as a number when the text reads as one, else as the text typed.

    A compact ISO date such as ``20080615`` or ``20080615.5`` also reads as a number; a
    scene file tells the two apart by quoting, and the control follows the form of the
    row's value, as loaded or as last entered. A signed number, and a number of other
    than seven or eight whole digits, is always seconds.

    Parameters:
        text: The text in a number-or-text control.
        point: The locale's decimal point, read as a point before the text is classified.
        dates_as_text: Whether a compact date accepted by the scene's date parser stays
            text, as for a row holding a date.

    Returns:
        The number when the text reads as one, else the text without its surrounding
        blanks; the scene's own check of the key judges the text and gives the reason
        for a refusal.
    """
    typed = text.strip()
    normalized = typed if point == '.' else typed.replace(point, '.')
    if dates_as_text and _COMPACT_DATE.fullmatch(normalized) and _reads_as_date(normalized):
        return normalized
    try:
        return float(normalized)
    except ValueError:
        return typed


ValueEditor = QCheckBox | QComboBox | QDoubleSpinBox | QSpinBox | QLineEdit | ListBox


class UnknownType(enum.Enum):
    """The type of :data:`UNKNOWN`."""

    UNKNOWN = 'unknown'


#: Marks, among a panel's renderer values, a key or nested block whose renderer's value
#: the editor cannot know, such as a PSF key while the render does not apply a PSF.  A key
#: whose panel cannot say its renderer's value, and which lacks a declared default, is
#: unknown as well.
UNKNOWN: typing.Final = UnknownType.UNKNOWN

# The tooltip line of an unset row whose renderer's value the editor cannot know, by the
# key's boundary class: an expected-outcome key is read by the navigation test, and every
# other key by the renderer.
_UNKNOWN_NOTES = {
    'test': (
        'The navigation test works out this value from the rest of the scene. '
        'The value box stays blank while the key is unset.'
    ),
    'render': (
        'The simulator works out this value from the rest of the scene. '
        'The value box stays blank while the key is unset.'
    ),
}

# The tooltip line of an unset row, while the scene is refused, whose value only the
# renderer knows.
_REFUSED_NOTE = (
    'The scene is refused. The simulator cannot report its value for this key. '
    'Check the box to type a value. The scene gets the key when you type one.'
)

# The tooltip line of a set row that waits for the operator to type its value.
_AWAITING_NOTE = 'Type a value for {key}. The scene does not set the key until you do.'

# The tooltip line of an unset row whose renderer's value lies outside the values the row
# can write.
_UNWRITABLE_NOTE = (
    'The simulator uses {value} for {key} while the key is unset. '
    'The value box cannot hold that value and stays blank.'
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
            f'Check this box to set {control.key} in the scene. When the scene leaves the '
            f'key out, it gets {control.absent_text}.'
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
        # Whether the row holds a date, as loaded or as last entered, which a compact date
        # typed into a number-or-text row then follows.
        self._loaded_as_text = False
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
        # Whether the text last typed into the waiting number control was refused.
        self._typed_refused = False
        # The value that a number control showed when the row last drew it.
        self._displayed: float | None = None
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
            # The first click on a blank box turns its partly checked state to checked.
            # That is not a change of its Boolean value, and ``toggled`` is silent.
            editor.stateChanged.connect(self._on_value_edited)
        elif control.kind == 'choice':
            editor = QComboBox()
            editor.addItems([str(choice) for choice in self._choices])
            editor.currentIndexChanged.connect(self._on_value_edited)
        elif control.kind in ('text', 'number_or_text'):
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
        elif control.allows_nan:
            editor = NanBox(control)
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
        self._typed_refused = editor.validate(text, 0)[0] != QValidator.State.Acceptable
        if not self._typed_refused:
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
            if self.control.kind == 'number_or_text':
                return _number_or_text(
                    editor.text(),
                    point=editor.locale().decimalPoint(),
                    dates_as_text=self._loaded_as_text,
                )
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
            # A marker authored as the string NaN shows as NaN.
            editor.setValue(float(value))
            # The control rounds and clamps in its own way.  Its value is the one to
            # compare an edit with.
            self._displayed = editor.value()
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
        if control.allows_nan and (isinstance(value, str) or math.isnan(value)):
            return math.nan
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
        renderer's value is unknown says so first.  A key whose value the validator refuses
        stays enabled while the scene sets it, even when the scene does not use it, so
        that the operator can edit or clear the value.
        """
        available = self._unavailable is None or (self._refusal is not None and self.is_set())
        required = self.control.declaration.required and self.is_set() and available
        self.set_check.setEnabled((available or self.is_set()) and not required)
        self.editor.setEnabled(available and self.is_set() and self.control.kind != 'flag')
        self.label.setEnabled(available)
        note = '' if self._unavailable is None else f'{self._unavailable}\n\n'
        if self._awaiting:
            note = f'{_AWAITING_NOTE.format(key=self.control.key)}\n\n{note}'
        elif not self.is_set() and self._unset_value is None:
            if self._refused:
                blank = _REFUSED_NOTE
            elif self._unwritable is not None:
                blank = _UNWRITABLE_NOTE.format(value=self._unwritable, key=self.control.key)
            else:
                reader = 'test' if self.control.declaration.boundary == 'test' else 'render'
                blank = _UNKNOWN_NOTES[reader]
            note = f'{blank}\n\n{note}'
        if self._refusal is not None:
            note = f'{REFUSAL_PREFIX}{self._refusal}\n\n{note}'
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
        self._loaded_as_text = _reads_as_date(value)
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
                reason = 'The scene sets this value. The camera does not list it.'
            item = model.item(position)
            if item is not None:
                item.setEnabled(reason is None)
                item.setToolTip(reason or '')

    def set_choices(
        self, choices: Sequence[Any], *, unusable: Mapping[Any, str] | None = None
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
        whose renderer's value is not among its usable choices, such as an unset filter,
        takes its first usable choice, or stays unchecked when none is usable, and a flag
        is written true.  While the scene is refused, a key whose value only the renderer
        knows is checked with a blank control, and the key is written once the operator
        types a value.
        """
        if checked:
            if self.before_set is not None:
                self.before_set()
            value = self._unset_value
            if value is None and self._refused and self.control.kind != 'flag':
                # Only the renderer knows the value and the scene is refused: the box is
                # checked and the operator types the value.
                self._awaiting = True
                self._typed_refused = False
                self._loaded = None
                self._loaded_as_text = False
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
            elif isinstance(self.editor, QComboBox) and (
                value not in self._offered or value in self._choice_reasons
            ):
                usable = [choice for choice in self._offered if choice not in self._choice_reasons]
                value = usable[0] if usable else None
            if value is None:
                self.set_check.blockSignals(True)
                self.set_check.setChecked(False)
                self.set_check.blockSignals(False)
                return
            if isinstance(self.editor, QSpinBox):
                value = int(value)
            self._loaded = value
            self._loaded_as_text = _reads_as_date(value)
            self._show(value)
        else:
            self._loaded = None
            self._loaded_as_text = False
            self._awaiting = False
            self._drop_unselected_extras(keep_current=False)
            self._show_unset()
        self._refresh_state()
        self.edited.emit()

    def _on_value_edited(self, *_args: Any) -> None:
        """Pass an edit of a set key on, which replaces the value loaded for it."""
        if not self.is_set():
            return
        if self._awaiting and self._typed_refused:
            # Return on a refused entry makes Qt restore the earlier number and report it
            # as a change.  The row keeps waiting for a number that the control accepts.
            self._typed_refused = False
            self._show_blank()
            return
        if self._awaiting and isinstance(self.editor, ListBox) and not self.editor.is_complete():
            # A list stays pending until every blank item has its own input, since
            # the items not typed yet still hold the numbers the blank replaced.
            return
        self._awaiting = False
        self._drop_unselected_extras()
        editor = self.editor
        if isinstance(editor, QCheckBox) and editor.isTristate():
            # The blank box has made its choice.  The next click sets false.
            editor.blockSignals(True)
            editor.setTristate(False)
            editor.blockSignals(False)
        if (
            isinstance(editor, QDoubleSpinBox)
            and isinstance(self._loaded, float | int | str)
            and _same_number(editor.value(), self._displayed)
        ):
            # Return pressed without a change re-emits the value, which must not
            # replace the loaded digits that the control rounds or clamps.
            return
        if (
            isinstance(editor, QLineEdit)
            and self._loaded is not None
            and self.control.kind == 'number_or_text'
            and editor.text() == str(self._loaded)
        ):
            # Return pressed without a change keeps the loaded value in the author's form.
            return
        if self.control.kind == 'number_or_text' and isinstance(editor, QLineEdit):
            self._loaded_as_text = _reads_as_date(self._shown_value())
            # Setting the text clears the box's undo history, so an undo cannot bring back
            # text whose form the row has stopped following.
            editor.blockSignals(True)
            editor.setText(editor.text())
            editor.blockSignals(False)
        self._loaded = None
        self.edited.emit()
