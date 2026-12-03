"""Scene panels: each owns the editor's controls for one block of the scene.

A scene panel builds its widgets, loads them from a scene mapping, writes its block
back into a scene mapping, and shows, for each key left out of the scene, the value
used by the renderer.  The window talks to a panel only through :class:`ScenePanel`.

A flat block's controls are generated from the typed scene's field table
(:mod:`spindoctor.sim.scene.declare`).  :func:`field_control` reads a field's type,
range, declared default, description, label, and editor hint, and
:class:`BlockControls` builds one :class:`FieldRow` per field.  A row pairs a check box
that says whether the scene sets the key with the control for its value.  An unchecked
row leaves the key out of the scene and shows, disabled, the value used by the renderer.
Checking the box writes that value, and unchecking it removes the key again.  A field
that holds a typed block gets a nested group of rows, and the scene carries the nested
block only while one of its keys is set.  A field whose type no generated control
edits, such as a list of mappings, is listed in :attr:`BlockControls.exceptions`, and
the panel that owns the block hand-writes its control or documents it as set in YAML
only.

A control's range is the field's own range, narrowed by the editor hint when the
field declares one, so no control produces a value that validation refuses.  A key
whose values come from the camera, such as a gain state or a filter, offers a list of
the camera's choices.  A key that the scene's camera does not use is grayed out, with
the reason in its tooltip, and a cross-field rule that refuses the block shows the
validator's message in the panel.
"""

import dataclasses
import re
import types
import typing
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal, Protocol

from pydantic import AfterValidator
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtGui import QValidator
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from spindoctor.schema import NonNeg, NonNegInt, Positive, PositiveInt, Unit
from spindoctor.sim.scene.declare import (
    EditorHint,
    FieldDeclaration,
    FloatWithin,
    IntWithin,
    declaration_of,
    editor_label,
)
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.validate import validate_scene

__all__ = [
    'BlockControls',
    'BlockPanel',
    'FieldControl',
    'FieldRow',
    'NumberBox',
    'ScenePanel',
    'field_control',
    'number_text',
]

#: The kinds of generated control: a check box, a list of choices, a number, a whole
#: number, or a line of text.
ControlKind = Literal['bool', 'choice', 'float', 'int', 'text']

# The decimal places of a number control unless its field's hint states its decimals
# or a step.  A control shows a value with its trailing zeros dropped, so these set only the
# finest value it holds.
_DEFAULT_DECIMALS = 4
# The limit of a number control on a side left unlimited by its field.
_UNLIMITED_FLOAT = 1.0e9
# The limit of a whole-number control on a side left unlimited by its field: the
# largest value a Qt spin box holds.
_UNLIMITED_INT = 2**31 - 1
# A nonzero value smaller than this is shown in scientific notation.
_SCIENTIFIC_BELOW = 1.0e-3
# The text a number control accepts while the operator types it: a decimal number,
# possibly unfinished, with an optional exponent.
_NUMBER_TYPING = re.compile(r'[+-]?(\d+\.?\d*|\.\d*)?([eE][+-]?\d*)?')


@dataclass(frozen=True)
class _Bounds:
    """A closed or open range a field's validators allow.

    Parameters:
        low: The lower bound, or None for no lower limit.
        high: The upper bound, or None for no upper limit.
        low_open: Whether ``low`` itself lies outside the range.
        high_open: Whether ``high`` itself lies outside the range.
    """

    low: float | None = None
    high: float | None = None
    low_open: bool = False
    high_open: bool = False

    def narrowed(self, other: '_Bounds') -> '_Bounds':
        """The range that lies inside both this one and ``other``."""
        low, low_open = self.low, self.low_open
        if other.low is not None and (low is None or other.low >= low):
            low_open = other.low_open or (other.low == low and low_open)
            low = other.low
        high, high_open = self.high, self.high_open
        if other.high is not None and (high is None or other.high <= high):
            high_open = other.high_open or (other.high == high and high_open)
            high = other.high
        return _Bounds(low, high, low_open, high_open)


def _validator_of(alias: Any) -> Any:
    """The range validator a schema alias such as ``Positive`` ends with."""
    return typing.get_args(alias)[-1]


# The range each of the schema's named range types allows, matched by its validator.
_NAMED_RANGES: tuple[tuple[Any, _Bounds], ...] = (
    (_validator_of(Positive), _Bounds(0.0, None, low_open=True)),
    (_validator_of(NonNeg), _Bounds(0.0)),
    (_validator_of(Unit), _Bounds(0.0, 1.0)),
    (_validator_of(PositiveInt), _Bounds(1)),
    (_validator_of(NonNegInt), _Bounds(0)),
)


def _bounds_of(extras: tuple[Any, ...]) -> _Bounds:
    """The range a field's validators allow, from its ``Annotated`` extras."""
    bounds = _Bounds()
    for extra in extras:
        if not isinstance(extra, AfterValidator):
            continue
        check = extra.func
        if isinstance(check, FloatWithin):
            bounds = bounds.narrowed(
                _Bounds(check.low, check.high, check.low_open, check.high_open)
            )
        elif isinstance(check, IntWithin):
            bounds = bounds.narrowed(_Bounds(check.low, check.high))
        else:
            for validator, named in _NAMED_RANGES:
                if extra == validator:
                    bounds = bounds.narrowed(named)
    return bounds


@dataclass(frozen=True)
class FieldControl:
    """How the editor edits one scene key, read from the key's field.

    Parameters:
        key: The scene key.
        kind: The kind of control.
        declaration: The field's declaration: its description, default, and hint.
        label: The row's label, with the key's unit.
        choices: The values a ``choice`` control offers; a panel whose choices come
            from the scene's camera replaces them.
        minimum: The smallest value a number control offers.
        maximum: The largest value a number control offers.
        decimals: The decimal places of the finest value a ``float`` control holds.
        step: The step of a number control, or None for Qt's default.
    """

    key: str
    kind: ControlKind
    declaration: FieldDeclaration
    label: str
    choices: tuple[Any, ...] = ()
    minimum: float = 0.0
    maximum: float = 0.0
    decimals: int = _DEFAULT_DECIMALS
    step: float | None = None

    @property
    def absent_text(self) -> str:
        """What a scene that leaves the key out gets, in words."""
        declared = self.declaration
        if declared.when_absent is not None:
            return declared.when_absent
        return str(declared.default)

    @property
    def tooltip(self) -> str:
        """The control's tooltip: the key, its meaning, and what leaving it out gives."""
        return f'{self.key}: {self.declaration.description}\n\nWhen unset: {self.absent_text}.'

    @property
    def fallback(self) -> Any:
        """The value an unset control shows when the renderer's value is unknown."""
        default = self.declaration.default
        if default is not None:
            return default
        if self.kind == 'choice':
            return self.choices[0] if self.choices else None
        if self.kind == 'bool':
            return False
        if self.kind == 'text':
            return ''
        return self.minimum


def _inside(value: float, bound: float, *, open_bound: bool, above: bool) -> bool:
    """Whether ``value`` lies on the allowed side of ``bound``.

    A grid value is the correctly rounded quotient of two integers, so it equals a bound
    written with the same digits and the comparison is exact.

    Parameters:
        value: The candidate value.
        bound: The bound.
        open_bound: Whether the bound itself is outside the range.
        above: Whether the allowed side is above the bound (a lower bound).
    """
    if value == bound:
        return not open_bound
    return value > bound if above else value < bound


def _number_limits(
    bounds: _Bounds, hint: EditorHint | None, *, steps: int, unlimited: float
) -> tuple[float, float]:
    """A number control's minimum and maximum: the field's range, narrowed by its hint.

    A spin box rounds its limits to the step that it shows, so each limit is the first or last
    value on that grid that lies inside the range, honoring an open bound.

    Parameters:
        bounds: The range the field's validators allow.
        hint: The field's editor hint, if it declares one.
        steps: How many of the control's smallest steps make one unit.
        unlimited: The limit used on a side that the range and the hint both leave open.

    Returns:
        The minimum and the maximum.
    """
    if hint is not None:
        bounds = bounds.narrowed(_Bounds(hint.minimum, hint.maximum))
    low, high = -unlimited, unlimited
    if bounds.low is not None:
        index = round(bounds.low * steps)
        if not _inside(index / steps, bounds.low, open_bound=bounds.low_open, above=True):
            index += 1
        low = index / steps
    if bounds.high is not None:
        index = round(bounds.high * steps)
        if not _inside(index / steps, bounds.high, open_bound=bounds.high_open, above=False):
            index -= 1
        high = index / steps
    return low, high


def field_control(item: dataclasses.Field[Any], annotation: Any) -> FieldControl | None:
    """How the editor edits a scalar scene field, or None if a generated control cannot edit it.

    Parameters:
        item: The field of a typed scene block.
        annotation: The field's resolved annotation, with its extras.

    Returns:
        The control, or None for a field that holds a typed block, a list, a mapping, or
        a union of types, and for a number whose range is too narrow for the control's
        precision, such as a range narrower than its smallest step.
    """
    declared = declaration_of(item)
    label = editor_label(item)
    base = annotation
    if typing.get_origin(base) in (typing.Union, types.UnionType):
        members = [member for member in typing.get_args(base) if member is not type(None)]
        if len(members) != 1:
            return None
        base = members[0]
    extras: tuple[Any, ...] = ()
    if typing.get_origin(base) is typing.Annotated:
        extras = tuple(base.__metadata__)
        base = typing.get_args(base)[0]
    if typing.get_origin(base) is Literal:
        return FieldControl(item.name, 'choice', declared, label, choices=typing.get_args(base))
    if base is bool:
        return FieldControl(item.name, 'bool', declared, label)
    if base is str:
        # A string with its own check, such as a non-empty one, needs a hand-written
        # control that can refuse what the check refuses.
        if any(isinstance(extra, AfterValidator) for extra in extras):
            return None
        return FieldControl(item.name, 'text', declared, label)
    hint = declared.editor
    bounds = _bounds_of(extras)
    step = None if hint is None else hint.step
    if base is int:
        low, high = _number_limits(bounds, hint, steps=1, unlimited=_UNLIMITED_INT)
        if low > high:
            return None
        return FieldControl(item.name, 'int', declared, label, minimum=low, maximum=high, step=step)
    if base is float:
        decimals = _decimals_of(hint)
        low, high = _number_limits(bounds, hint, steps=10**decimals, unlimited=_UNLIMITED_FLOAT)
        # A range narrower than the smallest step leaves the control unable to show any value.
        if low > high:
            return None
        return FieldControl(
            item.name,
            'float',
            declared,
            label,
            minimum=low,
            maximum=high,
            decimals=decimals,
            step=step,
        )
    return None


def _decimals_of(hint: EditorHint | None) -> int:
    """The decimal places of the finest value a number control holds.

    The hint's decimals when it declares them, else as many as its step has, so a step
    of 0.05 gives 2, else :data:`_DEFAULT_DECIMALS`.
    """
    if hint is None:
        return _DEFAULT_DECIMALS
    if hint.decimals is not None:
        return hint.decimals
    if hint.step is not None:
        exponent = Decimal(repr(hint.step)).normalize().as_tuple().exponent
        return max(0, -int(exponent))
    return _DEFAULT_DECIMALS


def number_text(value: float, decimals: int) -> str:
    """A number control's text for a value: trailing zeros dropped, tiny values in
    scientific notation.

    A value rounded to ``decimals`` places loses its trailing zeros, so ``6.0`` reads
    ``6`` and ``0.40`` reads ``0.4``.  A nonzero value smaller than 0.001 reads as a
    mantissa and a power of ten, such as ``2e-5``.

    Parameters:
        value: The value.
        decimals: The decimal places of the finest value the control holds.

    Returns:
        The text.
    """
    if value != 0.0 and abs(value) < _SCIENTIFIC_BELOW:
        # The mantissa keeps every digit held by the control, so the text reads back as
        # the same value.
        power = int(f'{value:e}'.split('e')[1])
        mantissa, exponent = f'{value:.{max(0, decimals + power)}e}'.split('e')
        if '.' in mantissa:
            mantissa = mantissa.rstrip('0').rstrip('.')
        return f'{mantissa}e{int(exponent)}'
    text = f'{value:.{decimals}f}'
    if '.' in text:
        text = text.rstrip('0').rstrip('.')
    return '0' if text == '-0' else text


class NumberBox(QDoubleSpinBox):
    """A number control that shows values by :func:`number_text` and reads them back.

    It accepts a typed value in scientific notation, such as ``2e-5``.
    """

    def textFromValue(self, value: float) -> str:
        """The text for ``value``."""
        return number_text(value, self.decimals())

    def valueFromText(self, text: str | None) -> float:
        """The value ``text`` writes, or the minimum for text that is not a number.

        Text that is the display of the current value reads back as that value, so a
        Return press after focus loss keeps the typed digits that the display rounds.
        """
        if text == self.textFromValue(self.value()):
            return self.value()
        try:
            return float(text or '')
        except ValueError:
            return self.minimum()

    def validate(self, text: str | None, pos: int) -> tuple[QValidator.State, str, int]:
        """Accept a number inside the range; let unfinished typing through.

        Parameters:
            text: The text in the box.
            pos: The cursor position.
        """
        text = text or ''
        if not _NUMBER_TYPING.fullmatch(text):
            return QValidator.State.Invalid, text, pos
        try:
            value = float(text)
        except ValueError:
            return QValidator.State.Intermediate, text, pos
        if self.minimum() <= value <= self.maximum():
            return QValidator.State.Acceptable, text, pos
        return QValidator.State.Intermediate, text, pos


def _nested_block(annotation: Any) -> type | None:
    """The typed block an optional field holds, or None for any other field."""
    if typing.get_origin(annotation) not in (typing.Union, types.UnionType):
        return None
    members = [member for member in typing.get_args(annotation) if member is not type(None)]
    if len(members) == 1 and dataclasses.is_dataclass(members[0]):
        return typing.cast(type, members[0])
    return None


ValueEditor = QCheckBox | QComboBox | QDoubleSpinBox | QSpinBox | QLineEdit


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
        # The values offered by a choice control, in the order that it lists them.
        self._choices: list[Any] = list(control.choices)
        self._offered: list[Any] = list(control.choices)
        self.editor = self._build_editor()
        layout.addWidget(self.set_check)
        layout.addWidget(self.editor, stretch=1)
        self._unset_value: Any = control.fallback
        # The value the scene loaded for the key, until the operator edits the row.
        self._loaded: Any = None
        # Why the scene's camera does not use the key, or None when it does.
        self._unavailable: str | None = None
        #: Called as the operator checks the box, before the row takes the renderer's
        #: value, so the owning panel can bring that value up to date.
        self.before_set: Callable[[], None] | None = None
        self.load(None)
        self.set_check.toggled.connect(self._on_set_toggled)

    def _build_editor(self) -> ValueEditor:
        """Build the value control the field's kind calls for, wired to :attr:`edited`."""
        control = self.control
        editor: ValueEditor
        if control.kind == 'bool':
            editor = QCheckBox('on')
            editor.toggled.connect(self._on_value_edited)
        elif control.kind == 'choice':
            editor = QComboBox()
            editor.addItems([str(choice) for choice in self._choices])
            editor.setPlaceholderText(control.absent_text)
            editor.currentIndexChanged.connect(self._on_value_edited)
        elif control.kind == 'text':
            editor = QLineEdit()
            editor.editingFinished.connect(self._on_value_edited)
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
        return editor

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
        finer than the control shows survives a save.
        """
        if not self.is_set():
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
        if isinstance(editor, QSpinBox):
            return int(editor.value())
        return float(editor.value())

    def _show(self, value: Any) -> None:
        """Put ``value`` in the value control without emitting :attr:`edited`.

        A choice control shows None as its placeholder, and lists a value outside its
        choices, so the row shows what the scene says and validation reports it.
        """
        editor = self.editor
        editor.blockSignals(True)
        if isinstance(editor, QCheckBox):
            editor.setChecked(bool(value))
        elif isinstance(editor, QComboBox):
            if value is not None and value not in self._choices and not self.is_set():
                value = None
            if value is not None and value not in self._choices:
                self._choices.append(value)
                editor.addItem(str(value))
            editor.setCurrentIndex(-1 if value is None else self._choices.index(value))
        elif isinstance(editor, QLineEdit):
            editor.setText(str(value))
        elif isinstance(editor, QSpinBox):
            editor.setValue(int(value))
        else:
            editor.setValue(float(value))
        editor.blockSignals(False)

    def _refresh_state(self) -> None:
        """Enable the parts of the row that apply, and say in the tooltips why not.

        The value control is enabled while the key is set and the camera uses it.  A
        key the camera does not use is grayed out, but its check box stays enabled while
        the scene sets it, so the operator can remove it.
        """
        available = self._unavailable is None
        self.set_check.setEnabled(available or self.is_set())
        self.editor.setEnabled(available and self.is_set())
        self.label.setEnabled(available)
        note = '' if available else f'{self._unavailable}\n\n'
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
        self._show(self._unset_value if value is None else value)
        self._refresh_state()

    def show_unset(self, value: Any) -> None:
        """Say what the renderer uses for the key while it is left out of the scene.

        Parameters:
            value: The renderer's value, or None when it is unknown, which shows the
                declared default.
        """
        self._unset_value = self.control.fallback if value is None else value
        if not self.is_set():
            self._show(self._unset_value)

    def set_choices(self, choices: Sequence[Any]) -> None:
        """Offer ``choices`` in a choice control, keeping the value that it shows.

        A value set by the scene outside the choices stays listed.  An unset row whose
        renderer's value is outside them shows the placeholder until the renderer's
        value is brought up to date.

        Parameters:
            choices: The values to offer, in order.
        """
        editor = self.editor
        if not isinstance(editor, QComboBox):
            return
        shown = self.value() if self.is_set() else self._unset_value
        self._choices = list(choices)
        self._offered = list(choices)
        editor.blockSignals(True)
        editor.clear()
        editor.addItems([str(choice) for choice in self._choices])
        editor.blockSignals(False)
        if not self.is_set() and shown not in self._choices:
            shown = None
        self._show(shown)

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
        until the operator edits the row.  A choice key whose renderer's value is not
        among its choices, such as an unset filter, takes its first choice.
        """
        if checked:
            if self.before_set is not None:
                self.before_set()
            value = self._unset_value
            if isinstance(self.editor, QComboBox) and value not in self._offered:
                value = self._offered[0] if self._offered else None
            if value is None:
                self.set_check.blockSignals(True)
                self.set_check.setChecked(False)
                self.set_check.blockSignals(False)
                return
            self._loaded = value
            self._show(value)
        else:
            self._loaded = None
            self._show(self._unset_value)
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


class BlockControls(QWidget):
    """The generated controls of one typed scene block: one row per scalar key.

    Parameters:
        block: The typed block's dataclass.
        choice_keys: The key paths whose values come from the scene's camera, each
            edited by a list of choices that the owning panel fills.
    """

    #: Emitted when the operator edits any key of the block.
    edited = pyqtSignal()

    def __init__(self, block: type, *, choice_keys: Collection[str] = ()) -> None:
        """Build a row per scalar field and a nested group per typed-block field."""
        super().__init__()
        form = QFormLayout(self)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.rows: dict[str, FieldRow] = {}
        self.nested: dict[str, BlockControls] = {}
        self._groups: dict[str, QGroupBox] = {}
        # Each nested group's tooltip: its key and the key's meaning.
        self._group_tips: dict[str, str] = {}
        exceptions: list[str] = []
        hints = typing.get_type_hints(block, include_extras=True)
        for item in dataclasses.fields(block):
            control = field_control(item, hints[item.name])
            if control is not None:
                if item.name in choice_keys:
                    control = dataclasses.replace(control, kind='choice', choices=())
                row = FieldRow(control)
                row.edited.connect(self.edited)
                self.rows[item.name] = row
                form.addRow(row.label, row)
                continue
            inner = _nested_block(hints[item.name])
            if inner is None:
                exceptions.append(item.name)
                continue
            prefix = f'{item.name}.'
            controls = BlockControls(
                inner,
                choice_keys=[
                    key.removeprefix(prefix) for key in choice_keys if key.startswith(prefix)
                ],
            )
            controls.edited.connect(self.edited)
            self.nested[item.name] = controls
            group = QGroupBox(editor_label(item))
            self._group_tips[item.name] = f'{item.name}: {declaration_of(item).description}'
            group.setToolTip(self._group_tips[item.name])
            QVBoxLayout(group).addWidget(controls)
            self._groups[item.name] = group
            form.addRow(group)
        #: The keys of the block that no generated control edits.
        self.exceptions: tuple[str, ...] = tuple(exceptions)
        # The loaded block's keys that no generated control edits, kept as loaded.
        self._unowned: dict[str, Any] = {}
        # Why the scene's camera does not use each key path, as last shown.
        self._unavailable: dict[str, str] = {}

    def load(self, block: Mapping[str, Any] | None) -> None:
        """Show a scene block's values, every key left out of it unset.

        A key no generated control edits is kept as loaded, so a save carries it.

        Parameters:
            block: The scene's block, or None when it is left out of the scene.
        """
        values: Mapping[str, Any] = block or {}
        for key, row in self.rows.items():
            row.load(values.get(key))
        for key, controls in self.nested.items():
            inner = values.get(key)
            controls.load(inner if isinstance(inner, Mapping) else None)
        owned = self.rows.keys() | self.nested.keys()
        self._unowned = {key: value for key, value in values.items() if key not in owned}
        self._enable_groups()

    def block(self) -> dict[str, Any]:
        """The block the controls describe: each set key, each nonempty nested block, and
        each loaded key no generated control edits."""
        block = dict(self._unowned)
        for key, row in self.rows.items():
            value = row.value()
            if value is not None:
                block[key] = value
        for key, controls in self.nested.items():
            inner = controls.block()
            if inner:
                block[key] = inner
        return block

    def show_unset(self, values: Mapping[str, Any]) -> None:
        """Show the renderer's value in each unset row.

        Parameters:
            values: The renderer's value of each key that it can say, with a mapping for a
                nested block; a key missing here shows its declared default.
        """
        for key, row in self.rows.items():
            row.show_unset(values.get(key))
        for key, controls in self.nested.items():
            inner = values.get(key)
            controls.show_unset(inner if isinstance(inner, Mapping) else {})

    def set_choices(self, choices: Mapping[str, Sequence[Any]]) -> None:
        """Offer each choice key the camera's values.

        Parameters:
            choices: The values each choice key offers, keyed by its path in the block.
        """
        rows = self.all_rows()
        for path, values in choices.items():
            rows[path].set_choices(values)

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

    def _enable_groups(self) -> None:
        """Gray out each nested group whose keys are all unused by the camera and unset."""
        for key, controls in self.nested.items():
            rows = controls.all_rows().values()
            unused = all(row.unavailable is not None and not row.is_set() for row in rows)
            group = self._groups[key]
            group.setEnabled(not unused)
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
        unavailable: Returns, for a scene validation accepts, why the scene's camera
            does not use each such key, keyed by its path in the block.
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
    ) -> None:
        """Build the panel's group, its generated controls, and its refusal line."""
        self.key = key
        self._effective = effective
        self._scene = scene
        self._choices = dict(choices or {})
        self._unavailable = unavailable
        self._group = QGroupBox(title or key)
        self.controls = BlockControls(block, choice_keys=self._choices.keys())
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

    def _refresh(self) -> None:
        """Show the renderer's values for the scene as it is now, if validation accepts it.

        An edit elsewhere, such as turning on the camera's noise, changes those values
        before the debounced redraw would show them.
        """
        scene = self._scene()
        try:
            validate_scene(scene)
        except SimSceneValidationError:
            return
        self.show_effective(scene)

    def _offer_choices(self, scene: Mapping[str, Any]) -> None:
        """List, in each choice key's row, the values the scene's camera offers."""
        self.controls.set_choices({path: source(scene) for path, source in self._choices.items()})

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
            for line in str(error).splitlines():
                _, _, rest = line.partition(': ')
                if rest.startswith(f'{self.key}.'):
                    lines.append(rest)
        self.refusal.setText('\n'.join(lines))
        self.refusal.setVisible(bool(lines))
