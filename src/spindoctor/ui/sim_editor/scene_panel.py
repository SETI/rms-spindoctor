"""Scene panels: each owns the editor's controls for one block of the scene.

A scene panel builds its widgets, loads them from a scene mapping, writes its block
back into a scene mapping, and shows, for each key the scene leaves out, the value
the renderer will use.  The window talks to a panel only through
:class:`ScenePanel`.

A flat block's controls are generated from the typed scene's field table
(:mod:`spindoctor.sim.scene.declare`).  :func:`field_control` reads a field's type,
range, declared default, description, and editor hint, and :class:`BlockControls`
builds one :class:`FieldRow` per field.  A row pairs a check box that says whether
the scene sets the key with the control for its value.  An unchecked row leaves the
key out of the scene and shows, disabled, the value the renderer will use for it.
Checking the box writes that value, and unchecking it removes the key again.  A field
that holds a typed block gets a nested group of rows, and the scene carries the
nested block only while one of its keys is set.  A field whose type no generated
control edits, such as a list of mappings, is listed in
:attr:`BlockControls.exceptions`, and the panel that owns the block hand-writes its
control or documents it as set in YAML only.

A control's range is the field's own range, narrowed by the editor hint when the
field declares one, so no control produces a value that validation refuses.
"""

import dataclasses
import math
import types
import typing
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pydantic import AfterValidator
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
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
)
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.validate import validate_scene

__all__ = [
    'BlockControls',
    'BlockPanel',
    'FieldControl',
    'FieldRow',
    'ScenePanel',
    'field_control',
]

#: The kinds of generated control: a check box, a list of choices, a number, a whole
#: number, or a line of text.
ControlKind = Literal['bool', 'choice', 'float', 'int', 'text']

# The decimal places of a number control whose field declares no editor hint.
_DEFAULT_DECIMALS = 4
# The limit of a number control on a side its field leaves unlimited.
_UNLIMITED_FLOAT = 1.0e9
# The limit of a whole-number control on a side its field leaves unlimited: the
# largest value a Qt spin box holds.
_UNLIMITED_INT = 2**31 - 1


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
        choices: The values a ``choice`` control offers.
        minimum: The smallest value a number control offers.
        maximum: The largest value a number control offers.
        decimals: The decimal places a ``float`` control shows.
        step: The step of a number control, or None for Qt's default.
    """

    key: str
    kind: ControlKind
    declaration: FieldDeclaration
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
        """The control's tooltip: the key's meaning and what leaving it out gives."""
        return f'{self.declaration.description}\n\nWhen unset: {self.absent_text}.'

    @property
    def fallback(self) -> Any:
        """The value an unset control shows when the renderer's value is unknown."""
        default = self.declaration.default
        if default is not None:
            return default
        if self.kind == 'choice':
            return self.choices[0]
        if self.kind == 'bool':
            return False
        if self.kind == 'text':
            return ''
        return self.minimum


def _inside(value: float, bound: float, *, open_bound: bool, above: bool) -> bool:
    """Whether ``value`` lies on the allowed side of ``bound``.

    A value within a few units in the last place of a closed bound counts as on it, so a
    bound that a grid value reaches only through rounding stays valid, while a value
    outside the bound by more than that is refused.

    Parameters:
        value: The candidate value.
        bound: The bound.
        open_bound: Whether the bound itself is outside the range.
        above: Whether the allowed side is above the bound (a lower bound).
    """
    on_bound = math.isclose(value, bound, rel_tol=1e-15, abs_tol=1e-300)
    if on_bound:
        return not open_bound
    return value > bound if above else value < bound


def _number_limits(
    bounds: _Bounds, hint: EditorHint | None, *, steps: int, unlimited: float
) -> tuple[float, float]:
    """A number control's minimum and maximum: the field's range, narrowed by its hint.

    A spin box rounds its limits to the step it shows, so each limit is the first or last
    value on that grid that lies inside the range, honoring an open bound.

    Parameters:
        bounds: The range the field's validators allow.
        hint: The field's editor hint, if it declares one.
        steps: How many of the control's smallest steps make one unit.
        unlimited: The limit used on a side neither the range nor the hint limits.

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
    """How the editor edits a scalar scene field, or None if no generated control can.

    Parameters:
        item: The field of a typed scene block.
        annotation: The field's resolved annotation, with its extras.

    Returns:
        The control, or None for a field that holds a typed block, a list, a mapping, or
        a union of types.
    """
    declared = declaration_of(item)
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
        return FieldControl(item.name, 'choice', declared, choices=typing.get_args(base))
    if base is bool:
        return FieldControl(item.name, 'bool', declared)
    if base is str:
        # A string with its own check, such as a non-empty one, needs a hand-written
        # control that can refuse what the check refuses.
        if any(isinstance(extra, AfterValidator) for extra in extras):
            return None
        return FieldControl(item.name, 'text', declared)
    hint = declared.editor
    bounds = _bounds_of(extras)
    if base is int:
        low, high = _number_limits(bounds, hint, steps=1, unlimited=_UNLIMITED_INT)
        step = None if hint is None else hint.step
        return FieldControl(item.name, 'int', declared, minimum=low, maximum=high, step=step)
    if base is float:
        decimals = _DEFAULT_DECIMALS if hint is None or hint.decimals is None else hint.decimals
        low, high = _number_limits(bounds, hint, steps=10**decimals, unlimited=_UNLIMITED_FLOAT)
        step = None if hint is None else hint.step
        return FieldControl(
            item.name,
            'float',
            declared,
            minimum=low,
            maximum=high,
            decimals=decimals,
            step=step,
        )
    return None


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
        """Build the check box and the value control, and start with the key unset."""
        super().__init__()
        self.control = control
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.set_check = QCheckBox()
        self.set_check.setToolTip(
            f'Set {control.key} in the scene. Unchecked, the scene leaves it out and '
            f'gets {control.absent_text}.'
        )
        self.editor = self._build_editor()
        self.editor.setToolTip(control.tooltip)
        layout.addWidget(self.set_check)
        layout.addWidget(self.editor, stretch=1)
        self._unset_value: Any = control.fallback
        # The value the scene loaded for the key, until the operator edits the row.
        self._loaded: Any = None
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
            editor.addItems([str(choice) for choice in control.choices])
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
            editor = QDoubleSpinBox()
            editor.setDecimals(control.decimals)
            editor.setRange(control.minimum, control.maximum)
            if control.step is not None:
                editor.setSingleStep(control.step)
            editor.valueChanged.connect(self._on_value_edited)
        return editor

    def is_set(self) -> bool:
        """Whether the scene sets the key."""
        return self.set_check.isChecked()

    def value(self) -> Any:
        """The value the scene sets, or None when it leaves the key out.

        A loaded value is kept exactly until the operator edits the row, so a value
        finer than the control shows survives a save.
        """
        if not self.is_set():
            return None
        if self._loaded is not None:
            return self._loaded
        return self._shown_value()

    def _shown_value(self) -> Any:
        """The value the value control shows."""
        editor = self.editor
        if isinstance(editor, QCheckBox):
            return editor.isChecked()
        if isinstance(editor, QComboBox):
            return self.control.choices[editor.currentIndex()]
        if isinstance(editor, QLineEdit):
            return editor.text()
        if isinstance(editor, QSpinBox):
            return int(editor.value())
        return float(editor.value())

    def _show(self, value: Any) -> None:
        """Put ``value`` in the value control without emitting :attr:`edited`."""
        editor = self.editor
        editor.blockSignals(True)
        if isinstance(editor, QCheckBox):
            editor.setChecked(bool(value))
        elif isinstance(editor, QComboBox):
            choices = self.control.choices
            editor.setCurrentIndex(choices.index(value) if value in choices else 0)
        elif isinstance(editor, QLineEdit):
            editor.setText(str(value))
        elif isinstance(editor, QSpinBox):
            editor.setValue(int(value))
        else:
            editor.setValue(float(value))
        editor.blockSignals(False)

    def load(self, value: Any) -> None:
        """Show a scene's value for the key, or the unset state for None.

        Parameters:
            value: The value the scene sets, or None when it leaves the key out.
        """
        self.set_check.blockSignals(True)
        self.set_check.setChecked(value is not None)
        self.set_check.blockSignals(False)
        self.editor.setEnabled(value is not None)
        self._loaded = value
        self._show(self._unset_value if value is None else value)

    def show_unset(self, value: Any) -> None:
        """Say what the renderer uses for the key while the scene leaves it out.

        Parameters:
            value: The renderer's value, or None when it is unknown, which shows the
                declared default.
        """
        self._unset_value = self.control.fallback if value is None else value
        if not self.is_set():
            self._show(self._unset_value)

    def _on_set_toggled(self, checked: bool) -> None:
        """Set the key to the renderer's value, or leave it out of the scene.

        Checking the box first asks :attr:`before_set` to bring the renderer's value up
        to date, then writes that value exactly, however finely the control rounds it,
        until the operator edits the row.
        """
        self.editor.setEnabled(checked)
        if checked:
            if self.before_set is not None:
                self.before_set()
            self._loaded = self._unset_value
        else:
            self._loaded = None
        self._show(self._unset_value)
        self.edited.emit()

    def _on_value_edited(self, *_args: Any) -> None:
        """Pass an edit of a set key on, which replaces the value loaded for it."""
        if self.is_set():
            self._loaded = None
            self.edited.emit()


class BlockControls(QWidget):
    """The generated controls of one typed scene block: one row per scalar key.

    Parameters:
        block: The typed block's dataclass.
    """

    #: Emitted when the operator edits any key of the block.
    edited = pyqtSignal()

    def __init__(self, block: type) -> None:
        """Build a row per scalar field and a nested group per typed-block field."""
        super().__init__()
        form = QFormLayout(self)
        self.rows: dict[str, FieldRow] = {}
        self.nested: dict[str, BlockControls] = {}
        exceptions: list[str] = []
        hints = typing.get_type_hints(block, include_extras=True)
        for item in dataclasses.fields(block):
            control = field_control(item, hints[item.name])
            if control is not None:
                row = FieldRow(control)
                row.edited.connect(self.edited)
                self.rows[item.name] = row
                form.addRow(f'{item.name}:', row)
                continue
            inner = _nested_block(hints[item.name])
            if inner is None:
                exceptions.append(item.name)
                continue
            controls = BlockControls(inner)
            controls.edited.connect(self.edited)
            self.nested[item.name] = controls
            group = QGroupBox(item.name)
            group.setToolTip(declaration_of(item).description)
            QVBoxLayout(group).addWidget(controls)
            form.addRow(group)
        #: The keys of the block that no generated control edits.
        self.exceptions: tuple[str, ...] = tuple(exceptions)
        # The loaded block's keys that no generated control edits, kept as loaded.
        self._unowned: dict[str, Any] = {}

    def load(self, block: Mapping[str, Any] | None) -> None:
        """Show a scene block's values, every key it leaves out unset.

        A key no generated control edits is kept as loaded, so a save carries it.

        Parameters:
            block: The scene's block, or None when the scene leaves it out.
        """
        values: Mapping[str, Any] = block or {}
        for key, row in self.rows.items():
            row.load(values.get(key))
        for key, controls in self.nested.items():
            inner = values.get(key)
            controls.load(inner if isinstance(inner, Mapping) else None)
        owned = self.rows.keys() | self.nested.keys()
        self._unowned = {key: value for key, value in values.items() if key not in owned}

    def block(self) -> dict[str, Any]:
        """The block the controls describe: each set key, each nonempty nested block, and
        each loaded key no generated control edits."""
        block = dict(self._unowned)
        block.update({key: row.value() for key, row in self.rows.items() if row.is_set()})
        for key, controls in self.nested.items():
            inner = controls.block()
            if inner:
                block[key] = inner
        return block

    def show_unset(self, values: Mapping[str, Any]) -> None:
        """Show the renderer's value in each unset row.

        Parameters:
            values: The renderer's value of each key it can say, with a mapping for a
                nested block; a key missing here shows its declared default.
        """
        for key, row in self.rows.items():
            row.show_unset(values.get(key))
        for key, controls in self.nested.items():
            inner = values.get(key)
            controls.show_unset(inner if isinstance(inner, Mapping) else {})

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
        """Show, for each key the scene leaves out, the value the renderer will use.

        Parameters:
            scene: The whole scene mapping, which validation accepts.
        """


class BlockPanel:
    """A scene panel for one top-level block, its controls generated from the field table.

    Parameters:
        key: The block's scene key, such as ``'noise'``.
        block: The block's typed dataclass.
        effective: Returns, for a scene validation accepts, the renderer's value of
            each key of the block it can say.
        scene: Returns the scene being edited, read when the operator checks a row so
            the row takes the renderer's value for the scene as it is now.
        on_edit: Called with the panel after each edit of its controls.
        title: The panel's group title; the key when None.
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
    ) -> None:
        """Build the panel's group and its generated controls."""
        self.key = key
        self._effective = effective
        self._scene = scene
        self._group = QGroupBox(title or key)
        self.controls = BlockControls(block)
        QVBoxLayout(self._group).addWidget(self.controls)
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

    @property
    def widget(self) -> QWidget:
        """The panel's group box."""
        return self._group

    def load(self, scene: Mapping[str, Any]) -> None:
        """Show the scene's block in the controls."""
        block = scene.get(self.key)
        self.controls.load(block if isinstance(block, Mapping) else None)

    def save(self, scene: dict[str, Any]) -> None:
        """Write the block into the scene, or remove it when no key is set."""
        block = self.controls.block()
        if block:
            scene[self.key] = block
        else:
            scene.pop(self.key, None)

    def show_effective(self, scene: Mapping[str, Any]) -> None:
        """Show the renderer's value of each unset key."""
        self.controls.show_unset(self._effective(scene))
