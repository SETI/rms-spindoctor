"""The generated control of one scene key: its kind, range, decimals, and label.

:func:`field_control` reads a field of a typed scene block (its type, range, declared
default, description, label, and editor hint) and returns a :class:`FieldControl`
saying how the editor edits the key.  A control's range is the field's own range,
narrowed by the editor hint when the field declares one, so no control produces a
value that validation refuses.  :class:`NumberBox` is the number control that shows a
value with its trailing zeros dropped, and :class:`ListBox` holds one number control per
item of a list of a fixed number of numbers.
"""

import dataclasses
import math
import re
import types
import typing
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

from annotated_types import Ge, Gt, Le, Len, Lt
from pydantic import AfterValidator
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtGui import QValidator
from PyQt6.QtWidgets import QDoubleSpinBox, QGridLayout, QSpinBox, QWidget

from spindoctor.schema import NonNeg, NonNegInt, Positive, PositiveInt, Unit
from spindoctor.sim.scene.declare import (
    EditorHint,
    EditorTextHint,
    FieldDeclaration,
    FloatWithin,
    IntWithin,
    declaration_of,
    editor_label,
    required,
    scene_key,
)

__all__ = [
    'ControlKind',
    'FieldControl',
    'ListBox',
    'MappingField',
    'NanBox',
    'NumberBox',
    'describe_key',
    'field_control',
    'mapping_field',
    'number_text',
    'value_control',
]

#: The kinds of generated control: a check box, a list of choices, a number, a whole
#: number, a fixed number of numbers, a line of text, a line of text that is a number
#: when it reads as one (a time, in TDB seconds or an ISO date), or a flag (a key written
#: true or left out, set by its row's check box alone).
ControlKind = Literal['bool', 'choice', 'flag', 'float', 'int', 'list', 'number_or_text', 'text']

# The decimal places of a number control unless its field's hint states its decimals
# or a step.  A control shows a value with its trailing zeros dropped, so these set only the
# finest value it holds.
_DEFAULT_DECIMALS = 4
# The limit of a number control on a side left unlimited by its field.
_UNLIMITED_FLOAT = 1.0e9
# The limit of a whole-number control on a side left unlimited by its field: the
# largest value a Qt spin box holds.
_UNLIMITED_INT = 2**31 - 1
# The step of a number control whose range runs over at most one unit, such as a fraction.
_FRACTION_STEP = 0.01
# The most items of a list control in one row.
_LIST_ITEMS_PER_ROW = 5
# The narrowest width of each item of a list control, in pixels.
_LIST_ITEM_MIN_WIDTH = 60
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
        # A limit written as an ``annotated_types`` marker, such as ``Le(1)``.
        if isinstance(extra, Gt):
            bounds = bounds.narrowed(
                _Bounds(low=float(typing.cast(float, extra.gt)), low_open=True)
            )
        elif isinstance(extra, Ge):
            bounds = bounds.narrowed(_Bounds(low=float(typing.cast(float, extra.ge))))
        elif isinstance(extra, Lt):
            bounds = bounds.narrowed(
                _Bounds(high=float(typing.cast(float, extra.lt)), high_open=True)
            )
        elif isinstance(extra, Le):
            bounds = bounds.narrowed(_Bounds(high=float(typing.cast(float, extra.le))))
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


def describe_key(label: str, key: str, description: str) -> str:
    """The tooltip layout of every setting and group generated from a field declaration.

    Parameters:
        label: The setting's label, with its unit.
        key: The setting's key path in the scene.
        description: What the key means.

    Returns:
        Three lines: the label, the key path after ``Key:``, and the description after a
        blank line.
    """
    return f'{label}\nKey: {key}\n\n{description}'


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
        length: The number of items of a list control, each a number control whose
            kind, range, decimals, and step are given by item_kind and the fields
            above; 0 for any other control.
        item_kind: The kind of each item of a list control, float or int.
        path: The key's full path in the scene, shown in the tooltip.  The key when empty.
        allows_nan: Whether the key's value may also be NaN, which a ``float`` control
            shows as the text ``NaN`` below its range.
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
    length: int = 0
    item_kind: ControlKind = 'float'
    path: str = ''
    allows_nan: bool = False

    @property
    def absent_text(self) -> str:
        """What a scene that leaves the key out gets, in words."""
        declared = self.declaration
        if declared.when_absent is not None:
            return declared.when_absent
        return str(declared.default)

    @property
    def tooltip(self) -> str:
        """The control's tooltip: its label, key, and meaning, then what leaving it out gives.

        The layout is the one of :func:`describe_key`, followed by a last paragraph that
        says either what the scene gets while the key is left out or that the scene must
        set the key.
        """
        if self.declaration.required:
            ending = 'The scene must set this key.'
        else:
            ending = f'When the scene leaves this key out, it gets {self.absent_text}.'
        head = describe_key(self.label, self.path or self.key, self.declaration.description)
        hint = self.declaration.editor
        if isinstance(hint, EditorTextHint):
            ending = f'Type TDB seconds or text such as {hint.example}.\n\n{ending}'
        return f'{head}\n\n{ending}'

    @property
    def fallback(self) -> Any:
        """The value a row writes when set while the renderer's value is unknown.

        It is the declared default, else the control's first choice or smallest value,
        with zero in each item of a list whose range holds zero.  An item of a list of
        whole numbers is an ``int``.
        """
        default = self.declaration.default
        if default is not None:
            return default
        if self.kind == 'choice':
            return self.choices[0] if self.choices else None
        if self.kind in ('bool', 'flag'):
            return False
        if self.kind == 'text':
            return ''
        if self.kind == 'number_or_text':
            return 0.0
        if self.kind == 'list':
            # Zero when the range holds it, as for a center offset, else the nearest limit.
            item = min(max(0.0, self.minimum), self.maximum)
            return [int(item) if self.item_kind == 'int' else item] * self.length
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


def _split_annotated(annotation: Any) -> tuple[Any, tuple[Any, ...]]:
    """A type and the extras of its ``Annotated`` wrapper, empty when it has none."""
    if typing.get_origin(annotation) is typing.Annotated:
        return typing.get_args(annotation)[0], tuple(annotation.__metadata__)
    return annotation, ()


def _choice_values(extras: tuple[Any, ...]) -> tuple[Any, ...] | None:
    """The values offered by a check that accepts one of a few values, such as the integer
    choices of an artifact-mode parameter, or None when the extras do not hold such a
    check."""
    for extra in extras:
        if isinstance(extra, AfterValidator):
            choices = getattr(extra.func, 'choices', None)
            if isinstance(choices, tuple):
                return choices
    return None


def _list_length(extras: tuple[Any, ...]) -> int | None:
    """The number of items of a list that holds exactly that many, or None for any other."""
    for extra in extras:
        if isinstance(extra, Len) and extra.min_length == extra.max_length:
            return int(extra.min_length)
    return None


def _fixed_items(base: Any, extras: tuple[Any, ...]) -> tuple[Any, int] | None:
    """The item type and count of a list or tuple that holds a fixed number of items of
    one type, or None for any other type.

    Parameters:
        base: The field's type, without its ``Annotated`` extras.
        extras: The type's ``Annotated`` extras.
    """
    if typing.get_origin(base) is list:
        length = _list_length(extras)
        return None if length is None else (typing.get_args(base)[0], length)
    if typing.get_origin(base) is tuple:
        args = typing.get_args(base)
        if args and Ellipsis not in args and all(arg == args[0] for arg in args):
            return args[0], len(args)
    return None


def _number_control(
    base: Any, extras: tuple[Any, ...], hint: EditorHint | None
) -> tuple[ControlKind, float, float, int, float | None] | None:
    """The kind, minimum, maximum, decimals, and step of a number control.

    A control whose range runs over at most one unit, such as a fraction, steps by a
    hundredth unless its hint states a step.

    Parameters:
        base: The number's type, ``int`` or ``float``.
        extras: The number's ``Annotated`` extras.
        hint: The field's editor hint, if it declares one.

    Returns:
        The control's settings, or None for a type other than a number and for a range
        that does not hold a value at the control's precision, such as a range narrower
        than its smallest step.
    """
    bounds = _bounds_of(extras)
    step = None if hint is None else hint.step
    if base is int:
        low, high = _number_limits(bounds, hint, steps=1, unlimited=_UNLIMITED_INT)
        return None if low > high else ('int', low, high, 0, step)
    if base is not float:
        return None
    decimals = _decimals_of(hint)
    low, high = _number_limits(bounds, hint, steps=10**decimals, unlimited=_UNLIMITED_FLOAT)
    if low > high:
        return None
    if step is None and high - low <= 1.0:
        step = _FRACTION_STEP
    return 'float', low, high, decimals, step


@dataclass(frozen=True)
class MappingField:
    """The parts of a field that holds a mapping, alone or beside one other type.

    Parameters:
        key_kind: How the editor edits a key: ``int`` for a whole number, else ``text``.
        key_minimum: The smallest whole-number key.
        key_maximum: The largest whole-number key.
        value: The type of each value.
        alternative: The other member of the field's union, such as the one margin that
            a table of margins also stands for, or None.
    """

    key_kind: Literal['int', 'text']
    key_minimum: float
    key_maximum: float
    value: Any
    alternative: Any


def mapping_field(annotation: Any) -> MappingField | None:
    """Read a field that holds a mapping, alone or in a union with one other type.

    Parameters:
        annotation: The field's resolved annotation, with its extras.

    Returns:
        The key and value types, or None for any other field.
    """
    base, _ = _split_annotated(annotation)
    members = [base]
    if typing.get_origin(base) in (typing.Union, types.UnionType):
        members = [member for member in typing.get_args(base) if member is not type(None)]
    maps = [m for m in members if typing.get_origin(_split_annotated(m)[0]) is dict]
    others = [m for m in members if m not in maps]
    if len(maps) != 1 or len(others) > 1:
        return None
    key_type, value = typing.get_args(_split_annotated(maps[0])[0])
    key_base, key_extras = _split_annotated(key_type)
    if key_base is int:
        number = _number_control(int, key_extras, None)
        if number is None:
            return None
        return MappingField('int', number[1], number[2], value, others[0] if others else None)
    if key_base is str:
        return MappingField('text', 0.0, 0.0, value, others[0] if others else None)
    return None


def value_control(
    annotation: Any, *, key: str, description: str, label: str
) -> FieldControl | None:
    """The control of a value that is a fixed number of numbers, as a mapping holds.

    Parameters:
        annotation: The value's resolved annotation, with its extras.
        key: The path shown in the tooltip.
        description: What the value means.
        label: The control's label.

    Returns:
        The control, or None for a value that no generated control edits.
    """
    item = required('idealized', description, label=label)
    item.name = 'value'
    control = field_control(item, annotation)
    return None if control is None else dataclasses.replace(control, key=key)


def _is_number_or_nan(members: list[Any]) -> bool:
    """Whether a union's members are a float and the literal ``'NaN'``."""
    literals = [member for member in members if typing.get_origin(member) is Literal]
    others = [_split_annotated(member)[0] for member in members if member not in literals]
    return len(literals) == 1 and typing.get_args(literals[0]) == ('NaN',) and others == [float]


def field_control(item: dataclasses.Field[Any], annotation: Any) -> FieldControl | None:
    """How the editor edits a scene field, or None if a generated control cannot edit it.

    A field edited by a generated control holds one value, or a list of a fixed number of
    numbers.

    Parameters:
        item: The field of a typed scene block.
        annotation: The field's resolved annotation, with its extras.

    Returns:
        The control, or None for a field that holds a typed block, a list of any other
        kind, a mapping, or a union of types, and for a number whose range does not hold
        a value at the control's precision, such as a range narrower than its smallest
        step.  A control enforces the range of each value and the length of a list only;
        a constraint across values, such as the ordering of a percentile table, is
        checked by scene validation, so a table can be edited through values that
        validation refuses.
    """
    declared = declaration_of(item)
    label = editor_label(item)
    key = scene_key(item)
    # Extras may wrap the whole optional type, such as the alias of a field whose key
    # differs from its name.
    base, outer = _split_annotated(annotation)
    allows_nan = False
    if typing.get_origin(base) in (typing.Union, types.UnionType):
        members = [member for member in typing.get_args(base) if member is not type(None)]
        if _is_number_or_nan(members):
            # A number that may also be NaN, written as a number or the string ``NaN``.
            members = [member for member in members if typing.get_origin(member) is not Literal]
            allows_nan = True
        if len(members) != 1:
            return None
        base = members[0]
    base, extras = _split_annotated(base)
    extras = outer + extras
    hint = declared.editor
    if isinstance(hint, EditorTextHint):
        # A key written as a number or as text, such as a time, is one line of text.
        return FieldControl(key, 'number_or_text', declared, label)
    if typing.get_origin(base) in (typing.Union, types.UnionType):
        return None
    if typing.get_origin(base) is Literal:
        return FieldControl(key, 'choice', declared, label, choices=typing.get_args(base))
    choices = _choice_values(extras)
    if choices is not None:
        return FieldControl(key, 'choice', declared, label, choices=choices)
    if base is bool:
        return FieldControl(key, 'bool', declared, label)
    if base is str:
        # A string with its own check, such as a non-empty one, needs a hand-written
        # control that can refuse what the check refuses.
        if any(isinstance(extra, AfterValidator) for extra in extras):
            return None
        return FieldControl(key, 'text', declared, label)
    items = _fixed_items(base, extras)
    if items is not None:
        item_type, length = items
        item_base, item_extras = _split_annotated(item_type)
        number = _number_control(item_base, item_extras, hint)
        if number is None:
            return None
        item_kind, low, high, decimals, step = number
        return FieldControl(
            key,
            'list',
            declared,
            label,
            minimum=low,
            maximum=high,
            decimals=decimals,
            step=step,
            length=length,
            item_kind=item_kind,
        )
    number = _number_control(base, extras, hint)
    if number is None:
        return None
    kind, low, high, decimals, step = number
    return FieldControl(
        key,
        kind,
        declared,
        label,
        minimum=low,
        maximum=high,
        decimals=decimals if kind == 'float' else _DEFAULT_DECIMALS,
        step=step,
        allows_nan=allows_nan,
    )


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

    def _typed_text(self, text: str | None) -> str:
        """The typed text with the locale's decimal point read as a point."""
        text = text or ''
        point = self.locale().decimalPoint()
        return text if point == '.' else text.replace(point, '.')

    def valueFromText(self, text: str | None) -> float:
        """The value ``text`` writes, or the minimum for text that is not a number.

        Text that is the display of the current value reads back as that value, so a
        Return press after focus loss keeps the typed digits that the display rounds.
        """
        if text == self.textFromValue(self.value()):
            return self.value()
        try:
            return float(self._typed_text(text))
        except ValueError:
            return self.minimum()

    def validate(self, text: str | None, pos: int) -> tuple[QValidator.State, str, int]:
        """Accept a number inside the range; let unfinished typing through.

        Parameters:
            text: The text in the box.
            pos: The cursor position.
        """
        text = text or ''
        typed = self._typed_text(text)
        if not _NUMBER_TYPING.fullmatch(typed):
            return QValidator.State.Invalid, text, pos
        try:
            value = float(typed)
        except ValueError:
            return QValidator.State.Intermediate, text, pos
        if self.minimum() <= value <= self.maximum():
            return QValidator.State.Acceptable, text, pos
        return QValidator.State.Intermediate, text, pos


class NanBox(NumberBox):
    """A number control that also holds NaN, shown as ``NaN`` at the bottom of its range.

    NaN is a value one step below the range, which the box shows as its special text.
    The operator chooses NaN by typing ``nan`` in any letter case, and chooses a number
    again by typing it or stepping up.

    Parameters:
        control: The row's generated control, whose range the number keeps.
    """

    def __init__(self, control: FieldControl) -> None:
        """Build the box with the range of ``control`` and the NaN value below it."""
        super().__init__()
        self.setDecimals(control.decimals)
        step = 10.0**-control.decimals
        self._lowest = control.minimum
        self.setRange(control.minimum - step, control.maximum)
        self.setSpecialValueText('NaN')
        if control.step is not None:
            self.setSingleStep(control.step)

    def valueFromText(self, text: str | None) -> float:
        """The value ``text`` writes, with ``nan`` in any letter case written as NaN."""
        if (text or '').strip().lower() == 'nan':
            return self.minimum()
        return super().valueFromText(text)

    def validate(self, text: str | None, pos: int) -> tuple[QValidator.State, str, int]:
        """Accept ``nan`` in any letter case, and let its unfinished typing through.

        Parameters:
            text: The text in the box.
            pos: The cursor position.
        """
        word = (text or '').strip().lower()
        if word == 'nan':
            return QValidator.State.Acceptable, text or '', pos
        if word and 'nan'.startswith(word):
            return QValidator.State.Intermediate, text or '', pos
        return super().validate(text, pos)

    def value(self) -> float:
        """The number shown, or NaN while the box shows ``NaN``."""
        shown = super().value()
        return math.nan if shown == self.minimum() else shown

    def setValue(self, val: float) -> None:
        """Show ``val``, or ``NaN`` for NaN.

        A number below the range shows as the range's lowest number, as in any number
        control, so it never shows as ``NaN``.
        """
        if math.isnan(val):
            super().setValue(self.minimum())
        else:
            super().setValue(max(val, self._lowest))


class ListBox(QWidget):
    """The control of a list of a fixed number of numbers: one number control per item.

    The items sit in rows of at most :data:`_LIST_ITEMS_PER_ROW`, so a long table, such
    as a percentile table of ten values, stays narrow.

    Parameters:
        control: The list's generated control, which gives its length and the kind,
            range, decimals, and step of each item.
    """

    #: Emitted when the operator changes any item.
    valueChanged = pyqtSignal()  # noqa: N815 (the Qt signal name of the number controls)

    def __init__(self, control: FieldControl) -> None:
        """Build one number control per item."""
        super().__init__()
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        #: The item controls, in list order.
        self.items: list[QSpinBox | NumberBox] = []
        # The values last shown, and the items edited since, so that an item the operator
        # did not edit keeps the value it was shown from, however finely the control rounds.
        self._shown: list[Any] = []
        self._edited: set[int] = set()
        # The items that hold valid input of their own: a change of the displayed value, or
        # typed text that reads as a number in range.
        self._valid: set[int] = set()
        for index in range(control.length):
            box: QSpinBox | NumberBox
            if control.item_kind == 'int':
                box = QSpinBox()
                box.setRange(int(control.minimum), int(control.maximum))
                if control.step is not None:
                    box.setSingleStep(int(control.step))
            else:
                box = NumberBox()
                box.setDecimals(control.decimals)
                box.setRange(control.minimum, control.maximum)
                if control.step is not None:
                    box.setSingleStep(control.step)
            # A box sized for its largest value would make a table of five wider than
            # the editor's tabs.
            box.setMinimumWidth(_LIST_ITEM_MIN_WIDTH)
            box.valueChanged.connect(lambda _value, index=index: self._on_item_changed(index))
            # A number typed into a blank item may equal the number the blank replaced,
            # which changes no value, so the typing itself counts as an edit.
            editor = box.lineEdit()
            if editor is not None:
                editor.textEdited.connect(
                    lambda text, index=index: self._on_item_typed(index, text)
                )
            row, column = divmod(index, _LIST_ITEMS_PER_ROW)
            layout.addWidget(box, row, column)
            self.items.append(box)
        # What each item displayed at its last change, so that a signal that leaves the
        # display as it was does not count as an edit.
        self._displayed: list[Any] = [box.value() for box in self.items]

    def _on_item_changed(self, index: int) -> None:
        """Count an item as edited, and tell the row, only when its displayed value changed.

        Parameters:
            index: The item whose control emitted a change.
        """
        shown = self.items[index].value()
        if shown == self._displayed[index]:
            return
        self._displayed[index] = shown
        self._edited.add(index)
        self._valid.add(index)
        self.valueChanged.emit()

    def _on_item_typed(self, index: int, text: str) -> None:
        """Count an item as having input when the operator types a number into it.

        Text that is blank or unfinished, such as a lone minus sign, takes the item out
        of the items with input, since the item's number is still the one it replaced.

        Parameters:
            index: The item whose text was edited.
            text: The text in the item's control.
        """
        if self.items[index].validate(text, 0)[0] != QValidator.State.Acceptable:
            self._valid.discard(index)
            return
        if index in self._valid:
            return
        self._valid.add(index)
        self._edited.add(index)
        self._displayed[index] = self.items[index].value()
        self.valueChanged.emit()

    def value(self) -> list[Any]:
        """The values shown, in list order, with an item not edited since it was shown exact."""
        return [
            self._shown[index]
            if index not in self._edited and index < len(self._shown)
            else box.value()
            for index, box in enumerate(self.items)
        ]

    def is_complete(self) -> bool:
        """Whether every item holds valid input from the operator since the list was shown."""
        return len(self._valid) == len(self.items)

    def setValue(self, values: Sequence[Any]) -> None:
        """Show ``values``, one per item.

        Parameters:
            values: The values, in list order.
        """
        self._shown = list(values)
        self._edited = set()
        self._valid = set()
        for box, value in zip(self.items, values, strict=False):
            box.blockSignals(True)
            if isinstance(box, QSpinBox):
                box.setValue(int(value))
            else:
                box.setValue(float(value))
            box.blockSignals(False)
        self._displayed = [box.value() for box in self.items]

    def clear(self) -> None:
        """Blank every item, for a list whose renderer's value is unknown."""
        for box in self.items:
            box.clear()
        self._shown = []
        self._edited = set()
        self._valid = set()
        self._displayed = [box.value() for box in self.items]
