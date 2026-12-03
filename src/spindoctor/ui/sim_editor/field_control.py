"""The generated control of one scalar scene key: its kind, range, decimals, and label.

:func:`field_control` reads a field of a typed scene block (its type, range, declared
default, description, label, and editor hint) and returns a :class:`FieldControl`
saying how the editor edits the key.  A control's range is the field's own range,
narrowed by the editor hint when the field declares one, so no control produces a
value that validation refuses.  :class:`NumberBox` is the number control that shows a
value with its trailing zeros dropped.
"""

import dataclasses
import re
import types
import typing
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

from pydantic import AfterValidator
from PyQt6.QtGui import QValidator
from PyQt6.QtWidgets import QDoubleSpinBox

from spindoctor.schema import NonNeg, NonNegInt, Positive, PositiveInt, Unit
from spindoctor.sim.scene.declare import (
    EditorHint,
    FieldDeclaration,
    FloatWithin,
    IntWithin,
    declaration_of,
    editor_label,
)

__all__ = [
    'ControlKind',
    'FieldControl',
    'NumberBox',
    'field_control',
    'number_text',
]

#: The kinds of generated control: a check box, a list of choices, a number, a whole
#: number, a line of text, or a flag (a key written true or left out, set by its row's
#: check box alone).
ControlKind = Literal['bool', 'choice', 'flag', 'float', 'int', 'text']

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
        if self.kind in ('bool', 'flag'):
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
        a union of types, and for a number whose range is too narrow for the
        control's precision, such as a range narrower than its smallest step.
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
        # A range narrower than the smallest step leaves the control unable to show any
        # value.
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
