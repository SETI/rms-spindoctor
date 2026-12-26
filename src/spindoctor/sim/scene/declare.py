"""How a typed scene field declares itself: its boundary class, meaning, default, and hint.

Every field of a typed scene block is a frozen-dataclass field whose annotation gives
its type and range (see :mod:`spindoctor.schema.core`) and whose metadata holds the
rest, a :class:`FieldDeclaration` under the key :data:`DECLARATION`.
:func:`required` and :func:`optional` build the field, so each key of a scene is
declared once, on its field: its boundary class, what it means, what a scene that
leaves it out gets, and the scene editor's control for it.

An optional key's dataclass default is None, because the typed scene keeps the
difference between a key a scene leaves out and a key it sets.  The generated schema
reference reads the declarations, through :func:`declaration_of`.
"""

from __future__ import annotations

import dataclasses
import types
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import AfterValidator
from pydantic.fields import FieldInfo

from spindoctor.schema import Float, Str
from spindoctor.schema.errors import RangeError

__all__ = [
    'BOUNDARIES',
    'DECLARATION',
    'SCENE_KEY',
    'Asymmetry',
    'Boundary',
    'EditorHint',
    'EditorTextHint',
    'FieldDeclaration',
    'FloatWithin',
    'IntWithin',
    'NonEmptyStr',
    'TypedBlocks',
    'declaration_of',
    'declared_value',
    'editor_label',
    'optional',
    'required',
    'scene_key',
    'set_mapping',
    'set_values',
    'typed_blocks',
    'union_tag',
]

#: The side of the information boundary a scene key belongs to.  An ``idealized`` key
#: holds what a real pipeline could know, and the navigator may read it.  A ``truth``
#: key holds what only the test knows, which the renderer reads.  A ``test`` key holds
#: what the integration tests check the navigation against, and neither side reads it.
Boundary = Literal['idealized', 'truth', 'test']
#: Every boundary class.
BOUNDARIES: tuple[str, ...] = get_args(Boundary)

#: The metadata key a scene field's declaration is stored under.
DECLARATION = 'scene'

#: The metadata key that holds a field's key in a scene mapping, for a field whose name
#: differs from that key, such as an artifact-mode parameter whose key is a Python keyword.
SCENE_KEY = 'key'


def _non_empty(value: str) -> str:
    """Return a string if it is not empty, else raise the range error."""
    if not value:
        raise RangeError('a non-empty string')
    return value


#: A string with at least one character.
NonEmptyStr = Annotated[Str, AfterValidator(_non_empty)]


@dataclass(frozen=True)
class IntWithin:
    """A check that an integer lies in a closed range, for an ``AfterValidator``.

    Parameters:
        low: The smallest value allowed.
        high: The largest value allowed; None for no upper limit.
    """

    low: int
    high: int | None = None

    @property
    def expected(self) -> str:
        """The range, in the words of an error message."""
        if self.high is None:
            return f'an integer of at least {self.low}'
        return f'an integer from {self.low} to {self.high}'

    def __call__(self, value: int) -> int:
        """Return ``value`` if it lies in the range.

        Raises:
            RangeError: If it does not.
        """
        if value < self.low or (self.high is not None and value > self.high):
            raise RangeError(self.expected)
        return value


@dataclass(frozen=True)
class FloatWithin:
    """A check that a number lies in a range, for an ``AfterValidator``.

    Each bound is closed unless its ``open`` flag is set, and a bound of None leaves
    that side unlimited.

    Parameters:
        low: The lower bound, or None for no lower limit.
        high: The upper bound, or None for no upper limit.
        low_open: Whether ``low`` itself lies outside the range.
        high_open: Whether ``high`` itself lies outside the range.
    """

    low: float | None
    high: float | None = None
    low_open: bool = False
    high_open: bool = False

    @property
    def expected(self) -> str:
        """The range, in the words of an error message."""
        if self.low is not None and self.high is not None:
            left = '(' if self.low_open else '['
            right = ')' if self.high_open else ']'
            return f'a number in {left}{self.low:g}, {self.high:g}{right}'
        if self.low is not None:
            words = 'greater than' if self.low_open else 'of at least'
            return f'a number {words} {self.low:g}'
        words = 'less than' if self.high_open else 'of at most'
        return f'a number {words} {self.high:g}'

    def __call__(self, value: float) -> float:
        """Return ``value`` if it lies in the range.

        Raises:
            RangeError: If it does not.
        """
        below = self.low is not None and (value < self.low or (self.low_open and value == self.low))
        above = self.high is not None and (
            value > self.high or (self.high_open and value == self.high)
        )
        if below or above:
            raise RangeError(self.expected)
        return value


#: A Henyey-Greenstein asymmetry parameter, strictly between -1 and 1.
Asymmetry = Annotated[Float, AfterValidator(FloatWithin(-1.0, 1.0, low_open=True, high_open=True))]


@dataclass(frozen=True)
class EditorHint:
    """The scene editor's numeric control for a key.

    The control's range is what the editor offers, which may be narrower than what the
    field accepts.  Its minimum may also sit below the field's range when the editor
    shows that value for a scene that leaves the key out, as ``noise_seed``'s control
    shows -1.

    Parameters:
        minimum: The smallest value the control offers.
        maximum: The largest value the control offers.
        decimals: The decimal places the control shows; None for a whole-number
            control.
        step: The control's step; None for the editor's default step.
    """

    minimum: float
    maximum: float
    decimals: int | None = None
    step: float | None = None


@dataclass(frozen=True)
class EditorTextHint:
    """The scene editor's text control for a key written as a number or as text.

    The control keeps what the author typed, so a number stays a number and text stays
    text.  The scene's own check of the key reads the typed value, and the editor shows
    that check's reason when it refuses it.

    Parameters:
        example: A value of the text form, shown in the control's tooltip.
    """

    example: str


@dataclass(frozen=True)
class FieldDeclaration:
    """What a scene field declares besides its type and range.

    A required key has neither ``default`` nor ``when_absent``; an optional key has
    exactly one.

    Parameters:
        boundary: The side of the information boundary the key belongs to.
        description: What the key means, in a sentence or two of plain words.
        default: The value a scene that leaves the key out gets, for a key with one
            fixed default.
        when_absent: What leaving the key out means, for a key whose absence means
            something else, such as the camera's own value.
        editor: The scene editor's numeric or text control for the key, or None for a key
            the editor sets some other way.
        label: The scene editor's label for the key, with its unit, or None for the
            label :func:`editor_label` derives from the key's name.
    """

    boundary: Boundary
    description: str
    default: float | str | bool | None = None
    when_absent: str | None = None
    editor: EditorHint | EditorTextHint | None = None
    label: str | None = None

    def __post_init__(self) -> None:
        """Refuse an unknown boundary class, an empty description, or two defaults.

        Raises:
            TypeError: If the declaration is malformed.
        """
        if self.boundary not in BOUNDARIES:
            raise TypeError(
                f'{self.boundary!r} is not a boundary class; use one of {list(BOUNDARIES)}'
            )
        if not self.description:
            raise TypeError('a scene field needs a description')
        if self.default is not None and self.when_absent is not None:
            raise TypeError('a scene field gives default or when_absent, not both')

    @property
    def required(self) -> bool:
        """Whether every scene sets the key."""
        return self.default is None and self.when_absent is None


def required(
    boundary: Boundary,
    description: str,
    *,
    editor: EditorHint | EditorTextHint | None = None,
    label: str | None = None,
) -> Any:
    """Declare a key every scene sets.

    Parameters:
        boundary: The key's boundary class.
        description: What the key means.
        editor: The editor's control for the key, if it has a numeric or text one.
        label: The editor's label for the key, when the one derived from its name
            reads poorly.

    Returns:
        The dataclass field.
    """
    declared = FieldDeclaration(boundary, description, editor=editor, label=label)
    return dataclasses.field(metadata={DECLARATION: declared})


def optional(
    boundary: Boundary,
    description: str,
    *,
    default: float | str | bool | None = None,
    when_absent: str | None = None,
    editor: EditorHint | EditorTextHint | None = None,
    label: str | None = None,
) -> Any:
    """Declare a key a scene may leave out.

    Give exactly one of ``default`` and ``when_absent``.

    Parameters:
        boundary: The key's boundary class.
        description: What the key means.
        default: The value a scene that leaves the key out gets.
        when_absent: What leaving the key out means, for a key with no one default
            value, such as ``"the camera's value"``.
        editor: The editor's control for the key, if it has a numeric or text one.
        label: The editor's label for the key, when the one derived from its name
            reads poorly.

    Returns:
        The dataclass field, whose default is None.

    Raises:
        TypeError: If both or neither of ``default`` and ``when_absent`` are given.
    """
    declared = FieldDeclaration(
        boundary,
        description,
        default=default,
        when_absent=when_absent,
        editor=editor,
        label=label,
    )
    if declared.required:
        raise TypeError('an optional scene field gives default or when_absent')
    return dataclasses.field(default=None, metadata={DECLARATION: declared})


def declared_value(block: object, name: str) -> Any:
    """A field of a typed scene block, or the default the field declares when it is unset.

    A scene that leaves an optional key out has None in the typed block, and the key's
    declaration says what the render does then.  A key whose declaration gives no one
    default (``when_absent``) stays None.

    Parameters:
        block: A typed scene block, such as an optics smear entry.
        name: The field's name.

    Returns:
        The field's value, else its declared default.

    Raises:
        TypeError: If the block is not a dataclass instance or has no such field.
    """
    if not dataclasses.is_dataclass(block) or isinstance(block, type):
        raise TypeError(f'{type(block).__name__} is not a typed scene block')
    for item in dataclasses.fields(block):
        if item.name == name:
            value = getattr(block, name)
            return value if value is not None else declaration_of(item).default
    raise TypeError(f'{type(block).__name__} has no field {name!r}')


def set_values(block: object) -> dict[str, Any]:
    """The fields of a typed scene block that the scene sets, keyed by name.

    A key the scene leaves out holds None in the typed block and is left out here, so
    the result answers ``name in values`` the way the scene mapping did.

    Parameters:
        block: A typed scene block.

    Returns:
        Each field whose value is not None, with its value (nested blocks stay typed).

    Raises:
        TypeError: If the block is not a dataclass instance.
    """
    if not dataclasses.is_dataclass(block) or isinstance(block, type):
        raise TypeError(f'{type(block).__name__} is not a typed scene block')
    return {
        item.name: getattr(block, item.name)
        for item in dataclasses.fields(block)
        if getattr(block, item.name) is not None
    }


def set_mapping(block: object) -> dict[str, Any]:
    """A typed scene block as the plain mapping its scene entry would be written as.

    Every field set by the scene appears, and every nested block and tuple is turned into a
    mapping and a list, so the result can be recorded in the render truth and read back
    from JSON.

    Parameters:
        block: A typed scene block.

    Returns:
        The set fields, keyed by name, with nested blocks as mappings.

    Raises:
        TypeError: If the block is not a dataclass instance.
    """
    return {name: _plain(value) for name, value in set_values(block).items()}


def _plain(value: Any) -> Any:
    """A field value with its nested typed blocks and tuples made plain.

    Parameters:
        value: A typed block field's value.

    Returns:
        The value as a mapping, a list, or itself.
    """
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return set_mapping(value)
    if isinstance(value, tuple | list):
        return [_plain(item) for item in value]
    return value


def declaration_of(item: dataclasses.Field[Any]) -> FieldDeclaration:
    """The declaration a scene field carries.

    Parameters:
        item: A field of a typed scene block.

    Returns:
        The field's declaration.

    Raises:
        TypeError: If the field was not declared with :func:`required` or
            :func:`optional`.
    """
    declared = item.metadata.get(DECLARATION)
    if not isinstance(declared, FieldDeclaration):
        raise TypeError(f'{item.name}: a scene field is declared with required() or optional()')
    return declared


# The unit each key-name ending stands for, longest ending first, from which
# editor_label derives a label's unit.
_UNIT_ENDINGS: tuple[tuple[str, str], ...] = (
    ('_e_per_sec', 'e-/s'),
    ('_arcsec', 'arcsec'),
    ('_per_sec', '/s'),
    ('_deg', 'deg'),
    ('_sec', 's'),
    ('_dn', 'DN'),
    ('_km', 'km'),
    ('_px', 'px'),
    ('_e', 'e-'),
)


def scene_key(item: dataclasses.Field[Any]) -> str:
    """The key that a scene mapping writes a field under.

    Parameters:
        item: A field of a typed scene block.

    Returns:
        The key held in the field's metadata under :data:`SCENE_KEY`, else the field's
        name.
    """
    return str(item.metadata.get(SCENE_KEY, item.name))


def editor_label(item: dataclasses.Field[Any]) -> str:
    """The scene editor's label for a field, with its unit.

    A field that declares a label gets it.  Otherwise the label is the field's name in
    words, its unit ending written as the unit in parentheses: ``read_noise_dn`` reads
    ``Read noise (DN)``.

    Parameters:
        item: A field of a typed scene block.

    Returns:
        The label, without a trailing colon.
    """
    declared = declaration_of(item)
    if declared.label is not None:
        return declared.label
    name, unit = scene_key(item), None
    for ending, symbol in _UNIT_ENDINGS:
        if name.endswith(ending) and len(name) > len(ending):
            name, unit = name.removesuffix(ending), symbol
            break
    words = name.replace('_', ' ')
    words = words[:1].upper() + words[1:]
    return words if unit is None else f'{words} ({unit})'


@dataclass(frozen=True)
class TypedBlocks:
    """The typed blocks that one field's annotation holds.

    Parameters:
        records: The blocks: the one a field holds, or each member of a tagged union.
        holds_entries: Whether the field holds a list or mapping of them.
        tag: The field that picks one member, when the blocks are the members of a tagged
            union, and None otherwise.
    """

    records: list[type]
    holds_entries: bool
    tag: str | None


def _without_none(annotation: Any) -> Any:
    """An annotation with ``None`` taken out of its union."""
    if get_origin(annotation) in (Union, types.UnionType):
        members = [member for member in get_args(annotation) if member is not type(None)]
        if len(members) == 1:
            return members[0]
    return annotation


def union_tag(annotation: Any) -> str | None:
    """The tag field of a tagged union of typed blocks, or None for anything else."""
    if get_origin(annotation) is not Annotated:
        return None
    for extra in get_args(annotation)[1:]:
        if isinstance(extra, FieldInfo) and isinstance(extra.discriminator, str):
            return extra.discriminator
    return None


def typed_blocks(annotation: Any) -> TypedBlocks:
    """The typed blocks a field holds, alone, in a list or mapping, or as union members.

    Parameters:
        annotation: A field's resolved annotation, with extras.

    Returns:
        The blocks, whether the field holds them in a list or mapping, and the union's
        tag.
        A field that holds no typed block gives no records.
    """
    base = _without_none(annotation)
    holds_entries = get_origin(base) in (tuple, dict)
    if get_origin(base) is tuple:
        base = get_args(base)[0]
    elif get_origin(base) is dict:
        base = get_args(base)[1]
    tag = union_tag(base)
    if tag is not None:
        return TypedBlocks(list(get_args(get_args(base)[0])), holds_entries, tag)
    if isinstance(base, type) and dataclasses.is_dataclass(base):
        return TypedBlocks([base], holds_entries, None)
    return TypedBlocks([], False, None)
