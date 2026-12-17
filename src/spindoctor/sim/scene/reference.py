"""Write the scene schema reference page from the typed scene's field declarations.

The documentation build calls :func:`write_scene_reference` before it reads its
sources, so the page lists exactly the keys the typed scene declares: each key's type
and range, its default, its side of the information boundary, and what it means.
"""

from __future__ import annotations

import dataclasses
import enum
import types
from pathlib import Path
from typing import Annotated, Any, Literal, Union, get_args, get_origin, get_type_hints

from annotated_types import Ge, Gt, Le, Len, Lt, MinLen
from pydantic import AfterValidator
from pydantic.fields import FieldInfo

from spindoctor.config.sections_camera import MarkerValue
from spindoctor.schema import (
    Bool,
    DigitInt,
    Float,
    FloatOrNan,
    Int,
    NonNeg,
    NonNegInt,
    Positive,
    PositiveInt,
    Str,
    Unit,
)
from spindoctor.sim.artifact_modes.params import IntChoice, nondecreasing
from spindoctor.sim.scene.declare import (
    FloatWithin,
    IntWithin,
    NonEmptyStr,
    declaration_of,
    typed_blocks,
    union_tag,
)
from spindoctor.sim.scene.truth import RealDataset, Scene

__all__ = ['scene_reference', 'write_scene_reference']

# The words for each schema alias, as the validator's messages use them: one value,
# then several.
_ALIAS_WORDS: tuple[tuple[Any, str, str], ...] = (
    (Positive, 'a positive number', 'positive numbers'),
    (NonNeg, 'a non-negative number', 'non-negative numbers'),
    (Unit, 'a number in [0, 1]', 'numbers in [0, 1]'),
    (PositiveInt, 'a positive integer', 'positive integers'),
    (NonNegInt, 'a non-negative integer', 'non-negative integers'),
    (NonEmptyStr, 'a non-empty string', 'non-empty strings'),
    (RealDataset, 'a dataset name other than ``sim``', 'dataset names other than ``sim``'),
    (Float, 'a number', 'numbers'),
    (MarkerValue, 'a number, or NaN written ``.nan`` or ``NaN``', 'numbers or NaN'),
    (FloatOrNan, 'a number or NaN', 'numbers or NaN'),
    (Int, 'an integer', 'integers'),
    (DigitInt, 'an integer', 'integers'),
    (Bool, 'true or false', 'values true or false'),
    (Str, 'a string', 'strings'),
)

# The words for each bound an annotation adds to an alias.
_BOUND_WORDS: tuple[tuple[type, str, str], ...] = (
    (Gt, 'gt', 'greater than'),
    (Ge, 'ge', 'of at least'),
    (Lt, 'lt', 'less than'),
    (Le, 'le', 'of at most'),
)

# The boundary classes as the page writes them.
_SIDES: dict[str, str] = {'idealized': 'idealized', 'truth': 'truth', 'test': 'test-only'}

_TITLE = 'Scene Schema Reference'

_INTRO = """\
This page lists every key of the typed scene blocks, generated from the scene's
field declarations when the documentation is built.  For each key it gives the type
and range a scene may write, what a scene that leaves the key out gets, which side of
the information boundary the key is on (see the simulator chapter of the developer
guide), and what the key means.  A scene that writes a value outside its range, or a
key not listed, is refused when it is loaded.
"""


def _without_none(annotation: Any) -> Any:
    """An annotation with ``None`` taken out of its union, and any key alias dropped."""
    if get_origin(annotation) is Annotated:
        inner, *extras = get_args(annotation)
        if all(isinstance(extra, FieldInfo) for extra in extras):
            annotation = inner
    origin = get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        members = [member for member in get_args(annotation) if member is not type(None)]
        if len(members) == 1:
            return members[0]
    return annotation


def _is_record(annotation: Any) -> bool:
    """Whether an annotation is a typed block, which the page tabulates on its own."""
    return isinstance(annotation, type) and dataclasses.is_dataclass(annotation)


def _entry(annotation: Any) -> Any:
    """What a field holds, alone, as a list's items, or as a mapping's values."""
    base = _without_none(annotation)
    if get_origin(base) is tuple:
        return get_args(base)[0]
    if get_origin(base) is dict:
        return get_args(base)[1]
    return base


def _holds_entries(annotation: Any) -> bool:
    """Whether a field that holds a typed block holds a list or mapping of them."""
    return get_origin(_without_none(annotation)) in (tuple, dict)


def _bounded_words(base: Any) -> tuple[str, str] | None:
    """The words for an alias that an annotation narrows with bounds, or None.

    Parameters:
        base: An ``Annotated`` type.

    Returns:
        The words for one value and for several, or None when the annotation adds no
        bound to the type it annotates.
    """
    inner, *extras = get_args(base)
    # Each bound's words, with the separator that comes before them.
    bounds: list[str] = []
    while extras and isinstance(extras[-1], Gt | Ge | Lt | Le | MinLen):
        bound = extras.pop()
        if isinstance(bound, MinLen):
            entries = 'entry' if bound.min_length == 1 else 'entries'
            bounds.insert(0, f', with at least {bound.min_length} {entries}')
            continue
        for kind, attribute, words in _BOUND_WORDS:
            if isinstance(bound, kind):
                bounds.insert(0, f' {words} {getattr(bound, attribute)}')
    if not bounds:
        return None
    one, many = _words(Annotated[(inner, *extras)] if extras else inner)
    suffix = ''.join(bounds)
    return f'{one}{suffix}', f'{many}{suffix}'


def _sized_list_words(base: Any) -> tuple[str, str] | None:
    """The words for a list of a fixed number of items, or None for any other type.

    Parameters:
        base: An ``Annotated`` type.

    Returns:
        The words for one value and for several, such as "a list of 2 integers".
    """
    inner, *extras = get_args(base)
    lengths = [extra.min_length for extra in extras if isinstance(extra, Len)]
    if get_origin(inner) is not list or not lengths:
        return None
    rising = any(
        isinstance(extra, AfterValidator) and extra.func is nondecreasing for extra in extras
    )
    order = 'nondecreasing ' if rising else ''
    items = _words(get_args(inner)[0])[1]
    return f'a {order}list of {lengths[0]} {items}', f'{order}lists of {lengths[0]} {items}'


def _words(annotation: Any) -> tuple[str, str]:
    """The type and range of a field, in words, for one value and for several.

    Raises:
        TypeError: If the page has no words for the annotation.
    """
    base = _without_none(annotation)
    for alias, one, many in _ALIAS_WORDS:
        if base == alias:
            return one, many
    origin = get_origin(base)
    if origin is Union or origin is types.UnionType:
        members = [_words(member) for member in get_args(base) if member is not type(None)]
        return ', or '.join(one for one, _ in members), ', or '.join(many for _, many in members)
    if origin is Literal or (isinstance(base, type) and issubclass(base, enum.Enum)):
        options = get_args(base) if origin is Literal else [member.value for member in base]
        choices = [f'``{choice}``' for choice in options]
        if len(choices) == 1:
            return choices[0], choices[0]
        return 'one of ' + ', '.join(choices), 'values from ' + ', '.join(choices)
    if origin is tuple:
        items = get_args(base)
        if len(items) == 2 and items[1] is Ellipsis:
            if _is_record(items[0]) or union_tag(items[0]) is not None:
                return 'a list of mappings, below', 'lists of mappings, below'
            many = _words(items[0])[1]
            return f'a list of {many}', f'lists of {many}'
        if len(set(items)) == 1:
            many = _words(items[0])[1]
            return f'a list of {len(items)} {many}', f'lists of {len(items)} {many}'
    if origin is dict:
        key, value = get_args(base)
        keys = _words(key)[1]
        values = 'mappings, below' if _is_record(value) else _words(value)[1]
        return f'a mapping from {keys} to {values}', f'mappings from {keys} to {values}'
    if _is_record(base):
        return 'a mapping, below', 'mappings, below'
    if origin is Annotated:
        for extra in get_args(base)[1:]:
            ranged = isinstance(extra, AfterValidator) and isinstance(
                extra.func, IntWithin | FloatWithin
            )
            if ranged:
                return extra.func.expected, extra.func.expected
            if isinstance(extra, AfterValidator) and isinstance(extra.func, IntChoice):
                listed = 'one of ' + ', '.join(f'``{choice}``' for choice in extra.func.choices)
                return listed, listed
        sized = _sized_list_words(base)
        if sized is not None:
            return sized
        bounded = _bounded_words(base)
        if bounded is not None:
            return bounded
        inner = get_args(base)[0]
        if get_origin(inner) in (Union, types.UnionType):
            return _words(inner)
    raise TypeError(f'the scene reference has no words for {annotation!r}')


def _describe(annotation: Any) -> str:
    """The type and range of a field, in words.

    Raises:
        TypeError: If the page has no words for the annotation.
    """
    return _words(annotation)[0]


def _default_text(value: float | str | bool) -> str:
    """A default value as a scene file writes it."""
    if isinstance(value, bool):
        return '``true``' if value else '``false``'
    if isinstance(value, str):
        return f'``{value}``'
    return str(value)


def _scene_key(name: str, annotation: Any) -> str:
    """The key a scene writes for a field: its alias, such as ``from``, else its name."""
    if get_origin(annotation) is Annotated:
        for extra in get_args(annotation)[1:]:
            if isinstance(extra, FieldInfo) and extra.alias:
                return extra.alias
    return name


def _table(cls: type, *, override: bool = False) -> list[str]:
    """The rows of one block's table, in the field order of the block's type.

    Parameters:
        cls: The block's type.
        override: Whether the block overrides another block's values, so that a key it
            leaves out keeps the value the overridden block has.
    """
    hints = get_type_hints(cls, include_extras=True)
    lines = [
        '.. list-table::',
        '   :widths: 22 18 18 10 32',
        '   :header-rows: 1',
        '',
        '   * - Key',
        '     - Type',
        '     - When left out',
        '     - Side',
        '     - Meaning',
    ]
    for item in dataclasses.fields(cls):
        declared = declaration_of(item)
        if override:
            absent = "the body's value"
        elif declared.required:
            absent = 'required'
        elif declared.default is not None:
            absent = _default_text(declared.default)
        else:
            absent = str(declared.when_absent)
        lines += [
            f'   * - ``{_scene_key(item.name, hints[item.name])}``',
            f'     - {_describe(hints[item.name])}',
            f'     - {absent}',
            f'     - {_SIDES[declared.boundary]}',
            f'     - {declared.description}',
        ]
    return lines


def _heading(text: str, underline: str) -> list[str]:
    """A section heading."""
    return [text, underline * len(text)]


def _block_heading(path: str, cls: type, *, is_list: bool, tag: str | None) -> str:
    """The heading of one block's table.

    Parameters:
        path: The block's dotted key path; empty for the top level.
        cls: The block's type.
        is_list: Whether the path holds a list of blocks.
        tag: The tag field that picks ``cls`` among the members of a tagged union, or
            None.

    Returns:
        The heading, such as "Each entry of ``bodies``".
    """
    if not path:
        return 'The top level'
    heading = f'Each entry of ``{path}``' if is_list else f'The ``{path}`` block'
    if tag is None:
        return heading
    value = get_args(get_type_hints(cls)[tag])[0]
    return f'{heading} whose ``{tag}`` is ``{value}``'


def scene_reference() -> str:
    """The scene schema reference page, in reStructuredText.

    Returns:
        The page.
    """
    lines = ['=' * len(_TITLE), _TITLE, '=' * len(_TITLE), '', _INTRO]
    # Each block's path, type, whether the path holds a list of them, and the tag field
    # that picks the type when it is one member of a tagged union.
    queue: list[tuple[str, type, bool, str | None]] = [('', Scene, False, None)]
    # A block that every member of a union holds, such as a ring feature's orbit, is
    # tabulated once.
    seen: set[tuple[str, type]] = set()
    while queue:
        path, cls, is_list, tag = queue.pop(0)
        if (path, cls) in seen:
            continue
        seen.add((path, cls))
        lines += [*_heading(_block_heading(path, cls, is_list=is_list, tag=tag), '='), '']
        lines += [*_table(cls, override=path.endswith('nav_override')), '']
        hints = get_type_hints(cls, include_extras=True)
        for item in dataclasses.fields(cls):
            child = f'{path}.{item.name}' if path else item.name
            member_tag = union_tag(_entry(hints[item.name]))
            for record in typed_blocks(hints[item.name]).records:
                queue.append((child, record, _holds_entries(hints[item.name]), member_tag))
    return '\n'.join(lines) + '\n'


def write_scene_reference(path: Path) -> None:
    """Write the reference page, leaving the file alone if its text has not changed.

    Parameters:
        path: The page's path.
    """
    text = scene_reference()
    if path.exists() and path.read_text(encoding='utf-8') == text:
        return
    path.write_text(text, encoding='utf-8')
