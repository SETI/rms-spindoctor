"""The checks the scene validator and the scene loader share.

:func:`_refuse_nulls` refuses a null at any depth of a scene, the first check
:func:`~spindoctor.sim.scene.validate.parse_scene` makes.  :func:`_require_str` and
:func:`_require_int` read the scene file's header keys before the scene is parsed.  The
scene's blocks are checked by their types (see :mod:`spindoctor.sim.scene.idealized`).
Every violation raises :class:`~spindoctor.sim.scene.errors.SimSceneValidationError`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spindoctor.sim.scene.errors import SimSceneValidationError


def _refuse_nulls(value: Any, path: str, *, source: str) -> None:
    """Refuse a null at any depth of a scene value, giving its key path.

    A scene leaves a key out to take its default, so a null means nothing anywhere in
    a scene: as a top-level key, as a key of a block or of a mapping inside a list,
    or as a list entry.

    Parameters:
        value: The value to search: a mapping, a list, or a scalar.
        path: The value's key path, such as ``bodies[1].nav_override``, or an empty
            string for the whole scene.
        source: Label used in error messages.

    Raises:
        SimSceneValidationError: If a value at any depth is null.
    """
    if isinstance(value, Mapping):
        for key, item in value.items():
            item_path = f'{path}.{key}' if path else str(key)
            if item is None:
                raise SimSceneValidationError.for_key(
                    source,
                    f'{item_path} is null. Leave the key out to take its default.',
                    at=item_path,
                    reads=[item_path],
                )
            _refuse_nulls(item, item_path, source=source)
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            item_path = f'{path}[{index}]'
            if item is None:
                raise SimSceneValidationError.for_key(
                    source,
                    f'{item_path} is null. Give the list entry a value or remove it.',
                    at=item_path,
                    reads=[item_path],
                )
            _refuse_nulls(item, item_path, source=source)


def _require_str(raw: dict[str, Any], key: str, *, source: str) -> str:
    """Return ``raw[key]`` as a non-empty string, or fail validation."""
    value = raw.get(key)
    if not isinstance(value, str) or not value:
        raise SimSceneValidationError(f'{source}: {key} must be a non-empty string')
    return value


def _require_int(raw: dict[str, Any], key: str, *, source: str) -> int:
    """Return ``raw[key]`` as an integer (bools rejected), or fail validation."""
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise SimSceneValidationError(f'{source}: {key} must be an integer')
    return value
