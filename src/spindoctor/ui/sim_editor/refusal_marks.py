"""Which rows of a scene panel hold a value that a validation refusal names.

A refusal has one line per problem, ``source: key.path: reason`` or ``source: key.path
reason`` for a rule of the whole scene.  Every panel marks its rows from the same lines
with :func:`refusal_reasons`, so a row is marked the same way in every panel and no
panel carries code of its own for it.  A row stays editable while it is marked, and the
marked value stays as the operator set it (see
:meth:`~spindoctor.ui.sim_editor.scene_panel.FieldRow.show_refusal_mark`).
"""

import re
from collections.abc import Collection

from spindoctor.sim.scene.errors import SimSceneValidationError

__all__ = ['REFUSED_STYLE', 'inner_reasons', 'refusal_reasons']

#: The style of a label or group title that belongs to a refused value.
REFUSED_STYLE = 'color: #c62828; font-weight: bold;'

# The key path that opens a refusal line, after its source.
_PATH = re.compile(r'[A-Za-z_]\w*(?:\[\d+\])?(?:\.[A-Za-z_]\w*(?:\[\d+\])?)*')


def refusal_reasons(
    error: SimSceneValidationError | None, *, prefix: str, rows: Collection[str]
) -> dict[str, str]:
    """The reason for each key path inside a block that a refusal names.

    A refusal line names the key it is about by its path.  When the reason also names
    other rows of the block, as a comparison of two keys does, those rows get the reason
    too, since the operator can change any of them to clear the refusal.

    Parameters:
        error: Why validation refuses the scene, or None when it accepts it.
        prefix: The block's path in the scene, such as ``'detector'`` or ``'bodies[0]'``;
            empty for the scene's own top-level keys.
        rows: The key paths of the block's rows, relative to the block.

    Returns:
        The reason of each refused key path or list entry, relative to the block, such as
        ``'binning'`` or ``'transits[0]'``; empty when ``error`` is None.
    """
    reasons: dict[str, str] = {}
    if error is None:
        return reasons
    for line in str(error).splitlines():
        _, _, rest = line.partition(': ')
        found = _PATH.match(rest)
        if found is None:
            continue
        path = found.group()
        if not prefix:
            relative = path
            concerned = path in rows
        elif path == prefix:
            relative, concerned = '', True
        elif path.startswith((f'{prefix}.', f'{prefix}[')):
            relative, concerned = path[len(prefix) :].lstrip('.'), True
        else:
            continue
        if not concerned:
            continue
        reason = rest[len(path) + 2 :] if rest.startswith(f'{path}: ') else rest
        named = [relative] if relative else []
        named += [row for row in rows if re.search(rf'\b{re.escape(row)}\b', reason)]
        for key in named:
            reasons.setdefault(key, reason)
    return reasons


def inner_reasons(reasons: dict[str, str], key: str) -> dict[str, str]:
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
