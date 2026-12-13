"""Which rows of a scene panel hold a value that a validation refusal is about.

A refusal carries issues, each with the dotted key path at fault and the dotted key paths
that its rule reads (:class:`~spindoctor.sim.scene.errors.SimSceneValidationError`).  Every
panel marks its rows from those issues with :func:`refusal_reasons`, so a row is marked the
same way in every panel and no panel carries code of its own for it.  A row is marked when
its key path is the path at fault or one of the paths read.  A row stays editable while it
is marked, and the marked value stays as the operator set it (see
:meth:`~spindoctor.ui.sim_editor.scene_panel.FieldRow.show_refusal_mark`).
"""

from collections.abc import Mapping

from spindoctor.sim.scene.errors import SimSceneValidationError

__all__ = ['REFUSED_STYLE', 'inner_reasons', 'refusal_reasons']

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
