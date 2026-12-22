"""Scene panels: each owns the editor's controls for one block of the scene.

A scene panel builds its widgets, loads them from a scene mapping, writes its block
back into a scene mapping, and shows, for each key left out of the scene, the value
used by the renderer.  The window talks to a panel only through :class:`ScenePanel`.

A flat block's controls are generated from the typed scene's field table
(:mod:`spindoctor.sim.scene.declare`) by
:class:`~spindoctor.ui.sim_editor.block_controls.BlockControls`, which builds one
:class:`~spindoctor.ui.sim_editor.field_row.FieldRow` per field.  A field whose type no
generated control edits is listed in
:attr:`~spindoctor.ui.sim_editor.block_controls.BlockControls.exceptions`, and the panel
that owns the block hand-writes its control or documents it as set in YAML only.

A key whose values come from the camera, such as a gain state or a filter, offers a
list of the camera's choices.  A key that the scene does not use, given its camera or
its other keys, is grayed out, with the reason in its tooltip, and a cross-field rule
that refuses the block shows the validator's message in the panel.

:class:`BlockPanel` edits one top-level block, and :class:`TopLevelPanel` edits a few
scalar keys at the top level of the scene.
"""

import re
import typing
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any, Protocol

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QGroupBox,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.truth import Scene
from spindoctor.sim.scene.validate import validate_scene
from spindoctor.ui.sim_editor.block_controls import BlockControls
from spindoctor.ui.sim_editor.field_row import FieldRow, refusal_reasons

__all__ = [
    'BlockPanel',
    'ScenePanel',
    'TopLevelPanel',
    'limit_row',
    'scrolled',
]


def scrolled(contents: QWidget) -> QScrollArea:
    """A scroll area that shows ``contents`` at its width, scrolling only down."""
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setWidget(contents)
    return scroll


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
        unavailable: Returns, for a scene, why the scene does not
            use each such key, given its camera or its other keys, keyed by its path in
            the block; None when it cannot say, as for a scene that validation refuses,
            which leaves the rows as they are.
        flags: The key paths that are written true or left out.
        related_refusals: Whether the panel also shows a refusal line about a key
            outside the block whose reason refers to the block's key, such as a rule that
            makes another block's key required while this block is set.
        unusable_choices: Returns, for a scene, why it cannot use some of the choices of
            a choice key, keyed by the key's path and then by the choice; the key's menu
            grays those choices.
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
        unavailable: Callable[[Mapping[str, Any]], Mapping[str, str] | None] | None = None,
        flags: Collection[str] = (),
        related_refusals: bool = False,
        unusable_choices: Callable[[Mapping[str, Any]], Mapping[str, Mapping[Any, str]]]
        | None = None,
    ) -> None:
        """Build the panel's group, its generated controls, and its refusal line."""
        self.key = key
        self._unusable_choices = unusable_choices
        self._effective = effective
        self._scene = scene
        self._choices = dict(choices or {})
        self._unavailable = unavailable
        self._related_refusals = related_refusals
        self._group = QGroupBox(title or key)
        self.controls = self._build_controls(block, flags)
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
        for entries in self.controls.keyed_lists():
            entries.before_add = self._refresh

    def _build_controls(self, block: type, flags: Collection[str]) -> BlockControls:
        """The panel's generated controls: a row or group for every key of the block.

        Parameters:
            block: The block's typed dataclass.
            flags: The key paths that are written true or left out.
        """
        return BlockControls(
            block,
            choice_keys=self._choices.keys(),
            flag_keys=flags,
            prefix=f'{self.key}.' if self.key else '',
        )

    def _concerns(self, path: str) -> bool:
        """Whether a refused key path lies inside the panel's block."""
        return path == self.key or path.startswith(f'{self.key}.')

    def _refresh(self) -> None:
        """Show the renderer's values for the scene as it is now, if validation accepts it.

        An edit elsewhere, such as turning on the camera's noise, changes those values
        before the debounced redraw would show them.
        """
        scene = self._scene()
        try:
            validate_scene(scene)
        except SimSceneValidationError:
            self.show_refused()
            return
        self.show_effective(scene)

    def show_refused(self) -> None:
        """Show each unset row as a refused scene leaves it."""
        self.controls.show_refused()

    def _offer_choices(self, scene: Mapping[str, Any]) -> None:
        """List, in each choice key's row, the values the scene's camera offers."""
        self.controls.set_choices(
            {path: source(scene) for path, source in self._choices.items()},
            unusable=self._unusable_choices(scene) if self._unusable_choices else None,
        )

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
        self._show_unavailable(scene)

    def _show_unavailable(self, scene: Mapping[str, Any]) -> None:
        """Gray out the keys that the scene's camera does not use, when the panel can say.

        The callback returns None when it cannot assess the scene, which leaves each row as
        it is, and an empty mapping when every key is usable.
        """
        if self._unavailable is not None:
            reasons = self._unavailable(scene)
            if reasons is not None:
                self.controls.show_unavailable(reasons)

    @staticmethod
    def _refusal_parts(error: SimSceneValidationError) -> list[tuple[str, str]]:
        """The ``(key path, reason)`` of each problem in a refusal.

        The pairs come from the refusal's issues, the same source that marks the rows.  A
        refusal that carries no issues is split from its text, one ``<source>: <path>:
        <reason>`` line at a time.
        """
        if error.issues:
            return [(issue.path, issue.message) for issue in error.issues]
        parts: list[tuple[str, str]] = []
        for line in str(error).splitlines():
            _, _, rest = line.partition(': ')
            path, _, reason = rest.partition(': ')
            parts.append((path, reason))
        return parts

    def show_refusal(self, error: SimSceneValidationError | None) -> None:
        """Show each line of a refusal about a key of the block.

        A validation line reads ``<source>: <block>.<key>: <reason>``; the panel shows
        the part after the source.  Choice keys follow the scene's camera even while the
        scene is refused, so a camera change lists the new camera's values, and so do the
        keys that the camera does not use.
        """
        lines: list[str] = []
        if error is not None:
            self._offer_choices(self._scene())
            self.show_refused()
            self._show_unavailable(self._scene())
            for path, reason in self._refusal_parts(error):
                named = self._related_refusals and re.search(rf'\b{self.key}\b', reason)
                if self._concerns(path) or named:
                    lines.append(f'{path}: {reason}' if path else reason)
        self.refusal.setText('\n'.join(lines))
        self.refusal.setVisible(bool(lines))
        self.controls.mark_refused(refusal_reasons(error, prefix=self.key))


class TopLevelPanel(BlockPanel):
    """A scene panel for a few scalar keys at the top level of the scene.

    Parameters:
        keys: The top-level keys that the panel edits.
        effective: Returns, for a scene validation accepts, the renderer's value of
            each key that it can say.
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.
        title: The panel's group title.
        choices: For each key whose values the panel offers, returns those values; the
            key's row lists them.
    """

    def __init__(
        self,
        keys: Collection[str],
        *,
        effective: Callable[[Mapping[str, Any]], Mapping[str, Any]],
        scene: Callable[[], dict[str, Any]],
        on_edit: Callable[['BlockPanel'], None],
        title: str,
        choices: Mapping[str, ChoiceSource] | None = None,
    ) -> None:
        """Build the panel's group with a row for each key."""
        self.keys = tuple(keys)
        super().__init__(
            '',
            Scene,
            effective=effective,
            scene=scene,
            on_edit=on_edit,
            title=title,
            choices=choices,
        )

    def _build_controls(self, block: type, flags: Collection[str]) -> BlockControls:
        """A row for each of the panel's keys."""
        return BlockControls(block, keys=self.keys, choice_keys=self._choices.keys())

    def _concerns(self, path: str) -> bool:
        """Whether a refused key path is one of the panel's keys."""
        return path in self.keys

    def load(self, scene: Mapping[str, Any]) -> None:
        """Show the scene's values of the panel's keys."""
        self._offer_choices(scene)
        self.controls.load({key: scene[key] for key in self.keys if key in scene})

    def save(self, scene: dict[str, Any]) -> None:
        """Write each set key into the scene, and remove each unset one."""
        block = self.controls.block()
        for key in self.keys:
            if key in block:
                scene[key] = block[key]
            else:
                scene.pop(key, None)


def limit_row(row: FieldRow, *, low: float | None = None, high: float | None = None) -> None:
    """Narrow a number row's limits to a bound set by another key, as a rule requires.

    The limits keep the value shown by the row, so a value that the rule refuses stays
    shown and validation reports it.  A bound of None restores the row's own limit.

    Parameters:
        row: A row whose value control holds a float.
        low: The smallest value that the rule accepts, or None.
        high: The largest value that the rule accepts, or None.
    """
    box = typing.cast(QDoubleSpinBox, row.editor)
    value = box.value()
    minimum = row.control.minimum if low is None else max(row.control.minimum, min(low, value))
    maximum = row.control.maximum if high is None else min(row.control.maximum, max(high, value))
    # Signals stay blocked: the new limits hold the value, so the box keeps it.
    box.blockSignals(True)
    box.setRange(minimum, maximum)
    box.blockSignals(False)
    row.show_current()
