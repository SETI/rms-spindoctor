"""One artifact mode's controls in the simulated-image editor, generated from its parameters.

Each mode of the artifact-mode registry gets a :class:`ModePanel`: a group whose check
box says whether the scene sets the mode, holding one generated row per parameter
(:class:`~spindoctor.ui.sim_editor.scene_panel.BlockControls` over the mode's
parameter type, :attr:`~spindoctor.sim.artifact_modes.params.ArtifactMode.params_type`).
A registered mode therefore gets a panel with each parameter's range, choices, meaning,
and unset value read from the registry.  Checking the group writes an empty map for the
mode, and a parameter key appears in the map only once its row is set.

An unset row shows the value used by the renderer for the key: the scene's camera's
value, from its shape defaults or, under the ``detector_artifacts`` group of
``instrument_defaults``, its map for the mode; else the registry default; else the value
computed by the renderer, such as the lines cut by a truncated frame's ``fraction`` or a
centered window (:func:`~spindoctor.sim.artifact_modes.unset_render_values`).

``dead_pixels`` and ``dead_columns`` take a fixed ``count`` in place of
``expected_events``, and a map may set one of the two keys, so setting either row
unsets the other.

A mode that the scene's camera does not offer, or that its detector chain does not
render, is grayed out, and its tooltip gives the reason.  While the scene sets such a
mode, its check box stays enabled, so the operator can remove it.
"""

from collections.abc import Callable, Mapping
from typing import Any

from PyQt6.QtWidgets import QGroupBox, QVBoxLayout

from spindoctor.sim.artifact_modes.params import ArtifactMode
from spindoctor.ui.sim_editor.scene_panel import BlockControls

__all__ = ['ModePanel']


class ModePanel:
    """The controls of one artifact mode: whether the scene sets it, and its parameters.

    Parameters:
        mode: The registered mode.
        on_edit: Called after each edit of the panel's controls.
    """

    def __init__(self, mode: ArtifactMode, *, on_edit: Callable[[], None]) -> None:
        """Build the mode's group and one generated row per parameter, the mode unset."""
        self.mode = mode
        self._on_edit = on_edit
        #: The mode's group; its check box says whether the scene sets the mode.
        self.group = QGroupBox(mode.label)
        self.group.setCheckable(True)
        self.group.setChecked(False)
        #: The generated rows of the mode's parameters.
        self.controls = BlockControls(mode.params_type)
        QVBoxLayout(self.group).addWidget(self.controls)
        # Why the scene cannot use the mode, or None when it can.
        self._reason: str | None = None
        # Whether the camera's detector artifacts turn the mode on.
        self._camera_default = False
        self.group.toggled.connect(self._on_toggled)
        self.controls.edited.connect(on_edit)
        count = mode.count_alternative
        if count is not None:
            activation = mode.activation
            self.controls.rows[count].edited.connect(lambda: self._keep_one(count, activation))
            self.controls.rows[activation].edited.connect(lambda: self._keep_one(activation, count))
        self._refresh_state()

    def is_set(self) -> bool:
        """Whether the scene sets the mode."""
        return self.group.isChecked()

    def load(self, values: Mapping[str, Any] | None) -> None:
        """Show a scene's map for the mode, or the unset mode for None.

        Parameters:
            values: The scene's map for the mode, or None when the scene leaves it out.
        """
        self.group.blockSignals(True)
        self.group.setChecked(values is not None)
        self.group.blockSignals(False)
        self.controls.load(values)
        self._refresh_state()

    def block(self) -> dict[str, Any] | None:
        """The mode's map, empty while every key is unset, or None when the mode is unset."""
        return self.controls.block() if self.is_set() else None

    def show_unset(self, values: Mapping[str, Any]) -> None:
        """Show the renderer's value in each unset row.

        Parameters:
            values: The renderer's value of each parameter.
        """
        self.controls.show_unset(values)

    def show_availability(
        self,
        reason: str | None,
        *,
        camera_default: bool,
        keys: Mapping[str, str] | None = None,
    ) -> None:
        """Gray the mode out when the scene cannot use it, and each key ignored by the scene.

        Parameters:
            reason: Why the scene cannot use the mode, or None when it can.
            camera_default: Whether the camera's detector artifacts turn the mode on.
            keys: Why the scene ignores each such key of the mode; None keeps the keys
                as last shown.
        """
        self._reason = reason
        self._camera_default = camera_default
        if keys is not None:
            self.controls.show_unavailable(keys)
        self._refresh_state()

    def _refresh_state(self) -> None:
        """Enable the group while the scene can use the mode or sets it, and say why not.

        The parameter controls are enabled only while the mode is set and the scene can
        use it, so a set mode that the scene cannot use stays removable but not editable.
        """
        self.group.setEnabled(self._reason is None or self.is_set())
        self.controls.setEnabled(self._reason is None and self.group.isChecked())
        title = self.mode.label
        if self._camera_default:
            title += ' (camera default)'
        self.group.setTitle(title)
        tip = f'{self.mode.name}: {self.mode.summary}'
        tip += f'\n\n{self.mode.activation}: {self.mode.activation_semantics}.'
        if self._camera_default:
            tip += (
                '\n\nThe camera detector artifacts turn this mode on. Each key set here '
                f"replaces the camera's value for that key, and {self.mode.activation} 0 "
                'turns the mode off.'
            )
        if self._reason is not None:
            tip = f'{self._reason}\n\n{tip}'
        self.group.setToolTip(tip)

    def _on_toggled(self, checked: bool) -> None:
        """Set or remove the mode, then pass the edit on.

        Removing the mode clears its parameters, so setting it again starts from an empty map.
        """
        if not checked:
            self.controls.load(None)
        self._refresh_state()
        self._on_edit()

    def _keep_one(self, edited: str, other: str) -> None:
        """Unset ``other`` once ``edited`` is set, since a map may set one of the two.

        Parameters:
            edited: The key whose row the operator edited.
            other: The key that excludes it.
        """
        rows = self.controls.rows
        if rows[edited].is_set() and rows[other].is_set():
            rows[other].load(None)
            self._on_edit()
