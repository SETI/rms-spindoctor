"""The editor's panel for one star of the scene's ``stars`` list.

A star's tab holds a :class:`StarPanel`, whose controls are generated from the typed star
(:class:`~spindoctor.sim.scene.truth.Star`): the name, the catalog name, the position, the
magnitude, the spectral class, the smear, the PSF window, the navigability, the planted
catalog error, the magnitude change, and the unresolved companion.

An unset row shows the value used by the renderer: the positional name, the frame
center for the position, and the default PSF window.  :func:`star_position` reads a
star's catalog position the same way for the preview's marks and for a drag.
"""

import re
from collections.abc import Callable, Mapping
from typing import Any

from PyQt6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.fields import scene_value
from spindoctor.sim.scene.truth import Star
from spindoctor.sim.shared.stars import DEFAULT_PSF_SIZE
from spindoctor.ui.sim_editor.scene_panel import BlockControls, FieldRow, scrolled

__all__ = ['StarPanel', 'default_star_name', 'star_effective_values', 'star_position']


def default_star_name(index: int) -> str:
    """The name that the renderer gives an unnamed star from its position in the list.

    Parameters:
        index: The star's zero-based position in the scene's ``stars`` list.

    Returns:
        ``SIM-<index + 1>``.
    """
    return f'SIM-{index + 1}'


def star_position(star: Mapping[str, Any], frame: Mapping[str, Any]) -> tuple[float, float]:
    """A scene star's catalog position, read as the renderer reads it.

    An absent ``v`` or ``u`` reads as the center of the star's own scene frame.  A
    planted catalog error moves the drawn star off this position.

    Parameters:
        star: One entry of the ``stars`` list of ``frame``.
        frame: The scene that the star belongs to, which gives the frame size.

    Returns:
        The ``(v, u)`` position in pixel corner coordinates.
    """
    v = float(scene_value(star, 'v', frame['size_v'] / 2.0))
    u = float(scene_value(star, 'u', frame['size_u'] / 2.0))
    return v, u


def star_effective_values(scene: Mapping[str, Any], index: int) -> dict[str, Any]:
    """The renderer's value of each key of one star that it can say.

    The values follow from the star's position in the list and the frame size alone, so
    a scene that validation refuses for another reason still shows them.

    Parameters:
        scene: A scene mapping.
        index: The star's position in the scene's ``stars`` list.

    Returns:
        The values by key.
    """
    return {
        'name': default_star_name(index),
        'v': scene['size_v'] / 2.0,
        'u': scene['size_u'] / 2.0,
        'psf_size': list(DEFAULT_PSF_SIZE),
    }


class StarPanel:
    """The editor's controls for one entry of the scene's ``stars`` list.

    Parameters:
        index: The star's position in the scene's ``stars`` list.
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.
        on_delete: Called with the panel when the operator deletes the star.
    """

    def __init__(
        self,
        index: int,
        *,
        scene: Callable[[], dict[str, Any]],
        on_edit: Callable[['StarPanel'], None],
        on_delete: Callable[['StarPanel'], None],
    ) -> None:
        """Build the controls, the refusal line, and the delete button."""
        self.index = index
        self._scene = scene
        self._widget = QWidget()
        layout = QVBoxLayout(self._widget)
        #: The star's generated controls.
        self.controls = BlockControls(Star)
        self.controls.edited.connect(lambda: on_edit(self))
        layout.addWidget(scrolled(self.controls), stretch=1)
        #: The lines of a refusal that concern the star, hidden while there are none.
        self.refusal = QLabel()
        self.refusal.setWordWrap(True)
        self.refusal.setStyleSheet('color: #c62828;')
        self.refusal.hide()
        layout.addWidget(self.refusal)
        #: Deletes the star from the scene.
        self.delete_button = QPushButton('Delete star')
        self.delete_button.clicked.connect(lambda: on_delete(self))
        layout.addWidget(self.delete_button)
        for row in self.rows().values():
            row.before_set = self._refresh

    @property
    def widget(self) -> QWidget:
        """The panel's page, which the star's tab shows."""
        return self._widget

    def rows(self) -> dict[str, FieldRow]:
        """Every row, keyed by its dotted path within the star."""
        return self.controls.all_rows()

    def load(self, scene: Mapping[str, Any]) -> None:
        """Show the scene's star in the controls."""
        stars = scene.get('stars') or []
        star = stars[self.index] if self.index < len(stars) else None
        self.controls.load(star if isinstance(star, Mapping) else None)
        self.controls.show_unset(star_effective_values(scene, self.index))

    def save(self, scene: dict[str, Any]) -> None:
        """Write the star into the scene's ``stars`` list."""
        scene['stars'][self.index] = self.controls.block()

    def show_effective(self, scene: Mapping[str, Any]) -> None:
        """Show the renderer's value of each unset key."""
        self.controls.show_unset(star_effective_values(scene, self.index))

    def show_refusal(self, error: SimSceneValidationError | None) -> None:
        """Show each line of a refusal that refers to the star."""
        lines: list[str] = []
        if error is not None:
            for line in str(error).splitlines():
                _, _, rest = line.partition(': ')
                if re.search(rf'\bstars\[{self.index}\]', rest):
                    lines.append(rest)
        self.refusal.setText('\n'.join(lines))
        self.refusal.setVisible(bool(lines))

    def _refresh(self) -> None:
        """Show the renderer's values for the scene as it stands."""
        self.controls.show_unset(star_effective_values(self._scene(), self.index))
