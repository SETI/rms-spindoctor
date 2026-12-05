"""Scene file I/O: save the edited scene, and load a scene into the editor.

Wraps :func:`spindoctor.sim.scene.io.save_sim_scene` and
:func:`spindoctor.sim.scene.io.load_sim_scene` behind file dialogs.  A loaded scene
becomes the edited scene as it is, and each panel loads its own keys from it.  A scene
refused by validation is not saved, and the error dialog gives the reason.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PyQt6.QtWidgets import QFileDialog, QMessageBox, QWidget

from spindoctor.sim.scene.io import load_sim_scene, save_sim_scene


class SceneFiles:
    """Saves the edited scene to a YAML file, and loads one into the editor."""

    def __init__(
        self,
        parent: QWidget,
        *,
        scene: Callable[[], dict[str, Any]],
        apply_scene: Callable[[dict[str, Any]], None],
    ) -> None:
        """Store the window and the scene's accessors.

        Parameters:
            parent: The window, the parent of the file and error dialogs.
            scene: Returns the edited scene.
            apply_scene: Makes a loaded scene the edited scene.
        """
        self._parent = parent
        self._scene = scene
        self._apply_scene = apply_scene

    def save(self) -> None:
        """Prompt for a path and write the edited scene as YAML.

        Every value set by the operator is written as it is.  When validation refuses
        the scene, the file is not written and an error dialog gives the reason.
        """
        filename, _ = QFileDialog.getSaveFileName(
            self._parent,
            'Save Scene',
            'scene.yaml',
            'YAML Files (*.yaml *.yml)',
        )
        if not filename:
            return
        try:
            save_sim_scene(self._scene(), Path(filename))
        except Exception as e:
            QMessageBox.critical(self._parent, 'Error', f'Failed to save scene:\n{e!s}')

    def load(self) -> None:
        """Prompt for a path and load a scene YAML into the editor."""
        filename, _ = QFileDialog.getOpenFileName(
            self._parent,
            'Load Scene',
            '',
            'YAML Files (*.yaml *.yml)',
        )
        if not filename:
            return
        self.load_file(Path(filename))

    def load_file(self, path: Path) -> None:
        """Load a scene YAML into the editor, reporting failures in a dialog.

        The shared loader behind the Load Scene button and the command-line
        scene argument: a scene that fails to parse or validate raises an
        error dialog and leaves the editor's current state untouched.

        Parameters:
            path: Path to the ``<scene_name>.yaml`` file to load.
        """
        try:
            self._apply_scene(load_sim_scene(path))
        except Exception as e:
            QMessageBox.critical(self._parent, 'Error', f'Failed to load scene:\n{e!s}')
