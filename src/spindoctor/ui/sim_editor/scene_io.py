"""Scene file I/O: save the edited scene, and load a scene into the editor.

Wraps :func:`spindoctor.sim.scene.io.save_sim_scene` and
:func:`spindoctor.sim.scene.io.load_sim_scene` behind file dialogs.  A loaded scene
becomes the edited scene as it is, and each panel loads its own keys from it.
"""

from pathlib import Path
from typing import Any

from PyQt6.QtWidgets import QFileDialog, QMessageBox

from spindoctor.sim.scene.io import load_sim_scene, save_sim_scene
from spindoctor.sim.scene.truth_echo import stale_truth_declarations
from spindoctor.ui.sim_editor.render_display import RenderDisplayMixin

# How long the status bar shows the dropped-declaration notice, in milliseconds.
_STALE_DECLARATION_MESSAGE_MS = 10000


class SceneIoMixin(RenderDisplayMixin):
    """Save / load scenes and apply a loaded scene dict to the editor."""

    def _save_scene(self) -> None:
        """Prompt for a path and write the current scene as YAML."""
        filename, _ = QFileDialog.getSaveFileName(
            self,
            'Save Scene',
            'scene.yaml',
            'YAML Files (*.yaml *.yml)',
        )
        if not filename:
            return
        try:
            self._drop_stale_truth_declarations()
            save_sim_scene(self.sim_params, Path(filename))
        except Exception as e:
            QMessageBox.critical(self, 'Error', f'Failed to save scene:\n{e!s}')

    def _drop_stale_truth_declarations(self) -> None:
        """Remove the ``published_equals_truth`` paths an edit has made differ.

        Listing a path says its truth and published values are equal on purpose.
        An edit such as a read-noise change ends that, and the editor doesn't have a
        control for the list, so the stale paths are removed and the status bar
        names them.  The key goes when the list empties.  Removing a path changes the
        scene, so it asks for an update: the full render and the verdict are shown only
        for the scene being edited.
        """
        stale = stale_truth_declarations(self.sim_params)
        if len(stale) == 0:
            return
        kept = [path for path in self.sim_params['published_equals_truth'] if path not in stale]
        if kept:
            self.sim_params['published_equals_truth'] = kept
        else:
            del self.sim_params['published_equals_truth']
        self._updater.request_update()
        status_bar = self.statusBar()
        if status_bar is not None:
            status_bar.showMessage(
                f'Removed {", ".join(stale)} from published_equals_truth: an edit made '
                f'the published value differ from the planted one.',
                _STALE_DECLARATION_MESSAGE_MS,
            )

    def _load_scene(self) -> None:
        """Prompt for a path and load a scene YAML into the editor."""
        filename, _ = QFileDialog.getOpenFileName(
            self,
            'Load Scene',
            '',
            'YAML Files (*.yaml *.yml)',
        )
        if not filename:
            return
        self.load_scene_file(Path(filename))

    def load_scene_file(self, path: Path) -> None:
        """Load a scene YAML into the editor, reporting failures in a dialog.

        The shared loader behind the Load Scene button and the command-line
        scene argument: a scene that fails to parse or validate raises an
        error dialog and leaves the editor's current state untouched.

        Parameters:
            path: Path to the ``<scene_name>.yaml`` file to load.
        """
        try:
            self._apply_params_dict(load_sim_scene(path))
        except Exception as e:
            QMessageBox.critical(self, 'Error', f'Failed to load scene:\n{e!s}')

    def _apply_params_dict(self, params: dict[str, Any]) -> None:
        """Make a scene the edited scene, and show it in every panel.

        The scene is kept as it is, since the editor writes only the keys set by the
        operator: each panel loads its own keys, and a key left out of the scene shows
        the renderer's value.  The object tabs are rebuilt from the scene's objects.

        Parameters:
            params: The scene mapping.
        """
        scene = dict(params)
        for key in ('bodies', 'stars'):
            if key in scene:
                scene[key] = list(scene[key])
        self.sim_params = scene
        for panel in self._scene_panels:
            panel.load(scene)
        self._rebuild_dynamic_tabs()
        self._validate_ranges()
        self._update_psf_preview()
        self._updater.immediate_update()
