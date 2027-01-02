"""The simulated-image editor's main window.

``CreateSimulatedImageModel`` holds the edited scene and composes the editor from plain
objects: the scene panels, each of which owns one scene block's controls; the object
tabs (:class:`~spindoctor.ui.sim_editor.tabs.ObjectTabs`); the picture panel
(:class:`~spindoctor.ui.sim_editor.render_display.RenderDisplay`); the PSF preview; and
the scene files (:class:`~spindoctor.ui.sim_editor.scene_io.SceneFiles`).  Each object
reads the scene through a callable and reaches the others only through the callables
given to it by the window.  This module owns the new scene, the top-level layout, the
action buttons, and the visual-aid toggles.
"""

import argparse
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFormLayout,
    QHBoxLayout,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSlider,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from spindoctor.obs.obs_snapshot_inst import ObsSnapshotInst
from spindoctor.ui.sim_editor.artifacts_tab import ArtifactsPanel, build_artifacts_tab
from spindoctor.ui.sim_editor.detector import build_detector_panel, build_noise_panel
from spindoctor.ui.sim_editor.full_render import FullRender, render_full_frame
from spindoctor.ui.sim_editor.global_fields import (
    NEW_SCENE_RANDOM_SEED,
    PsfPreview,
    build_expected_panel,
    build_general_panel,
    build_instrument_config_panel,
    build_real_frame_panel,
    build_sky_counts_panel,
    build_spk_error_panel,
    build_sun_panel,
)
from spindoctor.ui.sim_editor.optics import build_optics_panel, build_oversample_panel
from spindoctor.ui.sim_editor.real_background import (
    LoadedFrame,
    load_background,
    real_frame_key,
)
from spindoctor.ui.sim_editor.render_display import RenderDisplay
from spindoctor.ui.sim_editor.scene_io import SceneFiles
from spindoctor.ui.sim_editor.scene_panel import ScenePanel
from spindoctor.ui.sim_editor.tabs import ObjectTabs
from spindoctor.ui.sim_editor.truth_declarations import TruthDeclarationsPanel
from spindoctor.ui.sim_editor.verdict import NavigatedFrame, navigated_frame
from spindoctor.ui.sim_editor.widgets import ParameterUpdater

# How long the editor waits after an edit before it runs the full render.
DEFAULT_FULL_RENDER_DELAY_SEC = 1.0
# The longest delay a Qt timer holds: its interval is a signed 32-bit count of
# milliseconds.
MAX_FULL_RENDER_DELAY_SEC = (2**31 - 1) / 1000.0
# How long the status bar shows a message from an object panel, in milliseconds.
STATUS_MESSAGE_MS = 8000
# The real-frame slider runs from 0 (none of the real frame) to this (all of it).
REAL_WEIGHT_STEPS = 100


class CreateSimulatedImageModel(QMainWindow):
    """Interactive editor for a simulated-image scene with a live preview."""

    def __init__(
        self,
        *,
        full_render_delay_sec: float = DEFAULT_FULL_RENDER_DELAY_SEC,
        full_render_work: Callable[[dict[str, Any]], FullRender] = render_full_frame,
        verdict_work: Callable[
            [dict[str, Any], ObsSnapshotInst | None], NavigatedFrame
        ] = navigated_frame,
        real_frame_work: Callable[[dict[str, Any]], LoadedFrame] = load_background,
    ) -> None:
        """Initialize the data model, build the UI, and render the first frame.

        Parameters:
            full_render_delay_sec: How long, in seconds, the editor waits after the
                last edit before it starts the full render.  Until then it shows the
                simulator's fast preview.
            full_render_work: The function that the full render's worker thread calls
                with its copy of the scene.
            verdict_work: The function that the verdict's worker thread calls with its
                copy of the scene and the real observation through which to warp a twin,
                or None.
            real_frame_work: The function that the real-frame loader's worker thread
                calls with its copy of the scene.
        """
        super().__init__()
        # The docs call this tool the sd_create_simulated_image scene editor.
        self.setWindowTitle('SpinDoctor Scene Editor')
        self.setMinimumSize(1300, 850)

        # A new scene sets only the keys that a scene requires.
        self.sim_params: dict[str, Any] = {
            'instrument': 'generic',
            'size_v': 512,
            'size_u': 512,
            'random_seed': NEW_SCENE_RANDOM_SEED,
        }

        # Edits are debounced into one redraw.
        self._updater = ParameterUpdater(140, self)
        self.display = RenderDisplay(
            self,
            scene=self._scene,
            panels=self._all_panels,
            on_select=self._show_object,
            on_moved=self._on_object_moved,
            full_render_delay_sec=full_render_delay_sec,
            full_render_work=full_render_work,
            verdict_work=verdict_work,
            real_frame_work=real_frame_work,
            show_message=self._show_message,
            on_background_refused=self._clear_real_background_check,
        )
        self._updater.update_requested.connect(self.display.update_image)
        self.psf_preview = PsfPreview(scene=self._scene)
        self.scene_files = SceneFiles(self, scene=self._scene, apply_scene=self.apply_scene)

        self._build_scene_panels()
        self.object_tabs = ObjectTabs(
            self,
            scene=self._scene,
            fixed_pages=self._build_fixed_pages(),
            request_update=self._updater.request_update,
            show_message=self._show_message,
            reload_frame_panel=lambda: self._general_panel.load(self.sim_params),
        )
        self._setup_ui()
        self.display.update_image()

    def _scene(self) -> dict[str, Any]:
        """The scene being edited."""
        return self.sim_params

    def _all_panels(self) -> list[ScenePanel]:
        """Every scene panel: the fixed ones, then each body's, ring's, and star's."""
        return [*self._scene_panels, *self.object_tabs.object_panels()]

    def _build_scene_panels(self) -> None:
        """Build the fixed scene panels, each owning one block's controls."""
        scene = self._scene
        self._detector_panel = build_detector_panel(scene, self._on_panel_edited)
        self._noise_panel = build_noise_panel(scene, self._on_panel_edited)
        self._optics_panel = build_optics_panel(scene, self._on_panel_edited)
        self._oversample_panel = build_oversample_panel(scene, self._on_panel_edited)
        self._spk_error_panel = build_spk_error_panel(scene, self._on_panel_edited)
        self._real_frame_panel = build_real_frame_panel(scene, self._on_panel_edited)
        self._artifacts_panel = ArtifactsPanel(scene=scene, on_edit=self._on_panel_edited)
        self._general_panel = build_general_panel(scene, self._on_panel_edited)
        self._sun_panel = build_sun_panel(scene, self._on_panel_edited)
        self._sky_counts_panel = build_sky_counts_panel(scene, self._on_panel_edited)
        self._expected_panel = build_expected_panel(scene, self._on_panel_edited)
        self._instrument_config_panel = build_instrument_config_panel(scene, self._on_panel_edited)
        self._declarations_panel = TruthDeclarationsPanel(scene, self._on_panel_edited)
        self._scene_panels: list[ScenePanel] = [
            self._general_panel,
            self._spk_error_panel,
            self._real_frame_panel,
            self._sun_panel,
            self._sky_counts_panel,
            self._expected_panel,
            self._instrument_config_panel,
            self._declarations_panel,
            self._detector_panel,
            self._noise_panel,
            self._artifacts_panel,
            self._optics_panel,
            self._oversample_panel,
        ]
        for panel in self._scene_panels:
            panel.load(self.sim_params)

    def _build_fixed_pages(self) -> list[tuple[QWidget, str]]:
        """Build the General, Optics, and Artifacts pages, and return each with its title."""
        # General tab (always first): the top-level keys, the ephemeris error, the PSF
        # preview, the background sky, and the expected outcome.
        general_tab = QWidget()
        gen_layout = QFormLayout(general_tab)
        gen_layout.addRow(self._general_panel.widget)
        gen_layout.addRow(self._spk_error_panel.widget)
        gen_layout.addRow(self._real_frame_panel.widget)
        gen_layout.addRow(self.psf_preview.group)
        gen_layout.addRow(self._sun_panel.widget)
        gen_layout.addRow(self._sky_counts_panel.widget)
        gen_layout.addRow(self._expected_panel.widget)
        gen_layout.addRow(self._instrument_config_panel.widget)
        gen_layout.addRow(self._declarations_panel.widget)
        # The General tab scrolls, so its rows keep their height on a short window.
        general_scroll = QScrollArea()
        general_scroll.setWidgetResizable(True)
        general_scroll.setWidget(general_tab)

        # The Optics tab: the optics block and the render's oversampling.
        optics_content = QWidget()
        optics_layout = QVBoxLayout(optics_content)
        optics_layout.addWidget(self._optics_panel.widget)
        optics_layout.addWidget(self._oversample_panel.widget)
        optics_layout.addStretch()
        self._optics_tab = QScrollArea()
        self._optics_tab.setWidgetResizable(True)
        self._optics_tab.setWidget(optics_content)

        self._artifacts_tab = build_artifacts_tab(
            self._artifacts_panel, self._detector_panel, self._noise_panel
        )
        return [
            (general_scroll, 'General'),
            (self._optics_tab, 'Optics'),
            (self._artifacts_tab, 'Artifacts'),
        ]

    def _setup_ui(self) -> None:
        """Lay out the picture, the status bar, the tabs, and the action buttons."""
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.addWidget(self.display.widget, stretch=2)

        status_bar = QStatusBar()
        status_bar.addWidget(self.display.status_label)
        status_bar.addPermanentWidget(self.display.saturation_label)
        status_bar.addPermanentWidget(self.display.units_label)
        status_bar.addPermanentWidget(self.display.image_kind_label)
        status_bar.addPermanentWidget(self.display.zoom_label)
        self.setStatusBar(status_bar)

        right = QVBoxLayout()
        right.addWidget(self.object_tabs.warning_label)
        right.addWidget(self.object_tabs.tab_widget, stretch=1)

        btns = QHBoxLayout()
        btns.addStretch()
        self._save_img_btn = QPushButton('Save Image (PNG)')
        self._save_img_btn.clicked.connect(self.display.save_image)
        btns.addWidget(self._save_img_btn)
        self._save_scene_btn = QPushButton('Save Scene (YAML)')
        self._save_scene_btn.clicked.connect(self.scene_files.save)
        btns.addWidget(self._save_scene_btn)
        self._load_scene_btn = QPushButton('Load Scene (YAML)')
        self._load_scene_btn.clicked.connect(self.scene_files.load)
        btns.addWidget(self._load_scene_btn)
        right.addLayout(btns)

        # Visual options with Exit button on same line
        vis_row = QHBoxLayout()
        self._visual_aids_check = QCheckBox('Show Visual Aids')
        self._visual_aids_check.setChecked(self.display.show_visual_aids)
        self._visual_aids_check.toggled.connect(self.display.set_visual_aids)
        vis_row.addWidget(self._visual_aids_check)
        self._zoom_sharp_check = QCheckBox('Sharp zoom')
        self._zoom_sharp_check.setChecked(True)
        self._zoom_sharp_check.toggled.connect(self.display.set_zoom_sharp)
        vis_row.addWidget(self._zoom_sharp_check)
        self._saturation_overlay_check = QCheckBox('Saturation overlay')
        self._saturation_overlay_check.setChecked(self.display.show_saturation_overlay)
        self._saturation_overlay_check.setToolTip(
            'Check this box to show pixels at or above the camera saturation level in red.'
        )
        self._saturation_overlay_check.toggled.connect(self.display.set_saturation_overlay)
        vis_row.addWidget(self._saturation_overlay_check)
        self._real_background_check = QCheckBox('Real frame')
        self._real_background_check.setToolTip(
            'Mix the real frame of the scene into the picture.  The picture then shows '
            'the frame read by the navigator, with the planted offset and roll.  Display only: '
            'it does not change any scene key or saved image.'
        )
        self._real_background_check.toggled.connect(self._on_real_background_toggled)
        vis_row.addWidget(self._real_background_check)
        self._real_weight_slider = QSlider(Qt.Orientation.Horizontal)
        self._real_weight_slider.setRange(0, REAL_WEIGHT_STEPS)
        self._real_weight_slider.setValue(REAL_WEIGHT_STEPS // 2)
        self._real_weight_slider.setToolTip('How much of the real frame shows: none to all.')
        self._real_weight_slider.setMaximumWidth(120)
        self._real_weight_slider.valueChanged.connect(self._on_real_weight_changed)
        vis_row.addWidget(self._real_weight_slider)
        self._show_real_frame_controls()
        vis_row.addStretch()
        exit_btn = QPushButton('Exit')
        exit_btn.clicked.connect(self.close)
        vis_row.addWidget(exit_btn)
        right.addLayout(vis_row)

        main_layout.addLayout(right, stretch=1)

    def apply_scene(self, params: dict[str, Any]) -> None:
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
        self.object_tabs.rebuild()
        self.psf_preview.refresh()
        self._show_real_frame_controls()
        self._updater.immediate_update()

    def _on_panel_edited(self, panel: ScenePanel) -> None:
        """Write an edited panel's block into the scene and redraw.

        Parameters:
            panel: The panel whose controls the operator edited.
        """
        panel.save(self.sim_params)
        # The frame's plate scale sets the bodies' ranges, and so their tab order.
        self.object_tabs.refresh_ranges()
        # The camera, the detector model, and the binning decide which artifact modes the
        # scene can use, and the camera and its published sigma decide the PSF shown by the preview.
        self._artifacts_panel.show_availability(self.sim_params)
        self._show_real_frame_controls()
        if panel is self._general_panel or panel is self._instrument_config_panel:
            self.psf_preview.refresh()
        self._updater.request_update()

    def _show_object(self, kind: str, data_index: int) -> None:
        """Show the tab of the object selected on the picture.

        Parameters:
            kind: ``'body'``, ``'ring'``, or ``'star'``.
            data_index: The object's index in the scene's list.
        """
        self.object_tabs.show_object(kind, data_index)

    def _on_object_moved(self, kind: str, data_index: int) -> None:
        """Show a dragged object's new position in its panel, and redraw at once.

        Parameters:
            kind: ``'body'``, ``'ring'``, or ``'star'``.
            data_index: The object's index in the scene's list.
        """
        self.object_tabs.reload_dragged(kind, data_index)
        self._updater.immediate_update()

    def _show_real_frame_controls(self) -> None:
        """Offer the real-frame checkbox only while the scene has a real frame.

        A scene that has lost its ``real_frame`` turns the background off.  The slider
        works only while the background is on.
        """
        named = real_frame_key(self.sim_params) is not None
        if not named and self._real_background_check.isChecked():
            self._real_background_check.setChecked(False)
        self._real_background_check.setEnabled(named)
        self._real_weight_slider.setEnabled(self._real_background_check.isChecked())

    def _on_real_background_toggled(self, shown: bool) -> None:
        """Show or hide the real frame, and enable the slider to match.

        Parameters:
            shown: True if the checkbox is checked.
        """
        self._real_weight_slider.setEnabled(shown)
        self.display.background.set_shown(shown)

    def _on_real_weight_changed(self, value: int) -> None:
        """Set how much of the real frame shows through the picture.

        Parameters:
            value: The slider's position, 0 through :data:`REAL_WEIGHT_STEPS`.
        """
        self.display.background.set_weight(value / REAL_WEIGHT_STEPS)

    def _clear_real_background_check(self) -> None:
        """Uncheck the real-frame checkbox, after the display turned the background off."""
        self._real_background_check.setChecked(False)

    def _show_message(self, text: str) -> None:
        """Show a sentence in the status bar."""
        status_bar = self.statusBar()
        if status_bar is not None:
            status_bar.showMessage(text, STATUS_MESSAGE_MS)

    def closeEvent(self, event: QCloseEvent | None) -> None:
        """Drop any edit or render still on its way, then close the window.

        Parameters:
            event: The close event.
        """
        self._updater.cancel()
        self.display.stop_full_renders()
        super().closeEvent(event)


def _delay_seconds(text: str) -> float:
    """Parse a command-line delay in seconds, refusing one a Qt timer can't hold.

    Parameters:
        text: The option's argument.

    Returns:
        The delay in seconds.

    Raises:
        argparse.ArgumentTypeError: If the text is not a finite number of seconds,
            0 or more, or is longer than :data:`MAX_FULL_RENDER_DELAY_SEC`.
    """
    try:
        seconds = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f'not a number of seconds: {text!r}') from exc
    if not math.isfinite(seconds) or seconds < 0.0:
        raise argparse.ArgumentTypeError(f'must be a finite number of seconds, 0 or more: {text!r}')
    if seconds > MAX_FULL_RENDER_DELAY_SEC:
        raise argparse.ArgumentTypeError(
            f'must be at most {MAX_FULL_RENDER_DELAY_SEC:.3f} seconds, the longest '
            f'interval a Qt timer holds: {text!r}'
        )
    return seconds


def build_arg_parser() -> argparse.ArgumentParser:
    """The scene editor's command-line parser.

    Kept separate from :func:`main` so ``--help`` and argument handling are
    testable without constructing a Qt application.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog='sd_create_simulated_image',
        description=(
            'SpinDoctor Scene Editor: an interactive editor for simulated-image '
            'scenes with a live preview.'
        ),
    )
    parser.add_argument(
        '--full-render-delay',
        type=_delay_seconds,
        default=DEFAULT_FULL_RENDER_DELAY_SEC,
        metavar='SECONDS',
        help=(
            'how long to wait after the last edit before replacing the fast preview '
            f'with the full render (default: {DEFAULT_FULL_RENDER_DELAY_SEC:g})'
        ),
    )
    parser.add_argument(
        'scene',
        nargs='?',
        type=Path,
        default=None,
        help=(
            'optional scene YAML to open on launch (the same files the Load '
            'Scene button reads); omitted, the editor starts with a blank scene'
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Launch the simulated-image scene editor as a standalone application.

    Parameters:
        argv: Command-line arguments (defaults to ``sys.argv[1:]``).  An
            optional positional scene path is loaded through the editor's
            Load Scene machinery after the window is built.
    """
    args = build_arg_parser().parse_args(argv)
    app = QApplication(sys.argv)
    window = CreateSimulatedImageModel(full_render_delay_sec=args.full_render_delay)
    if args.scene is not None:
        window.scene_files.load_file(args.scene)
    window.show()
    sys.exit(app.exec())
