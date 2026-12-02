"""The simulated-image editor's main window.

``CreateSimulatedImageModel`` composes the scene panels, each of which owns one scene
block's controls, into one ``QMainWindow``.  This module owns the new scene, the
top-level layout, the pan / zoom / status-bar interaction, and the visual-aid toggles.
The object tabs, the render display, and the scene file I/O come from the mixins in
``tabs.py``, ``render_display.py``, and ``scene_io.py``.
"""

import argparse
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
from PyQt6.QtCore import QPointF, Qt, QTimer
from PyQt6.QtGui import QMouseEvent, QWheelEvent
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from spindoctor.ui.common import ZoomPanController
from spindoctor.ui.sim_editor.artifacts_tab import ArtifactsPanel, build_artifacts_tab
from spindoctor.ui.sim_editor.body import BodyPanel
from spindoctor.ui.sim_editor.detector import build_detector_panel, build_noise_panel
from spindoctor.ui.sim_editor.full_render import FullRender, FullRenderRunner, render_full_frame
from spindoctor.ui.sim_editor.global_fields import (
    NEW_SCENE_RANDOM_SEED,
    build_expected_panel,
    build_general_panel,
    build_sky_counts_panel,
    build_spk_error_panel,
)
from spindoctor.ui.sim_editor.optics import build_optics_panel, build_oversample_panel
from spindoctor.ui.sim_editor.ring import RingFeaturePanel, RingSystemPanel
from spindoctor.ui.sim_editor.scene_io import SceneIoMixin
from spindoctor.ui.sim_editor.scene_panel import ScenePanel
from spindoctor.ui.sim_editor.star import StarPanel
from spindoctor.ui.sim_editor.verdict import VerdictRunner, navigated_frame_summary
from spindoctor.ui.sim_editor.widgets import ImageLabel, ParameterUpdater

# How long the editor waits after an edit before it runs the full render.
DEFAULT_FULL_RENDER_DELAY_SEC = 1.0
# The longest delay a Qt timer holds: its interval is a signed 32-bit count of
# milliseconds.
MAX_FULL_RENDER_DELAY_SEC = (2**31 - 1) / 1000.0


class CreateSimulatedImageModel(SceneIoMixin):
    """Interactive editor for a simulated-image scene with a live preview."""

    def __init__(
        self,
        *,
        full_render_delay_sec: float = DEFAULT_FULL_RENDER_DELAY_SEC,
        full_render_work: Callable[[dict[str, Any]], FullRender] = render_full_frame,
        verdict_work: Callable[[dict[str, Any]], str] = navigated_frame_summary,
    ) -> None:
        """Initialize the data model, build the UI, and render the first frame.

        Parameters:
            full_render_delay_sec: How long, in seconds, the editor waits after the
                last edit before it starts the full render.  Until then it shows the
                simulator's fast preview.
            full_render_work: The function that the full render's worker thread calls
                with its copy of the scene.
            verdict_work: The function that the verdict's worker thread calls with its
                copy of the scene.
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

        # Render cache/meta
        self._current_image: np.ndarray | None = None
        self._last_meta: dict[str, Any] = {}
        # The scene that produced _current_image.  While the edited scene is
        # refused, the overlays and the hit test read this copy, so they match
        # the picture on screen.
        self._displayed_params: dict[str, Any] = {}
        # Whether _current_image is the full render, rather than the fast preview.
        self._showing_full_render = False
        # Whether the full render of the preview on screen has failed.
        self._full_render_failed = False
        self._base_pixmap = None
        # The panel of each body, in the order of the scene's bodies list.
        self._body_panels: list[BodyPanel] = []
        # The panel of each ring feature, in the order of the scene's features list, and
        # the ring system's panel, on the first feature's tab.
        self._ring_panels: list[RingFeaturePanel] = []
        self._ring_system_panel: RingSystemPanel | None = None
        # The panel of each star, in the order of the scene's stars list.
        self._star_panels: list[StarPanel] = []

        # View state
        self._zoom_factor = 1.0
        self._right_drag_active = False
        # ('body'/'star'/'ring', index)
        self._selected_model_key = None
        self._last_drag_img_vu = None
        # Track last valid (non-"+") tab for cancel behavior
        self._last_valid_tab_index = 0  # Start with General tab

        self._show_visual_aids = True
        self._show_saturation_overlay = False
        self._zoom_sharp = True

        self._updater = ParameterUpdater(140, self)
        self._updater.update_requested.connect(self._update_image)
        # The navigated frame's verdict renders off the UI thread (see verdict.py).
        self._verdict_runner = VerdictRunner(self, work=verdict_work)
        self._verdict_runner.ready.connect(self._show_verdict)
        self._verdict_runner.failed.connect(self._show_verdict_failure)
        # Each edit draws the fast preview.  Once the editor has been idle for the
        # delay, the full render runs off the UI thread (see full_render.py).
        self._full_render_runner = FullRenderRunner(self, work=full_render_work)
        self._full_render_runner.ready.connect(self._show_full_render)
        self._full_render_runner.failed.connect(self._show_full_render_failure)
        self._idle_timer = QTimer(self)
        self._idle_timer.setSingleShot(True)
        self._idle_timer.setInterval(round(full_render_delay_sec * 1000.0))
        self._idle_timer.timeout.connect(self._start_full_renders)

        self._setup_ui()
        self._update_image()

    def _setup_ui(self) -> None:
        """Build the window layout and wire the General tab and action buttons."""
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(10, 10, 10, 10)

        # Left image with zoom/pan
        left = QVBoxLayout()
        zoom_row = QHBoxLayout()
        zoom_row.addStretch()
        self._zoom_out_btn = QPushButton('Zoom -')
        self._zoom_out_btn.clicked.connect(self._zoom_out)
        zoom_row.addWidget(self._zoom_out_btn)
        self._zoom_in_btn = QPushButton('Zoom +')
        self._zoom_in_btn.clicked.connect(self._zoom_in)
        zoom_row.addWidget(self._zoom_in_btn)
        self._reset_view_btn = QPushButton('Reset View')
        self._reset_view_btn.clicked.connect(self._reset_view)
        zoom_row.addWidget(self._reset_view_btn)
        zoom_row.addStretch()
        left.addLayout(zoom_row)

        self._scroll_area = QScrollArea()
        self._scroll_area.setWidgetResizable(False)
        self._scroll_area.setMinimumSize(700, 700)
        self._scroll_area.setStyleSheet('background-color: #303000;')
        self._scroll_area.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._image_label = ImageLabel(
            self,
            self._on_press,
            self._on_move,
            self._on_release,
            self._on_wheel,
        )
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setStyleSheet('background-color: #800000;')
        self._image_label.setMouseTracking(True)
        self._scroll_area.setWidget(self._image_label)

        left.addWidget(self._scroll_area)
        main_layout.addLayout(left, stretch=2)

        # Status bar
        status_bar = QStatusBar()
        self._status_label = QLabel('V, U: --------, --------  Value: --')
        status_bar.addWidget(self._status_label)
        self._saturation_label = QLabel('')
        status_bar.addPermanentWidget(self._saturation_label)
        self._units_label = QLabel('')
        status_bar.addPermanentWidget(self._units_label)
        self._image_kind_label = QLabel('')
        status_bar.addPermanentWidget(self._image_kind_label)
        self._zoom_label = QLabel('Zoom: 1.00x')
        status_bar.addPermanentWidget(self._zoom_label)
        self.setStatusBar(status_bar)

        # Right tabs panel
        right = QVBoxLayout()

        # Warning label for range duplicates
        self._warning_label = QLabel('')
        self._warning_label.setStyleSheet('color: orange;')
        right.addWidget(self._warning_label)

        self._tabs = QTabWidget()
        self._tabs.setMovable(False)
        right.addWidget(self._tabs, stretch=1)

        # The scene panels, each owning one block's controls.
        def scene() -> dict[str, Any]:
            """The scene being edited."""
            return self.sim_params

        self._detector_panel = build_detector_panel(scene, self._on_panel_edited)
        self._noise_panel = build_noise_panel(scene, self._on_panel_edited)
        self._optics_panel = build_optics_panel(scene, self._on_panel_edited)
        self._oversample_panel = build_oversample_panel(scene, self._on_panel_edited)
        self._spk_error_panel = build_spk_error_panel(scene, self._on_panel_edited)
        self._artifacts_panel = ArtifactsPanel(scene=scene, on_edit=self._on_panel_edited)
        self._general_panel = build_general_panel(scene, self._on_panel_edited)
        self._sky_counts_panel = build_sky_counts_panel(scene, self._on_panel_edited)
        self._expected_panel = build_expected_panel(scene, self._on_panel_edited)
        self._scene_panels = [
            self._general_panel,
            self._spk_error_panel,
            self._sky_counts_panel,
            self._expected_panel,
            self._detector_panel,
            self._noise_panel,
            self._artifacts_panel,
            self._optics_panel,
            self._oversample_panel,
        ]
        for panel in self._scene_panels:
            panel.load(self.sim_params)

        # General tab (always first): the top-level keys, the ephemeris error, the PSF
        # preview, the background sky, and the expected outcome.
        general_tab = QWidget()
        gen_layout = QFormLayout(general_tab)
        gen_layout.addRow(self._general_panel.widget)
        gen_layout.addRow(self._spk_error_panel.widget)
        self._build_psf_preview(gen_layout)
        gen_layout.addRow(self._sky_counts_panel.widget)
        gen_layout.addRow(self._expected_panel.widget)

        # The Optics tab: the optics block and the render's oversampling.
        optics_content = QWidget()
        optics_layout = QVBoxLayout(optics_content)
        optics_layout.addWidget(self._optics_panel.widget)
        optics_layout.addWidget(self._oversample_panel.widget)
        optics_layout.addStretch()
        self._optics_tab = QScrollArea()
        self._optics_tab.setWidgetResizable(True)
        self._optics_tab.setWidget(optics_content)

        # Add General tab first, then the fixed Optics and Artifacts tabs.  The General
        # tab scrolls, so its rows keep their height on a short window.
        general_scroll = QScrollArea()
        general_scroll.setWidgetResizable(True)
        general_scroll.setWidget(general_tab)
        self._tabs.addTab(general_scroll, 'General')
        self._tabs.addTab(self._optics_tab, 'Optics')
        self._artifacts_tab = build_artifacts_tab(
            self._artifacts_panel, self._detector_panel, self._noise_panel
        )
        self._tabs.addTab(self._artifacts_tab, 'Artifacts')

        # The "+" tab, always last, has an empty page: choosing it offers a new object.
        self._add_tab_widget = QWidget()
        self._tabs.addTab(self._add_tab_widget, '+')
        self._tabs.currentChanged.connect(self._on_tab_changed)

        # Buttons row (no Add/Delete buttons - handled by tabs)
        btns = QHBoxLayout()
        btns.addStretch()

        self._save_img_btn = QPushButton('Save Image (PNG)')
        self._save_img_btn.clicked.connect(self._save_image)
        btns.addWidget(self._save_img_btn)

        self._save_scene_btn = QPushButton('Save Scene (YAML)')
        self._save_scene_btn.clicked.connect(self._save_scene)
        btns.addWidget(self._save_scene_btn)

        self._load_scene_btn = QPushButton('Load Scene (YAML)')
        self._load_scene_btn.clicked.connect(self._load_scene)
        btns.addWidget(self._load_scene_btn)

        right.addLayout(btns)

        # Visual options with Exit button on same line
        vis_row = QHBoxLayout()
        self._visual_aids_check = QCheckBox('Show Visual Aids')
        self._visual_aids_check.setChecked(self._show_visual_aids)
        self._visual_aids_check.stateChanged.connect(self._toggle_visual_aids)
        vis_row.addWidget(self._visual_aids_check)
        self._zoom_sharp_check = QCheckBox('Sharp zoom')
        self._zoom_sharp_check.setChecked(self._zoom_sharp)
        self._zoom_sharp_check.stateChanged.connect(self._toggle_zoom_sharp)
        vis_row.addWidget(self._zoom_sharp_check)
        self._saturation_overlay_check = QCheckBox('Saturation overlay')
        self._saturation_overlay_check.setChecked(self._show_saturation_overlay)
        self._saturation_overlay_check.setToolTip(
            'Highlight pixels at or above the instrument saturation DN in red.'
        )
        self._saturation_overlay_check.toggled.connect(self._toggle_saturation_overlay)
        vis_row.addWidget(self._saturation_overlay_check)
        vis_row.addStretch()
        exit_btn = QPushButton('Exit')
        exit_btn.clicked.connect(self.close)
        vis_row.addWidget(exit_btn)
        right.addLayout(vis_row)

        main_layout.addLayout(right, stretch=1)
        # Initialize common zoom/pan controller for left-button pan and wheel zoom
        self._zoom_ctl = ZoomPanController(
            label=self._image_label,
            scroll_area=self._scroll_area,
            get_zoom=lambda: self._zoom_factor,
            set_zoom=lambda z: setattr(self, '_zoom_factor', float(z)),
            update_display=self._update_display,
            set_zoom_label_text=lambda s: self._zoom_label.setText(s),
        )

    # ---- Event handlers: pan/zoom ----
    def _on_panel_edited(self, panel: ScenePanel) -> None:
        """Write an edited panel's block into the scene and redraw.

        Parameters:
            panel: The panel whose controls the operator edited.
        """
        panel.save(self.sim_params)
        # The camera, the detector model, and the binning decide which artifact modes the
        # scene can use, and the camera decides the PSF shown by the preview.
        self._artifacts_panel.show_availability(self.sim_params)
        if panel is self._general_panel:
            self._update_psf_preview()
        self._updater.request_update()

    def _on_press(self, event: QMouseEvent) -> None:
        """Start a left-button pan or right-button object selection."""
        if event.button() == Qt.MouseButton.LeftButton:
            self._zoom_ctl.on_mouse_press(event)
            self._image_label.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif event.button() == Qt.MouseButton.RightButton:
            # Select model at cursor
            img_v, img_u = self._label_pos_to_image_vu(event.position())
            self._select_model_at(img_v, img_u)
            self._right_drag_active = True
            self._last_drag_img_vu = (img_v, img_u)

    def _on_move(self, event: QMouseEvent) -> None:
        """Pan or drag the selected object and update the status bar."""
        self._zoom_ctl.on_mouse_move(event)
        # status
        self._update_status_bar(event.position())

        # Right-drag to move selected model
        if self._right_drag_active and self._selected_model_key is not None:
            img_v, img_u = self._label_pos_to_image_vu(event.position())
            self._move_selected_by(img_v, img_u)

    def _on_release(self, event: QMouseEvent) -> None:
        """End a left-button pan or right-button drag."""
        if event.button() == Qt.MouseButton.LeftButton:
            self._zoom_ctl.on_mouse_release(event)
        elif event.button() == Qt.MouseButton.RightButton:
            self._right_drag_active = False
            self._last_drag_img_vu = None

    def _on_wheel(self, event: QWheelEvent) -> None:
        """Zoom the preview on a wheel event."""
        self._zoom_ctl.on_wheel(event)

    def _zoom_in(self) -> None:
        """Zoom in about the viewport center."""
        # The ZoomPanController's center-anchored zoom is identical to the
        # open-coded version (it wraps this window's scroll area + zoom state).
        if self._base_pixmap is not None:
            self._zoom_ctl.zoom_in_center()

    def _zoom_out(self) -> None:
        """Zoom out about the viewport center."""
        if self._base_pixmap is not None:
            self._zoom_ctl.zoom_out_center()

    def _zoom_at_point(
        self,
        factor: float,
        viewport_x: int,
        viewport_y: int,
        scaled_x: float,
        scaled_y: float,
    ) -> None:
        """Zoom by ``factor`` anchored at a viewport point."""
        if self._base_pixmap is None:
            return
        # The ZoomPanController owns the zoom clamp + no-op short-circuit, so
        # delegate directly instead of re-deriving the clamped zoom here.
        self._zoom_ctl.zoom_at_point(factor, viewport_x, viewport_y, scaled_x, scaled_y)

    def _reset_view(self) -> None:
        """Reset the zoom to 1x and refresh the display."""
        self._zoom_factor = 1.0
        self._zoom_label.setText(f'Zoom: {self._zoom_factor:.2f}x')
        self._update_display()

    def _label_pos_to_image_vu(self, label_pos: QPointF) -> tuple[float, float]:
        """Convert a label position to an image (v, u) position.

        A Qt event position is already a continuous pixel corner coordinate, the
        same measure a scene states every position in, and the zoom divide keeps
        it continuous.  Taking the whole number first would quantize the result to
        multiples of ``1 / zoom``, and at zoom 1 no cursor position could then
        name a pixel's center at all.

        Parameters:
            label_pos: Cursor position in label coordinates.

        Returns:
            ``(v, u)`` in image pixel corner coordinates.
        """
        img_u = float(label_pos.x()) / self._zoom_factor
        img_v = float(label_pos.y()) / self._zoom_factor
        return img_v, img_u

    def _update_status_bar(self, label_pos: QPointF) -> None:
        """Update the status bar with the cursor's (v, u) and pixel value.

        The printed position is the continuous pixel corner one; the sampled pixel
        is the one containing it, which is its floor.

        Parameters:
            label_pos: Cursor position in label coordinates.
        """
        self._zoom_label.setText(f'Zoom: {self._zoom_factor:.2f}x')
        if self._current_image is None:
            self._status_label.setText('V, U: --------, --------  Value: --')
            return
        img_v, img_u = self._label_pos_to_image_vu(label_pos)
        height, width = self._current_image.shape
        if 0 <= img_v < height and 0 <= img_u < width:
            v0 = int(img_v)
            u0 = int(img_u)
            val = self._current_image[v0, u0]
            self._status_label.setText(f'V, U: {img_v:8.2f}, {img_u:8.2f}  Value: {val:9.6f}')
        else:
            self._status_label.setText('V, U: --------, --------  Value: --')

    # ---- Visual toggles ----
    def _toggle_visual_aids(self, state: Any) -> None:
        """Toggle the body/star/ring center overlays."""
        if isinstance(state, Qt.CheckState):
            self._show_visual_aids = state is Qt.CheckState.Checked
        elif isinstance(state, int):
            self._show_visual_aids = state == cast(int, Qt.CheckState.Checked.value)
        else:
            self._show_visual_aids = False
        if self._current_image is not None:
            self._base_pixmap = None
            self._display_image()

    def _toggle_zoom_sharp(self, state: Any) -> None:
        """Toggle nearest-neighbor (sharp) vs smooth zoom scaling."""
        self._zoom_sharp = state == int(cast(int, Qt.CheckState.Checked.value))
        self._update_display()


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
        window.load_scene_file(args.scene)
    window.show()
    sys.exit(app.exec())
