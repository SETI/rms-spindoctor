"""The window state shared by the simulated-image editor's tab, display, and scene-file code.

The window composes the scene panels, the object tabs (``TabsMixin``), the render display
(``RenderDisplayMixin``), and the scene file I/O (``SceneIoMixin``).  Each of the three
mixins builds on the one before it, in that order, so each calls the methods of the ones
before it directly.  This base declares the widgets and the data model that they share.
"""

from typing import Any

import numpy as np
from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QGroupBox,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QWidget,
)

from spindoctor.ui.common import ZoomPanController
from spindoctor.ui.sim_editor.artifacts_tab import ArtifactsPanel
from spindoctor.ui.sim_editor.body import BodyPanel
from spindoctor.ui.sim_editor.full_render import FullRenderRunner
from spindoctor.ui.sim_editor.ring import RingFeaturePanel, RingSystemPanel
from spindoctor.ui.sim_editor.scene_panel import BlockPanel, ScenePanel, TopLevelPanel
from spindoctor.ui.sim_editor.star import StarPanel
from spindoctor.ui.sim_editor.verdict import VerdictRunner
from spindoctor.ui.sim_editor.widgets import ImageLabel, ParameterUpdater


class SimEditorBase(QMainWindow):
    """Declares the editor's shared widgets and data model."""

    # ---- Data model and render cache ----
    sim_params: dict[str, Any]
    _current_image: np.ndarray | None
    _last_meta: dict[str, Any]
    _displayed_params: dict[str, Any]
    _showing_full_render: bool
    _full_render_failed: bool
    _base_pixmap: QPixmap | None

    # ---- View / interaction state ----
    _zoom_factor: float
    _right_drag_active: bool
    _selected_model_key: tuple[str, int] | None
    _last_drag_img_vu: tuple[float, float] | None
    _last_valid_tab_index: int
    _show_visual_aids: bool
    _show_saturation_overlay: bool
    _zoom_sharp: bool
    _updater: ParameterUpdater
    _verdict_runner: VerdictRunner
    _full_render_runner: FullRenderRunner
    _idle_timer: QTimer
    _zoom_ctl: ZoomPanController

    # ---- Left image panel ----
    _scroll_area: QScrollArea
    _image_label: ImageLabel
    _status_label: QLabel
    _saturation_label: QLabel
    _units_label: QLabel
    _image_kind_label: QLabel
    _zoom_label: QLabel

    # ---- Right tabs panel ----
    _warning_label: QLabel
    _tabs: QTabWidget
    _add_tab_widget: QWidget
    _optics_tab: QWidget
    _artifacts_tab: QWidget

    # ---- Scene panels: each owns one block's controls ----
    _scene_panels: list[ScenePanel]
    _general_panel: TopLevelPanel
    _sky_counts_panel: BlockPanel
    _expected_panel: BlockPanel
    _spk_error_panel: BlockPanel
    _detector_panel: BlockPanel
    _noise_panel: BlockPanel
    _optics_panel: BlockPanel
    _oversample_panel: TopLevelPanel
    _artifacts_panel: ArtifactsPanel
    _body_panels: list[BodyPanel]
    _ring_panels: list[RingFeaturePanel]
    _ring_system_panel: RingSystemPanel | None
    _star_panels: list[StarPanel]

    # ---- General tab: PSF preview ----
    _psf_group: QGroupBox
    _psf_image_label: QLabel
    _psf_info_label: QLabel

    # ---- Action buttons and visual toggles ----
    _save_img_btn: QPushButton
    _save_scene_btn: QPushButton
    _load_scene_btn: QPushButton
    _visual_aids_check: QCheckBox
    _zoom_sharp_check: QCheckBox
    _saturation_overlay_check: QCheckBox

    def _all_panels(self) -> list[ScenePanel]:
        """Every scene panel: the fixed ones, then each body's, ring's, and star's."""
        system = [] if self._ring_system_panel is None else [self._ring_system_panel]
        return [
            *self._scene_panels,
            *self._body_panels,
            *self._ring_panels,
            *system,
            *self._star_panels,
        ]
