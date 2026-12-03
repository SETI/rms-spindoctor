"""Shared state base class for the simulated-image editor mixins.

The editor is composed from one mixin per schema block (global fields, noise,
stray light, background stars, body / ring / star tabs, tab management,
render / display, scene I/O).  Every mixin needs the same widget references and
data model, so this base declares them once as annotations and every mixin
inherits it.  It also declares the handful of methods one mixin calls on
another; the owning mixin overrides each with the real implementation, so the
declarations here exist only to let mypy resolve the cross-mixin calls (they
are never invoked on the base itself).
"""

from typing import Any

import numpy as np
from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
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
    """Declares the editor's shared widgets, data model, and mixin seams."""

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
    _syncing: bool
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
    _general_tab: QWidget
    _add_tab_widget: QWidget

    # ---- General tab: global fields ----
    _size_v_spin: QSpinBox
    _size_u_spin: QSpinBox
    _offset_v_spin: QDoubleSpinBox
    _offset_u_spin: QDoubleSpinBox
    _offset_rotation_spin: QDoubleSpinBox
    _exposure_spin: QDoubleSpinBox
    _random_seed_spin: QSpinBox
    _noise_seed_spin: QSpinBox
    _instrument_combo: QComboBox
    _fit_rotation_combo: QComboBox
    _midtime_edit: QLineEdit
    _closest_planet_combo: QComboBox
    _time_spin: QDoubleSpinBox
    _epoch_spin: QDoubleSpinBox

    # ---- Scene panels: each owns one block's controls ----
    _scene_panels: list[ScenePanel]
    _body_panels: list[BodyPanel]
    _ring_panels: list[RingFeaturePanel]
    _ring_system_panel: RingSystemPanel | None
    _star_panels: list[StarPanel]
    _detector_panel: BlockPanel
    _noise_panel: BlockPanel

    _optics_panel: BlockPanel
    _oversample_panel: TopLevelPanel
    _spk_error_panel: BlockPanel

    # ---- Optics tab ----
    _optics_tab: QWidget

    # ---- Artifacts tab: fixed tab and its groups ----
    _artifacts_tab: QWidget
    _artifacts_panel: ArtifactsPanel

    # ---- General tab: PSF preview ----
    _psf_group: QGroupBox
    _psf_image_label: QLabel
    _psf_info_label: QLabel

    # ---- General tab: background sky (sky_counts) ----
    _sky_counts_check: QCheckBox
    _sky_density_slider: QSlider
    _sky_density_spin: QDoubleSpinBox
    _sky_a_spin: QDoubleSpinBox
    _sky_b_spin: QDoubleSpinBox
    _sky_diffuse_spin: QDoubleSpinBox
    _star_scatter_check: QCheckBox
    _star_scatter_spin: QDoubleSpinBox

    # ---- General tab: expected outcome (test-only) ----
    _expected_group: QGroupBox
    _expected_status_combo: QComboBox
    _expected_tier_combo: QComboBox
    _expected_reason_edit: QLineEdit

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

    # ---- Cross-mixin seams (each owning mixin overrides its own) ----
    def _update_psf_preview(self) -> None:
        """Refresh the PSF preview inset (implemented in RenderDisplayMixin)."""
        raise NotImplementedError

    def _find_tab_by_properties(self, kind: str, data_index: int) -> int | None:
        """Locate a tab by kind and index (implemented in TabsMixin)."""
        raise NotImplementedError

    def _update_tab_titles(self) -> None:
        """Rebuild tabs to keep titles sorted (implemented in TabsMixin)."""
        raise NotImplementedError

    def _validate_ranges(self) -> None:
        """Warn on duplicate body ranges (implemented in TabsMixin)."""
        raise NotImplementedError

    def _delete_tab_by_index(self, kind: str, data_index: int) -> None:
        """Delete an object tab (implemented in TabsMixin)."""
        raise NotImplementedError

    def _rebuild_dynamic_tabs(self) -> None:
        """Rebuild the object tabs from the data model (TabsMixin)."""
        raise NotImplementedError

    def _sky_value(self, key: str) -> float:
        """The value a sky_counts control shows (implemented in BackgroundStarsMixin)."""
        raise NotImplementedError

    def _set_sky_widgets_enabled(self, enabled: bool) -> None:
        """Enable/disable the sky_counts widgets (BackgroundStarsMixin)."""
        raise NotImplementedError

    def _select_instrument(self, instrument: str) -> None:
        """Show a scene's instrument in the selector (GlobalFieldsMixin)."""
        raise NotImplementedError
