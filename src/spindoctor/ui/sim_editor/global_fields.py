"""The scene panels of the General tab.

The scalar keys at the top level of the scene (image size, planted offset and roll,
exposure, seeds, camera, timing, and the star catalog scatter), the Sun, the
background sky, the planted spacecraft-ephemeris error, and the test-only expected
outcome.  Each panel
is generated from the scene's field table.  The tab also holds :class:`PsfPreview`, an
inset of the camera's star PSF.
"""

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QGroupBox, QLabel, QVBoxLayout

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.sim.instruments.catalog import GENERIC_INSTRUMENT, sim_instrument_names
from spindoctor.sim.instruments.navigator_link import resolve_sim_inst_config
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.idealized import SceneSun
from spindoctor.sim.scene.truth import Expected, SkyCounts, SpkError
from spindoctor.sim.scene.validate import parse_scene
from spindoctor.support.status_reason import NavStatusReason
from spindoctor.ui.sim_editor.scene_panel import BlockPanel, TopLevelPanel

# The seed given by the editor to a new scene.
NEW_SCENE_RANDOM_SEED = 42

#: The top-level keys edited by the general panel, in the order of its rows.
GENERAL_KEYS = (
    'instrument',
    'size_v',
    'size_u',
    'exposure_sec',
    'offset_v',
    'offset_u',
    'offset_rotation_deg',
    'random_seed',
    'noise_seed',
    'star_catalog_scatter_px',
    'fit_camera_rotation',
    'midtime_utc',
    'closest_planet',
    'time',
    'ring_epoch',
)

# The planets offered for closest_planet.
_PLANETS = (
    'MERCURY',
    'VENUS',
    'EARTH',
    'MARS',
    'JUPITER',
    'SATURN',
    'URANUS',
    'NEPTUNE',
    'PLUTO',
)


def instrument_choices(_scene: Mapping[str, Any]) -> list[str]:
    """The cameras offered for ``instrument``: the generic frame, then each catalog camera.

    Parameters:
        _scene: A scene mapping.

    Returns:
        The camera names.
    """
    return [GENERIC_INSTRUMENT, *sim_instrument_names()]


def general_effective_values(scene: Mapping[str, Any]) -> dict[str, Any]:
    """The value used by the renderer for each general key that it derives from another.

    The detector noise follows the random seed while the scene leaves ``noise_seed``
    out.  Every other general key falls back to its declared default.

    Parameters:
        scene: A scene mapping.

    Returns:
        Each such key's value; empty when validation refuses the scene.
    """
    try:
        typed = parse_scene(scene)
    except SimSceneValidationError:
        return {}
    return {'noise_seed': typed.random_seed}


def build_general_panel(
    scene: Callable[[], dict[str, Any]], on_edit: Callable[[BlockPanel], None]
) -> TopLevelPanel:
    """Build the panel of the scalar keys at the top level of the scene.

    Parameters:
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.

    Returns:
        The panel.
    """
    return TopLevelPanel(
        GENERAL_KEYS,
        effective=general_effective_values,
        scene=scene,
        on_edit=on_edit,
        title='Frame',
        choices={'instrument': instrument_choices, 'closest_planet': lambda _scene: _PLANETS},
    )


def build_sun_panel(
    scene: Callable[[], dict[str, Any]], on_edit: Callable[[BlockPanel], None]
) -> BlockPanel:
    """Build the panel of the Sun's direction, ``sun``.

    Parameters:
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.

    Returns:
        The panel.
    """
    return BlockPanel(
        'sun',
        SceneSun,
        effective=lambda _scene: {},
        scene=scene,
        on_edit=on_edit,
        title='Sun',
    )


def build_sky_counts_panel(
    scene: Callable[[], dict[str, Any]], on_edit: Callable[[BlockPanel], None]
) -> BlockPanel:
    """Build the panel of the background sky, ``sky_counts``.

    Parameters:
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.

    Returns:
        The panel.
    """
    return BlockPanel(
        'sky_counts',
        SkyCounts,
        effective=lambda _scene: {},
        scene=scene,
        on_edit=on_edit,
        title='Background sky',
    )


def build_expected_panel(
    scene: Callable[[], dict[str, Any]], on_edit: Callable[[BlockPanel], None]
) -> BlockPanel:
    """Build the panel of the navigation outcome expected by the tests, ``expected``.

    Parameters:
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.

    Returns:
        The panel.
    """
    return BlockPanel(
        'expected',
        Expected,
        effective=lambda _scene: {},
        scene=scene,
        on_edit=on_edit,
        title='Expected outcome (test-only)',
        choices={'status_reason': lambda _scene: [reason.value for reason in NavStatusReason]},
    )


def spk_error_unused_keys(scene: Mapping[str, Any]) -> dict[str, str]:
    """The ``spk_error`` displacement keys, while the scene leaves the reference range out.

    The displacement at an object scales with the reference range, so it is zero while
    the reference range is left out.

    Parameters:
        scene: A scene mapping.

    Returns:
        The reason for each displacement key, or an empty mapping when the scene sets
        the reference range.
    """
    block = scene.get('spk_error')
    if isinstance(block, Mapping) and block.get('reference_range_km') is not None:
        return {}
    reason = 'The displacement is zero until the reference range is set.'
    return {'dv_px': reason, 'du_px': reason}


def build_spk_error_panel(
    scene: Callable[[], dict[str, Any]], on_edit: Callable[[BlockPanel], None]
) -> BlockPanel:
    """Build the panel of the planted spacecraft-ephemeris error, ``spk_error``.

    The block's keys have fixed defaults, so the panel shows them.  It also shows a
    refusal of another key that refers to ``spk_error``, such as a body's range, which the
    parallax needs.

    Parameters:
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.

    Returns:
        The panel.
    """
    return BlockPanel(
        'spk_error',
        SpkError,
        effective=lambda _scene: {},
        scene=scene,
        on_edit=on_edit,
        title='Spacecraft ephemeris error',
        unavailable=spk_error_unused_keys,
        related_refusals=True,
    )


class PsfPreview:
    """A collapsible inset of the scene camera's star PSF, with its sigma and FWHM."""

    def __init__(self, *, scene: Callable[[], dict[str, Any]]) -> None:
        """Build the inset, collapsed.

        Parameters:
            scene: Returns the edited scene.
        """
        self._scene = scene
        self.group = QGroupBox('PSF preview')
        self.group.setCheckable(True)
        self.group.setChecked(False)
        psf_layout = QVBoxLayout(self.group)
        self.image_label = QLabel()
        self.image_label.setVisible(False)
        self.info_label = QLabel()
        self.info_label.setVisible(False)
        psf_layout.addWidget(self.image_label)
        psf_layout.addWidget(self.info_label)
        self.group.toggled.connect(self._on_toggled)

    def _on_toggled(self, checked: bool) -> None:
        """Show or hide the inset, and draw it when expanded."""
        self.image_label.setVisible(checked)
        self.info_label.setVisible(checked)
        if checked:
            self.refresh()

    def refresh(self) -> None:
        """Draw the scene camera's star PSF into the inset, if it is expanded."""
        if not self.group.isChecked():
            return
        inst_config = resolve_sim_inst_config(DEFAULT_CONFIG, self._scene().get('instrument'))
        sigma = inst_config.star_psf_sigma
        size = 25
        coords = np.arange(size) - size // 2
        vv, uu = np.meshgrid(coords.astype(float), coords.astype(float), indexing='ij')
        patch = np.exp(-(vv**2 + uu**2) / (2.0 * sigma**2))
        patch_uint8 = np.ascontiguousarray((patch * 255.0).astype(np.uint8))
        qimage = QImage(
            patch_uint8.tobytes(), size, size, size, QImage.Format.Format_Grayscale8
        ).copy()
        pixmap = QPixmap.fromImage(qimage).scaled(
            96,
            96,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self.image_label.setPixmap(pixmap)
        self.info_label.setText(f'sigma = {sigma:.2f} px    FWHM = {2.3548 * sigma:.2f} px')
