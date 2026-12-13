"""The scene panels of the General tab.

The scalar keys at the top level of the scene (image size, planted offset and roll,
exposure, seeds, camera, timing, the star catalog scatter, and the star smear), the Sun, the
background sky, the planted spacecraft-ephemeris error, and the test-only expected
outcome.  Each panel
is generated from the scene's field table.  The tab also holds :class:`PsfPreview`, an
inset of the camera's star PSF, and :class:`TruthDeclarationsPanel`, the list of paths
the scene declares equal to their published values, each with a remove button.
"""

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QGroupBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.sim.instruments.catalog import GENERIC_INSTRUMENT, sim_instrument_names
from spindoctor.sim.instruments.navigator_link import resolve_sim_inst_config
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.idealized import SceneSun
from spindoctor.sim.scene.truth import Expected, SpkError
from spindoctor.sim.scene.truth_echo import stale_truth_declarations
from spindoctor.sim.scene.truth_sky import SkyCounts, sky_counts_law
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
    'star_smear',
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
    out, and the star smear is the zero vector while the scene leaves it out.  Every other
    general key falls back to its declared default.

    Parameters:
        scene: A scene mapping.

    Returns:
        Each such key's value; empty when validation refuses the scene.
    """
    try:
        typed = parse_scene(scene)
    except SimSceneValidationError:
        return {}
    smear = (0.0, 0.0) if typed.star_smear is None else typed.star_smear
    return {'noise_seed': typed.random_seed, 'star_smear': smear}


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


def sky_counts_effective_values(scene: Mapping[str, Any]) -> dict[str, Any]:
    """The count-law coefficients used by the renderer for a scene's ``sky_counts`` block.

    Parameters:
        scene: A scene mapping.

    Returns:
        The ``a`` and ``b`` of the law at the scene's ``galactic_latitude_deg``; empty when
        the scene sets no latitude or sets one outside 0 to 90 degrees.
    """
    block = scene.get('sky_counts')
    if not isinstance(block, Mapping):
        return {}
    latitude = block.get('galactic_latitude_deg')
    if isinstance(latitude, bool) or not isinstance(latitude, int | float):
        return {}
    if not 0.0 <= latitude <= 90.0:
        return {}
    a, b = sky_counts_law(float(latitude))
    return {'a': a, 'b': b}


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
        effective=sky_counts_effective_values,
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


class TruthDeclarationsPanel:
    """The scene's ``published_equals_truth`` declarations, each with a remove button.

    The panel has no add control: a declaration only means something beside the
    ``instrument_config`` override that repeats the truth value, and ``instrument_config``
    is set in the scene file.  A declaration that has gone stale is marked, and the
    validator's refusal of it shows in the panel, so the operator can remove it and
    clear the refusal.  Removing one declaration leaves every other declaration as
    loaded.

    Parameters:
        scene: Returns the scene being edited.
        on_edit: Called with the panel after a declaration is removed.
    """

    #: The scene key the panel edits.
    key = 'published_equals_truth'

    def __init__(self, scene: Callable[[], dict[str, Any]], on_edit: Callable[[Any], None]) -> None:
        """Build the group, the declaration rows, and the refusal line."""
        self._scene = scene
        self._on_edit = on_edit
        self._paths: list[str] = []
        self._stale: set[str] = set()
        # A value that is not a list is the validator's to refuse, and the panel leaves it.
        self._not_a_list = False
        self._group = QGroupBox('Declared equal to published values')
        layout = QVBoxLayout(self._group)
        self._rows = QVBoxLayout()
        layout.addLayout(self._rows)
        #: The lines of a refusal about the declarations, hidden while there are none.
        self.refusal = QLabel()
        self.refusal.setWordWrap(True)
        self.refusal.setStyleSheet('color: #c62828;')
        self.refusal.hide()
        layout.addWidget(self.refusal)
        self._group.hide()

    @property
    def widget(self) -> QWidget:
        """The panel's group box, hidden while the scene declares nothing."""
        return self._group

    @property
    def paths(self) -> list[str]:
        """The declared truth paths, in the scene's order."""
        return list(self._paths)

    @property
    def stale_paths(self) -> list[str]:
        """The declared truth paths marked stale, in the scene's order."""
        return [path for path in self._paths if path in self._stale]

    def remove(self, path: str) -> None:
        """Remove one declaration and tell the window.

        Parameters:
            path: The declared truth path to remove; every other path stays.
        """
        self._paths.remove(path)
        self._stale.discard(path)
        self._rebuild()
        self._on_edit(self)

    def _rebuild(self) -> None:
        """Show one row for each declared path, marking the stale ones."""
        while self._rows.count():
            item = self._rows.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.deleteLater()
        for path in self._paths:
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            label = QLabel(f'{path} (stale)' if path in self._stale else path)
            if path in self._stale:
                label.setStyleSheet('color: #c62828;')
            row_layout.addWidget(label, stretch=1)
            button = QPushButton('Remove')
            button.setObjectName(f'remove_{path}')
            button.clicked.connect(lambda _checked=False, p=path: self.remove(p))
            row_layout.addWidget(button)
            self._rows.addWidget(row)
        self._group.setVisible(bool(self._paths))

    def load(self, scene: Mapping[str, Any]) -> None:
        """Show the scene's declarations."""
        value = scene.get(self.key)
        self._not_a_list = value is not None and not isinstance(value, list | tuple)
        self._paths = [str(path) for path in value] if isinstance(value, list | tuple) else []
        self._stale = set()
        self.refusal.hide()
        self._rebuild()

    def save(self, scene: dict[str, Any]) -> None:
        """Write the declarations into the scene, removing the key when none remain."""
        if self._not_a_list:
            return
        if self._paths:
            scene[self.key] = list(self._paths)
        else:
            scene.pop(self.key, None)

    def show_effective(self, scene: Mapping[str, Any]) -> None:
        """Clear the stale marks, since validation accepts the scene."""
        if self._stale:
            self._stale = set()
            self._rebuild()

    def show_refusal(self, error: SimSceneValidationError | None) -> None:
        """Show each line of a refusal about the declarations, and mark the stale ones.

        Parameters:
            error: Why validation refuses the scene, or None when it accepts it.
        """
        lines: list[str] = []
        stale: set[str] = set()
        if error is not None:
            lines = [
                line.partition(': ')[2] for line in str(error).splitlines() if self.key in line
            ]
            # An unrelated refusal can stop validation before the declarations are checked,
            # so the stale paths are found on their own rather than from the refusal text.
            try:
                stale = set(stale_truth_declarations(self._scene())) & set(self._paths)
            except (SimSceneValidationError, TypeError, AttributeError):
                stale = set()
        if stale != self._stale:
            self._stale = stale
            self._rebuild()
        self.refusal.setText('\n'.join(lines))
        self.refusal.setVisible(bool(lines))
