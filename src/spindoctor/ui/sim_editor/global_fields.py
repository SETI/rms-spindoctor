"""Global scene fields for the General tab.

Image size, planted offset and camera roll, exposure, seed, the instrument
selector, the camera-rotation-fit override, midtime, closest planet, and the
ring timing fields.  ``GlobalFieldsMixin`` builds these rows and owns their
change handlers.  :func:`build_spk_error_panel` builds the panel of the planted
spacecraft-ephemeris error, which sits in the same tab.
"""

from collections.abc import Callable, Mapping
from typing import Any

from PyQt6.QtWidgets import QComboBox, QDoubleSpinBox, QFormLayout, QLineEdit, QSpinBox

from spindoctor.sim.instruments.catalog import (
    GENERIC_INSTRUMENT,
    load_instrument_catalog,
    sim_instrument_names,
)
from spindoctor.sim.scene.idealized import MIN_FRAME_SIZE_PX
from spindoctor.sim.scene.truth import SpkError
from spindoctor.ui.sim_editor.base import SimEditorBase
from spindoctor.ui.sim_editor.scene_panel import BlockPanel

# The seed the editor gives a scene it builds: a new scene, and a partial scene applied
# to the editor, which fills every absent header key with its default.
NEW_SCENE_RANDOM_SEED = 42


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


class GlobalFieldsMixin(SimEditorBase):
    """Builds and handles the General tab's global scene fields."""

    def _build_global_fields(self, gen_layout: QFormLayout) -> None:
        """Add the global scene-field rows to the General tab layout.

        Parameters:
            gen_layout: The General tab's form layout.
        """
        self._size_v_spin = QSpinBox()
        self._size_v_spin.setRange(MIN_FRAME_SIZE_PX, 9999)
        self._size_v_spin.setValue(self.sim_params['size_v'])
        self._size_v_spin.valueChanged.connect(self._on_size_v)
        gen_layout.addRow('Size V (height):', self._size_v_spin)

        self._size_u_spin = QSpinBox()
        self._size_u_spin.setRange(MIN_FRAME_SIZE_PX, 9999)
        self._size_u_spin.setValue(self.sim_params['size_u'])
        self._size_u_spin.valueChanged.connect(self._on_size_u)
        gen_layout.addRow('Size U (width):', self._size_u_spin)

        self._offset_v_spin = QDoubleSpinBox()
        self._offset_v_spin.setRange(-10000.0, 10000.0)
        self._offset_v_spin.setDecimals(3)
        self._offset_v_spin.setValue(self.sim_params['offset_v'])
        self._offset_v_spin.setToolTip(
            'Offsets are saved in the model but not shown in the preview.'
        )
        self._offset_v_spin.valueChanged.connect(self._on_offset_v)
        gen_layout.addRow('Offset V:', self._offset_v_spin)

        self._offset_u_spin = QDoubleSpinBox()
        self._offset_u_spin.setRange(-10000.0, 10000.0)
        self._offset_u_spin.setDecimals(3)
        self._offset_u_spin.setValue(self.sim_params['offset_u'])
        self._offset_u_spin.setToolTip(
            'Offsets are saved in the model but not shown in the preview.'
        )
        self._offset_u_spin.valueChanged.connect(self._on_offset_u)
        gen_layout.addRow('Offset U:', self._offset_u_spin)

        self._offset_rotation_spin = QDoubleSpinBox()
        self._offset_rotation_spin.setRange(-180.0, 180.0)
        self._offset_rotation_spin.setDecimals(3)
        self._offset_rotation_spin.setValue(self.sim_params['offset_rotation_deg'])
        self._offset_rotation_spin.setToolTip(
            'Planted camera roll (deg) about the boresight; recovered by navigation.'
        )
        self._offset_rotation_spin.valueChanged.connect(self._on_offset_rotation)
        gen_layout.addRow('Offset rotation (deg):', self._offset_rotation_spin)

        self._exposure_spin = QDoubleSpinBox()
        self._exposure_spin.setRange(0.001, 100000.0)
        self._exposure_spin.setDecimals(3)
        self._exposure_spin.setValue(float(self.sim_params['exposure_sec']))
        self._exposure_spin.setToolTip('Exposure time (sec); scales the cosmic-ray count.')
        self._exposure_spin.valueChanged.connect(self._on_exposure)
        gen_layout.addRow('Exposure (sec):', self._exposure_spin)

        # Random seed
        self._random_seed_spin = QSpinBox()
        self._random_seed_spin.setRange(0, 2147483647)
        self._random_seed_spin.setValue(self.sim_params['random_seed'])
        self._random_seed_spin.valueChanged.connect(self._on_random_seed)
        gen_layout.addRow('Random seed:', self._random_seed_spin)

        # Noise seed: -1 leaves the key out, so the detector noise follows the
        # random seed; any other value redraws only the detector's per-frame noise.
        self._noise_seed_spin = QSpinBox()
        self._noise_seed_spin.setRange(-1, 2147483647)
        self._noise_seed_spin.setSpecialValueText('Random seed')
        self._noise_seed_spin.setValue(int(self.sim_params.get('noise_seed', -1)))
        self._noise_seed_spin.setToolTip(
            'Seed for the detector noise alone; "Random seed" uses the random seed.'
        )
        self._noise_seed_spin.valueChanged.connect(self._on_noise_seed)
        gen_layout.addRow('Noise seed:', self._noise_seed_spin)

        # Instrument selector: drives the per-instrument noise / saturation /
        # PSF / unit settings the renderer applies (see
        # spindoctor.sim.instruments.resolvers).
        self._instrument_combo = QComboBox()
        # The generic (instrument-agnostic) frame, then every instrument config
        # file's camera.
        self._instrument_combo.addItems([GENERIC_INSTRUMENT, *sim_instrument_names()])
        self._select_instrument(str(self.sim_params.get('instrument', 'generic')))
        self._instrument_combo.setToolTip(
            'Camera the sim emulates; sets noise, saturation, PSF, and units.'
        )
        self._instrument_combo.currentTextChanged.connect(self._on_instrument)
        gen_layout.addRow('Instrument:', self._instrument_combo)

        # Camera-rotation fit override: blank inherits the instrument default,
        # on/off force whether navigation solves for a camera roll on this scene.
        self._fit_rotation_combo = QComboBox()
        self._fit_rotation_combo.addItems(['(inherit)', 'on', 'off'])
        self._fit_rotation_combo.setToolTip(
            'Force whether navigation fits a camera roll; (inherit) uses the instrument default.'
        )
        self._fit_rotation_combo.currentTextChanged.connect(self._on_fit_rotation)
        gen_layout.addRow('Fit camera rotation:', self._fit_rotation_combo)

        # Midtime (informational ISO timestamp carried on the scene).
        self._midtime_edit = QLineEdit(str(self.sim_params.get('midtime_utc') or ''))
        self._midtime_edit.setToolTip('Optional ISO UTC timestamp recorded on the scene.')
        self._midtime_edit.textChanged.connect(self._on_midtime)
        gen_layout.addRow('Midtime UTC:', self._midtime_edit)

        # Closest planet (for ring models)
        self._closest_planet_combo = QComboBox()
        self._closest_planet_combo.setEditable(True)
        self._closest_planet_combo.addItems(
            [
                'MERCURY',
                'VENUS',
                'EARTH',
                'MARS',
                'JUPITER',
                'SATURN',
                'URANUS',
                'NEPTUNE',
                'PLUTO',
            ]
        )
        closest_planet = self.sim_params.get('closest_planet', 'SATURN')
        if closest_planet:
            index = self._closest_planet_combo.findText(closest_planet)
            if index >= 0:
                self._closest_planet_combo.setCurrentIndex(index)
            else:
                self._closest_planet_combo.setCurrentText(closest_planet)
        self._closest_planet_combo.currentTextChanged.connect(self._on_closest_planet)
        gen_layout.addRow('Closest planet:', self._closest_planet_combo)

        # Time (TDB seconds)
        self._time_spin = QDoubleSpinBox()
        self._time_spin.setRange(-1e10, 1e10)
        self._time_spin.setDecimals(1)
        self._time_spin.setValue(self.sim_params.get('time', 0.0))
        self._time_spin.setToolTip('Current time in TDB seconds for ring calculations')
        self._time_spin.valueChanged.connect(self._on_time)
        gen_layout.addRow('Time (TDB sec):', self._time_spin)

        # Ring epoch (TDB seconds)
        self._epoch_spin = QDoubleSpinBox()
        self._epoch_spin.setRange(-1e10, 1e10)
        self._epoch_spin.setDecimals(1)
        self._epoch_spin.setValue(self.sim_params.get('ring_epoch', 0.0))
        self._epoch_spin.setToolTip('Ring epoch time in TDB seconds for ring mode calculations')
        self._epoch_spin.valueChanged.connect(self._on_epoch)
        gen_layout.addRow('Ring Epoch (TDB sec):', self._epoch_spin)

    # ---- Sim param handlers ----
    def _on_size_v(self, value: int) -> None:
        """Update the image height and refresh each unset body center."""
        self.sim_params['size_v'] = value
        self._refresh_all_body_derived_spins()
        self._updater.request_update()

    def _on_size_u(self, value: int) -> None:
        """Update the image width and refresh each unset body center."""
        self.sim_params['size_u'] = value
        self._refresh_all_body_derived_spins()
        self._updater.request_update()

    def _refresh_all_body_derived_spins(self) -> None:
        """Refresh the unset semi-axis c and center spins on every body tab."""
        for idx in range(len(self.sim_params['bodies'])):
            self._refresh_body_derived_spins(idx)

    def _on_offset_v(self, value: float) -> None:
        """Update the planted V offset."""
        self.sim_params['offset_v'] = value
        self._updater.request_update()

    def _on_offset_u(self, value: float) -> None:
        """Update the planted U offset."""
        self.sim_params['offset_u'] = value
        self._updater.request_update()

    def _on_offset_rotation(self, value: float) -> None:
        """Update the planted camera roll."""
        self.sim_params['offset_rotation_deg'] = float(value)
        self._updater.request_update()

    def _on_exposure(self, value: float) -> None:
        """Update the exposure time."""
        self.sim_params['exposure_sec'] = float(value)
        self._updater.request_update()

    def _on_fit_rotation(self, text: str) -> None:
        """Set, clear, or inherit the camera-rotation-fit override."""
        if text == 'on':
            self.sim_params['fit_camera_rotation'] = True
        elif text == 'off':
            self.sim_params['fit_camera_rotation'] = False
        else:
            self.sim_params.pop('fit_camera_rotation', None)
        self._updater.request_update()

    def _on_midtime(self, text: str) -> None:
        """Set or clear the informational midtime timestamp.

        The timestamp changes no pixel, but it changes the scene, and the full render
        and the verdict are shown only for the scene being edited, so the edit asks
        for an update like any other.
        """
        if text.strip():
            self.sim_params['midtime_utc'] = text.strip()
        else:
            self.sim_params.pop('midtime_utc', None)
        self._updater.request_update()

    def _on_random_seed(self, value: int) -> None:
        """Update the render RNG seed."""
        self.sim_params['random_seed'] = value
        self._updater.request_update()

    def _on_noise_seed(self, value: int) -> None:
        """Set the noise seed, or remove it at -1 so the random seed draws the noise."""
        if value < 0:
            self.sim_params.pop('noise_seed', None)
        else:
            self.sim_params['noise_seed'] = value
        self._updater.request_update()

    def _select_instrument(self, instrument: str) -> None:
        """Show a scene's instrument in the selector, and an alias as its camera.

        The selector lists each camera once by its own name, so an alias (such as
        ``sim`` for the generic entry) selects the camera it stands for.  If the
        catalog doesn't know the name, the selection stays as it is, and scene
        validation reports it.  The scene keeps the name it was written with.

        Parameters:
            instrument: The scene's ``instrument`` value.
        """
        try:
            name = load_instrument_catalog().canonical_name(instrument)
        except ValueError:
            return
        index = self._instrument_combo.findText(name)
        if index >= 0:
            self._instrument_combo.setCurrentIndex(index)

    def _on_instrument(self, text: str) -> None:
        """Update the emulated instrument and refresh the PSF preview."""
        self.sim_params['instrument'] = text or 'generic'
        self._update_psf_preview()
        # The Artifacts tab's mode rows enable or disable by the new instrument's
        # availability.  The scene panels show the new camera's values after the redraw.
        self._refresh_artifact_mode_availability()
        self._updater.request_update()

    def _on_closest_planet(self, text: str) -> None:
        """Set the closest-planet ring reference, uppercased; empty text removes the key."""
        if text.strip():
            self.sim_params['closest_planet'] = text.strip().upper()
        else:
            self.sim_params.pop('closest_planet', None)
        self._updater.request_update()

    def _on_time(self, value: float) -> None:
        """Update the scene time in TDB seconds."""
        self.sim_params['time'] = value
        self._updater.request_update()

    def _on_epoch(self, value: float) -> None:
        """Update the ring epoch in TDB seconds."""
        self.sim_params['ring_epoch'] = value
        self._updater.request_update()
