"""The scene panels for the ``detector`` and ``noise`` blocks: the chain a frame is read by.

Every key of both blocks, the ``vidicon`` sub-block of ``noise`` included, gets a control
generated from the field table (see :mod:`spindoctor.ui.sim_editor.scene_panel`).  A key
left out of the scene shows the value used by the renderer for it and stays out of the
saved scene.

A ``detector`` key left out keeps the camera's value, in the scene's readout mode.  The
binning, gain state, downlink table, and filter offer the camera's own choices: its
readout modes, the gain states of the selected mode, its downlink tables, and its
filter combinations.  A downlink table or contour step is grayed out while the frame's
quantization does not read it, and a filter or downlink table on a camera that catalogs
none is grayed out too.  The reference exposure is grayed out on a detector chain that
ignores it: the chains that read it are declared in
:data:`~spindoctor.sim.render.detector.chain.EXPOSURE_REF_READERS`.

A ``noise`` key left out is off or zero (except ``cosmic_ray_amplitude_e``, which is the
full well) unless ``artifacts.instrument_defaults`` turns on the camera's own value.  A
noise key that the scene's detector chain ignores is grayed out: the chains declare the
keys that they read in :data:`~spindoctor.sim.render.detector.chain.NOISE_KEYS_READ`.
"""

import dataclasses
import typing
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any

from spindoctor.sim.instruments.resolvers import (
    cataloged_binnings,
    cataloged_filters,
    default_downlink_table_name,
    downlink_table_names,
    has_optics_cover,
    has_surface_scale,
    resolve_data_units,
    resolve_detector_defaults,
    resolve_detector_model,
)
from spindoctor.sim.render.detector.chain import EXPOSURE_REF_READERS, NOISE_KEYS_READ
from spindoctor.sim.render.detector.params import DetectorParams
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.declare import declared_value, scene_key
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.fields import DEFAULT_BINNING
from spindoctor.sim.scene.truth import Scene
from spindoctor.sim.scene.truth_detector import QUANTIZATION_READERS, DetectorOverride, Noise
from spindoctor.sim.scene.validate import parse_scene
from spindoctor.ui.sim_editor.block_controls import BlockControls
from spindoctor.ui.sim_editor.scene_panel import BlockPanel, ChoiceSource

__all__ = [
    'PLATE_SCALE_KEY',
    'DetectorPanel',
    'build_detector_panel',
    'build_noise_panel',
    'detector_effective_values',
    'detector_unusable_choices',
    'detector_unused_keys',
    'noise_effective_values',
    'noise_unused_keys',
]

# The noise keys the renderer's detector parameters hold under the same name and unit.
_SAME_NAME_KEYS = (
    'poisson',
    'cosmic_ray_events_per_pixel_per_sec',
    'cosmic_ray_readout_dwell_sec',
    'cosmic_ray_amplitude_e',
    'cosmic_ray_spread_px',
    'dark_current_e_per_sec',
    'calibration_column_residual_e',
    'calibration_pixel_residual_e',
)

# The detector keys the renderer's detector parameters hold under the same name and unit.
_SAME_NAME_DETECTOR_KEYS = (
    'gain_state',
    'binning',
    'detector_model',
    'bias_dn',
    'saturation_dn',
    'exposure_ref_sec',
    'quantization',
    'missing_data_rate',
)


#: The detector key that the field of view row of the Frame panel edits, in place of a
#: control of the Detector panel.
PLATE_SCALE_KEY = 'sky_pixel_scale_arcsec'


def _block_paths(block: type, prefix: str = '') -> list[str]:
    """Every key path of a typed block, the keys of its nested blocks included."""
    paths: list[str] = []
    hints = typing.get_type_hints(block)
    for item in dataclasses.fields(block):
        inner = [arg for arg in typing.get_args(hints[item.name]) if dataclasses.is_dataclass(arg)]
        if inner:
            paths += _block_paths(typing.cast(type, inner[0]), f'{prefix}{item.name}.')
        else:
            paths.append(f'{prefix}{item.name}')
    return paths


# Every key path of the noise block.
_NOISE_PATHS = tuple(_block_paths(Noise))
_CALIBRATION_RESIDUALS = ('calibration_column_residual_e', 'calibration_pixel_residual_e')


def _resolved(scene: Mapping[str, Any]) -> tuple[Scene, DetectorParams] | None:
    """The typed scene and its resolved detector parameters, or None when refused."""
    try:
        typed = parse_scene(scene)
    except SimSceneValidationError:
        return None
    return typed, resolve_render_settings(typed, preview=True).detector


def noise_effective_values(scene: Mapping[str, Any]) -> dict[str, Any]:
    """The value used by the renderer for each key of a scene's ``noise`` block.

    Parameters:
        scene: A scene mapping.

    Returns:
        Each key's value, with a mapping for the ``vidicon`` sub-block; empty when
        validation refuses the scene.
    """
    resolved = _resolved(scene)
    if resolved is None:
        return {}
    detector = resolved[1]
    values: dict[str, Any] = {key: getattr(detector, key) for key in _SAME_NAME_KEYS}
    values['read_noise_dn'] = detector.read_noise_e / detector.gain_e_per_dn
    values['vidicon'] = {
        'read_noise_line_dn': detector.vidicon_read_noise_line_dn,
        'read_noise_pixel_dn': detector.vidicon_read_noise_pixel_dn,
    }
    return values


def noise_unused_keys(scene: Mapping[str, Any]) -> dict[str, str] | None:
    """The ``noise`` keys that the scene's detector chain ignores, each with the reason.

    Parameters:
        scene: A scene mapping.

    Returns:
        The reason for each key path, or None when the scene's camera or detector model
        cannot be resolved, since the detector chain is then unknown.  Another rule's
        refusal of the scene does not matter.
    """
    block = scene.get('detector')
    instrument = scene.get('instrument')
    try:
        chain = resolve_detector_model(instrument, block if isinstance(block, Mapping) else None)
        data_units = resolve_data_units(instrument)
    except ValueError:
        return None
    read = NOISE_KEYS_READ.get(chain)
    if read is None:
        return None
    reason = f'This scene uses the {chain} detector model. That model ignores this key.'
    reasons = {path: reason for path in _NOISE_PATHS if path not in read}
    if data_units == 'raw_dn':
        raw_reason = 'The simulator applies this residual only to a calibrated frame.'
        for path in _CALIBRATION_RESIDUALS:
            reasons.setdefault(path, raw_reason)
    return reasons


def detector_effective_values(scene: Mapping[str, Any]) -> dict[str, Any]:
    """The value used by the renderer for each key of a scene's ``detector`` block.

    The well and the signal scale are the ones used by the frame, so writing either back
    renders the same frame: a CCD camera may state its well in electrons and its signal
    scale apart from the well.  The result leaves out a filter that the scene leaves out.

    Parameters:
        scene: A scene mapping.

    Returns:
        Each key's value; empty when validation refuses the scene.
    """
    resolved = _resolved(scene)
    if resolved is None:
        return {}
    typed, detector = resolved
    values: dict[str, Any] = {key: getattr(detector, key) for key in _SAME_NAME_DETECTOR_KEYS}
    if detector.detector_model == 'ccd':
        values['full_well_dn'] = detector.full_well_e / detector.gain_e_per_dn
        if not has_surface_scale(typed.instrument):
            values['signal_full_scale_frac'] = detector.signal_full_scale_e / detector.full_well_e
    else:
        values['full_well_dn'] = detector.full_well_dn
        if not has_surface_scale(typed.instrument, detector_model=detector.detector_model):
            values['signal_full_scale_frac'] = detector.vidicon_dn_per_if / detector.full_well_dn
    values['downlink_table'] = default_downlink_table_name(typed.instrument)
    values['contour_step'] = detector.quantization_contour_step
    values['star_color_mag_per_bv'] = declared_value(
        typed.detector or DetectorOverride(), 'star_color_mag_per_bv'
    )
    return values


def detector_unused_keys(scene: Mapping[str, Any]) -> dict[str, str]:
    """The ``detector`` keys that the scene's camera or quantization does not use.

    The reasons follow from the camera, the readout mode, and the detector block alone,
    so they are given while another rule of the scene refuses it.

    Parameters:
        scene: A scene mapping.

    Returns:
        The reason for each key; empty while the scene's camera is not in the catalog or
        its readout mode is unreadable.
    """
    instrument = scene.get('instrument')
    block = scene.get('detector')
    detector = block if isinstance(block, Mapping) else {}
    binning = detector.get('binning')
    try:
        defaults = resolve_detector_defaults(instrument, 1 if binning is None else binning)
        chain = resolve_detector_model(instrument, detector)
        has_tables = bool(downlink_table_names(instrument))
        has_filters = bool(cataloged_filters(instrument))
        has_scale = has_surface_scale(instrument, detector_model=chain)
    except ValueError:
        return {}
    quantization = detector.get('quantization') or defaults.quantization
    reasons: dict[str, str] = {}
    for key, reader in QUANTIZATION_READERS.items():
        if quantization != reader:
            reasons[key] = (
                f'Only the {reader} quantization reads this key. '
                f'This scene quantizes with {quantization}.'
            )
    if not has_tables:
        reasons['downlink_table'] = 'The camera does not list any downlink tables.'
    if not has_filters:
        reasons['filter'] = 'The camera does not list any filters.'
    if not has_optics_cover(instrument):
        reasons['optics_cover'] = 'The camera does not state an optics cover.'
    elif chain != 'ccd':
        reasons['optics_cover'] = (
            f'This scene uses the {chain} detector model. The cover scales only the CCD chain.'
        )
    if chain not in EXPOSURE_REF_READERS:
        reasons['exposure_ref_sec'] = (
            f'This scene uses the {chain} detector model. That model ignores this key.'
        )
    if has_scale:
        if chain == 'vidicon':
            scale_reason = (
                "The camera's DN scale for the filter, the exposure, and the scene's Sun "
                'distance set the surface scale. Set the filter, the exposure, or the Sun '
                'distance instead.'
            )
        else:
            scale_reason = (
                "The camera's filter table, and the scene's Sun distance, set the surface "
                'scale. Set the filter or the Sun distance instead.'
            )
        reasons['exposure_ref_sec'] = scale_reason
        reasons['signal_full_scale_frac'] = scale_reason
    if not has_scale and detector.get('filter') is not None:
        reasons['exposure_ref_sec'] = (
            'The scene sets a filter. The filter gives the reference exposure. '
            'Clear the filter to set the exposure here.'
        )
    return reasons


def _camera_choices(choices: Callable[[str | None], Sequence[Any]]) -> ChoiceSource:
    """A choice source that reads the scene's camera, offering an empty list for an unknown one.

    Parameters:
        choices: Returns the choices of a camera, by its instrument name.
    """

    def source(scene: Mapping[str, Any]) -> Sequence[Any]:
        """The choices of the scene's camera."""
        try:
            return choices(scene.get('instrument'))
        except ValueError:
            return ()

    return source


def _gain_states(scene: Mapping[str, Any]) -> Sequence[Any]:
    """The gain states of the scene's readout mode, or of the camera's native mode when
    the scene's binning is not cataloged."""
    detector = scene.get('detector')
    binning = detector.get('binning') if isinstance(detector, Mapping) else None
    instrument = scene.get('instrument')
    for mode in (binning or DEFAULT_BINNING, DEFAULT_BINNING):
        try:
            return sorted(resolve_detector_defaults(instrument, int(mode)).gain_table)
        except ValueError:
            continue
    return ()


def detector_unusable_choices(scene: Mapping[str, Any]) -> dict[str, dict[Any, str]]:
    """The choices of the ``detector`` menus that the scene's detector model cannot use.

    Parameters:
        scene: A scene mapping.

    Returns:
        The reason for each unusable choice, by the key's path: every binning above 1
        while the scene renders through the vidicon chain, which has no binned readout.
        Empty while the scene's camera is not in the catalog.
    """
    detector = scene.get('detector')
    try:
        chain = resolve_detector_model(
            scene.get('instrument'), detector if isinstance(detector, Mapping) else None
        )
        binnings = cataloged_binnings(scene.get('instrument'))
    except ValueError:
        return {}
    if chain != 'vidicon':
        return {}
    reason = 'Binned readout is not available with the vidicon detector model.'
    return {'binning': {binning: reason for binning in binnings if binning != 1}}


class DetectorPanel(BlockPanel):
    """The ``detector`` block's panel: every key but the plate scale.

    The Frame panel's field of view row edits ``sky_pixel_scale_arcsec``, so this panel
    carries the scene's value through a save and leaves it to that row.
    """

    def _build_controls(self, block: type, flags: Collection[str]) -> BlockControls:
        """A row for every key of the block but the plate scale."""
        keys = [scene_key(item) for item in dataclasses.fields(block)]
        keys.remove(PLATE_SCALE_KEY)
        return BlockControls(block, keys=keys, choice_keys=self._choices.keys())

    def save(self, scene: dict[str, Any]) -> None:
        """Write the block into the scene with the plate scale that the scene holds."""
        block = self.controls.block()
        block.pop(PLATE_SCALE_KEY, None)
        current = scene.get(self.key)
        if isinstance(current, Mapping) and current.get(PLATE_SCALE_KEY) is not None:
            block[PLATE_SCALE_KEY] = current[PLATE_SCALE_KEY]
        if block:
            scene[self.key] = block
        else:
            scene.pop(self.key, None)


def build_detector_panel(
    scene: Callable[[], dict[str, Any]], on_edit: Callable[[BlockPanel], None]
) -> BlockPanel:
    """Build the ``detector`` block's panel.

    Parameters:
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.

    Returns:
        The panel.
    """
    return DetectorPanel(
        'detector',
        DetectorOverride,
        effective=detector_effective_values,
        scene=scene,
        on_edit=on_edit,
        title='Detector',
        choices={
            'gain_state': _gain_states,
            'binning': _camera_choices(cataloged_binnings),
            'downlink_table': _camera_choices(downlink_table_names),
            'filter': _camera_choices(cataloged_filters),
        },
        unavailable=detector_unused_keys,
        unusable_choices=detector_unusable_choices,
    )


def build_noise_panel(
    scene: Callable[[], dict[str, Any]], on_edit: Callable[[BlockPanel], None]
) -> BlockPanel:
    """Build the ``noise`` block's panel.

    Parameters:
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.

    Returns:
        The panel.
    """
    return BlockPanel(
        'noise',
        Noise,
        effective=noise_effective_values,
        scene=scene,
        on_edit=on_edit,
        title='Detector noise',
        unavailable=noise_unused_keys,
    )
