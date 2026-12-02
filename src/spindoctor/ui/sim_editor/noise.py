"""The scene panel for the ``noise`` block: the detector noise a frame is rendered with.

Every key of the block, its ``vidicon`` sub-block included, gets a control generated
from the field table (see :mod:`spindoctor.ui.sim_editor.scene_panel`).  A key the
scene leaves out shows the value the renderer will use for it, which is off or zero
(except ``cosmic_ray_amplitude_e``, which is the full well) unless
``artifacts.instrument_defaults`` turns on the camera's own value, and stays out of the
saved scene.

Some keys change nothing on some detector chains: the vidicon chain reads only the
``vidicon`` sub-block and the cosmic-ray rate, and the CCD chain never reads the
``vidicon`` sub-block.  Validation accepts each key on each chain, so every control
stays enabled.
"""

from collections.abc import Callable, Mapping
from typing import Any

from spindoctor.sim.render.detector.params import DetectorParams
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.truth_detector import Noise
from spindoctor.sim.scene.validate import parse_scene
from spindoctor.ui.sim_editor.scene_panel import BlockPanel

__all__ = ['build_noise_panel', 'noise_effective_values']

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


def _noise_values(detector: DetectorParams) -> dict[str, Any]:
    """The ``noise`` block's keys as the renderer's detector parameters hold them."""
    values: dict[str, Any] = {key: getattr(detector, key) for key in _SAME_NAME_KEYS}
    values['read_noise_dn'] = detector.read_noise_e / detector.gain_e_per_dn
    values['vidicon'] = dict(detector.vidicon)
    return values


def noise_effective_values(scene: Mapping[str, Any]) -> dict[str, Any]:
    """The value the renderer uses for each key of a scene's ``noise`` block.

    Parameters:
        scene: A scene mapping.

    Returns:
        Each key's value, with a mapping for the ``vidicon`` sub-block; empty when
        validation refuses the scene.
    """
    try:
        typed = parse_scene(scene)
    except SimSceneValidationError:
        return {}
    return _noise_values(resolve_render_settings(typed, preview=True).detector)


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
    )
