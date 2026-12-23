"""Each unit-named ring key is read under its name by the renderer.

A reader that looks a key up under any other name reads it as absent: the
reader falls back to its default and the scene renders as though the key were
missing, with nothing to say so.  These tests perturb each ring-plane length
and angle that sets a feature's radial shape, its catalog orbit, its m-modes
and edge wave, the brightness modulation's peak, the spoke band, and a
moonlet's orbit radius, in a scene that carries all of them, and check that the
rendered image changes for every key.
"""

import copy
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import nominal_exposure_sec, with_ring_planet

from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.scene.validate import validate_sim_params
from spindoctor.support.types import NDArrayFloatType

_SIZE = 200


def _orbit(a_px: float, **extra: Any) -> dict[str, Any]:
    """An eccentric, precessing catalog orbit at ``a_px``."""
    orbit: dict[str, Any] = {
        'a_px': a_px,
        'ae_px': 2.0,
        'long_peri_deg': 33.0,
        'rate_peri_deg_per_day': 1.7,
    }
    orbit.update(extra)
    return orbit


def _edge_wave(
    amp_px: float, wavelength_px: float, edge_wave_damping_deg: float, lam0_deg: float
) -> dict[str, float]:
    """An edge-wave mapping."""
    return {
        'amp_px': amp_px,
        'wavelength_px': wavelength_px,
        'edge_wave_damping_deg': edge_wave_damping_deg,
        'lam0_deg': lam0_deg,
    }


def _scene() -> dict[str, Any]:
    """A scene whose ring system carries every key the cases perturb.

    The scene time sits three days past the ring epoch, so the pericenter
    precession rate moves the orbit, and the render oversamples, so the
    renderer's scaling of each length is exercised as well.
    """
    return with_ring_planet(_scene_without_planet())


def _scene_without_planet() -> dict[str, Any]:
    """The scene's mapping before it gains its ring planet."""
    return {
        'instrument': 'coiss_nac',
        'size_v': _SIZE,
        'size_u': _SIZE,
        'random_seed': 5,
        'exposure_sec': nominal_exposure_sec('coiss_nac'),
        'oversample': 3,
        'time': 86400.0 * 3,
        'ring_epoch': 0.0,
        'ring_system': {
            'geometry': {
                'center_v': 101.3,
                'center_u': 98.7,
                'opening_deg_obs': 35.0,
                'node_deg': 20.0,
            },
            'features': [
                {'name': 'SHEET', 'kind': 'edge', 'tau': 0.8, 'orbit': _orbit(150.0)},
                {
                    'name': 'RL',
                    'kind': 'ringlet',
                    'tau': 1.0,
                    'width_px': 7.5,
                    'navigable': True,
                    'orbit': _orbit(
                        60.0,
                        modes=[{'m': 3, 'amp_px': 2.5, 'peri_deg': 70.0}],
                        edge_wave=_edge_wave(1.5, 9.0, 40.0, 110.0),
                    ),
                    'orbit_error': {
                        'delta_a_px': 0.8,
                        'delta_ae_px': 0.3,
                        'delta_long_peri_deg': 5.0,
                        'extra_modes': [{'m': 7, 'amp_px': 0.6, 'peri_deg': 15.0}],
                    },
                    'shape_error': {'delta_tau': 0.2, 'delta_width_px': 0.9},
                },
                {
                    'name': 'RAMPOUT',
                    'kind': 'ramp',
                    'tau': 0.4,
                    'width_px': 9.0,
                    'navigable': True,
                    'orbit': _orbit(115.0),
                },
                {
                    'name': 'RAMPIN',
                    'kind': 'ramp',
                    'side': 'in',
                    'tau': 0.4,
                    'width_px': 6.0,
                    'navigable': True,
                    'orbit': _orbit(130.0),
                },
                {
                    'name': 'WV',
                    'kind': 'wave',
                    'tau': 0.3,
                    'wavelength_px': 5.0,
                    'density_wave_damping_px': 11.0,
                    'navigable': True,
                    'orbit': _orbit(75.0),
                },
                {
                    'name': 'ENVG',
                    'kind': 'envelope',
                    'tau': 0.5,
                    'fwhm_px': 6.0,
                    'navigable': True,
                    'orbit': _orbit(95.0),
                    # The truth edge wave replaces a catalog one, so it sits on a feature whose
                    # catalog orbit has none.
                    'orbit_error': {'edge_wave': _edge_wave(0.9, 7.0, 50.0, 30.0)},
                    'shape_error': {'delta_fwhm_px': 1.5},
                },
                {
                    'name': 'ENVP',
                    'kind': 'envelope',
                    'tau': 0.5,
                    'navigable': True,
                    'orbit': _orbit(45.0),
                    'profile': [
                        {'offset_px': -4.0, 'level': 0.0},
                        {'offset_px': 0.0, 'level': 1.0},
                        {'offset_px': 4.0, 'level': 0.5},
                    ],
                    'shape_error': {
                        'profile_errors': [
                            {},
                            {'delta_offset_px': 0.5},
                            {'delta_level': 0.1},
                        ]
                    },
                },
            ],
            'azimuthal': {
                'modulation': {'amplitude': 0.3, 'm': 2, 'brightness_peak_longitude_deg': 55.0},
                'spokes': {
                    'count': 4,
                    'r_inner_px': 80.0,
                    'r_outer_px': 140.0,
                    'contrast': -0.5,
                    'width_deg': 6.0,
                },
            },
            'moonlets': [{'a_px': 102.0, 'lam_deg': 140.0, 'radius_px': 1.5, 'amplitude': 0.6}],
        },
    }


# Feature indices in _scene()'s feature list.
_RL, _RAMPOUT, _RAMPIN, _WV, _ENVG, _ENVP = 1, 2, 3, 4, 5, 6

# The path under ring_system of each key that sets a feature's shape, orbit, or clutter.
_PATHS: list[tuple[str | int, ...]] = [
    ('features', _RL, 'width_px'),
    ('features', _RAMPOUT, 'width_px'),
    ('features', _RAMPIN, 'width_px'),
    ('features', _WV, 'wavelength_px'),
    ('features', _WV, 'density_wave_damping_px'),
    *[
        ('features', _RL, 'orbit', key)
        for key in ('a_px', 'ae_px', 'long_peri_deg', 'rate_peri_deg_per_day')
    ],
    *[('features', _RL, 'orbit', 'modes', 0, key) for key in ('amp_px', 'peri_deg')],
    *[
        ('features', _RL, 'orbit', 'edge_wave', key)
        for key in ('amp_px', 'wavelength_px', 'edge_wave_damping_deg', 'lam0_deg')
    ],
    # The planted truth: drawn in the frame.
    *[
        ('features', _RL, 'orbit_error', key)
        for key in ('delta_a_px', 'delta_ae_px', 'delta_long_peri_deg')
    ],
    *[('features', _RL, 'orbit_error', 'extra_modes', 0, key) for key in ('amp_px', 'peri_deg')],
    *[
        ('features', _ENVG, 'orbit_error', 'edge_wave', key)
        for key in ('amp_px', 'wavelength_px', 'edge_wave_damping_deg', 'lam0_deg')
    ],
    *[('features', _RL, 'shape_error', key) for key in ('delta_tau', 'delta_width_px')],
    ('features', _ENVG, 'shape_error', 'delta_fwhm_px'),
    ('features', _ENVP, 'shape_error', 'profile_errors', 1, 'delta_offset_px'),
    ('features', _ENVP, 'shape_error', 'profile_errors', 2, 'delta_level'),
    ('azimuthal', 'modulation', 'brightness_peak_longitude_deg'),
    ('azimuthal', 'spokes', 'r_inner_px'),
    ('azimuthal', 'spokes', 'r_outer_px'),
    ('moonlets', 0, 'a_px'),
]
_IDS = ['.'.join(str(step) for step in path) for path in _PATHS]


def _render(scene: dict[str, Any]) -> NDArrayFloatType:
    """The rendered image of ``scene``."""
    img, _meta = render_scene(copy.deepcopy(scene))
    return np.asarray(img, dtype=np.float64)


def _perturbed(path: tuple[str | int, ...]) -> dict[str, Any]:
    """The scene with the value at ``path`` changed by 30% plus 0.7."""
    scene = _scene()
    node: Any = scene['ring_system']
    for step in path[:-1]:
        node = node[step]
    node[path[-1]] = node[path[-1]] * 1.3 + 0.7
    return validate_sim_params(scene, source='perturbed')


@pytest.fixture(scope='module')
def baseline() -> NDArrayFloatType:
    """The unperturbed scene's render."""
    return _render(validate_sim_params(_scene(), source='baseline'))


@pytest.mark.parametrize('path', _PATHS, ids=_IDS)
def test_perturbing_a_key_changes_the_render(
    path: tuple[str | int, ...], baseline: NDArrayFloatType
) -> None:
    """The renderer reads the key under its name, so changing it changes the image."""
    assert not np.array_equal(_render(_perturbed(path)), baseline)
