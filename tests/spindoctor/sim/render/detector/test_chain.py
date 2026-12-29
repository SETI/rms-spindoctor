"""The detector's electron unit chain, driven on flat signal fields.

A flat field lets the statistical properties of each term be asserted in DN.
"""

from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import nominal_exposure_sec, settings_for, typed_scene

from spindoctor.sim.instruments.resolvers import resolve_shutter_offset_sec, resolve_surface_rate
from spindoctor.sim.instruments.sun_distance import table_distance_au
from spindoctor.sim.render.detector import apply_detector
from spindoctor.sim.render.detector.chain import EXPOSURE_REF_READERS, NOISE_KEYS_READ
from spindoctor.sim.render.detector.params import calibration_map
from spindoctor.sim.render.stages import RenderGrid, SimFrame

# coiss_nac catalog: the clear combination's surface rate at the table's mean Saturn
# distance, collected over the nominal exposure, gain state 2 = 30 e-/DN, bias 17 DN.
_NAC_GAIN = 30.0
_NAC_EXPOSURE_SEC = nominal_exposure_sec('coiss_nac')
_NAC_SIGNAL_SCALE_E = (
    resolve_surface_rate('coiss_nac', None, sun_distance_au=table_distance_au('SATURN').distance_au)
    * _NAC_EXPOSURE_SEC
)
_NAC_BIAS = 17.0


def _run_detector(
    signal_value: float,
    *,
    size: int = 160,
    noise: dict[str, Any] | None = None,
    seed: int = 1,
    **extra: object,
) -> np.ndarray:
    """Run the detector stage over a flat signal field and return the DN image."""
    params: dict[str, Any] = {'instrument': 'coiss_nac', 'random_seed': seed}
    if noise is not None:
        params['noise'] = noise
    params.update(extra)
    params['exposure_sec'] = nominal_exposure_sec(str(params['instrument']))
    frame = SimFrame(
        signal=np.full((size, size), signal_value, dtype=np.float64),
        point_e=np.zeros((size, size), dtype=np.float64),
        settings=settings_for(params),
        scene=typed_scene(params),
        grid=RenderGrid((size, size)),
    )
    apply_detector(frame)
    return frame.signal


def test_signal_maps_to_dn_through_the_electron_chain() -> None:
    """A flat signal maps to signal * signal_full_scale_e / gain + bias DN, noise-free.

    The light of each column collects for the exposure less the shutter offset.
    """
    dn = _run_detector(0.5)
    offset = resolve_shutter_offset_sec('coiss_nac', size_u=160, binning=1)
    assert offset is not None
    expected = np.round(
        0.5 * _NAC_SIGNAL_SCALE_E / _NAC_GAIN * (1.0 - offset / _NAC_EXPOSURE_SEC) + _NAC_BIAS
    )
    assert np.array_equal(dn, np.broadcast_to(expected, dn.shape))


def test_floor_scene_adds_no_shot_noise() -> None:
    """With no noise block the detector converts to DN without stochastic noise."""
    first = _run_detector(0.3, seed=1)
    second = _run_detector(0.3, seed=2)
    assert np.array_equal(first, second)


def test_poisson_variance_tracks_electron_mean() -> None:
    """Electron-domain shot noise gives DN variance near mean_e / gain^2."""
    dn = _run_detector(0.5, noise={'poisson': True})
    mean_e = 0.5 * _NAC_SIGNAL_SCALE_E
    expected_var_dn = mean_e / _NAC_GAIN**2
    assert abs(float(dn.var()) - expected_var_dn) < 0.2 * expected_var_dn


def test_read_noise_dn_override_converts_through_gain() -> None:
    """A DN read-noise override yields that DN spread after the gain divide."""
    dn = _run_detector(0.3, noise={'poisson': False, 'read_noise_dn': 10.0})
    assert abs(float(dn.std()) - 10.0) < 1.0


def test_cosmic_rays_reach_the_adc_ceiling() -> None:
    """A nonzero cosmic-ray rate plants events that clip at the ADC ceiling."""
    dn = _run_detector(
        0.1, size=100, noise={'poisson': False, 'cosmic_ray_events_per_pixel_per_sec': 0.01}
    )
    assert int((dn >= 4095.0).sum()) >= 1


def test_detector_is_deterministic_for_equal_seeds() -> None:
    """Equal seeds and inputs produce byte-identical noisy output."""
    dn_a = _run_detector(0.5, size=64, noise={'poisson': True, 'read_noise_dn': 5.0}, seed=11)
    dn_b = _run_detector(0.5, size=64, noise={'poisson': True, 'read_noise_dn': 5.0}, seed=11)
    assert np.array_equal(dn_a, dn_b)


def test_detector_differs_for_different_seed() -> None:
    """Changing the scene seed changes the realized noise field."""
    dn_a = _run_detector(0.5, size=64, noise={'poisson': True, 'read_noise_dn': 5.0}, seed=11)
    dn_b = _run_detector(0.5, size=64, noise={'poisson': True, 'read_noise_dn': 5.0}, seed=99)
    assert not np.array_equal(dn_a, dn_b)


def test_resolved_gain_selects_the_state_2_value() -> None:
    """The default coiss_nac gain state resolves to the state-2 catalog value."""
    dp = settings_for({'instrument': 'coiss_nac', 'random_seed': 1}).detector
    assert dp.gain_e_per_dn == _NAC_GAIN


def test_read_noise_absent_is_zero_on_the_floor() -> None:
    """With no noise block the resolved read noise is zero."""
    dp = settings_for({'instrument': 'coiss_nac', 'random_seed': 1}).detector
    assert dp.read_noise_e == 0.0


# A calibrated camera of each chain, so the calibration residuals take effect.
_CHAIN_CAMERAS = {'ccd': 'coiss_calib_nac', 'vidicon': 'vgiss_2_nac'}
# A CCD camera that states its own reference exposure (a key the scene may set), rendered
# through each chain.  A camera whose vidicon states a DN scale refuses the key.
_EXPOSURE_REF_CAMERA = 'nhlorri'
# A cosmic-ray rate every frame of the check below carries, so the keys that shape a
# hit have hits to shape.
_BASE_RATE = 0.01
# A value for each noise key path that differs from the base noise block.
_CHANGED_NOISE: dict[str, Any] = {
    'poisson': True,
    'read_noise_dn': 5.0,
    'cosmic_ray_events_per_pixel_per_sec': 2.0 * _BASE_RATE,
    'cosmic_ray_readout_dwell_sec': 10.0,
    'cosmic_ray_amplitude_e': 5000.0,
    'cosmic_ray_spread_px': 1.5,
    'dark_current_e_per_sec': 100.0,
    'calibration_column_residual_e': 50.0,
    'calibration_pixel_residual_e': 50.0,
    'vidicon.read_noise_line_dn': 3.0,
    'vidicon.read_noise_pixel_dn': 3.0,
}


def _noise_with(path: str) -> dict[str, Any]:
    """The base noise block with one key path changed."""
    noise: dict[str, Any] = {'cosmic_ray_events_per_pixel_per_sec': _BASE_RATE}
    head, _, tail = path.partition('.')
    if tail:
        noise[head] = {tail: _CHANGED_NOISE[path]}
    else:
        noise[head] = _CHANGED_NOISE[path]
    return noise


@pytest.mark.parametrize('path', sorted(_CHANGED_NOISE))
@pytest.mark.parametrize('chain', sorted(_CHAIN_CAMERAS))
def test_a_chain_reads_exactly_its_declared_noise_keys(chain: str, path: str) -> None:
    """Changing a noise key changes the frame exactly when the chain declares it read."""
    camera = _CHAIN_CAMERAS[chain]
    base = _run_detector(
        0.3, size=64, instrument=camera, noise={'cosmic_ray_events_per_pixel_per_sec': _BASE_RATE}
    )
    changed = _run_detector(0.3, size=64, instrument=camera, noise=_noise_with(path))
    assert (not np.array_equal(base, changed)) == (path in NOISE_KEYS_READ[chain])


@pytest.mark.parametrize('chain', sorted(_CHAIN_CAMERAS))
def test_a_chain_reads_the_reference_exposure_when_declared(chain: str) -> None:
    """Changing detector.exposure_ref_sec changes the frame exactly when the chain is
    declared to read it."""
    model = {'detector_model': chain}
    base = _run_detector(0.3, size=64, instrument=_EXPOSURE_REF_CAMERA, detector=model)
    changed = _run_detector(
        0.3,
        size=64,
        instrument=_EXPOSURE_REF_CAMERA,
        detector={**model, 'exposure_ref_sec': 0.37},
    )
    assert (not np.array_equal(base, changed)) == (chain in EXPOSURE_REF_READERS)


def test_a_vidicon_pixel_at_the_ceiling_stays_there_under_the_sky_pattern() -> None:
    """The sky pattern rides on the raw signal, so a saturated frame calibrates flat."""
    params: dict[str, Any] = {
        'instrument': 'vgiss_1_wac',
        'random_seed': 219,
        'artifacts': {'instrument_defaults': ['noise']},
        'exposure_sec': nominal_exposure_sec('vgiss_1_wac'),
    }
    settings = settings_for({**params, 'size_v': 800, 'size_u': 800})
    assert any(spread > 0.0 for spread in settings.detector.vidicon_sky_pattern_dn)
    calibration = calibration_map(settings.detector, size_u=800)
    assert calibration is not None
    dn = _run_detector(50.0, size=800, **params)
    ceiling_if = float(calibration.to_if(np.array([settings.detector.saturation_dn]))[0])
    assert np.array_equal(dn, np.full_like(dn, ceiling_if))
