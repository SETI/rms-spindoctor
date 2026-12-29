"""The detector chain, from flat signal fields to whole rendered scenes.

A flat field lets the statistical properties of each term be asserted in DN.  Whole
scenes check the calibrated I/F round trip, the Voyager vidicon DN path, and the
``instrument_defaults`` physical-chain opt-in against the disabled floor (a scene
without an artifacts block or a noise block).
"""

from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import (
    frame_scene,
    nominal_exposure_sec,
    settings_for,
    typed_scene,
    zero_bias,
)

from spindoctor.sim.artifact_modes import ARTIFACT_MODES
from spindoctor.sim.instruments.catalog import instrument_entry
from spindoctor.sim.instruments.resolvers import resolve_shutter_offset_sec, resolve_surface_rate
from spindoctor.sim.instruments.sun_distance import table_distance_au
from spindoctor.sim.render.detector import apply_detector, chain
from spindoctor.sim.render.detector.chain import EXPOSURE_REF_READERS, NOISE_KEYS_READ
from spindoctor.sim.render.detector.params import calibration_map
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.stages import RenderGrid, SimFrame
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.validate import validate_sim_params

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
    """A scene that has no noise block is converted to DN without stochastic noise."""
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
    """A scene that has no noise block resolves to zero read noise."""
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


def _disc(instrument: str, *, size: int = 64, **extra: Any) -> dict[str, Any]:
    """A centered lit disc scene for the given instrument."""
    scene = frame_scene(
        instrument=instrument,
        size=size,
        seed=3,
        exposure_sec=nominal_exposure_sec(instrument),
        bodies=[
            {
                'name': 'B',
                'center_v': size / 2,
                'center_u': size / 2,
                'semi_a_km': size * 0.2,
                'semi_b_km': size * 0.175,
                'semi_c_km': size * 0.175,
            }
        ],
    )
    scene.update(extra)
    return scene


@pytest.mark.parametrize(
    ('model', 'points'), [('ccd', chain._CCD_POINTS), ('vidicon', chain._VIDICON_POINTS)]
)
def test_each_chain_applies_the_modes_its_model_offers(
    model: str, points: dict[str, dict[str, Any]]
) -> None:
    """A detector chain has an applier for exactly the modes listed for it by the registry."""
    applied = {name for appliers in points.values() for name in appliers}
    offered = {
        name
        for name, mode in ARTIFACT_MODES.items()
        if mode.stage == 'detector' and model in mode.detector_models
    }
    assert applied == offered


def test_calibrated_disc_round_trips_to_if_unity() -> None:
    """A noise-free calibrated disc round-trips its fully-lit peak to I/F ~1."""
    img, _ = render_scene(_disc('coiss_calib_nac'))
    assert abs(float(img.max()) - 1.0) < 0.02


def test_calibrated_path_carries_propagated_noise() -> None:
    """A calibrated scene with a noise block carries noise texture in I/F units."""
    clean, _ = render_scene(_disc('coiss_calib_nac'))
    noisy, _ = render_scene(_disc('coiss_calib_nac', noise={'poisson': True, 'read_noise_dn': 4.0}))
    assert not np.array_equal(clean, noisy)


def test_calibrated_sky_sits_near_zero_if() -> None:
    """Bias and dark are subtracted before the divide, so sky sits near I/F 0."""
    img, _ = render_scene(_disc('coiss_calib_nac'))
    corner = float(img[0, 0])
    assert abs(corner) < 0.05


def test_vidicon_floor_is_clean() -> None:
    """A vgiss scene with no noise block renders without vidicon noise (floor)."""
    plain, _ = render_scene(_disc('vgiss_1_nac'))
    corner = plain[:4, :4]
    assert float(corner.std()) == 0.0


def test_vidicon_defaults_add_dn_domain_noise() -> None:
    """instrument_defaults turns on the vidicon DN-domain noise model."""
    plain, _ = render_scene(_disc('vgiss_1_nac'))
    noisy, _ = render_scene(_disc('vgiss_1_nac', artifacts={'instrument_defaults': True}))
    assert not np.array_equal(plain, noisy)


@pytest.mark.parametrize(
    ('signal', 'point_dn', 'artifacts'),
    [
        (1.0, 250.0, {}),
        (
            1.9,
            0.0,
            {'residual_image': {'probability': 1.0, 'amplitude': 0.5, 'prior': 'flat'}},
        ),
    ],
    ids=['stars', 'residual_image'],
)
def test_vidicon_target_saturates_on_its_total_charge(
    signal: float, point_dn: float, artifacts: dict[str, Any]
) -> None:
    """Charge past the target's full scale is lost before the readout noise joins it.

    Neither the signal nor the added charge passes full scale alone, but their sum does,
    by at least 100 DN.  With 3 DN of pixel read noise and the bias at 0, about half of
    the pixels then read below the 255 DN ceiling.  Uncapped charge would hold every
    pixel at the ceiling.

    Parameters:
        signal: The frame's uniform signal; 1 fills half the target's full scale.
        point_dn: The uniform point-source charge in DN.
        artifacts: The artifact block, which adds the residual image.
    """
    scene = _disc('vgiss_1_nac', artifacts=artifacts)
    scene['detector'] = zero_bias()
    scene['noise'] = {'vidicon': {'read_noise_pixel_dn': 3.0}}
    frame = SimFrame(
        signal=np.full((64, 64), signal, dtype=np.float64),
        point_e=np.full((64, 64), point_dn, dtype=np.float64),
        settings=settings_for(scene),
        scene=typed_scene(scene),
        grid=RenderGrid((64, 64)),
    )
    chain._apply_vidicon(frame, frame.settings.detector, np.random.default_rng(5))
    assert 0.4 < float((frame.signal < 255.0).mean()) < 0.6


def test_vidicon_calibrated_if_is_exposure_invariant() -> None:
    """The vgiss calibrated path reports the same I/F at three exposures.

    The vidicon's DN per unit I/F follows the exposure, and the calibration inverse
    divides that scale back out, so a scene's I/F is a property of the geometry, not of
    how long the shutter was open.  The longest exposure keeps the disc under the clip.  The
    calibrated sky level is a fixed number of DN, so its I/F differs from frame to frame and
    comes off.
    """
    peaks = []
    for exposure in (0.075, 0.15, 0.3):
        scene = _disc('vgiss_1_nac', exposure_sec=exposure)
        img, _ = render_scene(scene)
        peaks.append(float(img.max()) - settings_for(scene).detector.calibrated_sky_if)
    assert abs(peaks[1] - peaks[0]) < 0.01
    assert abs(peaks[2] - peaks[0]) < 0.01
    assert peaks[0] > 0.9


def test_floor_scene_has_no_noise() -> None:
    """A scene with neither artifacts nor a noise block renders a clean DN frame."""
    img, _ = render_scene(_disc('coiss_nac'))
    corner = img[:8, :8]
    assert float(corner.std()) == 0.0


def test_instrument_defaults_activates_the_physical_chain() -> None:
    """instrument_defaults injects detector noise the floor scene does not carry."""
    floor, _ = render_scene(_disc('coiss_nac'))
    physical, _ = render_scene(_disc('coiss_nac', artifacts={'instrument_defaults': True}))
    assert not np.array_equal(floor, physical)
    # The physical chain lifts the sky off the flat bias with dark + banding.
    assert float(physical[:8, :8].std()) > 0.0


def test_gain_state_selection_changes_dn_scale() -> None:
    """Selecting a lower-gain state raises the DN a given signal reaches."""
    state2, _ = render_scene(_disc('coiss_nac', detector={'gain_state': 2}))
    state3, _ = render_scene(_disc('coiss_nac', detector={'gain_state': 3}))
    # Gain state 3 (~13 e-/DN) yields more DN per electron than state 2 (~30).
    assert float(state3.max()) > float(state2.max())


def test_instrument_defaults_turns_on_poisson_and_catalog_bloom() -> None:
    """The physical-chain opt-in resolves shot noise and the camera's bloom on."""

    resolved = settings_for(_disc('coiss_nac', artifacts={'instrument_defaults': True})).detector
    assert resolved.poisson is True
    assert resolved.detector_modes['bloom']['bloom_length'] == 4


@pytest.mark.parametrize(
    ('instrument', 'expected'),
    [
        ('coiss_nac', (2.0e-5, 6.0, 1000.0, 0.6)),
        ('coiss_calib_wac', (2.0e-5, 6.0, 1000.0, 0.6)),
        ('gossi', (2.0e-5, 4.33, 6000.0, 0.4)),
    ],
)
def test_instrument_defaults_adopt_the_fitted_cosmic_ray_terms(
    instrument: str, expected: tuple[float, float, float, float]
) -> None:
    """Each CCD with a fitted cohort carries its rate, dwell, deposit scale, and spread."""

    resolved = settings_for(_disc(instrument, artifacts={'instrument_defaults': True})).detector
    assert (
        resolved.cosmic_ray_events_per_pixel_per_sec,
        resolved.cosmic_ray_readout_dwell_sec,
        resolved.cosmic_ray_amplitude_e,
        resolved.cosmic_ray_spread_px,
    ) == pytest.approx(expected)


def test_cosmic_ray_noise_key_activates_the_stage() -> None:
    """A scene noise value still turns the cosmic-ray stage on."""

    resolved = settings_for(
        _disc(
            'gossi',
            artifacts={'instrument_defaults': True},
            noise={'cosmic_ray_events_per_pixel_per_sec': 2.0e-4},
        )
    ).detector
    assert resolved.cosmic_ray_events_per_pixel_per_sec == pytest.approx(2.0e-4)


def test_lorri_cosmic_rays_follow_the_cohort_measurement_per_binned_pixel() -> None:
    """A 4x4 LORRI frame pixel holds 16 native pixels, so it collects 16 times the native rate."""

    resolved = settings_for(
        _disc('nhlorri', size=256, detector={'binning': 4}, artifacts={'instrument_defaults': True})
    ).detector
    assert resolved.cosmic_ray_events_per_pixel_per_sec == pytest.approx(16 * 1.24e-6)
    assert resolved.cosmic_ray_amplitude_e == 3880.0


def test_floor_resolves_poisson_off_and_no_bloom() -> None:
    """Without artifacts or a noise block, shot noise and every mode stay off."""

    resolved = settings_for(_disc('coiss_nac')).detector
    assert resolved.poisson is False
    assert resolved.detector_modes == {}
    # No instrument_defaults: the catalog cosmic-ray rate does not activate.
    assert resolved.cosmic_ray_events_per_pixel_per_sec == 0.0


def test_explicit_noise_override_beats_instrument_defaults() -> None:
    """noise: {poisson: false} wins over the instrument_defaults opt-in."""

    resolved = settings_for(
        _disc(
            'coiss_nac',
            artifacts={'instrument_defaults': True},
            noise={'poisson': False},
        )
    ).detector
    assert resolved.poisson is False


def _flat_defaults_scene(**noise_extra: Any) -> dict[str, Any]:
    """A generic instrument_defaults scene whose disc center is flat and bright.

    The generic detector has unit gain (electrons == DN) and a clean catalog
    chain (no dark, hot pixels, or banding), so the variance of the rendered
    frame in the flat center region isolates the shot term.
    """
    scene = _disc('generic', size=128, oversample=1, artifacts={'instrument_defaults': True})
    # A disc much larger than the frame makes the center region flat.
    scene['bodies'][0].update({'semi_a_km': 200.0, 'semi_b_km': 200.0, 'semi_c_km': 200.0})
    if noise_extra:
        scene['noise'] = dict(noise_extra)
    return scene


def test_instrument_defaults_shot_noise_variance_tracks_mean_electrons() -> None:
    """An instrument_defaults bright flat region has variance ~ mean electrons."""
    noisy, _ = render_scene(_flat_defaults_scene())
    clean, _ = render_scene(_flat_defaults_scene(poisson=False))
    region = np.s_[32:96, 32:96]
    diff = noisy[region] - clean[region]
    bias_dn = 20.0  # generic catalog bias, present in both renders
    mean_electrons = float(clean[region].mean()) - bias_dn
    ratio = float(diff.var()) / mean_electrons
    assert mean_electrons > 500.0
    assert 0.85 < ratio < 1.15


def test_explicit_poisson_false_render_is_shot_noise_free() -> None:
    """The explicit override renders a flat region with no shot variance."""
    scene_a = _flat_defaults_scene(poisson=False)
    scene_b = _flat_defaults_scene(poisson=False)
    scene_b['random_seed'] = 4
    clean_a, _ = render_scene(scene_a)
    clean_b, _ = render_scene(scene_b)
    # Differencing two seeds removes the deterministic disc shading; only the
    # generic read noise (1 e-) remains, far below the ~45 e- shot sigma the
    # Poisson term would add at this signal level.
    diff = clean_a[32:96, 32:96] - clean_b[32:96, 32:96]
    assert float(diff.std()) < 5.0


# The scene of Voyager 2 narrow-angle frame C2676527 (Uranus rings, 15.36 s exposure at 19.1 AU
# from the Sun), drawn as a disc whose I/F is a ring's.  The frame's pixel fit gave 2664 DN per
# unit I/F, and the camera's fitted scale predicts 2498, so the I/F per DN is 3.75e-4 to 4.0e-4.
_C2676527_EXPOSURE_SEC = 15.36
_C2676527_SUN_AU = 19.1
_C2676527_RING_ALBEDO = 6.0e-3


def _vgiss_disc(
    exposure_sec: float, sun_au: float, albedo: float, *, instrument: str = 'vgiss_2_nac'
) -> dict[str, Any]:
    """A noise-free disc of a given normal albedo on a Voyager camera at a Sun distance."""
    scene = _disc(instrument, exposure_sec=exposure_sec, sun={'distance_au': sun_au})
    scene['bodies'][0]['normal_albedo'] = albedo
    scene['detector'] = zero_bias()
    return scene


def test_a_dim_ring_matched_to_a_real_frame_renders_many_distinct_values() -> None:
    """A ring-bright disc at C2676527's exposure and Sun distance spans many DN steps.

    The step of one DN is the I/F per DN of the real frame, within its fit scatter.
    """
    scene = _vgiss_disc(_C2676527_EXPOSURE_SEC, _C2676527_SUN_AU, _C2676527_RING_ALBEDO)
    img, _ = render_scene(scene)
    values = np.unique(img)
    assert values.size >= 8
    assert 3.5e-4 < float(np.diff(values).min()) < 4.2e-4


def test_doubling_the_vidicon_exposure_halves_the_if_per_dn() -> None:
    """The DN per unit I/F doubles with the exposure, and the frame's I/F step halves."""
    steps = []
    for exposure in (_C2676527_EXPOSURE_SEC / 2, _C2676527_EXPOSURE_SEC):
        scene = _vgiss_disc(exposure, _C2676527_SUN_AU, _C2676527_RING_ALBEDO)
        img, _ = render_scene(scene)
        steps.append(float(np.diff(np.unique(img)).min()))
    assert steps[0] / steps[1] == pytest.approx(2.0, rel=0.02)


def test_doubling_the_vidicon_exposure_keeps_a_calibrated_bodys_mean_if() -> None:
    """A body bright enough to fill many DN keeps its mean I/F when the exposure doubles."""
    means = []
    for exposure in (0.1, 0.2):
        scene = _vgiss_disc(exposure, 9.5, 0.5)
        img, _ = render_scene(scene)
        sky_if = settings_for(scene).detector.calibrated_sky_if
        means.append(float(img[img > 0.25].mean()) - sky_if)
    assert means[1] == pytest.approx(means[0], rel=0.02)


def test_the_vidicon_dn_per_if_follows_the_inverse_square_of_the_sun_distance() -> None:
    """A camera twice as far from the Sun collects a quarter of the DN per unit I/F."""
    near = settings_for(_vgiss_disc(1.0, 9.5, 0.5)).detector.vidicon_dn_per_if
    far = settings_for(_vgiss_disc(1.0, 19.0, 0.5)).detector.vidicon_dn_per_if
    assert near / far == pytest.approx(4.0, rel=1e-12)


def test_the_vidicon_dn_per_if_follows_the_exposure_exactly() -> None:
    """The DN per unit I/F of a vidicon at its reference distance is the camera's scale times t."""
    entry = instrument_entry('vgiss_2_nac').detector.vidicon
    assert entry is not None
    dn_per_if = settings_for(_vgiss_disc(2.0, entry.reference_sun_distance_au, 0.5))
    assert dn_per_if.detector.vidicon_dn_per_if == pytest.approx(
        2.0 * entry.dn_per_s_per_if['CLEAR']
    )


def _vgiss_filter_dn_per_if(filter_name: str | None, exposure_sec: float = 1.0) -> float:
    """The DN per unit I/F of a vgiss_1_wac disc through a filter, at the reference distance."""
    scene = _vgiss_disc(exposure_sec, 9.5, 0.5, instrument='vgiss_1_wac')
    if filter_name is not None:
        scene['detector']['filter'] = filter_name
    return settings_for(scene).detector.vidicon_dn_per_if


def test_a_vidicon_filter_selects_its_own_dn_scale() -> None:
    """A scene's filter, in any spelling, sets the DN per unit I/F of its measured scale."""
    entry = instrument_entry('vgiss_1_wac').detector.vidicon
    assert entry is not None
    assert _vgiss_filter_dn_per_if(' ch4_js ') == pytest.approx(entry.dn_per_s_per_if['CH4_JS'])


def test_a_vidicon_scene_with_no_filter_takes_the_clear_scale() -> None:
    """A scene that does not set a filter reads the clear filter's DN scale."""
    assert _vgiss_filter_dn_per_if(None) == _vgiss_filter_dn_per_if('CLEAR')


def test_a_vidicon_filter_without_a_measured_scale_is_refused_with_the_measured_ones() -> None:
    """A filter missing from the camera's table is refused, with the measured ones listed."""
    scene = _vgiss_disc(1.0, 9.5, 0.5, instrument='vgiss_1_nac')
    scene['detector']['filter'] = 'CH4_JS'
    with pytest.raises(SimSceneValidationError, match=r'measured filters: \[.BLUE., .CLEAR.,'):
        validate_sim_params(scene)


def test_a_measured_vidicon_filter_validates_with_either_spelling_of_the_chain() -> None:
    """A measured filter works with detector_model vidicon spelled out or left out."""
    for model in (None, 'vidicon'):
        scene = _vgiss_disc(1.0, 9.5, 0.5, instrument='vgiss_1_nac')
        scene['detector']['filter'] = 'BLUE'
        if model is not None:
            scene['detector']['detector_model'] = model
        validate_sim_params(scene)


def test_an_unmeasured_filter_with_the_vidicon_chain_lists_the_measured_ones() -> None:
    """The explicit vidicon spelling refuses an unmeasured filter by the catalog's rule."""
    scene = _vgiss_disc(1.0, 9.5, 0.5, instrument='vgiss_1_nac')
    scene['detector'].update(filter='CH4_JS', detector_model='vidicon')
    with pytest.raises(SimSceneValidationError, match=r'measured filters: \[.BLUE., .CLEAR.,'):
        validate_sim_params(scene)


def test_a_ccd_chain_on_a_vidicon_camera_is_refused() -> None:
    """A vidicon entry has no CCD scale, so a CCD override would not render an extended source."""
    scene = _vgiss_disc(1.0, 9.5, 0.5, instrument='vgiss_1_nac')
    scene.pop('sun', None)
    scene['detector']['detector_model'] = 'ccd'
    with pytest.raises(SimSceneValidationError, match=r'detector_model ccd is not available'):
        validate_sim_params(scene)


@pytest.mark.parametrize('filter_name', [None, 'CH4_JS'])
@pytest.mark.parametrize('exposure_sec', [0.05, 7.68])
def test_a_vidicon_sky_level_is_the_same_dn_at_every_filter_and_exposure(
    filter_name: str | None, exposure_sec: float
) -> None:
    """The sky reads the camera's level above the bias whatever the frame's DN scale."""
    vidicon = instrument_entry('vgiss_2_wac').detector.vidicon
    assert vidicon is not None
    scene = _vgiss_disc(exposure_sec, 9.5, 0.5, instrument='vgiss_2_wac')
    if filter_name is not None:
        scene['detector']['filter'] = filter_name
    detector = settings_for(scene).detector
    assert detector.calibrated_sky_if * detector.vidicon_dn_per_if == pytest.approx(
        vidicon.calibrated_sky_dn
    )
