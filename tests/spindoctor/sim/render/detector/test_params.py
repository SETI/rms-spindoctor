"""The detector values and artifact modes a render resolves, and the truth records.

A detector value comes from the scene's ``detector`` block, then from the instrument
entry, and never from the navigator's configuration.  A mode takes its parameters from
the scene, then from what the camera's instrument defaults set, then from the camera's
shape defaults.
"""

from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import disc_scene, frame_scene, settings_for

from spindoctor.nav_orchestrator.instrument_config import instrument_settings_from_obs
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.instruments.catalog import instrument_entry
from spindoctor.sim.instruments.resolvers import instrument_default_modes, resolve_calibrated_sky_if
from spindoctor.sim.instruments.schema_detector import Detector
from spindoctor.sim.render.detector.params import CalibrationMap
from spindoctor.sim.render.detector.pixel_defects import HotPixelPopulation
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.validate import validate_sim_params


def test_a_scene_ceiling_clips_the_image() -> None:
    """The scene's detector.saturation_dn is the largest DN in the frame."""
    img, _ = render_scene(disc_scene('coiss_nac', detector={'saturation_dn': 1000.0}))
    assert float(img.max()) == 1000.0


def test_a_scene_ceiling_stays_out_of_the_navigators_settings() -> None:
    """The navigator keeps its own ceiling on a frame that clips lower."""
    scene = disc_scene('coiss_nac', detector={'saturation_dn': 1000.0})
    obs = ObsSim.from_file('/tmp/sim_planted_ceiling.json', sim_params=scene)
    assert instrument_settings_from_obs(obs).saturation_dn == 4095.0


def test_the_navigators_ceiling_leaves_the_image_alone() -> None:
    """Overriding the ceiling the navigator believes changes no pixel."""
    scene = disc_scene('coiss_nac')
    believed = {**scene, 'instrument_config': {'noise': {'saturation_dn': 1000.0}}}
    expected, _ = render_scene(scene)
    img, _ = render_scene(believed)
    np.testing.assert_array_equal(img, expected)


def test_the_calibration_keeps_delivered_pixels_off_the_navigators_marker() -> None:
    """A dark sky that lands on the navigator's marker moves off it.

    The noise-free dark sky of a calibrated Cassini frame reads exactly the calibrated
    sky residual, so a scene that makes the residual the navigator's marker puts every
    sky pixel on it before the calibration moves them.
    """
    sky = resolve_calibrated_sky_if('coiss_calib_nac')
    scene = frame_scene(
        instrument='coiss_calib_nac', instrument_config={'noise': {'marker_value': sky}}
    )
    img, _ = render_scene(scene)
    assert int((img == sky).sum()) == 0


def test_a_calibration_with_a_divisor_per_column_maps_the_columns_it_is_given() -> None:
    """Values from columns 2 and 0 map back to DN through those columns' divisors."""
    calibration = CalibrationMap(
        dn_per_if=np.array([1.0, 2.0, 4.0]), bias_dn=0.0, dark_dn=0.0, sky_if=0.0
    )
    dn = calibration.to_dn(np.array([1.0, 1.0]), columns=np.array([2, 0]))
    assert dn.tolist() == [4.0, 1.0]


def test_a_scene_full_well_replaces_the_ccd_well_through_the_gain() -> None:
    """On the CCD chain a full well of 3000 DN is 3000 gains of electrons."""
    dp = settings_for(disc_scene('coiss_nac', detector={'full_well_dn': 3000.0})).detector
    assert dp.full_well_e == 3000.0 * dp.gain_e_per_dn


def test_a_ccd_frame_takes_the_nominal_surface_scale_of_its_entry() -> None:
    """Without a scene override, a signal of 1.0 deposits the entry's declared charge."""
    dp = settings_for(disc_scene('nhlorri')).detector
    assert dp.signal_full_scale_e == 43.0e3


def test_a_scene_full_well_leaves_an_unclipped_surface_unchanged() -> None:
    """The well sets only where pixels clip: a deeper well renders a dim disc alike."""
    plain, _ = render_scene(disc_scene('gossi'))
    deep, _ = render_scene(disc_scene('gossi', detector={'full_well_dn': 4000.0}))
    np.testing.assert_array_equal(deep, plain)


def test_a_scene_signal_fraction_takes_that_fraction_of_the_well() -> None:
    """A scene's signal_full_scale_frac takes its fraction of the well on a CCD camera."""
    scene = disc_scene('nhlorri', detector={'signal_full_scale_frac': 0.4})
    dp = settings_for(scene).detector
    assert dp.signal_full_scale_e == pytest.approx(0.4 * dp.full_well_e)


def test_a_vidicon_override_of_a_sun_scaled_camera_resolves_a_detector_view() -> None:
    """A Cassini scene on the vidicon chain resolves without a reference exposure."""
    scene = disc_scene('coiss_nac', detector={'detector_model': 'vidicon'})
    assert settings_for(scene).detector.detector_model == 'vidicon'


def test_a_scene_full_well_replaces_the_vidicon_full_scale() -> None:
    """On the vidicon chain the full well is the DN full scale."""
    dp = settings_for(disc_scene('vgiss_1_nac', detector={'full_well_dn': 200.0})).detector
    assert dp.full_well_dn == 200.0


def test_the_loss_modes_write_no_value_above_a_scene_ceiling() -> None:
    """A garbled line's wrong values stay within the scene's own ceiling."""
    scene = disc_scene(
        'gossi',
        detector={'saturation_dn': 100.0},
        artifacts={'line_garble': {'expected_events': 20.0}},
    )
    img, _ = render_scene(scene)
    assert float(img.max()) <= 100.0


@pytest.mark.parametrize(
    ('instrument', 'gain_state', 'bias_dn'),
    [
        ('coiss_nac', 1, 80.0),
        ('coiss_nac', 2, 17.0),
        ('coiss_nac', 3, 51.0),
        ('coiss_wac', 2, 72.0),
    ],
)
def test_the_bias_is_the_cataloged_one_of_the_cameras_gain_state(
    instrument: str, gain_state: int, bias_dn: float
) -> None:
    """A Cassini camera's bias pedestal follows the scene's gain state."""
    scene = disc_scene(instrument, detector={'gain_state': gain_state})
    assert settings_for(scene).detector.bias_dn == bias_dn


def test_a_scene_bias_replaces_the_cataloged_bias_of_every_gain_state() -> None:
    """The scene's detector.bias_dn is one value, whatever the gain state."""
    scene = disc_scene('coiss_nac', detector={'gain_state': 3, 'bias_dn': 5.0})
    assert settings_for(scene).detector.bias_dn == 5.0


@pytest.mark.parametrize('key', ['bias_dn', 'signal_full_scale_frac', 'missing_data_rate'])
def test_a_detector_value_in_the_noise_block_is_refused(key: str) -> None:
    """The noise block holds only noise, so a detector value there is an unknown key."""
    scene = disc_scene('coiss_nac', noise={key: 0.1})
    with pytest.raises(SimSceneValidationError, match=rf"noise: unknown keys: \['{key}'\]"):
        validate_sim_params(scene)


@pytest.mark.parametrize('key', ['saturation_dn', 'full_well_dn'])
def test_a_zero_ceiling_or_well_is_refused(key: str) -> None:
    """The ADC ceiling and the full well must be positive."""
    scene = disc_scene('coiss_nac', detector={key: 0.0})
    with pytest.raises(
        SimSceneValidationError, match=rf'detector\.{key}: expected a positive number'
    ):
        validate_sim_params(scene)


def test_a_full_well_override_of_the_navigator_block_is_refused() -> None:
    """The navigator reads no full well, so a scene can't set one in its block."""
    scene = disc_scene('coiss_nac', instrument_config={'noise': {'full_well_dn': 3000.0}})
    message = r"instrument_config\.noise: unknown keys: \['full_well_dn'\]"
    with pytest.raises(SimSceneValidationError, match=message):
        validate_sim_params(scene)


def test_an_instrument_default_mode_renders_with_the_cameras_shape() -> None:
    """A mode the instrument defaults turn on takes the camera's shape defaults."""
    dp = settings_for(disc_scene('gossi', artifacts={'instrument_defaults': True})).detector
    assert dp.detector_modes['banding'] == {
        'probability': 1.0,
        'amplitude': 65.0,
        'period_px': 42.0,
        'orientation': 'vertical',
        'horizontal_pattern': 'periodic',
        'freq_step_factor': 1.0,
        'dark_step_dn': 0.0,
        'ringing_amplitude': 0.0,
        'ringing_period_px': 0.0,
        'ringing_decay_px': 0.0,
    }


def test_a_scene_changes_one_key_of_an_instrument_default_mode() -> None:
    """A key the scene sets replaces the camera's value and leaves the mode on."""
    dp = settings_for(
        disc_scene('gossi', artifacts={'instrument_defaults': True, 'banding': {'amplitude': 9.0}})
    ).detector
    cfg = dp.detector_modes['banding']
    assert (cfg['amplitude'], cfg['period_px']) == (9.0, 42.0)


def test_a_scene_turns_an_instrument_default_mode_off() -> None:
    """An activation key of 0 turns off a mode the instrument defaults turn on."""
    dp = settings_for(
        disc_scene(
            'gossi', artifacts={'instrument_defaults': True, 'banding': {'probability': 0.0}}
        )
    ).detector
    assert 'banding' not in dp.detector_modes


def _nac_detector(groups: list[str], **extra: Any) -> Any:
    """The resolved detector of a coiss_nac disc whose instrument_defaults lists ``groups``."""
    scene = disc_scene('coiss_nac', artifacts={'instrument_defaults': groups}, **extra)
    return settings_for(scene).detector


def test_the_noise_group_gives_the_cameras_read_noise() -> None:
    """The noise group alone gives the camera's 12 e- read noise."""
    assert _nac_detector(['noise']).read_noise_e == 12.0


def test_the_noise_group_turns_on_shot_noise() -> None:
    """The noise group alone turns on Poisson shot noise."""
    assert _nac_detector(['noise']).poisson is True


def test_the_noise_group_gives_the_cameras_dark_current() -> None:
    """The noise group alone gives the camera's 0.1 e-/s dark current."""
    assert _nac_detector(['noise']).dark_current_e_per_sec == 0.1


def test_the_wac_noise_group_gives_the_wac_dark_current() -> None:
    """The WAC takes the same 0.1 e-/s dark current as the NAC."""
    scene = disc_scene('coiss_wac', artifacts={'instrument_defaults': ['noise']})
    assert settings_for(scene).detector.dark_current_e_per_sec == 0.1


def test_the_noise_group_leaves_cosmic_rays_off() -> None:
    """The noise group alone plants no cosmic rays."""
    assert _nac_detector(['noise']).cosmic_ray_events_per_pixel_per_sec == 0.0


def test_the_noise_group_turns_on_no_detector_mode() -> None:
    """The noise group alone turns on none of the modes the camera lists."""
    assert _nac_detector(['noise']).detector_modes == {}


def test_a_scene_noise_key_wins_over_the_noise_group() -> None:
    """A read noise the scene sets replaces the camera's under the noise group."""
    detector = _nac_detector(['noise'], noise={'read_noise_dn': 4.0})
    assert detector.read_noise_e == 4.0 * detector.gain_e_per_dn


def _wac_pixel_noise_dn(**extra: Any) -> float:
    """The resolved pixel noise of a vgiss_1_wac disc under the noise group."""
    scene = disc_scene('vgiss_1_wac', artifacts={'instrument_defaults': ['noise']}, **extra)
    return float(settings_for(scene).detector.vidicon_read_noise_pixel_dn)


def test_a_vidicon_frames_pixel_noise_variance_rises_with_its_bias() -> None:
    """Each DN of bias above the entry's adds the camera's slope to the pixel variance."""
    detector = instrument_entry('vgiss_1_wac').detector
    vidicon = detector.vidicon
    assert vidicon is not None
    sigma = _wac_pixel_noise_dn(detector={'bias_dn': detector.bias_for_state(0) + 10.0})
    expected = vidicon.read_noise_pixel_dn**2 + 10.0 * vidicon.read_noise_pixel_dn2_per_bias_dn
    assert sigma**2 == pytest.approx(expected)


def test_a_scene_pixel_noise_is_the_frames_at_any_bias(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pixel noise set by the scene is drawn as stated, without the camera's noise law.

    The law's lookup of the entry's bias is replaced by one that raises, so the test
    fails if the law is evaluated.
    """

    def _refuse(*_args: Any, **_kwargs: Any) -> float:
        """Raise: the noise law looked up the entry's bias."""
        raise AssertionError('the noise law was evaluated')

    monkeypatch.setattr(Detector, 'bias_for_state', _refuse)
    sigma = _wac_pixel_noise_dn(
        detector={'bias_dn': 50.0}, noise={'vidicon': {'read_noise_pixel_dn': 0.3}}
    )
    assert sigma == 0.3


def test_the_cosmic_rays_group_gives_the_cameras_rate() -> None:
    """The cosmic_rays group alone gives the camera's cosmic-ray rate."""
    assert _nac_detector(['cosmic_rays']).cosmic_ray_events_per_pixel_per_sec == 2.0e-5


def test_the_cosmic_rays_group_leaves_the_read_noise_off() -> None:
    """The cosmic_rays group alone gives no read noise."""
    assert _nac_detector(['cosmic_rays']).read_noise_e == 0.0


def test_the_detector_artifacts_group_turns_on_the_cameras_modes() -> None:
    """The detector_artifacts group alone turns on the modes the camera lists."""
    detector = _nac_detector(['detector_artifacts'])
    assert sorted(detector.detector_modes) == sorted(instrument_default_modes('coiss_nac'))


def test_the_detector_artifacts_group_leaves_shot_noise_off() -> None:
    """The detector_artifacts group alone turns on no shot noise."""
    assert _nac_detector(['detector_artifacts']).poisson is False


def test_detector_mode_records_truth() -> None:
    """A rendered detector mode records its realized geometry in the frame truth."""
    _img, truth = render_scene(
        disc_scene(
            'coiss_nac', artifacts={'fixed_pattern': {'probability': 1.0, 'dust_donut_count': 3}}
        )
    )
    artifacts = truth.get('artifacts', {})
    assert artifacts.get('fixed_pattern', {}).get('active') is True


def test_floor_scene_records_no_detector_artifacts() -> None:
    """A scene with no artifact modes records no detector-artifact truth."""
    _img, truth = render_scene(disc_scene('coiss_nac'))
    assert 'artifacts' not in truth or not truth['artifacts']


# Each camera's modes under instrument_defaults, with the keys that set its character:
# the mode's activation key where the camera states it, and the shape a review checks.
_DEFAULT_MODES: dict[str, dict[str, dict[str, Any]]] = {
    'coiss_wac': {
        'hot_pixels': {'pixel_fraction': 7.2e-3},
        'banding': {'orientation': 'horizontal'},
        'readout_dark': {'amplitude': 33.0},
        'bias_structure': {},
        'bloom': {},
    },
    'coiss_calib_nac': {
        'hot_pixels': {
            'pixel_fraction': 1.7e-5,
            'rate_e_per_sec': 20.0,
            'readout_sec': 12.0,
            'readout_e': 0.0,
        },
        'readout_dark': {'amplitude': 55.0},
        'bloom': {},
    },
    'gossi': {
        'hot_pixels': {
            'pixel_fraction': 9.0e-5,
            'rate_e_per_sec': 0.0,
            'readout_e': 150.0,
            'streak_e': 0.75,
        },
        'banding': {'orientation': 'vertical'},
        'bias_structure': {},
        'readout_dark': {'amplitude': 148.0, 'nonlinear': 0.33},
        'bloom': {'bloom_length': 6},
    },
    'nhlorri': {
        'frame_transfer_smear': {},
        'banding': {
            'amplitude': 21.0,
            'orientation': 'horizontal',
            'horizontal_pattern': 'random',
            'ringing_amplitude': 15.8,
            'ringing_period_px': 103.0,
            'ringing_decay_px': 71.0,
        },
        'bias_structure': {'pedestal_sigma_dn': 1.0, 'row_gradient_dn': 0.5},
    },
    'vgiss_1_nac': {},
    'vgiss_1_wac': {},
    'vgiss_2_nac': {},
    'vgiss_2_wac': {},
}


@pytest.mark.parametrize('instrument', sorted(_DEFAULT_MODES))
def test_each_camera_turns_on_its_own_modes(instrument: str) -> None:
    """The instrument defaults turn on exactly the camera's modes, at the camera's values."""
    expected = _DEFAULT_MODES[instrument]
    dp = settings_for(disc_scene(instrument, artifacts={'instrument_defaults': True})).detector
    shown = {
        name: {key: cfg[key] for key in expected.get(name, {})}
        for name, cfg in dp.detector_modes.items()
    }
    assert shown == expected


def test_the_calibrated_nac_hot_pixel_charge_grows_weakly_with_the_exposure() -> None:
    """A calibrated NAC hot pixel collects 12 s of its rate on top of the exposure."""
    dp = settings_for(
        disc_scene('coiss_calib_nac', artifacts={'instrument_defaults': True})
    ).detector
    cfg = dp.detector_modes['hot_pixels']
    population = HotPixelPopulation(
        fraction=float(cfg['pixel_fraction']),
        rate_e_per_sec=float(cfg['rate_e_per_sec']),
        readout_sec=float(cfg['readout_sec'] or 0.0),
        readout_e=float(cfg['readout_e'] or 0.0),
    )
    assert population.charge_per_unit(0.1) == pytest.approx(242.0)
    assert population.charge_per_unit(10.0) == pytest.approx(440.0)
