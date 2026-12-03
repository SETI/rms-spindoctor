"""Per-instrument coupling for the simulator (B2).

A sim scene may name an instrument so the rendered frame and its obs go through
the same per-instrument units, noise, and saturation settings the navigator
applies to a real frame.  These tests cover the config resolver, the obs-level
``InstrumentSettings``, and the DN-vs-I/F rendering split.
"""

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import body_scene, frame_scene, settings_for

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.nav_model.body_shape import load_body_shape
from spindoctor.nav_orchestrator.instrument_config import instrument_settings_from_obs
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.instruments.navigator_link import (
    resolve_extfov_margin,
    resolve_sim_inst_config,
)
from spindoctor.sim.instruments.resolvers import resolve_detector_defaults_native
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.scene.idealized_camera import InstrumentConfig, InstrumentConfigNoise
from spindoctor.sim.scene.io import load_sim_scene, save_sim_scene


def _obs(instrument: str, *, size: int = 64) -> ObsSim:
    """Build an ObsSim for the given instrument from a minimal scene."""
    params = frame_scene(instrument=instrument, size=size)
    return ObsSim.from_file('/tmp/sim_test.json', sim_params=params)


def test_resolver_maps_coiss_nac_to_raw_dn() -> None:
    """The coiss_nac name resolves to the Cassini NAC raw block."""
    cfg = resolve_sim_inst_config(DEFAULT_CONFIG, 'coiss_nac')
    assert cfg.data_units == 'raw_dn'


def test_resolver_maps_coiss_nac_saturation() -> None:
    """The resolved coiss_nac block carries the Cassini full-well DN."""
    cfg = resolve_sim_inst_config(DEFAULT_CONFIG, 'coiss_nac')
    assert cfg.noise.saturation_dn == 4095.0


def test_resolver_maps_vgiss_to_calibrated_if() -> None:
    """The vgiss name resolves to a calibrated-IF block."""
    cfg = resolve_sim_inst_config(DEFAULT_CONFIG, 'vgiss_1_nac')
    assert cfg.data_units == 'calibrated_if'


def test_resolver_generic_returns_sim_block() -> None:
    """A None instrument resolves to the standalone sim block."""
    cfg = resolve_sim_inst_config(DEFAULT_CONFIG, None)
    assert cfg is DEFAULT_CONFIG.camera_block('sim')


def test_resolver_rejects_unknown_instrument() -> None:
    """An unrecognized instrument name raises with a clear message."""
    with pytest.raises(ValueError, match='unknown sim instrument'):
        resolve_sim_inst_config(DEFAULT_CONFIG, 'hubble_wfc3')


def test_settings_coiss_nac_saturation() -> None:
    """A coiss_nac obs reports the Cassini saturation DN to the orchestrator."""
    settings = instrument_settings_from_obs(_obs('coiss_nac'))
    assert settings.saturation_dn == 4095.0


def test_settings_gossi_does_not_fit_rotation() -> None:
    """A gossi obs fits no camera rotation, as every instrument now does."""
    settings = instrument_settings_from_obs(_obs('gossi'))
    assert settings.fit_camera_rotation is False


def test_settings_vgiss_is_calibrated_if() -> None:
    """A vgiss obs reports calibrated-IF units with no saturation gate."""
    settings = instrument_settings_from_obs(_obs('vgiss_1_nac'))
    assert settings.data_units == 'calibrated_if'
    assert settings.saturation_dn is None


def test_settings_generic_defaults_to_raw_dn() -> None:
    """A generic obs takes the generic raw_dn sim block."""
    settings = instrument_settings_from_obs(_obs('generic'))
    assert settings.data_units == 'raw_dn'


def _lit_body_scene(instrument: str, *, size: int = 64) -> dict[str, Any]:
    """A scene with a single lit Lambert body, whose brightest value is 1."""
    return frame_scene(
        instrument=instrument,
        size=size,
        bodies=[
            {
                'name': 'B',
                'center_v': size / 2,
                'center_u': size / 2,
                'semi_a_px': size * 0.3,
                'semi_b_px': size * 0.25,
                'semi_c_px': size * 0.25,
                'illumination_angle': 20.0,
                'phase_angle': 30.0,
                'photometric_law': 'lambert',
            }
        ],
    )


def test_raw_dn_render_is_in_dn() -> None:
    """A raw_dn instrument render reaches DN well above the normalized signal's range."""
    img, _ = render_scene(_lit_body_scene('coiss_nac'))
    assert float(img.max()) > 100.0


def test_gossi_scales_to_8bit_well() -> None:
    """The gossi render is bounded by its 8-bit ADC ceiling, unlike 12-bit coiss."""
    gossi_img, _ = render_scene(_lit_body_scene('gossi'))
    coiss_img, _ = render_scene(_lit_body_scene('coiss_nac'))
    # Galileo's 8-bit ADC clips at 255 DN (the CCD full well sits above it in DN),
    # while the Cassini 12-bit chain reaches well past 255.
    assert float(gossi_img.max()) <= 255.0
    assert float(coiss_img.max()) > 255.0


def test_calibrated_if_render_stays_in_if_range() -> None:
    """A calibrated_if render stays in I/F: at most 1 above the calibrated sky residual."""
    img, _ = render_scene(_lit_body_scene('vgiss_1_nac'))
    residual = resolve_detector_defaults_native('vgiss_1_nac').calibrated_sky_if or 0.0
    assert float(img.max()) <= 1.0 + residual


def test_overrides_pin_an_individual_key() -> None:
    """An override pins one key while the rest still come from the instrument."""
    base = resolve_sim_inst_config(DEFAULT_CONFIG, 'coiss_nac')
    cfg = resolve_sim_inst_config(DEFAULT_CONFIG, 'coiss_nac', InstrumentConfig(star_psf_sigma=0.9))
    assert cfg == dataclasses.replace(base, star_psf_sigma=0.9)


def test_overrides_deep_merge_nested_block() -> None:
    """A nested override changes one sub-key and preserves its siblings."""
    base = resolve_sim_inst_config(DEFAULT_CONFIG, 'coiss_nac')
    overlay = InstrumentConfig(noise=InstrumentConfigNoise(read_noise_dn=7.0))
    cfg = resolve_sim_inst_config(DEFAULT_CONFIG, 'coiss_nac', overlay)
    assert cfg.noise == dataclasses.replace(base.noise, read_noise_dn=7.0)


def test_no_overrides_returns_the_live_block() -> None:
    """Without overrides the resolver returns the instrument block unchanged."""
    cfg = resolve_sim_inst_config(DEFAULT_CONFIG, 'coiss_nac', None)
    assert cfg is resolve_sim_inst_config(DEFAULT_CONFIG, 'coiss_nac')


def test_overrides_reach_the_obs_inst_config() -> None:
    """A scene's instrument_config override is visible on the obs inst config."""
    params = frame_scene(instrument='generic', instrument_config={'noise': {'read_noise_dn': 12.0}})
    obs = ObsSim.from_file('/tmp/sim_test.json', sim_params=params)
    assert obs.inst_config.noise.read_noise_dn == 12.0


def test_instrument_config_round_trips_through_the_scene_schema(tmp_path: Path) -> None:
    """instrument_config survives a scene save/load round-trip (GUI save path)."""
    sim_params = frame_scene(
        instrument='generic',
        instrument_config={'star_psf_sigma': 1.5, 'noise': {'read_noise_dn': 3.0}},
    )
    path = tmp_path / 'example.yaml'
    save_sim_scene(sim_params, path)
    scene = load_sim_scene(path)
    assert scene['instrument_config'] == {'star_psf_sigma': 1.5, 'noise': {'read_noise_dn': 3.0}}


def test_extfov_margin_unmatched_size_names_the_available_keys() -> None:
    """An uncovered image size fails with the size and the fallback keys."""
    with pytest.raises(ValueError, match=r'image size 777.*fallback sizes.*\[64, 512\]'):
        resolve_extfov_margin({512: (10, 10)}, {64: (4, 4), 512: (10, 10)}, 777)


def test_extfov_margin_fallback_covers_uncatalogued_size() -> None:
    """A size the instrument table lacks resolves through the generic table."""
    margin = resolve_extfov_margin({512: (10, 10)}, {64: (4, 4), 512: (10, 10)}, 64)
    assert margin == (4, 4)


def test_render_settings_log_lines_list_each_resolved_item() -> None:
    """The settings' lines name the instrument, binning, oversampling, PSF, modes, and seeds."""
    scene = frame_scene(
        instrument='coiss_nac',
        seed=11,
        artifacts={'instrument_defaults': True},
        optics={'psf': {'sigma_v': 1.5}},
    )
    text = '\n'.join(settings_for(scene).log_lines())
    for expected in (
        'Instrument: coiss_nac',
        'Binning: 1',
        'Oversampling: 4',
        'sigma_v=1.5',
        'Distortion:',
        'Detector:',
        'Seeds: random_seed 11',
    ):
        assert expected in text


def test_render_settings_detector_line_follows_the_vidicon_chain() -> None:
    """A vidicon render's detector line gives its line and pixel read noise in DN."""
    scene = frame_scene(
        instrument='vgiss_1_nac',
        seed=11,
        artifacts={'instrument_defaults': ['noise']},
    )
    detector = next(
        line for line in settings_for(scene).log_lines() if line.startswith('Detector:')
    )
    assert 'line read noise' in detector
    assert 'pixel read noise' in detector
    assert 'shot noise' not in detector
    assert 'read noise 0 e' not in detector
    assert 'full scale' in detector
    assert 'full well' not in detector


def _rough_body_obs(lumpiness: float) -> ObsSim:
    """An observation of a made-up body that carries the four body-shape attributes."""
    body = {
        'name': 'ROUGHY',
        'shape_model': 'polyhedral_mesh',
        'mesh_lumpiness': lumpiness,
        'mesh_n_lat': 24,
        'mesh_n_lon': 48,
        'ellipsoid_rms_residual_km': 12.0,
        'crater_scale_km': 3.0,
        'albedo_variation': 0.4,
        'shape_class_hint': 'highly_irregular',
    }
    scene = body_scene(radius=40.0, size=128, body=body)
    return ObsSim.from_file('/tmp/rough_body.json', sim_params=scene)


def _limb_spread(obs: ObsSim) -> float:
    """The spread of the body's limb radius around its mean, as a fraction of the mean."""
    mask = obs.data > 0.5 * obs.data.max()
    v, u = np.nonzero(mask)
    dv, du = v - v.mean(), u - u.mean()
    bins = np.digitize(np.arctan2(dv, du), np.linspace(-np.pi, np.pi, 37))
    radius = np.hypot(dv, du)
    limb = np.array([radius[bins == k].max() for k in range(1, 37) if np.any(bins == k)])
    return float(limb.std() / limb.mean())


def test_a_made_up_rough_body_renders_its_roughness() -> None:
    """The body that carries a large residual is drawn with a ragged limb."""
    assert _limb_spread(_rough_body_obs(0.5)) > 0.05


def test_the_navigator_reads_a_scene_bodys_passed_attributes() -> None:
    """The shape lookup inside the run returns the values the scene passed."""
    obs = _rough_body_obs(0.5)
    shape = load_body_shape('ROUGHY', config=obs.config)
    assert shape.ellipsoid_rms_residual_km == 12.0
    assert shape.crater_scale_km == 3.0
    assert shape.albedo_variation == 0.4
    assert shape.shape_class_hint == 'highly_irregular'


def test_the_passed_entry_marks_the_residual_as_an_estimate() -> None:
    """The entry the scene adds says its residual is an estimate."""
    entry = _rough_body_obs(0.5).config.sky.body_shape['ROUGHY']
    assert entry.ellipsoid_rms_residual_basis == 'estimate'


def test_the_passed_entry_leaves_out_what_the_scene_never_passes() -> None:
    """The entry never carries the radii, the ephemeris residual, or the blob diameter."""
    entry = _rough_body_obs(0.5).config.sky.body_shape['ROUGHY']
    assert entry.radii_km is None
    assert entry.spice_orbital_residual_km is None
    assert entry.min_blob_diameter_px is None


def test_the_attributes_stay_in_their_run() -> None:
    """The default configuration does not learn the body, and a run without it is unchanged."""
    _rough_body_obs(0.5)
    assert 'ROUGHY' not in DEFAULT_CONFIG.sky.body_shape
    plain = ObsSim.from_file('/tmp/plain.json', sim_params=body_scene(size=64))
    assert plain.config is DEFAULT_CONFIG


def test_a_nav_override_passes_attributes_the_body_does_not_carry() -> None:
    """The navigator reads an override's value in place of the body's own."""
    scene = body_scene(
        size=64, body={'crater_scale_km': 1.0, 'nav_override': {'crater_scale_km': 7.0}}
    )
    obs = ObsSim.from_file('/tmp/override_body.json', sim_params=scene)
    assert load_body_shape('RHEA', config=obs.config).crater_scale_km == 7.0


def test_render_settings_detector_line_scales_the_ccd_well_by_binning() -> None:
    """A binned CCD frame pixel holds binning squared native wells, and the line says so."""
    scene = frame_scene(instrument='coiss_nac', seed=11, artifacts={'instrument_defaults': True})
    native = settings_for(scene).detector
    scene['detector'] = {**scene.get('detector', {}), 'binning': 2}
    binned = settings_for(scene)
    detector = next(line for line in binned.log_lines() if line.startswith('Detector:'))
    assert f'full well {native.full_well_e * 4:g} e' in detector
