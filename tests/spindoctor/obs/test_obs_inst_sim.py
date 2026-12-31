"""ObsSim construction: renderer output metadata and scene-path handling.

``ObsSim.from_file_with_truth`` renders the scene and returns the renderer's
truth-side output beside the observation, for the image-side consumers (the
backplane stage and the tests).  These tests guard the per-body mask map: a
renderer change that stops populating ``body_mask_map`` degrades those consumers
silently, because nothing on the navigation path reads it.

They also check that a scene supplied in memory is validated before it renders,
that a scene file is validated once although it is both loaded and rendered, and
how the scene path is resolved.  The path of a scene handed over in memory is only
a label, so resolving it must not reach storage; a scene read from a file or a URL must be
fetched before it can be parsed.

Last, they check that the faint-star limit follows the frame's readout binning, reading
each mode's values from the navigator's own block, and that an unbinned frame's limit
reads the unbinned values.
"""

import dataclasses
import math
import re
import warnings
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from oops import Meshgrid
from oops.backplane import Backplane
from oops.body import Body as OopsBody
from oops.frame import Frame
from oops.path import Path as OopsPath
from starcat import Star
from tests.packaged_sections import NavConfigWith
from tests.shims import bare_nav_context
from tests.spindoctor.sim.scenes import frame_scene

from spindoctor.config import DEFAULT_CONFIG, IMAGE_LOGGER
from spindoctor.config.logging_config import LogLevels, set_log_levels
from spindoctor.feature.feature_type import NavFeatureType
from spindoctor.nav_model.nav_model_body import NavModelBody
from spindoctor.nav_model.rings.ring_feature import RingFeature
from spindoctor.nav_model.rings.ring_render_context import RingsRenderContext
from spindoctor.nav_model.stars.conflicts import _check_one_star
from spindoctor.nav_model.stars.nav_model_stars import NavModelStars
from spindoctor.nav_model.stars.smeared_psf import compute_smear_vector_px
from spindoctor.obs import obs_inst_sim
from spindoctor.obs.obs_inst_sim import ObsSim, _body_axes
from spindoctor.obs.obs_snapshot_inst import ObsSnapshotInst
from spindoctor.obs.sim_star_catalog import SimStarCatalog
from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.radiance.compose import place_scene_body
from spindoctor.sim.render.roll import Pointing
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.boundary import build_nav_params
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.idealized import body_km_per_pixel, frame_rad_per_px
from spindoctor.sim.scene.idealized_ring import RingSystemGeometry
from spindoctor.sim.scene.io import load_sim_scene, save_sim_scene
from spindoctor.sim.scene.truth import scene_readout
from spindoctor.sim.scene.truth_echo import SimSceneTruthEchoWarning
from spindoctor.sim.scene.validate import parse_body, parse_scene
from spindoctor.sim.shared.body_view import view_axes
from spindoctor.sim.shared.ring import compute_orbit_radii, ring_orbit
from spindoctor.sim.shared.ring_layout import band_outer_orbit, ring_feature_layout
from spindoctor.sim.shared.ring_projection import (
    RingProjection,
    ring_camera_axes,
    ring_plane_from_sky,
)
from spindoctor.support.time import utc_to_et
from spindoctor.support.types import NDArrayFloatType

_SIZE = 96


def _body_scene() -> dict[str, Any]:
    """A minimal scene with one named ellipsoid body."""
    return {
        'size_v': _SIZE,
        'size_u': _SIZE,
        'instrument': 'coiss_nac',
        'random_seed': 7,
        'bodies': [
            {
                'name': 'PEBBLE',
                'center_v': _SIZE / 2.0,
                'center_u': _SIZE / 2.0,
                'semi_a_km': 20.0,
                'semi_b_km': 15.0,
                'range_km': 1.0 / resolve_frame_rad_per_px('coiss_nac', 1),
            }
        ],
    }


def test_body_mask_map_is_populated() -> None:
    """A scene with a body yields a non-empty per-body mask map."""
    _obs, truth = ObsSim.from_file_with_truth('/tmp/obs_sim_body.yaml', sim_params=_body_scene())
    assert 'PEBBLE' in truth.body_mask_map


def test_body_mask_shape_matches_the_render() -> None:
    """Each body mask is a boolean plane the shape of the rendered image."""
    obs, truth = ObsSim.from_file_with_truth('/tmp/obs_sim_body.yaml', sim_params=_body_scene())
    mask = truth.body_mask_map['PEBBLE']
    assert mask.dtype == np.bool_
    assert mask.shape == np.asarray(obs.data).shape
    assert mask.any()


def test_navigation_logs_the_render_settings_at_debug_level(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The observation writes the resolved render settings once, under the obs key."""
    set_log_levels(LogLevels(image='DEBUG', modules={'obs': 'DEBUG'}))
    with IMAGE_LOGGER.open('IMAGE', level='DEBUG'):
        ObsSim.from_file('/tmp/obs_sim_body.yaml', sim_params=_body_scene())
    out = capsys.readouterr().out
    assert out.count('SIMULATED RENDER SETTINGS') >= 1
    assert out.count('Instrument: coiss_nac') == 1
    assert out.count('Seeds: random_seed 7') == 1


def test_invalid_in_memory_scene_is_refused() -> None:
    """A scene supplied in memory is validated, and the error starts with its label."""
    scene = {**_body_scene(), 'exposure_seconds': 2.0}
    with pytest.raises(
        SimSceneValidationError,
        match='^' + re.escape("obs_sim_bad.yaml: unknown keys: ['exposure_seconds']"),
    ):
        ObsSim.from_file('obs_sim_bad.yaml', sim_params=scene)


def test_in_memory_scene_creates_nothing_beside_the_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scene supplied in memory leaves the working directory untouched.

    The scene exists only as a mapping, so its name is a label rather than a
    file: resolving it against storage would materialize a directory in
    whatever directory the process happens to be running in.
    """
    monkeypatch.chdir(tmp_path)
    obs = ObsSim.from_file('sim://in_memory', sim_params=_body_scene())
    assert list(tmp_path.iterdir()) == []
    assert obs.image_abspath.name == 'in_memory'


def test_scene_file_supplies_the_sim_params(tmp_path: Path) -> None:
    """With no sim_params supplied the scene is read from the named file."""
    scene_path = tmp_path / 'pebble.yaml'
    save_sim_scene(_body_scene(), scene_path)
    obs = ObsSim.from_file(scene_path)
    assert obs.nav_params.scene_name == 'pebble'
    assert np.asarray(obs.data).shape == (_SIZE, _SIZE)


def test_a_scene_file_is_validated_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A scene file that ObsSim loads and then renders prints its truth echo once.

    The scene is given by a relative path, which ObsSim resolves to an absolute one
    for loading, so the render must label the scene as the load did.
    """
    monkeypatch.chdir(tmp_path)
    scene = {
        **_body_scene(),
        # The generic camera's star limit reads the published read noise.
        'instrument': 'generic',
        'noise': {'read_noise_dn': 4.0},
        'instrument_config': {'noise': {'read_noise_dn': 4.0}},
    }
    scene_path = tmp_path / 'echo.yaml'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', SimSceneTruthEchoWarning)
        save_sim_scene(scene, scene_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        ObsSim.from_file('echo.yaml')
    echoes = [w for w in caught if issubclass(w.category, SimSceneTruthEchoWarning)]
    assert len(echoes) == 1


def test_scene_url_is_fetched_before_it_is_parsed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scene named by URL is brought to local storage before it is read.

    A ``file://`` URL is not a path any reader can open as it stands; only the
    file cache turns it into one.  Merely rendering the URL absolute leaves a
    path that does not exist, so the scene must be fetched.
    """
    monkeypatch.chdir(tmp_path)
    scene_path = tmp_path / 'pebble_url.yaml'
    save_sim_scene(_body_scene(), scene_path)
    # as_uri() rather than an f-string: it escapes the characters a URL has to
    # escape and spells a drive letter the way a URL spells one, neither of
    # which an interpolated POSIX path does.
    obs = ObsSim.from_file(scene_path.as_uri())
    assert obs.nav_params.scene_name == 'pebble_url'


def _star_limit_obs(instrument: str, exposure_sec: float, **detector: Any) -> ObsSim:
    """A star-free frame with the given ``detector`` settings."""
    scene: dict[str, Any] = {
        'instrument': instrument,
        'size_v': 64,
        'size_u': 64,
        'random_seed': 1,
        'exposure_sec': exposure_sec,
    }
    if detector:
        scene['detector'] = detector
    return ObsSim.from_file('/tmp/obs_sim_star_limit.yaml', sim_params=scene)


def _star_limit(instrument: str, exposure_sec: float, **detector: Any) -> float:
    """The faint-star limit of a star-free frame with the given ``detector`` settings."""
    return _star_limit_obs(instrument, exposure_sec, **detector).star_max_usable_vmag()


@pytest.mark.parametrize(
    ('instrument', 'exposure_sec', 'expected'),
    [
        # 1.393e8 e-/s over 30.27 e-/DN at gain state 2 (29), for 1 s less the 2.6946 ms
        # shutter offset; the dimmest visible star holds 34.0 DN, searched 1 mag deeper.
        (
            'coiss_nac',
            1.0,
            2.5 * math.log10(1.393e8 * (1.0 - 2.6946e-3) / 30.27 / 34.0) + 1.0,
        ),
        ('coiss_calib_wac', 1.0, 9.70434034771948),
        ('gossi', 1.0, 11.53007000685654),
        ('nhlorri', 5.0, 16.011848983831527),
        ('vgiss_2_nac', 1.0, 9.594188621598185),
    ],
)
def test_the_star_limit_is_the_navigators_photometric_limit(
    instrument: str, exposure_sec: float, expected: float
) -> None:
    """A frame's limit is the one a real frame gets from the navigator's star photometry.

    The expected limits are fixed numbers on purpose, so a change to the formula or to
    its inputs shows here, where an expected value derived through the same
    code would change with it.  They cover a raw and a calibrated camera, a camera whose
    photometry counts DN, and one without filters.
    """
    assert _star_limit(instrument, exposure_sec) == pytest.approx(expected, rel=0.0, abs=1e-9)


def test_a_calibrated_frame_has_the_raw_frames_limit() -> None:
    """A calibrated frame's limit is the raw frame's, as for real frames of the camera."""
    assert _star_limit('coiss_calib_nac', 1.0) == _star_limit('coiss_nac', 1.0)


@pytest.mark.parametrize(
    ('filter_name', 'offset_mag'),
    [('CL1+GRN', 1.33), ('BL1+GRN', 5.88)],
)
def test_a_filter_moves_the_limit_by_its_offset(filter_name: str, offset_mag: float) -> None:
    """A frame through a filter has its limit brighter by the filter's magnitude offset.

    The offsets are the navigator's own, from its star photometry.  The renderer's filter
    throughputs dim a star by 1.36 and 6.00 mag in these two filters.
    """
    shift = _star_limit('coiss_nac', 1.0, filter=filter_name) - _star_limit('coiss_nac', 1.0)
    assert shift == pytest.approx(-offset_mag, rel=0.0, abs=1e-9)


def test_a_filter_spelled_loosely_has_the_limit_of_its_canonical_spelling() -> None:
    """A scene's accepted spelling of a filter combination gives the label spelling's limit."""
    loose = _star_limit('coiss_nac', 1.0, filter=' cl1 + grn ')
    assert loose == _star_limit('coiss_nac', 1.0, filter='CL1+GRN')


def test_the_clear_filter_has_the_limit_of_a_frame_without_a_filter() -> None:
    """A scene without a filter renders at the clear filter's scale and has its limit."""
    assert _star_limit('coiss_nac', 1.0, filter='CL1+CL2') == _star_limit('coiss_nac', 1.0)


def test_a_binned_frame_reads_its_modes_threshold() -> None:
    """A frame summed 2x2 reads the 2x2 mode's dimmest visible star, 76.3 DN against 34.0."""
    shift = _star_limit('coiss_nac', 1.0, binning=2) - _star_limit('coiss_nac', 1.0)
    assert shift == pytest.approx(2.5 * math.log10(34.0 / 76.3), rel=0.0, abs=1e-9)


def test_a_stated_gain_state_reads_its_photometry_entries() -> None:
    """Gain state 3 reads the 12 entries: 13.27 e-/DN and 76.7 DN, against 30.27 and 34.0."""
    shift = _star_limit('coiss_nac', 1.0, gain_state=3) - _star_limit('coiss_nac', 1.0)
    expected = 2.5 * math.log10((30.27 / 13.27) * (34.0 / 76.7))
    assert shift == pytest.approx(expected, rel=0.0, abs=1e-9)


def test_the_generic_cameras_limit_reads_its_noise_values() -> None:
    """The generic camera's limit is where a star's peak pixel falls to twice its noise.

    Its block gives 1.3e4 DN/s, a 1 px PSF sigma, and 1 DN of read noise.
    """
    expected = 2.5 * math.log10(1.3e4 / (2.0 * math.pi) / 2.0)
    assert _star_limit('generic', 1.0) == pytest.approx(expected, rel=0.0, abs=1e-9)


def test_a_binning_without_a_spelled_state_is_refused() -> None:
    """A binning missing from the entry's spelled states is refused."""
    obs = _star_limit_obs('coiss_nac', 1.0)
    obs.nav_params = dataclasses.replace(obs.nav_params, binning=8)
    with pytest.raises(
        ValueError,
        match=r"sim instrument 'coiss_nac' lacks a navigator\.star_photometry_states entry "
        r'for binning 8',
    ):
        obs.star_max_usable_vmag()


def test_a_gain_state_without_a_spelling_is_refused() -> None:
    """A gain state missing from the entry's spelled states is refused."""
    obs = _star_limit_obs('coiss_nac', 1.0)
    obs.nav_params = dataclasses.replace(obs.nav_params, gain_state=7)
    with pytest.raises(
        ValueError,
        match=r"sim instrument 'coiss_nac' lacks gain state 7 in "
        r'navigator\.star_photometry_states\.1\.gain_states',
    ):
        obs.star_max_usable_vmag()


def test_a_calibrated_block_without_star_photometry_is_refused() -> None:
    """A calibrated frame's limit reads the star photometry, as a real frame's does."""
    obs = _star_limit_obs('coiss_calib_nac', 1.0)
    obs._camera_block = dataclasses.replace(obs.inst_config, star_photometry=None)
    with pytest.raises(
        ValueError,
        match=r"the navigator block of sim instrument 'coiss_calib_nac' lacks "
        r'star_photometry, which the star limit of a calibrated frame reads',
    ):
        obs.star_max_usable_vmag()


@pytest.mark.parametrize('key', ['read_noise_dn', 'star_flux_dn_per_s_vmag0'])
def test_a_block_without_photometry_or_a_noise_value_is_refused(key: str) -> None:
    """The generic camera's limit reads both noise values, so a block lacking one is refused."""
    obs = _star_limit_obs('generic', 1.0)
    changes: dict[str, Any] = {key: None}
    noise = dataclasses.replace(obs.inst_config.noise, **changes)
    obs._camera_block = dataclasses.replace(obs.inst_config, noise=noise)
    with pytest.raises(
        ValueError,
        match=r"the navigator block of sim instrument 'generic' has no star_photometry, so "
        r'its star limit reads noise\.star_flux_dn_per_s_vmag0 and noise\.read_noise_dn',
    ):
        obs.star_max_usable_vmag()


def test_a_stated_range_sets_the_bodys_scale() -> None:
    """A body at a range of 3 km per pixel over the plate scale spans 3 km per pixel."""
    scene = _body_scene()
    scene['bodies'][0]['range_km'] = 3.0 / math.radians(1.2376 / 3600.0)
    obs = ObsSim.from_file('/tmp/scale.json', sim_params=scene)
    inventory = obs.inventory(['PEBBLE'], return_type='full')['PEBBLE']
    km_per_pixel = float(cast(Any, obs.fov).uv_scale.vals[0]) * float(inventory['range'])
    assert km_per_pixel == pytest.approx(3.0)


def test_the_oops_ellipsoid_holds_the_scene_radii_in_km() -> None:
    """The oops body has the km of the scene's semi-axes, c, b, and a along x, y, and z."""
    scene = _body_scene()
    scene['bodies'][0].update(semi_a_km=600.0, semi_b_km=400.0, semi_c_km=300.0, range_km=2.0e6)
    obs = ObsSim.from_file('sim://oops_radii', sim_params=scene)
    surface = cast(Any, OopsBody).lookup(obs.oops_surface_key('PEBBLE')).surface
    assert tuple(float(radius) for radius in surface.radii) == (300.0, 400.0, 600.0)


def test_the_oops_radius_is_the_rendered_semi_axis_times_the_km_per_pixel() -> None:
    """A sphere's reported radius in km is its drawn radius in pixels times its km per pixel."""
    scene = _body_scene()
    scene['bodies'][0].update(semi_a_km=500.0, semi_b_km=500.0, semi_c_km=500.0, range_km=2.0e6)
    obs = ObsSim.from_file('sim://oops_radius', sim_params=scene)
    typed = parse_scene(scene, source='probe')
    km_per_pixel = body_km_per_pixel(typed, 0, scene_readout(typed))
    drawn_px = (typed.bodies or ())[0].semi_axes_px(km_per_pixel)[0]
    assert obs.oops_radius_km('PEBBLE') == pytest.approx(drawn_px * km_per_pixel, rel=1e-9)


def test_each_body_spans_its_range_times_the_plate_scale() -> None:
    """Two bodies at 1e6 and 2e6 km span 1 and 2 times the plate scale's km at 1e6 km."""
    scene = _body_scene()
    first = cast(list[dict[str, Any]], scene['bodies'])[0]
    first.update(range_km=1.0e6)
    second = dict(first, name='BOULDER', range_km=2.0e6)
    scene['bodies'].append(second)
    obs = ObsSim.from_file('sim://two_scales', sim_params=scene)
    rad_per_px = resolve_frame_rad_per_px('coiss_nac', 1)
    scale = float(cast(Any, obs.fov).uv_scale.vals[0])
    for name, range_km in (('PEBBLE', 1.0e6), ('BOULDER', 2.0e6)):
        inventory = obs.inventory([name], return_type='full')[name]
        assert scale * float(inventory['range']) == pytest.approx(range_km * rad_per_px)


def test_the_production_models_incidence_follows_the_scene_sun() -> None:
    """A body that leaves its light unset is lit from the scene Sun, as the renderer lights it."""
    scene = _body_scene()
    scene['sun'] = {'illumination_angle': 90.0, 'phase_angle': 50.0}
    body = cast(list[dict[str, Any]], scene['bodies'])[0]
    body.update(semi_b_km=20.0)
    obs = ObsSim.from_file('sim://sun_incidence', sim_params=scene)
    bp = Backplane(
        obs, meshgrid=Meshgrid.for_fov(obs.fov, origin=(_SIZE / 2.0,) * 2, limit=(_SIZE / 2.0,) * 2)
    )
    incidence = float(np.degrees(bp.incidence_angle(obs.oops_key('PEBBLE')).vals.ravel()[0]))
    assert incidence == pytest.approx(50.0, abs=0.1)


@pytest.mark.parametrize('range_km', [2.0e5, 1.0e6])
def test_the_production_models_phase_matches_the_renderers_off_axis(range_km: float) -> None:
    """oops finds the phase the renderer's body light states, at any range."""
    scene = _body_scene()
    scene['sun'] = {'illumination_angle': 90.0, 'phase_angle': 50.0}
    body = cast(list[dict[str, Any]], scene['bodies'])[0]
    body.update(range_km=range_km, center_u=_SIZE - 20.0)
    obs = ObsSim.from_file('sim://off_axis_phase', sim_params=scene)
    _, expected_phase = (obs.nav_params.bodies or ())[0].light_angles(
        obs.nav_params.sun, (_SIZE, _SIZE), obs.nav_params.rad_per_px()
    )
    origin = (_SIZE - 20.0, _SIZE / 2.0)
    bp = Backplane(obs, meshgrid=Meshgrid.for_fov(obs.fov, origin=origin, limit=origin))
    phase = float(np.degrees(bp.phase_angle(obs.oops_key('PEBBLE')).vals.ravel()[0]))
    assert phase == pytest.approx(expected_phase, abs=0.01)


def _star_scene(**keys: Any) -> dict[str, Any]:
    """A scene of three stars, with the keys given added at the top level."""
    scene: dict[str, Any] = {
        'size_v': _SIZE,
        'size_u': _SIZE,
        'instrument': 'coiss_nac',
        'random_seed': 7,
        'stars': [
            {'name': 'A', 'v': 20.5, 'u': 30.5, 'vmag': 7.0, 'spectral_class': 'K0'},
            {'name': 'B', 'v': 60.25, 'u': 70.75, 'vmag': 8.5},
            {'name': 'C', 'v': 40.5, 'u': 10.5, 'vmag': 9.0, 'spectral_class': 'B5'},
        ],
    }
    scene.update(keys)
    return scene


def _star_obs(**keys: Any) -> ObsSim:
    """The observation of :func:`_star_scene`."""
    return ObsSim.from_file('sim://stars', sim_params=_star_scene(**keys))


def test_a_scene_with_stars_queries_only_its_own_catalog() -> None:
    """A simulated frame queries the ``sim`` catalog, whatever the configuration lists."""
    obs = _star_obs()
    assert obs.star_catalog_names(obs.config) == ('sim',)


def test_a_scene_without_stars_queries_no_catalog() -> None:
    """A scene with no stars has no catalog to query, and no UCAC4 to fall back to."""
    scene = _star_scene()
    scene.pop('stars')
    obs = ObsSim.from_file('sim://no_stars', sim_params=scene)
    assert obs.star_catalog_names(obs.config) == ()


@pytest.mark.parametrize('name', ['ucac4', 'tycho2', 'ybsc'])
def test_a_simulated_frame_refuses_a_real_catalog(name: str) -> None:
    """A simulated frame never reads UCAC4, Tycho-2, or the Yale catalog."""
    with pytest.raises(
        ValueError, match=re.escape(f"a simulated frame has no star catalog '{name}'")
    ):
        _star_obs().star_catalog(cast(Any, name))


def test_the_camera_points_off_the_celestial_pole() -> None:
    """The frame's right ascension is defined, and clear of the wrap, across its width."""
    ra_min, ra_max, dec_min, dec_max = _star_obs().ra_dec_limits_ext()
    assert math.pi - 0.1 < ra_min < ra_max < math.pi + 0.1
    assert math.radians(5.0) < dec_min < dec_max < math.radians(15.0)


def test_a_catalog_star_returns_to_its_pixel_through_the_navigators_projection() -> None:
    """Each star's sky position projects back to the pixel the scene gives it."""
    obs = _star_obs()
    stars = cast(Any, obs.star_catalog('sim')).stars
    ra = [star.ra for star in stars]
    dec = [star.dec for star in stars]
    u, v = obs.uv_from_ra_and_dec(ra, dec, apparent=True).to_scalars()
    assert u.vals == pytest.approx([30.5, 70.75, 10.5], abs=1e-5)
    assert v.vals == pytest.approx([20.5, 60.25, 40.5], abs=1e-5)


def test_the_catalog_answers_a_box_of_sky_and_magnitude() -> None:
    """A box query returns the stars inside it, in the scene's order."""
    obs = _star_obs()
    ra_min, ra_max, dec_min, dec_max = obs.ra_dec_limits_ext()
    found = obs.star_catalog('sim').find_stars(
        ra_min=ra_min, ra_max=ra_max, dec_min=dec_min, dec_max=dec_max, vmag_min=0.0, vmag_max=8.6
    )
    assert [star.unique_number for star in found] == [1, 2]


def test_the_catalog_takes_no_magnitude_limit_as_no_limit() -> None:
    """A box with no magnitude limits returns every star in the sky box."""
    obs = _star_obs()
    ra_min, ra_max, dec_min, dec_max = obs.ra_dec_limits_ext()
    found = obs.star_catalog('sim').find_stars(
        ra_min=ra_min, ra_max=ra_max, dec_min=dec_min, dec_max=dec_max
    )
    assert [star.unique_number for star in found] == [1, 2, 3]


def test_the_catalog_box_wraps_past_right_ascension_zero() -> None:
    """A box whose lower right ascension exceeds its upper one holds a star on either side."""
    obs = _star_obs()
    catalog = obs.star_catalog('sim')
    star = cast(Any, catalog).stars[0]
    found = catalog.find_stars(
        ra_min=star.ra, ra_max=star.ra - 1.0, dec_min=star.dec - 1e-3, dec_max=star.dec + 1e-3
    )
    assert star in list(found)


def test_the_catalog_box_wraps_across_a_celestial_pole() -> None:
    """A box whose lower declination exceeds its upper one holds a star near that pole."""
    catalog = SimStarCatalog([_record(ra=1.0, dec=math.radians(89.0))])
    found = catalog.find_stars(
        ra_min=0.0, ra_max=2 * math.pi, dec_min=math.radians(85.0), dec_max=math.radians(-85.0)
    )
    assert [star.unique_number for star in found] == [1]


def test_the_catalog_box_keeps_only_the_stars_inside_it_in_each_axis() -> None:
    """A box around one star returns that star, and a box that misses it in either axis, none."""
    catalog = _star_obs().star_catalog('sim')
    star = cast(Any, catalog).stars[0]
    pad = 1e-6
    around = catalog.find_stars(
        ra_min=star.ra - pad, ra_max=star.ra + pad, dec_min=star.dec - pad, dec_max=star.dec + pad
    )
    assert [s.unique_number for s in around] == [1]
    off_ra = catalog.find_stars(
        ra_min=star.ra + 2 * pad,
        ra_max=star.ra + 3 * pad,
        dec_min=star.dec - pad,
        dec_max=star.dec + pad,
    )
    assert list(off_ra) == []
    off_dec = catalog.find_stars(
        ra_min=star.ra - pad,
        ra_max=star.ra + pad,
        dec_min=star.dec + 2 * pad,
        dec_max=star.dec + 3 * pad,
    )
    assert list(off_dec) == []


def _record(*, ra: float, dec: float) -> Star:
    """Build a one-star catalog record at a sky position."""
    record = Star()
    record.unique_number = 1
    record.ra = ra
    record.dec = dec
    record.vmag = 5.0
    return record


def test_the_catalog_gives_each_star_the_color_of_its_spectral_class() -> None:
    """A star's B - V and temperature follow from its spectral class, as the renderer's do."""
    stars = cast(Any, _star_obs().star_catalog('sim')).stars
    assert stars[0].b_v == pytest.approx(Star.bmv_from_sclass('K0'))
    assert stars[2].temperature == pytest.approx(Star.temperature_from_sclass('B5'))
    assert [star.name for star in stars] == ['A', 'B', 'C']


def test_the_star_smear_is_what_production_predicts_from_the_attitude() -> None:
    """The model's smear vector is the scene's ``star_smear``, from the attitude alone."""
    obs = _star_obs(star_smear=[2.0, -3.0])
    assert compute_smear_vector_px(obs) == pytest.approx((2.0, -3.0), abs=1e-5)


def test_the_predicted_star_smear_ignores_the_planted_roll() -> None:
    """The prediction comes from published inputs, so the planted roll never turns it.

    The image turns the streak with the roll, and the navigator is not told the roll, so
    the predicted streak keeps the published direction.
    """
    obs = _star_obs(star_smear=[8.0, 0.0], offset_rotation_deg=90.0)
    assert compute_smear_vector_px(obs) == pytest.approx((8.0, 0.0), abs=1e-5)


def test_a_scene_without_star_smear_predicts_none() -> None:
    """A scene that sets no ``star_smear`` has a fixed attitude."""
    assert compute_smear_vector_px(_star_obs()) == pytest.approx((0.0, 0.0), abs=1e-5)


def test_the_star_model_takes_its_stars_from_the_scene_catalog() -> None:
    """Production reduces the scene's stars as its ``sim`` catalog, smear and all."""
    obs = _star_obs(star_smear=[1.0, 2.0])
    model = NavModelStars('stars', obs)
    model.create_model()
    by_name = {star.name: star for star in model.stars}
    assert set(by_name) == {'A', 'B', 'C'}
    star = by_name['B']
    assert star.catalog_name == 'sim'
    assert star.v == pytest.approx(60.25, abs=1e-5)
    assert star.u == pytest.approx(70.75, abs=1e-5)
    assert star.move_v == pytest.approx(1.0, abs=1e-5)
    assert star.move_u == pytest.approx(2.0, abs=1e-5)


def test_the_star_model_never_reads_a_real_catalog_for_a_simulated_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A simulated frame's stars come out even when every real catalog would fail."""

    def _fail() -> None:
        raise AssertionError('a real catalog was read')

    for name in ('ucac4', 'tycho2', 'ybsc'):
        monkeypatch.setattr(f'spindoctor.support.star_catalogs.get_{name}_catalog', _fail)
    model = NavModelStars('stars', _star_obs())
    model.create_model()
    assert len(model.stars) == 3


def test_the_star_model_is_built_only_for_a_scene_with_stars() -> None:
    """A scene with no stars is given no star model."""
    scene = _star_scene()
    scene.pop('stars')
    obs = ObsSim.from_file('sim://no_stars', sim_params=scene)
    assert not NavModelStars.applies_to(obs)
    assert NavModelStars.applies_to(_star_obs())


def test_a_star_behind_a_body_is_marked_as_a_body_conflict() -> None:
    """Production's conflict check runs on a simulated frame's bodies."""
    scene = _star_scene()
    scene['bodies'] = [
        {
            'name': 'PEBBLE',
            'center_v': 40.5,
            'center_u': 10.5,
            'semi_a_km': 8.0,
            'semi_b_km': 8.0,
            'range_km': 1.0 / resolve_frame_rad_per_px('coiss_nac', 1),
        }
    ]
    obs = ObsSim.from_file('sim://hidden_star', sim_params=scene)
    model = NavModelStars('stars', obs)
    model.create_model()
    conflicts = {star.name: star.conflicts for star in model.stars}
    assert conflicts['C'] == 'BODY: PEBBLE'
    assert conflicts['A'] == ''


def test_the_navigators_inputs_do_not_change_with_the_scenes_truth_keys() -> None:
    """Truth keys of stars and of the scene leave the navigator's view and catalog alone."""
    wild: dict[str, Any] = {
        'offset_v': 3.5,
        'offset_u': -2.5,
        'offset_rotation_deg': 4.0,
        'star_catalog_scatter_px': 2.0,
    }
    scene = _star_scene(**wild)
    for star in scene['stars']:
        star.update(
            catalog_error_v=4.0,
            catalog_error_u=-3.0,
            delta_mag=2.5,
            companion={'sep_px': 3.0, 'delta_mag': 0.5, 'angle_deg': 40.0},
        )
    scene['stars'].append({'name': 'HIDDEN', 'v': 50.5, 'u': 50.5, 'vmag': 8.0, 'navigable': False})
    plain = _star_obs()
    planted = ObsSim.from_file('sim://wild', sim_params=scene)
    assert planted.nav_params.stars == plain.nav_params.stars
    plain_records = [vars(star) for star in cast(Any, plain.star_catalog('sim')).stars]
    planted_records = [vars(star) for star in cast(Any, planted.star_catalog('sim')).stars]
    assert planted_records == plain_records
    planted_model = NavModelStars('stars', planted)
    planted_model.create_model()
    plain_model = NavModelStars('stars', plain)
    plain_model.create_model()
    assert [(s.v, s.u, s.vmag) for s in planted_model.stars] == [
        (s.v, s.u, s.vmag) for s in plain_model.stars
    ]


_SCENES = Path(__file__).resolve().parents[2] / 'integration' / 'sim_scenes'
"""The committed simulated scenes."""

_EDGE_TOLERANCE_PX = 0.01
"""How far the oops ring plane may put a ring edge from the renderer's, in pixels."""


def _ring_scene(name: str, **ring_keys: Any) -> dict[str, Any]:
    """A committed scene's parameters, with keys of its ``ring_system`` block overridden."""
    scene = load_sim_scene(_SCENES / name)
    scene['ring_system'] = {**scene['ring_system'], **ring_keys}
    return scene


def _scene_km(scene: dict[str, Any], pixels: float) -> float:
    """The length in km of ``pixels`` ring-plane pixels at the scene's ring system range."""
    rad_per_px = resolve_frame_rad_per_px(scene['instrument'], int(scene['detector']['binning']))
    return pixels * float(scene['ring_system']['range_km']) * rad_per_px


def _nominal_edges_px(ring_system: dict[str, Any], km_per_pixel: float) -> list[float]:
    """Each feature's circular edge radii, in ring-plane pixels."""
    edges: list[float] = []
    for feature in ring_system['features']:
        orbit = feature['orbit']
        a_km = float(orbit['a_km']) / km_per_pixel
        if 'width_km' in feature:
            width = float(feature['width_km']) / km_per_pixel
        else:
            edges.append(float(a_km))
            continue
        edges += [a_km - width / 2.0, a_km + width / 2.0]
    return edges


def _renderer_projection(obs: ObsSim, scene: dict[str, Any]) -> RingProjection:
    """The renderer's view of the scene's ring system: a pinhole camera at its range."""
    geometry = scene['ring_system']['geometry']
    size_v, size_u = int(scene['size_v']), int(scene['size_u'])
    center_v, center_u = RingSystemGeometry(**geometry).center_vu((size_v, size_u))
    return RingProjection(
        geometry['opening_deg_obs'],
        geometry.get('node_deg', 0.0),
        distance=1.0 / obs.nav_params.rad_per_px(),
        axis_dv=center_v - size_v / 2.0,
        axis_du=center_u - size_u / 2.0,
    )


def _worst_edge_error_px(obs: ObsSim, scene: dict[str, Any], projection: RingProjection) -> float:
    """The largest distance, in pixels, from oops's ring edges to the renderer's.

    The distance is the radius difference over the renderer's radial gradient, taken at
    every pixel within half a pixel of a nominal edge that the frame shows.
    """
    ring_system = scene['ring_system']
    planet = str(ring_system['planet'])
    key = obs.oops_ring_key(planet)
    assert key is not None
    km_per_pixel = obs.nav_params.ring_km_per_pixel()
    radius_oops = np.asarray(Backplane(obs).ring_radius(key).vals) / km_per_pixel
    size_v, size_u = int(scene['size_v']), int(scene['size_u'])
    center_v, center_u = RingSystemGeometry(**ring_system['geometry']).center_vu((size_v, size_u))
    dv, du = np.broadcast_arrays(
        (np.arange(size_v) + 0.5 - center_v)[:, None], (np.arange(size_u) + 0.5 - center_u)[None, :]
    )
    radius_ref = ring_plane_from_sky(dv, du, projection=projection)[0]
    gradient = np.hypot(*np.gradient(radius_ref))
    near = np.zeros(radius_ref.shape, dtype=bool)
    for edge in _nominal_edges_px(ring_system, km_per_pixel):
        near |= np.isfinite(radius_ref) & (np.abs(radius_ref - edge) <= 0.5 * gradient)
    assert near.any()
    return float(np.abs((radius_oops - radius_ref)[near] / gradient[near]).max())


def test_a_scene_without_a_ring_planet_is_refused() -> None:
    """A ring system without a planet lacks a ring plane.  The observation is not built."""
    scene = _ring_scene('mixed_content/saturn_rings_wac.yaml')
    del scene['ring_system']['planet']
    with pytest.raises(SimSceneValidationError, match=r'ring_system\.planet: is required'):
        ObsSim.from_file('sim://no_planet', sim_params=scene)


def test_a_ring_system_that_auto_draws_orthographically_keeps_the_ring_key() -> None:
    """Without a navigable feature the automatic rule draws the rings orthographically.

    The rule picks orthographic only where it differs negligibly from the pinhole
    camera, so the ring plane is registered as it is under perspective.
    """
    scene = _ring_scene('mixed_content/saturn_ring_shadow_wac.yaml', features=[])
    obs = ObsSim.from_file('sim://ring_auto_ortho', sim_params=scene)
    assert obs.oops_ring_key('SATURN') is not None


def test_a_forced_perspective_keeps_the_ring_key_without_a_navigable_feature() -> None:
    """A scene that asks for perspective registers its ring plane whatever the reach."""
    scene = _ring_scene('mixed_content/saturn_ring_shadow_wac.yaml', features=[])
    scene['camera_projection'] = 'perspective'
    obs = ObsSim.from_file('sim://ring_forced_persp', sim_params=scene)
    assert obs.oops_ring_key('SATURN') is not None


def test_a_scene_without_a_ring_system_has_no_ring_key() -> None:
    """A scene of bodies alone has no ring key."""
    obs = ObsSim.from_file('sim://bodies', sim_params=_body_scene())
    assert obs.oops_ring_key('SATURN') is None


def test_a_ring_planet_gives_the_ring_key_of_that_planet_only() -> None:
    """The key is the scene's ring plane for its planet, in any case, and None for another."""
    obs = ObsSim.from_file(
        'sim://ring_planet', sim_params=_ring_scene('mixed_content/saturn_ring_shadow_wac.yaml')
    )
    assert obs.oops_ring_key('saturn') == obs.oops_ring_key('SATURN')
    assert obs.oops_ring_key('SATURN') is not None
    assert obs.oops_ring_key('JUPITER') is None


def test_the_ring_plane_rides_on_the_planets_oops_body() -> None:
    """The ring key belongs to the scene's own planet body, so oops reads its ring body."""
    obs = ObsSim.from_file(
        'sim://ring_body', sim_params=_ring_scene('mixed_content/saturn_ring_shadow_wac.yaml')
    )
    assert obs.oops_ring_key('SATURN') == f'{obs.oops_surface_key("SATURN")}:RING'


def test_the_ring_event_is_the_ring_plane_with_the_ring_systems_own_light() -> None:
    """The ring event pairs the ring plane's key with the registered light of the ring system."""
    obs = ObsSim.from_file(
        'sim://ring_event', sim_params=_ring_scene('mixed_content/saturn_ring_shadow_wac.yaml')
    )
    event = obs.oops_ring_event_key('SATURN')
    assert isinstance(event, tuple)
    assert event[1] == obs.oops_ring_key('SATURN')
    assert event[0].endswith('_RING_LIGHT<')


def test_a_planet_without_a_ring_plane_has_no_ring_event() -> None:
    """A planet the scene's ring system does not circle has no ring event to ask for."""
    obs = ObsSim.from_file(
        'sim://ring_event_none', sim_params=_ring_scene('mixed_content/saturn_ring_shadow_wac.yaml')
    )
    with pytest.raises(KeyError, match='JUPITER'):
        obs.oops_ring_event_key('JUPITER')


def test_oops_ring_radius_matches_the_renderers_edges_on_saturn_ring_shadow_wac() -> None:
    """The oops ring plane puts every ring edge within 0.01 px of the renderer's."""
    scene = _ring_scene('mixed_content/saturn_ring_shadow_wac.yaml')
    obs = ObsSim.from_file('sim://ring_radius', sim_params=scene)
    projection = _renderer_projection(obs, scene)
    assert _worst_edge_error_px(obs, scene, projection) < _EDGE_TOLERANCE_PX


def test_a_ring_system_sits_at_its_range_and_matches_the_renderers_perspective() -> None:
    """A ring system sits at its range, a focal length of the scale's reciprocal, in perspective."""
    scene = _ring_scene('dense_rings/huygens_gap_catalog.yaml', planet='SATURN')
    scene['bodies'] = [
        {
            'name': 'SATURN',
            'center_v': 9743.98,
            'center_u': -57776.427,
            'semi_a_km': 30000.0,
            'semi_b_km': 30000.0,
            'semi_c_km': 30000.0,
            'sub_observer_lat_deg': 18.0,
            'rotation_z': 171.0,
            'range_km': 333000.0,
        }
    ]
    obs = ObsSim.from_file('sim://perspective', sim_params=scene)
    ring_system = scene['ring_system']
    geometry = ring_system['geometry']
    focal = 1.0 / obs.nav_params.rad_per_px()
    center_v, center_u = RingSystemGeometry(**geometry).center_vu(
        (int(scene['size_v']), int(scene['size_u']))
    )
    projection = RingProjection(
        geometry['opening_deg_obs'],
        geometry.get('node_deg', 0.0),
        distance=focal,
        axis_dv=center_v - scene['size_v'] / 2.0,
        axis_du=center_u - scene['size_u'] / 2.0,
    )
    assert 1.0 / float(cast(Any, obs.fov).uv_scale.vals[0]) == pytest.approx(focal)
    assert _worst_edge_error_px(obs, scene, projection) < 1.0e-6


def test_an_off_axis_perspective_planet_and_ring_share_a_center_and_a_pole() -> None:
    """The planet's oops center is the ring center and its oops pole is the ring pole."""
    scene = _ring_scene('dense_rings/huygens_gap_catalog.yaml', planet='SATURN')
    scene['bodies'] = [
        {
            'name': 'SATURN',
            'center_v': 9743.98,
            'center_u': -57776.427,
            'semi_a_km': 30000.0,
            'semi_b_km': 30000.0,
            'semi_c_km': 30000.0,
            'sub_observer_lat_deg': 18.0,
            'rotation_z': 171.0,
            'range_km': 333000.0,
        }
    ]
    obs = ObsSim.from_file('sim://off_axis', sim_params=scene)
    planet_id = obs._oops_names['SATURN'].body
    prefix = planet_id.split('_')[0]
    planet_center = np.asarray(OopsPath.as_path(planet_id).event_at_time(0.0).pos.vals)
    ring_center = np.asarray(OopsPath.as_path(f'{prefix}_RING_CENTER').event_at_time(0.0).pos.vals)
    assert np.linalg.norm(planet_center - ring_center) < 1.0e-6
    assert np.linalg.norm(planet_center) == pytest.approx(333000.0)
    planet_frame = Frame.as_frame(f'{prefix}_FRAME0').transform_at_time(0.0)
    planet_pole = np.asarray(planet_frame.matrix.vals)[2]
    ring_frame = Frame.as_frame(f'{prefix}_RING_FRAME').transform_at_time(0.0)
    ring_pole = np.asarray(ring_frame.matrix.vals)[2]
    assert np.allclose(planet_pole, ring_pole, atol=1.0e-9)


def _off_axis_ring_planet_scene() -> dict[str, Any]:
    """An oblate ring planet at the ring center, 80 px off the optical axis along v and u.

    The focal length is 200 px.  The planet's radii are (40, 80, 80) px and the ring
    opening is 20 degrees.  The planet and the rings are drawn in perspective.
    """
    scene = _ring_scene('mixed_content/saturn_ring_shadow_wac.yaml')
    size = int(scene['size_v'])
    scene['camera_projection'] = 'perspective'
    scene['detector'] = {
        **scene['detector'],
        'sky_pixel_scale_arcsec': math.degrees(1 / 400.0) * 3600.0,
    }
    center = size / 2.0 + 80.0
    km_per_pixel = scene['ring_system']['range_km'] / 200.0
    scene['bodies'] = [
        {
            **scene['bodies'][0],
            'center_v': center,
            'center_u': center,
            'semi_a_km': 40.0 * km_per_pixel,
            'semi_b_km': 80.0 * km_per_pixel,
            'semi_c_km': 80.0 * km_per_pixel,
        }
    ]
    scene['ring_system']['geometry'].update(center_v=center, center_u=center)
    return scene


def _angle_deg(first: NDArrayFloatType, second: NDArrayFloatType) -> float:
    """The angle between two directions, in degrees."""
    cosine = float(first @ second) / float(np.linalg.norm(first) * np.linalg.norm(second))
    return math.degrees(math.acos(min(1.0, max(-1.0, cosine))))


@pytest.mark.parametrize('navigator_name', [None, 'KRONOS'], ids=['named', 'renamed'])
def test_an_off_axis_ring_planet_is_drawn_and_registered_about_the_ring_pole(
    navigator_name: str | None,
) -> None:
    """An off-axis ring planet shares the ring pole in the drawing and in oops.

    The planet sits 80 px off the optical axis along v and along u, at a focal length of
    200 px.  The drawn planet's pole is the drawn ring plane's normal, and the oops planet
    and ring plane have that pole too, each within 0.01 degrees.  A planet given to the
    navigator under another name, with every ring feature withheld, keeps that pole.
    """
    scene = _off_axis_ring_planet_scene()
    if navigator_name is not None:
        scene['bodies'][0]['nav_override'] = {'name': navigator_name}
        for feature in scene['ring_system']['features']:
            feature['navigable'] = False
    typed = parse_scene(scene)
    nav_params = build_nav_params(typed)
    size_v, size_u = int(scene['size_v']), int(scene['size_u'])
    geometry = obs_inst_sim.build_oops_geometry(nav_params, size_v, size_u)
    prefix = geometry.names[navigator_name or 'SATURN'].body.split('_')[0]
    oops_planet = np.asarray(Frame.as_frame(f'{prefix}_FRAME0').transform_at_time(0.0).matrix.vals)[
        2
    ]
    oops_ring = np.asarray(
        Frame.as_frame(f'{prefix}_RING_FRAME').transform_at_time(0.0).matrix.vals
    )[2]
    grid = resolve_render_settings(typed, preview=False).grid
    pointing = Pointing(grid=grid, roll_deg=0.0, shift_v=0.0, shift_u=0.0)
    planet = place_scene_body(typed, 0, grid=grid, preview=False, pointing=pointing).body
    assert planet.view is not None
    rotation = math.radians(float(declared_value(planet, 'rotation_z')))
    latitude = math.radians(float(declared_value(planet, 'sub_observer_lat_deg')))
    first, _, toward = view_axes(planet.view, math.cos(rotation), math.sin(rotation))
    drawn_planet = math.cos(latitude) * np.array(first) + math.sin(latitude) * np.array(toward)
    ring = scene['ring_system']['geometry']
    drawn_ring = np.array(
        ring_camera_axes(
            RingProjection(
                ring['opening_deg_obs'],
                ring['node_deg'],
                distance=1.0 / nav_params.rad_per_px(),
                axis_dv=ring['center_v'] - size_v / 2.0,
                axis_du=ring['center_u'] - size_u / 2.0,
            )
        )[2]
    )
    assert _angle_deg(drawn_planet, drawn_ring) < 0.01
    assert _angle_deg(oops_planet, drawn_planet) < 0.01
    assert _angle_deg(oops_ring, drawn_ring) < 0.01


def test_an_off_axis_ring_planets_limb_in_oops_matches_the_renderers_perspective_limb() -> None:
    """An oblate ring planet 80 px off the axis in both directions has one limb in oops and drawn.

    The oops body takes the same turn as the planet drawn by the renderer.  The two
    silhouettes differ only by the pixels on the limb.
    """
    scene = _off_axis_ring_planet_scene()
    size = int(scene['size_v'])
    obs, truth = ObsSim.from_file_with_truth('sim://off_axis_ring_planet', sim_params=scene)
    bp = Backplane(
        obs, meshgrid=Meshgrid.for_fov(obs.fov, origin=(0.5, 0.5), limit=(size - 0.5,) * 2)
    )
    # oops lists the frame's pixels with u along the first axis.
    hit = bp.where_intercepted(obs.oops_key('SATURN')).vals.reshape(size, size).T
    drawn = truth.body_mask_map['SATURN']
    assert int(np.count_nonzero(hit ^ drawn)) < 0.03 * int(np.count_nonzero(drawn))


def test_a_body_that_is_not_the_ring_planet_sits_at_its_range_along_its_line_of_sight() -> None:
    """A second body's oops position is its range along the line of sight through its pixel."""
    scene = _ring_scene('dense_rings/huygens_gap_catalog.yaml', planet='SATURN')
    planet = {
        'name': 'SATURN',
        'center_v': 9743.98,
        'sub_observer_lat_deg': 18.0,
        'rotation_z': 171.0,
        'center_u': -57776.427,
        'semi_a_km': 30000.0,
        'semi_b_km': 30000.0,
        'semi_c_km': 30000.0,
        'range_km': 333000.0,
    }
    moon = dict(planet, name='MIMAS', center_v=-20000.0, center_u=30000.0, semi_a_km=8.0)
    moon.update(semi_b_km=8.0, semi_c_km=8.0, range_km=200.0)
    scene['bodies'] = [planet, moon]
    obs = ObsSim.from_file('sim://line_of_sight', sim_params=scene)
    body_id = obs._oops_names['MIMAS'].body
    # The path is registered in the camera frame, so its position is not turned.
    position = np.asarray(OopsPath.as_path(body_id).event_at_time(0.0).pos.vals)
    scale = float(cast(Any, obs.fov).uv_scale.vals[0])
    size_v, size_u = obs.data.shape
    assert position[0] / position[2] == pytest.approx((30000.0 - size_u / 2.0) * scale)
    assert position[1] / position[2] == pytest.approx((-20000.0 - size_v / 2.0) * scale)
    assert float(np.linalg.norm(position)) == pytest.approx(200.0)


_REAL_SATURN_ANNULI = {'SATURN': [(74490.0, 91980.0), (91980.0, 117580.0)]}
"""A slice of the configured real Saturn annuli: the C and B rings, in km."""


def _centered_face_on_scene() -> dict[str, Any]:
    """A centered, face-on SATURN system at 1000 km/px with one ringlet at 150 px."""
    scene = _ring_scene('mixed_content/saturn_ring_shadow_wac.yaml')
    scene['camera_projection'] = 'perspective'
    binning = int(scene['detector']['binning'])
    ring_range_km = 1000.0 / resolve_frame_rad_per_px(scene['instrument'], binning)
    scene['ring_system']['range_km'] = ring_range_km
    scene['ring_system']['geometry'].update(center_v=256.0, center_u=256.0, opening_deg_obs=90.0)
    scene['ring_system']['features'] = [
        {
            'name': 'R',
            'kind': 'ringlet',
            'tau': 1.0,
            'width_km': 10.0 * 1000.0,
            'orbit': {
                'a_km': 150.0 * 1000.0,
                'ae_km': 0.0,
                'long_peri_deg': 0.0,
                'rate_peri_deg_per_day': 0.0,
            },
        }
    ]
    scene['bodies'][0].update(
        center_v=256.0,
        center_u=256.0,
        semi_a_km=20.0,
        semi_b_km=20.0,
        semi_c_km=20.0,
        sub_observer_lat_deg=90.0,
        range_km=ring_range_km,
    )
    return scene


class _StarAt:
    """A star record at a pixel, with the conflict flag the check sets."""

    def __init__(self, v: float, u: float) -> None:
        self.v = v
        self.u = u
        self.conflicts = ''


def _conflict_of_star_at_radius_px(obs: ObsSim, radius_px: float) -> tuple[str, float]:
    """The conflict flag of a star ``radius_px`` right of the ring center, and its radius in km."""
    star = _StarAt(256.0, 256.0 + radius_px)
    _check_one_star(
        obs=obs,
        star=cast(Any, star),
        body_list=['SATURN'],
        ring_annuli=_REAL_SATURN_ANNULI,
        rings_can_conflict=True,
        body_conflict_margin=2.0,
        ring_min_opaque_fraction=0.25,
    )
    meshgrid = Meshgrid.for_fov(
        obs.fov, origin=(star.u - 0.5, star.v - 0.5), limit=(star.u + 0.5, star.v + 0.5)
    )
    key = obs.oops_ring_key('SATURN')
    assert key is not None
    return star.conflicts, float(np.mean(Backplane(obs, meshgrid).ring_radius(key).vals))


def test_a_scene_star_inside_the_real_b_ring_interval_is_not_marked_occluded() -> None:
    """A scene star clear of the scene's ringlet is not hidden by the real Saturn's B ring.

    The star's radius backplane reads about 100000 km, inside the configured B ring, but
    the scene's only ringlet is at 150 px, so the configured annuli do not describe it.
    """
    obs = ObsSim.from_file('sim://conflict', sim_params=_centered_face_on_scene())
    conflict, radius_km = _conflict_of_star_at_radius_px(obs, 100.0)
    assert radius_km == pytest.approx(1.0e5, rel=1.0e-3)
    assert conflict == ''


def test_a_scene_keeps_its_ring_key_for_the_ring_consumers() -> None:
    """The simulated frame still registers its ring plane with an empty set of real annuli."""
    obs = ObsSim.from_file('sim://conflict_key', sim_params=_centered_face_on_scene())
    assert obs.oops_ring_key('SATURN') is not None
    assert not obs.ring_occlusion_annuli('SATURN', _REAL_SATURN_ANNULI)


def test_a_real_frame_gives_the_configured_annuli_of_a_planet() -> None:
    """A real frame's occlusion annuli are the configured table's, by upper-cased name."""
    annuli = ObsSnapshotInst.ring_occlusion_annuli(cast(Any, None), 'saturn', _REAL_SATURN_ANNULI)
    assert annuli == _REAL_SATURN_ANNULI['SATURN']
    assert not ObsSnapshotInst.ring_occlusion_annuli(
        cast(Any, None), 'JUPITER', _REAL_SATURN_ANNULI
    )


def test_an_off_center_face_on_ring_stays_within_the_edge_tolerance() -> None:
    """A ring center 5000 px off the frame, face on, has its edges within 0.01 px or is dropped.

    The renderer and oops draw the ring in perspective at the frame's angular scale. The
    ring center's offset from the optical axis tilts the plane's view even when it is
    face on, and the two agree through that tilt.
    """
    scene = _ring_scene('mixed_content/saturn_ring_shadow_wac.yaml')
    scene['camera_projection'] = 'perspective'
    scene['ring_system']['geometry'].update(
        center_v=-5000.0, center_u=256.0, opening_deg_obs=90.0, node_deg=0.0
    )
    scene['ring_system']['features'] = [
        {
            'name': 'R',
            'kind': 'ringlet',
            'tau': 1.0,
            'width_km': _scene_km(scene, 1.0),
            'orbit': {
                'a_km': _scene_km(scene, 5000.0),
                'ae_km': 0.0,
                'long_peri_deg': 0.0,
                'rate_peri_deg_per_day': 0.0,
            },
        }
    ]
    scene['bodies'][0].update(center_v=-5000.0, center_u=256.0, sub_observer_lat_deg=90.0)
    obs = ObsSim.from_file('sim://off_center', sim_params=scene)
    assert obs.oops_ring_key('SATURN') is not None
    assert _worst_edge_error_px(obs, scene, _renderer_projection(obs, scene)) < _EDGE_TOLERANCE_PX


def test_the_ring_planet_and_its_ring_share_a_center_on_saturn_ring_shadow_wac() -> None:
    """The planet stands at the ring system's range, so it shares the ring system's center."""
    scene = _ring_scene('mixed_content/saturn_ring_shadow_wac.yaml')
    obs = ObsSim.from_file('sim://shared_center', sim_params=scene)
    planet_id = obs._oops_names['SATURN'].body
    prefix = planet_id.split('_')[0]
    planet_center = np.asarray(OopsPath.as_path(planet_id).event_at_time(0.0).pos.vals)
    ring_center = np.asarray(OopsPath.as_path(f'{prefix}_RING_CENTER').event_at_time(0.0).pos.vals)
    assert np.linalg.norm(planet_center - ring_center) < 1.0e-6 * np.linalg.norm(ring_center)


def test_a_body_other_than_the_ring_planet_sits_at_its_own_range() -> None:
    """A second body sits at the distance that its scene states as its range."""
    scene = _ring_scene('mixed_content/saturn_ring_shadow_wac.yaml')
    scene['bodies'].append(
        {
            'name': 'MIMAS',
            'center_v': 100.0,
            'center_u': 100.0,
            'semi_a_km': 5.0,
            'semi_b_km': 5.0,
            'semi_c_km': 5.0,
            'range_km': 5.6e6,
        }
    )
    obs = ObsSim.from_file('sim://other_scale', sim_params=scene)
    center = np.asarray(OopsPath.as_path(obs._oops_names['MIMAS'].body).event_at_time(0.0).pos.vals)
    assert float(np.linalg.norm(center)) == pytest.approx(5.6e6)


def _fov_rad_per_px(obs: ObsSim) -> float:
    """The angle one pixel spans in the oops field of view."""
    return float(cast(Any, obs.fov).uv_scale.vals[0])


def test_the_frame_scale_is_the_plate_scale_times_the_binning() -> None:
    """A 2x2 binned NAC frame spans twice the NAC's 1.2376 arcsec per native pixel."""
    scene = _body_scene()
    scene['detector'] = {'binning': 2}
    obs = ObsSim.from_file('sim://binned_scale', sim_params=scene)
    assert _fov_rad_per_px(obs) == pytest.approx(math.radians(2.0 * 1.2376 / 3600.0))


def test_the_detector_plate_scale_sets_the_frame_scale() -> None:
    """A detector plate scale of 3 arcsec replaces the camera's in the oops field of view."""
    scene = _body_scene()
    scene['detector'] = {'sky_pixel_scale_arcsec': 3.0}
    obs = ObsSim.from_file('sim://override_scale', sim_params=scene)
    assert _fov_rad_per_px(obs) == pytest.approx(math.radians(3.0 / 3600.0))


def test_the_star_renderer_and_oops_use_the_same_overridden_scale() -> None:
    """The scale handed to the renderer's sky stars is the oops field of view's scale."""
    scene = _body_scene()
    scene['detector'] = {'binning': 2, 'sky_pixel_scale_arcsec': 3.0}
    typed = parse_scene(scene, source='probe')
    rendered = frame_rad_per_px(typed, scene_readout(typed))
    obs = ObsSim.from_file('sim://shared_scale', sim_params=scene)
    assert rendered == pytest.approx(_fov_rad_per_px(obs), rel=1e-12)
    assert rendered == pytest.approx(math.radians(6.0 / 3600.0), rel=1e-12)


def test_a_ring_system_spans_its_range_times_the_plate_scale() -> None:
    """A ring system at 1.0e7 km on a binned WAC frame has that range times the scale."""
    scene = _ring_scene('mixed_content/saturn_ring_shadow_wac.yaml', range_km=1.0e7)
    scene['bodies'][0]['range_km'] = 1.0e7
    obs = ObsSim.from_file('sim://ring_scale', sim_params=scene)
    rad_per_px = resolve_frame_rad_per_px('coiss_wac', int(scene['detector']['binning']))
    assert obs.nav_params.ring_km_per_pixel() == pytest.approx(1.0e7 * rad_per_px)


def test_the_navigator_view_carries_the_plate_scale_and_the_ranges() -> None:
    """The boundary passes the plate scale and the range, and both sides derive the same km."""
    scene = _body_scene()
    scene['detector'] = {'sky_pixel_scale_arcsec': 3.0}
    scene['bodies'][0]['range_km'] = 2.0e6
    typed = parse_scene(scene, source='probe')
    obs = ObsSim.from_file('sim://boundary_scale', sim_params=scene)
    assert obs.nav_params.sky_pixel_scale_arcsec == 3.0
    assert obs.nav_params.bodies is not None
    assert obs.nav_params.bodies[0].range_km == 2.0e6
    truth_km = body_km_per_pixel(typed, 0, scene_readout(typed))
    assert obs.nav_params.body_km_per_pixel(0) == pytest.approx(truth_km, rel=1e-12)


def test_an_off_axis_ellipsoids_limb_in_oops_matches_the_renderers_perspective_limb() -> None:
    """A radius-40 sphere 80 px off the axis at focal length 200 spans one set of columns.

    The renderer draws it one focal length from the camera along its line of sight.  The
    oops body sits at that distance as well.  The two silhouettes span the same rows and
    columns.  They differ only by the pixels on the limb.
    """
    size = 272
    scene = {
        'size_v': size,
        'size_u': size,
        'instrument': 'coiss_nac',
        'random_seed': 7,
        'detector': {'sky_pixel_scale_arcsec': math.degrees(1.0 / 200.0) * 3600.0},
        'camera_projection': 'perspective',
        'bodies': [
            {
                'name': 'BALL',
                'center_v': size / 2.0,
                'center_u': size / 2.0 + 80.0,
                'semi_a_km': 40.0,
                'semi_b_km': 40.0,
                'semi_c_km': 40.0,
                'range_km': 200.0,
            }
        ],
    }
    obs, truth = ObsSim.from_file_with_truth('sim://off_axis_limb', sim_params=scene)
    bp = Backplane(
        obs, meshgrid=Meshgrid.for_fov(obs.fov, origin=(0.5, 0.5), limit=(size - 0.5,) * 2)
    )
    # oops lists the frame's pixels with u along the first axis.
    hit = bp.where_intercepted(obs.oops_key('BALL')).vals.reshape(size, size).T
    drawn = truth.body_mask_map['BALL']
    assert np.flatnonzero(hit.any(axis=0))[[0, -1]].tolist() == (
        np.flatnonzero(drawn.any(axis=0))[[0, -1]].tolist()
    )
    assert np.flatnonzero(hit.any(axis=1))[[0, -1]].tolist() == (
        np.flatnonzero(drawn.any(axis=1))[[0, -1]].tolist()
    )
    assert int(np.count_nonzero(hit ^ drawn)) < 0.03 * int(np.count_nonzero(drawn))


def test_a_scene_forcing_orthographic_projection_has_no_ring_key() -> None:
    """An oops ring plane would put the drawn edges elsewhere, so a forced view skips it."""
    scene = _ring_scene('mixed_content/saturn_ring_shadow_wac.yaml', features=[])
    scene['camera_projection'] = 'orthographic'
    obs = ObsSim.from_file('sim://ring_orthographic', sim_params=scene)
    assert obs.oops_ring_key('SATURN') is None


_CATALOG_PARITY_TOLERANCE_PX = 0.05
"""How far, in ring-plane pixels, a published edge may lie from the scene's orbit.

The oops ring radius and the renderer's agree to 0.01 px. The published epoch is
written to the microsecond."""


def ring_system_epoch(obs: ObsSim) -> float:
    """The scene's ring epoch, in TDB seconds."""
    return float(obs.nav_params.ring_epoch or 0.0)


def test_a_ring_scene_reports_its_ring_planet_as_the_closest_planet() -> None:
    """A scene whose rings circle a planet reports that planet as the closest."""
    obs = ObsSim.from_file(
        'sim://closest', sim_params=_ring_scene('mixed_content/saturn_ring_shadow_wac.yaml')
    )
    assert obs.closest_planet == 'SATURN'


def test_a_stated_closest_planet_is_reported_upper_cased() -> None:
    """A scene that states its closest planet in lower case reports the SPICE name."""
    scene = _ring_scene('mixed_content/saturn_ring_shadow_wac.yaml')
    scene['closest_planet'] = 'saturn'
    obs = ObsSim.from_file('sim://closest_lower', sim_params=scene)
    assert obs.closest_planet == 'SATURN'


def test_a_scene_without_a_ring_system_reports_no_closest_planet() -> None:
    """A scene of bodies alone leaves out its closest planet and reports None."""
    obs = ObsSim.from_file('sim://no_closest', sim_params=_body_scene())
    assert obs.closest_planet is None


def test_the_production_ring_model_navigates_a_scene_with_a_ring_plane() -> None:
    """A ring plane in oops, a configured catalog, and catalog features give production rings."""
    obs = ObsSim.from_file(
        'sim://production', sim_params=_ring_scene('mixed_content/saturn_ring_shadow_wac.yaml')
    )
    assert obs.has_oops_rings


def _wave_scene() -> dict[str, Any]:
    """The ring shadow scene with an edge wave on its first navigable feature."""
    scene = _ring_scene('mixed_content/saturn_ring_shadow_wac.yaml')
    scene['ring_system'] = {
        **scene['ring_system'],
        'features': [dict(f) for f in scene['ring_system']['features']],
    }
    feature = next(f for f in scene['ring_system']['features'] if f.get('navigable'))
    feature['orbit'] = {
        **feature['orbit'],
        'edge_wave': {
            'amp_km': _scene_km(scene, 1.0),
            'wavelength_km': _scene_km(scene, 6.0),
            'edge_wave_damping_deg': 30.0,
        },
    }
    return scene


def test_a_navigable_edge_wave_gets_the_production_ring_model() -> None:
    """A scene whose navigable feature carries an edge wave is navigated by the ring model."""
    assert ObsSim.from_file('sim://wave', sim_params=_wave_scene()).has_oops_rings


def test_an_edge_wave_feature_is_published_as_its_sharp_edge() -> None:
    """The catalog of a scene with an edge wave equals the catalog of the same scene without."""
    waved = ObsSim.from_file('sim://wave_catalog', sim_params=_wave_scene())
    plain = ObsSim.from_file(
        'sim://plain_catalog', sim_params=_ring_scene('mixed_content/saturn_ring_shadow_wac.yaml')
    )
    configured = waved.config.sky.rings.ring_features
    assert waved.ring_catalog('SATURN', configured) == plain.ring_catalog('SATURN', configured)


def test_the_committed_edge_wave_gap_scene_gets_the_production_ring_model() -> None:
    """The edge_wave_gap scene is navigated by the production ring model."""
    scene = load_sim_scene(_SCENES / 'ring_system/edge_wave_gap.yaml')
    assert ObsSim.from_file('sim://edge_wave_gap', sim_params=scene).has_oops_rings


def test_the_scene_catalog_holds_the_navigable_features_only() -> None:
    """The catalog the model reads lists the navigable rings and leaves out the C ring."""
    obs = ObsSim.from_file(
        'sim://catalog', sim_params=_ring_scene('mixed_content/saturn_ring_shadow_wac.yaml')
    )
    catalog = obs.ring_catalog('saturn', obs.config.sky.rings.ring_features)
    assert catalog is not None
    assert sorted(catalog.features) == ['A_RING', 'B_RING']


def test_a_planet_without_a_scene_ring_plane_has_no_scene_catalog() -> None:
    """The ring catalog is the scene's for its own planet only."""
    obs = ObsSim.from_file(
        'sim://catalog_none', sim_params=_ring_scene('mixed_content/saturn_ring_shadow_wac.yaml')
    )
    assert obs.ring_catalog('JUPITER', obs.config.sky.rings.ring_features) is None


def test_a_ring_with_a_large_eccentricity_gets_an_annulus_of_its_true_extent() -> None:
    """A B ring whose ae is 120 px at a = 136.9 px loads and spans its conic.

    The conic's inner edge reaches a (1 - e) = 16.9 px.  Its outer edge, widened by 38.06 px,
    reaches 174.96 + 120 = 294.96 px.  The published Fourier mean would put the inner radius
    below zero.
    """
    scene = _ring_scene('mixed_content/saturn_ring_shadow_wac.yaml')
    features = [dict(f) for f in scene['ring_system']['features']]
    for feature in features:
        if feature['name'] == 'B_RING':
            feature['orbit'] = {**feature['orbit'], 'ae_km': _scene_km(scene, 120.0)}
    scene['ring_system'] = {**scene['ring_system'], 'features': features}
    obs = ObsSim.from_file('sim://eccentric', sim_params=scene)
    inner_km, outer_km = obs.config.sky.titan.navigation.ring_occlusion_radii_km
    km = obs.nav_params.ring_km_per_pixel()
    assert inner_km == pytest.approx(16.9 * km, rel=1.0e-3)
    assert outer_km == pytest.approx(294.96 * km, rel=1.0e-3)


def test_the_scene_catalog_holds_each_phase_at_the_scenes_time_and_a_zero_rate() -> None:
    """The catalog's pericenter is the scene's at its time since the ring epoch, at a zero rate."""
    scene = _ring_scene('mixed_content/saturn_ring_shadow_wac.yaml')
    scene.update(time=86400.0 * 40.0, ring_epoch=86400.0 * 10.0)
    features = [dict(f) for f in scene['ring_system']['features']]
    for feature in features:
        feature['orbit'] = {**feature['orbit'], 'long_peri_deg': 5.0, 'rate_peri_deg_per_day': 2.0}
    scene['ring_system'] = {**scene['ring_system'], 'features': features}
    obs = ObsSim.from_file('sim://epoch', sim_params=scene)
    catalog = obs.ring_catalog('SATURN', obs.config.sky.rings.ring_features)
    assert catalog is not None
    inner = catalog.features['B_RING'].inner_data
    assert inner is not None
    assert (inner[0].long_peri, inner[0].rate_peri) == (65.0, 0.0)


def test_the_scene_catalog_puts_each_edge_where_the_renderers_orbit_puts_it() -> None:
    """A production edge radius equals the scene's orbit radius to 0.05 px over the frame.

    The scene gives the navigable rings an eccentricity, a radial mode, and a time since
    their epoch. The check reads the transcription of the orbit as well as its radius.  One
    mode turns fast enough that the light time to each pixel moves its phase by 0.1 px.  The
    eccentricity is large enough that the exact conic differs from the first-order ellipse
    by 0.7 px.
    """
    scene = _ring_scene('mixed_content/saturn_ring_shadow_wac.yaml')
    scene.update(time=86400.0 * 40.0, ring_epoch=86400.0 * 10.0)
    features = [dict(f) for f in scene['ring_system']['features']]
    for feature in features:
        if feature.get('navigable'):
            feature['orbit'] = {
                **feature['orbit'],
                'ae_km': _scene_km(scene, 10.0),
                'long_peri_deg': 30.0,
                'rate_peri_deg_per_day': 0.8,
                'modes': [
                    {
                        'm': 3,
                        'amp_km': _scene_km(scene, 0.7),
                        'peri_deg': 20.0,
                        'pattern_speed_deg_per_day': 2.0,
                    },
                    {
                        'm': 60,
                        'amp_km': _scene_km(scene, 12.0),
                        'peri_deg': 20.0,
                        'pattern_speed_deg_per_day': 2000.0,
                    },
                ],
            }
    scene['ring_system'] = {**scene['ring_system'], 'features': features}
    obs = ObsSim.from_file('sim://edge_parity', sim_params=scene)
    key = obs.oops_ring_key('SATURN')
    catalog = obs.ring_catalog('SATURN', obs.config.sky.rings.ring_features)
    assert key is not None
    assert catalog is not None
    epoch = utc_to_et(catalog.epoch)
    km = obs.nav_params.ring_km_per_pixel()
    bp = obs.ext_bp
    radius = bp.ring_radius(key)
    longitude = bp.ring_longitude(key)
    ring_system = obs.nav_params.ring_system
    assert ring_system is not None
    context = RingsRenderContext(
        obs=obs,
        ring_target=key,
        epoch=epoch,
        resolutions=np.ones((1, 1)),
        fade_width_pix=1.0,
        all_edge_radii=(),
        logger=IMAGE_LOGGER,
    )
    worst = 0.0
    for index, scene_feature in enumerate(ring_system.features or ()):
        entry = RingFeature.from_entry(
            scene_feature.name_at(index).upper(),
            catalog.features[scene_feature.name_at(index).upper()],
        )
        layout = ring_feature_layout(scene_feature, scale=1.0, km_per_pixel=km)
        orbit = ring_orbit(scene_feature.orbit, km_per_pixel=km)
        outer = band_outer_orbit(scene_feature, orbit, layout, km_per_pixel=km, prepare=lambda o: o)
        for edge, expected in ((entry.inner_edge, orbit), (entry.outer_edge, outer)):
            assert edge is not None
            assert expected is not None
            shifted = entry._compute_edge_radii(context, edge)
            edge_km = edge.base_orbit.a + radius.vals - shifted.vals
            drawn_km = km * compute_orbit_radii(
                longitude.vals,
                expected,
                epoch=float(ring_system_epoch(obs)),
                time=float(obs.nav_params.time or 0.0),
            )
            valid = ~(np.ma.getmaskarray(radius.mvals) | np.ma.getmaskarray(shifted.mvals))
            worst = max(worst, float(np.abs(edge_km - drawn_km)[valid].max()) / km)
    assert worst < _CATALOG_PARITY_TOLERANCE_PX


def test_replacing_the_data_replaces_data_and_extended_data() -> None:
    """After a replacement, the frame's data is the new array and extdata pads it."""
    obs = ObsSim.from_file(
        '/tmp/obs_sim_body.yaml', sim_params=_body_scene(), extfov_margin_vu=(4, 6)
    )
    new = np.full(obs.data.shape, 3.0)
    obs.replace_data(new)
    margin_v, margin_u = obs.extfov_margin_vu
    assert np.array_equal(obs.data, new)
    assert np.array_equal(
        obs.extdata[margin_v : margin_v + _SIZE, margin_u : margin_u + _SIZE], new
    )
    assert obs.extdata[0, 0] == 0.0


def test_replacing_the_data_refuses_a_different_shape() -> None:
    """A replacement of another shape is refused with a message that gives both shapes."""
    obs = ObsSim.from_file('/tmp/obs_sim_body.yaml', sim_params=_body_scene())
    with pytest.raises(ValueError, match=r'\(10, 10\) differs from the frame shape \(96, 96\)'):
        obs.replace_data(np.zeros((10, 10)))


def _twin_camera_block(*, fit_camera_rotation: bool) -> Any:
    """The packaged Cassini NAC block with its camera-rotation fit set as stated."""
    return dataclasses.replace(
        DEFAULT_CONFIG.camera_block('cassini_iss', 'nac'), fit_camera_rotation=fit_camera_rotation
    )


class _TwinStandIn:
    """A real frame as the twin path reads it: a camera block, a mark, and replaceable data."""

    def __init__(self, *, fit_camera_rotation: bool) -> None:
        self._camera_block = _twin_camera_block(fit_camera_rotation=fit_camera_rotation)
        self.is_sim_twin = False

    @property
    def inst_config(self) -> Any:
        """The camera block the twin carries."""
        return self._camera_block

    def replace_data(self, image: Any) -> None:
        """Accept the drawing."""


def test_a_twin_is_marked_and_given_the_callers_margin(monkeypatch: pytest.MonkeyPatch) -> None:
    """The loaded real frame carries the twin mark, and the caller's margin reaches its load."""
    loads: list[Any] = []
    real = _TwinStandIn(fit_camera_rotation=False)

    def load(real_frame: Any, *, config: Any, extfov_margin_vu: Any = None) -> Any:
        loads.append(extfov_margin_vu)
        return real

    monkeypatch.setattr(obs_inst_sim, 'load_real_frame', load)
    monkeypatch.setattr(obs_inst_sim, 'check_scene_matches_frame', lambda *args: None)
    monkeypatch.setattr(
        obs_inst_sim, 'render_navigated_frame', lambda *args, **kwargs: (np.zeros((16, 16)), {})
    )
    scene = frame_scene(
        instrument='coiss_nac',
        size=16,
        real_frame={'dataset': 'coiss_saturn', 'image': 'N1634226853'},
    )
    obs, _truth = ObsSim.from_file_with_truth(
        '/tmp/twin.yaml', sim_params=scene, extfov_margin_vu=(0, 0)
    )
    assert cast(Any, obs) is real
    assert real.is_sim_twin
    assert loads == [(0, 0)]


def test_a_quarter_turn_about_the_pole_points_semi_axis_b_at_the_observer() -> None:
    """Turned 90 degrees about its pole, a body seen equator-on faces the observer with b."""
    body = parse_body(
        {'semi_a_km': 20.0, 'semi_b_km': 30.0, 'range_km': 1.0, 'sub_observer_lon_deg': 90.0}
    )
    assert np.allclose(_body_axes(body)[1], [0.0, 0.0, -1.0], atol=1.0e-12)


def test_the_axes_of_a_body_turned_about_its_pole_stay_right_handed() -> None:
    """Pole cross semi-axis b is semi-axis c for a body tipped, turned, and rotated."""
    body = parse_body(
        {
            'semi_a_km': 20.0,
            'semi_b_km': 30.0,
            'range_km': 1.0,
            'rotation_z': 25.0,
            'sub_observer_lat_deg': -35.0,
            'sub_observer_lon_deg': 140.0,
        }
    )
    pole, axis_b, axis_c = _body_axes(body)
    assert np.allclose(np.cross(pole, axis_b), axis_c, atol=1.0e-12)


_TWIN_BAND = {'smallest': 1.0, 'largest': 1.2, 'margin': 0.05, 'low': 0.95, 'high': 1.25}


def _load_twin(
    monkeypatch: pytest.MonkeyPatch, *, twin_fit: bool, **scene_keys: Any
) -> _TwinStandIn:
    """Load a twin scene with a fused rotation band, on a real frame fitting ``twin_fit``."""
    real = _TwinStandIn(fit_camera_rotation=twin_fit)
    monkeypatch.setattr(obs_inst_sim, 'load_real_frame', lambda *args, **kwargs: real)
    monkeypatch.setattr(obs_inst_sim, 'check_scene_matches_frame', lambda *args: None)
    monkeypatch.setattr(
        obs_inst_sim, 'render_navigated_frame', lambda *args, **kwargs: (np.zeros((16, 16)), {})
    )
    scene = frame_scene(
        instrument='coiss_nac',
        size=16,
        real_frame={'dataset': 'coiss_saturn', 'image': 'N1634226853'},
        expected={'status': 'success', 'techniques': {'fused': {'rotation_band': _TWIN_BAND}}},
        **scene_keys,
    )
    ObsSim.from_file_with_truth('/tmp/twin_band.yaml', sim_params=scene)
    return real


def test_a_twin_whose_real_camera_leaves_the_fit_off_refuses_a_rotation_band(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The band is checked against the real frame's own camera block, not the sim default."""
    with pytest.raises(SimSceneValidationError, match=r'fit_camera_rotation is off'):
        _load_twin(monkeypatch, twin_fit=False)


def test_a_twin_whose_real_camera_fits_rotation_accepts_a_rotation_band(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real camera that fits the rotation carries the band."""
    assert _load_twin(monkeypatch, twin_fit=True).is_sim_twin


def test_a_scene_setting_turns_the_fit_on_for_a_twin(monkeypatch: pytest.MonkeyPatch) -> None:
    """The scene's own ``fit_camera_rotation`` reaches the twin's camera block."""
    real = _load_twin(monkeypatch, twin_fit=False, fit_camera_rotation=True)
    assert real.inst_config.fit_camera_rotation


def test_an_instrument_config_setting_turns_the_fit_on_for_a_twin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scene's ``instrument_config.fit_camera_rotation`` reaches the twin's camera block."""
    real = _load_twin(monkeypatch, twin_fit=False, instrument_config={'fit_camera_rotation': True})
    assert real.inst_config.fit_camera_rotation


def test_a_configured_radii_override_reaches_every_navigator_reader(
    nav_config_with: NavConfigWith,
) -> None:
    """A named body's radii come from the active configuration, as oops holds them too."""
    config = nav_config_with(
        {'sky': {'bodies': {'shape': {'RHEA': {'radii_km': [90.0, 80.0, 70.0]}}}}}
    )
    scene = _body_scene()
    body = scene['bodies'][0]
    body['name'] = 'RHEA'
    del body['semi_a_km']
    del body['semi_b_km']
    obs = ObsSim.from_file('sim://radii_override', sim_params=scene, config=config)
    view = (obs.nav_params.bodies or ())[0]
    assert (view.semi_a_km, view.semi_b_km, view.semi_c_km) == (70.0, 90.0, 80.0)


_MESH_SIZE = 128
_MESH_CENTER = (60.5, 70.5)
# Semi-axes a, b, and c, in pixels, of a body whose outline changes a good deal with its pose.
_MESH_SEMI_AXES_PX = (26.0, 8.0, 20.0)
# The largest share of the drawn body's pixels on which the predicted and drawn silhouettes
# differ.  The drawn mask keeps every anti-aliased limb pixel, and the predicted one keeps
# only the pixels covered by the limb, so the two always differ by a rim; at the poses below the
# measured shares are 0.084, 0.071, and 0.101.  A navigator that ignores the pose differs
# on 0.42 and 0.94 of the pixels at the second and third pose.
_MESH_MAX_SILHOUETTE_MISMATCH = 0.12


def _mesh_pose_scene(pose: tuple[float, float, float]) -> dict[str, Any]:
    """A smooth mesh body, a triaxial ellipsoid, drawn at ``pose`` without a planted offset."""
    range_km = 1.0e6
    km_per_px = range_km * resolve_frame_rad_per_px('coiss_nac', 1)
    semi_a, semi_b, semi_c = (px * km_per_px for px in _MESH_SEMI_AXES_PX)
    body = {
        'name': 'MESHY',
        'center_v': _MESH_CENTER[0],
        'center_u': _MESH_CENTER[1],
        'semi_a_km': semi_a,
        'semi_b_km': semi_b,
        'semi_c_km': semi_c,
        'range_km': range_km,
        'shape_model': 'polyhedral_mesh',
        'mesh_lumpiness': 0.0,
        'pose_euler_deg': list(pose),
    }
    return frame_scene(size=_MESH_SIZE, exposure_sec=1.0, bodies=[body])


@pytest.mark.parametrize('pose', [(0.0, 0.0, 0.0), (10.0, 35.0, 0.0), (40.0, -20.0, 70.0)], ids=str)
def test_the_navigators_ellipsoid_has_the_drawn_meshs_silhouette(
    pose: tuple[float, float, float],
) -> None:
    """The disc the body model predicts for a smooth mesh body lies where the mesh is drawn."""
    scene = _mesh_pose_scene(pose)
    _image, meta = render_scene(scene)
    drawn = meta['body_mask_map']['MESHY']
    obs = ObsSim.from_file('sim://mesh_pose', sim_params=scene)
    margin_v, margin_u = int(obs.extfov_margin_v), int(obs.extfov_margin_u)
    image_ext = np.zeros(obs.extdata_shape_vu, dtype=np.float64)
    image_ext[margin_v : margin_v + _MESH_SIZE, margin_u : margin_u + _MESH_SIZE] = np.asarray(
        obs.data
    )
    (model,) = NavModelBody.instances_for_obs(obs, config=DEFAULT_CONFIG)
    model.create_model()
    (disc,) = [
        feature
        for feature in model.to_features(bare_nav_context(obs, image_ext))
        if feature.feature_type == NavFeatureType.BODY_DISC
    ]
    assert disc.template_mask is not None
    predicted = np.zeros(obs.extdata_shape_vu, dtype=bool)
    box_v, box_u = disc.geometry.bbox_extfov_vu[:2]
    mask = disc.template_mask
    predicted[box_v : box_v + mask.shape[0], box_u : box_u + mask.shape[1]] = mask
    predicted = predicted[margin_v : margin_v + _MESH_SIZE, margin_u : margin_u + _MESH_SIZE]
    mismatch = int(np.logical_xor(predicted, drawn).sum()) / int(drawn.sum())
    assert mismatch < _MESH_MAX_SILHOUETTE_MISMATCH


_AXES_BODY = {'semi_a_km': 20.0, 'semi_b_km': 30.0, 'range_km': 1.0}
_MESH_AXES_BODY = _AXES_BODY | {'shape_model': 'polyhedral_mesh'}


def test_a_mesh_pose_of_zero_orients_the_ellipsoid_as_an_unposed_body() -> None:
    """A mesh body at pose zero has the axes of an ellipsoid body at no turn."""
    posed = _body_axes(parse_body(_MESH_AXES_BODY | {'pose_euler_deg': [0.0, 0.0, 0.0]}))
    unposed = _body_axes(parse_body(_AXES_BODY))
    for posed_axis, unposed_axis in zip(posed, unposed, strict=True):
        assert posed_axis == pytest.approx(unposed_axis)


def test_a_mesh_body_without_a_pose_has_the_axes_of_an_unposed_body() -> None:
    """A mesh body that leaves its pose out takes the zero-pose axes."""
    posed = _body_axes(parse_body(_MESH_AXES_BODY))
    unposed = _body_axes(parse_body(_AXES_BODY))
    for posed_axis, unposed_axis in zip(posed, unposed, strict=True):
        assert posed_axis == pytest.approx(unposed_axis)


def test_a_pose_in_a_mesh_bodys_override_orients_the_navigators_axes() -> None:
    """The navigator's ellipsoid for a mesh body takes the pose stated in nav_override."""
    scene = _mesh_pose_scene((0.0, 0.0, 0.0))
    scene['bodies'][0]['nav_override'] = {'pose_euler_deg': [10.0, 35.0, 25.0]}
    views = build_nav_params(parse_scene(scene)).bodies
    assert views is not None
    (view,) = views
    expected = _body_axes(parse_body(_MESH_AXES_BODY | {'pose_euler_deg': [10.0, 35.0, 25.0]}))
    for axis, expected_axis in zip(_body_axes(view), expected, strict=True):
        assert axis == pytest.approx(expected_axis)


def test_the_axes_of_a_posed_mesh_body_stay_right_handed() -> None:
    """Pole cross semi-axis b is semi-axis c for a mesh body at a pose."""
    pole, axis_b, axis_c = _body_axes(
        parse_body(_MESH_AXES_BODY | {'pose_euler_deg': [10.0, 35.0, 25.0]})
    )
    assert np.allclose(np.cross(pole, axis_b), axis_c, atol=1.0e-12)
