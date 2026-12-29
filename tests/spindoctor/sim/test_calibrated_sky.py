"""The dark sky of a calibrated frame stays off the missing-data marker.

Every calibrated instrument marks a lost pixel with 0, so a valid pixel must never
read exactly 0.  The calibration inverse adds the instrument's calibrated sky
residual and then moves any pixel that still lands on a numeric marker to the next
float above it.  The sky then looks the way the real products show it: a Voyager
GEOMED sky and a Cassini CALIB sky both scatter around a level near 0, with negatives.
"""

from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import disc_body, frame_scene, settings_for

from spindoctor.sim.instruments.catalog import instrument_entry
from spindoctor.sim.instruments.resolvers import resolve_detector_defaults_native
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.validate import validate_sim_params

_CALIBRATED = ('coiss_calib_nac', 'coiss_calib_wac', 'vgiss_1_nac', 'vgiss_1_wac')
_RENDERS = {'floor': {}, 'instrument_defaults': {'artifacts': {'instrument_defaults': True}}}


def _disc(instrument: str, **extra: Any) -> dict[str, Any]:
    """A 128 x 128 frame whose lit disc leaves about two thirds of it dark sky.

    The disc is Lambert, whose limb is dim, so little of its light spreads into the sky
    the tests read.
    """
    scene = frame_scene(
        instrument=instrument,
        size=128,
        seed=42,
        offset_v=3.0,
        offset_u=-2.0,
        bodies=[
            disc_body(
                64.0,
                64.0,
                43.0,
                name='RHEA',
                photometric_law='lambert',
            )
        ],
        sun={'illumination_angle': 18.0, 'phase_angle': 30.0},
    )
    scene.update(extra)
    return scene


def _sky(instrument: str, render: str) -> np.ndarray:
    """The dark-sky pixels of the disc frame: those at the floor render's minimum."""
    floor, _ = render_scene(_disc(instrument))
    img, _ = render_scene(_disc(instrument, **_RENDERS[render]))
    return np.asarray(img[floor == floor.min()])


@pytest.mark.parametrize('render', sorted(_RENDERS))
@pytest.mark.parametrize('instrument', _CALIBRATED)
def test_no_pixel_of_a_calibrated_frame_reads_zero(instrument: str, render: str) -> None:
    """A calibrated frame without planted loss carries no pixel at the 0 marker."""
    img, _ = render_scene(_disc(instrument, **_RENDERS[render]))
    assert int((img == 0.0).sum()) == 0


def test_reseau_scars_keep_a_zero_level_sky_off_the_marker() -> None:
    """The scars' smoothing keeps a noise-free sky at the 0 DN level off the 0 marker.

    The Voyager 1 wide-angle camera's sky level is 0 DN, so its noise-free sky sits at the
    smallest float above the marker, which a smoothing underflows.
    """
    params = frame_scene(
        instrument='vgiss_1_wac',
        size=128,
        seed=42,
        artifacts={'reseau_scars': {'probability': 1.0}},
    )
    img, _ = render_scene(params)
    assert int((img == 0.0).sum()) == 0


def test_vgiss_sky_goes_below_zero_under_its_noise() -> None:
    """Under instrument_defaults part of a vgiss sky is negative and part positive."""
    negative = float((_sky('vgiss_1_nac', 'instrument_defaults') < 0.0).mean())
    assert 0.0 < negative < 1.0


@pytest.mark.parametrize('instrument', ['coiss_calib_nac', 'coiss_calib_wac'])
def test_cassini_calibrated_floor_sky_sits_near_zero(instrument: str) -> None:
    """A noise-free Cassini CALIB sky sits within the real sky's 1.9e-4 I/F sigma of 0."""
    sky = _sky(instrument, 'floor')
    assert float(np.abs(sky).min()) > 0.0
    assert float(np.abs(sky).max()) < 1.9e-4


@pytest.mark.parametrize('instrument', ['coiss_calib_nac', 'coiss_calib_wac'])
def test_cassini_calibrated_sky_scatters_around_zero(instrument: str) -> None:
    """Under instrument_defaults a Cassini CALIB sky has negative and positive pixels."""
    negative = float((_sky(instrument, 'instrument_defaults') < 0.0).mean())
    assert 0.2 < negative < 0.8


def _cassini_coincidences(instrument: str) -> list[tuple[int, float]]:
    """Gain states and exposures where the dark pedestal puts a DN on exactly 0 I/F.

    Under instrument_defaults the inverse subtracts the dark pedestal
    ``dark_current * exposure / gain`` DN and adds the sky residual, which is
    ``residual * frac * full_well / gain`` DN at the same exposure.  Their
    difference is a whole number of DN, so an integer DN lands on exactly 0 I/F,
    at ``k * gain / abs(dark_current - residual * frac * full_well)`` seconds.
    """
    catalog = resolve_detector_defaults_native(instrument)
    assert catalog.dark_current_e_per_sec is not None
    assert catalog.full_well_e is not None
    assert catalog.gain_e_per_dn_by_state is not None
    per_sec = abs(catalog.dark_current_e_per_sec - 4.0e-5 * 0.5 * catalog.full_well_e)
    return [
        (state, k * gain / per_sec)
        for state, gain in catalog.gain_e_per_dn_by_state.items()
        if catalog.has_bias_for_state(state)
        for k in (1, 2)
    ]


@pytest.mark.parametrize(
    ('instrument', 'gain_state', 'exposure_sec'),
    [
        (instrument, state, exposure)
        for instrument in ('coiss_calib_nac', 'coiss_calib_wac')
        for state, exposure in _cassini_coincidences(instrument)
    ],
)
def test_no_pixel_reads_zero_where_the_lattice_crosses_it(
    instrument: str, gain_state: int, exposure_sec: float
) -> None:
    """At an exposure whose DN lattice crosses 0 I/F, no sky pixel reads exactly 0."""
    params = frame_scene(
        instrument=instrument,
        seed=3,
        exposure_sec=exposure_sec,
        detector={'gain_state': gain_state},
        artifacts={'instrument_defaults': True},
    )
    img, _ = render_scene(params)
    assert int((img == 0.0).sum()) == 0


@pytest.mark.parametrize('sigma_dn', [0.25, 1.0, 3.0])
def test_vgiss_sky_never_reads_zero_at_any_noise_level(sigma_dn: float) -> None:
    """The vidicon's residual is half a DN off the DN grid, so noise never lands on 0."""
    params = frame_scene(
        instrument='vgiss_1_nac', seed=3, noise={'vidicon': {'read_noise_pixel_dn': sigma_dn}}
    )
    img, _ = render_scene(params)
    assert int((img == 0.0).sum()) == 0


def test_raw_frames_carry_no_sky_residual() -> None:
    """A raw-DN frame's dark sky stays at the bias pedestal, in whole DN."""
    sky = _sky('coiss_nac', 'floor')
    assert set(np.unique(sky).tolist()) == {17.0}


@pytest.mark.parametrize('instrument', ['coiss_calib_nac', 'coiss_calib_wac'])
def test_cassini_calibrated_floor_sky_is_the_measured_residual(instrument: str) -> None:
    """A noise-free Cassini CALIB sky reads 4.0e-5 I/F, the real dark-sky median."""
    assert set(np.unique(_sky(instrument, 'floor')).tolist()) == {4.0e-5}


@pytest.mark.parametrize('instrument', ['vgiss_1_nac', 'vgiss_1_wac', 'vgiss_2_nac', 'vgiss_2_wac'])
def test_vgiss_floor_sky_is_the_camera_level(instrument: str) -> None:
    """A noise-free vgiss sky reads the camera's sky level on the frame's own DN scale.

    The calibration subtracts the camera's bias from the raw frame, whose 8-bit
    digitization holds the bias pedestal in whole DN.
    """
    vidicon = instrument_entry(instrument).detector.vidicon
    assert vidicon is not None
    detector = settings_for(_disc(instrument)).detector
    sky = np.unique(_sky(instrument, 'floor'))
    assert sky.tolist() == [pytest.approx(vidicon.calibrated_sky_dn / detector.vidicon_dn_per_if)]


def test_a_scene_sky_level_sets_the_vgiss_floor_sky() -> None:
    """A scene's ``detector.calibrated_sky_dn``, signed, is its sky level in DN."""
    scene = _disc('vgiss_1_nac')
    scene.setdefault('detector', {})['calibrated_sky_dn'] = -0.75
    detector = settings_for(scene).detector
    img, _ = render_scene(scene)
    floor, _ = render_scene(_disc('vgiss_1_nac'))
    sky = np.unique(img[floor == floor.min()])
    assert sky.tolist() == [pytest.approx(-0.75 / detector.vidicon_dn_per_if)]


def test_a_vgiss_frame_with_its_noise_draws_its_own_sky_level() -> None:
    """Two noise seeds of one scene draw two sky levels."""
    levels = {
        settings_for(
            _disc('vgiss_2_wac', noise_seed=seed, **_RENDERS['instrument_defaults'])
        ).detector.calibrated_sky_if
        for seed in (1, 2)
    }
    assert len(levels) == 2


def test_a_dn_sky_level_is_refused_on_a_camera_that_states_it_in_if() -> None:
    """A Cassini CALIB camera states its sky residual in I/F, so a DN level is refused."""
    scene = _disc('coiss_calib_nac')
    scene.setdefault('detector', {})['calibrated_sky_dn'] = 0.5
    with pytest.raises(SimSceneValidationError, match=r'calibrated_sky_dn is refused'):
        validate_sim_params(scene)
