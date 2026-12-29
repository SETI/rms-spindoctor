"""How a body's measured Minnaert curves are chosen for a frame and read at its phase."""

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import disc_body, frame_scene, typed_scene

from spindoctor.config.sections_models import AlbedoMinnaertBin, AlbedoMinnaertCurve
from spindoctor.sim.render.radiance.compose import place_scene_body
from spindoctor.sim.render.roll import scene_pointing
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.truth_body import BodyPhotometry
from spindoctor.sim.shared.albedo import (
    MethaneBandWarning,
    body_phase_profile,
    minnaert_curve_albedo,
    minnaert_phase_profile,
)


def _curve(bins: list[tuple[float, float, float]], low: float, high: float) -> AlbedoMinnaertCurve:
    """A curve of the given bins (lower edge, upper edge, coefficient) and measured range."""
    return AlbedoMinnaertCurve(
        minnaert_k=1.0,
        bins=tuple(
            AlbedoMinnaertBin(phase_min_deg=lo, phase_max_deg=hi, normal_albedo=value, frames=5)
            for lo, hi, value in bins
        ),
        measured_phase_min_deg=low,
        measured_phase_max_deg=high,
        band='test',
        wavelength_nm=500.0 + low,
        cameras=('coiss_nac',),
        source='test',
        default=low == 0.0,
    )


def test_a_curve_follows_the_phase_profile_outside_its_measured_range() -> None:
    """A curve measured at half of another's level over 45 to 55 deg stays at half beyond it.

    The wide curve rises by 0.005 per degree between its bin centers, so at 80 deg it is 1.35,
    and the narrow curve, scaled to its own value at 55 deg, is 0.675 there.
    """
    wide = _curve(
        [
            (0.0, 20.0, 1.0),
            (20.0, 40.0, 1.1),
            (40.0, 60.0, 1.2),
            (60.0, 80.0, 1.3),
            (80.0, 100.0, 1.4),
        ],
        0.0,
        100.0,
    )
    narrow = _curve([(40.0, 50.0, 0.5875), (50.0, 60.0, 0.6125)], 45.0, 55.0)
    profile = body_phase_profile((wide, narrow), narrow)
    albedo = minnaert_curve_albedo(narrow, float(np.radians(80.0)), profile=profile, name='TEST')
    assert albedo == pytest.approx(0.675, rel=1e-12)


def _placed_photometry(body: str, instrument: str, filter_name: str) -> BodyPhotometry:
    """The resolved photometry of a body drawn at 30 deg phase through a camera's filter."""
    raw = frame_scene(size=64, bodies=[disc_body(32.0, 32.0, 20.0, name=body)])
    raw['instrument'] = instrument
    raw['detector'] = {'filter': filter_name}
    raw['sun'] = {'illumination_angle': 0.0, 'phase_angle': 30.0}
    scene = typed_scene(raw)
    grid = resolve_render_settings(scene, preview=False).grid
    placed = place_scene_body(
        scene, 0, grid=grid, preview=False, pointing=scene_pointing(scene, grid)
    )
    return placed.body.photometry


@pytest.mark.filterwarnings('error::spindoctor.sim.shared.albedo.MethaneBandWarning')
@pytest.mark.parametrize(
    ('filter_name', 'band'),
    [
        ('CL1+CB1', 'Voyager ISS ORANGE, vgiss_1_wac, vgiss_2_nac, vgiss_2_wac'),
        ('CL1+MT1', 'Voyager ISS CH4_JS, vgiss_1_wac, vgiss_2_wac'),
    ],
    ids=['continuum', 'methane'],
)
def test_a_filter_takes_the_nearest_curve_of_its_kind_of_band(filter_name: str, band: str) -> None:
    """Jupiter through CB1 (619.3 nm) and MT1 (619.0 nm) takes ORANGE and CH4_JS, in turn."""
    curve = _placed_photometry('JUPITER', 'coiss_nac', filter_name).curve
    assert curve is not None
    assert curve.band == band


@pytest.mark.parametrize(
    ('body', 'filter_name', 'message'),
    [
        (
            'SATURN',
            'CL1+MT2',
            'SATURN has no measured disc photometry in the methane band at 727.415 nm: the disc '
            'takes the brightness of Cassini ISS CL1+CL2, wide-angle camera, measured at '
            '633.817 nm, outside that band.',
        ),
        (
            'JUPITER',
            'CL1+MT3',
            'JUPITER has no measured disc photometry in the methane band at 889.196 nm: the '
            'disc takes the brightness of Voyager ISS CH4_JS, vgiss_1_wac, vgiss_2_wac, '
            'measured at 619 nm, outside that band.',
        ),
    ],
    ids=['no-methane-curve', 'other-band'],
)
def test_a_methane_band_frame_without_a_curve_of_its_band_warns_once(
    body: str, filter_name: str, message: str
) -> None:
    """Saturn has no methane-band curve, and Jupiter's 619 nm curve is far from 889 nm."""
    with pytest.warns(MethaneBandWarning) as caught:
        _placed_photometry(body, 'coiss_nac', filter_name)
    assert len(caught) == 1
    assert str(caught[0].message) == message


def test_a_curve_outside_the_chain_does_not_add_samples_to_the_overlap_means() -> None:
    """The scale of the middle curve is the ratio of means over the chained curves' samples.

    The far curve was measured at 110 to 112 deg, beyond the chain, but its one bin spans 60
    to 114 deg and is centered at 87 deg, within the middle curve's range.
    """
    wide = _curve([(0.0, 50.0, 1.0), (50.0, 100.0, 2.0)], 0.0, 100.0)
    middle = _curve([(50.0, 75.0, 3.0), (75.0, 100.0, 3.5)], 50.0, 100.0)
    far = _curve([(60.0, 114.0, 9.0)], 110.0, 112.0)
    samples = [50.0, 62.5, 75.0, 87.5, 100.0]
    wide_mean = np.mean([np.interp(g, [25.0, 75.0], [1.0, 2.0]) for g in samples])
    middle_mean = np.mean([np.interp(g, [62.5, 87.5], [3.0, 3.5]) for g in samples])
    profile = minnaert_phase_profile((wide, middle, far))
    expected = 0.5 * (1.75 + wide_mean / middle_mean * 3.0)
    assert profile.at(62.5) == pytest.approx(expected, rel=1e-12)


def test_a_methane_band_frame_without_an_effective_wavelength_warns_for_a_continuum_curve() -> None:
    """A blocked Cassini pair has no wavelength and takes Jupiter's default continuum curve."""
    with pytest.warns(MethaneBandWarning) as caught:
        _placed_photometry('JUPITER', 'coiss_nac', 'P0+MT3')
    assert len(caught) == 1
    assert str(caught[0].message) == (
        "JUPITER has no measured disc photometry in the methane band of the frame's filter: "
        'the disc takes the brightness of Voyager ISS GREEN, vgiss_1_wac, vgiss_2_wac, '
        'measured at 585 nm, outside that band.'
    )
