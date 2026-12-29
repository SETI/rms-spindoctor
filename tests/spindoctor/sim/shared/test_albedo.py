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
    body_phase_shape,
    minnaert_curve_albedo,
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


def test_a_curve_follows_the_phase_shape_outside_its_measured_range() -> None:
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
    shape = body_phase_shape((wide, narrow), narrow)
    albedo = minnaert_curve_albedo(narrow, float(np.radians(80.0)), shape=shape, name='TEST')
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
    ('body', 'filter_name', 'nearest'),
    [
        ('SATURN', 'CL1+MT2', 'Cassini ISS CL1+CL2, wide-angle camera, measured at 633.817'),
        ('JUPITER', 'CL1+MT3', 'Voyager ISS CH4_JS, vgiss_1_wac, vgiss_2_wac, measured at 619'),
    ],
    ids=['no-methane-curve', 'other-band'],
)
def test_a_methane_band_frame_without_a_curve_of_its_band_warns_once(
    body: str, filter_name: str, nearest: str
) -> None:
    """Saturn has no methane-band curve, and Jupiter's 619 nm curve is far from 889 nm."""
    with pytest.warns(MethaneBandWarning) as caught:
        _placed_photometry(body, 'coiss_nac', filter_name)
    assert len(caught) == 1
    assert nearest in str(caught[0].message)
