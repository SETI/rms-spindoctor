"""How a body's measured Minnaert curves are chosen for a frame and read at its phase."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import disc_body, frame_scene, lit_body, typed_scene

import spindoctor.sim.render.bodies.photometry as photometry_module
from spindoctor.config.sections_models import AlbedoMinnaertBin, AlbedoMinnaertCurve
from spindoctor.sim.instruments.passbands import (
    effective_wavelength_nm,
    minnaert_curve_wavelength_nm,
)
from spindoctor.sim.render.bodies.photometry import effective_normal_albedo, resolve_body_photometry
from spindoctor.sim.render.radiance.compose import place_scene_body
from spindoctor.sim.render.roll import scene_pointing
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.fields import body_albedo_row
from spindoctor.sim.scene.truth_body import BodyPhotometry
from spindoctor.sim.scene.validate import parse_body
from spindoctor.sim.shared.albedo import (
    MethaneBandWarning,
    MinnaertPhaseWarning,
    body_phase_profile,
    bracketing_minnaert_curves,
    minnaert_curve_albedo,
    minnaert_phase_profile,
    warn_unmatched_methane_band,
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
    albedo = minnaert_curve_albedo(
        ((narrow, 1.0),), float(np.radians(80.0)), profile=profile, name='TEST'
    )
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


def _row_curves(body: str) -> tuple[AlbedoMinnaertCurve, ...]:
    """The measured Minnaert curves of a body's row of the albedo table."""
    row = body_albedo_row(body)
    assert row is not None
    assert row.minnaert_curves is not None
    return row.minnaert_curves


def _row_curve(body: str, wavelength_nm: float) -> AlbedoMinnaertCurve:
    """The curve of a body's row measured at a wavelength."""
    return next(
        curve for curve in _row_curves(body) if minnaert_curve_wavelength_nm(curve) == wavelength_nm
    )


def _bracketing(
    curves: tuple[AlbedoMinnaertCurve, ...], wavelength_nm: float, *, methane_band: bool
) -> tuple[tuple[AlbedoMinnaertCurve, float], ...]:
    """The curves taken by a scene at a wavelength, each placed by its filter and camera."""
    return bracketing_minnaert_curves(
        curves,
        wavelength_nm,
        methane_band=methane_band,
        curve_wavelength_nm=minnaert_curve_wavelength_nm,
        instrument=None,
        filter_name=None,
    )


def test_a_curve_lies_at_its_filters_wavelength_on_its_first_camera() -> None:
    """Saturn's CL1+GRN curve lies at its first camera's wavelength, the wide-angle camera's.

    A wide-angle scene through CL1+GRN takes the curve alone.  If the curve lay at the
    narrow-angle wavelength, 569.2 nm, a wide-angle scene at 568.2 nm would fall between it
    and the CL1+BL1 curve.
    """
    wavelength_nm = effective_wavelength_nm('coiss_wac', 'CL1+GRN')
    assert wavelength_nm is not None
    taken = _bracketing(_row_curves('SATURN'), wavelength_nm, methane_band=False)
    assert [(curve.filter, weight) for curve, weight in taken] == [('CL1+GRN', 1.0)]


@pytest.mark.parametrize('instrument', ['coiss_wac', 'coiss_calib_wac'], ids=['raw', 'calibrated'])
def test_jupiter_through_wide_angle_cl1_grn_takes_the_two_camera_curve_alone(
    instrument: str,
) -> None:
    """Jupiter's CL1+GRN curve lists the wide-angle camera second and lies at 569.2 nm.

    A wide-angle scene, at 568.2 nm, lies below the curve's wavelength.  It takes the
    curve alone, because the curve lists its camera and filter.  A calibrated product's
    camera is the camera that took its frames.
    """
    curves = _placed_photometry('JUPITER', instrument, 'CL1+GRN').curves
    assert curves is not None
    assert [(curve.filter, curve.cameras, weight) for curve, weight in curves] == [
        ('CL1+GRN', ('coiss_nac', 'coiss_wac'), 1.0)
    ]


@pytest.mark.parametrize('filter_name', ['CL1+GRN', 'cl1 + grn'], ids=['cataloged', 'lowercase'])
def test_saturn_through_narrow_angle_cl1_grn_takes_the_two_camera_curve_alone(
    filter_name: str,
) -> None:
    """Saturn's CL1+GRN curve lists the narrow-angle camera second and lies at 568.2 nm.

    A narrow-angle scene, at 569.2 nm, lies above the curve's wavelength.  It takes the
    curve alone, because the curve lists its camera and filter.  The scene's filter is read
    in its cataloged spelling, whatever its case and spacing.
    """
    curves = _placed_photometry('SATURN', 'coiss_nac', filter_name).curves
    assert curves is not None
    assert [(curve.filter, curve.cameras, weight) for curve, weight in curves] == [
        ('CL1+GRN', ('coiss_wac', 'coiss_nac'), 1.0)
    ]


def test_an_omitted_filter_takes_the_clear_curve_of_the_camera_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A narrow-angle scene without a filter takes the CL1+CL2 curve listing that camera.

    The curve lists both cameras and lies at the wide-angle clear wavelength, 633.8 nm.  A
    curve lies beyond it at 750 nm, and the narrow-angle clear wavelength, 651.1 nm, lies
    between the two.  The scene takes the clear curve alone, as a scene through CL1+CL2 does,
    and does not interpolate between the two.
    """
    saturn = _row_curves('SATURN')
    clear = replace(
        next(curve for curve in saturn if curve.filter == 'CL1+CL2'),
        cameras=('coiss_wac', 'coiss_nac'),
    )
    far = replace(
        next(curve for curve in saturn if curve.filter == 'CL1+GRN'),
        filter=None,
        wavelength_nm=750.0,
        default=False,
    )
    row = SimpleNamespace(minnaert_curves=(clear, far))
    monkeypatch.setattr(photometry_module, 'body_albedo_row', lambda _name: row)
    wavelength_nm = effective_wavelength_nm('coiss_nac', None)
    assert wavelength_nm is not None
    body = parse_body({'range_km': 1.0, **disc_body(32.0, 32.0, 20.0, name='SATURN')})
    for filter_name in (None, 'CL1+CL2'):
        photometry = resolve_body_photometry(
            body,
            wavelength_nm=wavelength_nm,
            methane_band=False,
            instrument='coiss_nac',
            filter_name=filter_name,
        )
        assert photometry.curves == ((clear, 1.0),)


#: The weight of Saturn's 568.2 nm curve at 600 nm; its 633.8 nm curve takes the rest.
_SATURN_600_WEIGHT = (633.8181696013191 - 600.0) / (633.8181696013191 - 568.2116991078246)


def test_a_wavelength_between_two_curves_takes_both_weighted_linearly() -> None:
    """At 600 nm Saturn's curves at 568.2 and 633.8 nm weigh 0.515 and 0.485."""
    taken = _bracketing(_row_curves('SATURN'), 600.0, methane_band=False)
    curves = [curve for curve, _ in taken]
    weights = [weight for _, weight in taken]
    assert curves == [
        _row_curve('SATURN', 568.2116991078246),
        _row_curve('SATURN', 633.8181696013191),
    ]
    assert weights == pytest.approx([_SATURN_600_WEIGHT, 1.0 - _SATURN_600_WEIGHT], rel=1e-12)


def test_a_wavelength_between_two_curves_draws_their_weighted_coefficient() -> None:
    """A Saturn at 600 nm and 30 deg takes the weighted sum of the two curves' coefficients."""
    curves = _row_curves('SATURN')
    profile = body_phase_profile(curves, curves[0])
    low, high = _row_curve('SATURN', 568.2116991078246), _row_curve('SATURN', 633.8181696013191)
    expected = sum(
        weight
        * minnaert_curve_albedo(((curve, 1.0),), np.radians(30.0), profile=profile, name='SATURN')
        for curve, weight in ((low, _SATURN_600_WEIGHT), (high, 1.0 - _SATURN_600_WEIGHT))
    )
    body = lit_body(
        disc_body(32.0, 32.0, 20.0, name='SATURN'), phase_angle=30.0, wavelength_nm=600.0
    )
    albedo = effective_normal_albedo(body, phase_angle=np.radians(30.0))
    assert albedo == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    ('wavelength_nm', 'curve_nm'),
    [(400.0, 462.86816334587957), (917.0, 633.8181696013191)],
    ids=['below', 'above'],
)
def test_a_wavelength_beyond_the_outermost_curve_takes_that_curve(
    wavelength_nm: float, curve_nm: float
) -> None:
    """Saturn's continuum curves span 462.9 to 633.8 nm."""
    taken = _bracketing(_row_curves('SATURN'), wavelength_nm, methane_band=False)
    assert taken == ((_row_curve('SATURN', curve_nm), 1.0),)


def test_a_kind_with_one_curve_takes_that_curve() -> None:
    """Jupiter's only methane-band curve, at 619 nm, serves a methane-band filter at 727 nm."""
    taken = _bracketing(_row_curves('JUPITER'), 727.4, methane_band=True)
    assert taken == ((_row_curve('JUPITER', 619.0), 1.0),)


@pytest.mark.filterwarnings('error::spindoctor.sim.shared.albedo.MethaneBandWarning')
def test_a_methane_band_filter_on_its_bands_curve_does_not_warn() -> None:
    """Jupiter through MT1, at 619.0 nm, takes the CH4_JS curve alone."""
    curves = _placed_photometry('JUPITER', 'coiss_nac', 'CL1+MT1').curves
    assert curves == ((_row_curve('JUPITER', 619.0), 1.0),)


def _methane_curve(wavelength_nm: float) -> AlbedoMinnaertCurve:
    """A methane-band curve measured at a wavelength."""
    return replace(
        _curve([(0.0, 20.0, 1.0)], 0.0, 20.0),
        wavelength_nm=wavelength_nm,
        band=f'CH4 {wavelength_nm:g}',
        default=False,
        methane_band=True,
    )


@pytest.mark.filterwarnings('error::spindoctor.sim.shared.albedo.MethaneBandWarning')
def test_a_methane_band_filter_between_two_curves_of_its_band_does_not_warn() -> None:
    """Curves at 885 and 895 nm both lie within 25 nm of a filter at 889 nm."""
    curves = ((_methane_curve(885.0), 0.6), (_methane_curve(895.0), 0.4))
    warn_unmatched_methane_band(
        curves, 889.0, name='TEST', curve_wavelength_nm=minnaert_curve_wavelength_nm
    )


def test_a_methane_band_filter_between_its_band_and_another_warns_once() -> None:
    """Of curves at 719 and 889 nm, only the second lies more than 25 nm from 727 nm."""
    curves = ((_methane_curve(719.0), 162.0 / 170.0), (_methane_curve(889.0), 8.0 / 170.0))
    with pytest.warns(MethaneBandWarning) as caught:
        warn_unmatched_methane_band(
            curves, 727.0, name='TEST', curve_wavelength_nm=minnaert_curve_wavelength_nm
        )
    assert len(caught) == 1
    assert str(caught[0].message) == (
        "TEST's disc in the methane band at 727 nm takes a brightness interpolated between "
        'CH4 719, measured at 719 nm, and CH4 889, measured at 889 nm, and the curve at 889 '
        'nm was measured outside that band.'
    )


@pytest.mark.parametrize(
    ('body', 'instrument', 'filter_name', 'message'),
    [
        (
            'SATURN',
            'coiss_nac',
            'CL1+MT2',
            'SATURN has no measured disc photometry in the methane band at 727.415 nm: the disc '
            'takes the brightness of Cassini ISS CL1+CL2, wide-angle camera, measured at '
            '633.818 nm, outside that band.',
        ),
        (
            'JUPITER',
            'coiss_nac',
            'CL1+MT3',
            'JUPITER has no measured disc photometry in the methane band at 889.196 nm: the '
            'disc takes the brightness of Voyager ISS CH4_JS, vgiss_1_wac, vgiss_2_wac, '
            'measured at 619 nm, outside that band.',
        ),
        (
            'NEPTUNE',
            'vgiss_2_wac',
            'CH4_U',
            "NEPTUNE's disc in the methane band at 540 nm takes a brightness interpolated "
            'between Voyager ISS BLUE, vgiss_2_nac, vgiss_2_wac, measured at 480 nm, and '
            'Voyager ISS GREEN, vgiss_2_nac, vgiss_2_wac, measured at 585 nm, and both were '
            'measured outside that band.',
        ),
    ],
    ids=['no-methane-curve', 'other-band', 'two-continuum-curves'],
)
def test_a_methane_band_frame_without_a_curve_of_its_band_warns_once(
    body: str, instrument: str, filter_name: str, message: str
) -> None:
    """Saturn and Neptune have no methane-band curve, and Jupiter's lies far from 889 nm.

    Saturn's 727 nm filter lies beyond its last continuum curve, and Neptune's 540 nm filter
    lies between two.  Jupiter's only methane-band curve is at 619 nm.
    """
    with pytest.warns(MethaneBandWarning) as caught:
        _placed_photometry(body, instrument, filter_name)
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


def test_a_curve_outside_its_range_and_the_profiles_warns_for_itself_alone() -> None:
    """At 111 deg only the wide curve warns, since 111 deg lies inside the far curve's range.

    The wide curve and its profile both end at 100 deg.  The far curve's range does not
    overlap the wide curve's, so the profile is the wide curve's alone.
    """
    wide = replace(_curve([(0.0, 50.0, 1.0), (50.0, 100.0, 2.0)], 0.0, 100.0), band='wide')
    far = replace(_curve([(108.0, 114.0, 3.0)], 110.0, 112.0), band='far')
    profile = minnaert_phase_profile((wide, far))
    with pytest.warns(MinnaertPhaseWarning) as caught:
        minnaert_curve_albedo(
            ((wide, 0.5), (far, 0.5)), float(np.radians(111.0)), profile=profile, name='TEST'
        )
    assert len(caught) == 1
    assert 'the measured frames of wide cover 0 to 100 degrees' in str(caught[0].message)
