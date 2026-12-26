"""The scene ``detector.filter`` key: one measured throughput sets the signal scale.

A filter combination's catalog throughput is the electrons per second one native
pixel collects at I/F 1.0.  Naming it sets the raw DN of an extended source, the
calibrated product's DN-to-I/F divisor, and the star brightness (relative to the
camera's clear filter) together, so a calibrated product renders the same I/F
through any filter.  A scene without a filter keeps its catalog scale, and a
filter the camera does not catalog is refused at validation and at render.
"""

import sys
import types
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.fictional_camera import (
    FICTIONAL_CAMERA,
    FICTIONAL_CAMERA_NAME,
    catalog_dir_with,
)
from tests.spindoctor.sim.scenes import (
    disc_body,
    frame_scene,
    give_bodies_a_range,
    quiet_noise,
    settings_for,
    star_entry,
    typed_scene,
    zero_bias,
)

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.schema import SchemaError
from spindoctor.sim.instruments import catalog as instrument_catalog
from spindoctor.sim.instruments import sun_distance
from spindoctor.sim.instruments.passbands import PASSBAND_DIR
from spindoctor.sim.instruments.resolvers import (
    FilterCatalogError,
    canonical_filter,
    cataloged_filters,
    default_sun_distance_body,
    default_sun_distance_body_or_none,
    filter_star_flux_scale,
    has_surface_scale,
    resolve_calibration_polarizer_factor,
    resolve_filter_throughput,
    resolve_shutter_offset_sec,
    resolve_sky_pixel_scale_arcsec,
    resolve_star_flux_zero_point,
    resolve_surface_rate,
)
from spindoctor.sim.instruments.sun_distance import SunDistanceTableWarning, table_distance_au
from spindoctor.sim.render.detector.params import calibration_map
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.validate import validate_scene, validate_sim_params
from spindoctor.support.time import utc_to_et

_NAC_CLEAR = resolve_filter_throughput('coiss_nac', 'CL1+CL2')
_NAC_GREEN = resolve_filter_throughput('coiss_nac', 'CL1+GRN')


def _scene(
    instrument: str, *, detector: dict[str, Any] | None = None, **extra: Any
) -> dict[str, Any]:
    """A noise-free 64 x 64 scene on ``instrument``."""
    scene = frame_scene(
        instrument=instrument,
        seed=5,
        exposure_sec=0.01,
        noise=quiet_noise(),
        detector={**zero_bias(), **(detector or {})},
    )
    scene.update(extra)
    give_bodies_a_range(scene)
    return scene


def _body(**overrides: Any) -> dict[str, Any]:
    """A full-phase sphere filling half the frame."""
    body = disc_body(32.0, 32.0, 16.0, name='MIMAS')
    body.update(overrides)
    return body


# ---- The catalog ----


def test_a_filter_is_read_stripped_and_upper_cased() -> None:
    """Spelling is folded to upper case, and a polarizer stays in its place."""
    assert canonical_filter('coiss_nac', ' p120 + grn ') == 'P120+GRN'


# The clear element each polarizer replaces in its wheel.
_POLARIZER_CLEAR = {
    'coiss_nac': {'P0': 'CL1', 'P60': 'CL1', 'P120': 'CL1', 'IRP0': 'CL1'},
    'coiss_wac': {'IRP0': 'CL2', 'IRP90': 'CL2'},
}


def _column(table: str, name: str) -> np.ndarray:
    """One column of a committed passband table."""
    lines = (PASSBAND_DIR / f'{table}.csv').read_text().splitlines()
    index = lines[0].split(',').index(name)
    return np.array([float(line.split(',')[index]) for line in lines[1:]])


def _sunlight(instrument: str, filter_name: str) -> float:
    """The solar-weighted sum of a combination's passband column."""
    solar = _column('solar_flux', 'photons_per_cm2_s_angstrom')
    return float(np.sum(_column(instrument, filter_name) * solar))


@pytest.mark.parametrize('instrument', sorted(_POLARIZER_CLEAR))
def test_a_polarizer_passes_its_unpolarized_share_of_the_clear_combination(
    instrument: str,
) -> None:
    """Each polarizer entry is its clear combination's entry times the passband ratio.

    The passband column of a polarizer combination is the mean of CISSCAL's parallel and
    perpendicular tables, so the ratio is the polarizer's transmission for unpolarized
    sunlight.  The entries are rounded to three significant figures.
    """
    polarizers = _POLARIZER_CLEAR[instrument]
    mismatched = []
    for combination in cataloged_filters(instrument):
        elements = combination.split('+')
        if not any(element in polarizers for element in elements):
            continue
        clear = '+'.join(polarizers.get(element, element) for element in elements)
        expected = resolve_filter_throughput(instrument, clear) * (
            _sunlight(instrument, combination) / _sunlight(instrument, clear)
        )
        if resolve_filter_throughput(instrument, combination) != pytest.approx(expected, rel=0.005):
            mismatched.append(combination)
    assert mismatched == []


def test_a_calibrated_camera_shares_its_raw_camera_table() -> None:
    """The CALIB product's throughput is the raw camera's."""
    assert resolve_filter_throughput('coiss_calib_nac', 'CL1+GRN') == _NAC_GREEN


@pytest.mark.parametrize(
    ('instrument', 'filter_name', 'message'),
    [
        ('coiss_nac', 'CL1+XYZ', r"filter 'CL1\+XYZ' is not cataloged.*CL1\+CL2"),
        ('gossi', 'IR-1234', r"filter 'IR-1234' is not cataloged.*CLEAR"),
    ],
    ids=['coiss', 'gossi'],
)
def test_an_uncataloged_filter_is_refused_with_the_available_ones(
    instrument: str, filter_name: str, message: str
) -> None:
    """A combination outside the table names the table's combinations."""
    with pytest.raises(FilterCatalogError, match=message):
        resolve_filter_throughput(instrument, filter_name)


def test_a_camera_without_a_table_refuses_every_filter() -> None:
    """LORRI has no filter wheel, so it has no table."""
    with pytest.raises(FilterCatalogError, match=r"'nhlorri' has no filter table"):
        resolve_filter_throughput('nhlorri', 'CLEAR')


@pytest.mark.parametrize(
    ('instrument', 'filter_name', 'scale'),
    [
        ('coiss_nac', None, 1.0),
        ('coiss_nac', 'CL1+CL2', 1.0),
        ('coiss_nac', 'CL1+GRN', _NAC_GREEN / _NAC_CLEAR),
        ('coiss_wac', 'CL1+RED', 5.76e6 / 1.35e7),
        ('vgiss_2_nac', 'BLUE', 273.0 / 659.0),
        ('gossi', 'GREEN', 1.92e6 / 1.21e7),
    ],
    ids=['unnamed', 'clear', 'green', 'wac-red', 'vidicon-blue', 'gossi-green'],
)
def test_the_star_scale_is_the_throughput_over_the_clear_throughput(
    instrument: str, filter_name: str | None, scale: float
) -> None:
    """The star zero point refers to the clear filter."""
    assert filter_star_flux_scale(instrument, filter_name) == pytest.approx(scale)


# The Galileo SSI table holds in sunlight at 5.2 AU (Klaasen 1993, Table 3-8).
_GOSSI_TABLE_AU = 5.2


def test_the_galileo_table_and_star_zero_point_agree_within_the_band() -> None:
    """The CLEAR rate at 5.2 AU and the star zero point give the same surface to the band."""
    zero_point, _ = resolve_star_flux_zero_point('gossi')
    ratio = sun_distance.surface_star_ratio(
        throughput_e_per_s_per_if=resolve_filter_throughput('gossi', 'CLEAR'),
        reference_sun_distance_au=_GOSSI_TABLE_AU,
        zero_point_e_per_s=zero_point,
        pixel_scale_arcsec=resolve_sky_pixel_scale_arcsec('gossi'),
    )
    assert abs(ratio - 1.0) <= sun_distance.RATIO_BAND


# ---- The detector parameters ----


def test_an_unnamed_filter_takes_the_clear_surface_rate_of_the_catalog() -> None:
    """A scene without a filter collects the clear combination's rate over one second."""
    dp = settings_for(_scene('coiss_nac')).detector
    mean = table_distance_au('SATURN').distance_au
    assert dp.exposure_ref_sec == 1.0
    assert dp.signal_full_scale_e == pytest.approx(
        resolve_surface_rate('coiss_nac', None, sun_distance_au=mean)
    )


@pytest.mark.parametrize(
    ('instrument', 'filter_name', 'binning'),
    [
        ('coiss_calib_nac', 'CL1+GRN', 1),
        ('coiss_calib_nac', 'CL1+GRN', 2),
        ('coiss_calib_wac', 'CL1+VIO', 1),
    ],
    ids=['nac', 'nac-sum2', 'wac'],
)
def test_a_filter_sets_the_calibrated_divisor_from_its_throughput(
    instrument: str, filter_name: str, binning: int
) -> None:
    """DN per I/F is throughput / gain x open-shutter time x the binned pixel count."""
    dp = settings_for(
        _scene(instrument, detector={'filter': filter_name, 'binning': binning})
    ).detector
    cal = calibration_map(dp, size_u=64)
    assert cal is not None
    throughput = resolve_surface_rate(
        instrument, filter_name, sun_distance_au=table_distance_au('SATURN').distance_au
    )
    offset = resolve_shutter_offset_sec(instrument, size_u=64, binning=binning)
    assert offset is not None
    expected = throughput / dp.gain_e_per_dn * (0.01 - offset) * binning**2
    assert cal.dn_per_if == pytest.approx(expected)


def test_a_polarizer_frame_calibrates_to_the_polarizer_share_of_the_clear_if() -> None:
    """CISSCAL divides P60+GRN by CL1+GRN's efficiency, so the I/F is 0.32 of the surface's."""
    clear, _ = render_scene(
        _scene('coiss_calib_nac', detector={'filter': 'CL1+GRN'}, bodies=[_body()])
    )
    polarized, _ = render_scene(
        _scene('coiss_calib_nac', detector={'filter': 'P60+GRN'}, bodies=[_body()])
    )
    share = resolve_filter_throughput('coiss_nac', 'P60+GRN') / _NAC_GREEN
    assert float(polarized.sum()) / float(clear.sum()) == pytest.approx(share, rel=0.01)


def test_a_raw_polarizer_frame_holds_the_polarizer_throughput() -> None:
    """The calibration factor leaves the electrons alone: raw DN follow the polarizer entry."""
    clear, _ = render_scene(_scene('coiss_nac', detector={'filter': 'CL1+GRN'}, bodies=[_body()]))
    polarized, _ = render_scene(
        _scene('coiss_nac', detector={'filter': 'P60+GRN'}, bodies=[_body()])
    )
    share = resolve_filter_throughput('coiss_nac', 'P60+GRN') / _NAC_GREEN
    assert float(polarized.sum()) / float(clear.sum()) == pytest.approx(share, rel=0.01)


@pytest.mark.parametrize(
    'filter_name', [None, 'CL1+GRN', 'cl1 + cl2'], ids=['none', 'grn', 'clear']
)
def test_a_calibrated_frame_without_a_polarizer_keeps_its_own_divisor(
    filter_name: str | None,
) -> None:
    """Without a polarizer the calibration factor is 1: the divisor is the combination's own."""
    assert resolve_calibration_polarizer_factor('coiss_calib_nac', filter_name) == 1.0


def test_the_calibration_factor_is_the_polarizer_over_its_clear_throughput() -> None:
    """P60+GRN reads its own entry over CL1+GRN's, for either spelling of the camera."""
    expected = resolve_filter_throughput('coiss_nac', 'P60+GRN') / _NAC_GREEN
    for instrument in ('coiss_nac', 'coiss_calib_nac'):
        assert resolve_calibration_polarizer_factor(instrument, 'P60+GRN') == pytest.approx(
            expected
        )


# ---- Validation ----


@pytest.mark.parametrize(
    ('instrument', 'detector', 'message'),
    [
        ('coiss_nac', {'filter': 'CL1+XYZ'}, r"detector\.filter: filter 'CL1\+XYZ' is not"),
        (
            'nhlorri',
            {'filter': 'CLEAR'},
            r"detector\.filter: sim instrument 'nhlorri' has no",
        ),
        ('coiss_nac', {'filter': 3}, r'detector\.filter: expected a string'),
        (
            'coiss_nac',
            {'filter': 'CL1+CL2', 'exposure_ref_sec': 2.0},
            r'detector\.filter: filter and exposure_ref_sec both set',
        ),
        (
            'coiss_nac',
            {'filter': 'CL1+CL2', 'detector_model': 'vidicon'},
            r'detector\.filter: filter sets the CCD signal scale',
        ),
    ],
    ids=['uncataloged', 'no-table', 'not-a-string', 'with-exposure-ref', 'with-vidicon'],
)
def test_the_validator_refuses_a_bad_filter(
    instrument: str, detector: dict[str, Any], message: str
) -> None:
    """Each bad filter fails validation with a message naming the problem."""
    with pytest.raises(SimSceneValidationError, match=message):
        validate_sim_params(_scene(instrument, detector=detector))


@pytest.mark.parametrize(
    ('instrument', 'filter_name'),
    [('coiss_calib_wac', 'cl1+irp0'), ('gossi', 'ir-7560')],
    ids=['coiss', 'gossi'],
)
def test_the_validator_accepts_a_cataloged_filter(instrument: str, filter_name: str) -> None:
    """A cataloged combination, in any spelling the catalog folds, validates."""
    validate_sim_params(_scene(instrument, detector={'filter': filter_name}))


# ---- The render ----


# Per camera, a body exposure that keeps the clear-filter body unsaturated, and a star
# magnitude and exposure that give the star enough DN to hold the ratio to 1%.
_FILTER_RENDER_CASES = pytest.mark.parametrize(
    ('instrument', 'filter_name', 'body_exposure', 'star_vmag', 'star_exposure'),
    [
        ('coiss_nac', 'CL1+GRN', 0.01, 7.2, 0.1),
        ('coiss_nac', 'P60+GRN', 0.01, 7.2, 1.0),
        ('coiss_wac', 'CL1+RED', 0.003, 7.2, 1.0),
        ('gossi', 'GREEN', 0.006, 5.0, 0.06),
    ],
    ids=['nac', 'nac-polarizer', 'wac', 'gossi'],
)


def _clear(instrument: str) -> str:
    """The camera's clear combination."""
    filters = instrument_catalog.instrument_entry(instrument).filters
    assert filters is not None
    return filters.clear


def _throughput_ratio(instrument: str, filter_name: str) -> float:
    """The filter's throughput over the camera's clear throughput."""
    return resolve_filter_throughput(instrument, filter_name) / resolve_filter_throughput(
        instrument, _clear(instrument)
    )


def _saturation_dn(instrument: str) -> float:
    """The DN at which the camera's frame saturates."""
    return settings_for(_scene(instrument)).detector.saturation_dn


@_FILTER_RENDER_CASES
def test_raw_dn_scale_with_the_filter_throughput(
    instrument: str, filter_name: str, body_exposure: float, star_vmag: float, star_exposure: float
) -> None:
    """An unsaturated body's total raw DN scales by the throughput ratio."""
    exposure = body_exposure
    clear, _ = render_scene(
        _scene(
            instrument,
            detector={'filter': _clear(instrument)},
            bodies=[_body()],
            exposure_sec=exposure,
        )
    )
    filtered, _ = render_scene(
        _scene(
            instrument, detector={'filter': filter_name}, bodies=[_body()], exposure_sec=exposure
        )
    )
    assert float(clear.max()) < _saturation_dn(instrument)
    ratio = float(filtered.sum()) / float(clear.sum())
    assert ratio == pytest.approx(_throughput_ratio(instrument, filter_name), rel=0.01)


def test_a_calibrated_product_renders_the_same_if_through_any_filter() -> None:
    """The divisor follows the throughput, so I/F agrees to the quantization step."""
    clear, _ = render_scene(
        _scene('coiss_calib_nac', detector={'filter': 'CL1+CL2'}, bodies=[_body()])
    )
    green, _ = render_scene(
        _scene('coiss_calib_nac', detector={'filter': 'CL1+GRN'}, bodies=[_body()])
    )
    # One green-filter DN in I/F bounds the two products' rounding.
    step_if = 30.0 / (_NAC_GREEN * 0.01)
    assert float(np.max(np.abs(green - clear))) <= step_if


@_FILTER_RENDER_CASES
def test_a_star_dims_by_the_throughput_ratio(
    instrument: str, filter_name: str, body_exposure: float, star_vmag: float, star_exposure: float
) -> None:
    """A star's total DN through a filter is the clear total times the throughput ratio."""
    stars = [star_entry(32.0, 32.0, star_vmag)]
    exposure = star_exposure
    clear, _ = render_scene(
        _scene(
            instrument, detector={'filter': _clear(instrument)}, stars=stars, exposure_sec=exposure
        )
    )
    filtered, _ = render_scene(
        _scene(instrument, detector={'filter': filter_name}, stars=stars, exposure_sec=exposure)
    )
    assert float(clear.max()) < _saturation_dn(instrument)
    ratio = float(filtered.sum()) / float(clear.sum())
    assert ratio == pytest.approx(_throughput_ratio(instrument, filter_name), rel=0.01)


@pytest.mark.parametrize(
    ('instrument', 'star_vmag', 'exposure'),
    [('coiss_nac', 4.0, 0.1), ('gossi', 5.0, 0.06)],
    ids=['coiss', 'gossi'],
)
def test_a_clear_filter_star_matches_an_unnamed_filter_star(
    instrument: str, star_vmag: float, exposure: float
) -> None:
    """The zero point refers to the clear filter, so naming it leaves stars unchanged."""
    stars = [star_entry(32.0, 32.0, star_vmag)]
    unnamed, _ = render_scene(_scene(instrument, stars=stars, exposure_sec=exposure))
    clear, _ = render_scene(
        _scene(
            instrument, detector={'filter': _clear(instrument)}, stars=stars, exposure_sec=exposure
        )
    )
    assert np.array_equal(unnamed, clear)


# ---- The Sun distance ----

# The fictional camera's table is at 9 AU: its clear combination collects 2.0e4 e-/s per
# unit I/F there, and its primary target is Saturn.
_REFERENCE_AU = 9.0
_SUN_CAMERA = FICTIONAL_CAMERA.replace(
    '    signal_full_scale_e: 5000.0\n    exposure_ref_sec: 1.0\n', ''
).replace(
    '    clear: CLEAR\n',
    f'    clear: CLEAR\n    reference_sun_distance_au: {_REFERENCE_AU}\n'
    '    default_sun_distance_body: SATURN\n',
)


def test_a_cover_factor_needs_a_reference_sun_distance(tmp_path: Path) -> None:
    """A filter table without a reference Sun distance refuses a cover factor."""
    text = FICTIONAL_CAMERA.replace(
        '    clear: CLEAR\n', '    clear: CLEAR\n    optics_cover_factor: {CLEAR: 0.4, RED: 0.4}\n'
    )
    assert text != FICTIONAL_CAMERA
    with pytest.raises(SchemaError, match='optics_cover_factor needs a reference Sun distance'):
        instrument_catalog.load_instrument_catalog(
            config_dir=catalog_dir_with(tmp_path, {'fictional_cam.yaml': text})
        )


@pytest.fixture
def plain_camera(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A catalog whose fictional camera has a filter table without a reference Sun distance."""
    directory = catalog_dir_with(tmp_path, {'fictional_cam.yaml': FICTIONAL_CAMERA})
    monkeypatch.setattr(instrument_catalog, 'INSTRUMENT_CONFIG_DIR', directory)


@pytest.fixture
def sun_camera(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A catalog whose fictional camera states a reference Sun distance."""
    directory = catalog_dir_with(tmp_path, {'fictional_cam.yaml': _SUN_CAMERA})
    monkeypatch.setattr(instrument_catalog, 'INSTRUMENT_CONFIG_DIR', directory)


def _sun_scene(sun: dict[str, Any] | None = None, **extra: Any) -> dict[str, Any]:
    """A noise-free scene on the fictional camera that states ``sun``."""
    scene = _scene(FICTIONAL_CAMERA_NAME, exposure_sec=0.1, **extra)
    if sun is not None:
        scene['sun'] = sun
    return scene


@pytest.mark.usefixtures('sun_camera')
def test_the_surface_rate_follows_the_inverse_square_of_the_sun_distance() -> None:
    """A surface at twice the reference distance collects a quarter of the table rate."""
    rate = resolve_surface_rate(FICTIONAL_CAMERA_NAME, 'RED', sun_distance_au=2 * _REFERENCE_AU)
    assert rate == pytest.approx(5.0e3 / 4.0)


@pytest.mark.usefixtures('sun_camera')
def test_an_unnamed_filter_takes_the_clear_combination_surface_rate() -> None:
    """The camera's clear combination is the surface scale when a scene sets no filter."""
    rate = resolve_surface_rate(FICTIONAL_CAMERA_NAME, None, sun_distance_au=_REFERENCE_AU)
    assert rate == pytest.approx(2.0e4)


@pytest.mark.usefixtures('plain_camera')
def test_a_camera_without_a_reference_distance_refuses_a_surface_rate() -> None:
    """A filter table without a reference Sun distance cannot give a surface rate."""
    with pytest.raises(ValueError, match="'fictional_cam' does not state a Sun distance"):
        resolve_surface_rate(FICTIONAL_CAMERA_NAME, None, sun_distance_au=9.0)


@pytest.mark.usefixtures('sun_camera')
def test_doubling_the_sun_distance_quarters_the_surface_and_keeps_the_stars() -> None:
    """The Sun distance scales a body's electrons by its inverse square and leaves a star alone."""
    body = [_body()]
    stars = [star_entry(32.0, 32.0, 4.0)]
    near, _ = render_scene(_sun_scene({'distance_au': 9.0}, bodies=body))
    far, _ = render_scene(_sun_scene({'distance_au': 18.0}, bodies=body))
    star_near, _ = render_scene(_sun_scene({'distance_au': 9.0}, stars=stars))
    star_far, _ = render_scene(_sun_scene({'distance_au': 18.0}, stars=stars))
    assert float(near.sum()) / float(far.sum()) == pytest.approx(4.0, rel=0.01)
    assert np.array_equal(star_near, star_far)


@pytest.mark.usefixtures('sun_camera')
def test_a_scene_without_a_filter_renders_the_clear_combination() -> None:
    """The unnamed filter and the clear combination give the same surface frame."""
    unnamed, _ = render_scene(_sun_scene({'distance_au': 9.0}, bodies=[_body()]))
    clear, _ = render_scene(
        _sun_scene({'distance_au': 9.0}, bodies=[_body()], detector={'filter': 'CLEAR'})
    )
    assert np.array_equal(unnamed, clear)


@pytest.mark.usefixtures('sun_camera')
def test_a_scene_without_a_distance_takes_the_default_body_mean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no time stated, the surface scale takes the table's mean for the default body."""
    monkeypatch.setattr(sun_distance, '_spice_distance_au', lambda body, time_tdb: 1.0e6)
    mean = table_distance_au('SATURN').distance_au
    scene = _sun_scene()
    expected = resolve_surface_rate(FICTIONAL_CAMERA_NAME, None, sun_distance_au=mean)
    assert settings_for(scene).detector.signal_full_scale_e == pytest.approx(expected)


@pytest.mark.usefixtures('sun_camera')
def test_a_render_follows_the_spice_distance_that_becomes_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timed scene rendered before SPICE has the body is re-rendered once SPICE has it."""
    scene = _sun_scene(time='2008-01-01T00:00:00', bodies=[_body()])
    monkeypatch.setattr(sun_distance, '_spice_distance_au', lambda body, time_tdb: None)
    with pytest.warns(SunDistanceTableWarning):
        before, _ = render_scene(scene)
    monkeypatch.setattr(sun_distance, '_spice_distance_au', lambda body, time_tdb: 18.0)
    after, _ = render_scene(scene)
    assert not np.array_equal(before, after)


@pytest.mark.usefixtures('sun_camera')
def test_validation_leaves_the_warning_filters_alone(
    monkeypatch: pytest.MonkeyPatch, recwarn: pytest.WarningsRecorder
) -> None:
    """Validating a timed scene without SPICE neither warns nor edits the warning filters."""
    monkeypatch.setattr(sun_distance, '_spice_distance_au', lambda body, time_tdb: None)
    before = list(warnings.filters)
    validate_sim_params(_sun_scene(time='2008-01-01T00:00:00'))
    assert warnings.filters == before
    assert not [w for w in recwarn if w.category is SunDistanceTableWarning]


def test_every_configured_moon_of_a_table_planet_resolves() -> None:
    """Each moon in the satellite config of a planet with a row takes the planet's row."""
    rows = {'SATURN', 'JUPITER', 'URANUS', 'NEPTUNE', 'PLUTO'}
    for planet, moons in DEFAULT_CONFIG.sky.satellites.items():
        if planet in rows:
            for moon in moons:
                assert table_distance_au(moon) == table_distance_au(planet)


@pytest.mark.usefixtures('sun_camera')
def test_a_moon_takes_its_planets_distance() -> None:
    """Titan lacks a row of its own and takes Saturn's."""
    assert table_distance_au('titan') == table_distance_au('SATURN')


def test_a_body_without_a_row_is_refused_with_the_bodies_of_the_table() -> None:
    """A body the table lacks is refused with the bodies the table has."""
    with pytest.raises(ValueError, match=r"lacks a row for 'VULCAN'.*SATURN"):
        table_distance_au('VULCAN')


@pytest.mark.usefixtures('sun_camera')
def test_a_stated_time_without_spice_warns_and_takes_the_table_mean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The table's mean stands in for SPICE, and the warning reports it."""
    monkeypatch.setattr(sun_distance, '_spice_distance_au', lambda body, time_tdb: None)
    scene = _sun_scene(time='2008-01-01T00:00:00')
    with pytest.warns(SunDistanceTableWarning, match='table mean of 9.5'):
        settings_for(scene)


@pytest.mark.usefixtures('sun_camera')
def test_a_stated_time_uses_the_spice_distance_without_a_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A distance from SPICE at the scene's time replaces the table's mean."""
    monkeypatch.setattr(sun_distance, '_spice_distance_au', lambda body, time_tdb: 18.0)
    scene = _sun_scene(time='2008-01-01T00:00:00')
    expected = resolve_surface_rate(FICTIONAL_CAMERA_NAME, None, sun_distance_au=18.0)
    assert settings_for(scene).detector.signal_full_scale_e == pytest.approx(expected)


@pytest.mark.usefixtures('sun_camera')
def test_an_unresolvable_distance_body_is_refused_at_its_key() -> None:
    """A body that has no table row and no SPICE distance fails validation at the key."""
    with pytest.raises(
        SimSceneValidationError, match=r"sun.distance_body.*lacks a row for 'VULCAN'"
    ) as caught:
        validate_sim_params(_sun_scene({'distance_body': 'VULCAN'}))
    assert caught.value.issues[0].path == 'sun.distance_body'


@pytest.mark.usefixtures('sun_camera')
def test_an_empty_distance_body_is_refused() -> None:
    """An empty body name does not fall back to the camera's default body."""
    with pytest.raises(SimSceneValidationError, match=r'sun.distance_body.*empty'):
        validate_sim_params(_sun_scene({'distance_body': ''}))


@pytest.mark.parametrize('key', ['exposure_ref_sec', 'signal_full_scale_e'])
def test_a_readout_mode_cannot_state_a_surface_scale_key(tmp_path: Path, key: str) -> None:
    """A Sun-scaled camera refuses a readout mode that restates a surface-scale key."""
    text = _SUN_CAMERA.replace(
        '    2: {read_noise_e: 4.0}\n', f'    2: {{read_noise_e: 4.0, {key}: 2.0}}\n'
    )
    assert text != _SUN_CAMERA
    with pytest.raises(SchemaError, match=rf'readout_modes.*{key}'):
        instrument_catalog.load_instrument_catalog(
            config_dir=catalog_dir_with(tmp_path, {'fictional_cam.yaml': text})
        )


@pytest.fixture
def misspelled_default_camera(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A catalog whose fictional camera's default Sun-distance body lacks a table row."""
    text = _SUN_CAMERA.replace(
        'default_sun_distance_body: SATURN', 'default_sun_distance_body: SATRN'
    )
    directory = catalog_dir_with(tmp_path, {'fictional_cam.yaml': text})
    monkeypatch.setattr(instrument_catalog, 'INSTRUMENT_CONFIG_DIR', directory)


@pytest.mark.usefixtures('misspelled_default_camera')
def test_a_default_distance_body_without_a_row_is_refused_at_validation() -> None:
    """A scene without a body fails validation when the camera's default lacks a row."""
    with pytest.raises(
        SimSceneValidationError, match=r"sun.distance_body.*lacks a row for 'SATRN'"
    ):
        validate_sim_params(_sun_scene())


def test_every_body_in_the_albedo_table_has_a_distance_row() -> None:
    """A body the albedo table lists takes the Sun distance of its planet from the table."""
    for name in DEFAULT_CONFIG.sky.bodies.albedo:
        table_distance_au(name)


def test_a_timed_regression_scene_states_its_sun_distance() -> None:
    """A committed scene with a time states sun.distance_au, which kernels cannot change."""
    scenes = Path(__file__).resolve().parents[2] / 'integration' / 'sim_scenes'
    paths = sorted(scenes.rglob('*.yaml'))
    assert paths
    timed = []
    for path in paths:
        lines = path.read_text().splitlines()
        if any(line.startswith('time:') for line in lines) and not any(
            line.startswith('  distance_au:') for line in lines
        ):
            timed.append(path.name)
    assert timed == []


def test_every_shipped_default_distance_body_has_a_table_row() -> None:
    """Each camera's default Sun-distance body resolves through the committed table."""
    for name in instrument_catalog.sim_instrument_names():
        if has_surface_scale(name) and default_sun_distance_body_or_none(name) is not None:
            table_distance_au(default_sun_distance_body(name))


@pytest.mark.usefixtures('sun_camera')
def test_a_distance_body_that_spice_resolves_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    """A body that the table lacks passes when SPICE gives its distance at the scene's time."""
    monkeypatch.setattr(sun_distance, '_spice_distance_au', lambda body, time_tdb: 5.0)
    validate_sim_params(_sun_scene({'distance_body': 'VULCAN'}, time='2008-01-01T00:00:00'))


class _StubVector:
    """A position vector whose norm is a fixed number of kilometers."""

    def __init__(self, km: float) -> None:
        self.vals = km

    def norm(self) -> '_StubVector':
        """The vector's norm."""
        return self


def _stub_oops(monkeypatch: pytest.MonkeyPatch, km: float) -> None:
    """Install an oops whose every body is ``km`` kilometers from the Sun."""
    event = types.SimpleNamespace(pos=_StubVector(km))
    path = types.SimpleNamespace(event_at_time=lambda time_tdb: event)
    path.wrt = lambda origin: path
    path_class = types.SimpleNamespace(as_waypoint=lambda body: path)
    stub = types.SimpleNamespace(path=types.SimpleNamespace(Path=path_class))
    monkeypatch.setitem(sys.modules, 'oops', stub)


@pytest.mark.parametrize('km', [0.0, float('nan'), -1.0])
def test_a_spice_distance_that_is_not_positive_is_not_a_distance(
    monkeypatch: pytest.MonkeyPatch, km: float
) -> None:
    """A zero, negative, or NaN distance from oops is treated as no distance."""
    _stub_oops(monkeypatch, km)
    assert sun_distance._spice_distance_au('SUN', 0.0) is None


@pytest.mark.usefixtures('sun_camera')
def test_the_sun_as_the_distance_body_is_refused_at_its_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Sun is zero AU from itself, so a timed scene that selects it fails validation."""
    _stub_oops(monkeypatch, 0.0)
    with pytest.raises(SimSceneValidationError, match=r"sun.distance_body.*lacks a row for 'SUN'"):
        validate_sim_params(_sun_scene({'distance_body': 'SUN'}, time='2008-01-01T00:00:00'))


@pytest.mark.usefixtures('sun_camera')
def test_a_cached_scene_is_checked_against_the_kernels_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scene accepted while SPICE resolves its body is refused once SPICE does not."""
    scene = _sun_scene({'distance_body': 'VULCAN'}, time='2008-01-01T00:00:00')
    monkeypatch.setattr(sun_distance, '_spice_distance_au', lambda body, time_tdb: 5.0)
    validate_scene(scene)
    monkeypatch.setattr(sun_distance, '_spice_distance_au', lambda body, time_tdb: None)
    with pytest.raises(SimSceneValidationError, match=r'sun.distance_body.*lacks a row'):
        validate_scene(scene)


@pytest.mark.usefixtures('sun_camera')
def test_both_sun_distance_keys_are_refused_together() -> None:
    """A scene states its Sun distance once."""
    scene = _sun_scene({'distance_au': 9.0, 'distance_body': 'SATURN'})
    with pytest.raises(SimSceneValidationError, match='both state the Sun distance'):
        validate_sim_params(scene)


@pytest.mark.usefixtures('sun_camera')
@pytest.mark.parametrize('distance', [0.0, -1.0])
def test_a_non_positive_sun_distance_is_refused(distance: float) -> None:
    """A distance must be a positive number of AU."""
    with pytest.raises(SimSceneValidationError, match='distance_au'):
        validate_sim_params(_sun_scene({'distance_au': distance}))


@pytest.mark.usefixtures('plain_camera')
@pytest.mark.parametrize('instrument', [FICTIONAL_CAMERA_NAME, 'generic'])
@pytest.mark.parametrize('key', ['distance_au', 'distance_body'])
def test_a_camera_without_a_reference_distance_refuses_a_sun_distance(
    instrument: str, key: str
) -> None:
    """A camera whose surface scale is its detector pair does not have a Sun to scale it."""
    scene = _scene(instrument)
    scene['sun'] = {key: 9.0 if key == 'distance_au' else 'SATURN'}
    with pytest.raises(SimSceneValidationError, match=f'sun.{key} is refused'):
        validate_sim_params(scene)


@pytest.mark.usefixtures('sun_camera')
@pytest.mark.parametrize('key', ['exposure_ref_sec', 'signal_full_scale_frac'])
def test_a_sun_scaled_camera_refuses_a_scene_signal_scale(key: str) -> None:
    """The table, the filter, and the distance set the scale, and the scene cannot."""
    scene = _sun_scene(detector={key: 1.0})
    with pytest.raises(SimSceneValidationError, match=f'detector.{key} is refused'):
        validate_sim_params(scene)


@pytest.mark.usefixtures('sun_camera')
@pytest.mark.parametrize('key', ['distance_au', 'distance_body'])
def test_a_vidicon_override_refuses_a_sun_distance(key: str) -> None:
    """A vidicon chain reads no Sun-scaled rate and ignores a Sun distance, which is refused."""
    sun = {key: 9.0 if key == 'distance_au' else 'SATURN'}
    scene = _sun_scene(sun, detector={'detector_model': 'vidicon'})
    with pytest.raises(SimSceneValidationError, match=f'sun.{key} is refused'):
        validate_sim_params(scene)


@pytest.mark.usefixtures('sun_camera')
@pytest.mark.parametrize('key', ['exposure_ref_sec', 'signal_full_scale_frac'])
def test_a_surface_scale_refusal_marks_the_key_and_the_reader_keys(key: str) -> None:
    """The refusal's issue points at the detector key and the keys that decide the scale."""
    scene = _sun_scene(detector={key: 1.0})
    with pytest.raises(SimSceneValidationError) as caught:
        validate_sim_params(scene)
    issue = caught.value.issues[0]
    assert issue.path == f'detector.{key}'
    assert 'detector.detector_model' in issue.reads
    assert 'instrument' in issue.reads


@pytest.mark.usefixtures('sun_camera')
def test_a_vidicon_override_takes_a_signal_fraction() -> None:
    """The vidicon chain scales its signal by the fraction, which the scene may set."""
    scene = _sun_scene(detector={'detector_model': 'vidicon', 'signal_full_scale_frac': 0.5})
    validate_sim_params(scene)


@pytest.mark.parametrize('key', ['distance_au', 'distance_body'])
def test_a_voyager_camera_takes_a_sun_distance(key: str) -> None:
    """A Voyager vidicon scales its DN per unit I/F by the Sun distance, so a scene may state it."""
    scene = frame_scene(instrument='vgiss_2_nac', size=32)
    scene['sun'] = {key: 9.5 if key == 'distance_au' else 'SATURN'}
    validate_sim_params(scene)


@pytest.mark.parametrize('key', ['exposure_ref_sec', 'signal_full_scale_frac'])
def test_a_voyager_camera_refuses_a_scene_signal_scale(key: str) -> None:
    """The camera's measured DN scale, the exposure, and the Sun distance set the scale."""
    scene = frame_scene(instrument='vgiss_2_nac', size=32, detector={key: 1.0})
    with pytest.raises(SimSceneValidationError, match=f'detector.{key} is refused'):
        validate_sim_params(scene)


def test_a_voyager_camera_has_a_surface_scale() -> None:
    """A Voyager vidicon states a DN scale for its surface, so its sun keys are readable."""
    assert has_surface_scale('vgiss_2_nac')


@pytest.mark.parametrize('key', ['time', 'ring_epoch'])
def test_an_iso_time_reads_as_the_same_tdb_seconds(key: str) -> None:
    """A date-time string and its TDB seconds are one time."""
    iso = typed_scene({'random_seed': 1, key: '2008-01-01T12:00:00'})
    seconds = typed_scene({'random_seed': 1, key: utc_to_et('2008-01-01T12:00:00')})
    assert getattr(iso, key) == getattr(seconds, key)


@pytest.mark.parametrize('key', ['time', 'ring_epoch'])
def test_a_time_that_is_not_a_date_time_is_refused(key: str) -> None:
    """A string that no ISO form reads fails with the forms a time takes."""
    with pytest.raises(
        SimSceneValidationError, match='an ISO date-time such as 2008-01-01T12:00:00'
    ):
        typed_scene({'random_seed': 1, key: 'tomorrow'})


@pytest.mark.parametrize('key', ['time', 'ring_epoch'])
def test_a_calendar_error_stays_in_the_reason_of_a_refused_time(key: str) -> None:
    """A date-time that does not exist is refused with the calendar's own reason."""
    with pytest.raises(
        SimSceneValidationError, match=r'\(day number cannot exceed days in month\)'
    ):
        typed_scene({'random_seed': 1, key: '2008-02-31T12:00:00'})


# ---- The Galileo camera's surface scale and optics cover ----


def test_a_galileo_scene_without_a_filter_takes_the_clear_rate_at_jupiters_distance() -> None:
    """With no filter or Sun distance, a signal of 1.0 deposits the CLEAR rate at Jupiter's mean."""
    mean = table_distance_au('JUPITER').distance_au
    dp = settings_for(_scene('gossi')).detector
    assert dp.signal_full_scale_e == pytest.approx(
        resolve_filter_throughput('gossi', 'CLEAR') * (5.2 / mean) ** 2
    )


def test_the_optics_cover_scales_the_surface_and_the_stars_by_the_report_ratio() -> None:
    """Closing the cover multiplies VIOLET by Table 3-9 over Table 3-8: 0.2002 over 1.263."""
    ratio = 0.2002 / 1.263
    plain = settings_for(_scene('gossi', detector={'filter': 'VIOLET'})).detector
    covered = settings_for(
        _scene('gossi', detector={'filter': 'VIOLET', 'optics_cover': True})
    ).detector
    assert covered.signal_full_scale_e / plain.signal_full_scale_e == pytest.approx(
        ratio, rel=1.0e-3
    )
    assert filter_star_flux_scale('gossi', 'VIOLET', optics_cover=True) == pytest.approx(
        ratio * filter_star_flux_scale('gossi', 'VIOLET'), rel=1.0e-3
    )


@pytest.mark.parametrize(
    ('instrument', 'detector', 'message'),
    [
        (
            'coiss_nac',
            {'optics_cover': False},
            r"optics_cover is refused on instrument 'coiss_nac'",
        ),
        (
            'gossi',
            {'optics_cover': True, 'detector_model': 'vidicon'},
            r'with the vidicon detector',
        ),
    ],
    ids=['other-camera', 'vidicon-chain'],
)
def test_the_validator_refuses_the_optics_cover_where_it_has_no_effect(
    instrument: str, detector: dict[str, Any], message: str
) -> None:
    """A camera without a stated cover refuses the key even open; the vidicon chain too."""
    with pytest.raises(SimSceneValidationError, match=message):
        validate_sim_params(_scene(instrument, detector=detector))
