"""Tests for the typed configuration sections the navigation models read.

The schema core checks each key's type and range, and is tested in its own suite.
What is tested here is that each packaged section parses, each section's cross-field
rule, the rules on keys that name planets and bodies, the per-planet lookup of the ring
emission table, and that the loader refuses a bad override at load.
"""

import re
from typing import Any

import pytest
from tests.packaged_sections import TEST_OVERRIDE_LABEL, NavConfigWith

from spindoctor.config import Config
from spindoctor.config.sections_models import (
    BodiesSection,
    FeatureEmissionSection,
    RingAnnulusEmission,
    RingAnnulusEmissionOverride,
    RingAnnulusEmissionTable,
    StarsSection,
    TitanSection,
)
from spindoctor.schema import SchemaError


def test_packaged_bodies_section_parses() -> None:
    """The packaged ``bodies`` section parses."""
    assert isinstance(Config().sky.bodies, BodiesSection)


def test_packaged_stars_section_parses() -> None:
    """The packaged ``stars`` section parses."""
    assert isinstance(Config().sky.stars, StarsSection)


def test_packaged_titan_section_parses() -> None:
    """The packaged ``titan`` section parses."""
    assert isinstance(Config().sky.titan, TitanSection)


def test_packaged_satellites_section_parses() -> None:
    """The packaged ``satellites`` section parses, and a planet it leaves out has none."""
    config = Config()
    assert 'TITAN' in config.satellites('saturn')
    assert config.satellites('NOT_A_PLANET') == []


def test_packaged_feature_emission_section_parses() -> None:
    """The packaged ``feature_emission`` section parses."""
    assert isinstance(Config().navigation.feature_emission, FeatureEmissionSection)


def test_a_planet_entry_keeps_the_default_for_a_key_it_leaves_out() -> None:
    """A planet entry replaces only the keys it sets; a planet with none gets the default."""
    table = RingAnnulusEmissionTable(
        default=RingAnnulusEmission(max_radial_px=5.0, kmpp_threshold=1000.0),
        planets={
            'SATURN': RingAnnulusEmissionOverride(kmpp_threshold=25.0),
            'URANUS': RingAnnulusEmissionOverride(max_radial_px=3.0),
        },
    )
    saturn = RingAnnulusEmission(max_radial_px=5.0, kmpp_threshold=25.0)
    uranus = RingAnnulusEmission(max_radial_px=3.0, kmpp_threshold=1000.0)
    assert table.for_planet('SATURN') == saturn
    assert table.for_planet('URANUS') == uranus
    assert table.for_planet('PLUTO') is table.default


def test_a_planet_key_not_in_the_planets_section_is_refused(
    nav_config_with: NavConfigWith,
) -> None:
    """A mapping keyed by planet refuses a key that is not a planet of ``sky.planets``."""
    expected = (
        f"{TEST_OVERRIDE_LABEL}: sky.stars.ring_occlusion_radii_km.saturn: 'saturn' is not a "
        'planet of sky.planets; a planet is written in upper case, as SPICE spells it'
    )
    with pytest.raises(SchemaError, match=re.escape(expected)):
        nav_config_with(
            {'sky': {'stars': {'ring_occlusion_radii_km': {'saturn': [[74490.0, 91980.0]]}}}}
        )


def test_a_planet_name_not_in_upper_case_is_refused(nav_config_with: NavConfigWith) -> None:
    """A planet in lower case is refused even where its keyed entries match it."""
    expected = (
        f"{TEST_OVERRIDE_LABEL}: sky.planets[1]: 'jupiter' is not in upper case; a planet is "
        'written in upper case, as SPICE spells it'
    )
    with pytest.raises(SchemaError, match=re.escape(expected)):
        nav_config_with(
            {'sky': {'planets': ['SATURN', 'jupiter'], 'satellites': {'jupiter': ['IO']}}}
        )


def test_a_satellite_name_not_in_upper_case_is_refused(nav_config_with: NavConfigWith) -> None:
    """A satellite is looked up by its SPICE name, so a name in lower case is refused."""
    expected = (
        f"{TEST_OVERRIDE_LABEL}: sky.satellites.SATURN[1]: 'titan' is not in upper case; a body "
        'is written in upper case, as SPICE spells it'
    )
    with pytest.raises(SchemaError, match=re.escape(expected)):
        nav_config_with({'sky': {'satellites': {'SATURN': ['MIMAS', 'titan']}}})


@pytest.mark.parametrize(
    ('override', 'at'),
    [
        (
            {'sky': {'bodies': {'shape': {'titan': {'crater_scale_km': 0.3}}}}},
            'sky.bodies.shape.titan',
        ),
        (
            {
                'sky': {
                    'bodies': {
                        'albedo': {
                            'titan': {
                                'quantity': 'geometric_albedo',
                                'value': 0.2,
                                'band': 'V',
                                'source': 'test',
                            }
                        }
                    }
                }
            },
            'sky.bodies.albedo.titan',
        ),
    ],
    ids=['shape', 'albedo'],
)
def test_a_body_key_not_in_upper_case_is_refused(
    nav_config_with: NavConfigWith, override: dict[str, Any], at: str
) -> None:
    """A mapping keyed by body uses the SPICE name, so a key in lower case is refused.

    Parameters:
        nav_config_with: Builds a configuration from an override.
        override: The override.
        at: The refused key's path.
    """
    expected = (
        f"{TEST_OVERRIDE_LABEL}: {at}: 'titan' is not in upper case; a body is written in "
        'upper case, as SPICE spells it'
    )
    with pytest.raises(SchemaError, match=re.escape(expected)):
        nav_config_with(override)


@pytest.mark.parametrize(
    ('override', 'expected'),
    [
        (
            {'sky': {'stars': {'ring_occlusion_radii_km': {'SATURN': [[100.0, 100.0]]}}}},
            'sky.stars.ring_occlusion_radii_km.SATURN[0]: the inner radius (100.0 km) must be '
            'below the outer radius (100.0 km)',
        ),
        (
            {'sky': {'titan': {'navigation': {'ring_occlusion_radii_km': [200.0, 100.0]}}}},
            'sky.titan.navigation.ring_occlusion_radii_km: the inner radius (200.0 km) must be '
            'below the outer radius (100.0 km)',
        ),
    ],
    ids=['stars', 'titan'],
)
def test_an_annulus_whose_inner_radius_is_not_below_its_outer_is_refused(
    nav_config_with: NavConfigWith, override: dict[str, Any], expected: str
) -> None:
    """An opaque annulus must have its inner radius below its outer radius.

    Parameters:
        nav_config_with: Builds a configuration from an override.
        override: The override.
        expected: The message's key path and problem.
    """
    with pytest.raises(SchemaError, match=re.escape(f'{TEST_OVERRIDE_LABEL}: {expected}')):
        nav_config_with(override)


def test_an_unknown_key_is_refused(nav_config_with: NavConfigWith) -> None:
    """An unknown nested key is refused at load, with the source and the key path."""
    expected = f"{TEST_OVERRIDE_LABEL}: sky.titan.navigation.arc: unknown keys: ['min_ray']"
    with pytest.raises(SchemaError, match=re.escape(expected)):
        nav_config_with({'sky': {'titan': {'navigation': {'arc': {'min_ray': 3}}}}})


def test_a_body_override_sets_one_key_and_keeps_the_packaged_rest(
    nav_config_with: NavConfigWith,
) -> None:
    """An override that sets one key of a packaged body merges with the packaged entry."""
    packaged = Config().sky.bodies.shape['MIMAS']
    assert packaged.crater_scale_km != 0.7
    config = nav_config_with({'sky': {'bodies': {'shape': {'MIMAS': {'crater_scale_km': 0.7}}}}})
    mimas = config.sky.bodies.shape['MIMAS']
    assert mimas.crater_scale_km == 0.7
    assert mimas.ellipsoid_rms_residual_km == packaged.ellipsoid_rms_residual_km
    assert mimas.radii_km == packaged.radii_km


def test_every_packaged_albedo_row_cites_a_source_and_a_band() -> None:
    """Each row of the packaged albedo table has a citation and a band."""
    rows = Config().sky.bodies.albedo
    assert rows
    assert all(row.source and row.band for row in rows.values())


_CURVE = {
    'form': 'quadratic_akimov',
    'a0': 0.6,
    'a1': -0.003,
    'a2': -4e-6,
    'sigma_a0': 0.05,
    'sigma_a1': 0.001,
    'sigma_a2': 8e-6,
    'band': 'VIMS-VIS',
    'wavelength_nm': 549,
    'phase_min_deg': 10,
    'phase_max_deg': 120,
    'source': 'test',
}


def _row_with_curve(**curve: Any) -> dict[str, Any]:
    """An albedo row whose phase curve is the test curve with ``curve`` applied."""
    row = {'quantity': 'geometric_albedo', 'value': 0.9, 'band': 'V', 'source': 'test'}
    return {**row, 'phase_curve': {**_CURVE, **curve}}


def test_the_five_midsize_moons_carry_a_phase_curve() -> None:
    """Mimas, Enceladus, Tethys, Dione, and Rhea each have a phase curve over 10 to 120 deg."""
    rows = Config().sky.bodies.albedo
    names = ['MIMAS', 'ENCELADUS', 'TETHYS', 'DIONE', 'RHEA']
    curves = [rows[name].phase_curve for name in names]
    assert all(curve is not None for curve in curves)
    assert {(c.phase_min_deg, c.phase_max_deg) for c in curves if c} == {(10.0, 120.0)}


def test_a_phase_curve_is_read_from_a_user_file(nav_config_with: NavConfigWith) -> None:
    """A row with a well-formed phase curve parses, and its coefficients are read."""
    config = nav_config_with({'sky': {'bodies': {'albedo': {'TITAN': _row_with_curve()}}}})
    curve = config.sky.bodies.albedo['TITAN'].phase_curve
    assert curve is not None
    assert curve.a1 == -0.003


def test_a_phase_curve_of_an_unknown_form_is_refused(nav_config_with: NavConfigWith) -> None:
    """A form other than the known one is refused, with the key's path."""
    with pytest.raises(SchemaError, match=re.escape('sky.bodies.albedo.TITAN.phase_curve.form')):
        nav_config_with({'sky': {'bodies': {'albedo': {'TITAN': _row_with_curve(form='hapke')}}}})


def test_a_phase_curve_missing_a_parameter_is_refused(nav_config_with: NavConfigWith) -> None:
    """A curve that leaves out a2 is refused, with the key's path."""
    row = _row_with_curve()
    del row['phase_curve']['a2']
    with pytest.raises(
        SchemaError,
        match=re.escape("sky.bodies.albedo.TITAN.phase_curve: missing required keys: ['a2']"),
    ):
        nav_config_with({'sky': {'bodies': {'albedo': {'TITAN': row}}}})


def test_a_phase_curve_with_an_inverted_range_is_refused(nav_config_with: NavConfigWith) -> None:
    """A range whose smallest phase is not below its largest is refused."""
    row = _row_with_curve(phase_min_deg=120, phase_max_deg=10)
    with pytest.raises(SchemaError, match='the smallest phase'):
        nav_config_with({'sky': {'bodies': {'albedo': {'TITAN': row}}}})


def test_a_phase_curve_negative_at_its_end_is_refused(nav_config_with: NavConfigWith) -> None:
    """A curve whose polynomial is negative at the largest phase is refused."""
    row = _row_with_curve(a0=0.6, a1=-0.01, a2=0.0)
    with pytest.raises(SchemaError, match=r'must stay above 0 across 10\.0 to 120\.0 deg'):
        nav_config_with({'sky': {'bodies': {'albedo': {'TITAN': row}}}})


def test_a_phase_curve_negative_between_its_ends_is_refused(
    nav_config_with: NavConfigWith,
) -> None:
    """A curve that is positive at both ends and negative at an interior minimum is refused."""
    row = _row_with_curve(a0=0.6, a1=-0.016, a2=1e-4)
    with pytest.raises(SchemaError, match=r'reaches -0\.04 at 80 deg'):
        nav_config_with({'sky': {'bodies': {'albedo': {'TITAN': row}}}})


@pytest.mark.parametrize(
    ('curve', 'message'),
    [
        ({'phase_max_deg': 5}, 'the smallest phase'),
        ({'a2': -0.01}, 'must stay above 0'),
    ],
    ids=['range', 'coefficient'],
)
def test_a_phase_curve_failure_names_the_overriding_file(
    nav_config_with: NavConfigWith, curve: dict[str, Any], message: str
) -> None:
    """A rule broken by one overridden key is reported against the override file."""
    override = {'sky': {'bodies': {'albedo': {'RHEA': {'phase_curve': curve}}}}}
    with pytest.raises(SchemaError, match=message) as info:
        nav_config_with(override)
    assert TEST_OVERRIDE_LABEL in str(info.value)


_MINNAERT = {
    'minnaert_k': 0.85,
    'bins': [
        {'phase_min_deg': 0, 'phase_max_deg': 15, 'normal_albedo': 0.6, 'frames': 5},
        {'phase_min_deg': 15, 'phase_max_deg': 30, 'normal_albedo': 0.55, 'frames': 4},
    ],
    'measured_phase_min_deg': 3.6,
    'measured_phase_max_deg': 28.0,
    'band': 'test band',
    'filter': 'CL1+GRN',
    'cameras': ['coiss_wac'],
    'source': 'test',
    'default': True,
}


def _row_with_minnaert(**curve: Any) -> dict[str, Any]:
    """An albedo row whose one Minnaert curve is the test curve with ``curve`` applied."""
    row = {'quantity': 'geometric_albedo', 'value': 0.5, 'band': 'V', 'source': 'test'}
    return {**row, 'minnaert_curves': [{**_MINNAERT, **curve}]}


def test_saturn_carries_a_measured_minnaert_curve_for_each_passband() -> None:
    """Saturn's curves each have bins in increasing phase and a frame count per bin."""
    curves = Config().sky.bodies.albedo['SATURN'].minnaert_curves
    assert curves is not None
    assert len(curves) == 3
    for curve in curves:
        edges = [(item.phase_min_deg, item.phase_max_deg) for item in curve.bins]
        assert edges == sorted(edges)
        assert all(item.frames > 0 for item in curve.bins)


def test_saturns_curves_state_their_cameras_and_one_is_the_default() -> None:
    """Each curve names the cameras it was measured on, and the CL1+CL2 curve is the default."""
    curves = Config().sky.bodies.albedo['SATURN'].minnaert_curves
    assert curves is not None
    assert all(curve.cameras for curve in curves)
    assert [curve.filter for curve in curves if curve.default] == ['CL1+CL2']


def test_a_minnaert_curve_is_read_from_a_user_file(nav_config_with: NavConfigWith) -> None:
    """A row with a well-formed Minnaert curve parses, and its bins are read."""
    config = nav_config_with({'sky': {'bodies': {'albedo': {'TITAN': _row_with_minnaert()}}}})
    curves = config.sky.bodies.albedo['TITAN'].minnaert_curves
    assert curves is not None
    assert [item.normal_albedo for item in curves[0].bins] == [0.6, 0.55]


@pytest.mark.parametrize(
    ('curve', 'message'),
    [
        ({'bins': []}, 'at least one phase bin'),
        (
            {
                'bins': [
                    {'phase_min_deg': 15, 'phase_max_deg': 15, 'normal_albedo': 0.6, 'frames': 5}
                ]
            },
            "the bin's lower edge",
        ),
        (
            {
                'bins': [
                    {'phase_min_deg': 0, 'phase_max_deg': 20, 'normal_albedo': 0.6, 'frames': 5},
                    {'phase_min_deg': 15, 'phase_max_deg': 30, 'normal_albedo': 0.5, 'frames': 4},
                ]
            },
            'overlaps the bin before it',
        ),
        ({'measured_phase_min_deg': 20.0}, 'must lie in the first bin'),
        ({'measured_phase_max_deg': 10.0}, 'must lie in the last bin'),
        (
            {
                'bins': [
                    {'phase_min_deg': 0, 'phase_max_deg': 15, 'normal_albedo': 0.6, 'frames': 5}
                ],
                'measured_phase_min_deg': 12.0,
                'measured_phase_max_deg': 10.0,
            },
            'must not exceed',
        ),
    ],
    ids=['empty', 'inverted_bin', 'overlap', 'start_outside', 'end_outside', 'reversed_range'],
)
def test_a_malformed_minnaert_curve_is_refused(
    nav_config_with: NavConfigWith, curve: dict[str, Any], message: str
) -> None:
    """Bins that are empty, inverted, overlapping, or miss the measured range are refused."""
    row = _row_with_minnaert(**curve)
    with pytest.raises(SchemaError, match=message):
        nav_config_with({'sky': {'bodies': {'albedo': {'TITAN': row}}}})


def test_a_row_with_both_curves_is_refused(nav_config_with: NavConfigWith) -> None:
    """A row carries a phase curve or a Minnaert curve, not both."""
    row = {**_row_with_curve(), 'minnaert_curves': [_MINNAERT]}
    with pytest.raises(SchemaError, match='a phase curve or Minnaert curves, not both'):
        nav_config_with({'sky': {'bodies': {'albedo': {'TITAN': row}}}})


def test_a_row_without_a_default_curve_is_refused(nav_config_with: NavConfigWith) -> None:
    """A row's curves need one default for a scene whose filter has no wavelength."""
    row = _row_with_minnaert(default=False)
    with pytest.raises(SchemaError, match='exactly one Minnaert curve of a row sets default'):
        nav_config_with({'sky': {'bodies': {'albedo': {'TITAN': row}}}})


def test_a_row_with_two_default_curves_is_refused(nav_config_with: NavConfigWith) -> None:
    """Two default curves leave a scene without a wavelength with no single choice."""
    row = _row_with_minnaert()
    row['minnaert_curves'].append({**_MINNAERT, 'filter': 'CL1+RED'})
    with pytest.raises(SchemaError, match='exactly one Minnaert curve of a row sets default'):
        nav_config_with({'sky': {'bodies': {'albedo': {'TITAN': row}}}})


def test_a_methane_band_default_curve_is_refused(nav_config_with: NavConfigWith) -> None:
    """A scene without a wavelength takes the default curve, which is a continuum curve."""
    row = _row_with_minnaert(methane_band=True)
    with pytest.raises(SchemaError, match='the default Minnaert curve of a row is a continuum'):
        nav_config_with({'sky': {'bodies': {'albedo': {'TITAN': row}}}})


def test_two_curves_of_one_passband_are_refused(nav_config_with: NavConfigWith) -> None:
    """Two curves that list the same camera and filter are refused, since a scene through that
    filter would match both."""
    row = _row_with_minnaert()
    row['minnaert_curves'].append({**_MINNAERT, 'default': False})
    with pytest.raises(SchemaError, match='list the same camera and filter'):
        nav_config_with({'sky': {'bodies': {'albedo': {'TITAN': row}}}})


@pytest.mark.parametrize(
    ('curve', 'message'),
    [
        ({**_MINNAERT, 'wavelength_nm': 568}, 'and this one states both'),
        (
            {key: value for key, value in _MINNAERT.items() if key != 'filter'},
            'states its filter, or its wavelength_nm for a filter',
        ),
    ],
    ids=['both', 'only_other_keys'],
)
def test_a_curve_states_exactly_one_of_its_filter_and_wavelength(
    nav_config_with: NavConfigWith, curve: dict[str, Any], message: str
) -> None:
    """A curve that states both its filter and wavelength, or only its other keys, is refused."""
    row = {**_row_with_minnaert(), 'minnaert_curves': [curve]}
    with pytest.raises(SchemaError, match=message) as info:
        nav_config_with({'sky': {'bodies': {'albedo': {'TITAN': row}}}})
    assert TEST_OVERRIDE_LABEL in str(info.value)
    assert 'sky.bodies.albedo.TITAN.minnaert_curves[0]' in str(info.value)


def test_a_curve_with_a_filter_and_an_empty_camera_list_is_refused(
    nav_config_with: NavConfigWith,
) -> None:
    """A curve's filter is placed in wavelength on its first camera, so it lists one."""
    row = _row_with_minnaert(cameras=[])
    with pytest.raises(SchemaError, match='states its filter lists at least one camera') as info:
        nav_config_with({'sky': {'bodies': {'albedo': {'TITAN': row}}}})
    assert 'sky.bodies.albedo.TITAN.minnaert_curves[0].cameras' in str(info.value)


def test_an_albedo_row_with_an_unknown_quantity_is_refused(
    nav_config_with: NavConfigWith,
) -> None:
    """A quantity other than the geometric and normal albedo is refused."""
    row = {'quantity': 'bond_albedo', 'value': 0.2, 'band': 'V', 'source': 'test'}
    with pytest.raises(SchemaError, match=re.escape('sky.bodies.albedo.TITAN.quantity')):
        nav_config_with({'sky': {'bodies': {'albedo': {'TITAN': row}}}})


@pytest.mark.parametrize(
    ('override', 'message'),
    [
        ({'sky': {'body_albedo': {}}}, "sky: unknown keys: ['body_albedo']"),
        (
            {'sky': {'bodies': {'geometric_albedo': {'SATURN': 0.3}}}},
            "sky.bodies: unknown keys: ['geometric_albedo']",
        ),
    ],
    ids=['body_albedo', 'geometric_albedo'],
)
def test_a_former_albedo_path_is_refused_as_an_unknown_key(
    nav_config_with: NavConfigWith, override: dict[str, Any], message: str
) -> None:
    """Each earlier path of the albedo table is refused, with the file and the path."""
    with pytest.raises(SchemaError, match=re.escape(f'{TEST_OVERRIDE_LABEL}: {message}')):
        nav_config_with(override)
