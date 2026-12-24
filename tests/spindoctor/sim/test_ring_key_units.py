"""Ring scene keys name their units, and the per-kind shape-key rules are one table.

Each ring-plane length and each angle in the ``ring_system`` block carries its
unit in its name (``a_km``, ``long_peri_deg``, ``rate_peri_deg_per_day``,
``edge_wave_damping_deg``, and so on), and the schema's ``RING_KEY_DESCRIPTIONS`` says
what each of the keys the sim editor describes holds.

Which radial shape keys a feature kind takes is one table, written out here: the
feature types' ``RING_KIND_SHAPE_KEYS``, read from each kind's member, holds it, the
validator enforces exactly it (a required key's absence fails, a rejected key's
presence fails as an unknown key of the kind, an optional key validates either way),
and the per-kind tables in the developer guide and the scene README match it row for
row.
"""

import dataclasses
import re
from pathlib import Path
from typing import Any

import pytest
from tests.spindoctor.sim.scenes import ring_frame_scene

from spindoctor.sim.scene.boundary import _RING_FEATURE_KEYS
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.fields import (
    RING_KEY_DESCRIPTIONS,
    RING_SIDE_DEFAULTS,
    ring_key_description,
)
from spindoctor.sim.scene.idealized_ring import (
    RING_FEATURE_KINDS,
    RING_KIND_SHAPE_KEYS,
    RING_SHAPE_KEYS,
    RingEnvelopePoint,
)
from spindoctor.sim.scene.idealized_ring_orbit import (
    RingFeatureEdgeWave,
    RingFeatureInclinationMode,
    RingFeatureOrbit,
    RingFeatureOrbitMode,
)
from spindoctor.sim.scene.truth_ring import (
    RingAzimuthalModulation,
    RingAzimuthalSpokes,
    RingFeatureOrbitError,
    RingFeatureStructure,
    RingMoonlet,
)
from spindoctor.sim.scene.truth_ring_error import (
    RingFeatureOrbitErrorEdgeWave,
    RingFeatureOrbitErrorMode,
    RingFeatureProfileError,
    RingFeatureShapeError,
)
from spindoctor.sim.scene.truth_ring_structure import (
    RingFeatureClump,
    RingFeatureClumpPopulation,
    RingFeatureKink,
    RingFeatureKinkPopulation,
)
from spindoctor.sim.scene.validate import validate_sim_params

_REPO = Path(__file__).resolve().parents[3]
_DEV_GUIDE = _REPO / 'docs' / 'dev_guide' / 'dev_guide_simulator.rst'
_SCENE_README = _REPO / 'tests' / 'integration' / 'sim_scenes' / 'README.txt'

# Each block's length and angle keys, each named with its unit, written out so
# the types' keys are checked against the intended names.
_UNIT_KEYS: dict[str, frozenset[str]] = {
    'ring_system.features': frozenset(
        {'width_km', 'wavelength_km', 'density_wave_damping_km', 'fwhm_km'}
    ),
    'ring_system.features.orbit': frozenset(
        {'a_km', 'ae_km', 'long_peri_deg', 'rate_peri_deg_per_day'}
    ),
    'ring_system.features.orbit.modes': frozenset({'amp_km', 'peri_deg'}),
    'ring_system.features.orbit.edge_wave': frozenset(
        {'amp_km', 'wavelength_km', 'edge_wave_damping_deg', 'lam0_deg'}
    ),
    'ring_system.features.orbit_error': frozenset(
        {'delta_a_km', 'delta_ae_km', 'delta_long_peri_deg'}
    ),
    'ring_system.features.orbit_error.extra_modes': frozenset({'amp_km', 'peri_deg'}),
    'ring_system.features.orbit_error.edge_wave': frozenset(
        {'amp_km', 'wavelength_km', 'edge_wave_damping_deg', 'lam0_deg'}
    ),
    'ring_system.features.shape_error': frozenset({'delta_width_km', 'delta_fwhm_km'}),
    'ring_system.features.shape_error.profile_errors': frozenset({'delta_offset_km'}),
    'ring_system.azimuthal.modulation': frozenset({'brightness_peak_longitude_deg'}),
    'ring_system.azimuthal.spokes': frozenset({'r_inner_km', 'r_outer_km', 'width_deg'}),
    'ring_system.moonlets': frozenset({'a_km', 'lam_deg', 'radius_km'}),
    'ring_system.features.structure': frozenset({'lon_start_deg', 'lon_end_deg', 'lon_taper_deg'}),
    'ring_system.features.structure.clumps': frozenset({'lam_deg', 'fwhm_deg'}),
    'ring_system.features.structure.kinks': frozenset({'lam_deg', 'fwhm_deg', 'amp_km'}),
    'ring_system.features.structure.clump_population': frozenset({'fwhm_deg', 'lon_range_deg'}),
    'ring_system.features.structure.kink_population': frozenset(
        {'fwhm_deg', 'amp_km', 'lon_range_deg'}
    ),
}


def _keys(cls: type) -> frozenset[str]:
    """The keys a typed ring block declares."""
    return frozenset(item.name for item in dataclasses.fields(cls))


# Each block's keys, as its type declares them.
_INVENTORIES: dict[str, frozenset[str]] = {
    'ring_system.features': _RING_FEATURE_KEYS,
    'ring_system.features.profile': _keys(RingEnvelopePoint),
    'ring_system.features.orbit': _keys(RingFeatureOrbit),
    'ring_system.features.orbit.modes': _keys(RingFeatureOrbitMode),
    'ring_system.features.orbit.inclination_modes': _keys(RingFeatureInclinationMode),
    'ring_system.features.orbit.edge_wave': _keys(RingFeatureEdgeWave),
    'ring_system.features.orbit_error': _keys(RingFeatureOrbitError),
    'ring_system.features.orbit_error.extra_modes': _keys(RingFeatureOrbitErrorMode),
    'ring_system.features.orbit_error.edge_wave': _keys(RingFeatureOrbitErrorEdgeWave),
    'ring_system.features.shape_error': _keys(RingFeatureShapeError),
    'ring_system.features.shape_error.profile_errors': _keys(RingFeatureProfileError),
    'ring_system.azimuthal.modulation': _keys(RingAzimuthalModulation),
    'ring_system.azimuthal.spokes': _keys(RingAzimuthalSpokes),
    'ring_system.moonlets': _keys(RingMoonlet),
    'ring_system.features.structure': _keys(RingFeatureStructure),
    'ring_system.features.structure.clumps': _keys(RingFeatureClump),
    'ring_system.features.structure.kinks': _keys(RingFeatureKink),
    'ring_system.features.structure.clump_population': _keys(RingFeatureClumpPopulation),
    'ring_system.features.structure.kink_population': _keys(RingFeatureKinkPopulation),
}

# Where each block sits in _full_scene().
_BLOCK_PATHS: dict[str, tuple[str | int, ...]] = {
    'ring_system.features': ('features', 0),
    'ring_system.features.orbit': ('features', 0, 'orbit'),
    'ring_system.features.orbit.modes': ('features', 0, 'orbit', 'modes', 0),
    'ring_system.features.orbit.edge_wave': ('features', 0, 'orbit', 'edge_wave'),
    'ring_system.features.orbit_error': ('features', 0, 'orbit_error'),
    'ring_system.features.orbit_error.extra_modes': (
        'features',
        0,
        'orbit_error',
        'extra_modes',
        0,
    ),
    'ring_system.features.orbit_error.edge_wave': ('features', 0, 'orbit_error', 'edge_wave'),
    'ring_system.features.shape_error': ('features', 0, 'shape_error'),
    'ring_system.features.shape_error.profile_errors': (
        'features',
        1,
        'shape_error',
        'profile_errors',
        0,
    ),
    'ring_system.azimuthal.modulation': ('azimuthal', 'modulation'),
    'ring_system.azimuthal.spokes': ('azimuthal', 'spokes'),
    'ring_system.moonlets': ('moonlets', 0),
}

# The per-kind shape-key table, written out so the types are checked against
# the intended rules and not against the table read from them.
# 'one-of' marks a key of a group from which the kind sets exactly one: a band's outer edge is
# placed by its width or by its own outer orbit, and an envelope's shape is a Gaussian width or
# a profile.
_EXPECTED_KIND_TABLE: dict[str, dict[str, str]] = {
    'ringlet': {
        'width_km': 'one-of',
        'outer_orbit': 'one-of',
        'side': 'rejected',
        'wavelength_km': 'rejected',
        'density_wave_damping_km': 'rejected',
        'fwhm_km': 'rejected',
        'profile': 'rejected',
    },
    'gap': {
        'width_km': 'one-of',
        'outer_orbit': 'one-of',
        'side': 'rejected',
        'wavelength_km': 'rejected',
        'density_wave_damping_km': 'rejected',
        'fwhm_km': 'rejected',
        'profile': 'rejected',
    },
    'edge': {
        'width_km': 'rejected',
        'outer_orbit': 'rejected',
        'side': 'optional',
        'wavelength_km': 'rejected',
        'density_wave_damping_km': 'rejected',
        'fwhm_km': 'rejected',
        'profile': 'rejected',
    },
    'ramp': {
        'width_km': 'required',
        'outer_orbit': 'rejected',
        'side': 'optional',
        'wavelength_km': 'rejected',
        'density_wave_damping_km': 'rejected',
        'fwhm_km': 'rejected',
        'profile': 'rejected',
    },
    'wave': {
        'width_km': 'rejected',
        'outer_orbit': 'rejected',
        'side': 'rejected',
        'wavelength_km': 'required',
        'density_wave_damping_km': 'required',
        'fwhm_km': 'rejected',
        'profile': 'rejected',
    },
    'envelope': {
        'width_km': 'rejected',
        'outer_orbit': 'rejected',
        'side': 'rejected',
        'wavelength_km': 'rejected',
        'density_wave_damping_km': 'rejected',
        'fwhm_km': 'one-of',
        'profile': 'one-of',
    },
}
_EXPECTED_SIDE_DEFAULTS: dict[str, str] = {'edge': 'in', 'ramp': 'out'}


def _feature(kind: str) -> dict[str, Any]:
    """A feature of ``kind`` carrying exactly the shape keys the kind requires."""
    values = {
        'width_km': 8.0,
        'wavelength_km': 6.0,
        'density_wave_damping_km': 12.0,
        'fwhm_km': 8.0,
    }
    feature: dict[str, Any] = {
        'name': 'F1',
        'kind': kind,
        'tau': 1.0,
        'orbit': {'a_km': 40.0},
    }
    for key, rule in _EXPECTED_KIND_TABLE[kind].items():
        if rule == 'required' or (rule == 'one-of' and key in ('width_km', 'fwhm_km')):
            feature[key] = values[key]
    return feature


def _scene(ring_system: dict[str, Any]) -> dict[str, Any]:
    """A minimal scene around ``ring_system``."""
    return ring_frame_scene(size=128, seed=7, ring_system={'range_km': 1.0e6, **ring_system})


def _full_scene() -> dict[str, Any]:
    """A valid scene whose ring system carries every block in :data:`_BLOCK_PATHS`."""
    feature = _feature('ringlet')
    feature['orbit'] = {
        'a_km': 40.0,
        'ae_km': 1.0,
        'long_peri_deg': 10.0,
        'rate_peri_deg_per_day': 0.5,
        'modes': [{'m': 2, 'amp_km': 1.5, 'peri_deg': 30.0}],
        'edge_wave': {
            'amp_km': 1.0,
            'wavelength_km': 8.0,
            'edge_wave_damping_deg': 30.0,
            'lam0_deg': 90.0,
        },
    }
    feature['orbit_error'] = {
        'delta_a_km': 0.5,
        'extra_modes': [{'m': 7, 'amp_km': 0.5, 'peri_deg': 20.0}],
        'edge_wave': {'amp_km': 0.5, 'wavelength_km': 9.0, 'edge_wave_damping_deg': 40.0},
    }
    feature['shape_error'] = {'delta_width_km': 1.0}
    envelope: dict[str, Any] = {
        'name': 'E1',
        'kind': 'envelope',
        'tau': 1.0,
        'orbit': {'a_km': 20.0},
        'profile': [{'offset_km': -5.0, 'level': 0.0}, {'offset_km': 5.0, 'level': 1.0}],
        'shape_error': {'profile_errors': [{'delta_offset_km': -1.0}, {'delta_level': 0.1}]},
    }
    return _scene(
        {
            'geometry': {'opening_deg_obs': 30.0},
            'features': [feature, envelope],
            'azimuthal': {
                'modulation': {'amplitude': 0.2, 'm': 2, 'brightness_peak_longitude_deg': 30.0},
                'spokes': {
                    'count': 3,
                    'r_inner_km': 30.0,
                    'r_outer_km': 50.0,
                    'contrast': -0.5,
                    'width_deg': 10.0,
                },
            },
            'moonlets': [{'a_km': 45.0, 'lam_deg': 10.0, 'amplitude': 0.3}],
        }
    )


def _block(scene: dict[str, Any], block: str) -> dict[str, Any]:
    """The mapping at ``block``'s path in a scene built by :func:`_full_scene`."""
    node: Any = scene['ring_system']
    for step in _BLOCK_PATHS[block]:
        node = node[step]
    assert isinstance(node, dict)
    return node


def test_the_full_scene_validates() -> None:
    """The scene the block tests start from is valid."""
    scene = _full_scene()
    assert validate_sim_params(scene) is scene


def test_an_m_mode_refuses_the_mode_1_longitude_key() -> None:
    """A mode's phase is peri_deg; mode 1's long_peri_deg is not a mode key.

    The two longitudes differ: only mode 1's precesses, takes the planted
    delta_long_peri_deg, and has a declared sigma.
    """
    scene = _full_scene()
    mode = _block(scene, 'ring_system.features.orbit.modes')
    mode['long_peri_deg'] = mode.pop('peri_deg')
    with pytest.raises(
        SimSceneValidationError, match=re.escape("modes[0]: unknown keys: ['long_peri_deg']")
    ):
        validate_sim_params(scene)


@pytest.mark.parametrize('block', list(_UNIT_KEYS))
def test_each_length_and_angle_key_names_its_unit(block: str) -> None:
    """Each block's type declares each unit-named length and angle key."""
    assert _UNIT_KEYS[block] - _INVENTORIES[block] == set()


def test_ring_key_description_reads_the_description_table() -> None:
    """A key's description is the one the table records for it."""
    assert ring_key_description(
        'ring_system.features.orbit.edge_wave', 'edge_wave_damping_deg'
    ) == ('the azimuthal e-folding length, in degrees of downstream longitude')


def test_ring_key_description_refuses_an_undescribed_key() -> None:
    """A key outside the description table raises KeyError naming it."""
    with pytest.raises(KeyError, match=r'ring_system\.features\.orbit\.modes\.m '):
        ring_key_description('ring_system.features.orbit.modes', 'm')


@pytest.mark.parametrize('block', list(RING_KEY_DESCRIPTIONS))
def test_every_described_key_is_in_its_block_inventory(block: str) -> None:
    """The description table describes only keys the block's type declares."""
    assert set(RING_KEY_DESCRIPTIONS[block]) - _INVENTORIES[block] == set()


# ---------------------------------------------------------------------------
# The per-kind shape-key table
# ---------------------------------------------------------------------------

_KIND_KEY_CASES = [(kind, key) for kind, rules in _EXPECTED_KIND_TABLE.items() for key in rules]


def _shape_value(key: str) -> Any:
    """A valid value for shape key ``key``."""
    if key == 'outer_orbit':
        return {'a_km': 50.0}
    if key == 'profile':
        return [{'offset_km': -5.0, 'level': 0.0}, {'offset_km': 5.0, 'level': 1.0}]
    return 'out' if key == 'side' else 5.0


def test_the_schema_kind_table_is_the_expected_table() -> None:
    """RING_KIND_SHAPE_KEYS lists each kind's required and optional keys, and nothing else."""
    expected = {
        kind: {
            key: 'optional' if rule == 'one-of' else rule
            for key, rule in rules.items()
            if rule != 'rejected'
        }
        for kind, rules in _EXPECTED_KIND_TABLE.items()
    }
    assert expected == RING_KIND_SHAPE_KEYS


def test_the_kind_literal_is_the_union_members_tags() -> None:
    """RING_FEATURE_KINDS, which the Literal gives, lists the kind tags of the members."""
    assert tuple(RING_KIND_SHAPE_KEYS) == RING_FEATURE_KINDS


def test_the_shape_keys_are_the_table_columns() -> None:
    """RING_SHAPE_KEYS names exactly the keys the expected table rules on."""
    assert set(RING_SHAPE_KEYS) == set(_EXPECTED_KIND_TABLE['ringlet'])


def test_the_side_defaults_are_the_expected_defaults() -> None:
    """An edge defaults to side 'in' and a ramp to side 'out'."""
    assert _EXPECTED_SIDE_DEFAULTS == RING_SIDE_DEFAULTS


@pytest.mark.parametrize('kind', list(_EXPECTED_KIND_TABLE))
def test_a_feature_with_its_required_shape_keys_validates(kind: str) -> None:
    """Each kind validates with exactly its required shape keys."""
    scene = _scene({'geometry': {'opening_deg_obs': 30.0}})
    scene['ring_system']['features'] = [_feature(kind)]
    assert validate_sim_params(scene) is scene


@pytest.mark.parametrize(
    ('kind', 'key'), _KIND_KEY_CASES, ids=[f'{k}-{s}' for k, s in _KIND_KEY_CASES]
)
def test_the_validator_enforces_the_kind_shape_table(kind: str, key: str) -> None:
    """Required keys must be present, rejected keys must be absent, optional keys may be either."""
    scene = _scene({'geometry': {'opening_deg_obs': 30.0}, 'range_km': 1.0e6})
    feature = _feature(kind)
    scene['ring_system']['features'] = [feature]
    rule = _EXPECTED_KIND_TABLE[kind][key]
    if rule == 'required':
        del feature[key]
        with pytest.raises(
            SimSceneValidationError,
            match=re.escape(f"ring_system.features[0]: missing required keys: ['{key}']"),
        ):
            validate_sim_params(scene)
    elif rule == 'optional':
        feature[key] = _shape_value(key)
        assert validate_sim_params(scene) is scene
    elif rule == 'one-of':
        feature.pop('width_km', None)
        feature.pop('fwhm_km', None)
        feature[key] = _shape_value(key)
        assert validate_sim_params(scene) is scene
    else:
        feature[key] = _shape_value(key)
        with pytest.raises(
            SimSceneValidationError,
            match=re.escape(f"ring_system.features[0]: unknown keys: ['{key}']"),
        ):
            validate_sim_params(scene)


def test_every_side_default_belongs_to_a_kind_that_takes_side() -> None:
    """A side default exists exactly for the kinds that take side."""
    takers = {kind for kind, rules in RING_KIND_SHAPE_KEYS.items() if 'side' in rules}
    assert set(RING_SIDE_DEFAULTS) == takers


def _expected_table_rows() -> list[list[str]]:
    """The per-kind table's rows as whitespace-separated tokens."""
    kinds = list(_EXPECTED_KIND_TABLE)
    rows = [['key', *kinds]]
    for key in _EXPECTED_KIND_TABLE['ringlet']:
        rows.append([key, *(_EXPECTED_KIND_TABLE[kind][key] for kind in kinds)])
    rows.append(['default', 'side', *(_EXPECTED_SIDE_DEFAULTS.get(kind, 'n/a') for kind in kinds)])
    return rows


@pytest.mark.parametrize('path', [_DEV_GUIDE, _SCENE_README], ids=['dev_guide', 'scene_readme'])
def test_the_documented_kind_table_is_the_expected_table(path: Path) -> None:
    """The developer guide and the scene README carry the expected per-kind table."""
    lines = [line.replace('``', '').split() for line in path.read_text().splitlines()]
    for row in _expected_table_rows():
        assert row in lines, f'{path.name} is missing the per-kind table row {row}'


# Each pixel-unit ring length key an earlier schema took, and the block that took it.
_PIXEL_KEYS: list[tuple[str, str]] = [
    ('ring_system.features', 'width_px'),
    ('ring_system.features', 'wavelength_px'),
    ('ring_system.features', 'density_wave_damping_px'),
    ('ring_system.features', 'fwhm_px'),
    ('ring_system.features.orbit', 'a_px'),
    ('ring_system.features.orbit', 'ae_px'),
    ('ring_system.features.orbit.modes', 'amp_px'),
    ('ring_system.features.orbit.edge_wave', 'amp_px'),
    ('ring_system.features.orbit.edge_wave', 'wavelength_px'),
    ('ring_system.features.orbit_error', 'delta_a_px'),
    ('ring_system.features.orbit_error', 'delta_ae_px'),
    ('ring_system.features.orbit_error.extra_modes', 'amp_px'),
    ('ring_system.features.orbit_error.edge_wave', 'amp_px'),
    ('ring_system.features.orbit_error.edge_wave', 'wavelength_px'),
    ('ring_system.features.shape_error', 'delta_width_px'),
    ('ring_system.features.shape_error', 'delta_fwhm_px'),
    ('ring_system.features.shape_error.profile_errors', 'delta_offset_px'),
    ('ring_system.azimuthal.spokes', 'r_inner_px'),
    ('ring_system.azimuthal.spokes', 'r_outer_px'),
    ('ring_system.moonlets', 'a_px'),
    ('ring_system.moonlets', 'radius_px'),
]


@pytest.mark.parametrize(
    ('block', 'key'), _PIXEL_KEYS, ids=[f'{b.rsplit(".", 1)[-1]}-{k}' for b, k in _PIXEL_KEYS]
)
def test_a_ring_length_in_pixels_is_refused_as_an_unknown_key(block: str, key: str) -> None:
    """A ring length key ending in _px is not a ring key: the block refuses it."""
    scene = _full_scene()
    _block(scene, block)[key] = 1.0
    with pytest.raises(SimSceneValidationError, match=re.escape(f"unknown keys: ['{key}']")):
        validate_sim_params(scene)


_STRUCTURE_PIXEL_KEYS = [
    ('kinks', {'lam_deg': 10.0, 'fwhm_deg': 5.0, 'amp_px': 1.0}),
    ('kink_population', {'count': 2, 'fwhm_deg': [2.0, 6.0], 'amp_px': [-1.0, 1.0]}),
]


@pytest.mark.parametrize(
    ('name', 'entry'), _STRUCTURE_PIXEL_KEYS, ids=[name for name, _ in _STRUCTURE_PIXEL_KEYS]
)
def test_a_kink_amplitude_in_pixels_is_refused_as_an_unknown_key(
    name: str, entry: dict[str, Any]
) -> None:
    """A kink or a kink population with amp_px is refused: the key is amp_km."""
    structure = {name: [entry] if name == 'kinks' else entry}
    scene = _structure_scene('ringlet', structure)
    with pytest.raises(SimSceneValidationError, match=re.escape("unknown keys: ['amp_px']")):
        validate_sim_params(scene)


def test_a_profile_offset_in_pixels_is_refused_as_an_unknown_key() -> None:
    """An envelope sample with offset_px is refused: the key is offset_km."""
    profile = [{'offset_px': -5.0, 'level': 0.0}, {'offset_px': 5.0, 'level': 1.0}]
    scene = _scene({'geometry': {'opening_deg_obs': 30.0}})
    scene['ring_system']['features'] = [
        {'name': 'E', 'kind': 'envelope', 'tau': 1.0, 'orbit': {'a_km': 20.0}, 'profile': profile}
    ]
    with pytest.raises(SimSceneValidationError, match=re.escape("unknown keys: ['offset_px']")):
        validate_sim_params(scene)


def test_a_declared_sigma_in_pixels_is_refused_as_an_unknown_key() -> None:
    """A declared orbit sigma with sigma_a_px is refused: the key is sigma_a_km."""
    feature = _feature('ringlet')
    feature['declared_orbit_sigma'] = {'sigma_a_px': 0.5}
    scene = _scene({'geometry': {'opening_deg_obs': 30.0}})
    scene['ring_system']['features'] = [feature]
    with pytest.raises(SimSceneValidationError, match=re.escape("unknown keys: ['sigma_a_px']")):
        validate_sim_params(scene)


def test_a_propeller_width_in_pixels_is_refused_as_an_unknown_key() -> None:
    """A moonlet propeller with width_px is refused: the key is width_km."""
    scene = _full_scene()
    moonlet = _block(scene, 'ring_system.moonlets')
    moonlet['propeller'] = {'length_deg': 10.0, 'width_px': 2.0, 'contrast': 0.5}
    with pytest.raises(SimSceneValidationError, match=re.escape("unknown keys: ['width_px']")):
        validate_sim_params(scene)


def test_a_ring_length_in_km_is_accepted_in_every_block() -> None:
    """The full scene states a km key in each block, and it validates."""
    scene = _full_scene()
    moonlet = _block(scene, 'ring_system.moonlets')
    moonlet['radius_km'] = 2.0
    moonlet['propeller'] = {'length_deg': 10.0, 'width_km': 2.0, 'contrast': 0.5}
    assert validate_sim_params(scene) is scene


def test_an_m_mode_takes_m_of_at_most_90() -> None:
    """orbit.modes refuses m = 91: the catalog's modes above 90 are inclination modes."""
    scene = _full_scene()
    _block(scene, 'ring_system.features.orbit.modes')['m'] = 91
    with pytest.raises(SimSceneValidationError, match=r'modes\[0\]\.m: expected an integer'):
        validate_sim_params(scene)


def test_a_band_without_its_outer_edge_is_refused() -> None:
    """A ringlet that sets neither its width nor its outer orbit is refused."""
    scene = _scene({'geometry': {'opening_deg_obs': 30.0}})
    feature = _feature('ringlet')
    del feature['width_km']
    scene['ring_system']['features'] = [feature]
    with pytest.raises(
        SimSceneValidationError, match='sets exactly one of width_km and outer_orbit'
    ):
        validate_sim_params(scene)


def test_a_ring_system_without_its_range_is_refused() -> None:
    """A ring system is refused when it leaves range_km out: its lengths are km."""
    scene = _scene({'geometry': {'opening_deg_obs': 30.0}})
    del scene['ring_system']['range_km']
    scene['ring_system']['features'] = [_feature('ringlet')]
    with pytest.raises(SimSceneValidationError, match=r"missing required keys: \['range_km'\]"):
        validate_sim_params(scene)


def _structure_scene(kind: str, structure: dict[str, Any], **feature_keys: Any) -> dict[str, Any]:
    """A scene whose one feature of ``kind`` carries ``structure``."""
    scene = _scene({'geometry': {'opening_deg_obs': 30.0}, 'range_km': 1.0e6})
    feature = _feature(kind)
    feature.update(feature_keys)
    feature['structure'] = structure
    scene['ring_system']['features'] = [feature]
    return scene


@pytest.mark.parametrize('kind', ['edge', 'wave'])
@pytest.mark.parametrize(
    'structure',
    [
        {'lon_start_deg': 10.0, 'lon_end_deg': 90.0},
        {'clumps': [{'lam_deg': 10.0, 'fwhm_deg': 5.0, 'tau_gain': 1.0}]},
        {'clump_population': {'count': 5, 'fwhm_deg': [2.0, 6.0], 'tau_gain': [0.0, 1.0]}},
    ],
    ids=['arc', 'clump', 'clump_population'],
)
def test_an_arc_or_clump_on_an_edge_or_a_wave_is_refused(
    kind: str, structure: dict[str, Any]
) -> None:
    """An arc or a clump cannot select a part of an edge or a wave."""
    with pytest.raises(
        SimSceneValidationError, match=f'on a {kind}, a single edge or a wave train'
    ):
        validate_sim_params(_structure_scene(kind, structure))


@pytest.mark.parametrize('kind', ['edge', 'wave'])
def test_a_kink_and_a_brightness_modulation_are_accepted_on_an_edge_or_a_wave(kind: str) -> None:
    """Kinks and brightness variation apply to one edge, so they validate."""
    structure = {
        'kinks': [{'lam_deg': 10.0, 'fwhm_deg': 5.0, 'amp_km': 1.0}],
        'kink_population': {'count': 5, 'fwhm_deg': [2.0, 6.0], 'amp_km': [-1.0, 1.0]},
        'azimuthal': {'modulation': {'amplitude': 0.2}},
    }
    scene = _structure_scene(kind, structure)
    assert validate_sim_params(scene) is scene


def test_a_brightness_modulation_on_a_gap_is_refused() -> None:
    """A gap only removes optical depth, so it refuses a brightness variation."""
    structure = {'azimuthal': {'modulation': {'amplitude': 0.2}}}
    with pytest.raises(SimSceneValidationError, match='sets azimuthal on a gap'):
        validate_sim_params(_structure_scene('gap', structure))


def test_an_arc_clumps_and_kinks_are_accepted_on_a_gap() -> None:
    """A gap takes an arc, clumps, and kinks; each changes where the gap empties the sheet."""
    structure = {
        'lon_start_deg': 10.0,
        'lon_end_deg': 90.0,
        'clumps': [{'lam_deg': 10.0, 'fwhm_deg': 5.0, 'tau_gain': 1.0}],
        'kinks': [{'lam_deg': 10.0, 'fwhm_deg': 5.0, 'amp_km': 1.0}],
    }
    scene = _structure_scene('gap', structure)
    assert validate_sim_params(scene) is scene


def test_one_end_of_an_arc_is_refused() -> None:
    """An arc needs both its start and its end."""
    scene = _structure_scene('ringlet', {'lon_start_deg': 10.0})
    with pytest.raises(SimSceneValidationError, match='sets one end of the arc'):
        validate_sim_params(scene)


@pytest.mark.parametrize(
    ('start', 'end'),
    [(0.0, 360.0), (0.0, -1e-15)],
    ids=['whole', 'rounds-onto-360'],
)
def test_an_arc_of_the_whole_ring_is_refused(start: float, end: float) -> None:
    """An arc whose ends reduce to a span of 0 or 360 degrees is not an arc."""
    scene = _structure_scene('ringlet', {'lon_start_deg': start, 'lon_end_deg': end})
    with pytest.raises(SimSceneValidationError, match='an arc of 0 or 360 degrees'):
        validate_sim_params(scene)


def test_an_arc_with_huge_ends_has_the_span_of_the_reduced_ends() -> None:
    """Ends of -1e308 and 1e308 reduce to 64 and 296 degrees, an arc of 232 degrees."""
    scene = _structure_scene('ringlet', {'lon_start_deg': -1e308, 'lon_end_deg': 1e308})
    assert validate_sim_params(scene) is scene
    assert RingFeatureStructure(lon_start_deg=-1e308, lon_end_deg=1e308).arc_span_deg == 232.0


def test_an_arc_that_wraps_through_360_degrees_is_accepted() -> None:
    """An arc from 300 to 60 degrees spans 120 degrees and validates."""
    scene = _structure_scene('ringlet', {'lon_start_deg': 300.0, 'lon_end_deg': 60.0})
    assert validate_sim_params(scene) is scene


def test_a_taper_without_an_arc_is_refused() -> None:
    """A taper has an arc's ends to ramp."""
    scene = _structure_scene('ringlet', {'lon_taper_deg': 5.0})
    with pytest.raises(SimSceneValidationError, match='does not set an arc'):
        validate_sim_params(scene)


def test_tapers_longer_than_the_arc_are_refused() -> None:
    """Two tapers of 50 degrees do not fit in an arc of 80."""
    structure = {'lon_start_deg': 0.0, 'lon_end_deg': 80.0, 'lon_taper_deg': 50.0}
    with pytest.raises(SimSceneValidationError, match=r'more than fits in the 80\.0 degree arc'):
        validate_sim_params(_structure_scene('ringlet', structure))


def test_a_clump_gain_below_minus_one_is_refused() -> None:
    """A gain under -1 would make a lone clump's optical depth negative."""
    structure = {'clumps': [{'lam_deg': 0.0, 'fwhm_deg': 10.0, 'tau_gain': -1.5}]}
    with pytest.raises(SimSceneValidationError, match='tau_gain'):
        validate_sim_params(_structure_scene('ringlet', structure))


@pytest.mark.parametrize(
    ('key', 'item'),
    [
        ('clumps', {'lam_deg': 0.0, 'fwhm_deg': 1e-323, 'tau_gain': 1.0}),
        ('kinks', {'lam_deg': 0.0, 'fwhm_deg': 1e-323, 'amp_km': 1.0}),
    ],
)
def test_a_width_that_underflows_to_zero_sigma_is_refused(key: str, item: dict[str, Any]) -> None:
    """A clump or kink width whose Gaussian sigma underflows to zero is refused."""
    scene = _structure_scene('ringlet', {key: [item]})
    with pytest.raises(SimSceneValidationError, match='underflows to zero'):
        validate_sim_params(scene)


def test_a_kink_that_moves_the_orbit_below_zero_radius_is_refused() -> None:
    """A band from 20 to 24 km with a kink of -30 km draws the orbit at -10 km at 90 degrees."""
    kink = {'lam_deg': 90.0, 'fwhm_deg': 30.0, 'amp_km': -30.0}
    scene = _structure_scene('ringlet', {'kinks': [kink]}, orbit={'a_km': 20.0}, width_km=4.0)
    with pytest.raises(SimSceneValidationError, match=r'orbit to a radius of -[0-9.]+ km at'):
        validate_sim_params(scene)


def test_a_kink_that_keeps_the_orbit_positive_is_accepted() -> None:
    """An inward kink of 3 km on the same band leaves it at 17 km."""
    kink = {'lam_deg': 90.0, 'fwhm_deg': 30.0, 'amp_km': -3.0}
    scene = _structure_scene('ringlet', {'kinks': [kink]}, orbit={'a_km': 20.0}, width_km=4.0)
    assert validate_sim_params(scene) is scene


def _breathing_orbit(peri_deg: float) -> dict[str, Any]:
    """A 20 km orbit with a breathing mode of 15 km, which sets the radius to 20 - 15 cos(peri)."""
    return {'a_km': 20.0, 'modes': [{'m': 0, 'amp_km': 15.0, 'peri_deg': peri_deg}]}


def test_a_kink_that_goes_negative_on_a_breathing_mode_is_refused() -> None:
    """A mode that draws the orbit at 5 km and a kink of -6 km leave it at -1 km."""
    kink = {'lam_deg': 90.0, 'fwhm_deg': 30.0, 'amp_km': -6.0}
    scene = _structure_scene(
        'ringlet', {'kinks': [kink]}, orbit=_breathing_orbit(0.0), width_km=4.0
    )
    with pytest.raises(SimSceneValidationError, match=r'orbit to a radius of -[0-9.]+ km at'):
        validate_sim_params(scene)


def test_a_kink_on_a_breathing_mode_at_the_opposite_phase_is_accepted() -> None:
    """The same mode at the opposite phase draws the orbit at 35 km, and the kink leaves 29 km."""
    kink = {'lam_deg': 90.0, 'fwhm_deg': 30.0, 'amp_km': -6.0}
    scene = _structure_scene(
        'ringlet', {'kinks': [kink]}, orbit=_breathing_orbit(180.0), width_km=4.0
    )
    assert validate_sim_params(scene) is scene


def test_two_overlapping_narrow_kinks_between_whole_degrees_are_refused() -> None:
    """Two kinks of -6.5 km at 10.4 and 10.6 degrees leave 0.25 km at each center, -0.9 between."""
    kinks = [
        {'lam_deg': 10.4, 'fwhm_deg': 0.4, 'amp_km': -6.5},
        {'lam_deg': 10.6, 'fwhm_deg': 0.4, 'amp_km': -6.5},
    ]
    scene = _structure_scene('ringlet', {'kinks': kinks}, orbit={'a_km': 10.0}, width_km=4.0)
    with pytest.raises(SimSceneValidationError, match=r'orbit to a radius of -[0-9.]+ km at'):
        validate_sim_params(scene)


def _precessing_scene(time_sec: float) -> dict[str, Any]:
    """An orbit whose pericenter turns 1 degree a day, with an inward kink at 90 degrees.

    The kink is -13 km.  At the ring epoch the orbit is 16.8 km at 90 degrees, and after 90
    days its pericenter is there and it is 12 km.
    """
    orbit = {'a_km': 20.0, 'ae_km': 8.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 1.0}
    kink = {'lam_deg': 90.0, 'fwhm_deg': 30.0, 'amp_km': -13.0}
    scene = _structure_scene('ringlet', {'kinks': [kink]}, orbit=orbit, width_km=4.0)
    scene['time'] = time_sec
    return scene


def test_a_kink_that_goes_negative_only_at_the_scene_time_is_refused() -> None:
    """After 90 days the precessing orbit's pericenter reaches the kink, and the radius is -1 km."""
    with pytest.raises(SimSceneValidationError, match=r'orbit to a radius of -[0-9.]+ km at'):
        validate_sim_params(_precessing_scene(90.0 * 86400.0))


def test_a_kink_on_a_precessing_orbit_is_accepted_at_the_ring_epoch() -> None:
    """At the ring epoch the same orbit is 16.8 km at the kink, which leaves 3.8 km."""
    scene = _precessing_scene(0.0)
    assert validate_sim_params(scene) is scene


@pytest.mark.parametrize(('m', 'valid'), [(0, False), (1, True)])
def test_a_brightness_modulation_takes_m_of_at_least_1(m: int, valid: bool) -> None:
    """azimuthal.modulation accepts m = 1 (one bright arc) and refuses m = 0."""
    scene = _full_scene()
    _block(scene, 'ring_system.azimuthal.modulation')['m'] = m
    if valid:
        assert validate_sim_params(scene) is scene
        return
    with pytest.raises(
        SimSceneValidationError, match=r'modulation\.m: expected a positive integer, got 0'
    ):
        validate_sim_params(scene)


def test_a_spoke_band_needs_its_outer_radius_beyond_its_inner_one() -> None:
    """azimuthal.spokes refuses an outer radius that does not exceed the inner one."""
    scene = _full_scene()
    _block(scene, 'ring_system.azimuthal.spokes')['r_outer_km'] = 30.0
    with pytest.raises(
        SimSceneValidationError,
        match=r'spokes\.r_outer_km: must exceed r_inner_km; got 30\.0\.\.30\.0',
    ):
        validate_sim_params(scene)


_BLOCK_LABELS: dict[str, str] = {
    'ring_system.features': 'ring_system.features[0]',
    'ring_system.features.orbit': 'ring_system.features[0].orbit',
    'ring_system.features.orbit.modes': 'ring_system.features[0].orbit.modes[0]',
    'ring_system.features.orbit.edge_wave': 'ring_system.features[0].orbit.edge_wave',
    'ring_system.features.orbit_error': 'ring_system.features[0].orbit_error',
    'ring_system.features.orbit_error.extra_modes': (
        'ring_system.features[0].orbit_error.extra_modes[0]'
    ),
    'ring_system.features.orbit_error.edge_wave': 'ring_system.features[0].orbit_error.edge_wave',
    'ring_system.features.shape_error': 'ring_system.features[0].shape_error',
    'ring_system.features.shape_error.profile_errors': (
        'ring_system.features[1].shape_error.profile_errors[0]'
    ),
    'ring_system.azimuthal.modulation': 'ring_system.azimuthal.modulation',
    'ring_system.azimuthal.spokes': 'ring_system.azimuthal.spokes',
    'ring_system.moonlets': 'ring_system.moonlets[0]',
}


@pytest.mark.parametrize('block', list(_BLOCK_PATHS))
def test_every_ring_block_refuses_a_key_it_does_not_take(block: str) -> None:
    """Every mapping in the ring system accepts only its own keys.

    Parameters:
        block: A key of :data:`_BLOCK_PATHS` naming the mapping to extend.
    """
    scene = _full_scene()
    _block(scene, block)['not_a_key'] = 1.0
    message = f"sim_params: {_BLOCK_LABELS[block]}: unknown keys: ['not_a_key']"
    with pytest.raises(SimSceneValidationError, match=f'^{re.escape(message)}$'):
        validate_sim_params(scene)


def _band_scene(
    inner: dict[str, float], outer: dict[str, float], orbit_error: dict[str, float] | None
) -> dict[str, Any]:
    """A scene with one ringlet band between the ``inner`` and ``outer`` orbits."""
    feature: dict[str, Any] = {
        'name': 'BAND',
        'kind': 'ringlet',
        'tau': 1.0,
        'orbit': inner,
        'outer_orbit': outer,
    }
    if orbit_error is not None:
        feature['orbit_error'] = orbit_error
    return _scene({'geometry': {'opening_deg_obs': 30.0}, 'features': [feature]})


def test_an_outer_orbit_crossing_the_inner_one_is_refused() -> None:
    """A band whose drawn outer orbit crosses its inner orbit is refused, naming the band."""
    scene = _band_scene(
        {'a_km': 20.0, 'ae_km': 1.0},
        {'a_km': 24.0, 'ae_km': 10.0},
        {'delta_ae_km': 1.0},
    )
    with pytest.raises(
        SimSceneValidationError,
        match=r"outer orbit inside its inner orbit: the band 'BAND' is -5 km wide",
    ):
        validate_sim_params(scene)


def test_an_outer_orbit_clear_of_the_inner_one_validates() -> None:
    """A band whose outer orbit stays outside its inner orbit validates."""
    scene = _band_scene(
        {'a_km': 20.0, 'ae_km': 1.0},
        {'a_km': 24.0, 'ae_km': 2.0},
        {'delta_ae_km': 1.0},
    )
    assert validate_sim_params(scene) is scene


def test_a_band_that_clears_without_an_orbit_error_validates() -> None:
    """A band with opposed apsides that clears with no orbit error validates."""
    scene = _band_scene(
        {'a_km': 20.0, 'ae_km': 0.5, 'long_peri_deg': 0.0},
        {'a_km': 21.0, 'ae_km': 0.0, 'long_peri_deg': 180.0},
        None,
    )
    assert validate_sim_params(scene) is scene


def test_an_orbit_error_that_makes_a_clear_band_cross_is_refused() -> None:
    """An eccentricity error that grows both orbits makes a clear band cross, so it is refused."""
    scene = _band_scene(
        {'a_km': 20.0, 'ae_km': 0.5, 'long_peri_deg': 0.0},
        {'a_km': 21.0, 'ae_km': 0.0, 'long_peri_deg': 180.0},
        {'delta_ae_km': 0.5},
    )
    with pytest.raises(
        SimSceneValidationError,
        match=r"outer orbit inside its inner orbit: the band 'BAND' is -0\.5 km wide",
    ):
        validate_sim_params(scene)


@pytest.mark.parametrize(
    ('kind', 'extra'), [('edge', {'side': 'out'}), ('wave', {}), ('ramp', {'side': 'in'})]
)
def test_an_outer_edge_uncertainty_on_a_one_edged_feature_is_refused(
    kind: str, extra: dict[str, str]
) -> None:
    """A feature with no outer edge has nothing to declare an outer uncertainty for."""
    feature = _feature(kind)
    feature.update(extra)
    feature['declared_orbit_sigma'] = {'outer_orbit': {'sigma_a_km': 0.5}}
    scene = _scene({'geometry': {'opening_deg_obs': 30.0}, 'features': [feature]})
    with pytest.raises(
        SimSceneValidationError, match=f'outer edge, which this {kind} does not have'
    ):
        validate_sim_params(scene)
