"""A key a scene leaves out renders exactly as its declared default.

Each typed scene key that declares one default value is tested the same way.  A base
scene sets every such key to a value other than its default, so the render reads each
of them.  The test then renders the base with the key left out and with the key set to
its declared default, and the two frames, and the star records the render makes, must
match to the last bit.  It also checks that the base value renders differently from the
default, so a key the render ignores cannot pass.  Some defaults are constants that the
renderer imports from the scene types; the rest are values the renderer writes where it
reads the key, and this test is what holds those to the declarations.  The keys of a body's
``nav_override`` are left out: the renderer never reads them, and they are the body's
own idealized keys, which the test covers on the body.  So are a ring feature's
``navigable`` and ``declared_orbit_sigma``, which only the navigator reads, and a body's
``navigable``, which the boundary filter reads and the frame does not.  A key every
ring feature kind shares is declared once, so it is tested on the first kind; each other
kind is tested on the keys of its own.
"""

import copy
import dataclasses
from typing import Any, get_args, get_type_hints

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import (
    disc_body,
    frame_scene,
    pixels_to_km,
    ring_frame_scene,
    ring_system_block,
    star_entry,
)

from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.scene.declare import declaration_of, declared_value, typed_blocks
from spindoctor.sim.scene.truth import Scene
from spindoctor.sim.scene.truth_body import Body
from spindoctor.sim.scene.truth_optics import OpticsSmear, OpticsStrayLight
from spindoctor.sim.scene.truth_ring import RingFeature
from spindoctor.support.types import NDArrayFloatType

# A key path into a scene: mapping keys, and 0 for the first entry of a list.
Path = tuple[str | int, ...]

# The range at which one ring-plane pixel spans 1 km, so a ring length in km is a length in
# pixels.  The base scene reads out at binning 2, and the wide-angle camera case below changes
# the camera, so each has its own.
_RING_RANGE_KM = 1.0 / resolve_frame_rad_per_px('coiss_nac', 1)
_BASE_RING_RANGE_KM = 1.0 / resolve_frame_rad_per_px('coiss_nac', 2)
_WAC_RING_RANGE_KM = 1.0 / resolve_frame_rad_per_px('coiss_wac', 2)

_RINGLET = {
    'name': 'P',
    'kind': 'ringlet',
    'tau': 2.0,
    'width_km': 4.0,
    'orbit': {'a_km': 20.0, 'ae_km': 3.0, 'long_peri_deg': 20.0, 'rate_peri_deg_per_day': 15.0},
}

# Every key with a declared default is set here to another value, and every key that
# decides whether such a key matters (a ghost's amplitude, a star in view) is on.
_BASE = ring_frame_scene(
    size=48,
    exposure_sec=0.1,
    time=864000.0,
    ring_epoch=345600.0,
    offset_v=1.3,
    offset_u=-0.7,
    offset_rotation_deg=3.0,
    star_catalog_scatter_px=0.4,
    star_smear=[1.5, -0.8],
    oversample=1,
    camera_projection='perspective',
    bodies=[disc_body(30.0, 18.0, 6.0, range_km=1.0e6)],
    stars=[
        star_entry(
            10.0,
            38.0,
            7.0,
            spectral_class='K5',
            navigable=False,
            catalog_error_v=0.4,
            catalog_error_u=-0.3,
            companion={'sep_px': 2.0, 'delta_mag': 1.0, 'angle_deg': 30.0},
            delta_mag=0.5,
        ),
        star_entry(40.0, 40.0, 8.0),
    ],
    ring_system=ring_system_block(24.0, 24.0, [_RINGLET], range_km=_BASE_RING_RANGE_KM),
    spk_error={'dv_px': 0.8, 'du_px': -0.6, 'reference_range_km': 1.0e6},
    optics={
        'psf': {
            'sigma_v': 1.0,
            'w': 0.2,
            'r0': 2.5,
            'n': 2.5,
            'jitter': {'sigma_px': 1.5, 'angle_deg': 30.0},
        },
        'smear': [{'dv_px': 1.5, 'du_px': 0.7, 'object_class': 'stars'}],
        'distortion': {'k1': 0.02, 'k2': 0.01, 'nonradial_rms_px': 0.3},
        'ghosts': [{'dv_px': 4.0, 'du_px': 3.0, 'amplitude': 0.1, 'defocus_sigma': 1.5}],
        'stray_light': {'amplitude': 0.05, 'direction_deg': 30.0, 'model': 'radial'},
    },
    detector={'binning': 2, 'star_color_mag_per_bv': 0.3},
    sky_counts={'a': -2.5, 'b': 0.4, 'density_factor': 3.0, 'diffuse_e_per_px': 5.0},
)

# The base of the artifacts block's switches: the camera's own physics on, and a
# stochastic loss whose lines the adversarial switch moves onto the body's limb.
_ARTIFACTS_BASE = frame_scene(
    size=48,
    bodies=[disc_body(24.0, 24.0, 10.0)],
    artifacts={
        'instrument_defaults': True,
        'adversarial': True,
        'missing_lines': {'expected_events': 3.0},
    },
)

# The spot or storm every surface-mark list of the body base holds.
_MARK = {'lat_deg': 10.0, 'lon_deg': 80.0, 'radius_deg': 15.0, 'albedo_factor': 0.5}

# The base of the body keys: one large ellipsoid that sets every ellipsoid key to a value
# other than its default, alone in its frame so every key it sets shows.
_BODY_BASE = frame_scene(
    size=64,
    oversample=1,
    sun={'illumination_angle': 30.0, 'phase_angle': 40.0},
    bodies=[
        {
            'name': 'B',
            'center_v': 32.0,
            'center_u': 32.0,
            'semi_a_km': 20.0,
            'range_km': 166000.0,
            'semi_b_km': 16.0,
            'semi_c_km': 14.0,
            'rotation_z': 20.0,
            'sub_observer_lat_deg': 15.0,
            'crater_fill': 0.5,
            'crater_min_radius': 0.08,
            'crater_max_radius': 0.2,
            'crater_power_law_exponent': 2.5,
            'crater_relief_scale': 0.8,
            'anti_aliasing': 0.5,
            'limb_relief_rms': 0.02,
            'limb_relief_corr_deg': 10.0,
            'limb_roughness_rms': 0.01,
            'photometric_law': 'minnaert',
            'minnaert_k': 0.8,
            'normal_albedo': 0.6,
            'opposition_surge': {'amplitude': 0.5, 'width_deg': 10.0},
            'albedo_texture': {'rms': 0.1, 'corr_km': 8.0, 'spots': [dict(_MARK)]},
            'disc_texture': {
                'band_amplitude': 0.2,
                'band_wavenumber': 5.0,
                'band_phase_deg': 30.0,
                'storms': [dict(_MARK, lon_deg=100.0)],
            },
            'transits': [
                {
                    'moon': {'dv_px': 3.0, 'du_px': -2.0, 'radius_km': 4.0, 'albedo_factor': 0.6},
                    'shadow': {'dv_px': -4.0, 'du_px': 5.0, 'radius_km': 3.0, 'darkness': 0.5},
                }
            ],
            'atmosphere': {
                'scale_height_km': 2.0,
                'tau_ref': 1.0,
                'ref_altitude_km': 1.0,
                'g': 0.3,
                'albedo': 0.4,
                'interior_ramp_amplitude': 0.05,
                'ns_asymmetry_amplitude': 0.1,
                'ns_falloff_ratio': 1.3,
                'axis_tilt_deg': 10.0,
                'sector_sharpness_gradient': 0.2,
            },
        }
    ],
)

# The keys of a ring feature that only the navigator reads: whether it is told about the
# feature, and the error bars it is told.  The render never reads them.
_NAVIGATOR_ONLY_FEATURE_KEYS = frozenset({'navigable', 'declared_orbit_sigma'})
# The body key that decides whether the navigator is told about the body, which leaves
# the frame unchanged.
_NAVIGATOR_ONLY_BODY_KEYS = frozenset({'navigable'})

# The base of the ring keys: a tilted, lit ring system that sets every ring key to a
# value other than its default, around a body just behind the ring plane's center, so
# that the plane's depth scale decides which side of the ring hides the body.  The
# ringlet carries every key the features share; the edge and the ramp each take a side
# other than their kind's default.
_RING_BASE = ring_frame_scene(
    size=64,
    oversample=1,
    time=864000.0,
    ring_epoch=345600.0,
    bodies=[disc_body(32.0, 32.0, 6.0, range_km=1.0e6 + 1000.0)],
    ring_system=ring_system_block(
        32.0,
        32.0,
        [
            {
                'name': 'R',
                'kind': 'ringlet',
                'tau': 0.5,
                'width_km': 3.0,
                'orbit': {
                    'a_km': 9.0,
                    'ae_km': 1.0,
                    'long_peri_deg': 20.0,
                    'rate_peri_deg_per_day': 15.0,
                    'modes': [
                        {'m': 3, 'amp_km': 0.8, 'peri_deg': 40.0, 'pattern_speed_deg_per_day': 30.0}
                    ],
                    'inclination_modes': [
                        {'m': 2, 'amp_km': 0.6, 'node_deg': 50.0, 'pattern_speed_deg_per_day': 20.0}
                    ],
                    'edge_wave': {
                        'amp_km': 0.8,
                        'wavelength_km': 6.0,
                        'edge_wave_damping_deg': 60.0,
                        'lam0_deg': 30.0,
                    },
                },
                'albedo': 0.8,
                'phase_g': 0.3,
                'orbit_error': {
                    'delta_a_km': 0.5,
                    'delta_ae_km': 0.3,
                    'delta_long_peri_deg': 10.0,
                    'extra_modes': [
                        {'m': 7, 'amp_km': 0.7, 'peri_deg': 25.0, 'pattern_speed_deg_per_day': 12.0}
                    ],
                },
                'shape_error': {'delta_tau': 0.2},
                'structure': {
                    'lon_start_deg': 20.0,
                    'lon_end_deg': 250.0,
                    'lon_taper_deg': 10.0,
                    'clumps': [{'lam_deg': 100.0, 'fwhm_deg': 20.0, 'tau_gain': 0.5}],
                    'kinks': [{'lam_deg': 150.0, 'fwhm_deg': 30.0, 'amp_km': 0.4}],
                    'azimuthal': {
                        'modulation': {
                            'amplitude': 0.3,
                            'm': 2,
                            'brightness_peak_longitude_deg': 40.0,
                        },
                        'spokes': {
                            'count': 2,
                            'r_inner_km': 6.0,
                            'r_outer_km': 12.0,
                            'contrast': 0.4,
                            'width_deg': 10.0,
                        },
                    },
                },
            },
            {'name': 'E', 'kind': 'edge', 'tau': 0.2, 'side': 'out', 'orbit': {'a_km': 24.0}},
            {
                'name': 'P',
                'kind': 'ramp',
                'tau': 0.4,
                'width_km': 4.0,
                'side': 'in',
                'orbit': {'a_km': 16.0},
            },
            {'name': 'G', 'kind': 'gap', 'tau': 0.1, 'width_km': 1.0, 'orbit': {'a_km': 20.0}},
            {
                'name': 'W',
                'kind': 'wave',
                'tau': 0.1,
                'wavelength_km': 2.0,
                'density_wave_damping_km': 4.0,
                'orbit': {'a_km': 5.0},
            },
            {
                'name': 'H',
                'kind': 'envelope',
                'tau': 0.1,
                'fwhm_km': 6.0,
                'orbit': {'a_km': 9.0},
            },
        ],
        opening_deg_obs=40.0,
        node_deg=20.0,
        range_km=_RING_RANGE_KM,
        azimuthal={
            'modulation': {'amplitude': 0.3, 'm': 2, 'brightness_peak_longitude_deg': 40.0},
        },
        moonlets=[{'a_km': 12.5, 'lam_deg': 100.0, 'amplitude': 0.6, 'radius_km': 2.0}],
    ),
)

# A mesh body, which the mesh keys need: the body base's geometry, drawn
# from a mesh.
_MESH_BODY = {
    'name': 'B',
    'center_v': 32.0,
    'center_u': 32.0,
    'semi_a_km': 20.0,
    'range_km': 166000.0,
    'semi_b_km': 16.0,
    'semi_c_km': 14.0,
    'shape_model': 'polyhedral_mesh',
}
# The mesh body with every mesh key set to a value other than its default.
_FULL_MESH_BODY = _MESH_BODY | {
    'mesh_lumpiness': 0.2,
    'mesh_n_lat': 24,
    'mesh_n_lon': 48,
    'mesh_seed': 3,
    'mesh_detail_octaves': 1,
    'pose_euler_deg': [10.0, 20.0, 30.0],
    'shading': 'gouraud',
    'pose_scatter': {'sigma_deg': 2.0},
}

# A discrete jitter track of two positions, every key set to a value other than its default.
_JITTER_STEPS = {
    'steps': [
        {'dv_px': 1.0, 'du_px': 2.0, 'dwell': 3.0},
        {'dv_px': -1.0, 'du_px': 0.5, 'dwell': 1.0},
    ]
}

# The semi-axes, in km, of a body that spans 22 px at the base's 1.0e6 km range, seen by the
# wide-angle camera in the base's binning of 2.
_WAC_BODY_KM = pixels_to_km(22.0, 1.0e6, instrument='coiss_wac', binning=2)

# The keys a key needs set before the render reads it, where the base cannot set them
# for every key at once.  The contour step is read only by the contour quantization, and
# the ramp direction only by the linear stray-light model.
_CONTEXT: dict[Path, dict[Path, Any]] = {
    # A wide-angle camera and a body of 22 px.  The perspective drawing moves the body by a
    # visible part of a pixel while auto keeps the orthographic one.
    ('camera_projection',): {
        ('instrument',): 'coiss_wac',
        ('ring_system', 'range_km'): _WAC_RING_RANGE_KM,
        ('bodies', 1, 'range_km'): _WAC_RING_RANGE_KM,
        ('bodies', 0, 'semi_a_km'): _WAC_BODY_KM,
        ('bodies', 0, 'semi_b_km'): _WAC_BODY_KM,
        ('bodies', 0, 'semi_c_km'): _WAC_BODY_KM,
        ('bodies', 0, 'center_v'): 40.0,
        # The ring planet at 1 km, so its perspective shift stays below the auto threshold
        # and the body alone decides the projection.
        ('bodies', 1, 'semi_a_km'): 1.0,
        ('bodies', 1, 'semi_b_km'): 1.0,
        ('bodies', 1, 'semi_c_km'): 1.0,
    },
    # The cover is closed on a camera that states one.
    ('detector', 'optics_cover'): {
        ('instrument',): 'gossi',
        ('detector', 'optics_cover'): True,
    },
    ('detector', 'contour_step'): {
        ('detector', 'quantization'): 'contour_8bit',
        ('detector', 'contour_step'): 5,
    },
    ('optics', 'stray_light', 'direction_deg'): {('optics', 'stray_light', 'model'): 'linear'},
    # A discrete jitter track excludes a Gaussian one, and its dwell weights matter only
    # beside a second position.
    **{
        ('optics', 'psf', 'jitter', 'steps', 0, key): {('optics', 'psf', 'jitter'): _JITTER_STEPS}
        for key in ('dv_px', 'du_px', 'dwell')
    },
    # A mesh body writing the default shape keeps every key an ellipsoid accepts.
    ('bodies', 0, 'shape_model'): {('bodies', 0): _MESH_BODY},
    **{
        ('bodies', 0, key): {('bodies', 0): _FULL_MESH_BODY}
        for key in (
            'mesh_lumpiness',
            'mesh_n_lat',
            'mesh_n_lon',
            'mesh_seed',
            'mesh_detail_octaves',
            'shading',
        )
    },
    ('bodies', 0, 'pose_scatter', 'sigma_deg'): {('bodies', 0): _FULL_MESH_BODY},
    # The thickness shows only in a ring plane seen edge-on.
    ('ring_system', 'thickness_km'): {
        ('ring_system', 'geometry', 'opening_deg_obs'): 0.0,
        ('ring_system', 'thickness_km'): 6.0,
    },
}


def _field_names(cls: type) -> set[str]:
    """The keys a typed block declares."""
    return {item.name for item in dataclasses.fields(cls)}


def _ring_feature_index(member: type) -> int:
    """The position in the ring base of the feature of ``member``'s kind."""
    kind = get_args(get_type_hints(member)['kind'])[0]
    kinds = [feature['kind'] for feature in _RING_BASE['ring_system']['features']]
    return kinds.index(kind)


def _defaulted(
    cls: type, prefix: Path = (), only: set[str] | None = None
) -> list[tuple[Path, Any]]:
    """Every key of a typed block, and of the blocks in it, that declares a default.

    A key every member of a tagged union shares is declared once, so it is found on the
    first member alone; each other member adds only the keys of its own.

    Parameters:
        cls: The typed block.
        prefix: The block's key path.
        only: The keys to look at, or None for every key.
    """
    found: list[tuple[Path, Any]] = []
    hints = get_type_hints(cls, include_extras=True)
    for item in dataclasses.fields(cls):
        name = item.name
        if name == 'nav_override' or (only is not None and name not in only):
            continue
        if issubclass(cls, RingFeature) and name in _NAVIGATOR_ONLY_FEATURE_KEYS:
            continue
        if issubclass(cls, Body) and name in _NAVIGATOR_ONLY_BODY_KEYS:
            continue
        path = (*prefix, name)
        declared = declaration_of(item)
        if declared.default is not None:
            found.append((path, declared.default))
        blocks = typed_blocks(hints[name])
        records, is_list = blocks.records, blocks.holds_entries
        shared = set.intersection(*map(_field_names, records)) if len(records) > 1 else set()
        if len(records) == 1:
            found += _defaulted(records[0], (*path, 0) if is_list else path)
            continue
        for position, record in enumerate(records):
            keys = None if position == 0 else _field_names(record) - shared
            found += _defaulted(record, (*path, _ring_feature_index(record)), only=keys)
    return found


_DEFAULTED = _defaulted(Scene)


def _with(scene: dict[str, Any], path: Path, value: Any) -> dict[str, Any]:
    """A copy of a scene with the key at ``path`` set to ``value``."""
    copied = copy.deepcopy(scene)
    holder: Any = copied
    for key in path[:-1]:
        holder = holder[key]
    holder[path[-1]] = value
    return copied


def _without(scene: dict[str, Any], path: Path) -> dict[str, Any]:
    """A copy of a scene with the key at ``path`` left out."""
    copied = copy.deepcopy(scene)
    holder: Any = copied
    for key in path[:-1]:
        holder = holder[key]
    del holder[path[-1]]
    return copied


def _pole_on_ring_pole(scene: dict[str, Any]) -> dict[str, Any]:
    """A copy of the scene whose ring planet has its pole on the ring pole.

    The pole's rotation_z is 180 degrees less the ring's node angle.  A test of the node
    angle changes the angle between its scenes.
    """
    ring = scene.get('ring_system')
    if ring is None or 'planet' not in ring:
        return scene
    scene = copy.deepcopy(scene)
    node_deg = scene['ring_system']['geometry'].get('node_deg', 0.0)
    for body in scene['bodies']:
        if body.get('name') == scene['ring_system']['planet']:
            body['rotation_z'] = (180.0 - node_deg) % 360.0
    return scene


def _render(scene: dict[str, Any]) -> tuple[NDArrayFloatType, str]:
    """The frame a scene renders, and its star records written out."""
    image, truth = render_scene(_pole_on_ring_pole(scene), source='defaults')
    records = repr([vars(star) for star in truth['stars']]) + repr(truth['star_info'])
    return image, records


def _same(first: tuple[NDArrayFloatType, str], second: tuple[NDArrayFloatType, str]) -> bool:
    """Whether two renders give the same frame and the same star records."""
    return bool(np.array_equal(first[0], second[0])) and first[1] == second[1]


def _with_outer_orbit(scene: dict[str, Any], position: int) -> dict[str, Any]:
    """A copy of a scene whose band at ``position`` gives its outer edge as an orbit.

    The outer orbit copies the ringlet's full orbit, its modes, inclination modes, and
    edge wave included, moved outward past the band's own semimajor axis.
    """
    features = scene['ring_system']['features']
    band = copy.deepcopy(features[position])
    outer = copy.deepcopy(features[0]['orbit'])
    outer['a_km'] = band['orbit']['a_km'] + band.pop('width_km')
    band['outer_orbit'] = outer
    return _with(scene, ('ring_system', 'features', position), band)


def _with_hidden_edge_wave(scene: dict[str, Any]) -> dict[str, Any]:
    """A copy of a scene whose ringlet draws a planted edge wave in place of its catalog wave."""
    features = copy.deepcopy(scene['ring_system']['features'])
    del features[0]['orbit']['edge_wave']
    features[0]['orbit_error']['edge_wave'] = {
        'amp_km': 0.9,
        'wavelength_km': 5.0,
        'edge_wave_damping_deg': 50.0,
        'lam0_deg': 40.0,
    }
    return _with(scene, ('ring_system', 'features'), features)


def _with_profile_errors(scene: dict[str, Any]) -> dict[str, Any]:
    """A copy of a scene whose first feature is a tabulated envelope with profile errors."""
    envelope = {
        'name': 'T',
        'kind': 'envelope',
        'tau': 0.5,
        'orbit': {'a_km': 9.0},
        'profile': [
            {'offset_km': -3.0, 'level': 0.0},
            {'offset_km': 0.0, 'level': 1.0},
            {'offset_km': 3.0, 'level': 0.0},
        ],
        'shape_error': {'profile_errors': [{'delta_offset_km': 0.4, 'delta_level': 0.3}, {}, {}]},
    }
    return _with(scene, ('ring_system', 'features', 0), envelope)


# The base of the turn about the pole: a lit triaxial ellipsoid turned about its pole, which
# refuses the keys a turned body does not draw, so the body base cannot carry the turn.
_TURNED_BODY_BASE = frame_scene(
    size=64,
    oversample=1,
    sun={'illumination_angle': 30.0, 'phase_angle': 40.0},
    bodies=[
        {
            'name': 'T',
            'center_v': 32.0,
            'center_u': 32.0,
            'semi_a_km': 14.0,
            'range_km': 166000.0,
            'semi_b_km': 22.0,
            'semi_c_km': 12.0,
            'rotation_z': 20.0,
            'sub_observer_lat_deg': 15.0,
            'sub_observer_lon_deg': 40.0,
        }
    ],
)


def _base_for(path: Path) -> dict[str, Any]:
    """The base scene with the keys the key at ``path`` needs to be read."""
    if path == ('bodies', 0, 'sub_observer_lon_deg'):
        return _TURNED_BODY_BASE
    bases = {
        'bodies': _BODY_BASE,
        'ring_system': _RING_BASE,
        'sun': {**_RING_BASE, 'sun': {'illumination_angle': 30.0, 'phase_angle': 20.0}},
        'artifacts': _ARTIFACTS_BASE,
    }
    scene = bases.get(str(path[0]), _BASE)
    for needed, value in _CONTEXT.get(path, {}).items():
        scene = _with(scene, needed, value)
    if path[:2] == ('ring_system', 'features') and path[3:4] == ('outer_orbit',):
        scene = _with_outer_orbit(scene, int(path[2]))
    if path[3:5] == ('orbit_error', 'edge_wave'):
        scene = _with_hidden_edge_wave(scene)
    if path[3:5] == ('shape_error', 'profile_errors'):
        scene = _with_profile_errors(scene)
    return scene


def test_every_key_with_a_default_is_tested() -> None:
    """The walk finds each typed block's defaulted keys, nested list entries included."""
    paths = {path for path, _ in _DEFAULTED}
    assert ('optics', 'ghosts', 0, 'defocus_sigma') in paths


def test_the_walk_reaches_the_blocks_of_a_body() -> None:
    """The walk finds a key inside a body's nested blocks."""
    paths = {path for path, _ in _DEFAULTED}
    assert ('bodies', 0, 'transits', 0, 'shadow', 'darkness') in paths


def test_the_walk_reaches_a_key_of_one_feature_kind() -> None:
    """The walk finds a key that only some ring feature kinds take."""
    paths = {path for path, _ in _DEFAULTED}
    assert ('ring_system', 'features', 2, 'side') in paths


def test_the_walk_leaves_out_the_keys_only_the_navigator_reads() -> None:
    """No key the walk finds is a ring feature key that only the navigator reads."""
    inside = [
        path
        for path, _ in _DEFAULTED
        if path[:2] == ('ring_system', 'features') and set(path) & _NAVIGATOR_ONLY_FEATURE_KEYS
    ]
    assert inside == []


def test_the_walk_leaves_out_the_navigation_override() -> None:
    """No key the walk finds lies inside a body's nav_override."""
    inside = [path for path, _ in _DEFAULTED if 'nav_override' in path]
    assert inside == []


@pytest.mark.parametrize(
    ('path', 'default'),
    _DEFAULTED,
    ids=['.'.join(str(key) for key in path) for path, _ in _DEFAULTED],
)
def test_a_left_out_key_renders_as_its_declared_default(path: Path, default: Any) -> None:
    """Leaving a key out renders the same frame as writing its declared default."""
    base = _base_for(path)
    declared = _render(_with(base, path, default))
    assert not _same(_render(base), declared), 'the base scene does not read the key'
    assert _same(_render(_without(base, path)), declared)


def _left_out_matches(base: dict[str, Any], path: Path, value: Any, *, other: Any) -> None:
    """Assert a key left out renders as ``value`` and differently from ``other``."""
    left_out = _render(_without(base, path))
    assert _same(left_out, _render(_with(base, path, value)))
    assert not _same(left_out, _render(_with(base, path, other)))


def test_a_left_out_semi_axis_c_renders_as_the_smaller_of_a_and_b() -> None:
    """A body without semi-axis c draws it as the smaller of semi-axes a and b."""
    path: Path = ('bodies', 0, 'semi_c_km')
    _left_out_matches(_BODY_BASE, path, 16.0, other=10.0)


def test_a_left_out_star_smear_renders_as_no_smear() -> None:
    """A scene without a star smear draws its stars as points."""
    path: Path = ('star_smear',)
    _left_out_matches(_BASE, path, [0.0, 0.0], other=[3.0, 0.0])


def test_a_left_out_mesh_pose_renders_as_no_turn() -> None:
    """A mesh body without Euler angles is posed at zero on every axis."""
    base = _with(_BODY_BASE, ('bodies', 0), _FULL_MESH_BODY)
    _left_out_matches(
        base, ('bodies', 0, 'pose_euler_deg'), [0.0, 0.0, 0.0], other=[0.0, 0.0, 40.0]
    )


def test_a_left_out_cloud_center_renders_at_the_body_center() -> None:
    """A cloud without a center is drawn at the body center."""
    cloud: dict[str, Any] = {'sigma_km': 3.0, 'amplitude': 0.3}
    base = _with(
        _BODY_BASE, ('bodies', 0, 'atmosphere', 'cloud_blobs'), [{**cloud, 'center_vu': [1.0, 1.0]}]
    )
    path: Path = ('bodies', 0, 'atmosphere', 'cloud_blobs', 0, 'center_vu')
    _left_out_matches(base, path, [0.0, 0.0], other=[5.0, 4.0])


def test_declared_value_returns_a_key_the_scene_sets() -> None:
    """A key the block sets reads as itself."""
    assert declared_value(OpticsSmear(dv_px=3.0), 'dv_px') == 3.0


def test_declared_value_returns_the_default_of_a_key_left_out() -> None:
    """A key the block leaves out reads as the default its declaration gives."""
    assert declared_value(OpticsSmear(), 'object_class') == 'all'


def test_declared_value_leaves_a_key_without_one_default_unset() -> None:
    """A key declared with a meaning but no one default stays None."""
    assert declared_value(OpticsStrayLight(), 'center_v') is None


def test_declared_value_refuses_a_class() -> None:
    """The reader takes a block, not the block's class."""
    with pytest.raises(TypeError, match='not a typed scene block'):
        declared_value(OpticsSmear, 'dv_px')
