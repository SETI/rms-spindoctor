"""The information boundary: no truth key is reachable through nav_params.

This is the independence guarantee of the simulator-realism program: the
navigator-side models consume only ``obs.nav_params``, a view typed by the idealized
scene types, and this test builds a scene exercising EVERY entry of the schema's
``TRUTH_KEYS`` inventory and asserts none is reachable through the navigator view.
The test iterates the frozenset itself, so a truth key added to the schema without a
filter or test extension fails here.
"""

import copy
import dataclasses
import math
from typing import Any

import pytest
from tests.packaged_sections import NavConfigWith
from tests.spindoctor.sim.scenes import body_scene, frame_scene, star_entry, with_ring_planet

from spindoctor.nav_model import build_models_for_obs
from spindoctor.nav_orchestrator.instrument_config import instrument_settings_from_obs
from spindoctor.nav_orchestrator.orchestrator import NavOrchestrator
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.scene.boundary import (
    TOP_LEVEL_IDEALIZED_KEYS,
    TOP_LEVEL_TEST_ONLY_KEYS,
    TOP_LEVEL_TRUTH_KEYS,
    TRUTH_KEYS,
    build_nav_params,
)
from spindoctor.sim.scene.idealized import IdealizedBody, NavigatorScene
from spindoctor.sim.scene.idealized_ring_orbit import RingFeatureOrbit, RingFeatureOrbitSigma
from spindoctor.sim.scene.truth_atmosphere import ATMOSPHERE_KEYS
from spindoctor.sim.scene.validate import parse_scene, validate_sim_params

# One concrete exercising value per truth key.  The completeness check below
# fails if TRUTH_KEYS gains an entry with no sample here, so a later phase
# adding a truth key must extend this scene in the same change.
_TRUTH_SAMPLES: dict[str, Any] = {
    'random_seed': 99,
    'noise_seed': 5,
    'offset_v': 2.5,
    'offset_u': -1.5,
    'offset_rotation_deg': 0.4,
    'sky_counts': {'galactic_latitude_deg': 45.0, 'density_factor': 5.0, 'diffuse_e_per_px': 1.0},
    'noise': {'poisson': True, 'read_noise_dn': 4.0},
    'oversample': 4,
    'planet': 'SATURN',
    'optics': {
        'psf': {'sigma_v': 0.6, 'sigma_u': 0.6, 'w': 0.02, 'r0': 2.0, 'n': 3.0},
        'smear': [{'dv_px': 1.5, 'du_px': 0.0, 'object_class': 'all'}],
        'distortion': {'k1': 0.01, 'k2': 0.0, 'center_v': 48.0, 'center_u': 48.0},
        'ghosts': [{'dv_px': 5.0, 'du_px': -3.0, 'amplitude': 0.05, 'defocus_sigma': 2.0}],
        'stray_light': {'amplitude': 0.2, 'direction_deg': 30.0, 'model': 'linear'},
    },
    'detector': {
        'gain_state': 2,
        'detector_model': 'ccd',
        'bias_dn': 12.0,
        'saturation_dn': 4000.0,
        'full_well_dn': 3900.0,
        'quantization': 'exact',
        'missing_data_rate': 0.01,
        'star_color_mag_per_bv': 0.3,
    },
    'artifacts': {
        'instrument_defaults': True,
        'adversarial': True,
        'missing_lines': {'expected_events': 2.0, 'contiguous_run': True},
        'hot_pixels': {'pixel_fraction': 0.001, 'rate_e_per_sec': 40000.0},
    },
    'spk_error': {'dv_px': 0.8, 'du_px': -0.4, 'reference_range_km': 100000.0},
    'real_frame': {'dataset': 'coiss_saturn', 'image': 'N1497129020'},
    'star_catalog_scatter_px': 3.0,
    'bodies.crater_fill': 0.4,
    'bodies.crater_min_radius': 0.06,
    'bodies.crater_max_radius': 0.2,
    'bodies.crater_power_law_exponent': 2.5,
    'bodies.crater_relief_scale': 0.5,
    'bodies.limb_relief_rms': 0.02,
    'bodies.limb_relief_corr_deg': 12.0,
    'bodies.limb_roughness_rms': 0.01,
    'bodies.photometric_law': 'lommel_seeliger',
    'bodies.minnaert_k': 0.6,
    'bodies.normal_albedo': 0.45,
    'bodies.opposition_surge': {'amplitude': 0.5, 'width_deg': 5.0},
    'bodies.albedo_texture': {
        'rms': 0.15,
        'corr_km': 12.0,
        'spots': [{'lat_deg': 45.0, 'lon_deg': 20.0, 'radius_deg': 8.0, 'albedo_factor': 0.6}],
    },
    'bodies.disc_texture': {
        'band_amplitude': 0.2,
        'band_wavenumber': 8.0,
        'band_phase_deg': 15.0,
        'storms': [{'lat_deg': -20.0, 'lon_deg': 90.0, 'radius_deg': 6.0, 'albedo_factor': 1.4}],
    },
    'bodies.transits': [
        {
            'moon': {'dv_px': -3.0, 'du_px': 2.0, 'radius_km': 3.0, 'albedo_factor': 1.5},
            'shadow': {'dv_px': 1.0, 'du_px': 4.0, 'radius_km': 3.0, 'darkness': 0.8},
        }
    ],
    # The atmosphere block is ONE truth key, so the parametrized reachability
    # test below probes it as a unit and a key omitted here would be neither
    # rendered nor probed.  Every key the validator accepts is therefore
    # listed, and ``test_atmosphere_sample_covers_every_key`` fails when the
    # block's inventory grows without this sample growing with it.
    'bodies.atmosphere': {
        'scale_height_km': 2.0,
        'tau_ref': 1.5,
        'ref_altitude_km': 1.0,
        'g': 0.6,
        'g2': -0.2,
        'g2_fraction': 0.1,
        'detached_km': 5.0,
        'albedo': 0.4,
        'interior_ramp_amplitude': 0.2,
        'ns_asymmetry_amplitude': 0.3,
        'ns_falloff_ratio': 1.8,
        'axis_tilt_deg': 12.0,
        'sector_sharpness_gradient': 0.5,
        'cloud_blobs': [{'center_vu': [-4.0, 3.0], 'sigma_km': 2.5, 'amplitude': 0.35}],
    },
    'bodies.shape_model': 'polyhedral_mesh',
    'bodies.mesh_lumpiness': 0.4,
    'bodies.mesh_n_lat': 24,
    'bodies.mesh_n_lon': 48,
    'bodies.mesh_seed': 3,
    'bodies.mesh_detail_octaves': 1,
    'bodies.shading': 'gouraud',
    'bodies.pose_scatter': {'sigma_deg': 2.0},
    'bodies.anti_aliasing': 0.7,
    'bodies.nav_override': {'semi_a_km': 17.0},
    'bodies.navigable': False,
    'stars.catalog_error_v': 1.2,
    'stars.catalog_error_u': -0.8,
    'stars.companion': {'sep_px': 2.0, 'delta_mag': 1.5, 'angle_deg': 45.0},
    'stars.delta_mag': 0.7,
    'ring_system.features.albedo': 0.7,
    'ring_system.features.phase_g': 0.4,
    'ring_system.features.thickness_km': 0.3,
    'ring_system.thickness_km': 0.2,
    'ring_system.features.orbit_error': {
        'delta_a_km': 1.5,
        'delta_ae_km': 0.4,
        'delta_long_peri_deg': 10.0,
        'extra_modes': [{'m': 7, 'amp_km': 0.2, 'peri_deg': 10.0}],
        'edge_wave': {'amp_km': 0.1, 'wavelength_km': 2.0, 'edge_wave_damping_deg': 30.0},
    },
    'ring_system.features.shape_error': {'delta_tau': 0.3, 'delta_width_km': 0.5},
    'ring_system.features.structure': {
        'lon_start_deg': 20.0,
        'lon_end_deg': 200.0,
        'lon_taper_deg': 15.0,
        'clumps': [{'lam_deg': 90.0, 'fwhm_deg': 20.0, 'tau_gain': 0.5}],
        'kinks': [{'lam_deg': 120.0, 'fwhm_deg': 30.0, 'amp_km': 0.4}],
        'clump_population': {'count': 4, 'fwhm_deg': [5.0, 9.0], 'tau_gain': [0.1, 0.6]},
        'kink_population': {'count': 3, 'fwhm_deg': [6.0, 12.0], 'amp_km': [-0.3, 0.3]},
        'azimuthal': {
            'modulation': {'amplitude': 0.3, 'm': 2, 'brightness_peak_longitude_deg': 10.0},
            'spokes': {
                'count': 2,
                'r_inner_km': 3.0,
                'r_outer_km': 6.0,
                'contrast': 0.4,
                'width_deg': 10.0,
            },
        },
    },
    'ring_system.azimuthal': {
        'modulation': {'amplitude': 0.2, 'm': 2, 'brightness_peak_longitude_deg': 30.0},
        'spokes': {
            'count': 3,
            'r_inner_km': 3.0,
            'r_outer_km': 6.0,
            'contrast': -0.4,
            'width_deg': 12.0,
        },
    },
    'ring_system.moonlets': [
        {
            'a_km': 6.0,
            'lam_deg': 45.0,
            'radius_km': 1.0,
            'amplitude': 0.4,
            'propeller': {'length_deg': 20.0, 'width_km': 1.0, 'contrast': -0.6},
        }
    ],
}

# The atmosphere block that names a published haze instead of stating its column;
# the explicit sample above cannot carry it, since a block may not do both.
_NAMED_HAZE_SAMPLE: dict[str, Any] = {'haze_model': 'titan'}

_TRUE_SEMI_A_KM = 15.0

# The probe mesh body's pose, carried by the navigator's view to orient the ellipsoid.
_POSE_EULER_DEG = [10.0, 20.0, 30.0]

# The probe scene's body that is drawn but withheld from the navigator.
_WITHHELD_BODY = 'HIDDEN'


def _truth_exercising_scene() -> dict[str, Any]:
    """A validated scene carrying every truth key with a non-default value."""
    scene: dict[str, Any] = {
        'schema_version': 2,
        'scene_name': 'boundary_probe',
        'instrument': 'coiss_nac',
        'size_v': 96,
        'size_u': 96,
        'exposure_sec': 1.5,
        'time': 100.0,
        'sun': {'illumination_angle': 20.0, 'phase_angle': 30.0},
        'ring_epoch': 50.0,
        'closest_planet': 'SATURN',
        'bodies': [
            {
                'name': 'LUMPY',
                'shape_model': _TRUTH_SAMPLES['bodies.shape_model'],
                'center_v': 40.0,
                'center_u': 40.0,
                'semi_a_km': _TRUE_SEMI_A_KM,
                'semi_b_km': 13.0,
                'semi_c_km': 13.0,
                'range_km': 500000.0,
                'mesh_lumpiness': _TRUTH_SAMPLES['bodies.mesh_lumpiness'],
                'mesh_n_lat': _TRUTH_SAMPLES['bodies.mesh_n_lat'],
                'mesh_n_lon': _TRUTH_SAMPLES['bodies.mesh_n_lon'],
                'mesh_seed': _TRUTH_SAMPLES['bodies.mesh_seed'],
                'mesh_detail_octaves': _TRUTH_SAMPLES['bodies.mesh_detail_octaves'],
                'pose_euler_deg': list(_POSE_EULER_DEG),
                'shading': _TRUTH_SAMPLES['bodies.shading'],
                'pose_scatter': dict(_TRUTH_SAMPLES['bodies.pose_scatter']),
                'anti_aliasing': _TRUTH_SAMPLES['bodies.anti_aliasing'],
                'nav_override': dict(_TRUTH_SAMPLES['bodies.nav_override']),
            },
            {
                # An ellipsoid body carrying the ellipsoid-path truth keys
                # (craters, relief field, photometric law, opposition surge,
                # texture, transits, atmosphere), which the validator rejects
                # on the mesh body above.
                'name': 'ROUND',
                'center_v': 70.0,
                'center_u': 24.0,
                'semi_a_km': 10.0,
                'semi_b_km': 9.0,
                'semi_c_km': 9.0,
                'range_km': 800000.0,
                'crater_fill': _TRUTH_SAMPLES['bodies.crater_fill'],
                'crater_min_radius': _TRUTH_SAMPLES['bodies.crater_min_radius'],
                'crater_max_radius': _TRUTH_SAMPLES['bodies.crater_max_radius'],
                'crater_power_law_exponent': (_TRUTH_SAMPLES['bodies.crater_power_law_exponent']),
                'crater_relief_scale': _TRUTH_SAMPLES['bodies.crater_relief_scale'],
                'limb_relief_rms': _TRUTH_SAMPLES['bodies.limb_relief_rms'],
                'limb_relief_corr_deg': _TRUTH_SAMPLES['bodies.limb_relief_corr_deg'],
                'limb_roughness_rms': _TRUTH_SAMPLES['bodies.limb_roughness_rms'],
                'photometric_law': _TRUTH_SAMPLES['bodies.photometric_law'],
                'minnaert_k': _TRUTH_SAMPLES['bodies.minnaert_k'],
                'normal_albedo': _TRUTH_SAMPLES['bodies.normal_albedo'],
                'opposition_surge': dict(_TRUTH_SAMPLES['bodies.opposition_surge']),
                'albedo_texture': dict(_TRUTH_SAMPLES['bodies.albedo_texture']),
                'disc_texture': dict(_TRUTH_SAMPLES['bodies.disc_texture']),
                'transits': list(_TRUTH_SAMPLES['bodies.transits']),
                'atmosphere': dict(_TRUTH_SAMPLES['bodies.atmosphere']),
            },
            {
                # A body drawn in the frame but withheld from the navigator.
                'name': _WITHHELD_BODY,
                'center_v': 20.0,
                'center_u': 76.0,
                'semi_a_km': 5.0,
                'semi_b_km': 5.0,
                'range_km': 600000.0,
                'navigable': _TRUTH_SAMPLES['bodies.navigable'],
            },
        ],
        'stars': [
            {
                'name': 'S1',
                'v': 70.0,
                'u': 70.0,
                'vmag': 4.0,
                'catalog_error_v': _TRUTH_SAMPLES['stars.catalog_error_v'],
                'catalog_error_u': _TRUTH_SAMPLES['stars.catalog_error_u'],
                'companion': dict(_TRUTH_SAMPLES['stars.companion']),
                'delta_mag': _TRUTH_SAMPLES['stars.delta_mag'],
            }
        ],
        # A small inclined ring system in the frame corner, clear of the
        # bodies (overlap without explicit depth is a render error),
        # carrying the per-feature photometric truth keys.
        'ring_system': {
            'geometry': {
                'center_v': 12.0,
                'center_u': 12.0,
                'opening_deg_obs': 30.0,
                'node_deg': 25.0,
            },
            'range_km': 300000.0,
            'features': [
                {
                    'name': 'F1',
                    'kind': 'ringlet',
                    'tau': 1.2,
                    'width_km': 3.0,
                    'navigable': True,
                    'orbit': {
                        'a_km': 4.0,
                        'ae_km': 0.0,
                        'long_peri_deg': 0.0,
                        'rate_peri_deg_per_day': 0.0,
                    },
                    'declared_orbit_sigma': {
                        'sigma_a_km': 0.5,
                        'sigma_ae_km': 0.25,
                        'sigma_long_peri_deg': 2.0,
                    },
                    'albedo': _TRUTH_SAMPLES['ring_system.features.albedo'],
                    'phase_g': _TRUTH_SAMPLES['ring_system.features.phase_g'],
                    'thickness_km': _TRUTH_SAMPLES['ring_system.features.thickness_km'],
                    'orbit_error': dict(_TRUTH_SAMPLES['ring_system.features.orbit_error']),
                    'shape_error': dict(_TRUTH_SAMPLES['ring_system.features.shape_error']),
                    'structure': dict(_TRUTH_SAMPLES['ring_system.features.structure']),
                }
            ],
            'thickness_km': _TRUTH_SAMPLES['ring_system.thickness_km'],
            'azimuthal': dict(_TRUTH_SAMPLES['ring_system.azimuthal']),
            'moonlets': list(_TRUTH_SAMPLES['ring_system.moonlets']),
        },
    }
    for key in TOP_LEVEL_TRUTH_KEYS:
        scene[key] = _TRUTH_SAMPLES[key]
    return validate_sim_params(with_ring_planet(scene), source='boundary_probe')


def _simulated_probe_scene() -> dict[str, Any]:
    """The probe scene without its real frame, for the probe's simulated observation.

    A scene that sets a ``real_frame`` loads as that frame's own observation, whose
    navigator never sees the scene; that boundary is tested with the twin loader.  The
    probe observation here is the simulated one, built from every other truth key.
    """
    scene = _truth_exercising_scene()
    scene.pop('real_frame')
    return scene


def _nav(scene: dict[str, Any]) -> NavigatorScene:
    """The navigator view of a scene mapping.

    Parameters:
        scene: The scene mapping.

    Returns:
        The view built from the scene's typed form.
    """
    return build_nav_params(parse_scene(scene, source='boundary_probe'))


def _addressed_values(view: NavigatorScene, truth_key: str) -> tuple[list[object], str]:
    """The typed objects a dotted truth key addresses in a navigator view.

    ``<block>.<key>`` addresses every entry of an object block,
    ``ring_system.<key>`` addresses the ring system itself, and
    ``ring_system.features.<key>`` addresses every feature.

    Parameters:
        view: The navigator view.
        truth_key: A dotted TRUTH_KEYS entry.

    Returns:
        ``(objects, leaf_key)``: the objects to probe and the attribute to probe
        them for.
    """
    ring_system = view.ring_system
    if truth_key.startswith('ring_system.features.'):
        features = () if ring_system is None else ring_system.features or ()
        return list(features), truth_key.rsplit('.', 1)[1]
    if truth_key.startswith('ring_system.'):
        return [ring_system], truth_key.split('.', 1)[1]
    block, leaf = truth_key.split('.', 1)
    return list(getattr(view, block) or ()), leaf


def _addressed_objects(view: dict[str, Any], truth_key: str) -> tuple[list[dict[str, Any]], str]:
    """The object mappings a dotted truth key addresses in a scene mapping.

    ``<block>.<key>`` addresses every entry of an object-block list;
    ``ring_system.<key>`` addresses the ring_system mapping itself; and
    ``ring_system.features.<key>`` addresses every feature entry.

    Parameters:
        view: A full scene mapping.
        truth_key: A dotted TRUTH_KEYS entry.

    Returns:
        ``(objects, leaf_key)``: the mappings to probe and the key to probe
        them for.
    """
    if truth_key.startswith('ring_system.features.'):
        leaf = truth_key.rsplit('.', 1)[1]
        ring_system = view.get('ring_system') or {}
        return list(ring_system.get('features') or []), leaf
    if truth_key.startswith('ring_system.'):
        return [view.get('ring_system') or {}], truth_key.split('.', 1)[1]
    block, leaf = truth_key.split('.', 1)
    return list(view.get(block) or []), leaf


def test_every_truth_key_has_an_exercising_sample() -> None:
    """The probe scene covers TRUTH_KEYS exactly (no stale or missing samples)."""
    assert set(_TRUTH_SAMPLES) == set(TRUTH_KEYS)


@pytest.mark.parametrize('truth_key', sorted(TRUTH_KEYS))
def test_truth_key_unreachable_through_nav_params(truth_key: str) -> None:
    """No TRUTH_KEYS entry is reachable through the navigator view."""
    nav = _nav(_truth_exercising_scene())
    if '.' in truth_key:
        objects, leaf = _addressed_values(nav, truth_key)
        for obj in objects:
            assert not hasattr(obj, leaf)
    else:
        assert not hasattr(nav, truth_key)


def test_atmosphere_sample_covers_every_key() -> None:
    """The atmosphere sample exercises every key the block may carry.

    ``bodies.atmosphere`` is a single entry of ``TRUTH_KEYS``, so the
    parametrized reachability test treats the whole block as one atomic
    unit: a key added to the block but omitted from the sample would fail
    nothing and would sit un-probed for leakage.  This is the check that
    turns the block's own inventory into the completeness requirement.
    """
    sampled = set(_TRUTH_SAMPLES['bodies.atmosphere']) | set(_NAMED_HAZE_SAMPLE)
    assert sampled == set(ATMOSPHERE_KEYS)


def test_a_named_haze_model_is_unreachable_through_nav_params() -> None:
    """A body that takes Titan's haze by name shows the navigator no atmosphere."""
    scene = _truth_exercising_scene()
    for body in scene['bodies']:
        if 'atmosphere' in body:
            body['atmosphere'] = dict(_NAMED_HAZE_SAMPLE)
    nav = _nav(scene)
    assert [body for body in nav.bodies or () if hasattr(body, 'atmosphere')] == []


@pytest.mark.parametrize('key', sorted(ATMOSPHERE_KEYS))
def test_atmosphere_key_unreachable_through_nav_params(key: str) -> None:
    """No individual atmosphere key survives the filter on any body.

    The atomic-block test alone would pass if the filter dropped the block
    but some other channel republished a key at body level; this asserts the
    per-key absence directly.
    """
    nav = _nav(_truth_exercising_scene())
    for body in nav.bodies or ():
        assert not hasattr(body, key)


def test_probe_scene_actually_carries_every_truth_key() -> None:
    """Guards the parametrized test: the probe exercises what it claims."""
    scene = _truth_exercising_scene()
    for truth_key in TRUTH_KEYS:
        if '.' in truth_key:
            objects, leaf = _addressed_objects(scene, truth_key)
            assert any(leaf in obj for obj in objects)
        else:
            assert truth_key in scene


def test_nav_override_is_overlaid_not_exposed() -> None:
    """The navigator sees the believed value; the true value never crosses."""
    nav = _nav(_truth_exercising_scene())
    body = (nav.bodies or ())[0]
    assert body.semi_a_km == _TRUTH_SAMPLES['bodies.nav_override']['semi_a_km']
    assert not hasattr(body, 'nav_override')


def test_idealized_keys_survive_the_filter() -> None:
    """Catalog geometry and epochs the navigator may know pass through."""
    nav = _nav(_truth_exercising_scene())
    assert nav.ring_epoch == 50.0
    assert nav.time == 100.0
    assert (nav.bodies or ())[0].range_km == 500000.0
    assert (nav.bodies or ())[0].pose_euler_deg == tuple(_POSE_EULER_DEG)
    star = (nav.stars or ())[0]
    assert star.vmag == 4.0
    assert nav.ring_system is not None
    assert (nav.ring_system.features or ())[0].orbit.a_km == 4.0


def test_ring_system_geometry_crosses_with_the_navigable_feature() -> None:
    """The shared geometry and the navigable feature's catalog view cross.

    Both sides project through the geometry block by design, so it crosses
    with the block-level scale keys.  The probe feature is navigable, so it
    crosses too -- carrying its idealized keys (kind, shape, catalog orbit,
    declared orbit uncertainty) and none of its truth (the parametrized
    boundary test covers albedo / phase_g / orbit_error explicitly).
    """
    ring_system = _nav(_truth_exercising_scene()).ring_system
    assert ring_system is not None
    assert ring_system.geometry.opening_deg_obs == 30.0
    assert ring_system.geometry.node_deg == 25.0
    assert ring_system.range_km == 300000.0
    features = ring_system.features or ()
    assert len(features) == 1
    assert features[0].name == 'F1'
    assert features[0].kind == 'ringlet'
    assert features[0].orbit == RingFeatureOrbit(
        a_km=4.0, ae_km=0.0, long_peri_deg=0.0, rate_peri_deg_per_day=0.0
    )
    assert features[0].declared_orbit_sigma == RingFeatureOrbitSigma(
        sigma_a_km=0.5, sigma_ae_km=0.25, sigma_long_peri_deg=2.0
    )
    assert features[0].navigable is True


def test_non_navigable_ring_feature_is_dropped_but_still_renders() -> None:
    """A non-navigable feature is invisible to the navigator yet on the frame.

    The default ``navigable: false`` drops the feature from ``nav_params``
    entirely, while the renderer draws it regardless -- the false-lock /
    distractor regime.  The rendered frame must change when the confounder
    is added; the navigator's view must not.
    """
    scene = _truth_exercising_scene()
    confounder = {
        'name': 'CONFOUNDER',
        'kind': 'ringlet',
        'tau': 2.0,
        'width_km': 2.0,
        'orbit': {'a_km': 8.0, 'ae_km': 0.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 0.0},
    }
    with_confounder = _truth_exercising_scene()
    with_confounder['ring_system']['features'] = [
        *with_confounder['ring_system']['features'],
        confounder,
    ]
    validate_sim_params(with_confounder, source='boundary_probe')

    nav_without = _nav(scene)
    nav_with = _nav(with_confounder)
    assert nav_with.ring_system == nav_without.ring_system

    img_without, _meta0 = render_scene(scene)
    img_with, _meta1 = render_scene(with_confounder)
    assert bool((img_with != img_without).any())


def test_non_navigable_envelope_is_clutter_only() -> None:
    """A smooth envelope that is not navigable is drawn and never reaches the navigator."""
    scene = _truth_exercising_scene()
    with_halo = _truth_exercising_scene()
    halo = {
        'name': 'HALO',
        'kind': 'envelope',
        'tau': 1.0,
        'fwhm_km': 6.0,
        'orbit': {'a_km': 8.0},
    }
    with_halo['ring_system']['features'] = [*with_halo['ring_system']['features'], halo]
    validate_sim_params(with_halo, source='boundary_probe')
    assert _nav(with_halo).ring_system == _nav(scene).ring_system
    img_without, _meta0 = render_scene(scene)
    img_with, _meta1 = render_scene(with_halo)
    assert bool((img_with != img_without).any())
    navigable = {**halo, 'navigable': True}
    with_navigable = _truth_exercising_scene()
    with_navigable['ring_system']['features'] = [
        *with_navigable['ring_system']['features'],
        navigable,
    ]
    validate_sim_params(with_navigable, source='boundary_probe')
    # Told to the navigator, the same halo is added to its view, so the equality above filters.
    base_ring = _nav(scene).ring_system
    view_ring = _nav(with_navigable).ring_system
    assert base_ring is not None
    assert view_ring is not None
    base_names = [feature.name for feature in base_ring.features or ()]
    view_names = [feature.name for feature in view_ring.features or ()]
    assert view_names == [*base_names, 'HALO']


def test_obs_sim_exposes_only_the_navigator_view() -> None:
    """ObsSim publishes nav_params and no renderer star records."""
    obs = ObsSim.from_file('/tmp/boundary_probe.yaml', sim_params=_simulated_probe_scene())
    for truth_key in TRUTH_KEYS:
        if '.' in truth_key:
            objects, leaf = _addressed_values(obs.nav_params, truth_key)
            for obj in objects:
                assert not hasattr(obj, leaf)
        else:
            assert not hasattr(obs.nav_params, truth_key)
    # The star-list replumb: the renderer's output star records no longer
    # cross to the navigator side under any name.
    assert not hasattr(obs, 'sim_star_list')


def _reachable(roots: list[object]) -> list[object]:
    """Every object reachable from ``roots``.

    The walk follows the keys and values of mappings, the items of lists, tuples, and
    sets, and the instance attributes of SpinDoctor's own objects.  It does not enter
    oops, numpy, or logger objects, which do not hold the scene mapping.

    Parameters:
        roots: The objects to start from.

    Returns:
        Each reachable object once, the roots among them.
    """
    seen: set[int] = set()
    found: list[object] = []
    pending = list(roots)
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        found.append(item)
        if isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, list | tuple | set | frozenset):
            pending.extend(item)
        elif type(item).__module__.startswith('spindoctor') and hasattr(item, '__dict__'):
            pending.extend(vars(item).values())
    return found


def _navigator_side() -> tuple[dict[str, Any], list[object]]:
    """A truth-exercising frame loaded the way navigation loads it, and its models.

    Returns:
        The full scene, and the observation followed by every model the production
        factory builds for it.
    """
    scene = _simulated_probe_scene()
    obs = ObsSim.from_file('/tmp/boundary_probe.yaml', sim_params=scene)
    return scene, [obs, *build_models_for_obs(obs)]


def test_the_production_factory_builds_models_for_the_probe_frame() -> None:
    """The probe frame gets models, so the walks below cover more than the observation."""
    _scene, roots = _navigator_side()
    assert len(roots) > 1


@pytest.mark.parametrize('name', ['sim_params', 'sim_offset_v', 'sim_offset_u'])
def test_no_navigator_object_has_a_truth_attribute(name: str) -> None:
    """The observation and every model built from it lack this truth attribute."""
    _scene, roots = _navigator_side()
    holders = [type(item).__name__ for item in _reachable(roots) if hasattr(item, name)]
    assert holders == []


def test_the_full_scene_is_unreachable_from_the_navigator() -> None:
    """The full scene is not reachable from the observation or its models."""
    scene, roots = _navigator_side()
    assert all(item is not scene for item in _reachable(roots))


def test_no_mapping_reachable_from_the_navigator_holds_a_truth_key() -> None:
    """Every mapping reachable from the observation or its models is free of truth keys."""
    _scene, roots = _navigator_side()
    leaks = [
        sorted(TOP_LEVEL_TRUTH_KEYS & item.keys())
        for item in _reachable(roots)
        if isinstance(item, dict) and TOP_LEVEL_TRUTH_KEYS & item.keys()
    ]
    assert leaks == []


def test_every_typed_object_reachable_from_the_navigator_is_idealized() -> None:
    """No object reachable from the observation or its models has a truth-bearing type.

    The truth-bearing scene types live in the ``truth`` modules of the scene package, so
    an object of one of them reachable from the navigator would carry truth fields.
    """
    _scene, roots = _navigator_side()
    truth_typed = sorted(
        {
            type(item).__qualname__
            for item in _reachable(roots)
            if type(item).__module__.startswith('spindoctor.sim.scene.truth')
        }
    )
    assert truth_typed == []


def test_the_observation_carries_the_typed_view() -> None:
    """The observation's navigator view is the idealized view type."""
    _scene, roots = _navigator_side()
    assert isinstance(getattr(roots[0], 'nav_params', None), NavigatorScene)


def test_star_limit_is_independent_of_scene_noise() -> None:
    """The star detection limit derives from published config, not scene noise.

    Two observations differing only in the truth-side ``noise`` and ``detector`` blocks must
    report the same ``star_max_usable_vmag``: the navigator's limiting
    magnitude comes from the emulated instrument's published detector model,
    so the scene's planted noise cannot leak through this channel.  A scene
    that plants noise different from the published values gets a
    detection limit that does not match the scene's noise, by design.
    """
    scene_quiet = _simulated_probe_scene()
    scene_noisy = _simulated_probe_scene()
    scene_noisy['noise'] = {
        'poisson': False,
        'read_noise_dn': 250.0,
    }
    scene_noisy['detector'] = {'bias_dn': 0.0}
    obs_quiet = ObsSim.from_file('/tmp/boundary_probe.yaml', sim_params=scene_quiet)
    obs_noisy = ObsSim.from_file('/tmp/boundary_probe.yaml', sim_params=scene_noisy)
    assert obs_noisy.star_max_usable_vmag() == obs_quiet.star_max_usable_vmag()


def _star_only_scene(exposure_sec: float) -> dict[str, Any]:
    """A minimal star-only scene at the given exposure."""
    return frame_scene(seed=5, exposure_sec=exposure_sec, stars=[star_entry(32.0, 32.0, 4.0)])


def test_star_limit_scales_with_scene_exposure() -> None:
    """The star detection limit tracks the scene's idealized exposure.

    ``exposure_sec`` is commanded, navigator-visible information, and the
    renderer scales every star's deposited flux by it, so the limiting magnitude
    moves by 2.5 log10 of the ratio of the light-collecting times: each exposure less
    the shutter offset of the camera's star photometry.
    """
    obs = ObsSim.from_file('/tmp/exposure_probe.yaml', sim_params=_star_only_scene(1.0))
    reference = obs.star_max_usable_vmag()
    photometry = obs.inst_config.star_photometry
    assert photometry is not None
    offset = photometry.shutter_offset_sec or 0.0
    short = ObsSim.from_file(
        '/tmp/exposure_probe.yaml', sim_params=_star_only_scene(0.1)
    ).star_max_usable_vmag()
    long_exp = ObsSim.from_file(
        '/tmp/exposure_probe.yaml', sim_params=_star_only_scene(10.0)
    ).star_max_usable_vmag()
    shift = 2.5 * math.log10((0.1 - offset) / (1.0 - offset))
    assert short == pytest.approx(reference + shift, abs=1e-9)
    shift = 2.5 * math.log10((10.0 - offset) / (1.0 - offset))
    assert long_exp == pytest.approx(reference + shift, abs=1e-9)


def test_the_readout_binning_crosses_the_boundary() -> None:
    """A binned scene's ``nav_params`` states its binning, which a real label states."""
    scene = _truth_exercising_scene()
    scene['detector'] = {**scene['detector'], 'binning': 2}
    assert _nav(scene).binning == 2


def test_the_readout_plate_scale_gain_and_filter_are_the_only_detector_values_that_cross() -> None:
    """Every field of ``nav_params`` is an idealized key except the echoed binning, gain
    state, and filter."""
    scene = _truth_exercising_scene()
    scene['detector'] = {**scene['detector'], 'binning': 2}
    fields = {item.name for item in dataclasses.fields(_nav(scene))}
    assert fields - TOP_LEVEL_IDEALIZED_KEYS == {
        'binning',
        'sky_pixel_scale_arcsec',
        'gain_state',
        'filter',
    }


def test_the_stated_filter_crosses_the_boundary() -> None:
    """A scene's filter is in ``nav_params``, as a real label states it."""
    scene = frame_scene(detector={'filter': 'CL1+GRN'})
    assert _nav(scene).filter == 'CL1+GRN'


def test_a_scene_without_a_filter_states_none() -> None:
    """A scene without a filter states none in ``nav_params``."""
    assert _nav(frame_scene()).filter is None


def test_an_unbinned_scene_states_binning_one() -> None:
    """A scene that sets no binning is read out unbinned, and ``nav_params`` says so."""
    assert _nav(_star_only_scene(1.0)).binning == 1


def test_the_stated_gain_state_crosses_the_boundary() -> None:
    """A scene's stated gain state is in ``nav_params``, as a real label states it."""
    scene = frame_scene(detector={'gain_state': 1})
    assert _nav(scene).gain_state == 1


def test_a_scene_without_a_gain_state_states_none() -> None:
    """A scene that sets no gain state leaves the camera's default, and says so."""
    assert _nav(frame_scene()).gain_state is None


def _nac_frame(gain_state: int | None, binning: int) -> ObsSim:
    """A bright star on a narrow angle frame at a gain state and binning."""
    detector: dict[str, Any] = {'binning': binning}
    if gain_state is not None:
        detector['gain_state'] = gain_state
    scene = frame_scene(
        size=128,
        seed=5,
        exposure_sec=5.0,
        detector=detector,
        stars=[star_entry(64.0, 64.0, 2.0)],
    )
    return ObsSim.from_file('/tmp/saturation_probe.yaml', sim_params=scene)


def test_a_full_frame_at_95_electrons_per_dn_saturates_at_its_full_well_level() -> None:
    """The level is the navigator block's 1,500 DN for a full frame at gain state 1."""
    assert _nac_frame(1, 1).saturation_level() == 1500.0


def test_a_clipped_core_at_95_electrons_per_dn_is_flagged_as_saturated() -> None:
    """The star clips below the ADC ceiling, and the navigator's mask flags its core."""
    obs = _nac_frame(1, 1)
    image = obs.extdata.astype('float64')
    assert image.max() < 4095.0
    settings = dataclasses.replace(
        instrument_settings_from_obs(obs), saturation_dn=obs.saturation_level()
    )
    flagged = NavOrchestrator._build_saturation_mask(image, obs.extfov_data_sensor_mask(), settings)
    assert flagged.sum() > 0


@pytest.mark.parametrize(
    ('gain_state', 'binning'),
    [(2, 1), (None, 1), (1, 2)],
    ids=['gain_29', 'default_gain', 'summed'],
)
def test_other_states_saturate_at_the_adc_ceiling(gain_state: int | None, binning: int) -> None:
    """A state the block lists no level for reads the ADC ceiling."""
    assert _nac_frame(gain_state, binning).saturation_level() == 4095.0


def test_a_summed_frame_loses_its_edge_columns_from_the_sensor_mask() -> None:
    """The navigator block's one unreliable column at each side of a summed frame is masked."""
    full = _nac_frame(2, 1)
    summed = _nac_frame(2, 2)
    rows = slice(summed.extfov_margin_v, summed.extfov_margin_v + 128)
    left = summed.extfov_margin_u
    assert full.extfov_data_sensor_mask()[rows, left].all()
    mask = summed.extfov_data_sensor_mask()
    assert not mask[rows, left].any()
    assert not mask[rows, left + 127].any()
    assert mask[rows, left + 1].all()


def test_test_only_keys_are_stripped_from_nav_params() -> None:
    """The scene-level ``expected`` block is a third class the navigator never sees.

    ``expected`` is neither idealized nor truth: the assertion machinery reads
    it, but the boundary filter's default-deny keeps it out of ``nav_params``
    exactly as it keeps the truth keys out.
    """
    scene = _truth_exercising_scene()
    scene['expected'] = {'status': 'failed', 'confidence_tier': 'failed'}
    nav = _nav(scene)
    for key in TOP_LEVEL_TEST_ONLY_KEYS:
        assert not hasattr(nav, key)


def test_non_navigable_star_is_dropped_but_still_a_catalog_star_for_others() -> None:
    """A non-navigable star renders but is absent from the navigator's catalog.

    The ``navigable`` flag drives the boundary filter: a ``navigable: false``
    star is dropped from ``nav_params`` entirely (a confounder the navigator has
    no knowledge of), while navigable stars survive with their catalog values.
    """
    scene = _truth_exercising_scene()
    scene['stars'] = [
        star_entry(40.0, 40.0, 4.0, name='KNOWN', navigable=True),
        star_entry(60.0, 60.0, 4.2, name='CONFOUNDER', navigable=False),
    ]
    names = {star.name for star in _nav(scene).stars or ()}
    assert names == {'KNOWN'}


def test_a_withheld_body_is_left_out_of_the_navigator_view() -> None:
    """A body set ``navigable: false`` is absent from the navigator view's bodies."""
    names = {body.name for body in _nav(_truth_exercising_scene()).bodies or ()}
    assert names == {'LUMPY', 'ROUND', 'SATURN'}


def test_an_unnamed_body_after_a_withheld_one_keeps_its_scene_name() -> None:
    """An unnamed body keeps the name of its scene position when an earlier body is withheld."""
    scene = frame_scene(
        bodies=[
            {
                'navigable': False,
                'center_v': 20.0,
                'center_u': 20.0,
                'semi_a_km': 5.0,
                'semi_b_km': 5.0,
            },
            {'center_v': 60.0, 'center_u': 60.0, 'semi_a_km': 5.0, 'semi_b_km': 5.0},
        ]
    )
    view = _nav(scene)
    assert [body.name for body in view.bodies or ()] == ['SIM-BODY-2']


def test_a_withheld_body_is_drawn() -> None:
    """A withheld body still lights the frame."""
    scene = _truth_exercising_scene()
    without = copy.deepcopy(scene)
    without['bodies'] = [body for body in scene['bodies'] if body['name'] != _WITHHELD_BODY]
    image, _meta = render_scene(scene)
    image_without, _meta = render_scene(without)
    assert bool((image != image_without).any())


def test_withholding_a_body_leaves_the_rendered_image_unchanged() -> None:
    """The same scene with the body known to the navigator renders the same image."""
    scene = _truth_exercising_scene()
    known = copy.deepcopy(scene)
    for body in known['bodies']:
        if body['name'] == _WITHHELD_BODY:
            body['navigable'] = True
    image, _meta = render_scene(scene)
    image_known, _meta = render_scene(known)
    assert bool((image == image_known).all())


def test_withholding_a_body_leaves_the_body_masks_unchanged() -> None:
    """The same scene with the body known to the navigator gives the same body masks."""
    scene = _truth_exercising_scene()
    known = copy.deepcopy(scene)
    for body in known['bodies']:
        if body['name'] == _WITHHELD_BODY:
            body['navigable'] = True
    _image, meta = render_scene(scene)
    _image, meta_known = render_scene(known)
    masks = meta['body_mask_map']
    masks_known = meta_known['body_mask_map']
    assert bool(masks[_WITHHELD_BODY].any())
    assert masks.keys() == masks_known.keys()
    for name, mask in masks.items():
        assert bool((mask == masks_known[name]).all()), name


def test_the_render_truth_records_a_withheld_body() -> None:
    """The render's truth records the withheld body, flagged as unknown to the navigator."""
    _image, meta = render_scene(_truth_exercising_scene())
    assert meta['bodies'][_WITHHELD_BODY]['navigable'] is False


def test_the_withheld_body_is_left_without_a_navigator_model() -> None:
    """The production factory leaves the withheld body without a model."""
    _scene, roots = _navigator_side()
    names = {str(getattr(model, 'name', '')).upper() for model in roots[1:]}
    assert _WITHHELD_BODY not in names


def test_no_string_reachable_from_the_navigator_holds_a_withheld_bodys_name() -> None:
    """No navigator object exposes the withheld body's name."""
    _scene, roots = _navigator_side()
    leaks = [
        item
        for item in _reachable(roots)
        if isinstance(item, str) and _WITHHELD_BODY in item.upper()
    ]
    assert leaks == []


def test_the_navigator_view_cannot_be_changed() -> None:
    """The navigator view is frozen, so navigator code cannot change the scene through it."""
    body: IdealizedBody = (_nav(_truth_exercising_scene()).bodies or ())[0]
    with pytest.raises(dataclasses.FrozenInstanceError, match='semi_a_km'):
        body.semi_a_km = 999.0  # type: ignore[misc]


def _ringlet(**keys: Any) -> dict[str, Any]:
    """A small ringlet entry in the corner of the frame, with ``keys`` added.

    Parameters:
        **keys: Further feature keys, such as ``name`` or ``navigable``.

    Returns:
        The feature mapping.
    """
    return {
        'kind': 'ringlet',
        'tau': 1.0,
        'width_km': 3.0,
        'orbit': {'a_km': 4.0, 'ae_km': 0.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 0.0},
        **keys,
    }


def test_an_unnamed_ring_feature_after_a_withheld_one_keeps_its_scene_name() -> None:
    """An unnamed ring feature keeps the name of its scene position behind a withheld one."""
    scene = with_ring_planet(
        frame_scene(
            ring_system={
                'geometry': {
                    'center_v': 12.0,
                    'center_u': 12.0,
                    'opening_deg_obs': 30.0,
                    'node_deg': 25.0,
                },
                'range_km': 300000.0,
                'features': [
                    _ringlet(name='A'),
                    _ringlet(navigable=True),
                    _ringlet(navigable=True, name='RING-FEATURE-1'),
                ],
            }
        )
    )
    ring_system = _nav(scene).ring_system
    assert ring_system is not None
    assert [feature.name for feature in ring_system.features or ()] == [
        'RING-FEATURE-2',
        'RING-FEATURE-1',
    ]


def test_nav_override_rename_keeps_the_original_bodys_table_radii() -> None:
    """A rename to an uncataloged name leaves the axes omitted by the override at the original's."""
    scene = body_scene(body={'range_km': 500000.0, 'nav_override': {'name': 'CUSTOM'}})
    entry = scene['bodies'][0]
    for key in ('semi_a_km', 'semi_b_km', 'semi_c_km'):
        entry.pop(key, None)
    body = (_nav(scene).bodies or ())[0]
    assert body.name == 'CUSTOM'
    assert body.semi_axes_km() == pytest.approx((762.4, 765.0, 763.1))


def test_nav_override_rename_to_a_cataloged_name_keeps_the_original_axes() -> None:
    """An uncataloged body keeps its own axes when renamed to a cataloged body."""
    scene = body_scene(
        body={
            'name': 'MYSTERY',
            'range_km': 500000.0,
            'semi_a_km': 20.0,
            'semi_b_km': 30.0,
            'nav_override': {'name': 'RHEA'},
        }
    )
    scene['bodies'][0].pop('semi_c_km', None)
    body = (_nav(scene).bodies or ())[0]
    assert body.semi_axes_km() == pytest.approx((20.0, 30.0, 20.0))


def test_nav_override_rename_keeps_the_axes_of_the_active_configuration(
    nav_config_with: NavConfigWith,
) -> None:
    """A rename to the same name keeps the radii given to the body by the active configuration."""
    config = nav_config_with(
        {'sky': {'bodies': {'shape': {'RHEA': {'radii_km': [90.0, 80.0, 70.0]}}}}}
    )
    scene = body_scene(body={'range_km': 500000.0, 'nav_override': {'name': 'RHEA'}})
    for key in ('semi_a_km', 'semi_b_km', 'semi_c_km'):
        scene['bodies'][0].pop(key, None)
    body = (build_nav_params(parse_scene(scene, source='boundary_probe'), config).bodies or ())[0]
    assert body.semi_axes_km() == pytest.approx((70.0, 90.0, 80.0))
