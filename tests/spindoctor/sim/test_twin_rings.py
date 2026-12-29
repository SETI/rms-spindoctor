"""Tests for the rings of a simulated twin of a real frame.

The optical-depth table and the script that builds it are checked here without the
archive; the rebuild from the Voyager volume is an integration test.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import typed_ring_feature

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.obs.sim_oops_ring import _ring_axes
from spindoctor.obs.sim_real_frame import FlatCamera
from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.rings.footprint import PlacedFeature, accumulate_feature
from spindoctor.sim.render.rings.photometry import ring_reflection_factor
from spindoctor.sim.render.rings.profiles import FeatureBoundaries, feature_tau
from spindoctor.sim.scene.boundary import build_nav_params
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.ring_catalog import CatalogRings, catalog_ring_features
from spindoctor.sim.scene.truth import drawn_body
from spindoctor.sim.scene.truth_ring import DEFAULT_RING_PHASE_G
from spindoctor.sim.scene.validate import parse_scene, validate_sim_params
from spindoctor.sim.shared.lighting import henyey_greenstein_phase
from spindoctor.sim.shared.ring import compute_orbit_radii, ring_orbit
from spindoctor.sim.shared.ring_layout import ring_feature_layout
from spindoctor.sim.shared.ring_projection import RingProjection, ring_planet_rotation_z_deg
from spindoctor.sim.twin_rings import (
    SATURN_RING_REGIONS,
    SATURN_TAU_FILE,
    RingPlane,
    _assign_parents,
    _Band,
    _orbit_reach_km,
    _read_bands,
    _ringlet_albedos,
    _two_sided_bands,
    fit_ring_plane,
    load_saturn_tau,
    ring_features_for_view,
    ring_plane_geometry,
    ring_planet_entry,
    ring_system_entry,
    undrawn_rings,
)

_BUILDER_PATH = (
    Path(__file__).resolve().parents[3] / 'util' / 'ring_profiles' / 'derive_saturn_tau.py'
)
_VOLUME = Path('volumes/VG_28xx/VG_2810')


def _load_builder() -> ModuleType:
    """Load ``util/ring_profiles/derive_saturn_tau.py`` as a uniquely named module."""
    spec = importlib.util.spec_from_file_location('derive_saturn_tau', _BUILDER_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # The script's dataclasses resolve their annotations through the module registry.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_the_optical_depth_table_runs_at_four_km_over_the_profile_range() -> None:
    """The table spans the radii shared by both Voyager profiles, at their 4 km step."""
    profile = load_saturn_tau()
    assert profile.radius_km[0] == 74000.0
    assert profile.radius_km[-1] == 138700.0
    assert np.allclose(np.diff(profile.radius_km), 4.0)


def test_the_optical_depth_is_finite_and_within_the_inversion_grid() -> None:
    """Every sample is a finite, non-negative optical depth no larger than the grid's top."""
    tau = load_saturn_tau().tau
    assert np.all(np.isfinite(tau))
    assert tau.min() >= 0.0
    assert tau.max() <= 5.0


def test_the_albedo_is_finite_and_within_the_inversion_bounds() -> None:
    """Every sample's albedo lies between the inversion's bounds of 0.05 and 4."""
    albedo = load_saturn_tau().albedo
    assert np.all(np.isfinite(albedo))
    assert albedo.min() >= 0.05
    assert albedo.max() <= 4.0


def test_the_b_ring_is_thicker_than_the_c_ring_in_the_table() -> None:
    """The median optical depth of the B ring exceeds the C ring's."""
    profile = load_saturn_tau()

    def median(region: str) -> float:
        inner, outer = SATURN_RING_REGIONS[region]
        inside = (profile.radius_km >= inner) & (profile.radius_km < outer)
        return float(np.median(profile.tau[inside]))

    assert median('B') > median('C')


def test_the_table_header_states_its_source_and_how_to_regenerate_it() -> None:
    """The file's header states the volume, the two products, and the script."""
    header = SATURN_TAU_FILE.read_text().split('radius_km,tau')[0]
    assert 'Showalter and Gordon (2004)' in header
    assert 'VG_2810' in header
    assert 'IS2_P0001_V01_KM004' in header
    assert 'IS1_P0001_V01_KM004' in header
    assert 'util/ring_profiles/derive_saturn_tau.py' in header


def test_the_regions_are_contiguous_and_increasing() -> None:
    """Each region starts where the one before it ends."""
    edges = list(SATURN_RING_REGIONS.values())
    assert all(low < high for low, high in edges)
    assert all(a[1] == b[0] for a, b in pairwise(edges))


def test_the_inversion_recovers_an_optical_depth_from_its_two_brightnesses() -> None:
    """Brightnesses made by the renderer's photometry invert to the optical depth that made them."""
    builder = _load_builder()
    lit = builder.Geometry(incidence_deg=81.95, emission_deg=66.7, phase_deg=47.0)
    dark = builder.Geometry(incidence_deg=86.13, emission_deg=101.9, phase_deg=46.6)
    tau = np.concatenate([np.linspace(0.1, 0.8, 100), np.linspace(0.8, 0.1, 100)])
    albedo = 0.6

    def brightness(geometry: Any) -> np.ndarray:
        phase = henyey_greenstein_phase(DEFAULT_RING_PHASE_G, geometry.phase_rad)
        factor = ring_reflection_factor(
            tau,
            geometry.mu,
            geometry.mu0,
            lit=geometry.lit,
        )
        return np.asarray(albedo * phase / 4.0 * factor)

    found, found_albedo = builder.invert(brightness(lit), brightness(dark), lit=lit, dark=dark)
    assert found == pytest.approx(tau, rel=0.15)
    assert found_albedo == pytest.approx(albedo, rel=0.15)


def test_the_registration_finds_a_shift_between_the_profiles() -> None:
    """A dark profile displaced by 6 km is read back at the lit profile's radii."""
    builder = _load_builder()
    radius = np.arange(74000.0, 80000.0, 4.0)
    rng = np.random.default_rng(3)
    walk = np.convolve(rng.normal(size=radius.size + 40), np.ones(5) / 5, mode='same')

    def edges(offset: float) -> np.ndarray:
        ridges = np.zeros(radius.size)
        for center in np.arange(74100.0, 80000.0, 137.0):
            ridges += 0.02 * np.exp(-0.5 * ((radius - center - offset) / 12.0) ** 2)
        return ridges + 0.0005 * walk[: radius.size]

    geometry = builder.Geometry(incidence_deg=80.0, emission_deg=60.0, phase_deg=40.0)

    def profile(offset: float) -> Any:
        return builder.Profile(
            label='x',
            radius_km=radius,
            i_over_f=edges(offset),
            geometry=geometry,
            start_time='1981-01-01',
            interval_km=4.0,
        )

    registered, shift = builder.register_dark(profile(0.0), profile(-6.0))
    assert float(np.median(shift)) == pytest.approx(-6.0, abs=1.0)
    assert registered[len(radius) // 2] == pytest.approx(edges(0.0)[len(radius) // 2], abs=0.01)


def test_the_closure_of_a_table_made_by_the_renderer_is_exact() -> None:
    """With an albedo at each radius, the renderer reproduces a table's brightnesses."""
    builder = _load_builder()
    lit = builder.Geometry(incidence_deg=81.95, emission_deg=66.7, phase_deg=47.0)
    radius = np.arange(100000.0, 101000.0, 4.0)
    tau = np.full(radius.size, 0.3)
    phase = henyey_greenstein_phase(DEFAULT_RING_PHASE_G, lit.phase_rad)
    values = 0.5 * phase / 4.0 * ring_reflection_factor(tau, lit.mu, lit.mu0, lit=lit.lit)
    report = builder.closure(tau, radius, {'lit': (values, lit)})
    region = next(item for item in report if item.region == 'B')
    assert region.rms_relative == pytest.approx(0.0, abs=1e-9)
    assert math.isclose(region.albedo, 0.5, rel_tol=1e-9)


@pytest.mark.integration
def test_the_packaged_table_is_the_table_the_builder_makes() -> None:
    """Rebuilding the table from the Voyager volume reproduces the packaged file."""
    holdings = os.environ.get('PDS3_HOLDINGS_DIR', '')
    volume = Path(holdings) / _VOLUME
    if not holdings or not volume.is_dir():
        pytest.skip('needs a local PDS3_HOLDINGS_DIR carrying VG_2810')
    text, _single, _fitted = _load_builder().build(volume)
    assert text == SATURN_TAU_FILE.read_text()


@pytest.mark.integration
def test_the_renderers_photometry_of_the_table_closes_on_each_profile() -> None:
    """The per-radius albedo reproduces both profiles to 5 percent, region by region."""
    holdings = os.environ.get('PDS3_HOLDINGS_DIR', '')
    volume = Path(holdings) / _VOLUME
    if not holdings or not volume.is_dir():
        pytest.skip('needs a local PDS3_HOLDINGS_DIR carrying VG_2810')
    _text, _single, fitted = _load_builder().build(volume)
    assert max(item.rms_relative for item in fitted) < 0.05


def _off_frame_planet_scene() -> dict[str, Any]:
    """A 64 by 64 frame whose ring planet lies far off the detector, as in a ring twin."""
    return {
        'instrument': 'coiss_nac',
        'size_v': 64,
        'size_u': 64,
        'random_seed': 1,
        'exposure_sec': 1.0,
        'time': 0.0,
        'camera_projection': 'perspective',
        'sun': {'illumination_angle': 270.0, 'phase_angle': 50.0},
        'bodies': [
            {
                'name': 'SATURN',
                'center_v': -20000.0,
                'center_u': 226548.0,
                'semi_a_km': 55636.0,
                'semi_b_km': 61678.0,
                'semi_c_km': 61678.0,
                'range_km': 163084.0,
                'sub_observer_lat_deg': 25.0,
            }
        ],
        'ring_system': {
            'planet': 'SATURN',
            'range_km': 163084.0,
            'geometry': {
                'center_v': -20000.0,
                'center_u': 226548.0,
                'opening_deg_obs': 25.0,
                'node_deg': -60.0,
            },
            'features': [
                {
                    'kind': 'edge',
                    'tau': 0.5,
                    'side': 'in',
                    'orbit': {'a_km': 133423.0},
                    'name': 'EDGE',
                }
            ],
        },
    }


def test_a_ring_planet_far_off_the_detector_validates_and_renders() -> None:
    """A planet 6e4 px in radius, centered 2e5 px away, draws a finite frame with its rings."""
    image, _meta = render_scene(_off_frame_planet_scene(), source='off_frame_planet')
    assert image.shape == (64, 64)
    assert np.all(np.isfinite(image))


_FLAT = FlatCamera(size_v=1000, size_u=1000, rad_per_px=1.0e-5)


@pytest.mark.parametrize(
    ('offset_vu', 'opening_deg', 'node_deg'),
    [
        ((0.0, 0.0), 30.0, 0.0),
        ((120.0, -300.0), 25.0, -61.7),
        ((2.0e4, 2.2e5), -12.0, 143.0),
        ((-1.5e5, 4.0e4), 3.0, 90.0),
    ],
)
def test_a_ring_plane_round_trips_through_the_scenes_ring_axes(
    offset_vu: tuple[float, float], opening_deg: float, node_deg: float
) -> None:
    """The opening and node recovered from a center and pole rebuild that pole in the scene."""
    center = _FLAT.los_from_flat(
        np.array([_FLAT.size_v / 2 + offset_vu[0], _FLAT.size_u / 2 + offset_vu[1]])
    )
    # The scene's sight is the unnormalized pinhole direction through the center pixel.
    pole = _ring_axes(opening_deg, node_deg, center)[2]
    plane = ring_plane_geometry(1.0e5 * center, pole, flat=_FLAT, planet='saturn')
    assert plane.opening_deg == pytest.approx(opening_deg, abs=1e-9)
    assert plane.node_deg == pytest.approx(node_deg, abs=1e-6)
    assert plane.center_v == pytest.approx(_FLAT.size_v / 2 + offset_vu[0], abs=1e-6)
    assert plane.center_u == pytest.approx(_FLAT.size_u / 2 + offset_vu[1], abs=1e-6)
    assert plane.range_km == pytest.approx(1.0e5)
    assert plane.planet == 'SATURN'


def test_the_catalogs_longitude_origin_is_read_from_the_ring_frames_x_axis() -> None:
    """A ring frame whose x axis lies 37 degrees behind the scene's node puts the scene's
    longitude origin at 37 degrees in the catalog's longitudes."""
    center = _FLAT.los_from_flat(np.array([_FLAT.size_v / 2 + 120.0, _FLAT.size_u / 2 - 300.0]))
    axis_x, axis_y, pole = _ring_axes(25.0, -61.7, center)
    turn = math.radians(37.0)
    ring_x = math.cos(turn) * axis_x - math.sin(turn) * axis_y
    plane = ring_plane_geometry(1.0e5 * center, pole, flat=_FLAT, planet='saturn', ring_x=ring_x)
    assert plane.catalog_longitude_deg == pytest.approx(37.0, abs=1e-6)


def test_the_catalogs_phases_are_turned_into_the_scenes_longitudes() -> None:
    """With the origin 30 degrees from the catalog's, each pericenter and mode phase is 30 less."""
    kwargs: dict[str, Any] = {
        'time': _TIME,
        'radii_km': (87400.0, 87600.0),
        'factors': {'C': 1.0},
        'config': DEFAULT_CONFIG,
    }
    plain = next(
        f for f in ring_features_for_view(**kwargs).features if f['name'] == 'MAXWELL_RINGLET'
    )
    turned = next(
        f
        for f in ring_features_for_view(catalog_longitude_deg=30.0, **kwargs).features
        if f['name'] == 'MAXWELL_RINGLET'
    )
    assert turned['outer_orbit']['long_peri_deg'] == pytest.approx(
        plain['outer_orbit']['long_peri_deg'] - 30.0
    )
    assert turned['outer_orbit']['modes'][0]['peri_deg'] == pytest.approx(
        plain['outer_orbit']['modes'][0]['peri_deg'] - 30.0
    )
    assert turned['outer_orbit']['ae_km'] == plain['outer_orbit']['ae_km']


def test_a_view_that_barely_overlaps_a_region_draws_no_sheet_of_it() -> None:
    """A view whose widened span overlaps the B ring by 0.00001 km leaves out the B sheet."""
    features = ring_features_for_view(
        time=_TIME,
        radii_km=(91650.00001, 91750.00001),
        factors=dict.fromkeys(SATURN_RING_REGIONS, 1.0),
        config=DEFAULT_CONFIG,
    ).features
    assert not [f for f in features if f['name'].startswith('SHEET-B')]


def test_a_breathing_modes_phase_is_not_a_longitude() -> None:
    """A breathing mode, whose m is 0, keeps its phase when the origin turns."""
    kwargs: dict[str, Any] = {
        'time': _TIME,
        'radii_km': (77800.0, 77950.0),
        'factors': {'C': 1.0},
        'config': DEFAULT_CONFIG,
    }
    modes = [
        mode
        for f in ring_features_for_view(catalog_longitude_deg=30.0, **kwargs).features
        if f['name'] == 'TITAN_RINGLET'
        for mode in f['orbit']['modes']
        if mode['m'] == 0
    ]
    plain = [
        mode
        for f in ring_features_for_view(**kwargs).features
        if f['name'] == 'TITAN_RINGLET'
        for mode in f['orbit']['modes']
        if mode['m'] == 0
    ]
    assert modes
    assert modes == plain


def test_a_face_on_ring_plane_has_the_default_node() -> None:
    """A face-on plane has an opening of 90 degrees and the default node of 0 degrees."""
    plane = ring_plane_geometry(
        np.array([0.0, 0.0, 1.0e5]), np.array([0.0, 0.0, -1.0]), flat=_FLAT, planet='SATURN'
    )
    assert plane.opening_deg == pytest.approx(90.0)
    assert plane.node_deg == 0.0


def test_a_ring_planet_states_the_pose_the_scene_requires() -> None:
    """The planet entry of a ring plane agrees with the ring system as the validator reads it."""
    scene = _off_frame_planet_scene()
    flat = FlatCamera(
        size_v=scene['size_v'],
        size_u=scene['size_u'],
        rad_per_px=resolve_frame_rad_per_px(scene['instrument'], 1),
    )
    plane = ring_plane_geometry(
        np.array([2.0e4, -3.0e3, 1.0e5]), np.array([0.1, -0.2, -0.97]), flat=flat, planet='SATURN'
    )
    scene['ring_system'] = {**ring_system_entry(plane), 'features': []}
    scene['bodies'] = [
        ring_planet_entry(
            {
                'name': 'SATURN',
                'center_v': 1.0,
                'center_u': 2.0,
                'semi_a_km': 5.0e4,
                'semi_b_km': 6.0e4,
                'semi_c_km': 6.0e4 * (1.0 + 1e-9),
                'range_km': 1.0,
                'rotation_z': 7.0,
                'sub_observer_lat_deg': 1.0,
                'sub_observer_lon_deg': 12.0,
            },
            plane,
        )
    ]
    scene['bodies'][0]['normal_albedo'] = 0.5
    validate_sim_params(scene, source='ring_planet_pose')
    assert 'sub_observer_lon_deg' not in scene['bodies'][0]


def test_a_ring_planet_entry_states_no_rotation() -> None:
    """A twin is drawn in perspective, where the planet's rotation comes from the geometry."""
    scene = _off_frame_planet_scene()
    flat = FlatCamera(
        size_v=scene['size_v'],
        size_u=scene['size_u'],
        rad_per_px=resolve_frame_rad_per_px(scene['instrument'], 1),
    )
    plane = ring_plane_geometry(
        np.array([2.0e4, -3.0e3, 1.0e5]), np.array([0.1, -0.2, -0.97]), flat=flat, planet='SATURN'
    )
    body = {'name': 'SATURN', 'semi_b_km': 6.0e4, 'rotation_z': 7.0}
    assert 'rotation_z' not in ring_planet_entry(body, plane)


def _off_frame_perspective_turn(scene: dict[str, Any]) -> float:
    """The rotation that puts the off-frame planet's pole on the ring pole in perspective."""
    geometry = scene['ring_system']['geometry']
    detector = scene.get('detector', {})
    return ring_planet_rotation_z_deg(
        RingProjection(
            geometry['opening_deg_obs'],
            geometry['node_deg'],
            distance=1.0
            / resolve_frame_rad_per_px(
                scene['instrument'],
                detector.get('binning', 1),
                detector.get('sky_pixel_scale_arcsec'),
            ),
            axis_dv=geometry['center_v'] - scene['size_v'] / 2.0,
            axis_du=geometry['center_u'] - scene['size_u'] / 2.0,
        )
    )


def test_a_perspective_scene_stays_valid_when_its_plate_scale_changes() -> None:
    """The planet's turn follows the plate scale, so changing the scale leaves the scene valid."""
    scene = _off_frame_planet_scene()
    scene['bodies'][0]['rotation_z'] = _off_frame_perspective_turn(scene)
    scene['detector'] = {'sky_pixel_scale_arcsec': 1.3}
    validate_sim_params(scene, source='plate_scale_edit')


def test_a_perspective_ring_planet_is_drawn_with_the_turn_onto_the_ring_pole() -> None:
    """The drawn planet takes the perspective turn at the ring center, whatever it states."""
    scene = _off_frame_planet_scene()
    scene['bodies'][0]['rotation_z'] = 240.0
    drawn = drawn_body(parse_scene(scene, source='drawn_turn'), 0)
    assert drawn.rotation_z == pytest.approx(_off_frame_perspective_turn(scene), abs=1e-9)


def test_the_navigator_sees_the_perspective_ring_planet_as_it_is_drawn() -> None:
    """The navigator's view of the planet carries the drawn turn in place of the stated one."""
    scene = _off_frame_planet_scene()
    scene['bodies'][0]['rotation_z'] = 240.0
    view = build_nav_params(parse_scene(scene, source='navigator_turn'))
    assert (view.bodies or ())[0].rotation_z == pytest.approx(
        _off_frame_perspective_turn(scene), abs=1e-9
    )


def test_an_automatic_scene_refuses_a_rotation_other_than_the_node_turn() -> None:
    """Outside a perspective scene, the planet's rotation is 180 minus the node angle."""
    scene = _off_frame_planet_scene()
    scene['camera_projection'] = 'auto'
    scene['bodies'][0]['rotation_z'] = _off_frame_perspective_turn(scene)
    with pytest.raises(SimSceneValidationError, match=r'180 minus the node angle, 240\.0'):
        validate_sim_params(scene, source='auto_turn')


_TIME = 5.4e8


def _planet_and_rings(features: list[dict[str, Any]]) -> dict[str, Any]:
    """The off-frame planet scene with the given ring features and the catalog's epoch."""
    scene = _off_frame_planet_scene()
    scene['ring_system']['features'] = features
    scene['ring_epoch'] = 2.5e8
    return scene


def test_a_gap_takes_the_depth_the_table_shows_between_its_edges() -> None:
    """A gap in a flat sheet of 0.5 takes the optical depth that leaves 0.1 inside it."""
    radius = np.arange(100000.0, 101000.0, 4.0)
    tau = np.full(radius.size, 0.5)
    tau[(radius > 100400.0) & (radius < 100600.0)] = 0.1
    band = _Band(
        feature={'kind': 'gap', 'tau': 0.0}, inner=100400.0, outer=100600.0,
        reach_inner=0.0, reach_outer=0.0,
    )  # fmt: skip
    _radius, filled, _albedo, shoulders = _read_bands(
        radius, tau, np.full(radius.size, 0.5), [band]
    )
    assert band.feature['tau'] == pytest.approx(0.4)
    assert np.all(filled == 0.5)
    assert shoulders == []


def test_a_ringlet_narrower_than_the_resolution_keeps_its_equivalent_width() -> None:
    """A 2 km ringlet on an empty sheet keeps the equivalent width of its samples."""
    radius = np.arange(100000.0, 100400.0, 4.0)
    tau = np.zeros(radius.size)
    # The ringlet, blurred to the profile's 5 km resolution, lands on one 4 km sample.
    tau[(radius > 100198.0) & (radius < 100203.0)] = 2.0 / 5.0
    band = _Band(
        feature={'kind': 'ringlet', 'tau': 0.0}, inner=100199.0, outer=100201.0,
        reach_inner=0.0, reach_outer=0.0,
    )  # fmt: skip
    _read_bands(radius, tau, np.full(radius.size, 0.5), [band])
    sampled = float(tau.sum() * 4.0)
    assert band.feature['tau'] * 2.0 == pytest.approx(sampled, rel=1e-9)


def test_a_ringlet_inside_a_gap_adds_to_the_gaps_level() -> None:
    """A ringlet in a gap reads its excess over the gap's interior level."""
    radius = np.arange(100000.0, 101000.0, 4.0)
    tau = np.full(radius.size, 0.5)
    tau[(radius > 100200.0) & (radius < 100800.0)] = 0.1
    tau[(radius > 100450.0) & (radius < 100550.0)] = 0.3
    gap = _Band(
        feature={'kind': 'gap', 'tau': 0.0}, inner=100200.0, outer=100800.0,
        reach_inner=0.0, reach_outer=0.0,
    )  # fmt: skip
    ringlet = _Band(
        feature={'kind': 'ringlet', 'tau': 0.0}, inner=100450.0, outer=100550.0,
        reach_inner=0.0, reach_outer=0.0, parent=gap,
    )  # fmt: skip
    _read_bands(radius, tau, np.full(radius.size, 0.5), [gap, ringlet])
    assert gap.feature['tau'] == pytest.approx(0.4)
    assert ringlet.feature['tau'] == pytest.approx(0.2, abs=0.02)


def test_the_sheet_inside_a_gap_takes_the_albedo_of_what_the_gap_leaves() -> None:
    """The sheet inside a gap takes the albedo of the gap's interior.

    The interior has optical depth 0.1 and albedo 0.1, and the sheet around the gap has
    albedo 0.5.
    """
    radius = np.arange(100000.0, 101000.0, 4.0)
    tau = np.full(radius.size, 0.5)
    albedo = np.full(radius.size, 0.5)
    interior = (radius > 100400.0) & (radius < 100600.0)
    tau[interior] = 0.1
    albedo[interior] = 0.1
    band = _Band(
        feature={'kind': 'gap', 'tau': 0.0}, inner=100400.0, outer=100600.0,
        reach_inner=0.0, reach_outer=0.0,
    )  # fmt: skip
    stepped, _filled, filled_albedo, _clusters = _read_bands(radius, tau, albedo, [band])
    inside = (stepped > 100400.0) & (stepped < 100600.0)
    np.testing.assert_allclose(filled_albedo[inside], 0.1)


def test_a_band_without_a_ring_beside_it_keeps_the_table() -> None:
    """A gap whose window covers the whole table has no level to read and is not drawn."""
    radius = np.arange(100000.0, 101000.0, 4.0)
    tau = np.where((radius > 100400.0) & (radius < 100600.0), 0.1, 0.5)
    band = _Band(
        feature={'kind': 'gap', 'tau': 1.0}, inner=99900.0, outer=101100.0,
        reach_inner=0.0, reach_outer=0.0,
    )  # fmt: skip
    _radius, filled, _albedo, _shoulders = _read_bands(
        radius, tau, np.full(radius.size, 0.5), [band]
    )
    np.testing.assert_array_equal(filled, tau)
    assert band.feature['tau'] == 0.0
    assert not band.baseline


@pytest.mark.parametrize(('radius_km', 'level'), [(100399.5, 0.14), (100600.5, 0.013)])
def test_each_side_of_a_gap_keeps_its_own_level_up_to_the_edge(
    radius_km: float, level: float
) -> None:
    """Beside a gap whose two sides differ, as at the Maxwell gap, each side keeps its level.

    The table is 0.14 inward of the gap and 0.013 outward of it.  Half a kilometer outside
    each edge, inside the gap's window, the sheet has the level of its own side.
    """
    radius = np.arange(100000.0, 101000.0, 4.0)
    tau = np.where(radius < 100400.0, 0.14, np.where(radius > 100600.0, 0.013, 0.0))
    band = _Band(
        feature={'kind': 'gap', 'tau': 0.0}, inner=100400.0, outer=100600.0,
        reach_inner=0.0, reach_outer=0.0,
    )  # fmt: skip
    stepped, filled, _albedo, _clusters = _read_bands(
        radius, tau, np.full(radius.size, 0.5), [band]
    )
    assert float(np.interp(radius_km, stepped, filled)) == pytest.approx(level)


def _composed(
    features: list[dict[str, Any]], radius_km: float, *, lam: float, epoch: float, time: float
) -> tuple[float, float]:
    """The optical depth and albedo composed by the renderer at one radius and longitude.

    Each feature's edges are drawn at the radii of its orbits at the longitude, from the
    epoch to the time.  A gap's optical depth is subtracted, and the gap does not enter the
    albedo's mean, which is weighted by each other feature's optical depth.
    """
    radii = np.array([radius_km])
    total = weight = weighted = 0.0
    for entry in features:
        feature = typed_ring_feature(entry)
        layout = ring_feature_layout(feature, scale=1.0, km_per_pixel=1.0)

        def edge(orbit: Any) -> Any:
            return compute_orbit_radii(
                np.array([lam]), ring_orbit(orbit, km_per_pixel=1.0), epoch=epoch, time=time
            )

        outer = getattr(feature, 'outer_orbit', None)
        bounds = FeatureBoundaries(
            inner=edge(feature.orbit), outer=None if outer is None else edge(outer)
        )
        tau = float(feature_tau(layout, radii, bounds)[0])
        if layout.subtracts:
            total -= tau
            continue
        total += tau
        weight += tau
        weighted += tau * float(entry['albedo'])
    return total, weighted / weight if weight > 0.0 else 0.0


def _composed_tau(
    features: list[dict[str, Any]], radius_km: float, *, lam: float, epoch: float, time: float
) -> float:
    """The optical depth composed by the renderer at one radius and longitude."""
    return _composed(features, radius_km, lam=lam, epoch=epoch, time=time)[0]


def _huygens_farthest(factors: dict[str, float]) -> tuple[Any, float, float]:
    """The features of a view of the B ring's outer edge, at 3e8 s, with the longitude
    where the drawn edge lies farthest out and the drawn edge's radius there."""
    time = 3.0e8
    rings = ring_features_for_view(
        time=time, radii_km=(117000.0, 118500.0), factors=factors, config=DEFAULT_CONFIG
    )
    gap = next(f for f in rings.features if f['name'] == 'HUYGENS_GAP')
    lam = np.linspace(0.0, 2.0 * math.pi, 7200, endpoint=False)
    orbit = ring_orbit(typed_ring_feature(gap).orbit, km_per_pixel=1.0)
    drawn = compute_orbit_radii(lam, orbit, epoch=rings.ring_epoch, time=time)
    return rings, float(lam[int(np.argmax(drawn))]), float(drawn.max())


def test_the_b_ring_keeps_its_factor_up_to_its_drawn_edge() -> None:
    """1 km inside the B ring's drawn edge, where it lies farthest out, the albedo is the
    B ring's: a Cassini Division factor of 2 instead of 0.5 leaves it as it is.

    The edge lies outside the B ring's radius of 117,507 km there.
    """
    albedos = []
    for division in (0.5, 2.0):
        rings, lam, edge = _huygens_farthest({'B': 0.5, 'CD': division})
        assert edge > SATURN_RING_REGIONS['B'][1]
        albedos.append(
            _composed(rings.features, edge - 1.0, lam=lam, epoch=rings.ring_epoch, time=3.0e8)[1]
        )
    assert albedos[1] == pytest.approx(albedos[0], rel=1e-6)


def test_the_b_ring_composes_its_factor_alone_up_to_its_drawn_edge() -> None:
    """1 km inside the B ring's drawn edge, where it lies farthest out, the albedo scales
    with the B ring's factor: 0.08 gives half the albedo of 0.16, beside a Cassini
    Division factor of 1.

    The Cassini Division's sheet does not lie under the B ring there.
    """
    albedos = []
    for b_ring in (0.08, 0.16):
        rings, lam, edge = _huygens_farthest({'B': b_ring, 'CD': 1.0})
        albedos.append(
            _composed(rings.features, edge - 1.0, lam=lam, epoch=rings.ring_epoch, time=3.0e8)[1]
        )
    assert albedos[0] == pytest.approx(0.5 * albedos[1], rel=1e-9)


def test_the_b_ring_sheet_ends_on_the_circle_inside_the_huygens_gap() -> None:
    """The B ring's sheet ends on the circle where the middle piece of the Huygens gap's
    sheet starts, and the Cassini Division's starts on the circle as far outside the gap's
    inner edge.  The floor between them starts on the drawn edge, and the features carry
    the gap's inner orbit as the B ring's outer edge."""
    rings = ring_features_for_view(
        time=3.0e8, radii_km=(117000.0, 118500.0), factors={'B': 1.0, 'CD': 1.0},
        config=DEFAULT_CONFIG,
    )  # fmt: skip
    shoulder = next(f for f in rings.features if f['name'] == 'HUYGENS_GAP-INNER-SHOULDER')
    circle = shoulder['orbit']['a_km']
    b_ring = next(f for f in rings.features if f['name'] == 'SHEET-B')
    division = next(f for f in rings.features if f['name'] == 'SHEET-CD')
    floor = next(f for f in rings.features if f['name'] == 'HUYGENS_GAP-INNER-FLOOR')
    gap = next(f for f in rings.features if f['name'] == 'HUYGENS_GAP')
    far = 2.0 * gap['orbit']['a_km'] - circle
    assert b_ring['orbit']['a_km'] + b_ring['profile'][-1]['offset_km'] == pytest.approx(circle)
    assert division['orbit']['a_km'] == pytest.approx(far)
    assert floor['orbit'] == gap['orbit']
    assert floor['outer_orbit']['a_km'] == pytest.approx(far)
    assert rings.b_ring_edge == gap['orbit']


def test_a_b_only_view_ends_the_b_ring_at_its_radius() -> None:
    """Without the Cassini Division, the Huygens gap is not drawn, and the features do not
    carry an edge for the B ring."""
    rings = ring_features_for_view(
        time=3.0e8, radii_km=(117000.0, 117400.0), factors={'B': 1.0}, config=DEFAULT_CONFIG
    )
    assert rings.b_ring_edge is None


def test_the_ring_beside_an_eccentric_edge_keeps_its_level_up_to_the_drawn_edge() -> None:
    """Just inside the B ring's outer edge, where it lies farthest out, the B ring keeps its level.

    The edge is the Huygens gap's inner edge, whose orbit strays up to 119.5 km from its
    semimajor axis.  The middle piece of the gap's sheet starts on the circle 127.1 km
    inside the semimajor axis, that reach plus the edge's declared uncertainty of 7.56 km,
    at the Cassini Division's level of 0.063.  At the longitude
    where the drawn edge is farthest out, the optical depth 1 km inside it is the B ring's,
    read 5 km inside that circle.
    """
    time = 3.0e8
    rings, farthest, edge = _huygens_farthest({'B': 1.0, 'CD': 1.0})
    catalog = catalog_ring_features(
        'SATURN', time=time, ringlet_tau=1.0, gap_tau=1.0, edge_tau=1.0, navigable=False,
        radii_km=(117000.0, 118500.0), config=DEFAULT_CONFIG,
    )  # fmt: skip
    band = next(
        b
        for b in _two_sided_bands(list(catalog.features), height_shift=(0.0, 0.0))
        if b.feature['name'] == 'HUYGENS_GAP'
    )
    circle = band.inner - band.reach_inner

    def composed(radius_km: float) -> float:
        return _composed_tau(
            rings.features, radius_km, lam=farthest, epoch=rings.ring_epoch, time=time
        )

    assert composed(edge - 1.0) == pytest.approx(composed(circle - 5.0), rel=1e-6)


def test_a_ringlet_raised_in_the_view_keeps_its_depth() -> None:
    """At a 2 degree opening, the Strange ringlet keeps the depth read without heights.

    The view shows the ringlet's 7.44 km height up to 238 km from its radius, so its window
    covers the whole interior of the Huygens gap around it.  The table holds the ringlet at
    its radius, so the gap's interior, and the ringlet's depth over it, are read there.
    """
    plane = RingPlane(
        planet='SATURN', center_v=0.0, center_u=0.0, range_km=1.0e6, opening_deg=2.0,
        node_deg=0.0,
    )  # fmt: skip

    def depth(height_shift: tuple[float, float]) -> float:
        rings = ring_features_for_view(
            time=3.0e8, radii_km=(117000.0, 118500.0), factors={'B': 1.0, 'CD': 1.0},
            config=DEFAULT_CONFIG, height_shift=height_shift,
        )  # fmt: skip
        return float(next(f['tau'] for f in rings.features if f['name'] == 'STRANGE_RINGLET'))

    assert depth(plane.height_shift()) == pytest.approx(depth((0.0, 0.0)), rel=1e-9)


def _view_features(opening_deg: float) -> dict[str, dict[str, Any]]:
    """The features of a view of the main rings from 1e6 km at an opening angle, by name.

    An opening of 0 leaves the heights out.
    """
    shift = (0.0, 0.0)
    if opening_deg:
        shift = RingPlane(
            planet='SATURN', center_v=0.0, center_u=0.0, range_km=1.0e6,
            opening_deg=opening_deg, node_deg=0.0,
        ).height_shift()  # fmt: skip
    rings = ring_features_for_view(
        time=3.0e8, radii_km=(74000.0, 136770.0), factors=dict.fromkeys(SATURN_RING_REGIONS, 1.0),
        config=DEFAULT_CONFIG, height_shift=shift,
    )  # fmt: skip
    return {feature['name']: feature for feature in rings.features}


def _sheet_span(sheet: dict[str, Any]) -> tuple[float, float, float, float]:
    """A sheet's inner and outer radius, in km, its peak optical depth, and its albedo."""
    base = sheet['orbit']['a_km']
    return (
        base + sheet['profile'][0]['offset_km'],
        base + sheet['profile'][-1]['offset_km'],
        sheet['tau'],
        sheet['albedo'],
    )


def test_a_view_near_the_ring_plane_keeps_every_sheet() -> None:
    """At a 0.01 degree opening from 1e6 km, every region keeps its sheets, with the
    radii, peak optical depth, and albedo drawn without heights.

    The view shows the Strange ringlet's height up to 47,655 km from its radius.  The
    table is replaced only over the ringlet's radii in the ring plane.
    """
    near, flat = _view_features(0.01), _view_features(0.0)
    for region in SATURN_RING_REGIONS:
        for name in (f'SHEET-{region}', f'SHEET-{region}-LOW'):
            assert _sheet_span(near[name]) == pytest.approx(_sheet_span(flat[name]), rel=1e-12)


def test_a_low_opening_keeps_the_depths_read_without_heights() -> None:
    """At a 2 degree opening from 1e6 km, each gap and ringlet keeps its optical depth."""
    low, flat = _view_features(2.0), _view_features(0.0)
    catalog = [name for name, feature in flat.items() if feature['kind'] in ('gap', 'ringlet')]
    assert {name: low[name]['tau'] for name in catalog} == {
        name: flat[name]['tau'] for name in catalog
    }


def test_an_edges_reach_holds_its_height_as_the_view_shows_it() -> None:
    """At a 5 degree opening from 1e6 km, the Strange ringlet's 7.44 km height reaches 95 km.

    The renderer shows a height ``z`` at a radius larger by ``z * (p * sin(lam) + q * r)``,
    with ``p = cot(5 deg)`` and ``q = 1 / (1e6 km * sin(5 deg))``.
    """
    plane = RingPlane(
        planet='SATURN', center_v=0.0, center_u=0.0, range_km=1.0e6, opening_deg=5.0,
        node_deg=0.0,
    )  # fmt: skip
    orbit = {'a_km': 117907.04, 'inclination_modes': [{'m': 1, 'amp_km': 7.44}]}
    sin_b = math.sin(math.radians(5.0))
    expected = 7.44 * (math.cos(math.radians(5.0)) / sin_b + 117907.04 / (1.0e6 * sin_b))
    reach = _orbit_reach_km(orbit, 0.0, height_shift=plane.height_shift())
    assert reach == pytest.approx(expected, rel=1e-12)


def test_a_ringlet_darker_than_its_sheet_allows_is_drawn_with_no_albedo() -> None:
    """On a sheet of 1 at albedo 0.5, a ringlet of 0.1 cannot bring the mean down to 0.05."""
    profile = load_saturn_tau()
    filled = np.ones(profile.radius_km.size)
    filled_albedo = np.full(profile.radius_km.size, 0.5)
    ringlet = _Band(
        feature={'kind': 'ringlet', 'tau': 0.1}, inner=100400.0, outer=100500.0,
        reach_inner=0.0, reach_outer=0.0, albedo=0.05,
    )  # fmt: skip
    albedos, dark = _ringlet_albedos(profile, profile.radius_km, filled, filled_albedo, [ringlet])
    assert albedos[id(ringlet)] == 0.0
    assert dark == [ringlet]


def _coincident_ringlets() -> list[_Band]:
    """Ringlets with the same radii, such as dated and undated copies of one ringlet."""
    return [
        _Band(
            feature={'kind': 'ringlet', 'tau': 0.1},
            inner=100400.0,
            outer=100500.0,
            reach_inner=0.0,
            reach_outer=0.0,
            albedo=0.5,
        )
        for _ in range(2)
    ]


def test_coincident_bands_nest_in_the_order_given() -> None:
    """Of two bands with the same radii, the first holds the second and has no parent."""
    first, second = _coincident_ringlets()
    _assign_parents([first, second])
    assert first.parent is None
    assert second.parent is first


def test_coincident_ringlets_each_take_an_albedo() -> None:
    """Two ringlets with the same radii are each given an albedo."""
    profile = load_saturn_tau()
    bands = _coincident_ringlets()
    _assign_parents(bands)
    albedos, _dark = _ringlet_albedos(
        profile,
        profile.radius_km,
        np.ones(profile.radius_km.size),
        np.full(profile.radius_km.size, 0.5),
        bands,
    )
    assert sorted(albedos) == sorted(id(band) for band in bands)


def _rendered_albedo(features: list[dict[str, Any]], radius_km: float) -> float:
    """The albedo composed by the renderer at one radius from a twin's features.

    Each feature is drawn about the semimajor axes of its orbits.  Every feature that
    covers the radius enters the renderer's albedo weighting (``accumulate_feature``),
    gaps included.
    """
    radii = np.array([radius_km])
    tau = np.zeros(1)
    ap_weighted = np.zeros(1)
    ap_weight = np.zeros(1)
    for entry in features:
        feature = typed_ring_feature(entry)
        layout = ring_feature_layout(feature, scale=1.0, km_per_pixel=1.0)
        outer = entry.get('outer_orbit')
        bounds = FeatureBoundaries(
            inner=np.array([float(entry['orbit']['a_km'])]),
            outer=None if outer is None else np.array([float(outer['a_km'])]),
        )
        placed = PlacedFeature(
            feature=feature, layout=layout, orbit=cast(Any, None), outer_orbit=None,
            lo=-math.inf, hi=math.inf,
        )  # fmt: skip
        accumulate_feature(
            placed,
            feature_tau(layout, radii, bounds),
            tau=tau,
            ap_weighted=ap_weighted,
            ap_weight=ap_weight,
            sel=np.array([0]),
            phase_angle=0.0,
        )
    phase = henyey_greenstein_phase(DEFAULT_RING_PHASE_G, 0.0)
    return float(ap_weighted[0] / ap_weight[0] * 4.0 / phase)


def test_a_ringlet_nested_in_a_gap_is_drawn_at_the_tables_albedo() -> None:
    """The Strange ringlet, in the Huygens gap, composes to the table's albedo over it."""
    rings = ring_features_for_view(
        time=3.0e8, radii_km=(117500.0, 122050.0), factors={'CD': 1.0}, config=DEFAULT_CONFIG
    )
    strange = next(f for f in rings.features if f['name'] == 'STRANGE_RINGLET')
    inner = float(strange['orbit']['a_km'])
    outer = float(strange['outer_orbit']['a_km'])
    profile = load_saturn_tau()
    inside = (profile.radius_km >= inner) & (profile.radius_km <= outer)
    expected = float(
        np.sum(profile.tau[inside] * profile.albedo[inside]) / np.sum(profile.tau[inside])
    )
    composed = _rendered_albedo(rings.features, 0.5 * (inner + outer))
    assert composed == pytest.approx(expected, rel=1e-4)


def test_a_ringlet_beside_a_gaps_edge_is_drawn_at_the_tables_albedo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ringlet just outside the Encke gap composes to the table's albedo over it.

    At the gap's edge, the sheet steps from the gap's interior albedo to the ring's.  The
    ringlet's own albedo is read against the sheet as drawn.
    """

    def with_ringlet(*args: Any, **kwargs: Any) -> CatalogRings:
        """The catalog's features with a ringlet from 133,745 to 133,749 km added."""
        catalog = catalog_ring_features(*args, **kwargs)
        orbit = {'ae_km': 0.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 0.0}
        ringlet = {
            'name': 'TEST_RINGLET', 'navigable': False, 'kind': 'ringlet', 'tau': 1.0,
            'orbit': {'a_km': 133745.0, **orbit}, 'outer_orbit': {'a_km': 133749.0, **orbit},
        }  # fmt: skip
        return replace(catalog, features=(*catalog.features, ringlet))

    monkeypatch.setattr('spindoctor.sim.twin_rings.catalog_ring_features', with_ringlet)
    rings = ring_features_for_view(
        time=3.0e8, radii_km=(133300.0, 133900.0), factors={'A': 1.0}, config=DEFAULT_CONFIG
    )
    profile = load_saturn_tau()
    inside = (profile.radius_km >= 133745.0) & (profile.radius_km <= 133749.0)
    expected = float(
        np.sum(profile.tau[inside] * profile.albedo[inside]) / np.sum(profile.tau[inside])
    )
    composed = _rendered_albedo(rings.features, 133747.0)
    assert composed == pytest.approx(expected, rel=1e-4)


def _beside_and_beyond_encke(side: str) -> tuple[Any, float, float]:
    """A view of the Encke gap, and the radii 1.5 km and 15 km outside one of its edges.

    The gap's window reaches about 11 km outside each edge, so the first radius lies in
    the window and the second beyond it.
    """
    rings = ring_features_for_view(
        time=3.0e8, radii_km=(133300.0, 133900.0), factors={'A': 1.0}, config=DEFAULT_CONFIG
    )
    gap = next(f for f in rings.features if f['name'] == 'ENCKE_GAP')
    if side == 'inner':
        edge, outward = float(gap['orbit']['a_km']), -1.0
    else:
        edge, outward = float(gap['outer_orbit']['a_km']), 1.0
    return rings, edge + 1.5 * outward, edge + 15.0 * outward


@pytest.mark.parametrize('side', ['inner', 'outer'])
def test_the_albedo_beside_a_gap_holds_up_to_its_edge(side: str) -> None:
    """Just outside each edge of the Encke gap, the albedo is that of the ring beyond its window.

    The composed albedo 1.5 km outside the edge, inside the gap's window, is within 5
    percent of the albedo 15 km outside it, beyond the window.
    """
    rings, beside, beyond = _beside_and_beyond_encke(side)
    assert _rendered_albedo(rings.features, beside) == pytest.approx(
        _rendered_albedo(rings.features, beyond), rel=0.05
    )


@pytest.mark.parametrize('side', ['inner', 'outer'])
def test_the_optical_depth_beside_a_gap_holds_up_to_its_edge(side: str) -> None:
    """Just outside each edge of the Encke gap, the sheets' depth is that beyond its window.

    The sheets' optical depth 1.5 km outside the edge, inside the gap's window, is within 5
    percent of the depth 15 km outside it, beyond the window.
    """
    rings, beside, beyond = _beside_and_beyond_encke(side)
    depths = _rendered_sheet_depth(_sheets(rings), np.array([beside, beyond]))
    assert depths[0] == pytest.approx(depths[1], rel=0.05)


_FACTORS = {'C': 0.3, 'B': 0.5, 'CD': 0.45, 'A': 0.5}


def test_the_encke_gap_is_drawn_on_the_catalogs_orbits_in_km() -> None:
    """The Encke gap takes the catalog's inner and outer orbits and a depth from the table."""
    rings = ring_features_for_view(
        time=_TIME, radii_km=(133300.0, 133900.0), factors=_FACTORS, config=DEFAULT_CONFIG
    )
    gap = next(feature for feature in rings.features if feature['name'] == 'ENCKE_GAP')
    assert gap['kind'] == 'gap'
    assert gap['orbit']['a_km'] == pytest.approx(133423.23793)
    assert gap['outer_orbit']['a_km'] == pytest.approx(133744.83759)
    assert gap['albedo'] == pytest.approx(_FACTORS['A'] * _weighted_table_albedo('A'))
    assert gap['tau'] > 0.0


def _weighted_table_albedo(region: str) -> float:
    """A region's albedo in the packaged table, weighted by optical depth."""
    profile = load_saturn_tau()
    low, high = SATURN_RING_REGIONS[region]
    inside = (profile.radius_km >= low) & (profile.radius_km <= high)
    return float(np.sum(profile.tau[inside] * profile.albedo[inside]) / np.sum(profile.tau[inside]))


def _sheets(rings: Any) -> list[dict[str, Any]]:
    """The envelope features of a ring view."""
    return [feature for feature in rings.features if feature['kind'] == 'envelope']


def test_a_region_sheet_follows_the_table_between_the_views_radii() -> None:
    """The sheet's table is cut to the view's radii, widened, and starts at offset zero."""
    rings = ring_features_for_view(
        time=_TIME, radii_km=(133300.0, 133900.0), factors=_FACTORS, config=DEFAULT_CONFIG
    )
    sheet = _sheets(rings)[0]
    offsets = [point['offset_km'] for point in sheet['profile']]
    assert sheet['name'] == 'SHEET-A'
    assert offsets[0] == 0.0
    assert offsets[-1] == pytest.approx(133900.0 + 0.25 * 600.0 + 200.0 - sheet['orbit']['a_km'])
    assert max(point['level'] for point in sheet['profile']) == pytest.approx(sheet['tau'])


def test_a_region_is_two_sheets_that_carry_the_tables_depth_and_albedo() -> None:
    """The two sheets' depths add to the table's, and their weighted albedo is the table's."""
    rings = ring_features_for_view(
        time=_TIME, radii_km=(125000.0, 130000.0), factors={'A': 0.8}, config=DEFAULT_CONFIG
    )
    high, low = _sheets(rings)
    assert high['name'] == 'SHEET-A'
    assert low['name'] == 'SHEET-A-LOW'
    assert high['albedo'] > low['albedo']
    profile = load_saturn_tau()
    radius = np.array([point['offset_km'] for point in high['profile']]) + high['orbit']['a_km']
    depth_high = np.array([point['level'] for point in high['profile']])
    depth_low = np.interp(
        radius,
        np.array([point['offset_km'] for point in low['profile']]) + low['orbit']['a_km'],
        [point['level'] for point in low['profile']],
    )
    table_depth = np.interp(radius, profile.radius_km, profile.tau)
    assert depth_high + depth_low == pytest.approx(table_depth, abs=2e-5)
    weighted = (high['albedo'] * depth_high + low['albedo'] * depth_low) / np.maximum(
        depth_high + depth_low, 1e-30
    )
    expected = 0.8 * np.interp(radius, profile.radius_km, profile.albedo)
    thick = table_depth > 0.2
    assert weighted[thick] == pytest.approx(expected[thick], rel=0.05)


def test_a_table_sample_and_a_sheet_edge_that_round_to_one_offset_are_one_point() -> None:
    """A view whose widened edge lies 1e-5 km past a table sample keeps strictly rising offsets."""
    rings = ring_features_for_view(
        time=_TIME,
        radii_km=(125300.00001, 125700.00001),
        factors={'A': 1.0},
        config=DEFAULT_CONFIG,
    )
    for sheet in _sheets(rings):
        offsets = [point['offset_km'] for point in sheet['profile']]
        assert all(later > earlier for earlier, later in pairwise(offsets))
        assert offsets[-1] == 1000.0


def test_a_sheet_narrower_than_the_tables_spacing_is_drawn() -> None:
    """A view whose widened edge overlaps the B ring by 0.5 km, under a table step, draws
    the B sheet."""
    rings = ring_features_for_view(
        time=5.4e8,
        radii_km=(91650.5, 91750.5),
        factors=dict.fromkeys(SATURN_RING_REGIONS, 1.0),
        config=DEFAULT_CONFIG,
    )
    assert 'SHEET-B' in [feature['name'] for feature in _sheets(rings)]


def test_a_region_with_no_albedo_draws_nothing() -> None:
    """Without a brightness factor, the A ring's sheet and catalog feature are left out."""
    rings = ring_features_for_view(
        time=_TIME, radii_km=(133300.0, 133900.0), factors={'B': 0.5}, config=DEFAULT_CONFIG
    )
    assert rings.features == []


def test_the_a_ring_sheet_starts_on_the_catalogs_inner_edge_orbit() -> None:
    """The A ring's sheet is anchored on the orbit of the catalog's A ring inner edge."""
    rings = ring_features_for_view(
        time=_TIME, radii_km=(122000.0, 122200.0), factors=_FACTORS, config=DEFAULT_CONFIG
    )
    sheet = next(feature for feature in rings.features if feature['name'] == 'SHEET-A')
    assert sheet['orbit']['a_km'] == pytest.approx(122050.0765, abs=1e-3)
    assert sheet['profile'][0]['offset_km'] == 0.0


def test_the_cassini_division_sheet_ends_where_the_a_ring_sheet_starts() -> None:
    """The two sheets meet without a gap at the catalog's inner edge of the A ring."""
    rings = ring_features_for_view(
        time=_TIME, radii_km=(121900.0, 122200.0), factors=_FACTORS, config=DEFAULT_CONFIG
    )
    division = next(f for f in rings.features if f['name'] == 'SHEET-CD')
    a_ring = next(f for f in rings.features if f['name'] == 'SHEET-A')
    division_end = division['orbit']['a_km'] + division['profile'][-1]['offset_km']
    assert division_end == pytest.approx(
        a_ring['orbit']['a_km'] + a_ring['profile'][0]['offset_km'], abs=1e-3
    )


def _rendered_sheet_depth(sheets: list[dict[str, Any]], radii: np.ndarray) -> np.ndarray:
    """The sheets' summed optical depth at ``radii`` in km, as the renderer draws it.

    Each sheet is drawn about its orbit's semimajor axis.  The A ring's sheet starts where
    the Cassini Division's sheet ends.
    """
    total = np.zeros(radii.size)
    for sheet in sheets:
        feature = typed_ring_feature(sheet)
        layout = ring_feature_layout(feature, scale=1.0, km_per_pixel=1.0)
        bounds = FeatureBoundaries(
            inner=np.full(radii.size, float(sheet['orbit']['a_km'])), outer=None
        )
        total += feature_tau(layout, radii, bounds)
    return total


def test_the_optical_depth_steps_at_the_catalogs_inner_edge_of_the_a_ring() -> None:
    """Across the edge, the depth goes from the division's last sample to the A ring's plateau.

    The edge falls between two table samples.  Within half a kilometer of it, on each
    side, the drawn depth is each sheet's own.
    """
    rings = ring_features_for_view(
        time=_TIME, radii_km=(121900.0, 122200.0), factors=_FACTORS, config=DEFAULT_CONFIG
    )
    a_ring = next(f for f in rings.features if f['name'] == 'SHEET-A')
    edge = float(a_ring['orbit']['a_km'])
    profile = load_saturn_tau()
    division_last = float(profile.tau[profile.radius_km < edge][-1])
    plateau_radii = (profile.radius_km >= edge + 15.0) & (profile.radius_km <= edge + 60.0)
    plateau = float(np.median(profile.tau[plateau_radii]))
    inward, outward = _rendered_sheet_depth(_sheets(rings), np.array([edge - 0.5, edge + 0.5]))
    assert inward == pytest.approx(division_last, rel=0.02)
    assert outward == pytest.approx(plateau, rel=0.02)


def test_the_catalogs_one_sided_edges_in_a_drawn_region_are_named() -> None:
    """A one-sided catalog edge is drawn by the table alone, and a note lists it."""
    rings = ring_features_for_view(
        time=_TIME, radii_km=(84000.0, 86500.0), factors=_FACTORS, config=DEFAULT_CONFIG
    )
    assert any('FEATURE_31_IER' in note for note in rings.notes)


def test_every_feature_the_builder_writes_validates_in_a_scene() -> None:
    """The features of windows of the C ring, the Cassini Division, and the outer A ring
    are valid scenes."""
    for window in ((84000.0, 86500.0), (117500.0, 118300.0), (136300.0, 136800.0)):
        rings = ring_features_for_view(
            time=_TIME, radii_km=window, factors=_FACTORS, config=DEFAULT_CONFIG
        )
        assert rings.features
        validate_sim_params(_planet_and_rings(rings.features), source='ring_features')


def test_the_catalogs_one_sided_edges_are_not_features_of_the_scene() -> None:
    """No feature of the scene is a one-sided edge: the A ring's edge is its sheet's start."""
    rings = ring_features_for_view(
        time=_TIME, radii_km=(121900.0, 122200.0), factors=_FACTORS, config=DEFAULT_CONFIG
    )
    assert all(feature['kind'] != 'edge' for feature in rings.features)


def test_a_b_only_view_keeps_the_tables_depth_beside_the_omitted_huygens_gap() -> None:
    """The Huygens gap belongs to the Cassini Division, so a B-only twin keeps the table's
    optical depth at the B ring's outer edge."""
    rings = ring_features_for_view(
        time=_TIME, radii_km=(117300.0, 117500.0), factors={'B': 0.5}, config=DEFAULT_CONFIG
    )
    profile = load_saturn_tau()
    sheets = [feature for feature in rings.features if feature['name'].startswith('SHEET-B')]
    base = sheets[0]['orbit']['a_km']
    radii = np.array([base + point['offset_km'] for point in sheets[0]['profile']])
    # The sheets split the table's optical depth between their albedos, and add back to
    # it.
    levels = np.sum([[point['level'] for point in sheet['profile']] for sheet in sheets], axis=0)
    inside = (radii >= 117440.0) & (radii <= 117500.0)
    assert inside.any()
    assert levels[inside] == pytest.approx(
        np.interp(radii[inside], profile.radius_km, profile.tau), rel=1e-3
    )


def _titan_ringlet_view() -> Any:
    """The C ring's features for a view of 77,600 to 78,000 km, where the Colombo gap is flat.

    The table does not give the Colombo gap an optical depth of its own, and it gives the
    Titan ringlet inside the gap an excess.
    """
    return ring_features_for_view(
        time=_TIME, radii_km=(77600.0, 78000.0), factors={'C': 1.0}, config=DEFAULT_CONFIG
    )


def test_a_gap_without_optical_depth_keeps_the_table_in_its_window() -> None:
    """The Colombo gap is not drawn, so the C sheets follow the table beside the Titan ringlet."""
    rings = _titan_ringlet_view()
    profile = load_saturn_tau()
    sheets = [feature for feature in rings.features if feature['name'].startswith('SHEET-C')]
    base = sheets[0]['orbit']['a_km']
    radii = np.array([base + point['offset_km'] for point in sheets[0]['profile']])
    levels = np.sum([[point['level'] for point in sheet['profile']] for sheet in sheets], axis=0)
    # Inside the Colombo gap's window, inward of the Titan ringlet's window.
    inside = (radii >= 77740.0) & (radii <= 77830.0)
    assert inside.any()
    assert levels[inside] == pytest.approx(
        np.interp(radii[inside], profile.radius_km, profile.tau), rel=1e-3
    )


def test_a_gap_without_optical_depth_is_named_in_the_notes() -> None:
    """The Colombo gap, left to the table, is listed in the notes."""
    rings = _titan_ringlet_view()
    assert (
        'catalog gap COLOMBO_GAP has no optical depth of its own in the profile, and the '
        'profile alone draws it'
    ) in rings.notes


def test_the_cassini_division_contributes_to_a_view_of_the_outer_b_ring() -> None:
    """The Huygens gap's window reaches a view from 117,450 to 117,500 km, inside the B ring."""
    rings = ring_features_for_view(
        time=_TIME,
        radii_km=(117450.0, 117500.0),
        factors=dict.fromkeys(SATURN_RING_REGIONS, 1.0),
        config=DEFAULT_CONFIG,
    )
    assert 'CD' in rings.regions


def test_a_region_far_from_the_view_does_not_contribute_to_it() -> None:
    """A view of the outer B ring lies far from the C ring, which does not contribute to
    its features."""
    rings = ring_features_for_view(
        time=_TIME,
        radii_km=(117450.0, 117500.0),
        factors=dict.fromkeys(SATURN_RING_REGIONS, 1.0),
        config=DEFAULT_CONFIG,
    )
    assert 'C' not in rings.regions


def _ring_scene(factors: dict[str, float], offset: tuple[float, float]) -> dict[str, Any]:
    """The off-frame planet scene with the C ring's twin features at the given factors."""
    rings = ring_features_for_view(
        time=_TIME, radii_km=(84000.0, 86500.0), factors=factors, config=DEFAULT_CONFIG
    )
    scene = _planet_and_rings(rings.features)
    scene['offset_v'], scene['offset_u'] = offset
    return scene


def test_the_navigators_view_of_a_ring_twin_holds_no_truth() -> None:
    """The navigator's view is the same for any planted offset and measured factors."""
    first = build_nav_params(parse_scene(_ring_scene({'C': 0.3}, (5.0, -3.0))))
    second = build_nav_params(parse_scene(_ring_scene({'C': 1.7}, (-8.0, 2.0))))
    assert first == second
    assert first.ring_system is not None
    assert first.ring_system.features == ()


def test_rings_in_view_and_not_drawn_are_named_by_region() -> None:
    """A region in view without a brightness factor is listed with its reason."""
    radii = np.array([100000.0, 125000.0])
    lines = undrawn_rings(radii, drawn=['B'], reasons={'A': 'too few clean pixels'})
    assert lines == ['ring region A (122,050 to 136,770 km): too few clean pixels']


def test_the_f_ring_and_the_e_ring_are_named() -> None:
    """Radii from the A ring to the F ring's limit and in the E ring give a line for each."""
    lines = undrawn_rings(np.array([139000.0, 300000.0]), drawn=[], reasons={})
    assert lines == [
        'the F ring and the radii past the A ring (136,770 to 140,612 km)',
        'the E ring (180,000 to 480,000 km)',
    ]


def test_a_view_of_the_g_ring_alone_lists_it() -> None:
    """A G ring frame that has no radius inside the F ring's limit lists the G ring."""
    lines = undrawn_rings(np.array([166800.0, 167500.0]), drawn=[], reasons={})
    assert lines == ['the G ring (166,000 to 173,000 km)']


def test_the_d_ring_is_listed() -> None:
    """Radii inward of the table's first radius give the D ring's line."""
    lines = undrawn_rings(np.array([70000.0]), drawn=[], reasons={})
    assert lines == ['the D ring (66,900 to 74,000 km, where the table starts)']


def test_a_view_of_no_ring_names_nothing() -> None:
    """A ring plane seen only beyond the E ring gives an empty list."""
    assert undrawn_rings(np.array([500000.0, 600000.0]), drawn=[], reasons={}) == []


def test_a_centered_symmetric_ring_plane_keeps_its_origin() -> None:
    """Points all around the center, at the radius oops gives, leave the origin where it is."""
    points = np.array(
        [[100.0, 0.0, 0.0], [-100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, -100.0, 0.0]]
    )
    origin, normal = fit_ring_plane(
        points, np.full(4, 100.0), center_km=np.zeros(3), pole=np.array([0.0, 0.0, 1.0])
    )
    assert np.all(np.isfinite(origin))
    assert np.allclose(origin, 0.0)
    assert np.allclose(normal, [0.0, 0.0, 1.0])
