"""Tests for the calibration campaign scene generator.

The generator lives in ``util/calibration/scene_gen.py``, outside the importable package,
and is loaded under its own module name so it cannot collide with the agreement
campaign's ``scene_gen`` module.
"""

from __future__ import annotations

import importlib.util
import math
import random
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from util.ring_frame import (
    RING_EPOCH_SUN_DISTANCE_AU,
    add_saturn,
    anchor_edges_resolved,
    catalog_ringlet,
    catalog_ringlets,
    edge_scale_limit_km_per_px,
    pin_ring_epoch,
    planet_covers_point,
    ring_center_under,
    ring_clearance_px,
)

from spindoctor.feature.feature_type import NavFeatureType
from spindoctor.nav_model.nav_model import build_models_for_obs
from spindoctor.nav_orchestrator.orchestrator import NavOrchestrator
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.scene.fields import MESH_UNSUPPORTED_KEYS
from spindoctor.sim.scene.validate import validate_sim_params
from spindoctor.sim.shared.ring_projection import RingProjection, ring_plane_from_sky

_SCENE_GEN_PATH = Path(__file__).resolve().parents[2] / 'util' / 'calibration' / 'scene_gen.py'
_SEED = 20260718
_PHOTOMETRIC_KEYS = frozenset(
    ('photometric_law', 'minnaert_k', 'opposition_surge', 'albedo_texture')
)
# Enough draws that a fraction of 0.15 or more is present on any seeded run.
_MANY = 150
# The generator offsets a ring anchor by up to 30 px.  The projection adds 1 px of margin.
_ANCHOR_TOLERANCE_PX = 31.0


def _semi_px(body: dict[str, Any], axis: str) -> float:
    """A body's semi-axis ``a``, ``b``, or ``c`` on the frame, in pixels: km over km per pixel."""
    return float(body[f'semi_{axis}_km']) / (float(body['range_km']) * _NAC_RAD_PER_PX)


def _load_scene_gen() -> ModuleType:
    """Load ``util/calibration/scene_gen.py`` as a uniquely named module."""
    spec = importlib.util.spec_from_file_location('calibration_scene_gen', _SCENE_GEN_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scene_gen = _load_scene_gen()


def _emitted_ringlets(scene: dict[str, Any], path: Path) -> set[str]:
    """The upper-cased names of the ringlets whose edges the production ring model emits.

    The scene is rendered and the navigator's own ring model runs on it, so the result is the
    reference for :func:`util.ring_frame.anchor_edges_resolved`.

    Parameters:
        scene: A complete scene mapping with a ring system that sets its planet and range.
        path: A path that labels the observation.  The scene supplies its contents.

    Returns:
        The names of the ringlets that carry an edge feature.
    """
    obs = ObsSim.from_file(str(path), sim_params=scene)
    prep = NavOrchestrator(build_models_for_obs(obs), only_models='rings:*').prepare(
        obs, apply_gate=False
    )
    return {
        feature.feature_id.split(':')[2].upper()
        for feature in prep.features
        if feature.feature_type == NavFeatureType.RING_EDGE
    }


def _bodies(
    *,
    irregular_fraction: float,
    count: int = 60,
    radius: float = 40.0,
    pose_error_deg: float = 0.0,
) -> list[dict[str, Any]]:
    """Build ``count`` catalog bodies from one seeded generator.

    Parameters:
        irregular_fraction: Probability of drawing an irregular-catalog body.
        count: Number of bodies to build.
        radius: Apparent body radius (px).
        pose_error_deg: Pose error handed to every body.

    Returns:
        The body entries.
    """
    rng = random.Random(_SEED)
    return [
        scene_gen._catalog_body(
            rng,
            center_v=100.0,
            center_u=100.0,
            radius=radius,
            irregular_fraction=irregular_fraction,
            pose_error_deg=pose_error_deg,
        )
        for _ in range(count)
    ]


def _disc_bodies(count: int) -> list[dict[str, Any]]:
    """Return the body of each of ``count`` disc scenes drawn from one generator."""
    rng = random.Random(_SEED)
    return [scene_gen.gen_disc(rng)['bodies'][0] for _ in range(count)]


@pytest.mark.parametrize('family', scene_gen.FAMILIES)
def test_family_generates_and_validates(family: str) -> None:
    """Every scene of every family builds and passes the scene validator."""
    scenes = scene_gen.generate_scenes(family, 8, campaign_seed=_SEED)
    assert len(scenes) == 8


@pytest.mark.parametrize('family', ['disc', 'limb', 'terminator', 'blob'])
def test_body_families_take_the_exposure_and_filter_of_a_real_body_frame(family: str) -> None:
    """A family that draws a resolved body exposes 0.26 s through CL1 + GRN."""
    scene = scene_gen.generate_scenes(family, 1, campaign_seed=_SEED)[0][1]
    assert scene['exposure_sec'] == 0.26
    assert scene['detector'] == {'filter': 'CL1+GRN'}


@pytest.mark.parametrize('family', ['star_field', 'star_unique'])
def test_star_families_keep_the_one_second_exposure(family: str) -> None:
    """A star family exposes 1 s and states no filter."""
    scene = scene_gen.generate_scenes(family, 1, campaign_seed=_SEED)[0][1]
    assert scene['exposure_sec'] == 1.0
    assert 'detector' not in scene


def test_a_disc_scene_does_not_clip_most_of_its_body() -> None:
    """Under 5 percent of a disc scene's pixels sit at the 12-bit ceiling."""
    scene = scene_gen.generate_scenes('disc', 1, campaign_seed=_SEED)[0][1]
    image, _ = render_scene(scene)
    assert float(np.mean(image >= 4095.0)) < 0.05


@pytest.mark.parametrize(
    ('family', 'exposure_sec', 'filter_name'),
    [('ring', 0.82, 'CL1+CL2'), ('titan', 5.6, 'BL1+CL2')],
)
def test_ring_and_titan_families_take_the_exposure_and_filter_of_a_real_frame(
    family: str, exposure_sec: float, filter_name: str
) -> None:
    """A ring frame exposes 0.82 s through CL1 + CL2 and a Titan frame 5.6 s through BL1 + CL2."""
    scene = scene_gen.generate_scenes(family, 1, campaign_seed=_SEED)[0][1]
    assert scene['exposure_sec'] == exposure_sec
    assert scene['detector'] == {'filter': filter_name}


def test_a_ring_scene_that_clipped_at_one_second_keeps_its_contrast() -> None:
    """Under half of a ring scene's pixels exceed 150 DN, where 94 percent did at 1 s."""
    image, _ = render_scene(scene_gen.gen_ring(random.Random(2)))
    assert float(np.mean(image > 150.0)) < 0.5


def test_a_titan_scene_does_not_clip_its_haze() -> None:
    """Under 1 percent of a Titan scene's pixels sit at the 12-bit ceiling."""
    image, _ = render_scene(scene_gen.gen_titan(random.Random(5)))
    assert float(np.mean(image >= 4095.0)) < 0.01


def test_catalog_body_width_is_twice_its_radius() -> None:
    """A catalog body's semi-axis a is its radius, so it is twice the radius across."""
    body = _bodies(irregular_fraction=0.0, count=1)[0]
    assert 2.0 * _semi_px(body, 'a') == pytest.approx(80.0)


@pytest.mark.parametrize(
    ('irregular_fraction', 'b_range', 'c_range'),
    [(0.0, (0.97, 1.0), (0.95, 1.0)), (1.0, (0.75, 0.95), (0.6, 0.85))],
    ids=['regular', 'irregular'],
)
def test_semi_axes_scale_from_the_radius(
    irregular_fraction: float,
    b_range: tuple[float, float],
    c_range: tuple[float, float],
) -> None:
    """Semi-axes b and c are drawn fractions of the full radius, not of half of it."""
    for body in _bodies(irregular_fraction=irregular_fraction):
        assert b_range[0] * 40.0 <= _semi_px(body, 'b') <= b_range[1] * 40.0
        assert c_range[0] * 40.0 <= _semi_px(body, 'c') <= c_range[1] * 40.0


@pytest.mark.parametrize('irregular_fraction', [0.0, 1.0], ids=['regular', 'irregular'])
def test_drawn_mean_radius_in_km_is_the_catalog_mean_radius(
    irregular_fraction: float,
) -> None:
    """The range times the scale times the mean semi-axis is the catalog mean radius."""
    instrument = scene_gen._base(random.Random(_SEED), size=100)['instrument']
    rad_per_px = resolve_frame_rad_per_px(instrument, 1)
    for body in _bodies(irregular_fraction=irregular_fraction):
        mean_radius_px = sum(_semi_px(body, axis) for axis in 'abc') / 3.0
        catalog_mean_radius_km = scene_gen._catalog()[body['name']][0]
        assert body['range_km'] * rad_per_px * mean_radius_px == pytest.approx(
            catalog_mean_radius_km
        )


def test_regular_moons_are_ellipsoids_with_photometric_keys() -> None:
    """Regular moons render as ellipsoids, and the photometric keys are drawn on them."""
    bodies = _bodies(irregular_fraction=0.0)
    assert {body['shape_model'] for body in bodies} == {'ellipsoid'}
    drawn = set().union(*(body.keys() for body in bodies))
    assert drawn >= _PHOTOMETRIC_KEYS


def test_regular_moons_are_oriented() -> None:
    """Regular moons are turned by a drawn rotation and sub-observer latitude."""
    bodies = _bodies(irregular_fraction=0.0)
    assert max(body['sub_observer_lat_deg'] for body in bodies) > 10.0
    assert max(body['rotation_z'] for body in bodies) > 10.0


def test_irregular_moons_are_meshes_without_ellipsoid_keys() -> None:
    """Irregular moons render as meshes and carry no key the mesh renderer ignores."""
    bodies = _bodies(irregular_fraction=1.0)
    assert {body['shape_model'] for body in bodies} == {'polyhedral_mesh'}
    drawn = set().union(*(body.keys() for body in bodies))
    assert drawn.isdisjoint(MESH_UNSUPPORTED_KEYS)


def test_irregular_moons_plant_lumpiness_from_the_catalog_residual() -> None:
    """A mesh's lumpiness is 3x its moon's fractional RMS residual."""
    for body in _bodies(irregular_fraction=1.0, count=10):
        mean_radius_km, rms_residual_km = scene_gen._catalog()[body['name']]
        assert body['mesh_lumpiness'] == pytest.approx(3.0 * rms_residual_km / mean_radius_km)


@pytest.mark.parametrize('irregular_fraction', [0.0, 1.0], ids=['regular', 'irregular'])
def test_both_kinds_of_moon_draw_limb_relief(irregular_fraction: float) -> None:
    """Regular and irregular moons both draw the limb-relief field on some bodies."""
    bodies = _bodies(irregular_fraction=irregular_fraction, count=_MANY)
    relieved = [body for body in bodies if 'limb_relief_rms' in body]
    assert relieved
    assert len(relieved) < len(bodies)


@pytest.mark.parametrize('key', ['pose_scatter', 'shading'])
def test_meshes_draw_pose_scatter_and_shading(key: str) -> None:
    """Meshes draw pose scatter and gouraud shading on some bodies but not all."""
    bodies = _bodies(irregular_fraction=1.0, count=_MANY)
    drawn = [body for body in bodies if key in body]
    assert drawn
    assert len(drawn) < len(bodies)


def test_ellipsoid_pose_error_is_added_to_the_navigator_rotation() -> None:
    """A pose error shifts the navigator's predicted ellipsoid rotation by that amount."""
    for body in _bodies(irregular_fraction=0.0, count=10, pose_error_deg=12.0):
        assert body['nav_override']['rotation_z'] == pytest.approx(body['rotation_z'] + 12.0)


def test_mesh_pose_error_is_added_to_the_navigator_pose() -> None:
    """A pose error shifts the navigator's predicted mesh pose by that amount."""
    for body in _bodies(irregular_fraction=1.0, count=10, pose_error_deg=12.0):
        drawn = body['pose_euler_deg']
        predicted = body['nav_override']['pose_euler_deg']
        assert predicted[1] == pytest.approx(drawn[1] + 12.0)


def test_disc_family_draws_the_banded_disc_on_some_ellipsoids() -> None:
    """The disc family draws the banded disc texture, and only on ellipsoids."""
    bodies = _disc_bodies(_MANY)
    banded = [body for body in bodies if 'disc_texture' in body]
    assert banded
    assert {body['shape_model'] for body in banded} == {'ellipsoid'}


def test_disc_family_draws_transits_inside_the_banded_disc() -> None:
    """The disc family draws transits on some banded discs and on no plain body."""
    bodies = _disc_bodies(4 * _MANY)
    transiting = [body for body in bodies if 'transits' in body]
    assert transiting
    assert all('disc_texture' in body for body in transiting)


def test_transiting_moon_is_a_fraction_of_the_body_radius() -> None:
    """A transiting moon's radius is 0.10 to 0.25 of the body's radius."""
    bodies = _disc_bodies(4 * _MANY)
    moon_fractions = [
        transit['moon']['radius_km'] / body['semi_a_km']
        for body in bodies
        for transit in body.get('transits', [])
    ]
    assert moon_fractions
    assert min(moon_fractions) >= 0.10
    assert max(moon_fractions) <= 0.25


def test_blob_family_spans_below_the_emission_floor() -> None:
    """Some blob bodies are narrower than the 5 px BodyBlobNav emission floor."""
    rng = random.Random(_SEED)
    widths = [2.0 * _semi_px(scene_gen.gen_blob(rng)['bodies'][0], 'a') for _ in range(_MANY)]
    assert min(widths) < 5.0
    assert max(widths) > 5.0


def _ring_scenes(count: int) -> list[dict[str, Any]]:
    """Ring scenes from a seeded generator, each as the schema reads it."""
    rng = random.Random(_SEED)
    return [validate_sim_params(scene_gen.gen_ring(rng)) for _ in range(count)]


def test_ring_scenes_circle_saturn_at_a_scale_inside_the_edge_regime() -> None:
    """Every ring scene circles Saturn at a scale below the edge limit once foreshortened."""
    for scene in _ring_scenes(_MANY):
        ring = scene['ring_system']
        km_per_px = ring['range_km'] * resolve_frame_rad_per_px(scene['instrument'], 1)
        opening = math.radians(ring['geometry']['opening_deg_obs'])
        assert ring['planet'] == 'SATURN'
        assert km_per_px / math.sin(opening) < edge_scale_limit_km_per_px()


def test_ring_scene_features_are_catalog_ringlets() -> None:
    """Every ring feature is a catalog ringlet, drawn at its catalog edge radii."""
    edges = {
        (entry.key.upper(), round(entry.inner_km, 3), round(entry.outer_km, 3))
        for entry in catalog_ringlets()
    }
    for scene in _ring_scenes(_MANY):
        for feature in scene['ring_system']['features']:
            drawn = (
                feature['name'],
                round(feature['orbit']['a_km'], 3),
                round(feature['outer_orbit']['a_km'], 3),
            )
            assert drawn in edges


_DISC_CENTER = (110.0, 110.0)
_NAC_RAD_PER_PX = resolve_frame_rad_per_px('coiss_nac', 1)


def test_saturn_covers_a_point_at_its_center() -> None:
    """A pixel at the planet's center, seen at 12 degrees, lies inside Saturn's disc."""
    assert planet_covers_point(
        _DISC_CENTER,
        _DISC_CENTER,
        frame_center_vu=_DISC_CENTER,
        rad_per_px=_NAC_RAD_PER_PX,
        km_per_px=100.0,
        opening_deg_obs=12.0,
        node_deg=0.0,
    )


def test_saturn_does_not_cover_the_ansa() -> None:
    """A point at the ansa lies beyond the disc's equatorial radius."""
    assert not planet_covers_point(
        (110.0, 110.0 + 700.0),
        _DISC_CENTER,
        frame_center_vu=_DISC_CENTER,
        rad_per_px=_NAC_RAD_PER_PX,
        km_per_px=100.0,
        opening_deg_obs=12.0,
        node_deg=0.0,
    )


def test_a_margin_grows_the_disc_that_covers_a_point() -> None:
    """A point just outside the disc is covered once the margin reaches it."""
    point = (110.0 + 650.0, 110.0)
    kwargs: dict[str, Any] = {
        'frame_center_vu': _DISC_CENTER,
        'rad_per_px': _NAC_RAD_PER_PX,
        'km_per_px': 100.0,
        'opening_deg_obs': 60.0,
        'node_deg': 0.0,
    }
    assert not planet_covers_point(point, _DISC_CENTER, **kwargs)
    assert planet_covers_point(point, _DISC_CENTER, margin_px=100.0, **kwargs)


def test_saturn_covers_a_point_that_only_the_perspective_view_covers() -> None:
    """At 1.05 km/px and 12.5 degrees, longitude 22 puts the Titan ringlet behind Saturn.

    A view with parallel lines of sight puts the disc clear of the 220 px frame's half
    diagonal.  The perspective view that renders the scene puts the planet over the frame.
    """
    ringlet = next(entry for entry in catalog_ringlets() if entry.key == 'titan_ringlet')
    frame_center = (110.0, 110.0)
    center = ring_center_under(
        frame_center,
        frame_center,
        radius_km=ringlet.mid_km,
        lon_deg=22.0,
        km_per_px=1.05,
        rad_per_px=_NAC_RAD_PER_PX,
        opening_deg_obs=12.5,
        node_deg=0.0,
    )
    assert planet_covers_point(
        frame_center,
        center,
        frame_center_vu=frame_center,
        rad_per_px=_NAC_RAD_PER_PX,
        km_per_px=1.05,
        opening_deg_obs=12.5,
        node_deg=0.0,
        margin_px=0.5 * math.hypot(220.0, 220.0),
    )


def test_a_face_on_ring_circle_lies_its_radius_from_its_center() -> None:
    """The nearest sample of a face-on circle seen from afar is one radius from the center."""
    gap = ring_clearance_px(
        _DISC_CENTER,
        _DISC_CENTER,
        frame_center_vu=_DISC_CENTER,
        radii_km=[100000.0],
        km_per_px=100.0,
        rad_per_px=_NAC_RAD_PER_PX,
        opening_deg_obs=90.0,
        node_deg=0.0,
    )
    assert gap == pytest.approx(1000.0, abs=1.0)


def test_a_ring_scene_emits_an_edge_of_its_anchor_ringlet(tmp_path: Path) -> None:
    """The production ring model emits an edge of the ringlet that the draw anchors on.

    The draw of seed 1857 once chose a 18 km ringlet at a foreshortening that left it
    unresolved, so the model emitted no feature at all.
    """
    scene = scene_gen.gen_ring(random.Random(1857))
    names = {feature['name'] for feature in scene['ring_system']['features']}
    assert names & _emitted_ringlets(scene, tmp_path / 'ring_edges.yaml')


def _ring_row(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The calibration row of the ring scene of seed 320."""
    # Loading the campaign driver puts its directory on the path; the test restores it.
    monkeypatch.setattr(sys, 'path', list(sys.path))
    spec = importlib.util.spec_from_file_location(
        'calibration_collect', _SCENE_GEN_PATH.with_name('collect.py')
    )
    assert spec is not None
    assert spec.loader is not None
    collect = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collect)
    scene = validate_sim_params(scene_gen.gen_ring(random.Random(320)), source='ring_320')
    return cast(dict[str, Any], collect._navigate_one(('ring_320', 'ring', scene)))


def test_the_campaign_records_a_ring_scene_that_emits_no_edge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ring row records the edges the production ring model emitted, here none.

    Seed 320 passes the geometric check, whose circles leave out the catalog's eccentricity
    and modes, and the model draws its ringlets as one annulus.
    """
    assert _ring_row(monkeypatch)['ring_edges'] == 0


def test_a_ring_row_failed_before_its_models_ran_leaves_out_the_edge_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A result with no model metadata carries no inventory, so its row has no count."""
    failed = SimpleNamespace(
        offset_px=None,
        status='failed',
        status_reason='internal_error',
        confidence=0.0,
        confidence_rank='failed',
        sigma_px=None,
        per_technique=[],
        feature_inventory=[],
        model_metadata={},
    )
    monkeypatch.setattr(NavOrchestrator, 'navigate', lambda _self, _obs: failed)
    assert 'ring_edges' not in _ring_row(monkeypatch)


def test_a_ringlet_whose_rasterized_edges_curve_is_not_resolved(tmp_path: Path) -> None:
    """A ringlet whose border pixels the model draws as an annulus fails the check.

    Face-on at 10 km per pixel on a 220 px frame, with the ring center at the given position,
    each edge's nearest-pixel polyline deviates from a line by more than a pixel and spans
    two pixels radially, so the production model emits no edge.  The continuous curve
    deviates by less than a pixel.
    """
    scene = scene_gen._base(random.Random(_SEED), size=220, frame='ring')
    ringlet = next(r for r in catalog_ringlets() if r.key == 'feature_24_23_ringlet')
    scene['ring_system'] = {
        'geometry': {'opening_deg_obs': 90.0, 'node_deg': 0.0},
        'features': [catalog_ringlet(ringlet, tau=2.0, navigable=True)],
    }
    pin_ring_epoch(scene)
    add_saturn(scene, (110.0, -8940.336257), km_per_px=10.0, opening_deg_obs=90.0, node_deg=0.0)
    assert not anchor_edges_resolved(scene, ringlet.key)
    assert not _emitted_ringlets(scene, tmp_path / 'ring_edges.yaml')


def test_a_planted_orbit_error_is_declared_on_both_edges() -> None:
    """The error bar of a feature-wide orbit error is the same on its inner and outer edge."""
    planted = [
        feature['declared_orbit_sigma']
        for scene in _ring_scenes(_MANY)
        for feature in scene['ring_system']['features']
        if 'orbit_error' in feature
    ]
    assert planted
    for sigma in planted:
        assert sigma['outer_orbit']['sigma_a_km'] == sigma['sigma_a_km']


def test_the_frame_center_lies_on_the_navigable_ringlet() -> None:
    """The ring-plane point under the frame center is within 31 px of the first ringlet."""
    for scene in _ring_scenes(40):
        ring = scene['ring_system']
        geometry = ring['geometry']
        rad_per_px = resolve_frame_rad_per_px(scene['instrument'], 1)
        km_per_px = ring['range_km'] * rad_per_px
        center = scene['size_v'] / 2.0
        view = RingProjection(
            geometry['opening_deg_obs'],
            geometry['node_deg'],
            distance=1.0 / rad_per_px,
            axis_dv=geometry['center_v'] - center,
            axis_du=geometry['center_u'] - center,
        )
        radius_px, _, _, _ = ring_plane_from_sky(
            np.asarray(center - geometry['center_v']),
            np.asarray(center - geometry['center_u']),
            projection=view,
        )
        feature = ring['features'][0]
        mid_km = 0.5 * (feature['orbit']['a_km'] + feature['outer_orbit']['a_km'])
        assert abs(float(radius_px) - mid_km / km_per_px) < _ANCHOR_TOLERANCE_PX


def test_a_ring_scene_states_saturns_sun_distance_at_the_catalog_epoch() -> None:
    """A generated ring scene pins its Sun distance, so the radiometry ignores the kernels."""
    scene = scene_gen.gen_ring(random.Random(2))
    assert scene['sun']['distance_au'] == RING_EPOCH_SUN_DISTANCE_AU
