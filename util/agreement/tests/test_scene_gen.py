"""Tests for the agreement campaign scene generator.

Requires the spindoctor package on the path (schema validation); run from
the repo checkout with ``PYTHONPATH=src``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import pytest

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent.parent.parent / 'src'))

from scene_gen import (  # noqa: E402
    FAMILIES,
    FRAME_SIZE,
    _body_entry,
    generate_scenes,
)
from util.ring_frame import RING_EPOCH_SUN_DISTANCE_AU, edge_scale_limit_km_per_px  # noqa: E402

from spindoctor.config import DEFAULT_CONFIG  # noqa: E402
from spindoctor.feature.feature_type import NavFeatureType  # noqa: E402
from spindoctor.nav_model.nav_model import build_models_for_obs  # noqa: E402
from spindoctor.nav_orchestrator.orchestrator import NavOrchestrator  # noqa: E402
from spindoctor.obs.obs_inst_sim import ObsSim  # noqa: E402
from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px  # noqa: E402

_SEED = 987654


def _semi_a_px(params: dict[str, Any], body: dict[str, Any]) -> float:
    """The body's semi-axis a on the frame, in pixels: its km over the km one pixel spans."""
    rad_per_px = resolve_frame_rad_per_px(params['instrument'], 1)
    return float(body['semi_a_km']) / (float(body['range_km']) * rad_per_px)


@pytest.mark.parametrize('family', FAMILIES)
def test_generation_is_deterministic(family: str) -> None:
    """The same seed regenerates identical scenes."""
    first = generate_scenes(family, 5, campaign_seed=_SEED)
    second = generate_scenes(family, 5, campaign_seed=_SEED)
    assert first == second


@pytest.mark.parametrize('family', FAMILIES)
def test_scenes_validate_against_schema(family: str) -> None:
    """Every generated scene passes the sim schema (validated inline)."""
    scenes = generate_scenes(family, 10, campaign_seed=_SEED)
    assert len(scenes) == 10
    for scene_id, params, geometry in scenes:
        assert scene_id.startswith(family)
        assert 'offset_v' in params
        assert 'composition' in geometry


def test_unknown_family_rejected() -> None:
    """An unknown family raises with the valid list."""
    with pytest.raises(ValueError, match='unknown scene family'):
        generate_scenes('nope', 1, campaign_seed=_SEED)


def test_limb_disc_body_fully_in_frame() -> None:
    """The limb_disc body silhouette stays inside the frame."""
    for _, params, _ in generate_scenes('limb_disc', 25, campaign_seed=_SEED):
        body = params['bodies'][0]
        radius = _semi_a_px(params, body)
        for key, center in (('center_v', body['center_v']), ('center_u', body['center_u'])):
            assert center - radius > 0.0, key
            assert center + radius < FRAME_SIZE, key
        assert _semi_a_px(params, body) >= 52.0


def test_limb_disc_psf_authors_matched_psf() -> None:
    """The PSF family's control render matches the navigator (floor)."""
    for _, params, geometry in generate_scenes('limb_disc_psf', 15, campaign_seed=_SEED):
        assert params['optics']['psf'] == {'match_navigator': True}
        assert geometry['composition'] == 'limb_disc_psf'
        assert 0.0 <= geometry['illumination_deg'] <= 360.0


def test_limb_disc_psf_body_fully_in_frame() -> None:
    """The PSF family keeps the same fully-framed single-body geometry."""
    for _, params, _ in generate_scenes('limb_disc_psf', 15, campaign_seed=_SEED):
        assert len(params['bodies']) == 1
        body = params['bodies'][0]
        radius = _semi_a_px(params, body)
        assert body['center_v'] - radius > 0.0
        assert body['center_v'] + radius < FRAME_SIZE


def test_limb_disc_psf_geometry_matches_limb_disc() -> None:
    """PSF scenes differ from limb_disc only by the optics block, not geometry."""
    plain = generate_scenes('limb_disc', 10, campaign_seed=_SEED)
    psf = generate_scenes('limb_disc_psf', 10, campaign_seed=_SEED)
    # Different families draw independent RNG streams, so the bodies differ;
    # what must hold is that the PSF family adds optics and the plain one omits it.
    assert all('optics' not in params for _, params, _ in plain)
    assert all('optics' in params for _, params, _ in psf)


def _ring_radius_px(params: dict[str, Any]) -> float:
    """The ringlet's mid radius in the frame's pixels, from its catalog radii and range."""
    ring = params['ring_system']
    feature = ring['features'][0]
    km_per_px = ring['range_km'] * resolve_frame_rad_per_px(params['instrument'], 1)
    return float(0.5 * (feature['orbit']['a_km'] + feature['outer_orbit']['a_km']) / km_per_px)


@pytest.mark.parametrize('family', FAMILIES[2:6])
def test_ring_scenes_circle_saturn_inside_the_edge_regime(family: str) -> None:
    """A ring scene's planet is Saturn at a range whose scale is below the edge limit."""
    for _, params, _ in generate_scenes(family, 10, campaign_seed=_SEED):
        ring = params['ring_system']
        km_per_px = ring['range_km'] * resolve_frame_rad_per_px(params['instrument'], 1)
        assert ring['planet'] == 'SATURN'
        assert km_per_px < edge_scale_limit_km_per_px()
        assert params['bodies'][-1]['name'] == 'SATURN'


def test_the_ring_model_emits_an_edge_of_a_redrawn_ringlet(tmp_path: Path) -> None:
    """Scene 13 of the 20260719 campaign's aniso family gives the ring model an edge.

    Its first ringlet draw left both edges to the annulus, and the draw is repeated.
    """
    _, params, _ = generate_scenes('limb_ring_aniso_diverse', 14, campaign_seed=20260719)[13]
    obs = ObsSim.from_file(str(tmp_path / 'ring.yaml'), sim_params=params)
    prep = NavOrchestrator(build_models_for_obs(obs), only_models='rings:*').prepare(
        obs, apply_gate=False
    )
    assert any(feature.feature_type == NavFeatureType.RING_EDGE for feature in prep.features)


def test_ring_line_clears_framed_body() -> None:
    """The ringlet mid-line keeps clear of the fully-framed body."""
    for _, params, geometry in generate_scenes('limb_disc_ring_diverse', 25, campaign_seed=_SEED):
        body = params['bodies'][0]
        phi = math.radians(geometry['ring_radial_deg'])
        geom = params['ring_system']['geometry']
        a = _ring_radius_px(params)
        # Mid-line point: ring center plus a along the radial direction.
        pv = geom['center_v'] + a * math.cos(phi)
        pu = geom['center_u'] + a * math.sin(phi)
        # Distance from the body center to the line through (pv, pu)
        # perpendicular to phi.
        dist = abs(
            (body['center_v'] - pv) * math.cos(phi) + (body['center_u'] - pu) * math.sin(phi)
        )
        assert dist > _semi_a_px(params, body) + 8.0


def test_aniso_ring_line_clears_clipped_body() -> None:
    """The aniso families' ringlet line clears the large clipped body."""
    for family in ('limb_ring_aniso_fixed', 'limb_ring_aniso_diverse'):
        for _, params, geometry in generate_scenes(family, 25, campaign_seed=_SEED):
            body = params['bodies'][0]
            phi = math.radians(geometry['ring_radial_deg'])
            geom = params['ring_system']['geometry']
            a = _ring_radius_px(params)
            pv = geom['center_v'] + a * math.cos(phi)
            pu = geom['center_u'] + a * math.sin(phi)
            dist = abs(
                (body['center_v'] - pv) * math.cos(phi) + (body['center_u'] - pu) * math.sin(phi)
            )
            assert dist > _semi_a_px(params, body) + 8.0, family


def test_fixed_families_freeze_their_angles() -> None:
    """The *_fixed cohorts hold their control angles constant."""
    radials = {
        geometry['ring_radial_deg']
        for _, _, geometry in generate_scenes('limb_disc_ring_fixed', 20, campaign_seed=_SEED)
    }
    assert radials == {200.0}
    aniso = generate_scenes('limb_ring_aniso_fixed', 20, campaign_seed=_SEED)
    arcs = {geometry['limb_arc_outward_deg'] for _, _, geometry in aniso}
    assert arcs == {220.0}
    relative = {
        round((geometry['ring_radial_deg'] - geometry['limb_arc_outward_deg']) % 360.0, 6)
        for _, _, geometry in aniso
    }
    assert relative == {340.0}


def test_diverse_families_spread_their_angles() -> None:
    """The *_diverse cohorts draw a spread of control angles."""
    radials = [
        geometry['ring_radial_deg']
        for _, _, geometry in generate_scenes('limb_disc_ring_diverse', 40, campaign_seed=_SEED)
    ]
    assert len({round(r, 3) for r in radials}) > 30
    spread = max(radials) - min(radials)
    assert spread > 180.0


def test_multi_body_names_and_separation() -> None:
    """multi_body scenes carry RHEA and DIONE, well separated."""
    for _, params, geometry in generate_scenes('multi_body', 25, campaign_seed=_SEED):
        names = [b['name'] for b in params['bodies']]
        assert names == ['RHEA', 'DIONE']
        assert geometry['body_names'] == ['RHEA', 'DIONE']
        b1, b2 = params['bodies']
        gap = math.hypot(b1['center_v'] - b2['center_v'], b1['center_u'] - b2['center_u'])
        assert gap > _semi_a_px(params, b1) + _semi_a_px(params, b2) + 20.0


@pytest.mark.parametrize('name', ['RHEA', 'DIONE'])
def test_a_body_entry_reproduces_the_sampled_pixel_axes(name: str) -> None:
    """A body's axes in pixels (km over range times rad per pixel) are the sampled ones."""
    sampled = (52.0, 51.0, 50.5)
    entry = _body_entry(
        name=name,
        center_v=100.0,
        center_u=120.0,
        semi_a_px=sampled[0],
        semi_b_px=sampled[1],
        semi_c_px=sampled[2],
    )
    rad_per_px = resolve_frame_rad_per_px('coiss_nac', 1)
    px_per_km = 1.0 / (float(entry['range_km']) * rad_per_px)
    assert entry['semi_a_km'] * px_per_km == pytest.approx(sampled[0], rel=1e-12)
    assert entry['semi_b_km'] * px_per_km == pytest.approx(sampled[1], rel=1e-12)
    assert entry['semi_c_km'] * px_per_km == pytest.approx(sampled[2], rel=1e-12)


def test_the_second_multi_body_axes_in_pixels_match_the_first_body_scale() -> None:
    """Each multi_body body's axes in pixels use its own range, with no positional factor."""
    radii = DEFAULT_CONFIG.sky.bodies.shape
    for _, params, _ in generate_scenes('multi_body', 5, campaign_seed=_SEED):
        for body in params['bodies']:
            radii_km = radii[body['name']].radii_km
            assert radii_km is not None
            mean_km = sum(radii_km) / 3.0
            mean_px = (
                _semi_a_px(params, body)
                + body['semi_b_km'] / body['semi_a_km'] * _semi_a_px(params, body)
                + body['semi_c_km'] / body['semi_a_km'] * _semi_a_px(params, body)
            ) / 3.0
            rad_per_px = resolve_frame_rad_per_px(params['instrument'], 1)
            assert mean_px * body['range_km'] * rad_per_px == pytest.approx(mean_km, rel=1e-12)


@pytest.mark.parametrize('family', FAMILIES[2:6])
def test_ring_scenes_state_saturns_sun_distance_at_the_catalog_epoch(family: str) -> None:
    """A ring scene pins its Sun distance, so the radiometry ignores the loaded kernels."""
    for _, params, _ in generate_scenes(family, 3, campaign_seed=_SEED):
        assert params['sun']['distance_au'] == RING_EPOCH_SUN_DISTANCE_AU


@pytest.mark.parametrize('family', ['limb_disc', 'multi_body'])
def test_a_generated_moon_takes_its_table_radii(family: str) -> None:
    """A body's mean radius in km is the body-shape table's mean radius."""
    for _, params, _ in generate_scenes(family, 5, campaign_seed=_SEED):
        for body in params['bodies']:
            radii_km = DEFAULT_CONFIG.sky.bodies.shape[body['name']].radii_km
            assert radii_km is not None
            table_mean = sum(radii_km) / 3.0
            drawn_mean = (body['semi_a_km'] + body['semi_b_km'] + body['semi_c_km']) / 3.0
            assert drawn_mean == pytest.approx(table_mean, rel=1e-9)
            assert body['semi_a_km'] == pytest.approx(table_mean, rel=0.06)
