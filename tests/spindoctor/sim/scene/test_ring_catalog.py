"""Tests for spindoctor.sim.scene.ring_catalog: ring scenes written from the ring catalog."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import render_ring_mapping, typed_ring_system

from spindoctor.sim.scene.io import load_sim_scene
from spindoctor.sim.scene.ring_catalog import CatalogRings, catalog_ring_features
from spindoctor.sim.shared.ring import compute_orbit_radii, ring_orbit
from spindoctor.support.time import utc_to_et

# A time inside the dates of the dated Saturn features of 2006 to 2009.
_TIME = utc_to_et('2008-06-01 00:00:00')
# The render's scale: fine enough that a breathing mode of a few km moves an edge by
# tens of pixels.
_KM_PER_PIXEL = 0.1
# How far, in pixels, a drawn edge may land from its catalog radius: the edge's
# gradient centroid finds a sharp edge to a few hundredths of a pixel.
_EDGE_TOLERANCE_PX = 0.05
# The dense-rings scene written from the catalog, and the radii and optical depths its
# catalog features were written with.
_CATALOG_SCENE = (
    Path(__file__).parents[3] / 'integration/sim_scenes/dense_rings/huygens_gap_catalog.yaml'
)
_CATALOG_SCENE_RADII_KM = (117000.0, 119050.0)


@pytest.fixture(scope='module')
def saturn() -> CatalogRings:
    """The Saturn catalog written as scene features."""
    return catalog_ring_features('SATURN', time=_TIME, ringlet_tau=1.0, gap_tau=1.0, edge_tau=1.0)


def _catalog_radius(orbit: dict[str, Any], lam: float, *, epoch: float) -> float:
    """The radius of a catalog edge at longitude ``lam``, from the catalog's own forms.

    The base orbit is the conic of its ``a`` and ``ae``; each radial mode takes away
    ``amp * cos(m * (lam - peri))``, or ``amp * cos(peri)`` for a breathing mode, with
    the pericenter turned at the pattern speed from the epoch.
    """
    days = (_TIME - epoch) / 86400.0
    a, ae = orbit['a_km'], orbit['ae_km']
    e = ae / a
    peri = math.radians(orbit['long_peri_deg'] + orbit['rate_peri_deg_per_day'] * days)
    radius = a * (1.0 - e * e) / (1.0 + e * math.cos(lam - peri))
    for mode in orbit.get('modes', ()):
        phase = math.radians(mode['peri_deg'] + mode['pattern_speed_deg_per_day'] * days)
        angle = phase if mode['m'] == 0 else mode['m'] * (lam - phase)
        radius -= mode['amp_km'] * math.cos(angle)
    return float(radius)


def _feature_with(saturn: CatalogRings, test: Any) -> dict[str, Any]:
    """The first imported feature whose inner orbit passes ``test``."""
    return next(feature for feature in saturn.features if test(feature['orbit']))


def _modes(orbit: dict[str, Any]) -> list[dict[str, Any]]:
    """The radial modes of an orbit block."""
    return list(orbit.get('modes', ()))


def test_the_import_carries_a_breathing_mode(saturn: CatalogRings) -> None:
    """At least one imported edge has an m = 0 mode."""
    assert any(mode['m'] == 0 for feature in saturn.features for mode in _modes(feature['orbit']))


def test_the_import_carries_a_negative_mode(saturn: CatalogRings) -> None:
    """At least one imported edge has a mode with negative m."""
    assert any(mode['m'] < 0 for feature in saturn.features for mode in _modes(feature['orbit']))


def test_the_import_carries_an_inclination_mode(saturn: CatalogRings) -> None:
    """The catalog's mode 91 arrives as an m = 1 inclination mode."""
    feature = _feature_with(saturn, lambda orbit: 'inclination_modes' in orbit)
    assert feature['orbit']['inclination_modes'][0]['m'] == 1


def test_the_import_carries_moving_patterns(saturn: CatalogRings) -> None:
    """The catalog's pattern speeds arrive with their modes."""
    assert any(
        mode['pattern_speed_deg_per_day'] != 0.0
        for feature in saturn.features
        for mode in _modes(feature['orbit'])
    )


def test_a_dated_feature_outside_its_dates_is_left_out() -> None:
    """A feature dated 2005 is written at a 2005 time and left out at a 2008 time."""
    early = catalog_ring_features(
        'SATURN', time=utc_to_et('2005-06-01'), ringlet_tau=1.0, gap_tau=1.0, edge_tau=1.0
    )
    late_names = {
        feature['name']
        for feature in catalog_ring_features(
            'SATURN', time=_TIME, ringlet_tau=1.0, gap_tau=1.0, edge_tau=1.0
        ).features
    }
    assert {feature['name'] for feature in early.features} - late_names


def test_a_one_edged_gap_is_a_sheet_inside_its_inner_edge(saturn: CatalogRings) -> None:
    """A catalog gap that gives only its inner edge holds material inward of it."""
    names = {feature['name']: feature for feature in saturn.features}
    assert names['KEELER_GAP']['side'] == 'in'


def test_every_imported_edge_follows_its_catalog_orbit(saturn: CatalogRings) -> None:
    """Each edge's radius, as both sides read it, is its catalog radius in km."""
    lam = np.linspace(0.0, 2.0 * math.pi, 361)
    worst = 0.0
    for feature in saturn.features:
        system = typed_ring_system(
            {
                'geometry': {'opening_deg_obs': 90.0, 'opening_deg_sun': 30.0},
                'features': [feature],
                'km_per_pixel': 1.0,
                'range_km': 1.0e6,
            }
        )
        assert system.features is not None
        typed = system.features[0]
        for mapping, block in (
            (feature['orbit'], typed.orbit),
            (feature.get('outer_orbit'), getattr(typed, 'outer_orbit', None)),
        ):
            if mapping is None:
                continue
            assert block is not None
            radii = compute_orbit_radii(
                lam, ring_orbit(block, km_per_pixel=1.0), epoch=saturn.ring_epoch, time=_TIME
            )
            expected = [_catalog_radius(mapping, x, epoch=saturn.ring_epoch) for x in lam]
            deviation = np.abs(radii - np.array(expected))
            # A radius that is not finite counts as an infinite deviation.
            worst = max(worst, float(np.max(np.where(np.isfinite(deviation), deviation, np.inf))))
    assert worst < 1.0e-6


def _drawn_edge_km(feature: dict[str, Any], *, epoch: float, opening_deg: float) -> float:
    """The drawn radius of a feature's inner edge along one ray from the ring center.

    The frame is a strip on the ray at longitude 0 for a face-on view, or at longitude
    90 degrees, which runs across the line of nodes, for a tilted one.  The strip is
    placed so that the edge's catalog radius at that longitude falls near its middle.
    """
    lam = 0.0 if opening_deg == 90.0 else math.pi / 2.0
    expected = _catalog_radius(feature['orbit'], lam, epoch=epoch)
    sin_b = math.sin(math.radians(opening_deg))
    length = 600
    near = length / 2.0
    offset = expected / _KM_PER_PIXEL * sin_b - near
    center_v = 1.5 if lam == 0.0 else length + offset
    center_u = -offset if lam == 0.0 else 1.5
    system: dict[str, Any] = {
        'geometry': {
            'center_v': center_v,
            'center_u': center_u,
            'opening_deg_obs': opening_deg,
            'opening_deg_sun': 30.0,
        },
        'features': [feature],
        'km_per_pixel': _KM_PER_PIXEL,
        'range_km': 1.0e6,
    }
    shape = (3, length) if lam == 0.0 else (length, 3)
    maps = render_ring_mapping(
        shape,
        system,
        center_v=center_v,
        center_u=center_u,
        node_deg=0.0,
        time=_TIME,
        epoch=epoch,
    )
    # Along +u the radius grows with the index; along -v it shrinks.
    profile = maps.intensity[1, :] if lam == 0.0 else maps.intensity[::-1, 1]
    gradient = np.diff(profile)
    position = np.arange(1, profile.size, dtype=np.float64)
    window = slice(round(near) - 4, round(near) + 4)
    corner = float(np.sum(position[window] * gradient[window]) / np.sum(gradient[window]))
    return (corner + offset) / sin_b * _KM_PER_PIXEL


def test_a_breathing_edge_is_drawn_at_its_catalog_radius(saturn: CatalogRings) -> None:
    """The Titan ringlet's inner edge, with m = 0, -5, and -2 moving modes, lands on it."""
    feature = next(f for f in saturn.features if f['name'] == 'TITAN_RINGLET')
    drawn = _drawn_edge_km(feature, epoch=saturn.ring_epoch, opening_deg=90.0)
    expected = _catalog_radius(feature['orbit'], 0.0, epoch=saturn.ring_epoch)
    assert abs(drawn - expected) / _KM_PER_PIXEL < _EDGE_TOLERANCE_PX


def test_an_inclined_edge_is_drawn_at_its_catalog_radius_face_on(saturn: CatalogRings) -> None:
    """Seen face-on, an edge with an inclination mode lands on its catalog radius."""
    feature = _feature_with(saturn, lambda orbit: 'inclination_modes' in orbit)
    drawn = _drawn_edge_km(feature, epoch=saturn.ring_epoch, opening_deg=90.0)
    expected = _catalog_radius(feature['orbit'], 0.0, epoch=saturn.ring_epoch)
    assert abs(drawn - expected) / _KM_PER_PIXEL < _EDGE_TOLERANCE_PX


def test_an_inclined_edge_seen_tilted_shows_its_height(saturn: CatalogRings) -> None:
    """At B = 30 degrees, the edge's height z at 90 degrees moves it by z cot(B).

    Across the line of nodes, the orthographic projection draws a point of height z
    where a point of the plane z cot(B) farther out would be.
    """
    feature = _feature_with(saturn, lambda orbit: 'inclination_modes' in orbit)
    mode = feature['orbit']['inclination_modes'][0]
    days = (_TIME - saturn.ring_epoch) / 86400.0
    node = math.radians(mode['node_deg'] + mode['pattern_speed_deg_per_day'] * days)
    height = mode['amp_km'] * math.sin(math.pi / 2.0 - node)
    drawn = _drawn_edge_km(feature, epoch=saturn.ring_epoch, opening_deg=30.0)
    expected = _catalog_radius(feature['orbit'], math.pi / 2.0, epoch=saturn.ring_epoch)
    shift = height / math.tan(math.radians(30.0))
    assert abs(drawn - (expected + shift)) / _KM_PER_PIXEL < _EDGE_TOLERANCE_PX


def test_the_catalog_scene_holds_the_catalog_features() -> None:
    """The catalog features of the ``huygens_gap_catalog`` scene are the importer's output."""
    scene = load_sim_scene(_CATALOG_SCENE)
    imported = catalog_ring_features(
        'SATURN',
        time=scene['time'],
        ringlet_tau=1.0,
        gap_tau=0.1,
        edge_tau=0.5,
        radii_km=_CATALOG_SCENE_RADII_KM,
    )
    names = {feature['name'] for feature in imported.features}
    drawn = [feature for feature in scene['ring_system']['features'] if feature['name'] in names]
    assert drawn == json.loads(json.dumps(list(imported.features)))


def test_the_catalog_scene_takes_the_catalog_epoch() -> None:
    """The ``huygens_gap_catalog`` scene's ring epoch is the catalog's epoch."""
    scene = load_sim_scene(_CATALOG_SCENE)
    epoch = catalog_ring_features(
        'SATURN', time=scene['time'], ringlet_tau=1.0, gap_tau=0.1, edge_tau=0.5
    ).ring_epoch
    assert scene['ring_epoch'] == pytest.approx(epoch, abs=1.0e-3)


def test_a_reversed_radius_range_is_refused() -> None:
    """A radius range whose inner radius exceeds its outer one is refused."""
    with pytest.raises(ValueError, match='radii_km runs inward'):
        catalog_ring_features(
            'SATURN',
            time=_TIME,
            ringlet_tau=1.0,
            gap_tau=1.0,
            edge_tau=1.0,
            radii_km=(119050.0, 117000.0),
        )
