"""Tests for spindoctor.sim.scene.ring_catalog: ring scenes written from the ring catalog."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.packaged_sections import config_with_rings, packaged_rings, ring_catalog
from tests.spindoctor.sim.scenes import render_ring_mapping, typed_ring_system

from spindoctor.config import DEFAULT_CONFIG, Config
from spindoctor.config.sections_rings import RingFeatureEntry, RingModeEntry
from spindoctor.sim.scene.idealized_ring import IdealizedRingFeatureGap, IdealizedRingFeatureRinglet
from spindoctor.sim.scene.io import load_sim_scene
from spindoctor.sim.scene.ring_catalog import (
    WAVE_OCCLUSION_TAU_FLOOR,
    CatalogRings,
    catalog_ring_features,
    scene_ring_catalog,
    scene_ring_occlusion_config,
)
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
                'geometry': {'opening_deg_obs': 90.0},
                'features': [feature],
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
        },
        'features': [feature],
        'range_km': 1.0e6,
    }
    shape = (3, length) if lam == 0.0 else (length, 3)
    # The range lets the catalog give lengths in km. The strip is drawn orthographically at
    # the stated km per pixel, which the test fixes rather than takes from the range.
    maps = render_ring_mapping(
        shape,
        system,
        center_v=center_v,
        center_u=center_u,
        node_deg=0.0,
        time=_TIME,
        epoch=epoch,
        km_per_pixel=_KM_PER_PIXEL,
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


def _band_catalog(inner_rms: float | None, outer_rms: float | None) -> Any:
    """A configuration whose one planet has one gap, its edges with the given fit residuals.

    The configured default uncertainty of an edge without a residual is 3.5 km.
    """

    def edge(a: float, rms: float | None) -> list[dict[str, Any]]:
        mode: dict[str, Any] = {
            'mode': 1,
            'a': a,
            'ae': 1.0,
            'long_peri': 10.0,
            'rate_peri': 0.0,
        }
        if rms is not None:
            mode['rms'] = rms
        return [mode]

    catalog = ring_catalog(
        {
            'epoch': '2008-01-01 12:00:00',
            'fade_width_pix': 100,
            'min_allowed_fade_width_pix': 3.0,
            'min_feature_pixels': 2.0,
            'features': {
                'test_gap': {
                    'feature_type': 'GAP',
                    'name': 'Test',
                    'inner_data': edge(100000.0, inner_rms),
                    'outer_data': edge(100050.0, outer_rms),
                }
            },
        }
    )
    return config_with_rings(
        packaged_rings(ring_features={'SATURN': catalog}, default_orbit_radial_sigma_km=3.5)
    )


def _gap_sigma(inner_rms: float | None, outer_rms: float | None) -> dict[str, Any]:
    """The declared orbit uncertainty the importer writes for the one-gap catalog."""
    rings = catalog_ring_features(
        'SATURN',
        time=_TIME,
        ringlet_tau=1.0,
        gap_tau=1.0,
        edge_tau=1.0,
        config=_band_catalog(inner_rms, outer_rms),
    )
    sigma: dict[str, Any] = rings.features[0]['declared_orbit_sigma']
    return sigma


def test_a_band_carries_its_outer_edges_own_uncertainty() -> None:
    """The outer edge's fit residual is the uncertainty of the band's outer orbit."""
    assert _gap_sigma(0.2, 0.7)['outer_orbit'] == {'sigma_a_km': 0.7}


def test_a_band_keeps_its_inner_edges_uncertainty() -> None:
    """The inner edge's fit residual stays the band's own uncertainty."""
    assert _gap_sigma(0.2, 0.7)['sigma_a_km'] == 0.2


def test_an_edge_without_a_fit_residual_takes_the_configured_default() -> None:
    """An inner edge whose catalog entry gives no residual takes the configured default."""
    assert _gap_sigma(None, 0.7)['sigma_a_km'] == 3.5


def test_an_outer_edge_without_a_fit_residual_takes_the_configured_default() -> None:
    """An outer edge whose catalog entry gives no residual takes the configured default."""
    assert _gap_sigma(0.2, None)['outer_orbit'] == {'sigma_a_km': 3.5}


def _scene_catalog(
    features: list[dict[str, Any]],
    *,
    km_per_pixel: float = 2.0,
    epoch_et: float = 0.5,
    elapsed_days: float = 0.0,
) -> dict[str, RingFeatureEntry]:
    """The catalog features written from scene features, over the packaged Saturn catalog."""
    system = typed_ring_system(
        {
            'geometry': {'opening_deg_obs': 30.0},
            'range_km': 1.0e6,
            'features': features,
        }
    )
    configured = packaged_rings().ring_features['SATURN']
    return scene_ring_catalog(
        system,
        km_per_pixel=km_per_pixel,
        configured=configured,
        epoch_et=epoch_et,
        elapsed_days=elapsed_days,
    ).features


def _orbit_px(a_px: float, **keys: Any) -> dict[str, Any]:
    """A circular orbit block, with any keys added."""
    return {'a_px': a_px, 'ae_px': 0.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 0.0, **keys}


def _base_a(modes: tuple[RingModeEntry, ...] | None) -> float | None:
    """The semimajor axis of an edge's base orbit, or None for an edge the feature lacks."""
    if modes is None:
        return None
    return next(mode.a for mode in modes if mode.a is not None)


_KINDS: list[tuple[str, dict[str, Any], str, float | None, float | None]] = [
    ('ringlet', {'kind': 'ringlet', 'width_px': 5.0}, 'RINGLET', 100.0, 110.0),
    ('gap', {'kind': 'gap', 'width_px': 5.0}, 'GAP', 100.0, 110.0),
    ('edge_out', {'kind': 'edge', 'side': 'out'}, 'RINGLET', 100.0, None),
    ('edge_in', {'kind': 'edge', 'side': 'in'}, 'RINGLET', None, 100.0),
    ('ramp_out', {'kind': 'ramp', 'width_px': 5.0, 'side': 'out'}, 'RINGLET', None, 110.0),
    ('ramp_in', {'kind': 'ramp', 'width_px': 5.0, 'side': 'in'}, 'RINGLET', 100.0, None),
    (
        'wave',
        {'kind': 'wave', 'wavelength_px': 4.0, 'density_wave_damping_px': 20.0},
        'RINGLET',
        100.0,
        None,
    ),
]


@pytest.mark.parametrize(
    ('keys', 'feature_type', 'inner_km', 'outer_km'),
    [kind[1:] for kind in _KINDS],
    ids=[kind[0] for kind in _KINDS],
)
def test_a_feature_kind_is_published_as_the_boundaries_the_navigator_fits(
    keys: dict[str, Any], feature_type: str, inner_km: float | None, outer_km: float | None
) -> None:
    """Each kind becomes the catalog feature whose edges are the ones the navigator fits."""
    feature = {'name': 'F', 'tau': 0.5, 'orbit': _orbit_px(50.0), **keys}
    entry = _scene_catalog([feature])['F']
    assert entry.feature_type == feature_type
    assert _base_a(entry.inner_data) == inner_km
    assert _base_a(entry.outer_data) == outer_km


def test_an_envelope_is_left_out_of_the_catalog() -> None:
    """An envelope lacks a boundary, and a catalog leaves it out."""
    envelope = {
        'name': 'E',
        'kind': 'envelope',
        'tau': 0.5,
        'fwhm_px': 6.0,
        'orbit': _orbit_px(50.0),
    }
    assert _scene_catalog([envelope]) == {}


def test_a_band_with_its_own_outer_orbit_publishes_that_orbit() -> None:
    """A ringlet that gives an outer orbit publishes the outer orbit's own radius."""
    feature = {
        'name': 'F',
        'kind': 'ringlet',
        'tau': 0.5,
        'orbit': _orbit_px(50.0),
        'outer_orbit': _orbit_px(53.0, ae_px=0.5),
    }
    entry = _scene_catalog([feature])['F']
    assert entry.outer_data is not None
    assert (_base_a(entry.outer_data), entry.outer_data[0].ae) == (106.0, 1.0)


def test_a_widened_edge_keeps_the_orbit_modes() -> None:
    """The outer edge of a band is the orbit widened, with the orbit's perturbations."""
    modes = [{'m': 2, 'amp_px': 0.5, 'peri_deg': 10.0, 'pattern_speed_deg_per_day': 1.0}]
    feature = {
        'name': 'F',
        'kind': 'ringlet',
        'tau': 0.5,
        'width_px': 5.0,
        'orbit': _orbit_px(50.0, modes=modes),
    }
    entry = _scene_catalog([feature])['F']
    assert entry.inner_data is not None
    assert entry.outer_data is not None
    assert entry.outer_data[1:] == entry.inner_data[1:]


def _eccentric_edge_modes(ae_px: float) -> tuple[RingModeEntry, ...]:
    """The inner edge's modes for a ringlet of a 100 px semimajor axis and the given ae."""
    feature = {
        'name': 'F',
        'kind': 'ringlet',
        'tau': 0.5,
        'width_px': 5.0,
        'orbit': _orbit_px(100.0, ae_px=ae_px, long_peri_deg=30.0, rate_peri_deg_per_day=2.0),
    }
    entry = _scene_catalog([feature], km_per_pixel=1.0)['F']
    assert entry.inner_data is not None
    return entry.inner_data


def test_a_nearly_circular_edge_is_published_as_the_first_order_ellipse() -> None:
    """An orbit whose conic differs from the ellipse by under 0.01 px keeps the ellipse alone."""
    modes = _eccentric_edge_modes(0.5)
    assert [(mode.mode, mode.a, mode.ae) for mode in modes] == [(1, 100.0, 0.5)]


def test_an_eccentric_edge_keeps_its_semimajor_axis_as_the_base_radius() -> None:
    """The base mode's radius is the scene's semimajor axis, by which the model filters edges."""
    assert _eccentric_edge_modes(10.0)[0].a == 100.0


def test_an_eccentric_edge_is_published_as_the_conic_series() -> None:
    """The conic of a = 100 px, ae = 10 px has a first harmonic, a breathing mode, and a second."""
    modes = _eccentric_edge_modes(10.0)
    root = math.sqrt(1.0 - 0.01)
    beta = (1.0 - root) / 0.1
    assert modes[0].ae == pytest.approx(200.0 * root * beta, rel=1.0e-12)
    assert modes[1].mode == 0
    assert modes[1].amplitude == pytest.approx(100.0 * (1.0 - root))
    assert modes[2].mode == 2
    assert modes[2].amplitude == pytest.approx(200.0 * root * beta**2, rel=1.0e-12)


def test_a_near_parabolic_edge_publishes_no_harmonic_above_the_radial_modes() -> None:
    """A series that has not converged by mode 90 stops there, as a higher mode is a tilt."""
    modes = _eccentric_edge_modes(99.9)
    assert max(mode.mode for mode in modes) == 90


def test_a_near_unit_eccentricity_edge_is_published_at_a_bounded_size() -> None:
    """An eccentricity of 1 less 1e-12 publishes a bounded series instead of an endless one."""
    feature = {
        'name': 'F',
        'kind': 'ringlet',
        'tau': 0.5,
        'width_px': 5.0,
        'orbit': _orbit_px(1.0e6, ae_px=1.0e6 * (1.0 - 1.0e-12)),
    }
    entry = _scene_catalog([feature], km_per_pixel=1.0)['F']
    assert entry.inner_data is not None
    assert len(entry.inner_data) <= 92


def test_an_even_harmonic_of_the_conic_is_turned_half_a_wave_and_follows_the_pericenter() -> None:
    """The second harmonic's phase is the pericenter plus 90 degrees."""
    second = _eccentric_edge_modes(10.0)[2]
    assert second.phase == 120.0


def test_the_published_phases_are_the_scenes_at_its_time_and_every_rate_is_zero() -> None:
    """Each phase advances by its rate times the days since the ring epoch.  Each rate is zero."""
    tilt = [{'m': 1, 'amp_px': 0.2, 'node_deg': 5.0, 'pattern_speed_deg_per_day': 3.0}]
    radial = [{'m': 4, 'amp_px': 0.5, 'peri_deg': 20.0, 'pattern_speed_deg_per_day': 100.0}]
    feature = {
        'name': 'F',
        'kind': 'ringlet',
        'tau': 0.5,
        'width_px': 5.0,
        'orbit': _orbit_px(
            100.0,
            ae_px=0.5,
            long_peri_deg=30.0,
            rate_peri_deg_per_day=2.0,
            modes=radial,
            inclination_modes=tilt,
        ),
    }
    entry = _scene_catalog([feature], km_per_pixel=1.0, elapsed_days=10.0)['F']
    assert entry.inner_data is not None
    base, radial_mode, tilt_mode = entry.inner_data
    assert base.long_peri == 50.0
    assert radial_mode.phase == 1020.0
    assert tilt_mode.phase == 35.0
    assert [(mode.rate_peri, mode.pattern_speed) for mode in entry.inner_data] == [
        (0.0, None),
        (None, 0.0),
        (None, 0.0),
    ]


def test_an_inclination_mode_is_published_above_the_radial_modes() -> None:
    """An inclination mode of wavenumber m is catalog mode 90 + m."""
    tilt = [{'m': 1, 'amp_px': 0.2, 'node_deg': 5.0, 'pattern_speed_deg_per_day': 0.0}]
    feature = {
        'name': 'F',
        'kind': 'edge',
        'side': 'out',
        'tau': 0.5,
        'orbit': _orbit_px(50.0, inclination_modes=tilt),
    }
    entry = _scene_catalog([feature])['F']
    assert entry.inner_data is not None
    assert entry.inner_data[1].mode == 91


def _edge_rms(sigma: dict[str, Any], orbit: dict[str, Any]) -> float | None:
    """The residual published for the inner edge of an edge feature with this orbit."""
    feature = {
        'name': 'F',
        'kind': 'edge',
        'side': 'out',
        'tau': 0.5,
        'orbit': orbit,
        'declared_orbit_sigma': sigma,
    }
    entry = _scene_catalog([feature])['F']
    assert entry.inner_data is not None
    return entry.inner_data[0].rms


def test_a_semimajor_axis_uncertainty_alone_is_published_in_km() -> None:
    """When only a sigma_a is declared, the residual is the sigma_a in km."""
    assert _edge_rms({'sigma_a_px': 0.25}, _orbit_px(50.0)) == 0.5


def test_an_eccentric_amplitude_uncertainty_joins_the_residual() -> None:
    """A sigma_ae adds to the residual in quadrature with sigma_a, in km."""
    rms = _edge_rms({'sigma_a_px': 0.25, 'sigma_ae_px': 0.1}, _orbit_px(50.0))
    assert rms == pytest.approx(2.0 * math.hypot(0.25, 0.1), rel=1.0e-12)


def test_a_pericenter_uncertainty_joins_the_residual_through_the_amplitude() -> None:
    """A pericenter sigma moves the edge by ae times the sigma in radians, in quadrature."""
    orbit = _orbit_px(50.0, ae_px=5.0)
    rms = _edge_rms({'sigma_a_px': 0.001, 'sigma_ae_px': 5.0, 'sigma_long_peri_deg': 20.0}, orbit)
    assert rms == pytest.approx(2.0 * math.hypot(0.001, 5.0), rel=1.0e-12)
    rms = _edge_rms({'sigma_a_px': 0.001, 'sigma_long_peri_deg': 20.0}, orbit)
    assert rms == pytest.approx(2.0 * math.hypot(0.001, 5.0 * math.radians(20.0)), rel=1.0e-12)


def test_an_eccentric_amplitude_uncertainty_alone_is_published_in_km() -> None:
    """A block that omits its sigma_a publishes its other declared errors."""
    assert _edge_rms({'sigma_ae_px': 2.0}, _orbit_px(50.0, ae_px=1.0)) == 4.0


def test_a_pericenter_uncertainty_alone_is_published_through_the_amplitude() -> None:
    """A lone pericenter sigma moves the edge by ae times the sigma in radians."""
    rms = _edge_rms({'sigma_long_peri_deg': 20.0}, _orbit_px(50.0, ae_px=5.0))
    assert rms == pytest.approx(2.0 * 5.0 * math.radians(20.0), rel=1.0e-12)


def test_an_outer_block_without_a_semimajor_axis_uncertainty_publishes_its_own_terms() -> None:
    """An outer block that omits its sigma_a speaks for the outer edge with a sigma_a of zero."""
    feature = {
        'name': 'F',
        'kind': 'gap',
        'width_px': 5.0,
        'tau': 0.5,
        'orbit': _orbit_px(50.0),
        'declared_orbit_sigma': {'sigma_a_px': 1.0, 'outer_orbit': {'sigma_ae_px': 0.2}},
    }
    entry = _scene_catalog([feature])['F']
    assert entry.outer_data is not None
    assert entry.outer_data[0].rms == pytest.approx(0.4, rel=1.0e-12)


def test_an_undeclared_uncertainty_publishes_no_residual() -> None:
    """A feature that declares no sigma leaves the production default to apply."""
    feature = {'name': 'F', 'kind': 'edge', 'side': 'out', 'tau': 0.5, 'orbit': _orbit_px(50.0)}
    entry = _scene_catalog([feature])['F']
    assert entry.inner_data is not None
    assert entry.inner_data[0].rms is None


@pytest.mark.parametrize('epoch_et', [0.5, -1.0e8, 3.0e8])
def test_the_published_epoch_is_the_requested_instant(epoch_et: float) -> None:
    """The epoch string carries enough digits that its ET is the requested ET."""
    system = typed_ring_system({'geometry': {'opening_deg_obs': 30.0}, 'range_km': 1.0e6})
    configured = packaged_rings().ring_features['SATURN']
    catalog = scene_ring_catalog(
        system, km_per_pixel=1.0, configured=configured, epoch_et=epoch_et, elapsed_days=0.0
    )
    assert utc_to_et(catalog.epoch) == pytest.approx(epoch_et, abs=1.0e-5)


def test_the_published_catalog_keeps_the_configured_tuning_numbers() -> None:
    """The fade widths and the smallest feature width are the navigator's, not the scene's."""
    system = typed_ring_system({'geometry': {'opening_deg_obs': 30.0}, 'range_km': 1.0e6})
    configured = packaged_rings().ring_features['SATURN']
    catalog = scene_ring_catalog(
        system, km_per_pixel=1.0, configured=configured, epoch_et=0.5, elapsed_days=0.0
    )
    assert (
        catalog.fade_width_pix,
        catalog.min_allowed_fade_width_pix,
        catalog.min_feature_pixels,
    ) == (
        configured.fade_width_pix,
        configured.min_allowed_fade_width_pix,
        configured.min_feature_pixels,
    )


def _flat(modes: tuple[RingModeEntry, ...]) -> list[tuple[float, ...]]:
    """An edge's mode entries as numbers in mode order, the phase taken modulo a turn.

    The pattern rates are left out, as the published catalog freezes them.
    """
    return sorted(
        (
            mode.mode,
            mode.a or 0.0,
            mode.ae or 0.0,
            (mode.long_peri or 0.0) % 360.0,
            mode.amplitude or 0.0,
            (mode.phase or 0.0) % 360.0,
        )
        for mode in modes
    )


def test_the_saturn_catalog_round_trips_through_the_scene_features(saturn: CatalogRings) -> None:
    """Catalog to scene to catalog gives each feature's edges back, mode for mode."""
    configured = packaged_rings().ring_features['SATURN']
    system = typed_ring_system(
        {
            'geometry': {'opening_deg_obs': 30.0},
            'range_km': 1.0e6,
            'features': list(saturn.features),
        }
    )
    # At a scale where the catalog's most eccentric edge (the Maxwell ringlet) is within 0.01 px
    # of its first-order ellipse, where every edge keeps that ellipse.
    again = scene_ring_catalog(
        system,
        km_per_pixel=10.0,
        configured=configured,
        epoch_et=saturn.ring_epoch,
        elapsed_days=0.0,
    ).features
    written = [name.upper() for name in (feature['name'] for feature in saturn.features) if name]
    assert set(written) <= set(again)
    for key in written:
        source = configured.features[key.lower()]
        entry = again[key]
        sides = [data for data in (source.inner_data, source.outer_data) if data is not None]
        back = [data for data in (entry.inner_data, entry.outer_data) if data is not None]
        assert len(sides) == len(back)
        for want, got in zip(sides, back, strict=True):
            assert np.allclose(_flat(want), _flat(got), rtol=1.0e-9, atol=1.0e-9)


# The idealized ring scenes drawn at real Saturn radii, by path under the scene catalog.
_PHYSICAL_RING_SCENES = (
    'algorithmic_invariants/planted_offset_ring',
    'algorithmic_invariants/planted_rank1_ring_flat',
    'camera_roll/roll_ring_edges',
    'mixed_content/moon_over_ring_sheet',
    'ring_system/edge_wave_gap',
    'ring_system/edge_wave_gap_closeup',
    'ring_system/mmode_ringlet',
    'ring_system/mmode_ringlet_closeup',
    'ring_system/moonlet_propeller',
    'ring_system/orbit_error_ringlet',
    'ring_system/spoked_sheet',
)
# How far, in km, a drawn feature radius may sit from a catalog radius: the scenes write
# radii to three decimals.
_SCENE_RADIUS_TOLERANCE_KM = 0.01


def _known_saturn_radii_km() -> list[float]:
    """Return every edge radius of the Saturn ring catalog and of its annuli.

    Returns:
        The catalog's base radii, the semi-major axis of each edge's base orbit, and the
        inner and outer radius of each of the planet's occlusion annuli.
    """
    catalog = DEFAULT_CONFIG.sky.rings.ring_features['SATURN']
    radii: list[float] = []
    for entry in catalog.features.values():
        radii.extend(entry.base_radii)
        for data in (entry.inner_data, entry.outer_data):
            radii.extend(mode.a for mode in data or () if mode.a is not None)
    for inner, outer in DEFAULT_CONFIG.sky.stars.ring_occlusion_radii_km['SATURN']:
        radii.extend((inner, outer))
    return radii


def _drawn_edge_radii_km(features: list[dict[str, Any]]) -> list[tuple[str, float]]:
    """Return the name and radius of each edge a scene's ring features draw.

    Parameters:
        features: The scene's ``ring_system.features``.

    Returns:
        One pair for each feature's inner edge and one for its outer edge, when it has one.

    Raises:
        ValueError: If a band lacks both a width in km and an outer orbit.  A width in
            ring-plane pixels does not give a radius to check.
    """
    drawn: list[tuple[str, float]] = []
    for feature in features:
        name = str(feature.get('name', feature['kind']))
        inner = float(feature['orbit']['a_km'])
        drawn.append((name, inner))
        if 'outer_orbit' in feature:
            drawn.append((name, float(feature['outer_orbit']['a_km'])))
        elif feature['kind'] != 'edge':
            if 'width_km' not in feature:
                raise ValueError(f'{name} needs width_km or outer_orbit to check its outer edge')
            drawn.append((name, inner + float(feature['width_km'])))
    return drawn


@pytest.mark.parametrize('scene_path', _PHYSICAL_RING_SCENES)
def test_every_ring_scene_edge_is_at_a_catalog_or_annulus_radius(scene_path: str) -> None:
    """Each edge a physical ring scene draws sits at a radius of the ring catalog or an annulus."""
    scene = load_sim_scene(
        Path(__file__).parents[3] / 'integration/sim_scenes' / f'{scene_path}.yaml'
    )
    known = np.asarray(_known_saturn_radii_km())
    off = [
        (name, radius)
        for name, radius in _drawn_edge_radii_km(scene['ring_system']['features'])
        if float(np.min(np.abs(known - radius))) > _SCENE_RADIUS_TOLERANCE_KM
    ]
    assert off == []


def test_the_mmode_ringlet_stays_inside_the_planted_gap_at_every_longitude() -> None:
    """The Huygens ringlet of the m-mode scene lies between the gap's edges all the way round."""
    scene = load_sim_scene(
        Path(__file__).parents[3] / 'integration/sim_scenes/ring_system/mmode_ringlet.yaml'
    )
    block = {k: v for k, v in scene['ring_system'].items() if k not in ('planet', 'range_km')}
    system = typed_ring_system({**block, 'range_km': 1.0e6})
    assert system.features is not None
    by_name = {feature.name: feature for feature in system.features}
    lam = np.linspace(0.0, 2.0 * math.pi, 1441)

    def radii(block: Any) -> Any:
        assert block is not None
        return compute_orbit_radii(
            lam,
            ring_orbit(block, km_per_pixel=1.0),
            epoch=scene['ring_epoch'],
            time=scene['time'],
        )

    gap, ringlet = by_name['HUYGENS_GAP'], by_name['HUYGENS_RINGLET']
    assert isinstance(gap, IdealizedRingFeatureGap)
    assert isinstance(ringlet, IdealizedRingFeatureRinglet)
    assert np.all(radii(ringlet.orbit) > radii(gap.orbit))
    assert np.all(radii(ringlet.outer_orbit) < radii(gap.outer_orbit))


def test_a_band_with_a_pixel_width_is_refused_by_the_edge_check() -> None:
    """A band whose width is in ring-plane pixels is refused by the edge check."""
    band = {'name': 'A_RING', 'kind': 'ringlet', 'width_px': 1000.0, 'orbit': {'a_km': 122050.077}}
    with pytest.raises(ValueError, match='A_RING needs width_km or outer_orbit'):
        _drawn_edge_radii_km([band])


def _occlusion_annulus_km(feature: dict[str, Any]) -> tuple[float, float]:
    """The Titan ring-occlusion annulus that a scene with one feature sets, in km."""
    system = typed_ring_system(
        {'geometry': {'opening_deg_obs': 30.0}, 'range_km': 1.0e6, 'features': [feature]}
    )
    config = scene_ring_occlusion_config(DEFAULT_CONFIG, system, km_per_pixel=1.0)
    radii = config.sky.titan.navigation.ring_occlusion_radii_km
    return radii[0], radii[1]


def test_the_occlusion_configuration_keeps_the_override_files_of_its_source(
    tmp_path: Path,
) -> None:
    """The scene's configuration reports the user override files applied to the original."""
    first = tmp_path / 'first.yaml'
    second = tmp_path / 'second.yaml'
    first.write_text(
        'navigation:\n  orchestrator:\n    ensemble:\n      min_confidence: 0.1\n', encoding='utf-8'
    )
    second.write_text(
        'navigation:\n  orchestrator:\n    ensemble:\n      min_confidence: 0.1\n', encoding='utf-8'
    )
    source = Config()
    source.update_config(first)
    source.update_config(second)
    system = typed_ring_system(
        {'geometry': {'opening_deg_obs': 30.0}, 'range_km': 1.0e6, 'features': []}
    )
    config = scene_ring_occlusion_config(source, system, km_per_pixel=1.0)
    assert config.override_paths == (str(first), str(second))


def test_a_circular_outward_ramp_hides_titan_across_its_width() -> None:
    """A circular ramp from 160 px reaches 220 px, though only its sharp end is fitted."""
    ramp = {
        'name': 'R',
        'kind': 'ramp',
        'tau': 10.0,
        'width_px': 60.0,
        'side': 'out',
        'orbit': _orbit_px(160.0),
    }
    assert _occlusion_annulus_km(ramp) == pytest.approx((160.0, 220.0))


def test_a_circular_wave_hides_titan_out_to_where_its_optical_depth_fades() -> None:
    """A wave's material runs from its launch to the damped train's floor."""
    wave = {
        'name': 'W',
        'kind': 'wave',
        'tau': 1.0,
        'wavelength_px': 4.0,
        'density_wave_damping_px': 10.0,
        'orbit': _orbit_px(100.0),
    }
    inner, outer = _occlusion_annulus_km(wave)
    assert inner == pytest.approx(100.0)
    assert outer == pytest.approx(100.0 + 10.0 * math.log(1.0 / WAVE_OCCLUSION_TAU_FLOOR))


def test_an_edge_wave_widens_the_occlusion_annulus_by_its_amplitude() -> None:
    """An inward-filling edge with an edge wave of 10 px hides Titan out to 10 px past it."""
    edge = {
        'name': 'E',
        'kind': 'edge',
        'tau': 1.0,
        'side': 'in',
        'orbit': _orbit_px(
            100.0,
            edge_wave={
                'amp_px': 10.0,
                'wavelength_px': 200.0,
                'edge_wave_damping_deg': 57.29577951308232,
                'lam0_deg': 0.0,
            },
        ),
    }
    assert _occlusion_annulus_km(edge)[1] == pytest.approx(110.0)
