"""Tests for the rings of a simulated twin of a real frame.

The optical-depth table and the script that builds it are checked here without the
archive; the rebuild from the Voyager volume is an integration test.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import math
import os
import sys
from itertools import pairwise
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import typed_ring_feature
from tests.spindoctor.sim.test_twin_ring_plane import off_frame_planet_scene

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.sim.render.rings.photometry import ring_reflection_factor
from spindoctor.sim.render.rings.profiles import FeatureBoundaries, feature_tau
from spindoctor.sim.scene.boundary import build_nav_params
from spindoctor.sim.scene.ring_catalog import catalog_ring_features
from spindoctor.sim.scene.truth_ring import DEFAULT_RING_PHASE_G
from spindoctor.sim.scene.validate import parse_scene, validate_sim_params
from spindoctor.sim.shared.lighting import henyey_greenstein_phase
from spindoctor.sim.shared.ring import compute_orbit_radii, ring_orbit
from spindoctor.sim.shared.ring_layout import ring_feature_layout
from spindoctor.sim.shared.ring_projection import RingProjection
from spindoctor.sim.twin_rings import (
    SATURN_RING_REGIONS,
    SATURN_TAU_FILE,
    TauProfile,
    _Band,
    _catalog_bands,
    _level_and_albedo,
    load_saturn_tau,
    ring_features_for_view,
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


_TIME = 5.4e8
_FACTORS = {'C': 0.3, 'B': 0.5, 'CD': 0.45, 'A': 0.6}
_EVERY_REGION = dict.fromkeys(SATURN_RING_REGIONS, 1.0)


def _planet_and_rings(features: list[dict[str, Any]]) -> dict[str, Any]:
    """The off-frame planet scene with the given ring features and the catalog's epoch."""
    scene = off_frame_planet_scene()
    scene['ring_system']['features'] = features
    scene['ring_epoch'] = 2.5e8
    return scene


def _full_view(time: float = _TIME, factors: dict[str, float] = _FACTORS) -> Any:
    """The twin's features for a view of the whole of the main rings."""
    return ring_features_for_view(
        time=time, radii_km=(74000.0, 136770.0), factors=factors, config=DEFAULT_CONFIG
    )


def _named(rings: Any, name: str) -> dict[str, Any]:
    """The feature of a ring view with a name."""
    feature: dict[str, Any] = next(f for f in rings.features if f['name'] == name)
    return feature


def _catalog_band(name: str, time: float = _TIME) -> dict[str, Any]:
    """The scene entry of a catalog gap or ringlet, in the catalog's longitudes."""
    catalog = catalog_ring_features(
        'SATURN', time=time, ringlet_tau=1.0, gap_tau=1.0, edge_tau=1.0, navigable=False,
        radii_km=(74000.0, 137000.0), config=DEFAULT_CONFIG,
    )  # fmt: skip
    return next(feature for feature in catalog.features if feature['name'] == name)


def _composed(
    features: list[dict[str, Any]],
    radii_km: np.ndarray,
    *,
    lam: float,
    epoch: float,
    time: float,
    height_shift: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The optical depth and albedo composed by the renderer at radii and one longitude.

    Each feature's edges are drawn at the radii of its orbits at the longitude, from the
    epoch to the time, shifted by the edges' heights as the view shows them.  The albedo
    is the mean weighted by each feature's optical depth.  Last comes the number of
    features with optical depth at each radius, a region's two envelopes counting once.
    """
    total = np.zeros(radii_km.size)
    weighted = np.zeros(radii_km.size)
    drawn: dict[str, np.ndarray] = {}
    for entry in features:
        feature = typed_ring_feature(entry)
        layout = ring_feature_layout(feature, scale=1.0, km_per_pixel=1.0)

        def edge(orbit: Any) -> Any:
            shifted = dataclasses.replace(
                ring_orbit(orbit, km_per_pixel=1.0),
                height_to_radius=height_shift[0],
                height_per_radius=height_shift[1],
            )
            radius = compute_orbit_radii(np.array([lam]), shifted, epoch=epoch, time=time)
            return np.full(radii_km.size, float(radius[0]))

        outer = getattr(feature, 'outer_orbit', None)
        bounds = FeatureBoundaries(
            inner=edge(feature.orbit), outer=None if outer is None else edge(outer)
        )
        tau = feature_tau(layout, radii_km, bounds)
        total += tau
        weighted += tau * float(entry['albedo'])
        name = entry['name'].removesuffix('-LOW')
        drawn[name] = drawn.get(name, np.zeros(radii_km.size, dtype=bool)) | (tau > 0.0)
    albedo = np.divide(weighted, total, out=np.zeros(radii_km.size), where=total > 0.0)
    return total, albedo, np.sum(list(drawn.values()), axis=0)


def _in_window(rings: Any, radius_km: float) -> bool:
    """Whether a radius lies in a band's window."""
    return any(low <= radius_km <= high for low, high in rings.windows)


def _drawn_radii(orbit: dict[str, Any], *, epoch: float, time: float) -> np.ndarray:
    """An orbit's radii at 720 longitudes, as the renderer draws it."""
    lam = np.linspace(0.0, 2.0 * math.pi, 720, endpoint=False)
    typed = typed_ring_feature({'kind': 'edge', 'side': 'in', 'tau': 1.0, 'orbit': orbit})
    return compute_orbit_radii(
        lam, ring_orbit(typed.orbit, km_per_pixel=1.0), epoch=epoch, time=time
    )


def test_the_catalogs_bands_nest_one_deep_with_windows_apart() -> None:
    """Over the catalog's epochs, each ringlet inside a band lies inside its edges at every
    longitude, no band lies inside such a ringlet, and the windows of the top-level bands
    do not overlap."""
    for time in (1.6e8, 3.0e8, 4.2e8, 5.4e8):
        catalog = catalog_ring_features(
            'SATURN', time=time, ringlet_tau=1.0, gap_tau=1.0, edge_tau=1.0, navigable=False,
            radii_km=(74000.0, 137000.0), config=DEFAULT_CONFIG,
        )  # fmt: skip
        bands = _catalog_bands(catalog.features)
        assert all(not child.children for band in bands for child in band.children)
        assert all(earlier.window[1] < later.window[0] for earlier, later in pairwise(bands))
        for band in bands:
            # Each edge lies outside the one before it, from the band's inner edge through
            # each child to the band's outer edge.  A child's own two edges are left out:
            # the catalog's narrow Strange ringlet has edges that cross.
            edges = [band.feature['orbit']]
            for child in band.children:
                edges += [child.feature['orbit'], child.feature['outer_orbit']]
            edges.append(band.feature['outer_orbit'])
            radii = [_drawn_radii(edge, epoch=catalog.ring_epoch, time=time) for edge in edges]
            assert all(np.all(radii[i] < radii[i + 1]) for i in range(0, len(radii), 2))


def test_every_radius_is_drawn_by_at_most_one_feature() -> None:
    """Across the main rings, at four longitudes, no two features overlap, a region's two
    envelopes counting as one."""
    rings = _full_view()
    radii = np.arange(74001.0, 136770.0, 7.3)
    for lam in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
        counts = _composed(rings.features, radii, lam=lam, epoch=rings.ring_epoch, time=_TIME)[2]
        assert int(counts.max()) == 1


def test_the_drawn_depth_and_albedo_outside_every_window_are_the_tables() -> None:
    """Outside the bands' windows, the drawn rings are the table times the region's factor."""
    rings = _full_view()
    profile = load_saturn_tau()
    for region, (low, high) in SATURN_RING_REGIONS.items():
        radii = np.array(
            [r for r in np.linspace(low + 3.0, high - 3.0, 40) if not _in_window(rings, r)]
        )
        tau, albedo, _count = _composed(
            rings.features, radii, lam=1.0, epoch=rings.ring_epoch, time=_TIME
        )
        table_tau = np.interp(radii, profile.radius_km, profile.tau)
        assert tau == pytest.approx(table_tau, abs=2e-5)
        thick = table_tau > 0.05
        table_albedo = _FACTORS[region] * np.interp(radii, profile.radius_km, profile.albedo)
        # The two envelopes' levels are drawn linearly between the table's samples, so
        # their weighted albedo follows the table's to a few percent between samples.
        assert albedo[thick] == pytest.approx(table_albedo[thick], rel=0.05)


def test_an_eccentric_edge_bounds_its_side_ringlet_and_the_interior_at_every_longitude() -> None:
    """The Dawes gap's eccentric inner edge ends its inner side ringlet and starts its
    interior on the catalog's orbit, and the window's circle lies inside the edge's reach."""
    rings = _full_view()
    side = _named(rings, 'DAWES_GAP-INNER')
    interior = _named(rings, 'DAWES_GAP')
    edge = _catalog_band('DAWES_GAP')['orbit']
    assert side['outer_orbit'] == edge
    assert interior['orbit'] == edge
    drawn = _drawn_radii(interior['orbit'], epoch=rings.ring_epoch, time=_TIME)
    assert float(np.ptp(drawn)) > 10.0
    assert side['orbit']['a_km'] < float(drawn.min())


def test_a_ringlet_in_a_gap_is_drawn_between_its_own_edges() -> None:
    """The Maxwell ringlet runs between its catalog orbits, and the gap's interior runs from
    the gap's inner edge to the ringlet and from the ringlet to the gap's outer edge."""
    rings = _full_view()
    ringlet = _named(rings, 'MAXWELL_RINGLET')
    first, second = _named(rings, 'MAXWELL_GAP-1'), _named(rings, 'MAXWELL_GAP-2')
    catalog_ringlet = _catalog_band('MAXWELL_RINGLET')
    catalog_gap = _catalog_band('MAXWELL_GAP')
    assert ringlet['orbit'] == catalog_ringlet['orbit']
    assert ringlet['outer_orbit'] == catalog_ringlet['outer_orbit']
    assert first['orbit'] == catalog_gap['orbit']
    assert first['outer_orbit'] == catalog_ringlet['orbit']
    assert second['orbit'] == catalog_ringlet['outer_orbit']
    assert second['outer_orbit'] == catalog_gap['outer_orbit']
    assert ringlet['tau'] > 10.0 * first['tau']


@pytest.mark.parametrize('name', ['DAWES_GAP', 'BOND_GAP-1'])
def test_a_sparse_gap_interior_takes_the_tables_lowest_sample_between_its_edges(
    name: str,
) -> None:
    """The reach of the Dawes gap's edges and the margins leave its interior without a
    table sample, and the Bond ringlet's window covers all 4 samples of the Bond gap's
    interior.  Each interior takes the optical depth and albedo of the table's lowest
    sample between the gap's edges."""
    rings = _full_view(factors=_EVERY_REGION)
    gap = _catalog_band(name.removesuffix('-1'))
    profile = load_saturn_tau()
    between = np.flatnonzero(
        (profile.radius_km >= gap['orbit']['a_km'])
        & (profile.radius_km <= gap['outer_orbit']['a_km'])
    )
    lowest = int(between[np.argmin(profile.tau[between])])
    interior = _named(rings, name)
    assert interior['tau'] == pytest.approx(float(profile.tau[lowest]))
    assert interior['albedo'] == pytest.approx(float(profile.albedo[lowest]))


def test_a_gap_between_two_table_samples_takes_the_table_at_its_thinner_edge() -> None:
    """A gap from 80,001 to 80,003 km lies between two samples of a table sampled every
    4 km, and it takes the table interpolated at its inner edge, where the optical depth is
    lower."""
    profile = TauProfile(
        radius_km=np.array([80000.0, 80004.0, 80008.0]),
        tau=np.array([0.2, 0.6, 0.6]),
        albedo=np.array([0.3, 0.5, 0.5]),
    )
    gap = _Band(
        feature={'kind': 'gap'}, inner=80001.0, outer=80003.0, reach_inner=0.0, reach_outer=0.0
    )
    level, albedo = _level_and_albedo(profile, gap, 0.0)
    assert level == pytest.approx(0.3)
    assert albedo == pytest.approx(0.35)


def test_the_b_ring_up_to_its_edge_at_the_huygens_gap_is_drawn_at_the_b_factor() -> None:
    """The Huygens gap's inner side ringlet ends on the B ring's outer edge and takes the B
    ring's factor where the edge swings into the Cassini Division's radii."""
    rings = _full_view()
    side = _named(rings, 'HUYGENS_GAP-INNER')
    assert side['outer_orbit'] == _catalog_band('HUYGENS_GAP')['orbit']
    lam = np.linspace(0.0, 2.0 * math.pi, 720, endpoint=False)
    drawn = _drawn_radii(side['outer_orbit'], epoch=rings.ring_epoch, time=_TIME)
    farthest = float(lam[int(np.argmax(drawn))])
    radius = float(drawn.max()) - 1.0
    assert radius > SATURN_RING_REGIONS['B'][1]
    profile = load_saturn_tau()
    circle = side['orbit']['a_km']
    _tau, albedo, _count = _composed(
        rings.features, np.array([radius]), lam=farthest, epoch=rings.ring_epoch, time=_TIME
    )
    assert float(albedo[0]) == pytest.approx(
        _FACTORS['B'] * float(np.interp(circle, profile.radius_km, profile.albedo))
    )


def test_the_side_ringlets_are_listed_with_their_regions() -> None:
    """Each side ringlet drawn is listed with the region whose factor it takes, and the
    Huygens gap's inner side ringlet takes the B ring's, out to the gap's inner edge."""
    rings = _full_view()
    drawn = [f for f in rings.features if f['name'].endswith(('-INNER', '-OUTER'))]
    huygens = next(
        side
        for side in rings.sides
        if side.entry['outer_orbit'] == _catalog_band('HUYGENS_GAP')['orbit']
    )
    assert len(rings.sides) == len(drawn)
    assert huygens.region == 'B'


def test_a_view_at_a_hundredth_of_a_degree_from_a_million_km_keeps_every_envelope() -> None:
    """At a 0.01 degree opening from 1e6 km, the Strange ringlet's height shows up to
    47,655 km from its radius, and each region's envelopes are drawn at its middle."""
    rings = _full_view(factors=_EVERY_REGION)
    shift = RingProjection(0.01, 0.0, distance=1.0e6).height_shift()
    profile = load_saturn_tau()
    middles = np.array([0.5 * (low + high) for low, high in SATURN_RING_REGIONS.values()])
    assert not any(_in_window(rings, middle) for middle in middles)
    tau, _albedo, _count = _composed(
        rings.features, middles, lam=0.5 * math.pi, epoch=rings.ring_epoch, time=_TIME,
        height_shift=shift,
    )  # fmt: skip
    # The scene stores an envelope's levels to six significant digits.
    assert np.all(tau >= np.interp(middles, profile.radius_km, profile.tau) * (1.0 - 1e-5))


def test_the_encke_gap_is_drawn_on_the_catalogs_orbits_in_km() -> None:
    """The Encke gap's interior takes the catalog's inner and outer orbits and the A ring's
    factor."""
    rings = ring_features_for_view(
        time=_TIME, radii_km=(133300.0, 133900.0), factors=_FACTORS, config=DEFAULT_CONFIG
    )
    gap = _named(rings, 'ENCKE_GAP')
    assert gap['kind'] == 'ringlet'
    assert gap['orbit']['a_km'] == pytest.approx(133423.23793)
    assert gap['outer_orbit']['a_km'] == pytest.approx(133744.83759)
    assert _named(rings, 'ENCKE_GAP-INNER')['outer_orbit'] == gap['orbit']


def _envelopes(rings: Any) -> list[dict[str, Any]]:
    """The envelope features of a ring view."""
    return [feature for feature in rings.features if feature['kind'] == 'envelope']


def test_a_region_envelope_follows_the_table_between_the_views_radii() -> None:
    """The envelope's table is cut to the view's radii, widened, and starts at offset
    zero."""
    rings = ring_features_for_view(
        time=_TIME, radii_km=(133300.0, 133900.0), factors=_FACTORS, config=DEFAULT_CONFIG
    )
    envelope = _envelopes(rings)[0]
    offsets = [point['offset_km'] for point in envelope['profile']]
    assert envelope['name'] == 'SHEET-A'
    assert offsets[0] == 0.0
    assert offsets[-1] == pytest.approx(133900.0 + 0.25 * 600.0 + 200.0 - envelope['orbit']['a_km'])
    assert max(point['level'] for point in envelope['profile']) == pytest.approx(envelope['tau'])


def test_a_region_is_two_envelopes_that_carry_the_tables_depth_and_albedo() -> None:
    """The two envelopes' depths add to the table's, and their weighted albedo is the
    table's."""
    rings = ring_features_for_view(
        time=_TIME, radii_km=(125000.0, 130000.0), factors={'A': 0.8}, config=DEFAULT_CONFIG
    )
    high, low = _envelopes(rings)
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


def test_the_catalogs_one_sided_edges_in_a_drawn_region_are_named() -> None:
    """A one-sided catalog edge is drawn by the table alone, and a note lists it."""
    rings = ring_features_for_view(
        time=_TIME, radii_km=(84000.0, 86500.0), factors=_FACTORS, config=DEFAULT_CONFIG
    )
    assert any('FEATURE_31_IER' in note for note in rings.notes)


def test_every_feature_the_builder_writes_validates_in_a_scene() -> None:
    """The features written for windows in the C ring, the Cassini Division, and the outer
    A ring are valid in a scene."""
    for window in ((84000.0, 86500.0), (117500.0, 118300.0), (136300.0, 136800.0)):
        rings = ring_features_for_view(
            time=_TIME, radii_km=window, factors=_FACTORS, config=DEFAULT_CONFIG
        )
        assert rings.features
        validate_sim_params(_planet_and_rings(rings.features), source='ring_features')


def test_the_catalogs_one_sided_edges_are_not_features_of_the_scene() -> None:
    """No feature of the scene is a one-sided edge: the A ring's edge is where its
    envelopes start."""
    rings = ring_features_for_view(
        time=_TIME, radii_km=(121900.0, 122200.0), factors=_FACTORS, config=DEFAULT_CONFIG
    )
    assert all(feature['kind'] != 'edge' for feature in rings.features)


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


def test_an_undrawn_region_in_view_is_named_with_its_reason() -> None:
    """A region in view and left out of the twin is listed with its reason."""
    radii = np.array([100000.0, 125000.0])
    lines = undrawn_rings(radii, undrawn={'A': 'Saturn lies behind the camera'})
    assert lines == ['ring region A (122,050 to 136,770 km): Saturn lies behind the camera']


@pytest.mark.parametrize('radius_km', [70000.0, 139000.0], ids=['D ring', 'F ring'])
def test_radii_outside_the_main_rings_give_one_line(radius_km: float) -> None:
    """A radius in view between the D ring's inner edge and the F ring's limit, outside
    the main rings, lists those radii."""
    assert undrawn_rings(np.array([radius_km, 300000.0]), undrawn={}) == [
        'the radii outside the main rings (66,900 to 74,000 km and 136,770 to 140,612 km), '
        'which hold the D and F rings'
    ]


def test_a_view_of_no_undrawn_ring_names_nothing() -> None:
    """A view of drawn regions and of radii past the F ring gives an empty list."""
    assert undrawn_rings(np.array([100000.0, 500000.0]), undrawn={}) == []
