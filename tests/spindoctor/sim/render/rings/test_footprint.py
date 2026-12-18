"""How ring pixels are sorted for integration, and that batching does not change any value.

Also the footprint bounds of a feature, the face-on annulus mix, the per-pixel slant path of a
perspective view, and the ribbon of an edge-on ringlet.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import (
    render_ring_mapping,
    ring_system_block,
    typed_moonlet,
    typed_ring_feature,
    typed_ring_system,
)

from spindoctor.schema import parse
from spindoctor.sim.render.rings import footprint as footprint_module
from spindoctor.sim.render.rings import placement as placement_module
from spindoctor.sim.render.rings import render as render_module
from spindoctor.sim.render.rings import ribbon as ribbon_module
from spindoctor.sim.render.rings.curved import AREA_SAMPLES, CurvedPixels, find_curved_pixels
from spindoctor.sim.render.rings.footprint import (
    CURVED_CELLS,
    PlacedFeature,
    RingGrid,
    SlopeMap,
    split_sloped_pixels,
)
from spindoctor.sim.render.rings.photometry import (
    ring_reflection_factor,
)
from spindoctor.sim.render.rings.placement import exact_radius_of
from spindoctor.sim.render.rings.render import RingSystemMaps
from spindoctor.sim.render.rings.system import render_ring_system
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.idealized_ring_orbit import RingFeatureOrbit
from spindoctor.sim.scene.truth_ring import (
    DEFAULT_RING_ALBEDO,
    DEFAULT_RING_PHASE_POWER_INDEX,
    RingSystem,
)
from spindoctor.sim.shared.lighting import (
    power_law_phase,
)
from spindoctor.sim.shared.ring import (
    RingInclinationMode,
    RingOrbit,
    compute_orbit_radii,
    orbit_radial_bounds,
    ring_orbit,
)
from spindoctor.sim.shared.ring_layout import band_outer_orbit, ring_feature_layout
from spindoctor.sim.shared.ring_projection import (
    RingProjection,
    ring_plane_from_sky,
    ring_radial_scale,
    ring_view_cosine,
)
from spindoctor.support.types import NDArrayFloatType


def _ring_orbit(mapping: Mapping[str, Any]) -> RingOrbit:
    """The orbit that a feature's ``orbit`` mapping gives, as the renderer reads it."""
    return ring_orbit(parse(RingFeatureOrbit, mapping, source='test'), km_per_pixel=1.0)


# The render grid of the footprint tests, which measure lengths in detector pixels.
_GRID = RenderGrid((1, 1))

# The perspective view of 1e5 px puts the lines of sight within 5e-4 degrees of parallel across
# the 96 px frame. The band's summed brightness and opacity then equal the orthographic band's
# to 1e-2 in a column, where the measured difference is about 1e-3.
_LONG_RANGE = 1.0e5
# A perspective view at B = 30 degrees from 300 px, the ring center on the optical axis
# at the center of a 96 px frame.  Across the frame the lines of sight meet the ring
# plane at cosines from 0.35 to 0.63, where one value, 0.5, would put the transmission
# of a tau = 1 ringlet up to 0.037 off.
_SLANT_B = 30.0
_SLANT_DISTANCE = 300.0
_SLANT_SHAPE = (96, 96)
# A ramp whose optical depth rises from 0 at radius 10 to 2 at radius 40, where it
# steps back to 0.
_SLANT_RAMP: dict[str, Any] = {
    'kind': 'ramp',
    'tau': 2.0,
    'width_px': 30.0,
    'side': 'out',
    'orbit': {'a_px': 10.0, 'ae_px': 0.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 0.0},
}
_PERSPECTIVE_ORBIT = {'a_px': 0.5, 'ae_px': 0.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 0.0}


def _orbit(a_px: float) -> dict[str, float]:
    """A circular orbit of radius ``a_px``."""
    return {'a_px': a_px, 'ae_px': 0.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 0.0}


def test_propeller_lobe_inside_a_footprint_curves_the_pixel() -> None:
    """A pixel whose footprint crosses a narrow propeller lobe goes to the cell path.

    The propeller sits at radius 100 px with lobes 0.01 px wide, which reach 0.41 px.
    A pixel centered at 100.45 px is beyond that reach, but its footprint, 100.45 px
    plus or minus 0.5, covers the lobe at 100.01 px.
    """
    slopes = SlopeMap.empty((1, 1))
    slopes.mask[0, 0] = True
    grid = RingGrid(r=np.array([[100.45]]), lam=np.array([[0.0]]), radial_scale=np.array([[1.0]]))
    moonlet = typed_moonlet(
        {
            'a_px': 100.0,
            'lam_deg': 0.0,
            'amplitude': 0.0,
            'propeller': {'length_deg': 10.0, 'width_px': 0.01, 'contrast': -0.5},
        }
    )
    split = split_sloped_pixels(
        slopes,
        np.zeros(0, dtype=np.int64),
        [],
        [moonlet],
        grid=grid,
        unclipped_tau=np.zeros((1, 1)),
        render_grid=_GRID,
        curved=CurvedPixels.empty(),
    )
    assert split.curved_pixels.tolist() == [0]


def _busy_system() -> RingSystem:
    """Narrow ringlets, a ramp, and a propeller over the ramp, inclined and rotated."""
    features: list[dict[str, Any]] = [
        {'kind': 'ringlet', 'tau': 1.0, 'width_px': 0.7, 'orbit': _orbit(12.0 + 2.5 * i)}
        for i in range(6)
    ]
    features.append(
        {'kind': 'ramp', 'tau': 2.0, 'width_px': 5.0, 'side': 'out', 'orbit': _orbit(30.0)}
    )
    system = ring_system_block(32.0, 32.0, features, opening_deg_obs=40.0, node_deg=25.0)
    system['moonlets'] = [
        {
            'a_px': 33.0,
            'lam_deg': 20.0,
            'radius_px': 0.5,
            'amplitude': 0.0,
            'propeller': {'length_deg': 20.0, 'width_px': 1.0, 'contrast': 2.0},
        }
    ]
    return typed_ring_system(system)


def test_cell_batches_change_no_pixel(monkeypatch: pytest.MonkeyPatch) -> None:
    """Integrating the cut and curved pixels one pixel's cells at a time is bit-identical."""
    system = _busy_system()
    view = RingProjection(40.0, 25.0)
    whole = render_ring_system(
        (64, 64), system, center_v=32.0, center_u=32.0, projection=view, grid=RenderGrid((64, 64))
    )
    monkeypatch.setattr(footprint_module, '_CELL_BATCH', 1)
    batched = render_ring_system(
        (64, 64), system, center_v=32.0, center_u=32.0, projection=view, grid=RenderGrid((64, 64))
    )
    np.testing.assert_array_equal(batched.intensity, whole.intensity)
    np.testing.assert_array_equal(batched.transmission, whole.transmission)
    np.testing.assert_array_equal(batched.mask, whole.mask)


def _wave_cells(wavelength_px: float, tau: float) -> int:
    """The cells per segment a wave of this wavelength and tau gets over one sloped pixel."""
    feature = typed_ring_feature(
        {
            'kind': 'wave',
            'tau': tau,
            'wavelength_px': wavelength_px,
            'density_wave_damping_px': 1000.0,
            'orbit': _orbit(10.0),
        }
    )
    orbit = _ring_orbit(_orbit(10.0))
    layout = ring_feature_layout(feature, scale=1.0, km_per_pixel=1.0)
    outer = band_outer_orbit(feature, orbit, layout, km_per_pixel=1.0, prepare=lambda o: o)
    placed = [
        PlacedFeature(
            feature=feature, layout=layout, orbit=orbit, outer_orbit=outer, lo=0.0, hi=1.0e6
        )
    ]
    slopes = SlopeMap.empty((1, 1))
    slopes.mask[0, 0] = True
    grid = RingGrid(r=np.array([[50.0]]), lam=np.array([[0.0]]), radial_scale=np.array([[1.0]]))
    split = split_sloped_pixels(
        slopes,
        np.zeros(0, dtype=np.int64),
        placed,
        [],
        grid=grid,
        unclipped_tau=np.zeros((1, 1)),
        render_grid=_GRID,
        curved=CurvedPixels.empty(),
    )
    return int(split.curved_cells[0])


def test_a_wave_that_bends_little_takes_one_cell() -> None:
    """A long, faint wave is within tolerance as a line across the pixel."""
    assert _wave_cells(400.0, 0.001) == 1


def test_a_wave_that_bends_sharply_takes_the_most_cells() -> None:
    """A wave a few pixels long needs every cell the curved path has."""
    assert _wave_cells(4.0, 1.0) == CURVED_CELLS


def test_a_wave_between_those_takes_some_cells() -> None:
    """A wave of moderate bend takes more than one cell and fewer than the most."""
    assert 1 < _wave_cells(30.0, 0.5) < CURVED_CELLS


def test_a_footprint_holding_a_wave_launch_takes_the_most_cells() -> None:
    """A faint, long wave still takes every cell where its launch falls in the pixel."""
    feature = typed_ring_feature(
        {
            'kind': 'wave',
            'tau': 1.0,
            'wavelength_px': 1000.0,
            'density_wave_damping_px': 10000.0,
            'orbit': _orbit(10.0),
        }
    )
    orbit = _ring_orbit(_orbit(10.0))
    layout = ring_feature_layout(feature, scale=1.0, km_per_pixel=1.0)
    outer = band_outer_orbit(feature, orbit, layout, km_per_pixel=1.0, prepare=lambda o: o)
    placed = [
        PlacedFeature(
            feature=feature, layout=layout, orbit=orbit, outer_orbit=outer, lo=0.0, hi=1.0e9
        )
    ]
    slopes = SlopeMap.empty((1, 2))
    slopes.mask[0, :] = True
    grid = RingGrid(
        r=np.array([[9.7, 5.0]]), lam=np.array([[0.0, 0.0]]), radial_scale=np.ones((1, 2))
    )
    split = split_sloped_pixels(
        slopes,
        np.zeros(0, dtype=np.int64),
        placed,
        [],
        grid=grid,
        unclipped_tau=np.zeros((1, 2)),
        render_grid=_GRID,
        curved=CurvedPixels.empty(),
    )
    assert split.curved_cells[0] == CURVED_CELLS
    assert split.curved_cells[1] == 1


def _disc_pixel(center_u: float, center_v: float) -> CurvedPixels:
    """A one-pixel set whose radius is the distance from a point inside the square.

    The squared radius is ``|p - c|**2``, so ``r0 = |c|**2``, ``a = -c``, and ``H = 2 I``;
    the pixel center sits at radius ``|c|``, and one footprint is one radius unit.
    """
    r0 = center_u**2 + center_v**2
    return CurvedPixels(
        pixels=np.array([7]),
        radius=np.array([math.sqrt(r0)]),
        scale=np.array([1.0]),
        model=np.array([[r0, -center_u, -center_v, 2.0, 0.0, 2.0]]),
        span_lo=np.zeros(1),
        span_hi=np.zeros(1),
    )


def test_area_below_a_radius_inside_the_square_is_the_disc_area() -> None:
    """Where the disc of the radius lies wholly inside the square, the area is pi r**2."""
    disc = _disc_pixel(0.1, -0.05)
    radius = 0.3
    offset = np.array([radius - math.hypot(0.1, 0.05)])
    area = float(disc.area_below(np.array([7]), offset)[0])
    assert area == pytest.approx(math.pi * radius**2, abs=1.5 * AREA_SAMPLES**-1.5)


def test_area_below_a_radius_past_the_square_is_the_whole_square() -> None:
    """A radius beyond the square's farthest corner has the whole square inside it."""
    disc = _disc_pixel(0.1, -0.05)
    area = float(disc.area_below(np.array([7]), np.array([2.0]))[0])
    assert area == pytest.approx(1.0, abs=1e-12)


def test_area_below_a_radius_short_of_the_square_is_empty() -> None:
    """A radius below the square's smallest has none of the square inside it."""
    disc = _disc_pixel(0.7, 0.0)
    area = float(disc.area_below(np.array([7]), np.array([-0.5]))[0])
    assert area == 0.0


def _straight_grid() -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """The radii and radial scales of a 5 by 5 face-on grid centered on pixel (2, 2)."""
    coords = np.arange(5, dtype=np.float64) - 2.0
    dv, du = np.meshgrid(coords, coords, indexing='ij')
    return np.hypot(dv, du), np.ones((5, 5))


def test_a_pixel_far_from_a_ring_center_is_straight() -> None:
    """A pixel that the radius crosses nearly in a line keeps its straight footprint."""
    dv, du = np.meshgrid(np.arange(5.0), np.arange(5.0), indexing='ij')
    radius, scale = np.hypot(1.0e4 + du, dv), np.ones((5, 5))
    curved = find_curved_pixels(radius, scale, np.array([12]), np.array([np.inf]))
    assert curved.pixels.size == 0


def test_a_pixel_beside_a_ring_center_is_curved_and_spans_its_square() -> None:
    """A pixel next to the center, where the radius is a cone, takes its square's radii."""
    radius, scale = _straight_grid()
    curved = find_curved_pixels(radius, scale, np.array([13]), np.array([np.inf]))
    assert curved.pixels.tolist() == [13]
    assert curved.span_lo[0] == pytest.approx(0.5 - 1.0, abs=1e-12)
    assert curved.span_hi[0] == pytest.approx(math.hypot(1.5, 0.5) - 1.0, abs=1e-12)


def test_area_below_a_negative_radius_is_empty() -> None:
    """A query radius below zero has no point of the square inside it, however it squares."""
    radius, scale = _straight_grid()
    curved = find_curved_pixels(radius, scale, np.array([13]), np.array([np.inf]))
    area = float(curved.area_below(np.array([13]), np.array([-3.0]))[0])
    assert area == 0.0


def test_a_pixel_centered_on_the_ring_center_is_curved_and_spans_its_corner() -> None:
    """A pixel at radius zero takes its square's radii, from the center to the corner."""
    radius, scale = _straight_grid()
    curved = find_curved_pixels(radius, scale, np.array([12]), np.array([np.inf]))
    assert curved.pixels.tolist() == [12]
    assert curved.span_lo[0] == pytest.approx(0.0, abs=1e-12)
    assert curved.span_hi[0] == pytest.approx(math.sqrt(0.5), abs=1e-12)


def test_a_narrow_feature_makes_a_slightly_curved_pixel_curved() -> None:
    """The same slight curvature is curved against a narrow feature and straight otherwise."""
    dv, du = np.meshgrid(np.arange(5.0), np.arange(5.0), indexing='ij')
    radius, scale = np.hypot(20.0 + du, dv), np.ones((5, 5))
    wide = find_curved_pixels(radius, scale, np.array([12]), np.array([10.0]))
    narrow = find_curved_pixels(radius, scale, np.array([12]), np.array([0.1]))
    assert wide.pixels.size == 0
    assert narrow.pixels.tolist() == [12]


@pytest.mark.parametrize(
    ('start', 'end', 'expected'),
    [(-0.75, 0.25, 0.125), (0.25, -0.75, 0.125), (0.2, 0.6, 0.4), (-1.0, -0.5, 0.0)],
    ids=['rising-ramp', 'falling-ramp', 'covered-cell', 'empty-cell'],
)
def test_the_multiple_scattering_depth_is_the_mean_of_the_covered_part(
    start: float, end: float, expected: float
) -> None:
    """A ramp that only partly covers a cell reads the term at the covered part's mean depth."""
    mean = footprint_module._covered_mean_tau(np.array([start]), np.array([end]))
    assert float(mean[0]) == pytest.approx(expected)


@pytest.mark.parametrize('distance', [None, 120.0], ids=['orthographic', 'perspective'])
def test_feature_annulus_bounding_matches_full_grid_evaluation(
    monkeypatch: pytest.MonkeyPatch, distance: float | None
) -> None:
    """Per-feature radial bounding is exact: bit-identical to full-grid math.

    An inclined, node-rotated, off-center perturbed ringlet whose bounding
    box covers only part of the frame renders the same maps, bit for bit, as
    evaluating every feature over the whole grid -- outside the bounded
    annulus the contribution is exactly zero.  The perspective view, 120 px
    from the ring center, is bounded through the same minima of the radius grid.
    A second, circular ringlet has edges at its exact radial bounds, so pixels
    just outside its band are reached only through the pixel-footprint margin;
    with that margin at zero, their edge coverage is lost.
    """
    shape = (96, 96)
    b_obs = 35.0
    node = 25.0
    center_v, center_u = 40.0, 58.0
    feature = _ringlet(22.0, 6.0, 1.3)
    feature['orbit'] = {
        'a_px': 22.0,
        'ae_px': 1.5,
        'long_peri_deg': 40.0,
        'rate_peri_deg_per_day': 0.0,
        'modes': [{'m': 3, 'amp_px': 0.8, 'peri_deg': 10.0}],
        'edge_wave': {
            'amp_px': 0.6,
            'wavelength_px': 9.0,
            'edge_wave_damping_deg': 30.0,
            'lam0_deg': 45.0,
        },
    }
    system = _system([feature, _ringlet(34.0, 4.0, 0.9)], b_obs=b_obs, node=node)
    system['geometry']['center_v'] = center_v
    system['geometry']['center_u'] = center_u
    view = RingProjection(
        b_obs, node, distance=distance, axis_dv=center_v - 48.0, axis_du=center_u - 48.0
    )
    maps = render_ring_mapping(
        shape, system, center_v=center_v, center_u=center_u, projection=view, grid=RenderGrid(shape)
    )

    monkeypatch.setattr(
        placement_module, 'feature_radial_bounds', lambda *_a, **_k: (0.0, math.inf)
    )
    monkeypatch.setattr(
        placement_module.RadialReach,
        'box',
        lambda _reach, _r_outer: (slice(0, shape[0]), slice(0, shape[1])),
    )
    unbounded = render_ring_mapping(
        shape,
        system,
        center_v=center_v,
        center_u=center_u,
        projection=view,
        grid=RenderGrid(shape),
    )
    np.testing.assert_array_equal(maps.transmission, unbounded.transmission)
    np.testing.assert_array_equal(maps.intensity, unbounded.intensity)


def test_feature_entirely_off_grid_contributes_nothing() -> None:
    """A feature whose projected annulus misses the frame does not render any tau."""
    system = _system([_ringlet(5000.0, 10.0, 2.0)])
    maps = render_ring_mapping(
        (96, 96), system, center_v=48.0, center_u=48.0, node_deg=0.0, grid=RenderGrid((96, 96))
    )
    np.testing.assert_array_equal(maps.transmission, np.ones((96, 96)))
    assert not maps.mask.any()


def test_an_outward_edge_stops_at_the_perspective_horizon() -> None:
    """Above the horizon of a perspective view, an outward edge leaves the frame empty.

    Seen at B = 30 degrees from 60 px, the ring plane's horizon lies 34.6 px above
    the ring center, so the top ten rows of the frame see past the plane.  The edge's
    sheet reaches outward without end, and it covers every row below the horizon.
    """
    shape = (96, 96)
    edge = {'kind': 'edge', 'tau': 1.0, 'side': 'out', 'orbit': _ringlet(20.0, 1.0, 1.0)['orbit']}
    maps = render_ring_mapping(
        shape,
        _system([edge]),
        center_v=48.0,
        center_u=48.0,
        projection=RingProjection(30.0, 0.0, distance=60.0),
        grid=RenderGrid(shape),
    )
    assert maps.mask[20:].any()
    np.testing.assert_array_equal(maps.intensity[:10], 0.0)
    np.testing.assert_array_equal(maps.transmission[:10], 1.0)
    assert not maps.mask[:10].any()


def test_radial_bounds_take_in_a_perspective_height_shift() -> None:
    """The radial bounds hold an edge raised by an inclination mode in perspective.

    Seen face-on from 1000 px, a circular edge at 100 px with a 30 px inclination
    mode reaches 103 px where the mode is highest: the shift grows with the radius.
    """
    p, q = RingProjection(90.0, 0.0, distance=1000.0).height_shift()
    orbit = RingOrbit(
        a=100.0,
        ae=0.0,
        long_peri=0.0,
        rate_peri=0.0,
        inclination_modes=(RingInclinationMode(m=1, amp=30.0, node=0.0),),
        height_to_radius=p,
        height_per_radius=q,
    )
    radii = compute_orbit_radii(np.linspace(0.0, 2.0 * math.pi, 3601), orbit, epoch=0.0, time=0.0)
    lo, hi = orbit_radial_bounds(orbit)
    assert float(np.max(radii)) <= hi
    assert lo <= float(np.min(radii))


def _face_on_annulus_coverage(a_inner: float, a_outer: float) -> NDArrayFloatType:
    """The one-pixel band coverage of a face-on annulus centered at (48, 48)."""
    coords = np.arange(96, dtype=np.float64) + 0.5
    v_grid, u_grid = np.meshgrid(coords, coords, indexing='ij')
    distances = np.hypot(v_grid - 48.0, u_grid - 48.0)
    inner_shade = np.clip(0.5 + (distances - a_inner), 0.0, 1.0)
    outer_shade = np.clip(0.5 + (a_outer - distances), 0.0, 1.0)
    return cast(NDArrayFloatType, np.minimum(inner_shade, outer_shade))


def test_face_on_transmission_mixes_by_annulus_coverage() -> None:
    """|B| = 90 regression identity: the transmission mixes by coverage.

    A circular ringlet rendered face-on reproduces the sky-plane annulus: the
    ring-plane radius equals the pixel-center distance from the projected center.
    A pixel with coverage ``c`` of the one-pixel band coverage
    ``min(clip(0.5 + (d - a_in), 0, 1), clip(0.5 + (a_out - d), 0, 1))`` passes
    ``c * exp(-tau) + (1 - c)`` of the light behind it, pixel for pixel.
    """
    tau, a_inner, a_outer = 1.7, 20.0, 28.0
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(a_inner, a_outer - a_inner, tau)], b_obs=90.0),
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    coverage = _face_on_annulus_coverage(a_inner, a_outer)
    expected = coverage * math.exp(-tau) + (1.0 - coverage)
    np.testing.assert_allclose(maps.transmission, expected, atol=1e-12)


@pytest.mark.usefixtures('single_scattering')
def test_face_on_emission_mixes_by_annulus_coverage() -> None:
    """A face-on pixel with band coverage ``c`` emits ``c`` of the full-tau emission."""
    tau, a_inner, a_outer = 1.7, 20.0, 28.0
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(a_inner, a_outer - a_inner, tau)], b_obs=90.0),
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    full = (
        DEFAULT_RING_ALBEDO
        / 4.0
        * power_law_phase(DEFAULT_RING_PHASE_POWER_INDEX, 0.0)
        * float(ring_reflection_factor(_tau_array(tau), 1.0, 1.0, lit=True)[0])
    )
    coverage = _face_on_annulus_coverage(a_inner, a_outer)
    np.testing.assert_allclose(maps.intensity, coverage * full, atol=1e-12)


def test_inclined_system_foreshortens_the_minor_axis() -> None:
    """At B = 30, node = 0 the projected band compresses by sin(B) along v."""
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(24.0, 2.0, 1.0)], b_obs=30.0),
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    vs, us = np.where(maps.mask)
    half_v = float(np.max(np.abs(vs + 0.5 - 48.0)))
    half_u = float(np.max(np.abs(us + 0.5 - 48.0)))
    assert half_u == pytest.approx(26.0, abs=1.0)
    assert half_v == pytest.approx(26.0 * math.sin(math.radians(30.0)), abs=1.0)


def test_a_bounded_ringlet_leaves_the_pixels_near_the_perspective_horizon_clear() -> None:
    """Pixels whose footprint reaches past the ring center stay clear of a small ringlet.

    Seen at B = 30 degrees from 60 px, the pixel 35 rows above the ring center sees the
    plane at a radius near 17000 px, where one image pixel spans over 100000 ring-plane
    px.  Reading that scale as a local slope would put the ringlet's edges inside its
    footprint, 16950 px away from it.
    """
    shape = (96, 97)
    ringlet = _ringlet(22.0, 2.0, 1.0)
    maps = render_ring_mapping(
        shape,
        _system([ringlet]),
        center_v=48.0,
        center_u=48.5,
        projection=RingProjection(30.0, 0.0, distance=60.0),
        grid=RenderGrid(shape),
    )
    np.testing.assert_array_equal(maps.intensity[:20], 0.0)
    np.testing.assert_array_equal(maps.transmission[:20], 1.0)
    assert not maps.mask[:20].any()


@pytest.mark.parametrize('distance', [60.0, 0.1])
def test_a_tiny_ringlet_at_a_face_on_perspective_center_is_drawn(distance: float) -> None:
    """A ringlet narrower than a pixel at the ring center of a face-on view shows.

    The center pixel has a zero radius and a unit scale, so its footprint is short and
    the horizon exclusion leaves it alone.
    """
    shape = (21, 21)
    maps = render_ring_mapping(
        shape,
        _system([_ringlet(0.1, 0.2, 1.0)]),
        center_v=10.5,
        center_u=10.5,
        projection=RingProjection(90.0, 0.0, distance=distance),
        grid=RenderGrid(shape),
    )
    assert float(maps.intensity.max()) > 0.0


@dataclass(frozen=True)
class _SlantView:
    """A perspective view's ring-plane coordinates and viewing cosines, per pixel.

    Parameters:
        r: The ring-plane radius that each pixel center sees.
        scale: The radial scale there.
        mu: The cosine of the angle between each pixel's line of sight and the ring
            plane's normal, from the camera's position written out here.
    """

    r: NDArrayFloatType
    scale: NDArrayFloatType
    mu: NDArrayFloatType


def _slant_view() -> _SlantView:
    """The slant test view, with each pixel's cosine found from the camera's position.

    With the ring center on the optical axis and the line of nodes along ``+u``, the
    camera sits at ``(0, -D cos(B), D sin(B))`` in the ring-plane frame, so a ring-plane
    point ``(x, y, 0)`` sees it at the cosine ``D sin(B) / |(x, y, 0) - camera|``.
    """
    view = RingProjection(_SLANT_B, 0.0, distance=_SLANT_DISTANCE)
    coords = np.arange(96, dtype=np.float64) + 0.5 - 48.0
    dv, du = np.meshgrid(coords, coords, indexing='ij')
    r, _lam, x, y = ring_plane_from_sky(dv, du, projection=view)
    b = math.radians(_SLANT_B)
    height = _SLANT_DISTANCE * math.sin(b)
    reach = np.sqrt(x**2 + (y + _SLANT_DISTANCE * math.cos(b)) ** 2 + height**2)
    return _SlantView(r=r, scale=ring_radial_scale(r, x, y, projection=view), mu=height / reach)


def _render_slant(feature: dict[str, Any]) -> RingSystemMaps:
    """Render one feature in the slant test view, lit from B_sun = 30 degrees."""
    return render_ring_mapping(
        _SLANT_SHAPE,
        _system([feature], b_obs=_SLANT_B),
        center_v=48.0,
        center_u=48.0,
        projection=RingProjection(_SLANT_B, 0.0, distance=_SLANT_DISTANCE),
        opening_deg_sun=30.0,
        grid=RenderGrid(_SLANT_SHAPE),
    )


def test_a_perspective_ringlet_transmits_along_each_pixels_own_slant_path() -> None:
    """Inside a perspective ringlet each pixel passes ``exp(-tau / mu)`` at its own mu.

    A pixel whose footprint lies wholly inside the band is evaluated at its center.
    """
    view = _slant_view()
    tau = 1.0
    maps = _render_slant(_ringlet(8.0, 36.0, tau))
    inside = (view.r - 8.0 > view.scale) & (44.0 - view.r > view.scale)
    np.testing.assert_allclose(
        maps.transmission[inside], np.exp(-tau / view.mu[inside]), rtol=1e-12, atol=0.0
    )


@pytest.mark.usefixtures('single_scattering')
def test_a_perspective_ringlet_emits_at_each_pixels_own_viewing_cosine() -> None:
    """Inside a perspective ringlet each pixel emits the lit closed form at its own mu."""
    view = _slant_view()
    tau = 1.0
    maps = _render_slant(_ringlet(8.0, 36.0, tau))
    inside = (view.r - 8.0 > view.scale) & (44.0 - view.r > view.scale)
    mu = view.mu[inside]
    mu0 = math.sin(math.radians(30.0))
    ap = DEFAULT_RING_ALBEDO / 4.0 * power_law_phase(DEFAULT_RING_PHASE_POWER_INDEX, 0.0)
    expected = ap * mu0 / (mu0 + mu) * (1.0 - np.exp(-tau * (1.0 / mu0 + 1.0 / mu)))
    np.testing.assert_allclose(maps.intensity[inside], expected, rtol=1e-12, atol=0.0)


def test_a_perspective_edge_pixel_transmits_along_its_own_slant_path() -> None:
    """A pixel that the ringlet's inner edge cuts mixes its own ``exp(-tau / mu)`` by coverage.

    The footprint runs one pixel radially, so the edge at radius 8 leaves the fraction
    ``0.5 - (8 - r) / scale`` of it in the band.  Near the ring center the radius curves
    across some pixels, which are left out.
    """
    view = _slant_view()
    tau = 1.0
    maps = _render_slant(_ringlet(8.0, 36.0, tau))
    offset = (8.0 - view.r) / view.scale
    cut = np.abs(offset) < 0.45
    # A pixel whose radius curves across it takes the distribution of radius over its
    # square instead, so the straight footprint's coverage applies to the others.
    flat = np.flatnonzero(cut)
    curved = find_curved_pixels(view.r, view.scale, flat, np.full(flat.size, 36.0))
    cut.flat[curved.pixels] = False
    coverage = 0.5 - offset[cut]
    expected = coverage * np.exp(-tau / view.mu[cut]) + (1.0 - coverage)
    np.testing.assert_allclose(maps.transmission[cut], expected, rtol=1e-12, atol=0.0)


def test_a_perspective_ramp_transmits_along_each_pixels_own_slant_path() -> None:
    """Across a perspective ramp each pixel passes the footprint mean at its own mu.

    The ramp's optical depth rises from 0 at radius 10 to 2 at radius 40, linearly
    across each footprint; the mean of ``exp(-tau / mu)`` along it is sampled densely.
    Pixels whose radius curves across them are left out.
    """
    view = _slant_view()
    maps = _render_slant(_SLANT_RAMP)
    inside = (view.r - 10.0 > view.scale) & (40.0 - view.r > view.scale)
    # A pixel whose radius curves across it takes the distribution of radius over its
    # square instead, so the straight footprint's mean applies to the others.
    flat = np.flatnonzero(inside)
    curved = find_curved_pixels(view.r, view.scale, flat, np.full(flat.size, 30.0))
    inside.flat[curved.pixels] = False
    steps = (np.arange(2001) + 0.5) / 2001 - 0.5
    radius = view.r[inside][:, np.newaxis] + steps * view.scale[inside][:, np.newaxis]
    tau = 2.0 * (radius - 10.0) / 30.0
    expected = np.mean(np.exp(-tau / view.mu[inside][:, np.newaxis]), axis=1)
    np.testing.assert_allclose(maps.transmission[inside], expected, rtol=1e-6, atol=0.0)


def test_a_perspective_ramp_step_pixel_transmits_along_its_own_slant_path() -> None:
    """A pixel that the ramp's outer step cuts passes its own mean on each side of the step.

    Inside the step the optical depth rises with the ramp; beyond it the footprint
    passes everything.  Each side is sampled densely and weighted by its length.
    """
    view = _slant_view()
    maps = _render_slant(_SLANT_RAMP)
    step = (40.0 - view.r) / view.scale
    cut = np.abs(step) < 0.45
    inner_length = step[cut] + 0.5
    samples = (np.arange(2001) + 0.5) / 2001
    along = -0.5 + samples * inner_length[:, np.newaxis]
    radius = view.r[cut][:, np.newaxis] + along * view.scale[cut][:, np.newaxis]
    tau = 2.0 * (radius - 10.0) / 30.0
    inner = np.mean(np.exp(-tau / view.mu[cut][:, np.newaxis]), axis=1)
    expected = inner_length * inner + (1.0 - inner_length)
    np.testing.assert_allclose(maps.transmission[cut], expected, rtol=1e-6, atol=0.0)


def test_a_perspective_pixel_whose_square_holds_the_ring_center_edge_keeps_the_crossing() -> None:
    """An inward edge at 0.5 px crosses a pixel beside a perspective ring center.

    The view is B = 30 degrees from 3 px, with the ring center on the edge of the pixel
    below the center row.  The neighbor model of the pixel's squared radius has a smallest
    radius of 0.767 px, while the square reaches the ring center, so its span would leave
    the edge out and the pixel would render empty.  The pixel keeps the straight footprint,
    which crosses the edge.  A 300 by 300 average of the pixel's square gives the
    reference (measured: 0.7664 against 0.7408 rendered, and 1.0 before).
    """
    tau = 2.0
    view = RingProjection(30.0, 0.0, distance=3.0)
    edge = {'kind': 'edge', 'tau': tau, 'side': 'in', 'orbit': _PERSPECTIVE_ORBIT}
    center_v, center_u = 2.0, 2.5
    system = ring_system_block(center_v, center_u, [edge], opening_deg_obs=30.0, node_deg=0.0)
    maps = render_ring_mapping(
        (5, 5), system, center_v=center_v, center_u=center_u, projection=view
    )
    samples = (np.arange(300) + 0.5) / 300
    v, u = np.meshgrid(2 + samples, 2 + samples, indexing='ij')
    r, _lam, x, y = ring_plane_from_sky(v - center_v, u - center_u, projection=view)
    covered = np.where(r <= 0.5, tau, 0.0)
    expected = float(np.mean(np.exp(-covered / ring_view_cosine(x, y, projection=view))))
    assert maps.transmission[2, 2] == pytest.approx(expected, abs=0.03)


def test_a_perspective_pixel_whose_model_reaches_past_its_candidates_is_straight() -> None:
    """A pixel whose modeled square holds radii outside its true square stays straight.

    The view is B = 30 degrees at node 60 degrees from 4 px, and the pixel is (2, 2) of a
    5 by 5 grid centered on (1.5, 1.5).  The neighbor model puts the square's smallest
    radius at 1.128 px, where the true smallest is 1.068 px (measured over 200 by 200
    points), so a boundary at 1.18 px lies in the square but beyond the model's span.
    """
    view = RingProjection(30.0, 60.0, distance=4.0)
    center = 1.5
    r, _lam, scale, _xy = render_module._ring_plane_grid(
        (5, 5), center_v=center, center_u=center, projection=view, with_xy=False
    )
    curved = find_curved_pixels(
        r,
        scale,
        np.array([12]),
        np.array([np.inf]),
        exact_radius=exact_radius_of(center, center, view),
    )
    assert 12 not in curved.pixels


def _system(
    features: list[dict[str, Any]],
    *,
    b_obs: float = 30.0,
    node: float = 0.0,
    **extra: Any,
) -> dict[str, Any]:
    """A ring_system mapping centered for a 96x96 frame."""
    return ring_system_block(48.0, 48.0, features, opening_deg_obs=b_obs, node_deg=node, **extra)


def _ringlet(a: float, width: float, tau: float, **extra: Any) -> dict[str, Any]:
    feature: dict[str, Any] = {
        'kind': 'ringlet',
        'tau': tau,
        'width_px': width,
        'orbit': {'a_px': a, 'ae_px': 0.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 0.0},
    }
    feature.update(extra)
    return feature


def _edge_on_maps_in_view(
    thickness_km: float | None, *, b_obs: float, distance: float | None
) -> render_module.RingSystemMaps:
    """The edge-on ringlet of :func:`_edge_on_maps` at an opening angle, in a chosen view.

    A distance of None is the orthographic view.
    """
    extra = {} if thickness_km is None else {'thickness_km': thickness_km}
    return render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 12.0, 1.0)], b_obs=b_obs, **extra),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
        projection=RingProjection(b_obs, 0.0, distance=distance),
    )


@pytest.mark.usefixtures('single_scattering')
def test_a_perspective_ribbon_between_two_probe_rows_still_paints_its_pixels() -> None:
    """A ribbon 0.1 px tall whose center is 0.375 px from a pixel center is crossed by a ray.

    No ray through the pixel center, or one pixel beside it, meets the ribbon.  The ray of the
    pixel's sample grid at 0.375 px does.
    """
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 12.0, 1.0)], b_obs=0.0, thickness_km=0.1, range_km=1.0e6),
        km_per_pixel=1.0,
        opening_deg_sun=30.0,
        center_v=48.125,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
        projection=RingProjection(0.0, 0.0, distance=_LONG_RANGE),
    )
    assert bool(maps.mask.any())


@pytest.mark.usefixtures('single_scattering')
def test_a_perspective_ribbon_centered_on_a_pixel_row_still_paints_its_pixels() -> None:
    """A ribbon 0.1 px tall centered on a pixel row lies 0.125 px from the nearest rays.

    The pixel's rays straddle the ribbon, and the ribbon is drawn.
    """
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 12.0, 1.0)], b_obs=0.0, thickness_km=0.1, range_km=1.0e6),
        km_per_pixel=1.0,
        opening_deg_sun=30.0,
        center_v=48.5,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
        projection=RingProjection(0.0, 0.0, distance=_LONG_RANGE),
    )
    assert bool(maps.mask.any())


def _ribbon_opacity_in_column(thickness_km: float) -> float:
    """The opacity summed over the rows of a column across a thin edge-on perspective ribbon."""
    maps = render_ring_mapping(
        (96, 96),
        _system(
            [_ringlet(36.0, 12.0, 1.0e-4)], b_obs=0.0, thickness_km=thickness_km, range_km=1.0e6
        ),
        km_per_pixel=1.0,
        opening_deg_sun=30.0,
        center_v=48.5,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
        projection=RingProjection(0.0, 0.0, distance=_LONG_RANGE),
    )
    return float(np.sum(1.0 - maps.transmission[:, 84]))


@pytest.mark.usefixtures('single_scattering')
def test_a_ribbon_under_the_sampling_floor_keeps_the_optical_depth_along_its_chord() -> None:
    """Along a chord, a ribbon half the sampled height has the opacity of one at the floor.

    A ribbon 0.125 px tall and one 0.25 px tall, the sampling floor, are optically thin.  The
    opacity summed across a column is the mass in the ribbon's path, ``tau * L``, for both.
    """
    assert _ribbon_opacity_in_column(0.125) == pytest.approx(
        _ribbon_opacity_in_column(0.25), rel=0.05
    )


@pytest.mark.usefixtures('single_scattering')
def test_a_thin_ribbon_between_two_sample_rows_keeps_its_height_in_perspective() -> None:
    """A ribbon 0.1 px tall centered between two sampled rows has its orthographic opacity.

    The rows of a pixel's samples are 0.25 px apart and both neighbors of the ribbon meet it.
    Each stands for part of the cell, so the column's opacity and light are those of the
    orthographic ribbon and not twice them.
    """
    ortho = _edge_on_maps_in_view(0.1, b_obs=0.0, distance=None)
    persp = _edge_on_maps_in_view(0.1, b_obs=0.0, distance=_LONG_RANGE)
    assert _band_height(persp, 84) == pytest.approx(_band_height(ortho, 84), rel=1e-2)
    assert float(np.sum(persp.intensity[:, 84])) == pytest.approx(
        float(np.sum(ortho.intensity[:, 84])), rel=1e-2
    )


@pytest.mark.parametrize('height_px', [0.2499, 0.25, 0.2501])
def test_a_perspective_ribbon_has_the_same_opacity_across_the_sampling_spacing(
    height_px: float,
) -> None:
    """The opacity summed across a column does not jump where the height reaches the spacing.

    A ribbon 0.2499 px, 0.25 px, and 0.2501 px tall is optically thin.  The opacity summed
    across a column is its mass in the path and varies by the height's ratio only.
    """
    reference = _ribbon_opacity_in_column(0.25)
    assert _ribbon_opacity_in_column(height_px) == pytest.approx(reference, rel=1e-3)


def test_an_eccentric_perspective_ribbon_renders_without_a_floating_point_error() -> None:
    """Pixels that the coarse bounds admit but no ray reaches are left out of every mean."""
    feature = _ringlet(30.0, 4.0, 1.0)
    feature['orbit']['ae_px'] = 8.0
    with np.errstate(all='raise'):
        maps = render_ring_mapping(
            (96, 96),
            _system([feature], b_obs=0.0, thickness_km=1.0),
            opening_deg_sun=30.0,
            center_v=48.0,
            center_u=48.0,
            node_deg=0.0,
            grid=RenderGrid((96, 96)),
            projection=RingProjection(0.0, 0.0, distance=1000.0),
        )
    assert bool(maps.mask.any())


def _opaque_orthographic_ribbon(
    *, node: float, shift: float = 0.0, center_u: float = 48.0, distance: float | None = None
) -> NDArrayFloatType:
    """The opacity of a 0.01 px tall opaque ribbon spanning radii 15 to 25 px.

    A distance of None is the orthographic view.
    """
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(20.0, 10.0, 50.0)], b_obs=0.0, node=node, thickness_km=0.01),
        km_per_pixel=1.0,
        opening_deg_sun=30.0,
        center_v=48.0 + shift,
        center_u=center_u + shift,
        node_deg=node,
        grid=RenderGrid((96, 96)),
        projection=RingProjection(0.0, node, distance=distance),
    )
    opacity: NDArrayFloatType = 1.0 - maps.transmission
    return opacity


@pytest.mark.parametrize('node', [15.0, 30.0, 45.0, 60.0])
@pytest.mark.parametrize('shift', [0.0, 0.5])
def test_an_orthographic_ribbon_has_the_same_total_opacity_at_any_roll(
    node: float, shift: float
) -> None:
    """The total opacity of a ribbon in frame is its area, whatever the roll and the pointing."""
    reference = float(_opaque_orthographic_ribbon(node=0.0).sum())
    total = float(_opaque_orthographic_ribbon(node=node, shift=shift).sum())
    assert total == pytest.approx(reference, rel=0.03)


@pytest.mark.parametrize('node', [15.0, 45.0])
@pytest.mark.parametrize('shift', [0.0, 0.125])
def test_a_perspective_ribbon_has_the_same_total_opacity_at_any_roll(
    node: float, shift: float
) -> None:
    """The total opacity of a perspective ribbon is its area, whatever the roll and the pointing.

    The rays of a pixel are on a grid of the image.  When the line of nodes is turned, their
    cells cover the ribbon's height unevenly unless each cell's turned footprint is counted.
    """
    reference = float(
        _opaque_orthographic_ribbon(node=0.0, shift=shift, distance=_LONG_RANGE).sum()
    )
    total = float(_opaque_orthographic_ribbon(node=node, shift=shift, distance=_LONG_RANGE).sum())
    assert total == pytest.approx(reference, rel=0.03)


def test_a_perspective_ribbon_keeps_the_heights_of_the_two_arms_that_a_ray_crosses() -> None:
    """A ray through the hole of a 0.1 px tall opaque ringlet meets two arms at two heights.

    The view is 0.1 degrees above the plane.  The opacity of the central column is that of the
    orthographic ribbon, where the arms lie at their own heights.
    """

    def central_column(distance: float | None) -> float:
        maps = render_ring_mapping(
            (96, 96),
            _system([_ringlet(25.0, 10.0, 50.0)], b_obs=0.1, thickness_km=0.1),
            km_per_pixel=1.0,
            opening_deg_sun=30.0,
            center_v=48.0,
            center_u=48.0,
            node_deg=0.0,
            grid=RenderGrid((96, 96)),
            projection=RingProjection(0.1, 0.0, distance=distance),
        )
        return float(np.sum(1.0 - maps.transmission[:, 48]))

    assert central_column(_LONG_RANGE) == pytest.approx(central_column(None), rel=0.02)


@pytest.mark.parametrize('node', [0.0, 30.0, 45.0, 60.0])
def test_a_turned_orthographic_ribbon_is_opaque_where_it_fills_a_pixel(node: float) -> None:
    """A pixel inside a 4 px tall opaque ribbon passes none of the light behind, at any roll.

    A slice of a turned pixel is longer than one pixel near the middle.  Its full length
    counts.  A pixel that the ribbon fills is covered by one and not less.
    """
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(20.0, 10.0, 50.0)], b_obs=0.0, node=node, thickness_km=4.0),
        km_per_pixel=1.0,
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=node,
        grid=RenderGrid((96, 96)),
        projection=RingProjection(0.0, node),
    )
    assert float(maps.transmission.min()) < 1.0e-6


def test_an_orthographic_ribbon_covers_a_pixel_at_its_end_by_the_length_inside_it() -> None:
    """A pixel at the ribbon end is covered by the length of the ribbon inside it.

    The length is known to about half the spacing of the pixel's lines of sight.
    """
    opacity = _opaque_orthographic_ribbon(node=0.0, center_u=48.625)
    row = int(np.argmax(opacity.sum(axis=1)))
    assert float(opacity[row, 78] / opacity[row, 77]) == pytest.approx(0.625, abs=0.15)


def test_the_planes_of_a_view_give_up_a_gap_once_whatever_the_sun() -> None:
    """The transmission does not change with the Sun's elevation where the planes regroup.

    Three bands of different thickness share a gap.  A Sun at 0.5 degrees and one at 1.5
    degrees sort the planes into different groups, although the view sees the same planes.
    The gap is subtracted from the whole system's optical depth once in both.
    """

    def transmission(sun_deg: float) -> NDArrayFloatType:
        bands = [_ringlet(40.0, 20.0, 0.1, thickness_km=km) for km in (1.0, 2.0, 8.0)]
        gap = dict(_ringlet(40.0, 4.0, 0.1), kind='gap')
        return render_ring_mapping(
            (96, 96),
            _system([*bands, gap], b_obs=2.0, range_km=1.0e6),
            km_per_pixel=1.0,
            opening_deg_sun=sun_deg,
            center_v=48.0,
            center_u=48.0,
            node_deg=0.0,
            grid=RenderGrid((96, 96)),
            projection=RingProjection(2.0, 0.0),
        ).transmission

    np.testing.assert_allclose(transmission(0.5), transmission(1.5), rtol=1e-9)


def test_a_perspective_ribbon_is_the_same_in_small_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Taking the fine pass of the ribbon a few pixels at a time gives the same maps.

    Each ray reads the multiple-scattering table at its own viewing cosine, so the batch does
    not change a ray's value.
    """
    whole = _edge_on_maps_in_view(6.0, b_obs=0.0, distance=_LONG_RANGE)
    monkeypatch.setattr(ribbon_module, '_FINE_BATCH', 7)
    batched = _edge_on_maps_in_view(6.0, b_obs=0.0, distance=_LONG_RANGE)
    assert bool(np.array_equal(whole.mask, batched.mask))
    np.testing.assert_allclose(batched.intensity, whole.intensity, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(batched.transmission, whole.transmission, rtol=1e-12)


def test_perspective_ribbon_at_long_range_equals_the_orthographic_band() -> None:
    """From 1e5 px the perspective band matches the orthographic band to 1e-2 in a column."""
    ortho = _edge_on_maps_in_view(6.0, b_obs=0.0, distance=None)
    persp = _edge_on_maps_in_view(6.0, b_obs=0.0, distance=_LONG_RANGE)
    assert _band_height(persp, 84) == pytest.approx(_band_height(ortho, 84), rel=1e-2)
    assert float(np.sum(persp.intensity[:, 84])) == pytest.approx(
        float(np.sum(ortho.intensity[:, 84])), rel=1e-2
    )


def _opaque_edge_on_column(
    features: list[dict[str, Any]], *, distance: float | None, shift: float = 0.0, **extra: Any
) -> RingSystemMaps:
    """Render edge-on ringlets of 0.1 px height, at a distance or orthographically."""
    return render_ring_mapping(
        (96, 96),
        _system(features, b_obs=0.0, thickness_km=0.1),
        km_per_pixel=1.0,
        opening_deg_sun=extra.get('sun', 30.0),
        center_v=48.0 + shift,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
        projection=RingProjection(0.0, 0.0, distance=distance),
    )


@pytest.mark.parametrize('shift', [0.0, 0.125, 0.3])
def test_a_perspective_ribbon_keeps_its_light_when_the_pointing_shifts(shift: float) -> None:
    """The opacity of a ribbon 0.001 px tall at a distance of 1000 px does not follow the pointing.

    The ribbon is seen at the scale of its distance, 1.03 times the height at the ring center.
    Each line of sight's cell spreads by the scale of its own depth.  The pixel rows that meet
    the ribbon then do not change the total.
    """
    height = 0.001
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(36.0, 12.0, 50.0)], b_obs=0.0, thickness_km=height),
        km_per_pixel=1.0,
        opening_deg_sun=30.0,
        center_v=48.0 + shift,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
        projection=RingProjection(0.0, 0.0, distance=1000.0),
    )
    assert float(np.sum(1.0 - maps.transmission[:, 84])) == pytest.approx(height, rel=0.05)


@pytest.mark.parametrize('distance', [None, _LONG_RANGE])
def test_two_touching_ribbons_count_their_shared_coverage_once(distance: float | None) -> None:
    """An opaque ribbon split into two that touch has the opacity of the whole.

    The halves lie at the same height.  A line of sight that meets one meets the other.
    Their shared coverage is the same sub-pixel area.  The light differs by the photometry of
    two slabs in a row against one slab of their length.
    """
    whole = _opaque_edge_on_column([_ringlet(36.0, 12.0, 50.0)], distance=distance)
    halves = _opaque_edge_on_column(
        [_ringlet(36.0, 6.0, 50.0), _ringlet(42.0, 6.0, 50.0)], distance=distance
    )
    assert _band_height(halves, 84) == pytest.approx(_band_height(whole, 84), rel=1e-6)
    assert float(np.sum(halves.intensity[:, 84])) == pytest.approx(
        float(np.sum(whole.intensity[:, 84])), rel=0.03
    )


def test_an_eccentric_orthographic_ribbon_reaches_the_end_of_its_outer_boundary() -> None:
    """The ribbon of a ringlet with its pericenter at 90 degrees ends at its outer ellipse.

    The ringlet has ``a`` of 30 px, ``ae`` of 12 px, and a width of 4 px.  Its outer ellipse
    reaches 31.8 px from the center along the line, past the 29.8 px that the inner ellipse's
    longitude gives.
    """
    feature = _ringlet(30.0, 4.0, 1.0)
    feature['orbit'].update({'ae_px': 12.0, 'long_peri_deg': 90.0})
    maps = _opaque_edge_on_column([feature], distance=None)
    assert int(np.flatnonzero(maps.mask.any(axis=0)).max()) >= 48 + 31


@pytest.mark.parametrize('sun_deg', [5.0, 30.0])
def test_a_perspective_ribbon_at_long_range_has_the_light_of_the_orthographic_ribbon(
    sun_deg: float,
) -> None:
    """The light of a thin ribbon is the same in both views, whatever the Sun's elevation.

    Each arm's emission is that of its own depth and the far arm is dimmed by the near one in
    both views.
    """
    feature = _ringlet(30.0, 1.0, 1.0)
    ortho = _opaque_edge_on_column([feature], distance=None, sun=sun_deg)
    persp = _opaque_edge_on_column([feature], distance=_LONG_RANGE, sun=sun_deg)
    assert float(np.sum(persp.intensity[:, 78])) == pytest.approx(
        float(np.sum(ortho.intensity[:, 78])), rel=1e-2
    )


def _band_height(maps: render_module.RingSystemMaps, column: int) -> float:
    """The opacity of a column summed over its rows: the height of the band that it crosses."""
    return float(np.sum(1.0 - maps.transmission[:, column]))


def _tau_array(*values: float) -> NDArrayFloatType:
    return np.asarray(values, dtype=np.float64)


def test_perspective_edge_on_ringlet_draws_a_band_of_its_height() -> None:
    """In perspective the 6 px tall ringlet is an opaque band 6 px high where it is crossed."""
    persp = _edge_on_maps_in_view(6.0, b_obs=0.0, distance=_LONG_RANGE)
    assert _band_height(persp, 84) == pytest.approx(6.0, rel=2e-2)


def test_perspective_ringlet_with_zero_thickness_renders_as_one_without() -> None:
    """A thickness of 0 is the thin plane in perspective as well: no band is drawn."""
    zero = _edge_on_maps_in_view(0.0, b_obs=0.0, distance=300.0)
    absent = _edge_on_maps_in_view(None, b_obs=0.0, distance=300.0)
    assert bool(np.array_equal(zero.intensity, absent.intensity))
    assert bool(np.array_equal(zero.transmission, absent.transmission))


def test_perspective_view_far_above_the_band_draws_the_plane() -> None:
    """At 30 degrees in perspective a 6 px tall ringlet is the plane and not a band."""
    maps = _edge_on_maps_in_view(6.0, b_obs=30.0, distance=300.0)
    assert int(np.flatnonzero(maps.mask.any(axis=1)).size) > 30


def _modulated_ringlet_maps(amplitude: float, a_px: float) -> NDArrayFloatType:
    """Render a lit ringlet of tau 2 whose brightness has the modulation ``amplitude``."""
    structure = {'azimuthal': {'modulation': {'amplitude': amplitude}}}
    ringlet = {
        'kind': 'ringlet',
        'tau': 2.0,
        'width_px': 8.0,
        'albedo': 0.5,
        'phase_g': 0.0,
        'structure': structure,
        'orbit': {'a_px': a_px, 'ae_px': 0.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 0.0},
    }
    return render_ring_mapping(
        (96, 96),
        ring_system_block(48.0, 48.0, [ringlet], opening_deg_obs=60.0),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        illumination_angle_deg=90.0,
        phase_angle_deg=60.0,
    ).intensity


def test_a_ringlet_of_full_modulation_is_dark_at_its_dark_longitude_on_the_plane_path() -> None:
    """The brightness factor scales the multiple scattering with the single scattering.

    The modulation ``1 + cos(lam)`` is 0 at the longitude 180 degrees, which is the row 48,
    left of the center, in this view.  The ringlet's interior pixels there are drawn as the
    plane.
    """
    steady = _modulated_ringlet_maps(0.0, 30.0)
    dark = _modulated_ringlet_maps(1.0, 30.0)
    assert float(steady[48, 12]) > 0.05
    assert float(dark[48, 12]) < 1e-3 * float(steady[48, 12])


def test_a_ringlet_of_full_modulation_is_dark_at_its_dark_longitude_on_the_footprint_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pixel that the ringlet's edge cuts is integrated by footprint, and is dark as well."""
    cut: list[int] = []
    original = footprint_module.integrate_footprints

    def spy(*args: Any, **kwargs: Any) -> Any:
        """Record the pixels that the footprint integration returns, and return them."""
        result = original(*args, **kwargs)
        cut.append(int(result[0].size))
        return result

    monkeypatch.setattr('spindoctor.sim.render.rings.render.integrate_footprints', spy)
    steady = _modulated_ringlet_maps(0.0, 30.5)
    dark = _modulated_ringlet_maps(1.0, 30.5)
    assert max(cut) > 0
    assert float(steady[48, 9]) > 0.02
    assert float(dark[48, 9]) < 1e-3 * float(steady[48, 9])
