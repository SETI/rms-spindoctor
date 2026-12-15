"""How ring pixels are sorted for integration, and that batching changes no value."""

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import (
    ring_system_block,
    typed_moonlet,
    typed_ring_feature,
    typed_ring_system,
)

from spindoctor.schema import parse
from spindoctor.sim.render.rings import footprint as footprint_module
from spindoctor.sim.render.rings.curved import AREA_SAMPLES, CurvedPixels, find_curved_pixels
from spindoctor.sim.render.rings.footprint import (
    CURVED_CELLS,
    PlacedFeature,
    RingGrid,
    SlopeMap,
    split_sloped_pixels,
)
from spindoctor.sim.render.rings.system import render_ring_system
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.idealized_ring_orbit import RingFeatureOrbit
from spindoctor.sim.scene.truth_ring import RingSystem
from spindoctor.sim.shared.ring import RingOrbit, ring_orbit
from spindoctor.sim.shared.ring_layout import band_outer_orbit, ring_feature_layout
from spindoctor.sim.shared.ring_projection import RingProjection
from spindoctor.support.types import NDArrayFloatType


def _ring_orbit(mapping: Mapping[str, Any]) -> RingOrbit:
    """The orbit that a feature's ``orbit`` mapping gives, as the renderer reads it."""
    return ring_orbit(parse(RingFeatureOrbit, mapping, source='test'), km_per_pixel=1.0)


# The render grid of the footprint tests, which measure lengths in detector pixels.
_GRID = RenderGrid((1, 1))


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
