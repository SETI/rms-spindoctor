"""The ring features' sharp radial profiles and the pixel-footprint cells."""

import math
from typing import Any

import numpy as np
from tests.spindoctor.sim.scenes import typed_ring_feature

from spindoctor.sim.render.rings.profiles import (
    FeatureBoundaries,
    FeatureClump,
    FeatureStructure,
    FootprintCells,
    feature_boundaries,
    feature_breakpoint_radii,
    feature_sloped_band,
    feature_tau,
    footprint_cells,
)
from spindoctor.sim.scene.truth_ring import RingFeatureEntry
from spindoctor.sim.shared.ring import ring_orbit
from spindoctor.sim.shared.ring_layout import (
    RingFeatureLayout,
    band_outer_orbit,
    ring_feature_layout,
)


def _feature(kind: str, **keys: Any) -> RingFeatureEntry:
    """A feature of ``kind`` with tau 2 at orbit radius 10 px, plus ``keys``."""
    feature: dict[str, Any] = {'kind': kind, 'tau': 2.0, 'orbit': {'a_px': 10.0}}
    feature.update(keys)
    return typed_ring_feature(feature)


def _layout(feature: RingFeatureEntry) -> RingFeatureLayout:
    """The feature's layout at an oversampling factor of 1."""
    return ring_feature_layout(feature, scale=1.0, km_per_pixel=1.0)


def _bounds(feature: RingFeatureEntry, count: int, lam: float = 0.0) -> FeatureBoundaries:
    """The feature's radii at ``count`` longitudes of ``lam`` radians."""
    orbit = ring_orbit(feature.orbit, km_per_pixel=1.0)
    outer = band_outer_orbit(
        feature, orbit, _layout(feature), km_per_pixel=1.0, prepare=lambda o: o
    )
    return feature_boundaries(orbit, outer, np.full(count, lam), epoch=0.0, time=0.0)


def _eccentric_ramp(side: str) -> RingFeatureEntry:
    """A 4 px ramp on an orbit with ``a`` 10 px and ``ae`` 5 px.

    A quarter turn from pericenter its orbit radius is 7.5 px, its linear part ends at
    11.5 px, and the widened orbit lies at 14 - 25/14, about 12.214 px.
    """
    return _feature('ramp', width_px=4.0, side=side, orbit={'a_px': 10.0, 'ae_px': 5.0})


def _cells(
    pixels: list[int],
    offsets: list[float],
    *,
    sloped: list[int] | None = None,
    curved: list[int] | None = None,
) -> FootprintCells:
    """Footprint cells of pixels cut by boundaries, some of them sloped or curved."""
    return footprint_cells(
        np.array(pixels, dtype=np.int64),
        np.array(offsets, dtype=np.float64),
        sloped_pixels=np.array(sloped or [], dtype=np.int64),
        curved_pixels=np.array(curved or [], dtype=np.int64),
        curved_cells=np.full(len(curved or []), 4, dtype=np.int64),
    )


def test_one_crossing_cuts_the_footprint_into_two_cells() -> None:
    """A boundary at +0.2 px splits the footprint into 0.7 and 0.3 of its length."""
    cells = _cells([7], [0.2])
    np.testing.assert_allclose(cells.length, [0.7, 0.3], atol=1e-15)
    np.testing.assert_allclose(cells.lo, [-0.5, 0.2], atol=1e-15)


def test_two_crossings_in_one_pixel_cut_three_cells() -> None:
    """Crossings listed out of order still cut the footprint in radial order."""
    cells = _cells([3, 3], [0.25, -0.25])
    np.testing.assert_allclose(cells.length, [0.25, 0.5, 0.25], atol=1e-15)


def test_cell_lengths_sum_to_one_for_each_pixel() -> None:
    """Every listed pixel's cells cover its whole footprint."""
    cells = _cells([9, 2, 9, 5], [0.1, -0.3, -0.4, 0.0])
    totals = np.bincount(cells.slot, weights=cells.length)
    np.testing.assert_allclose(totals, np.ones(3), atol=1e-15)


def test_listed_pixels_are_sorted_and_unique() -> None:
    """The pixel list holds each pixel once, in increasing order."""
    cells = _cells([9, 2, 9, 5], [0.1, -0.3, -0.4, 0.0])
    np.testing.assert_array_equal(cells.pixels, [2, 5, 9])


def test_cells_of_a_cut_pixel_are_constant() -> None:
    """A pixel that only boundaries cut has constant cells."""
    assert not bool(np.any(_cells([7], [0.2]).linear))


def test_sloped_pixel_that_no_boundary_cuts_is_one_linear_cell() -> None:
    """A pixel inside a ramp's band, listed twice, is one linear cell of length 1."""
    cells = _cells([], [], sloped=[8, 8])
    assert (cells.length.tolist(), cells.linear.tolist()) == ([1.0], [True])


def test_curved_pixel_cuts_each_segment_into_equal_cells() -> None:
    """A curved pixel's segment 0.6 px long becomes four cells 0.15 px long."""
    cells = _cells([4], [0.1], sloped=[4], curved=[4])
    np.testing.assert_allclose(cells.length, [0.15] * 4 + [0.1] * 4, atol=1e-15)


def test_ringlet_profile_is_sharp_at_both_ends() -> None:
    """A ringlet carries its full tau up to each edge and nothing past it."""
    feature = _feature('ringlet', width_px=5.0)
    radii = np.array([9.999, 10.0, 15.0, 15.001])
    tau = feature_tau(_layout(feature), radii, _bounds(feature, radii.size))
    np.testing.assert_array_equal(tau, [0.0, 2.0, 2.0, 0.0])


def test_ramp_profile_steps_only_at_its_tau_end() -> None:
    """An outward ramp rises linearly and drops straight to zero past its outer end."""
    feature = _feature('ramp', width_px=4.0, side='out')
    radii = np.array([11.0, 14.0, 14.001])
    tau = feature_tau(_layout(feature), radii, _bounds(feature, radii.size))
    np.testing.assert_allclose(tau, [0.5, 2.0, 0.0], atol=1e-15)


def test_outward_ramp_breaks_where_it_bends_levels_off_and_steps() -> None:
    """An eccentric outward ramp breaks at its orbit, its linear end, and its outer edge."""
    feature = _eccentric_ramp('out')
    breaks = feature_breakpoint_radii(_layout(feature), _bounds(feature, 1, math.pi / 2.0))
    np.testing.assert_allclose(np.concatenate(breaks), [7.5, 11.5, 14.0 - 25.0 / 14.0])


def test_inward_ramp_breaks_at_its_step_and_its_linear_end() -> None:
    """An inward ramp breaks at its orbit and its linear end, never at the widened orbit."""
    feature = _eccentric_ramp('in')
    breaks = feature_breakpoint_radii(_layout(feature), _bounds(feature, 1, math.pi / 2.0))
    np.testing.assert_allclose(np.concatenate(breaks), [7.5, 11.5])


def test_wave_has_no_boundary() -> None:
    """A density wave is continuous at its launch radius."""
    feature = _feature('wave', wavelength_px=4.0, density_wave_damping_px=8.0)
    assert feature_breakpoint_radii(_layout(feature), _bounds(feature, 1)) == []


def test_ramp_slopes_across_its_band() -> None:
    """A ramp's optical depth changes between its inner and outer radii."""
    feature = _feature('ramp', width_px=4.0)
    band = feature_sloped_band(_layout(feature), _bounds(feature, 1))
    assert band is not None
    np.testing.assert_allclose(
        np.array([band.inner[0], band.outer[0], band.rate], dtype=np.float64),
        np.array([10.0, 14.0, 0.5], dtype=np.float64),
    )


def test_eccentric_ramp_slopes_only_up_to_its_linear_end() -> None:
    """An eccentric outward ramp's sloped band ends at its linear end, before its edge."""
    feature = _eccentric_ramp('out')
    band = feature_sloped_band(_layout(feature), _bounds(feature, 1, math.pi / 2.0))
    assert band is not None
    np.testing.assert_allclose(band.outer, [11.5])


def test_constant_kinds_have_no_sloped_band() -> None:
    """A ringlet's optical depth is constant between its edges."""
    feature = _feature('ringlet', width_px=4.0)
    assert feature_sloped_band(_layout(feature), _bounds(feature, 1)) is None


def _structured_bounds(structure: FeatureStructure, lam: list[float]) -> FeatureBoundaries:
    """A ramp's radii at the longitudes ``lam``, with ``structure``'s weight."""
    feature = _feature('ramp', width_px=4.0, side='out')
    orbit = ring_orbit(feature.orbit, km_per_pixel=1.0)
    outer = band_outer_orbit(
        feature, orbit, _layout(feature), km_per_pixel=1.0, prepare=lambda o: o
    )
    return feature_boundaries(
        orbit, outer, np.asarray(lam), epoch=0.0, time=0.0, structure=structure
    )


def test_an_arc_weighs_zero_outside_and_one_inside() -> None:
    """A hard arc from 10 to 50 degrees weighs 0, 1, 0 at 0, 30, and 60 degrees."""
    arc = FeatureStructure(arc_start=math.radians(10.0), arc_span=math.radians(40.0))
    weight = arc.weight(np.radians([0.0, 30.0, 60.0]))
    np.testing.assert_array_equal(weight, [0.0, 1.0, 0.0])


def test_a_taper_rises_by_a_raised_cosine() -> None:
    """A 20 degree taper weighs 0 at the start, one half at its middle, and 1 at its end."""
    arc = FeatureStructure(arc_start=0.0, arc_span=math.radians(100.0), taper=math.radians(20.0))
    weight = arc.weight(np.radians([0.0, 10.0, 20.0, 50.0, 100.0]))
    np.testing.assert_allclose(weight, [0.0, 0.5, 1.0, 1.0, 0.0], atol=1e-12)


def test_an_arc_through_360_degrees_holds_both_sides_of_the_seam() -> None:
    """An arc from 350 to 10 degrees weighs 1 at 355 and 5 degrees and 0 at 180."""
    arc = FeatureStructure(arc_start=math.radians(350.0), arc_span=math.radians(20.0))
    weight = arc.weight(np.radians([355.0, 5.0, 180.0]))
    np.testing.assert_array_equal(weight, [1.0, 1.0, 0.0])


def test_a_clump_weighs_one_plus_its_gain_at_its_center_and_half_at_its_fwhm() -> None:
    """A clump of gain 2 weighs 3 at its center and 2 half a FWHM away."""
    fwhm = math.radians(20.0)
    clump = FeatureClump(lam=0.0, sigma=fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0))), gain=2.0)
    weight = FeatureStructure(clumps=(clump,)).weight(np.array([0.0, fwhm / 2.0]))
    np.testing.assert_allclose(weight, [3.0, 2.0], rtol=1e-12)


def test_a_structure_with_no_arc_or_clump_adds_no_weight() -> None:
    """Brightness-only structure leaves the boundaries' weight unset."""
    assert _structured_bounds(FeatureStructure(), [0.0]).weight is None


def test_a_weighted_ramp_scales_its_slope_by_the_weight() -> None:
    """A clump of gain 1 doubles a ramp's rate at the clump's center."""
    clump = FeatureClump(lam=0.0, sigma=0.1, gain=1.0)
    bounds = _structured_bounds(FeatureStructure(clumps=(clump,)), [0.0, math.pi])
    feature = _feature('ramp', width_px=4.0, side='out')
    band = feature_sloped_band(_layout(feature), bounds)
    assert band is not None
    np.testing.assert_allclose(band.rate, [2.0 * 2.0 / 4.0, 2.0 / 4.0], rtol=1e-12)


def test_a_weighted_feature_scales_its_tau_by_the_weight() -> None:
    """A clump of gain 1 doubles a ringlet's tau at its center."""
    clump = FeatureClump(lam=0.0, sigma=0.1, gain=1.0)
    feature = _feature('ringlet', width_px=4.0)
    orbit = ring_orbit(feature.orbit, km_per_pixel=1.0)
    outer = band_outer_orbit(
        feature, orbit, _layout(feature), km_per_pixel=1.0, prepare=lambda o: o
    )
    bounds = feature_boundaries(
        orbit,
        outer,
        np.array([0.0]),
        epoch=0.0,
        time=0.0,
        structure=FeatureStructure(clumps=(clump,)),
    )
    assert feature_tau(_layout(feature), np.array([11.0]), bounds)[0] == 4.0
