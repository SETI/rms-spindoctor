"""Where each ring feature is drawn: its orbits, radial band, structure, and brightness.

A scene's feature is the catalog that the navigator knows plus the truth that the frame adds.  This
module turns one feature into a :class:`~spindoctor.sim.render.rings.footprint.PlacedFeature`
on the render grid: the catalog orbit with the planted ephemeris error and the kinks of the
feature's structure applied (the navigator predicts from the catalog orbit alone), the
radial layout, the radial band outside which the optical depth is exactly 0.0, the arc and
clumps that weight the optical depth around the ring, and the per-feature brightness factor
that scales the light and never the optical depth.
"""

import functools
import math
from dataclasses import replace

import numpy as np

from spindoctor.sim.render.rings.clutter import azimuthal_intensity_factor
from spindoctor.sim.render.rings.footprint import PlacedFeature
from spindoctor.sim.render.rings.profiles import FeatureClump, FeatureStructure
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.fields import value_or
from spindoctor.sim.scene.idealized_ring_orbit import RadialUnit
from spindoctor.sim.scene.truth_ring import (
    RingFeatureEntry,
    RingFeatureOrbitError,
    RingFeatureStructure,
)
from spindoctor.sim.shared.ring import RingKink, RingOrbit, ring_length_px, ring_orbit
from spindoctor.sim.shared.ring_layout import (
    RingFeatureLayout,
    band_outer_orbit,
    ring_feature_layout,
)

__all__ = [
    'drawn_orbit',
    'feature_spokes_seed',
    'place_feature',
]

# The full width at half maximum of a Gaussian, in standard deviations.
_FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))


def _orbit_with_error(
    orbit: RingOrbit, error: RingFeatureOrbitError | None, *, unit: RadialUnit, km_per_pixel: float
) -> RingOrbit:
    """The catalog orbit with the planted per-feature ephemeris error applied.

    ``orbit_error`` is a truth key: the render side displaces the drawn
    feature by these deltas while the navigator predicts from the unmodified
    catalog orbit, so features are misplaced relative to the model (and to
    each other) exactly as real ring features are relative to their
    published orbit solutions.  A negative ``delta_ae`` larger than the
    catalog ``ae`` clamps at a circular edge (a negative radial amplitude is
    not physical).  The error is in the catalog orbit's unit, and an error in
    km is turned into ring-plane pixels by the ring system's scale.

    Parameters:
        orbit: The parsed catalog orbit, in ring-plane pixels.
        error: The feature's planted orbit error, or None.
        unit: The unit of the catalog orbit, which the error shares.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.

    Returns:
        The orbit actually rendered.
    """
    if error is None:
        return orbit
    delta_a, delta_ae = error.deltas(unit)
    if unit == 'km':
        delta_a /= km_per_pixel
        delta_ae /= km_per_pixel
    return replace(
        orbit,
        a=orbit.a + delta_a,
        ae=max(0.0, orbit.ae + delta_ae),
        long_peri=orbit.long_peri + float(declared_value(error, 'delta_long_peri_deg')),
    )


def drawn_orbit(catalog: RingOrbit, feature: RingFeatureEntry, *, km_per_pixel: float) -> RingOrbit:
    """The catalog orbit with the feature's planted orbit error and kinks applied.

    Both are truth keys, drawn here and left out of the navigator's prediction.  The
    kinks displace this orbit and, because a band's outer orbit is drawn through the
    same function, the band's other edge by the same amounts.

    Parameters:
        catalog: The parsed catalog orbit, in ring-plane pixels.
        feature: The scene's feature.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.

    Returns:
        The orbit actually rendered, in ring-plane pixels.
    """
    orbit = _orbit_with_error(
        catalog, feature.orbit_error, unit=feature.orbit.unit, km_per_pixel=km_per_pixel
    )
    structure = feature.structure
    if structure is None or not structure.kinks:
        return orbit
    kinks = tuple(
        RingKink(
            lam=math.radians(float(kink.lam_deg)),
            sigma=math.radians(float(kink.fwhm_deg)) / _FWHM_PER_SIGMA,
            amp=float(
                value_or(ring_length_px(kink.amp_px, kink.amp_km, km_per_pixel=km_per_pixel), 0.0)
            ),
        )
        for kink in structure.kinks
    )
    return replace(orbit, kinks=kinks)


def feature_structure(structure: RingFeatureStructure) -> FeatureStructure:
    """The arc and clumps of a feature's structure, in radians.

    Parameters:
        structure: The feature's typed ``structure`` block.

    Returns:
        The weight model the renderer multiplies the feature's optical depth by.
    """
    clumps = tuple(
        FeatureClump(
            lam=math.radians(float(clump.lam_deg)),
            sigma=math.radians(float(clump.fwhm_deg)) / _FWHM_PER_SIGMA,
            gain=float(clump.tau_gain),
        )
        for clump in structure.clumps or ()
    )
    taper = math.radians(float(declared_value(structure, 'lon_taper_deg')))
    if not structure.has_arc:
        return FeatureStructure(clumps=clumps, taper=taper)
    return FeatureStructure(
        arc_start=math.radians(float(declared_value(structure, 'lon_start_deg'))),
        arc_span=math.radians(structure.arc_span_deg),
        taper=taper,
        clumps=clumps,
    )


def feature_spokes_seed(spokes_seed: int, index: int) -> int:
    """The seed of one feature's spoke field.

    Each feature draws its own spokes, from a stream that depends on the scene's spoke
    seed and the feature's position, so appending a feature keeps the others' spokes and
    inserting one ahead of a feature changes that feature's spokes.

    Parameters:
        spokes_seed: The ring system's spoke realization seed.
        index: The feature's zero-based position in the scene's list.

    Returns:
        A seed for the feature's spokes.
    """
    return int(np.random.SeedSequence([spokes_seed, index]).generate_state(1)[0])


def place_feature(
    feature: RingFeatureEntry,
    *,
    grid: RenderGrid,
    km_per_pixel: float,
    height_to_radius: float,
    height_per_radius: float,
    margin: float,
    spokes_seed: int = 0,
) -> PlacedFeature:
    """Place one feature on the render grid: its drawn orbits, layout, and radial band.

    The orbit is the catalog orbit with the planted (truth-side) ephemeris error applied
    on this side only -- the navigator predicts from the catalog values -- then scaled to
    the render grid.  Every orbital angle lives in the ring-plane frame: the node angle
    enters only the sky projection.

    Parameters:
        feature: The scene's feature.
        grid: The render grid.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.
        height_to_radius: The radial shift that one unit of an inclination mode's height
            shows as across the line of nodes, or 0 to keep the feature in the ring plane.
        height_per_radius: The shift per unit of height and of radius, which a perspective
            view adds, or 0.
        margin: The widening of the feature's radial band on each side.
        spokes_seed: The seed of the feature's own spoke field
            (:func:`feature_spokes_seed`).

    Returns:
        The placed feature.
    """

    def prepare(catalog: RingOrbit, feature: RingFeatureEntry) -> RingOrbit:
        """Take a catalog orbit in ring-plane pixels to the orbit drawn on the grid."""
        drawn = grid.to_render_orbit(drawn_orbit(catalog, feature, km_per_pixel=km_per_pixel))
        if drawn.inclination_modes:
            drawn = replace(
                drawn, height_to_radius=height_to_radius, height_per_radius=height_per_radius
            )
        return drawn

    orbit = prepare(ring_orbit(feature.orbit, km_per_pixel=km_per_pixel), feature)
    layout = ring_feature_layout(feature, scale=grid.to_render(1.0), km_per_pixel=km_per_pixel)
    outer_orbit = band_outer_orbit(
        feature,
        orbit,
        layout,
        km_per_pixel=km_per_pixel,
        prepare=functools.partial(prepare, feature=feature),
    )
    lo, hi = feature_radial_bounds(layout, orbit, outer_orbit, margin=margin)
    structure = feature.structure
    return PlacedFeature(
        feature=feature,
        layout=layout,
        orbit=orbit,
        outer_orbit=outer_orbit,
        lo=lo,
        hi=hi,
        structure=None if structure is None else feature_structure(structure),
        brightness=(
            None
            if structure is None or structure.azimuthal is None
            else functools.partial(
                azimuthal_intensity_factor,
                structure.azimuthal,
                grid=grid,
                spokes_seed=spokes_seed,
            )
        ),
    )


def orbit_radial_bounds(orbit: RingOrbit) -> tuple[float, float]:
    """Global bounds of :func:`compute_orbit_radii` over all longitudes.

    The mode-1 conic ranges over ``[a - ae, a + ae]`` exactly (pericenter to
    apocenter), and every m >= 2 mode and the edge wave perturb the radius
    by at most their amplitude in each direction, as does a kink.  The bounds hold at every
    epoch: precession moves the pericenter longitude, never the radial
    range.  An edge's height ``z``, at most the sum of the inclination amplitudes,
    shifts the radius by ``z * height_to_radius * sin(lam)`` and by
    ``z * height_per_radius`` times the radius before that shift, which is at most
    ``a`` plus the reach of the other terms.

    Parameters:
        orbit: The parsed orbit model (any consistent radial units).

    Returns:
        ``(lo, hi)`` bounds on the orbit's edge radius, same units.
    """
    reach = orbit.ae + sum(abs(mode.amp) for mode in orbit.modes)
    reach += sum(abs(kink.amp) for kink in orbit.kinks)
    if orbit.edge_wave is not None:
        reach += abs(orbit.edge_wave.amp)
    heights = sum(abs(mode.amp) for mode in orbit.inclination_modes)
    height_reach = 0.0
    if orbit.height_to_radius != 0.0:
        height_reach += heights * abs(orbit.height_to_radius)
    if orbit.height_per_radius != 0.0:
        height_reach += heights * abs(orbit.height_per_radius) * (orbit.a + reach)
    reach += height_reach
    return orbit.a - reach, orbit.a + reach


def feature_radial_bounds(
    layout: RingFeatureLayout,
    orbit: RingOrbit,
    outer_orbit: RingOrbit | None,
    *,
    margin: float,
) -> tuple[float, float]:
    """The ring-plane radial band outside which a feature's tau is exactly 0.0.

    The orbit's radial bounds widen by the layout's reach on each side -- the band
    width of a ringlet / gap / ramp, the unbounded side of a one-sided
    edge, and a wave train's decay length out to float64 underflow (beyond
    which its envelope is bitwise zero) -- plus ``margin``, which covers the
    reach of a pixel footprint in ring-plane units.  Outside the returned
    band every profile form evaluates to exactly 0.0 (the sharp profiles, the
    ramp's clipped fraction, the wave's clipped upstream argument and
    underflowed envelope), so restricting evaluation to the band is exact.

    Parameters:
        layout: The feature's radial layout, in render-grid units.
        orbit: The feature's orbit, scaled to the render grid.
        outer_orbit: The orbit of a band's outer edge, scaled to the render grid, or
            None for a kind without a band.  A band's outer edge widens the upper bound.
        margin: The pixel-footprint safety margin in render-grid radial units.

    Returns:
        ``(lo, hi)`` in render-grid ring-plane units; ``hi`` is ``inf`` for
        an outward-unbounded edge and ``lo`` clips at zero.
    """
    lo, hi = orbit_radial_bounds(orbit)
    lo -= layout.inward_reach
    hi += layout.outward_reach
    if outer_orbit is not None:
        hi = max(hi, orbit_radial_bounds(outer_orbit)[1])
    return max(lo - margin, 0.0), hi + margin
