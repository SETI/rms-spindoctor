"""Where each ring feature is drawn: its orbits, radial band, structure, and brightness.

A scene's feature is its catalog entry, known to the navigator, plus truth drawn only in
the frame.  This module turns one feature into a
:class:`~spindoctor.sim.render.rings.footprint.PlacedFeature` on the render grid.  The
placed feature holds the catalog orbit with the planted ephemeris error and the feature's
kinks applied and the radial layout with the planted shape error applied (the navigator
predicts from the catalog alone), and the radial band outside which the optical depth is
exactly 0.0.  It also holds the arc
and clump weight on the optical depth around the ring, and the per-feature brightness
factor, which scales the light, not the optical depth.
"""

import functools
import math
from dataclasses import dataclass, replace

import numpy as np

from spindoctor.sim.render.rings.clutter import azimuthal_intensity_factor
from spindoctor.sim.render.rings.footprint import DepthShare, PlacedFeature
from spindoctor.sim.render.rings.profiles import (
    FOOTPRINT_HALF_WIDTH_PX,
    FeatureClump,
    FeatureStructure,
    feature_boundaries,
    feature_breakpoint_radii,
    feature_tau,
)
from spindoctor.sim.render.rings.shadows import (
    RingFrame,
    RingPlanet,
    RingShadowCaster,
    RingSun,
    RingTauField,
)
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.ring_drawn import drawn_feature, drawn_orbit
from spindoctor.sim.scene.truth_ring import (
    RingFeatureEntry,
    RingFeatureStructure,
    RingSystem,
)
from spindoctor.sim.shared.ring import RingOrbit, longitude_sigma, ring_orbit
from spindoctor.sim.shared.ring_layout import (
    RingFeatureLayout,
    band_outer_orbit,
    ring_feature_layout,
)
from spindoctor.sim.shared.ring_projection import RingProjection
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.stable_math import stable_hypot
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'RadialReach',
    'feature_spokes_seed',
    'pixel_floor_radius',
    'place_feature',
    'plane_depth_shares',
    'ring_shadow_caster',
]


def feature_structure(structure: RingFeatureStructure) -> FeatureStructure:
    """The arc and clumps of a feature's structure, in radians.

    Parameters:
        structure: The feature's typed ``structure`` block.

    Returns:
        The weight on the feature's optical depth.
    """
    clumps = tuple(
        FeatureClump(
            lam=math.radians(float(clump.lam_deg) % 360.0),
            sigma=longitude_sigma(clump.fwhm_deg),
            gain=float(clump.tau_gain),
        )
        for clump in structure.clumps or ()
    )
    taper = math.radians(float(declared_value(structure, 'lon_taper_deg')))
    if not structure.has_arc:
        return FeatureStructure(clumps=clumps, taper=taper)
    return FeatureStructure(
        arc_start=math.radians(float(declared_value(structure, 'lon_start_deg')) % 360.0),
        arc_span=math.radians(structure.arc_span_deg),
        taper=taper,
        clumps=clumps,
    )


def feature_spokes_seed(spokes_seed: int, index: int) -> int:
    """The seed of one feature's spoke field.

    Each feature draws its own spokes from a stream set by the scene's spoke seed and the
    feature's position.  Appending a feature keeps the other features' spokes; inserting
    one ahead of a feature changes that feature's spokes.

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
    on this side only, then scaled to the render grid; the navigator predicts from the
    catalog values.  Every orbital angle is in the ring-plane frame, and the node angle
    enters only the sky projection.

    Parameters:
        feature: The scene's feature.
        grid: The render grid.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.
        height_to_radius: The radial shift per unit of an inclination mode's height across
            the line of nodes, or 0 to keep the feature in the ring plane.
        height_per_radius: The shift per unit of height and of radius added by a
            perspective view, or 0.
        margin: The widening of the feature's radial band on each side.
        spokes_seed: The seed of the feature's own spoke field
            (:func:`feature_spokes_seed`).

    Returns:
        The placed feature.
    """

    def prepare(catalog: RingOrbit, feature: RingFeatureEntry, outer: bool = False) -> RingOrbit:
        """Take a catalog orbit in ring-plane pixels to the orbit drawn on the grid."""
        drawn = grid.to_render_orbit(
            drawn_orbit(catalog, feature, km_per_pixel=km_per_pixel, outer=outer)
        )
        if drawn.inclination_modes:
            drawn = replace(
                drawn, height_to_radius=height_to_radius, height_per_radius=height_per_radius
            )
        return drawn

    orbit = prepare(ring_orbit(feature.orbit, km_per_pixel=km_per_pixel), feature)
    layout = ring_feature_layout(
        drawn_feature(feature), scale=grid.to_render(1.0), km_per_pixel=km_per_pixel
    )
    outer_orbit = band_outer_orbit(
        drawn_feature(feature),
        orbit,
        layout,
        km_per_pixel=km_per_pixel,
        prepare=functools.partial(prepare, feature=feature, outer=True),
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


def plane_depth_shares(
    planes: list[list[PlacedFeature]], *, epoch: float, time: float
) -> list[DepthShare]:
    """Divide a gap's optical depth among the planes that carry optical depth under it.

    A gap takes its depth from the material it crosses, whatever plane that material is
    drawn in.  Each plane gives up the share of the gap's depth that it holds of the
    optical depth under the gap.  The shares add to 1.  The planes together give up the
    gap's depth once.  At a point that none of the planes reach, each plane's share is 1.

    Parameters:
        planes: For each plane, the placed features that add optical depth (every kind
            except a gap), placed without a margin.
        epoch: Ring epoch in TDB seconds.
        time: Scene time in TDB seconds.

    Returns:
        One function for each plane.  It takes ring-plane radii ``r`` and longitudes ``lam``
        as keywords, in render-grid units and radians, and returns the plane's share at
        each point.
    """

    def carried(
        items: list[PlacedFeature], r: NDArrayFloatType, lam: NDArrayFloatType
    ) -> NDArrayFloatType:
        """The optical depth a plane's features add at each point, clipped at zero."""
        total = np.zeros_like(r)
        for item in items:
            sel = (r >= item.lo) & (r <= item.hi)
            if not bool(np.any(sel)):
                continue
            bounds = feature_boundaries(
                item.orbit,
                item.outer_orbit,
                lam[sel],
                epoch=epoch,
                time=time,
                structure=item.structure,
            )
            total[sel] += feature_tau(item.layout, r[sel], bounds)
        clipped: NDArrayFloatType = np.clip(total, 0.0, None)
        return clipped

    def edges(lam: NDArrayFloatType) -> list[NDArrayFloatType]:
        """The radii of every plane's feature boundaries at each longitude."""
        radii: list[NDArrayFloatType] = []
        for items in planes:
            for item in items:
                bounds = feature_boundaries(
                    item.orbit,
                    item.outer_orbit,
                    lam,
                    epoch=epoch,
                    time=time,
                    structure=item.structure,
                )
                radii.extend(feature_breakpoint_radii(item.layout, bounds))
        return radii

    def share_of(index: int) -> DepthShare:
        """The share function of one plane."""

        def share(*, r: NDArrayFloatType, lam: NDArrayFloatType) -> NDArrayFloatType:
            """The plane's share of a gap's depth at each point."""
            held = [carried(items, r, lam) for items in planes]
            whole = np.zeros_like(r)
            for part in held:
                whole += part
            result = np.ones_like(r)
            np.divide(held[index], whole, out=result, where=whole > 0.0)
            return result

        return DepthShare(share, edges)

    return [share_of(index) for index in range(len(planes))]


def orbit_radial_bounds(orbit: RingOrbit) -> tuple[float, float]:
    """Global bounds of :func:`compute_orbit_radii` over all longitudes.

    The mode-1 conic ranges over ``[a - ae, a + ae]`` exactly (pericenter to apocenter),
    and every m >= 2 mode and the edge wave perturb the radius by at most their amplitude
    in each direction, as does a kink.  The bounds hold at every epoch.  An edge's height
    ``z`` is at most the sum of the inclination amplitudes.  It shifts the radius by
    ``z * height_to_radius * sin(lam)`` and by ``z * height_per_radius`` times the radius
    before that shift, which is at most ``a`` plus the reach of the other terms.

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
    underflowed envelope).  Restricting evaluation to the band is therefore exact.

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


def ring_shadow_caster(
    ring_system: RingSystem,
    *,
    planet: RingPlanet | None,
    km_per_pixel: float,
    frame: RingFrame,
    projection: RingProjection,
    sun: RingSun,
    grid: RenderGrid,
    epoch: float,
    time: float,
) -> RingShadowCaster | None:
    """Return what the planet's renderer needs to cast the rings' shadow on it.

    The features are placed in the ring plane, without the shift the observer's view
    gives an inclination mode's height, since the shadow follows the Sun's rays.

    Parameters:
        ring_system: The scene's typed ``ring_system`` block.
        planet: The planet the rings circle, in render-grid units, or None.
        km_per_pixel: The ring plane's scale, in km per ring-plane pixel.
        frame: The ring frame, as the rings are drawn.
        projection: The view the planet's lines of sight follow.
        sun: The Sun's direction in the ring frame.
        grid: The render grid.
        epoch: Ring epoch in TDB seconds.
        time: Scene time in TDB seconds.

    Returns:
        The caster, or None when the system lacks a planet or a feature, or the Sun stands in
        the ring plane, where no sunlight crosses the rings.
    """
    features = ring_system.features or ()
    if planet is None or not features or sun.mu0 == 0.0:
        return None
    placed = tuple(
        place_feature(
            feature,
            grid=grid,
            km_per_pixel=km_per_pixel,
            height_to_radius=0.0,
            height_per_radius=0.0,
            margin=0.0,
        )
        for feature in features
    )
    return RingShadowCaster(
        planet_name=planet.name,
        frame=frame,
        projection=projection,
        sun=sun,
        planet=planet.shape,
        field=RingTauField(
            placed=placed,
            moonlets=tuple(ring_system.moonlets or ()),
            grid=grid,
            epoch=epoch,
            time=time,
        ),
    )


def pixel_floor_radius(
    rows: slice, columns: slice, center_v: float, center_u: float
) -> NDArrayFloatType:
    """The distance from the ring center to the nearest point of each pixel.

    An orthographic view never draws the ring plane larger than it is, so no point of a
    pixel has a ring-plane radius below its image distance from the ring center.  Along the
    major axis one pixel is one unit of radius.  The minor axis only lengthens it.

    Parameters:
        rows: The grid rows to cover.
        columns: The grid columns to cover.
        center_v: Ring-system center v on the render grid.
        center_u: Ring-system center u on the render grid.

    Returns:
        The distance, in render-grid pixels, per pixel of the rows and columns.
    """
    dv = np.arange(rows.start, rows.stop, dtype=np.float64) + PIXEL_CENTER_TO_CORNER_PX - center_v
    du = (
        np.arange(columns.start, columns.stop, dtype=np.float64)
        + PIXEL_CENTER_TO_CORNER_PX
        - center_u
    )
    near_v = np.maximum(np.abs(dv) - FOOTPRINT_HALF_WIDTH_PX, 0.0)
    near_u = np.maximum(np.abs(du) - FOOTPRINT_HALF_WIDTH_PX, 0.0)
    return stable_hypot(near_v[:, np.newaxis], near_u[np.newaxis, :])


@dataclass(frozen=True)
class RadialReach:
    """The smallest ring-plane radius in each row and column of the grid.

    The pixels whose radius is at most some bound lie in the rows and columns whose
    smallest radius is at most that bound.  These minima give the exact bounding box
    of a disc of ring-plane radii for any projection.

    Parameters:
        rows: The smallest radius in each grid row.
        columns: The smallest radius in each grid column.
    """

    rows: NDArrayFloatType
    columns: NDArrayFloatType

    @classmethod
    def of(cls, r: NDArrayFloatType) -> 'RadialReach':
        """The minima of a radius grid.

        Parameters:
            r: The ring-plane radius at each pixel.

        Returns:
            The row and column minima.
        """
        return cls(rows=np.min(r, axis=1), columns=np.min(r, axis=0))

    def box(self, r_outer: float) -> tuple[slice, slice] | None:
        """Grid slices bounding every pixel whose radius is at most ``r_outer``.

        Parameters:
            r_outer: The outer ring-plane radius bound, in render-grid units.  A value of
                ``inf`` selects the whole grid.

        Returns:
            ``(v_slice, u_slice)`` into the grid, or None when every pixel's radius
            is larger than the bound (the feature lies off the grid).
        """
        rows = np.flatnonzero(self.rows <= r_outer)
        columns = np.flatnonzero(self.columns <= r_outer)
        if rows.size == 0 or columns.size == 0:
            return None
        return slice(int(rows[0]), int(rows[-1]) + 1), slice(int(columns[0]), int(columns[-1]) + 1)
