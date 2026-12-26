"""The composed optical depth of a ring system on the render grid.

The radial features compose into one tau map at the pixel centers: emitting kinds add
their tau, gaps subtract (tau suppression), a wave's negative lobes subtract, and the
sum clips at zero.  The emission's ``A/4 * P`` factor is the tau-weighted mean over the
positive contributions, so a single feature reproduces its closed form exactly.  Each
feature is evaluated only inside its radial annulus: outside it every contribution is
exactly 0.0, so the bounding is a pure optimization.

The same pass collects every boundary that falls inside a pixel footprint and every
pixel that a ramp's band overlaps; the pixels they cut are integrated across their
footprints afterwards (:mod:`spindoctor.sim.render.rings.footprint`).  Propeller lobes
are local density disturbances, so they modify the composed tau before the photometry
evaluates it.
"""

from dataclasses import dataclass, field

import numpy as np

from spindoctor.sim.render.rings.clutter import propeller_radial_reach, propeller_tau_factor
from spindoctor.sim.render.rings.curved import (
    CANDIDATE_REACH_PX,
    CurvedPixels,
    find_curved_pixels,
)
from spindoctor.sim.render.rings.footprint import (
    PlacedFeature,
    RingGrid,
    SlopedSplit,
    SlopeMap,
    accumulate_feature,
    split_sloped_pixels,
)
from spindoctor.sim.render.rings.placement import feature_spokes_seed, place_feature
from spindoctor.sim.render.rings.plane import (
    GRID_STRIP_ROWS,
    BoxIndex,
    RadialReach,
    RingDrawing,
    RingPlane,
    exact_radius_of,
    pixel_floor_radius,
)
from spindoctor.sim.render.rings.profiles import (
    FOOTPRINT_HALF_WIDTH_PX,
    FeatureBoundaries,
    feature_boundaries,
    feature_breakpoint_radii,
    feature_sloped_band,
    feature_tau,
)
from spindoctor.sim.scene.truth_ring import RingFeatureEntry, RingMoonlet
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType, NDArrayIntType

__all__ = [
    'ComposedTau',
    'Crossings',
    'apply_propellers',
    'compose_features',
    'find_crossings',
    'split_footprints',
]


@dataclass
class _Reached:
    """Every boundary that a pixel's square can reach.

    Each entry holds, over the boundaries of one feature: the pixel, the boundary's
    offset from its center in footprints, whether the view allows the pixel a footprint,
    and the width of the feature the boundary bounds.  The straight footprint reaches only
    the boundaries within half a footprint, but a pixel whose radius curves across its
    square reaches others, which is known once every boundary has been seen.
    """

    pixels: list[NDArrayIntType] = field(default_factory=list)
    offsets: list[NDArrayFloatType] = field(default_factory=list)
    allowed: list[NDArrayBoolType] = field(default_factory=list)
    widths: list[NDArrayFloatType] = field(default_factory=list)


@dataclass
class ComposedTau:
    """The optical depth composed at the pixel centers, with what the footprints need.

    Parameters:
        tau: The summed optical depth at each pixel center, before clipping at zero.
        ap_weighted: The tau-weighted sum of the features' ``A/4 * P`` factors.
        ap_weight: The sum of the positive tau weights.
        placed: Every feature, placed on the render grid, in scene order.
        margin: The ring-plane radial distance a pixel footprint reaches from its
            center, at most; the bounding adds it to every feature's annulus.
        slopes: Which pixels a ramp's band overlaps, or None when no ramp is on the grid.
    """

    tau: NDArrayFloatType
    ap_weighted: NDArrayFloatType
    ap_weight: NDArrayFloatType
    placed: list[PlacedFeature]
    margin: float
    slopes: SlopeMap | None = None
    _reached: _Reached = field(default_factory=_Reached)


@dataclass(frozen=True)
class Crossings:
    """The boundaries inside pixel footprints, and the pixels integrated over squares.

    Parameters:
        curved: The pixels whose radius curves across their square too much for a
            straight footprint.
        pixels: The flat index of each pixel a boundary cuts, one entry per boundary.
        offsets: Each boundary's offset from its pixel's center, in footprints.
    """

    curved: CurvedPixels
    pixels: NDArrayIntType
    offsets: NDArrayFloatType


def _concat_int(parts: list[NDArrayIntType]) -> NDArrayIntType:
    """Concatenate index arrays, or return an empty one."""
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)


def _concat_float(parts: list[NDArrayFloatType]) -> NDArrayFloatType:
    """Concatenate float arrays, or return an empty one."""
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)


def _footprint_margin(plane: RingPlane, drawing: RingDrawing, mu: float) -> float:
    """The ring-plane radial reach, at most, of a pixel footprint from its center.

    A footprint reaches ``FOOTPRINT_HALF_WIDTH_PX * radial_scale`` ring-plane units from
    its pixel center.  Orthographically ``radial_scale <= 1/|sin B|`` everywhere; in
    perspective the bound is the largest scale on the grid.  The margin is twice the
    strict bound for safety, which keeps the bounding exact.

    Parameters:
        plane: The plane's coordinates at each pixel.
        drawing: The ring system's placement on the render grid.
        mu: ``|sin B|`` of the drawn opening angle.

    Returns:
        The margin, in render-grid radial units.
    """
    if drawing.projection.perspective:
        return 2.0 * FOOTPRINT_HALF_WIDTH_PX * float(np.max(plane.radial_scale))
    return 2.0 * FOOTPRINT_HALF_WIDTH_PX / mu


def compose_features(
    features: tuple[RingFeatureEntry, ...],
    drawing: RingDrawing,
    plane: RingPlane,
    *,
    mu: float,
    phase_angle: float,
    spokes_seed: int,
) -> ComposedTau:
    """Compose the radial features' optical depth at every pixel center.

    An inclination mode's height shows as a radial shift in the plane the pixels are
    mapped to: ``height * cot(B) * sin(lam)`` orthographically, plus a term in the radius
    in perspective (:meth:`~spindoctor.sim.shared.ring_projection.RingProjection.height_shift`).
    The image side draws it; the navigator side predicts without it, as the production
    ring model does.

    Parameters:
        features: The scene's features, with their populations drawn into entries.
        drawing: The ring system's placement on the render grid.
        plane: The plane's coordinates at each pixel.
        mu: ``|sin B|`` of the drawn opening angle.
        phase_angle: The phase angle in radians.
        spokes_seed: Seed of the azimuthal spoke field's realization; each feature's
            own spokes derive their seeds from it.

    Returns:
        The composed optical depth, with the boundaries and ramp bands the footprints
        integrate.
    """
    reach = RadialReach.of(plane.r)
    composed = ComposedTau(
        tau=np.zeros(drawing.shape, dtype=np.float64),
        ap_weighted=np.zeros(drawing.shape, dtype=np.float64),
        ap_weight=np.zeros(drawing.shape, dtype=np.float64),
        placed=[],
        margin=_footprint_margin(plane, drawing, mu),
    )
    height_to_radius, height_per_radius = drawing.projection.height_shift()
    for index, feature in enumerate(features):
        item = place_feature(
            feature,
            grid=drawing.grid,
            km_per_pixel=drawing.km_per_pixel,
            height_to_radius=height_to_radius,
            height_per_radius=height_per_radius,
            margin=composed.margin,
            spokes_seed=feature_spokes_seed(spokes_seed, index) if _draws_spokes(feature) else 0,
        )
        composed.placed.append(item)
        slices = reach.box(item.hi)
        if slices is None:
            continue
        box_v, sub_u = slices
        # The box is evaluated a strip of rows at a time, which keeps each strip's
        # temporaries small (see GRID_STRIP_ROWS).  Every pixel is evaluated on its own,
        # so the maps and the set of boundary crossings are the same as from one pass
        # over the box; the crossings are sorted by pixel and offset before use.
        for strip_start in range(box_v.start, box_v.stop, GRID_STRIP_ROWS):
            sub_v = slice(strip_start, min(strip_start + GRID_STRIP_ROWS, box_v.stop))
            _compose_strip(composed, item, drawing, plane, (sub_v, sub_u), phase_angle=phase_angle)
    return composed


def _draws_spokes(feature: RingFeatureEntry) -> bool:
    """Whether a feature's structure has a spoke field, drawn from a seed."""
    structure = feature.structure
    return (
        structure is not None
        and structure.azimuthal is not None
        and (structure.azimuthal.spokes is not None)
    )


def _strip_selection(
    item: PlacedFeature,
    drawing: RingDrawing,
    plane: RingPlane,
    box: tuple[slice, slice],
    margin: float,
) -> NDArrayBoolType:
    """Select the pixels of a strip of a feature's box that the feature can reach.

    Parameters:
        item: The placed feature.
        drawing: The ring system's placement on the render grid.
        plane: The plane's coordinates at each pixel.
        box: The strip's row and column slices.
        margin: The footprint's radial reach.

    Returns:
        A boolean array over the strip, True where the feature is evaluated.
    """
    sub_v, sub_u = box
    r_sub = plane.r[sub_v, sub_u]
    sel = (r_sub >= item.lo) & (r_sub <= item.hi)
    if drawing.projection.perspective:
        # A pixel above the horizon sees past the ring plane; its radius is
        # infinite, which an outward edge's unbounded band would take in.
        sel &= np.isfinite(r_sub)
    else:
        # The footprint margin lets a pixel whose center lies beyond the feature
        # take part, since its footprint may reach in.  Along a nearly edge-on
        # plane the margin is far wider than the plane, and the footprint reaches
        # the feature only if the pixel itself lies within the feature's radius.
        floor = pixel_floor_radius(sub_v, sub_u, drawing.center_v, drawing.center_u)
        sel &= floor <= item.hi - margin
    return sel


def _compose_strip(
    composed: ComposedTau,
    item: PlacedFeature,
    drawing: RingDrawing,
    plane: RingPlane,
    box: tuple[slice, slice],
    *,
    phase_angle: float,
) -> None:
    """Add one feature's tau and boundaries over a strip of its bounding box.

    Parameters:
        composed: The composition being built; updated in place.
        item: The placed feature.
        drawing: The ring system's placement on the render grid.
        plane: The plane's coordinates at each pixel.
        box: The strip's row and column slices.
        phase_angle: The phase angle in radians.
    """
    sub_v, sub_u = box
    sel = _strip_selection(item, drawing, plane, box, composed.margin)
    if not bool(np.any(sel)):
        return
    r_sel = plane.r[sub_v, sub_u][sel]
    lam_sel = plane.lam[sub_v, sub_u][sel]
    bounds = feature_boundaries(
        item.orbit,
        item.outer_orbit,
        lam_sel,
        epoch=drawing.epoch,
        time=drawing.time,
        structure=item.structure,
    )
    accumulate_feature(
        item,
        feature_tau(item.layout, r_sel, bounds),
        brightness=None if item.brightness is None else item.brightness(r=r_sel, lam=lam_sel),
        tau=composed.tau[sub_v, sub_u],
        ap_weighted=composed.ap_weighted[sub_v, sub_u],
        ap_weight=composed.ap_weight[sub_v, sub_u],
        sel=sel,
        phase_angle=phase_angle,
    )
    breakpoints = feature_breakpoint_radii(item.layout, bounds)
    band = feature_sloped_band(item.layout, bounds)
    if not breakpoints and band is None:
        # A density wave has neither, and it reaches over most of the frame.
        return
    scale_sel = plane.radial_scale[sub_v, sub_u][sel]
    index = BoxIndex(sel=sel, sub_v=sub_v, sub_u=sub_u, size_u=drawing.shape[1])
    _note_breakpoints(
        composed,
        breakpoints,
        _feature_width(item, bounds, r_sel),
        r_sel,
        scale_sel,
        index,
        drawing,
    )
    if band is not None:
        # A ramp's optical depth changes across every pixel its band overlaps,
        # so each such pixel is integrated along its footprint.
        if composed.slopes is None:
            composed.slopes = SlopeMap.empty(drawing.shape)
        composed.slopes.add(
            band,
            r=r_sel,
            radial_scale=scale_sel,
            sel=sel,
            sub_v=sub_v,
            sub_u=sub_u,
            flat_of=index.flat,
            margin=composed.margin,
        )


def _feature_width(
    item: PlacedFeature, bounds: FeatureBoundaries, r_sel: NDArrayFloatType
) -> NDArrayFloatType:
    """The width of the feature at each selected pixel, which its boundaries' coverage
    is measured against.

    Parameters:
        item: The placed feature.
        bounds: The feature's boundaries at the selected pixels.
        r_sel: The selected pixels' center radii.

    Returns:
        The width per selected pixel; infinite for a feature without one.
    """
    if bounds.outer is not None:
        width: NDArrayFloatType = bounds.outer - bounds.inner
        return width
    return np.full(r_sel.shape, np.inf if item.layout.width is None else item.layout.width)


def _note_breakpoints(
    composed: ComposedTau,
    breakpoints: list[NDArrayFloatType],
    feature_width: NDArrayFloatType,
    r_sel: NDArrayFloatType,
    scale_sel: NDArrayFloatType,
    index: BoxIndex,
    drawing: RingDrawing,
) -> None:
    """Record the pixels each boundary can reach, with its offset from their centers.

    Parameters:
        composed: The composition being built; updated in place.
        breakpoints: The radius of each boundary at the selected pixels.
        feature_width: The feature's width at the selected pixels.
        r_sel: The selected pixels' center radii.
        scale_sel: The selected pixels' ring-plane radial distance per pixel.
        index: Converts a mask over the selected pixels to flat grid indices.
        drawing: The ring system's placement on the render grid.
    """
    reached = composed._reached
    perspective = drawing.projection.perspective
    for r_break in breakpoints:
        offset = (r_break - r_sel) / scale_sel
        near = (offset > -CANDIDATE_REACH_PX) & (r_break - r_sel < composed.margin)
        allowed = np.ones(near.shape, dtype=np.bool_)
        if perspective:
            # The scale is the slope of the radius at the pixel center.  Where
            # the footprint reaches past the ring center the radius is not
            # linear across it, and the slope cannot tell where a boundary
            # lies; those pixels lie beside the horizon, far from the rings.  A
            # footprint whose half reaches at most the camera's distance or one
            # ring-plane pixel is not one of them.
            half_reach = FOOTPRINT_HALF_WIDTH_PX * scale_sel
            assert drawing.projection.distance is not None
            allowed = half_reach <= np.maximum(r_sel, max(drawing.projection.distance, 1.0))
        if bool(np.any(near)):
            reached.pixels.append(index.flat(near))
            reached.offsets.append(offset[near])
            reached.allowed.append(allowed[near])
            reached.widths.append(feature_width[near])


def find_crossings(composed: ComposedTau, drawing: RingDrawing, plane: RingPlane) -> Crossings:
    """Find the pixels integrated over their squares and the boundaries that cut pixels.

    A pixel whose radius curves across its square too much for a straight footprint is
    integrated over its square, and its footprint reaches the boundaries and ramp
    bands the square does.  The ramp bands the composition kept are resolved against
    those pixels here.

    Parameters:
        composed: The composition; its ramp bands are resolved in place.
        drawing: The ring system's placement on the render grid.
        plane: The plane's coordinates at each pixel.

    Returns:
        The curved pixels and the boundaries inside the footprints.
    """
    reached = composed._reached
    slopes = composed.slopes
    kept = [] if slopes is None else slopes.pending
    curved = find_curved_pixels(
        plane.r,
        plane.radial_scale,
        _concat_int(reached.pixels + [b.pixels for b in kept]),
        _concat_float(reached.widths + [b.width for b in kept]),
        exact_radius=exact_radius_of(drawing),
    )
    if slopes is not None:
        slopes.resolve(curved)
    pixels_reached = _concat_int(reached.pixels)
    offsets_reached = _concat_float(reached.offsets)
    span_start, span_end = curved.span(pixels_reached)
    inside = (offsets_reached > span_start) & (offsets_reached < span_end)
    inside &= np.concatenate(reached.allowed) if reached.allowed else inside
    return Crossings(curved=curved, pixels=pixels_reached[inside], offsets=offsets_reached[inside])


def split_footprints(
    composed: ComposedTau,
    crossings: Crossings,
    moonlets: list[RingMoonlet],
    drawing: RingDrawing,
    plane: RingPlane,
) -> SlopedSplit:
    """Sort the sloped pixels by how they are integrated, then clip the composed tau.

    The split reads the summed tau before it clips at zero; the composed tau is clipped
    once the split is made.

    Parameters:
        composed: The composition; its tau is clipped at zero in place.
        crossings: The boundaries inside the footprints and the curved pixels.
        moonlets: The scene's moonlets.
        drawing: The ring system's placement on the render grid.
        plane: The plane's coordinates at each pixel.

    Returns:
        The sloped pixels, sorted.
    """
    split = split_sloped_pixels(
        composed.slopes,
        crossings.pixels,
        composed.placed,
        moonlets,
        grid=RingGrid(r=plane.r, lam=plane.lam, radial_scale=plane.radial_scale),
        unclipped_tau=composed.tau,
        render_grid=drawing.grid,
        km_per_pixel=drawing.km_per_pixel,
        curved=crossings.curved,
        epoch=drawing.epoch,
        time=drawing.time,
    )
    np.clip(composed.tau, 0.0, None, out=composed.tau)
    return split


def apply_propellers(
    composed: ComposedTau,
    moonlets: list[RingMoonlet],
    drawing: RingDrawing,
    plane: RingPlane,
) -> None:
    """Scale the composed tau by each propeller's lobes.

    Like the radial features, each propeller is evaluated only inside its radial
    annulus: beyond the Gaussian-underflow reach both lobes are bitwise 0.0, the factor
    is exactly 1.0, and multiplying by it is the identity, so the bounding changes cost,
    never values.

    Parameters:
        composed: The composition; its tau is scaled in place.
        moonlets: The scene's moonlets.
        drawing: The ring system's placement on the render grid.
        plane: The plane's coordinates at each pixel.
    """
    reach = RadialReach.of(plane.r)
    for moonlet in moonlets:
        propeller = moonlet.propeller
        if propeller is None:
            continue
        a_m, extent = propeller_radial_reach(
            moonlet, propeller, grid=drawing.grid, km_per_pixel=drawing.km_per_pixel
        )
        slices = reach.box(a_m + extent)
        if slices is None:
            continue
        sub_v, sub_u = slices
        r_sub = plane.r[sub_v, sub_u]
        sel = (r_sub >= a_m - extent) & (r_sub <= a_m + extent)
        if not bool(np.any(sel)):
            continue
        factor = propeller_tau_factor(
            moonlet,
            propeller,
            r=r_sub[sel],
            lam=plane.lam[sub_v, sub_u][sel],
            grid=drawing.grid,
            km_per_pixel=drawing.km_per_pixel,
        )
        tau_view = composed.tau[sub_v, sub_u]
        tau_view[sel] = tau_view[sel] * factor
