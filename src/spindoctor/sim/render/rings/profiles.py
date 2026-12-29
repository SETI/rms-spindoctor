"""Radial optical-depth profiles of the ring features and the pixel footprint.

A ring feature's optical depth is a function of ring-plane radius.  The image-side
renderer evaluates it with sharp boundaries and integrates each pixel across them.
Where a boundary cuts through a pixel, the pixel mixes the two sides, weighted by how
much of the pixel lies on each.  The brightness and transmission are computed for each
side at its full optical depth and then mixed.  Scaling the optical depth by the
covered fraction instead would make the mixed pixel too bright, because brightness
levels off as optical depth grows.

The pixel footprint is a radial segment one render-grid pixel long, centered on the
pixel center: offsets ``s`` from -0.5 to 0.5 in render-grid pixels, at ring-plane radius
``r + s * radial_scale``, where ``radial_scale`` is the ring-plane radial distance per
image pixel there.  This is the one-pixel linear coverage ramp: a single boundary at
offset ``s_b`` leaves ``0.5 + s_b`` of the pixel on its inner side.  Where a boundary
falls inside the footprint, the footprint is cut into segments at every boundary
inside it, and :mod:`spindoctor.sim.render.rings.footprint` integrates each segment.
A pixel that a ramp's band overlaps is integrated too, as one segment if no boundary
falls inside it.  Any other pixel is evaluated at its center.  On an oversampled grid
the box downsample then averages the render-grid pixels into each detector pixel, so a
boundary is integrated over exactly one detector pixel.

A feature's arc and clumps (:class:`FeatureStructure`) weight its optical depth by
longitude.  :func:`feature_boundaries` computes the weight alongside the orbit radii, and
:func:`feature_tau` and :func:`feature_sloped_band` multiply by it.  A ramp's slope
across a pixel therefore scales with its tau.

Each function here reads a feature's radial layout
(:func:`spindoctor.sim.shared.ring_layout.ring_feature_layout`), built at the
oversampling factor, which tells the kinds apart and scales their shape keys to the
render grid.  Profiles by kind, in render-grid ring-plane units (``r_e`` is the
feature's orbit radius at the pixel's longitude, ``r_o`` the orbit radius widened by
``width_km``):

- ``ringlet`` and ``gap``: ``tau`` for ``r_e <= r <= r_o``; both ends are sharp.  The
  caller subtracts a gap's profile from the features under it.
- ``edge``: ``tau`` for ``r <= r_e`` (``side: 'in'``) or ``r >= r_e``
  (``side: 'out'``); the step is sharp.
- ``ramp``: linear from ``r_e`` to ``r_e + w``, rising from 0 to ``tau``
  (``side: 'out'``) or falling from ``tau`` to 0 (``side: 'in'``), and zero inward of
  ``r_e``.  An outward ramp holds ``tau`` from ``r_e + w`` to ``r_o`` and drops to 0
  there; an inward ramp stays at 0 outward of ``r_e + w``.  On a circular orbit
  ``r_o = r_e + w``; on an eccentric one the widened orbit is not exactly ``w`` out, so
  an outward ramp levels off before ``r_o`` or is cut short by it.  The step at
  ``r_e`` (inward), the step at ``r_o`` (outward), and the bends at both ends of the
  linear part are all boundaries.
- ``wave``: ``tau * exp(-x / damping) * sin(2 * pi * x / wavelength)`` for
  ``x = r - r_e >= 0``, and zero inward of the launch radius.  It is continuous, so it
  has no sharp boundary.
- ``envelope``: ``tau * exp(-x**2 / (2 * sigma**2))`` for ``x = r - r_e`` (a Gaussian of
  full width at half maximum ``2 * sqrt(2 * ln 2) * sigma``, cut to exactly zero past 8
  sigma), or ``tau`` times a table of relative optical depth interpolated linearly in
  ``x`` and zero outside the table.  The footprint integration does not cut a pixel
  anywhere in a Gaussian, so each pixel reads it at its center.  A table jumps in two
  places, and each is a boundary.  One is the two samples of a stretch of at most
  :data:`~spindoctor.sim.shared.ring_layout.ENVELOPE_STEP_KM` across which the level
  changes.  The other is each end of the table above zero.  A pixel cut by any boundary
  reads a table at the points of its footprint, like the other kinds.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import numpy as np

from spindoctor.sim.shared.inplace import result_array, ufunc_result
from spindoctor.sim.shared.ring import RingOrbit, compute_orbit_radii
from spindoctor.sim.shared.ring_layout import (
    ENVELOPE_GAUSSIAN_SIGMAS,
    RingFeatureLayout,
    RingProfile,
    RingRadius,
)
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType, NDArrayIntType

__all__ = [
    'FOOTPRINT_HALF_WIDTH_PX',
    'FeatureBoundaries',
    'FeatureClump',
    'FeatureStructure',
    'FootprintCells',
    'SlopedBand',
    'feature_boundaries',
    'feature_breakpoint_radii',
    'feature_sloped_band',
    'feature_tau',
    'footprint_cells',
]

FOOTPRINT_HALF_WIDTH_PX: float = 0.5
"""Half the length of a pixel's radial footprint, in render-grid pixels."""


@dataclass(frozen=True)
class FeatureClump:
    """A Gaussian gain in a feature's optical depth at one longitude.

    Parameters:
        lam: The longitude of the center, in radians.
        sigma: The Gaussian's standard deviation in longitude, in radians.
        gain: The fractional gain in optical depth at the center.
    """

    lam: float
    sigma: float
    gain: float


@dataclass(frozen=True)
class FeatureStructure:
    """How a feature's optical depth varies around the ring: an arc and clumps.

    The weight at a longitude multiplies the feature's optical depth.  Inside the arc the
    weight is 1, less a raised-cosine taper of ``taper`` radians at each end; outside the
    arc it is 0.  The clumps then multiply it by one plus the sum of each clump's gain times its
    Gaussian.  The gains add before they scale the optical depth, so two coincident clumps of
    gain 1 give a factor of 3.  The weight never goes below 0.

    Parameters:
        arc_start: The longitude where the arc begins, in radians, or None for the whole
            ring.
        arc_span: The prograde length of the arc, in radians.
        taper: The length of the taper at each end of the arc, in radians.
        clumps: The feature's clumps.
    """

    arc_start: float | None = None
    arc_span: float = 2.0 * math.pi
    taper: float = 0.0
    clumps: tuple[FeatureClump, ...] = ()

    def weight(self, lam: NDArrayFloatType) -> NDArrayFloatType:
        """Return the optical-depth weight at longitudes ``lam``.

        Parameters:
            lam: Ring-plane longitudes from the ascending node, in radians.

        Returns:
            The weight at each longitude.
        """
        weight = np.ones(np.shape(lam), dtype=np.float64)
        if self.arc_start is not None:
            along = np.mod(lam - self.arc_start, 2.0 * math.pi)
            inside = along <= self.arc_span
            weight = inside.astype(np.float64)
            if self.taper > 0.0:
                ramp = np.clip(np.minimum(along, self.arc_span - along) / self.taper, 0.0, 1.0)
                weight *= 0.5 * (1.0 - np.cos(math.pi * ramp))
        if self.clumps:
            gain = np.zeros_like(weight)
            for clump in self.clumps:
                dlam = np.mod(lam - clump.lam + math.pi, 2.0 * math.pi) - math.pi
                gain += clump.gain * np.exp(-0.5 * (dlam / clump.sigma) ** 2)
            weight *= np.clip(1.0 + gain, 0.0, None)
        return weight

    @property
    def varies_tau(self) -> bool:
        """Whether the structure changes the optical depth: it has an arc or a clump."""
        return self.arc_start is not None or bool(self.clumps)


@dataclass(frozen=True)
class FeatureBoundaries:
    """A feature's orbit radii at a set of longitudes.

    Parameters:
        inner: The orbit radius ``r_e`` at each longitude.
        outer: The radius of a band's outer edge at each longitude, or None for the
            kinds without a band (``edge`` and ``wave``).
        weight: The arc and clump factor on the feature's optical depth at each longitude,
            or None for a feature that is uniform around the ring.
    """

    inner: NDArrayFloatType
    outer: NDArrayFloatType | None
    weight: NDArrayFloatType | None = None


@dataclass(frozen=True)
class FootprintCells:
    """The pieces of the integrated pixels' footprints.

    Parameters:
        pixels: The flat grid indices of the integrated pixels, sorted and unique: each
            has a boundary inside its footprint or lies across a ramp's band.
        slot: For each cell, the index into ``pixels`` of its pixel.
        lo: For each cell, where it starts, in render-grid pixels from the pixel center.
        length: For each cell, its length as a radial interval in render-grid pixels.  The
            lengths of a pixel sum to 1 for a straight footprint, and to the width of
            its span for a pixel integrated over its square.
        linear: For each cell, whether the optical depth changes along it.  Such a
            cell lies in a pixel that a ramp's band overlaps; every other cell has a
            constant optical depth.
    """

    pixels: NDArrayIntType
    slot: NDArrayIntType
    lo: NDArrayFloatType
    length: NDArrayFloatType
    linear: NDArrayBoolType


def feature_boundaries(
    orbit: RingOrbit,
    outer_orbit: RingOrbit | None,
    lam: NDArrayFloatType,
    *,
    epoch: float,
    time: float,
    structure: FeatureStructure | None = None,
) -> FeatureBoundaries:
    """Return a feature's orbit radii at ring-plane longitudes ``lam``.

    Parameters:
        orbit: The feature's orbit, scaled to the render grid.
        outer_orbit: The orbit of a band's outer edge
            (:func:`~spindoctor.sim.shared.ring_layout.band_outer_orbit`), scaled to the
            render grid, or None for a kind without a band.
        lam: Ring-plane longitudes from the ascending node, in radians.
        epoch: Ring epoch in TDB seconds.
        time: Scene time in TDB seconds.
        structure: The feature's arc and clumps, or None for a feature that is uniform
            around the ring.

    Returns:
        The radii, in render-grid ring-plane units, and the optical-depth weight.
    """
    inner = compute_orbit_radii(lam, orbit, epoch=epoch, time=time)
    outer: NDArrayFloatType | None = None
    if outer_orbit is not None:
        outer = compute_orbit_radii(lam, outer_orbit, epoch=epoch, time=time)
    weight = None if structure is None or not structure.varies_tau else structure.weight(lam)
    return FeatureBoundaries(inner=inner, outer=outer, weight=weight)


def _outer(bounds: FeatureBoundaries) -> NDArrayFloatType:
    """Return the widened radii of a banded kind."""
    if bounds.outer is None:
        raise ValueError('a banded ring feature needs its outer radii')
    return bounds.outer


def _width(layout: RingFeatureLayout) -> float:
    """Return the width of a banded kind."""
    if layout.width is None:
        raise ValueError('a banded ring feature needs its width')
    return layout.width


def _radius(
    name: RingRadius, layout: RingFeatureLayout, bounds: FeatureBoundaries
) -> NDArrayFloatType:
    """Return one of a feature's radii at each longitude of ``bounds``."""
    if name == 'orbit':
        return bounds.inner
    if name == 'widened':
        return _outer(bounds)
    end: NDArrayFloatType = bounds.inner + _width(layout)
    return end


def _band_tau(
    layout: RingFeatureLayout, r: NDArrayFloatType, bounds: FeatureBoundaries
) -> NDArrayFloatType:
    """Return a band's optical depth: ``tau`` from the orbit to the widened orbit."""
    inside = (r >= bounds.inner) & (r <= _outer(bounds))
    return cast(NDArrayFloatType, np.where(inside, layout.tau, 0.0))


def _step_tau(
    layout: RingFeatureLayout, r: NDArrayFloatType, bounds: FeatureBoundaries
) -> NDArrayFloatType:
    """Return an edge's optical depth: ``tau`` on its side of the orbit."""
    inside = (r <= bounds.inner) if layout.side == 'in' else (r >= bounds.inner)
    return cast(NDArrayFloatType, np.where(inside, layout.tau, 0.0))


def _ramp_tau(
    layout: RingFeatureLayout, r: NDArrayFloatType, bounds: FeatureBoundaries
) -> NDArrayFloatType:
    """Return a ramp's optical depth: linear across its band, sharp at its ``tau`` end."""
    tau = layout.tau
    r_edge = bounds.inner
    x = np.clip((r - r_edge) / _width(layout), 0.0, 1.0)
    if layout.side == 'out':
        return cast(NDArrayFloatType, np.where(r <= _outer(bounds), tau * x, 0.0))
    return cast(NDArrayFloatType, np.where(r >= r_edge, tau * (1.0 - x), 0.0))


def _wave_tau(
    layout: RingFeatureLayout, r: NDArrayFloatType, bounds: FeatureBoundaries
) -> NDArrayFloatType:
    """Return a density wave's optical depth: a damped sinusoid outward of its launch."""
    if layout.wave is None:
        raise ValueError('a density wave needs its wave shape')
    r_edge = bounds.inner
    # Clipping x at zero makes the profile exactly zero inward of the launch
    # radius (sin(0) = 0) and keeps the envelope from growing without bound there.
    x = np.subtract(r, r_edge, out=result_array(r, r_edge))
    np.clip(x, 0.0, None, out=x)
    # tau * exp(-x / damping) * sin(2 * pi * x / wavelength), built in place: a
    # wave train reaches over most of an oversampled frame, where each fresh
    # temporary costs more than its arithmetic.  Every step is the IEEE operation
    # of that expression, so the profile is unchanged to the last bit.
    envelope = np.negative(x, out=np.empty_like(x))
    envelope /= layout.wave.damping
    np.exp(envelope, out=envelope)
    envelope *= layout.tau
    x *= 2.0 * math.pi
    x /= layout.wave.wavelength
    np.sin(x, out=x)
    envelope *= x
    return ufunc_result(envelope)


def _envelope_tau(
    layout: RingFeatureLayout, r: NDArrayFloatType, bounds: FeatureBoundaries
) -> NDArrayFloatType:
    """Return a smooth envelope's optical depth: a Gaussian or a table about the orbit."""
    envelope = layout.envelope
    if envelope is None:
        raise ValueError('a smooth envelope needs its shape')
    x = cast(NDArrayFloatType, r - bounds.inner)
    if envelope.sigma is None:
        # Zero outside the listed offsets, so an envelope that ends above zero is cut.
        shape = np.interp(x, envelope.offsets, envelope.levels, left=0.0, right=0.0)
        return cast(NDArrayFloatType, layout.tau * shape)
    z = x / envelope.sigma
    gauss = np.exp(-0.5 * z * z)
    inside = np.abs(z) <= ENVELOPE_GAUSSIAN_SIGMAS
    return cast(NDArrayFloatType, np.where(inside, layout.tau * gauss, 0.0))


# One profile function per profile form, so that the kinds are told apart only by the
# layout's builder table.
_PROFILE_TAU: dict[
    RingProfile,
    Callable[[RingFeatureLayout, NDArrayFloatType, FeatureBoundaries], NDArrayFloatType],
] = {
    'band': _band_tau,
    'step': _step_tau,
    'ramp': _ramp_tau,
    'wave': _wave_tau,
    'envelope': _envelope_tau,
}


def feature_tau(
    layout: RingFeatureLayout, r: NDArrayFloatType, bounds: FeatureBoundaries
) -> NDArrayFloatType:
    """Return one feature's optical depth at radii ``r``, with sharp boundaries.

    Only the ``wave`` kind returns negative values.  A ``gap``'s optical depth is
    positive here and subtracted by the caller.

    Parameters:
        layout: The feature's radial layout, in render-grid units.
        r: Ring-plane radii in render-grid units, one for each entry of ``bounds``.
        bounds: The feature's orbit radii and optical-depth weight at the longitudes of
            ``r``.

    Returns:
        The optical depth at each radius, times the weight.
    """
    tau = _PROFILE_TAU[layout.profile](layout, r, bounds)
    if bounds.weight is None:
        return tau
    return cast(NDArrayFloatType, tau * bounds.weight)


def feature_breakpoint_radii(
    layout: RingFeatureLayout, bounds: FeatureBoundaries
) -> list[NDArrayFloatType]:
    """Return the radii where a feature's optical depth steps or bends.

    A ramp changes linearly from its orbit radius to one width outward of it.  On an
    eccentric orbit the widened orbit that bounds an outward ramp does not sit exactly
    one width out, so an outward ramp either levels off at full tau before its outer
    boundary or is cut short by it, and an inward ramp ignores it.

    Parameters:
        layout: The feature's radial layout, in render-grid units.
        bounds: The feature's orbit radii.

    Returns:
        One array of radii per boundary: both ends of a ringlet or gap; the orbit
        radius, the end of the linear part, and (outward) the outer boundary of a ramp;
        the step of an edge; each of a tabulated envelope's ``steps``, offset from the
        orbit radius; and none for a wave or a Gaussian envelope.
    """
    radii = [_radius(name, layout, bounds) for name in layout.breakpoints]
    if layout.envelope is not None:
        radii.extend(bounds.inner + offset for offset in layout.envelope.steps)
    return radii


@dataclass(frozen=True)
class SlopedBand:
    """Where a ramp's optical depth changes with radius, and how fast.

    Parameters:
        inner: The band's inner radius at each longitude.
        outer: The band's outer radius at each longitude: where the ramp's linear part
            ends, or an outward ramp's outer boundary if that comes first.
        rate: The change in optical depth per render-grid ring-plane unit of radius:
            positive for a ramp that rises outward, negative for one that falls.  A ramp
            with an arc or clumps has a rate at each longitude, scaled by the weight.
    """

    inner: NDArrayFloatType
    outer: NDArrayFloatType
    rate: float | NDArrayFloatType


def feature_sloped_band(layout: RingFeatureLayout, bounds: FeatureBoundaries) -> SlopedBand | None:
    """Return the band in which a feature's optical depth changes with radius.

    Parameters:
        layout: The feature's radial layout, in render-grid units.
        bounds: The feature's orbit radii.

    Returns:
        A ramp's band, or None for the other kinds.  A ringlet, gap, or edge is
        constant between its boundaries, and a wave is point sampled.
    """
    slope = layout.slope
    if slope is None:
        return None
    linear_end = _radius('linear_end', layout, bounds)
    rate: float | NDArrayFloatType = slope.rate
    if bounds.weight is not None:
        rate = slope.rate * bounds.weight
    if slope.capped:
        return SlopedBand(
            inner=bounds.inner,
            outer=cast(NDArrayFloatType, np.minimum(linear_end, _outer(bounds))),
            rate=rate,
        )
    return SlopedBand(inner=bounds.inner, outer=linear_end, rate=rate)


def _straight_span(pixels: NDArrayIntType) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Return the straight footprint's start and end for each pixel."""
    half = FOOTPRINT_HALF_WIDTH_PX
    return np.full(pixels.size, -half), np.full(pixels.size, half)


def footprint_cells(
    pixels: NDArrayIntType,
    offsets: NDArrayFloatType,
    *,
    sloped_pixels: NDArrayIntType,
    curved_pixels: NDArrayIntType,
    curved_cells: NDArrayIntType,
    span: Callable[[NDArrayIntType], tuple[NDArrayFloatType, NDArrayFloatType]] | None = None,
) -> FootprintCells:
    """Cut pixel footprints at the boundaries inside them.

    Each pixel's footprint runs from -0.5 to 0.5 footprints from its center, or over the
    ``span`` it is given.  The boundaries listed for a pixel split it into segments, and a
    segment of zero length is dropped.  Each segment is one cell, except in a curved
    pixel, where it is cut into that pixel's ``curved_cells`` equal cells.  A cell in a
    sloped pixel is linear.

    Parameters:
        pixels: The flat grid index of each boundary crossing; a pixel appears once for
            every boundary inside its footprint.
        offsets: The offset of each crossing from its pixel center, in render-grid
            pixels, strictly inside the pixel's footprint: between -0.5 and 0.5, or
            between the ends of the pixel's ``span``.
        sloped_pixels: The flat grid index of each pixel a ramp's band overlaps, in any
            order and with repeats.
        curved_pixels: The sloped pixels whose optical depth also curves, because a
            propeller or a density wave reaches them; sorted and unique.
        curved_cells: For each curved pixel, how many cells each of its segments is cut
            into.
        span: For flat grid indices, where each footprint starts and ends in footprints
            from its pixel center, or None for every footprint to run from -0.5 to 0.5.

    Returns:
        The cells.
    """
    order = np.lexsort((offsets, pixels))
    cut_pixels = pixels[order]
    cut_offsets = offsets[order]
    # Each crossing ends the segment that starts at the previous crossing of its pixel,
    # or at -0.5 for a pixel's first crossing; each pixel's last crossing also starts
    # a segment that runs to 0.5.  A sloped pixel that no boundary crosses is one
    # segment from -0.5 to 0.5.
    run_start = np.ones(cut_pixels.size, dtype=np.bool_)
    run_start[1:] = cut_pixels[1:] != cut_pixels[:-1]
    run_end = np.ones(cut_pixels.size, dtype=np.bool_)
    run_end[:-1] = run_start[1:]
    previous = np.empty_like(cut_offsets)
    previous[1:] = cut_offsets[:-1]
    bounds = _straight_span if span is None else span
    start_of, end_of = bounds(cut_pixels)
    previous[run_start] = start_of[run_start]
    cut_unique = cut_pixels[run_start]
    sloped_unique = np.unique(sloped_pixels)
    uncut = sloped_unique
    if uncut.size:
        found = np.searchsorted(cut_unique, uncut)
        hit = found < cut_unique.size
        hit[hit] = cut_unique[found[hit]] == uncut[hit]
        uncut = uncut[~hit]
    uncut_start, uncut_end = bounds(uncut)
    seg_pixels = np.concatenate([cut_pixels, cut_pixels[run_end], uncut])
    lo = np.concatenate([previous, cut_offsets[run_end], uncut_start])
    hi = np.concatenate([cut_offsets, end_of[run_end], uncut_end])
    length = hi - lo
    keep = length > 0.0
    lo = lo[keep]
    length = length[keep]
    unique = np.union1d(cut_unique, uncut) if uncut.size else cut_unique
    seg_slot = np.searchsorted(unique, seg_pixels[keep])

    is_sloped = np.zeros(unique.size, dtype=np.bool_)
    is_sloped[np.searchsorted(unique, sloped_unique)] = True
    per_pixel = np.ones(unique.size, dtype=np.int64)
    per_pixel[np.searchsorted(unique, curved_pixels)] = curved_cells
    count = per_pixel[seg_slot]
    segment = np.repeat(np.arange(lo.size), count)
    within = np.arange(segment.size) - (np.cumsum(count) - count)[segment]
    cell_length = length[segment] / count[segment]
    return FootprintCells(
        pixels=unique,
        slot=cast(NDArrayIntType, seg_slot[segment]),
        lo=cast(NDArrayFloatType, lo[segment] + within * cell_length),
        length=cast(NDArrayFloatType, cell_length),
        linear=cast(NDArrayBoolType, is_sloped[seg_slot][segment]),
    )
