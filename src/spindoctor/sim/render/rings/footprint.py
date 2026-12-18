"""Integration of ring pixels along their radial footprints.

The renderer first evaluates every pixel at its center.  A pixel that a feature boundary
cuts, or that a ramp's band overlaps, is then integrated along its footprint (see
:mod:`spindoctor.sim.render.rings.profiles`), which is cut into cells at every
boundary inside it.

- A cell of constant optical depth is evaluated once, at its midpoint, with the point
  forms of :mod:`spindoctor.sim.render.rings.photometry`, and weighted by its length.
- In a pixel that a ramp's band overlaps, the optical depth changes linearly along each
  cell, because every place the profile steps or bends is a cell boundary.  The cell is
  evaluated at its quarter and three-quarter points, which fixes the line, and its
  emission and transmission are integrated exactly with the closed-form means.  Where
  a gap or a wave's negative lobe pulls the summed optical depth below zero inside the
  cell, the line is split where it crosses zero, and the part below is empty.  The
  cost does not depend on how steep the ramp is.
- Where a propeller or a density wave also reaches such a pixel, the optical depth
  curves, and each segment is cut into equal cells, each integrated the same way.  The
  integral of the curve is then approximate.  A propeller's pixels take
  :data:`CURVED_CELLS` cells per segment.  A wave's pixels take as few as keep the
  line's departure from the curve under :data:`WAVE_SAG_TOLERANCE`, so a wave whose
  bend across a pixel is slight costs little more than a ramp alone.

A pixel whose radius curves across its square (:mod:`spindoctor.sim.render.rings.curved`)
has its footprint run from the smallest radius in the square to the largest, and each
cell is weighed by the fraction of the square at the cell's radii instead of by its
length.  Such a pixel that a ramp overlaps takes :data:`CURVED_CELLS` cells per segment,
because its cells weigh unequally.

The ``A/4 * P`` factor of a linear cell is the tau-weighted mean at the cell's midpoint,
which is exact unless features of different albedo or phase asymmetry overlap there.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import cast

import numpy as np

from spindoctor.sim.render.rings.clutter import propeller_radial_reach, propeller_tau_factor
from spindoctor.sim.render.rings.curved import CANDIDATE_REACH_PX, CurvedPixels
from spindoctor.sim.render.rings.photometry import (
    RingPhotometry,
    feature_phase,
    ring_multiple_scattering,
    ring_reflection_factor,
    ring_reflection_mean,
    ring_transmission_mean,
)
from spindoctor.sim.render.rings.profiles import (
    FOOTPRINT_HALF_WIDTH_PX,
    FeatureStructure,
    FootprintCells,
    SlopedBand,
    feature_boundaries,
    feature_tau,
    footprint_cells,
)
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.truth_ring import (
    RingFeatureEntry,
    RingMoonlet,
)
from spindoctor.sim.shared.ring import RingOrbit
from spindoctor.sim.shared.ring_layout import WAVE_UNDERFLOW_DAMPINGS, RingFeatureLayout
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType, NDArrayIntType

__all__ = [
    'CURVED_CELLS',
    'WAVE_SAG_TOLERANCE',
    'DepthShare',
    'PlacedFeature',
    'RingGrid',
    'SlopeMap',
    'SlopedSplit',
    'accumulate_feature',
    'integrate_footprints',
    'integrate_linear_pixels',
    'split_sloped_pixels',
    'wave_with_shared_troughs',
]

CURVED_CELLS: int = 32
"""The most cells a footprint segment is cut into where its optical depth curves."""

WAVE_SAG_TOLERANCE: float = 1.0e-5
"""The largest departure of a wave's optical depth from a line across one cell.

A wave's pixels take the fewest cells, up to :data:`CURVED_CELLS`, that keep the
curve's sag from its chord under this, in optical depth.  The tolerance is a target:
where the cap is reached, as for a wave with a short wavelength and little damping near
its launch, the sag can exceed it.
"""

# The most pixels integrated directly at once.
_LINEAR_CHUNK: int = 1 << 20
# About the most cells integrated at once on the cell path; a batch holds whole pixels,
# so it can exceed this by one pixel's cells.
_CELL_BATCH: int = 1 << 20

# How many damping lengths downstream of its launch radius a density wave still
# counts as curving the optical depth of a ramp it overlaps.
_WAVE_CURVED_DAMPINGS: float = 40.0


class DepthShare:
    """The share of a gap's optical depth that a plane gives up, and where the share steps.

    The share changes sharply at the boundaries of the material that the planes carry under
    the gap.  A pixel that such a boundary cuts takes the share of each of its pieces.

    Parameters:
        share: The share at ring-plane radii and longitudes, as keywords ``r`` and ``lam``, in
            render-grid units and radians.
        edges: The radii of the carrying features' boundaries at ring-plane longitudes.
        carried: The optical depth that the plane holds at ring-plane radii and longitudes, as
            keywords ``r`` and ``lam``, with the troughs of its waves taken off.  The share is the
            positive material of the plane over that of all planes.
    """

    def __init__(
        self,
        share: Callable[..., NDArrayFloatType],
        edges: Callable[[NDArrayFloatType], list[NDArrayFloatType]],
        carried: Callable[..., NDArrayFloatType],
    ) -> None:
        """Hold the share, the function that finds where it steps, and the depth it divides."""
        self._share = share
        self._edges = edges
        self._carried = carried

    def __call__(self, *, r: NDArrayFloatType, lam: NDArrayFloatType) -> NDArrayFloatType:
        """The share at each point."""
        return self._share(r=r, lam=lam)

    def depth(self, *, r: NDArrayFloatType, lam: NDArrayFloatType) -> NDArrayFloatType:
        """The optical depth that the plane holds at each point."""
        return self._carried(r=r, lam=lam)

    def edge_radii(self, lam: NDArrayFloatType) -> list[NDArrayFloatType]:
        """The radii of the carrying features' boundaries, one array per boundary.

        Parameters:
            lam: Ring-plane longitudes, in radians.

        Returns:
            The radius of each boundary at each longitude.
        """
        return self._edges(lam)


@dataclass(frozen=True)
class PlacedFeature:
    """A feature with its render-grid layout and orbit and the radial band of its tau.

    Parameters:
        feature: The ring feature, as the typed scene holds it.
        layout: The feature's radial layout, in render-grid units.
        orbit: The feature's orbit, scaled to the render grid, with any planted error.
        outer_orbit: The orbit of a band's outer edge, scaled to the render grid, with
            any planted error, or None for a kind without a band.
        lo: The smallest render-grid radius where the feature can carry tau.
        hi: The largest render-grid radius where the feature can carry tau.
        structure: The feature's arc and clumps, or None for a feature that is uniform
            around the ring.
        brightness: The feature's brightness factor at ring-plane radii and longitudes
            (``r`` and ``lam``, in render-grid units and radians), or None for a feature
            of uniform brightness.
        depth_share: For a gap drawn in a system of several planes, the fraction of the
            gap's optical depth that this plane gives up at ring-plane radii and longitudes
            (``r`` and ``lam``, in render-grid units and radians), or None to give up all
            of it.
        span_lo: The smallest render-grid radius where the feature can carry tau, without
            the footprint margin that ``lo`` adds.
        span_hi: The largest render-grid radius where the feature can carry tau, without
            the footprint margin that ``hi`` adds.
        troughs_only: Whether the feature is drawn for the negative lobes of a density wave
            alone, in a plane other than the wave's own.  It gives up no positive optical
            depth and no light.
    """

    feature: RingFeatureEntry
    layout: RingFeatureLayout
    orbit: RingOrbit
    outer_orbit: RingOrbit | None
    lo: float
    hi: float
    structure: FeatureStructure | None = None
    brightness: Callable[..., NDArrayFloatType] | None = None
    depth_share: Callable[..., NDArrayFloatType] | None = None
    span_lo: float = 0.0
    span_hi: float = float('inf')
    troughs_only: bool = False


@dataclass(frozen=True)
class RingGrid:
    """The ring-plane coordinates of every render-grid pixel center.

    Parameters:
        r: Ring-plane radius per pixel, in render-grid units.
        lam: Ring-plane longitude per pixel, in radians.
        radial_scale: Ring-plane radial distance per render-grid pixel.
    """

    r: NDArrayFloatType
    lam: NDArrayFloatType
    radial_scale: NDArrayFloatType


def wave_with_shared_troughs(
    item: PlacedFeature, contribution: NDArrayFloatType, depth_share: NDArrayFloatType | None
) -> NDArrayFloatType:
    """Return a feature's optical depth with a density wave's troughs shared among the planes.

    A wave's negative lobes take optical depth from the material that they cross, whatever plane
    that material is drawn in, as a gap does, so each plane gives up its share of the trough.
    The positive lobes belong to the wave's own plane.  A feature that is not a wave, or a wave
    in a system of one plane, keeps its optical depth as it is.

    Parameters:
        item: The placed feature.
        contribution: The feature's tau at the selected points.
        depth_share: The fraction of a trough that this plane gives up at the selected points,
            or None for all of it.

    Returns:
        The optical depth that the plane takes from the feature at the points.
    """
    if item.layout.wave is None or (depth_share is None and not item.troughs_only):
        return contribution
    troughs = np.minimum(contribution, 0.0)
    if depth_share is not None:
        troughs = troughs * depth_share
    if item.troughs_only:
        return troughs
    return np.maximum(contribution, 0.0) + troughs


def accumulate_feature(
    item: PlacedFeature,
    contribution: NDArrayFloatType,
    *,
    tau: NDArrayFloatType,
    ap_weighted: NDArrayFloatType,
    ap_weight: NDArrayFloatType,
    sel: NDArrayBoolType | NDArrayIntType,
    phase_angle: float,
    brightness: NDArrayFloatType | None = None,
    albedo_weighted: NDArrayFloatType | None = None,
    gain_weighted: NDArrayFloatType | None = None,
    depth_share: NDArrayFloatType | None = None,
) -> None:
    """Add one feature's tau to the composed tau and its photometry to the weights.

    A gap's tau is subtracted, times the share of it that the plane gives up.  Any other
    feature adds its tau, and its ``A/4 * P`` factor joins the tau-weighted mean over the
    positive contributions.

    Parameters:
        item: The placed feature.
        contribution: The feature's tau at the selected points.
        tau: The composed tau, updated in place at ``sel``.
        ap_weighted: The tau-weighted sum of ``A/4 * P``, updated in place at ``sel``.
        ap_weight: The sum of the positive tau, updated in place at ``sel``.
        sel: The points to which ``contribution`` belongs, as a mask or as indices.
        phase_angle: The phase angle in radians.
        brightness: The feature's brightness factor at the selected points, or None for a
            feature of uniform brightness.  It scales ``A/4 * P`` and leaves the optical
            depth alone.
        albedo_weighted: The tau-weighted sum of the albedo ``A``, updated in place at
            ``sel``, or None when the caller does not need it.
        gain_weighted: The tau-weighted sum of the brightness factor, 1 for a feature of
            uniform brightness, updated in place at ``sel``, or None when the caller does
            not need it.  Its mean scales the multiple scattering, whose albedo and
            optical depth stay the physical ones.
        depth_share: For a gap, or for the troughs of a density wave, the fraction of its tau
            taken from this plane at the selected points, or None for all of it.
    """
    if item.layout.subtracts:
        tau[sel] -= contribution if depth_share is None else contribution * depth_share
        return
    contribution = wave_with_shared_troughs(item, contribution, depth_share)
    tau[sel] += contribution
    feature = item.feature
    albedo = float(declared_value(feature, 'albedo'))
    phase = feature_phase(feature, phase_angle)
    ap = albedo / 4.0 * phase
    positive = np.clip(contribution, 0.0, None)
    ap_weight[sel] += positive
    if albedo_weighted is not None:
        albedo_weighted[sel] += positive * albedo
    if gain_weighted is not None:
        gain_weighted[sel] += positive if brightness is None else positive * brightness
    # Scaled in place once the weight has it; ap * positive, to the last bit.
    positive *= ap
    if brightness is not None:
        positive *= brightness
    ap_weighted[sel] += positive


@dataclass(frozen=True)
class _PendingBand:
    """Pixels a ramp's band can reach, kept to see which are curved, with the band at each."""

    pixels: NDArrayIntType
    inner: NDArrayFloatType
    outer: NDArrayFloatType
    radius: NDArrayFloatType
    scale: NDArrayFloatType

    @property
    def width(self) -> NDArrayFloatType:
        """The band's width at each pixel."""
        return self.outer - self.inner


@dataclass(frozen=True)
class SlopeMap:
    """Which pixels a ramp's band overlaps, and how fast tau changes across each.

    Parameters:
        mask: The pixels whose footprint a ramp's band overlaps.
        slope: The change in the summed ramps' optical depth per render-grid pixel
            along the footprint, at each pixel whose center lies inside a band.
    """

    mask: NDArrayBoolType
    slope: NDArrayFloatType
    pending: list[_PendingBand] = field(default_factory=list)

    @classmethod
    def empty(cls, shape: tuple[int, int]) -> 'SlopeMap':
        """Return a map with no sloped pixels.

        Parameters:
            shape: The render-grid shape.

        Returns:
            The map.
        """
        return cls(mask=np.zeros(shape, dtype=np.bool_), slope=np.zeros(shape, dtype=np.float64))

    def add(
        self,
        band: SlopedBand,
        *,
        r: NDArrayFloatType,
        radial_scale: NDArrayFloatType,
        sel: NDArrayBoolType,
        sub_v: slice,
        sub_u: slice,
        flat_of: Callable[[NDArrayBoolType], NDArrayIntType],
        margin: float,
    ) -> None:
        """Add one ramp, evaluated at the selected pixels of a bounding box.

        A pixel whose straight footprint reaches the band is marked at once.  Every pixel
        the band can reach, those pixels included, is kept until :meth:`resolve`, because a
        curved pixel inside the band has a square that reaches radii its center is far from.

        Parameters:
            band: The ramp's band at the selected pixels.
            r: The selected pixels' center radii.
            radial_scale: The selected pixels' ring-plane radial distance per pixel.
            sel: The selected pixels within the box.
            sub_v: The box's row slice.
            sub_u: The box's column slice.
            flat_of: Converts a mask over the selected pixels to their flat grid indices.
            margin: The most the radius changes across a pixel's square, in the render
                grid's radial units.
        """
        reach = FOOTPRINT_HALF_WIDTH_PX * radial_scale
        overlap = (r + reach > band.inner) & (r - reach < band.outer)
        near = (r + margin > band.inner) & (r - CANDIDATE_REACH_PX * radial_scale < band.outer)
        if bool(np.any(near)):
            self.pending.append(
                _PendingBand(
                    pixels=flat_of(near),
                    inner=band.inner[near],
                    outer=band.outer[near],
                    radius=r[near],
                    scale=radial_scale[near],
                )
            )
        inside = (r >= band.inner) & (r <= band.outer)
        hit = np.zeros(sel.shape, dtype=np.bool_)
        hit[sel] = overlap
        mask_view = self.mask[sub_v, sub_u]
        mask_view |= hit
        slope_view = self.slope[sub_v, sub_u]
        slope_view[sel] += np.where(inside, band.rate * radial_scale, 0.0)

    def resolve(self, curved: CurvedPixels) -> None:
        """Mark the curved pixels whose square a kept band reaches.

        Parameters:
            curved: The pixels integrated over their squares.
        """
        for band in self.pending:
            hit = curved.contains(band.pixels)
            start, end = curved.span(band.pixels[hit])
            radius, scale = band.radius[hit], band.scale[hit]
            reached = (radius + end * scale > band.inner[hit]) & (
                radius + start * scale < band.outer[hit]
            )
            self.mask.flat[band.pixels[hit][reached]] = True
        self.pending.clear()


@dataclass(frozen=True)
class LinearPixels:
    """Sloped pixels that no boundary cuts and no propeller or wave reaches.

    Parameters:
        pixels: Their flat grid indices.
        tau: The summed optical depth at each center, before clipping at zero.
        slope: Its change per render-grid pixel along the footprint.
    """

    pixels: NDArrayIntType
    tau: NDArrayFloatType
    slope: NDArrayFloatType


@dataclass(frozen=True)
class SlopedSplit:
    """The sloped pixels, sorted by how they are integrated.

    Parameters:
        linear: The pixels integrated directly from their center and slope.
        cell_pixels: The sloped pixels integrated by cells, because a boundary cuts
            them or their optical depth curves.
        curved_pixels: The sloped pixels that a propeller or a density wave reaches,
            sorted.
        curved_cells: For each curved pixel, how many cells each of its segments is cut
            into.
    """

    linear: LinearPixels
    cell_pixels: NDArrayIntType
    curved_pixels: NDArrayIntType
    curved_cells: NDArrayIntType


def split_sloped_pixels(
    slopes: SlopeMap | None,
    crossing_pixels: NDArrayIntType,
    placed: list[PlacedFeature],
    moonlets: list[RingMoonlet],
    *,
    grid: RingGrid,
    unclipped_tau: NDArrayFloatType,
    render_grid: RenderGrid,
    curved: CurvedPixels,
    epoch: float = 0.0,
    time: float = 0.0,
) -> SlopedSplit:
    """Sort the sloped pixels by how they are integrated.

    A sloped pixel that no boundary cuts and no propeller or wave reaches has an
    optical depth that changes linearly along its whole footprint, by its slope, so it
    is integrated from its center value alone.  Every other sloped pixel is
    integrated by cells.

    Parameters:
        slopes: The slope map, or None when the system has no ramp.
        crossing_pixels: The flat grid index of each boundary inside a footprint.
        placed: Every feature with its orbit and radial band.
        moonlets: The scene's moonlets, for their propellers.
        grid: The ring-plane coordinates of the pixel centers.
        unclipped_tau: The summed optical depth at every pixel center, before clipping.
        render_grid: The render grid, which converts the scene's pixel lengths.
        curved: The pixels integrated over their squares.  A sloped one is integrated by
            :data:`CURVED_CELLS` cells, because its cells weigh unequally.
        epoch: Ring epoch in TDB seconds.
        time: Scene time in TDB seconds.

    Returns:
        The split.
    """
    empty_int = np.zeros(0, dtype=np.int64)
    if slopes is None:
        none = LinearPixels(pixels=empty_int, tau=np.zeros(0), slope=np.zeros(0))
        return SlopedSplit(
            linear=none, cell_pixels=empty_int, curved_pixels=empty_int, curved_cells=empty_int
        )
    sloped = np.flatnonzero(slopes.mask)
    cut = np.zeros(slopes.mask.size, dtype=np.bool_)
    cut[crossing_pixels] = True
    is_cut = cut[sloped]
    cells = _curved_cells(
        sloped,
        placed,
        moonlets,
        grid=grid,
        render_grid=render_grid,
        curved=curved,
        epoch=epoch,
        time=time,
    )
    is_curved = cells > 0
    simple = sloped[~is_cut & ~is_curved]
    linear = LinearPixels(
        pixels=simple, tau=unclipped_tau.ravel()[simple], slope=slopes.slope.ravel()[simple]
    )
    return SlopedSplit(
        linear=linear,
        cell_pixels=sloped[is_cut | is_curved],
        curved_pixels=sloped[is_curved],
        curved_cells=cells[is_curved],
    )


def integrate_linear_pixels(
    linear: LinearPixels,
    ap: NDArrayFloatType,
    albedo: NDArrayFloatType,
    gain: NDArrayFloatType,
    *,
    photometry: RingPhotometry,
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayBoolType]:
    """Integrate pixels whose optical depth changes linearly along the footprint.

    Parameters:
        linear: The pixels, their center optical depth, and their slope.
        ap: Each pixel's ``A/4 * P`` factor at its center.
        albedo: Each pixel's mean albedo at its center.
        gain: Each pixel's mean brightness factor at its center, which scales the multiple
            scattering.
        photometry: The viewing geometry.

    Returns:
        Each pixel's emission, transmission, and whether any of it carries tau.
    """
    count = linear.pixels.size
    emission = np.empty(count, dtype=np.float64)
    pixel_transmission = np.empty(count, dtype=np.float64)
    pixel_mask = np.empty(count, dtype=np.bool_)
    # In chunks, which bounds the temporaries of a ramp that spans much of the frame.
    for start in range(0, count, _LINEAR_CHUNK):
        part = slice(start, start + _LINEAR_CHUNK)
        half = FOOTPRINT_HALF_WIDTH_PX * linear.slope[part]
        factor, transmission, covered = _linear_cell_means(
            linear.tau[part] - half,
            linear.tau[part] + half,
            photometry.mu_at(linear.pixels[part]),
            photometry=photometry,
        )
        # The multiple scattering is read at the pixel's center tau, as a mean over the
        # footprint's covered part.
        multiple = ring_multiple_scattering(
            _covered_mean_tau(linear.tau[part] - half, linear.tau[part] + half),
            albedo[part],
            photometry.multiple_mu,
            photometry.mu0,
            lit=photometry.lit,
        )
        emission[part] = covered * (ap[part] * factor + multiple * gain[part])
        pixel_transmission[part] = covered * transmission + (1.0 - covered)
        pixel_mask[part] = covered > 0.0
    return emission, pixel_transmission, pixel_mask


def _curved_cells(
    pixels: NDArrayIntType,
    placed: list[PlacedFeature],
    moonlets: list[RingMoonlet],
    *,
    grid: RingGrid,
    render_grid: RenderGrid,
    curved: CurvedPixels,
    epoch: float,
    time: float,
) -> NDArrayIntType:
    """How many cells to cut each segment of the pixels into; 0 where nothing curves.

    A density wave or a propeller can reach a pixel anywhere in its footprint.  A wave's
    band already carries the footprint margin of its feature's radial bounds.  A
    propeller's reach is widened by the footprint's own reach, because a lobe narrower
    than a pixel can cross a footprint whose center lies beyond the reach.  A propeller
    takes :data:`CURVED_CELLS`.  A wave takes the fewest cells that keep the line's
    departure from its curve under :data:`WAVE_SAG_TOLERANCE`, and every cell where its
    launch radius falls inside the footprint.  A pixel integrated over its square takes
    every cell, and its footprint reaches as far as its square's radii.
    """
    radius = grid.r.ravel()[pixels]
    scale = grid.radial_scale.ravel()[pixels]
    start, end = curved.span(pixels)
    footprint_reach = np.maximum(-start, end) * scale
    cells = np.zeros(pixels.size, dtype=np.int64)
    cells[curved.contains(pixels)] = CURVED_CELLS
    for item in placed:
        wave = item.layout.wave
        if wave is not None:
            # The band reaches to float64 underflow, far beyond where the wave's
            # tau matters; past _WAVE_CURVED_DAMPINGS it is under 4e-18 of tau.
            damping = wave.damping
            reach = item.hi - (WAVE_UNDERFLOW_DAMPINGS - _WAVE_CURVED_DAMPINGS) * damping
            sel = np.flatnonzero((radius >= item.lo) & (radius <= reach))
            if sel.size == 0:
                continue
            bounds = feature_boundaries(
                item.orbit,
                item.outer_orbit,
                grid.lam.ravel()[pixels[sel]],
                epoch=epoch,
                time=time,
            )
            # The curve's second derivative is at most its envelope times (k + 1/d)**2,
            # and a chord of one pixel's length sags by an eighth of that over its
            # length; cut into n cells, the sag falls by n**2.
            wavelength = wave.wavelength
            tau = item.layout.tau
            nearest = np.maximum(radius[sel] - footprint_reach[sel] - bounds.inner, 0.0)
            bend = (2.0 * np.pi / wavelength + 1.0 / damping) ** 2
            sag = tau * np.exp(-nearest / damping) * bend * (scale[sel] ** 2) / 8.0
            needed = np.ceil(np.sqrt(sag / WAVE_SAG_TOLERANCE))
            wanted = np.clip(needed, 1, CURVED_CELLS).astype(np.int64)
            # A footprint holding the launch sees the wave's slope jump, which the
            # smooth estimate does not cover, so it takes every cell.
            at_launch = np.abs(bounds.inner - radius[sel]) <= footprint_reach[sel]
            wanted[at_launch] = CURVED_CELLS
            cells[sel] = np.maximum(cells[sel], wanted)
    for moonlet in moonlets:
        propeller = moonlet.propeller
        if propeller is not None:
            center, reach = propeller_radial_reach(moonlet, propeller, grid=render_grid)
            hit = np.abs(radius - center) <= reach + footprint_reach
            cells[hit] = CURVED_CELLS
    return cells


def _evaluate(
    r_center: NDArrayFloatType,
    r_point: NDArrayFloatType,
    lam_point: NDArrayFloatType,
    placed: list[PlacedFeature],
    *,
    photometry: RingPhotometry,
    epoch: float,
    time: float,
) -> tuple[
    NDArrayFloatType, NDArrayFloatType, NDArrayFloatType, NDArrayFloatType, NDArrayFloatType
]:
    """The unclipped composed tau and the photometric weights at a set of points.

    Each feature is tested against its radial bounds at the pixel center, as on the
    grid, so it reaches every point of each pixel it was evaluated at.  The points are
    sorted by pixel-center radius, so each feature finds its points by bisection.
    """
    tau = np.zeros(r_point.shape, dtype=np.float64)
    ap_weighted = np.zeros(r_point.shape, dtype=np.float64)
    ap_weight = np.zeros(r_point.shape, dtype=np.float64)
    albedo_weighted = np.zeros(r_point.shape, dtype=np.float64)
    gain_weighted = np.zeros(r_point.shape, dtype=np.float64)
    by_radius = np.argsort(r_center, kind='stable')
    sorted_radius = r_center[by_radius]
    for item in placed:
        start = int(np.searchsorted(sorted_radius, item.lo, side='left'))
        stop = int(np.searchsorted(sorted_radius, item.hi, side='right'))
        if stop <= start:
            continue
        sel = by_radius[start:stop]
        bounds = feature_boundaries(
            item.orbit,
            item.outer_orbit,
            lam_point[sel],
            epoch=epoch,
            time=time,
            structure=item.structure,
        )
        # A smooth envelope is evaluated at the pixel center whether or not a boundary
        # cuts the pixel, so a neighbor's edge cannot change the envelope's rendering.  A
        # feature's brightness is always read at the pixel center, as an uncut pixel does.
        r_feature = r_center if item.layout.profile == 'envelope' else r_point
        accumulate_feature(
            item,
            feature_tau(item.layout, r_feature[sel], bounds),
            tau=tau,
            ap_weighted=ap_weighted,
            ap_weight=ap_weight,
            sel=sel,
            phase_angle=photometry.phase_angle,
            brightness=(
                None
                if item.brightness is None
                else item.brightness(r=r_center[sel], lam=lam_point[sel])
            ),
            albedo_weighted=albedo_weighted,
            gain_weighted=gain_weighted,
            depth_share=(
                None
                if item.depth_share is None
                else item.depth_share(r=r_point[sel], lam=lam_point[sel])
            ),
        )
    return tau, ap_weighted, ap_weight, albedo_weighted, gain_weighted


def _ap(ap_weighted: NDArrayFloatType, ap_weight: NDArrayFloatType) -> NDArrayFloatType:
    """The tau-weighted mean of ``A/4 * P``, albedo, or brightness, or 0 where none emits."""
    result: NDArrayFloatType = np.divide(
        ap_weighted,
        ap_weight,
        out=np.zeros(ap_weight.shape, dtype=np.float64),
        where=ap_weight > 0.0,
    )
    return result


def _covered_mean_tau(tau_start: NDArrayFloatType, tau_end: NDArrayFloatType) -> NDArrayFloatType:
    """The mean optical depth over the part of a linear cell where it is above zero.

    The multiple-scattering term is read at this depth.  A cell that a ramp only partly
    covers then keeps the term of its covered part.

    Parameters:
        tau_start: The optical depth at the start of each cell.
        tau_end: The optical depth at the end of each cell.

    Returns:
        The mean of the positive part of the line, taken over the covered part.  It is 0 for
        a cell that is not covered.
    """
    low = np.minimum(tau_start, tau_end)
    high = np.maximum(np.maximum(tau_start, tau_end), 0.0)
    mean: NDArrayFloatType = np.where(low >= 0.0, 0.5 * (low + high), 0.5 * high)
    return mean


def _linear_cell_means(
    tau_start: NDArrayFloatType,
    tau_end: NDArrayFloatType,
    mu: float | NDArrayFloatType,
    *,
    photometry: RingPhotometry,
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]:
    """The mean geometric factor, transmission, and covered fraction of linear cells.

    The optical depth runs linearly from ``tau_start`` to ``tau_end`` along each cell,
    and below zero it is empty: there the cell emits nothing and passes everything.
    The means are over the covered part, the fraction of the cell where the optical
    depth is above zero.  ``mu`` is the viewing cosine, one value or one per cell; the
    rest of the geometry comes from ``photometry``.
    """
    rising = tau_end - tau_start
    both = (tau_start >= 0.0) & (tau_end >= 0.0)
    neither = (tau_start <= 0.0) & (tau_end <= 0.0) & ~both
    # The fraction of the cell where the line is above zero.
    with np.errstate(divide='ignore', invalid='ignore'):
        crossing = np.where(rising != 0.0, -tau_start / rising, 0.0)
    covered = np.where(
        both, 1.0, np.where(neither, 0.0, np.where(rising > 0.0, 1.0 - crossing, crossing))
    )
    tau_lo = np.where(both, np.minimum(tau_start, tau_end), 0.0)
    tau_hi = np.maximum(np.maximum(tau_start, tau_end), 0.0)
    tau_hi = np.where(neither, 0.0, tau_hi)
    factor = ring_reflection_mean(tau_lo, tau_hi, mu, photometry.mu0, lit=photometry.lit)
    transmission = ring_transmission_mean(tau_lo, tau_hi, mu)
    return factor, transmission, np.where(tau_hi > 0.0, covered, 0.0)


def integrate_footprints(
    crossing_pixels: NDArrayIntType,
    crossing_offsets: NDArrayFloatType,
    sloped_pixels: NDArrayIntType,
    curved_pixels: NDArrayIntType,
    curved_cells: NDArrayIntType,
    *,
    placed: list[PlacedFeature],
    moonlets: list[RingMoonlet],
    grid: RingGrid,
    photometry: RingPhotometry,
    render_grid: RenderGrid,
    squares: CurvedPixels,
    epoch: float,
    time: float,
) -> tuple[NDArrayIntType, NDArrayFloatType, NDArrayFloatType, NDArrayBoolType]:
    """Integrate the cut and sloped pixels along their footprints.

    Parameters:
        crossing_pixels: The flat grid index of each boundary inside a footprint.
        crossing_offsets: Each boundary's offset from its pixel center, in render-grid
            pixels, strictly inside its pixel's footprint: between -0.5 and 0.5, or
            between the span of a pixel integrated over its square.
        sloped_pixels: The flat grid indices of the sloped pixels to integrate by cells.
        curved_pixels: The sloped pixels that a propeller or a density wave reaches,
            sorted and unique.
        curved_cells: For each curved pixel, how many cells each segment is cut into.
        placed: Every feature with its orbit and radial band.
        moonlets: The scene's moonlets, for their propellers.
        grid: The ring-plane coordinates of the pixel centers.
        photometry: The viewing geometry.
        render_grid: The render grid, which converts the scene's pixel lengths.
        squares: The pixels whose footprint is their square's distribution of radius.
        epoch: Ring epoch in TDB seconds.
        time: Scene time in TDB seconds.

    Returns:
        The flat indices of the integrated pixels, sorted, and, for each, its emitted
        geometric factor times ``A/4 * P``, its transmission, and whether any of it
        carries tau.
    """
    order = np.lexsort((crossing_offsets, crossing_pixels))
    cut_pixels = crossing_pixels[order]
    cut_offsets = crossing_offsets[order]
    sloped = np.unique(sloped_pixels)
    curved = curved_pixels
    pixels = np.union1d(cut_pixels, sloped)
    # An upper bound on each pixel's cell count, used only to size the batches.  Each
    # batch holds whole pixels, so every pixel's cells are summed in the same order
    # however the pixels are batched.
    crossings = np.searchsorted(cut_pixels, pixels, side='right') - np.searchsorted(
        cut_pixels, pixels, side='left'
    )
    found = np.minimum(np.searchsorted(curved, pixels), max(curved.size - 1, 0))
    is_curved = curved[found] == pixels if curved.size else np.zeros(pixels.size, dtype=np.bool_)
    per_segment = np.where(is_curved, curved_cells[found] if curved.size else 1, 1)
    cells_bound = (crossings + 1) * per_segment
    batch = (np.cumsum(cells_bound) - 1) // _CELL_BATCH
    starts = np.concatenate([[0], np.flatnonzero(np.diff(batch)) + 1])
    stops = np.concatenate([starts[1:], [pixels.size]])
    results = [
        _integrate_batch(
            cut_pixels,
            cut_offsets,
            sloped,
            curved,
            curved_cells,
            first=int(pixels[start]),
            last=int(pixels[stop - 1]),
            placed=placed,
            moonlets=moonlets,
            grid=grid,
            photometry=photometry,
            render_grid=render_grid,
            squares=squares,
            epoch=epoch,
            time=time,
        )
        for start, stop in zip(starts, stops, strict=True)
        if stop > start
    ]
    if not results:
        return (
            pixels,
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.bool_),
        )
    return (
        cast(NDArrayIntType, np.concatenate([r[0] for r in results])),
        cast(NDArrayFloatType, np.concatenate([r[1] for r in results])),
        cast(NDArrayFloatType, np.concatenate([r[2] for r in results])),
        cast(NDArrayBoolType, np.concatenate([r[3] for r in results])),
    )


def _between(values: NDArrayIntType, first: int, last: int) -> slice:
    """The slice of sorted ``values`` that lies from ``first`` through ``last``."""
    return slice(
        int(np.searchsorted(values, first, side='left')),
        int(np.searchsorted(values, last, side='right')),
    )


def _integrate_batch(
    cut_pixels: NDArrayIntType,
    cut_offsets: NDArrayFloatType,
    sloped: NDArrayIntType,
    curved: NDArrayIntType,
    curved_cells: NDArrayIntType,
    *,
    first: int,
    last: int,
    placed: list[PlacedFeature],
    moonlets: list[RingMoonlet],
    grid: RingGrid,
    photometry: RingPhotometry,
    render_grid: RenderGrid,
    squares: CurvedPixels,
    epoch: float,
    time: float,
) -> tuple[NDArrayIntType, NDArrayFloatType, NDArrayFloatType, NDArrayBoolType]:
    """Integrate the pixels with flat indices from ``first`` through ``last``."""
    cut = _between(cut_pixels, first, last)
    curved_part = _between(curved, first, last)
    cells = footprint_cells(
        cut_pixels[cut],
        cut_offsets[cut],
        sloped_pixels=sloped[_between(sloped, first, last)],
        curved_pixels=curved[curved_part],
        curved_cells=curved_cells[curved_part],
        span=squares.span,
    )
    emission, transmission, covered = _cell_integrals(
        cells,
        placed,
        moonlets,
        grid=grid,
        photometry=photometry,
        render_grid=render_grid,
        squares=squares,
        epoch=epoch,
        time=time,
    )
    count = cells.pixels.size
    pixel_emission = np.bincount(cells.slot, weights=emission, minlength=count).astype(np.float64)
    pixel_transmission = np.bincount(cells.slot, weights=transmission, minlength=count).astype(
        np.float64
    )
    pixel_mask: NDArrayBoolType = np.bincount(cells.slot, weights=covered, minlength=count) > 0.0
    return cells.pixels, pixel_emission, pixel_transmission, pixel_mask


def _cell_integrals(
    cells: FootprintCells,
    placed: list[PlacedFeature],
    moonlets: list[RingMoonlet],
    *,
    grid: RingGrid,
    photometry: RingPhotometry,
    render_grid: RenderGrid,
    squares: CurvedPixels,
    epoch: float,
    time: float,
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]:
    """Each cell's emission, transmission, and covered fraction, weighted by its weight.

    A constant cell has one point, at its midpoint; a linear cell has two, at its
    quarter and three-quarter points, and the line through them gives the optical
    depth at the cell's ends.  A cell's weight is its length, or, in a pixel integrated
    over its square, the fraction of the square at the radii the cell spans.
    """
    linear = cells.linear
    points = np.where(linear, 2, 1)
    cell = np.repeat(np.arange(cells.slot.size), points)
    within = np.arange(cell.size) - (np.cumsum(points) - points)[cell]
    fraction = np.where(linear[cell], 0.25 + 0.5 * within, 0.5)
    offset = cells.lo[cell] + fraction * cells.length[cell]
    pixel = cells.pixels[cells.slot[cell]]
    r_center = grid.r.ravel()[pixel]
    r_point = r_center + offset * grid.radial_scale.ravel()[pixel]
    lam_point = grid.lam.ravel()[pixel]
    signed, ap_weighted, ap_weight, albedo_weighted, gain_weighted = _evaluate(
        r_center, r_point, lam_point, placed, photometry=photometry, epoch=epoch, time=time
    )
    # The clipped tau the constant cells read, and the unclipped tau the linear cells
    # read; a propeller factor is non-negative, so it keeps the unclipped tau's sign.
    tau = np.clip(signed, 0.0, None)
    for moonlet in moonlets:
        lobes = moonlet.propeller
        if lobes is not None:
            factor = propeller_tau_factor(
                moonlet, lobes, r=r_point, lam=lam_point, grid=render_grid
            )
            tau *= factor
            signed *= factor

    length = cells.length
    cell_pixels = cells.pixels[cells.slot]
    if squares.pixels.size:
        length = length.copy()
        square = squares.contains(cell_pixels)
        pixel_square = cell_pixels[square]
        start = cells.lo[square]
        length[square] = squares.area_below(
            pixel_square, start + cells.length[square]
        ) - squares.area_below(pixel_square, start)
    emission = np.zeros(length.shape, dtype=np.float64)
    transmission = np.zeros(length.shape, dtype=np.float64)
    covered = np.zeros(length.shape, dtype=np.float64)

    # Constant cells: the point forms at the midpoint, exactly as at a pixel center.
    first = np.cumsum(points) - points
    constant = ~linear
    at = first[constant]
    tau_mid = tau[at]
    # Each cell reads the viewing cosine at its pixel's center.
    mu_mid = photometry.mu_at(cell_pixels[constant])
    factor = ring_reflection_factor(tau_mid, mu_mid, photometry.mu0, lit=photometry.lit)
    multiple = ring_multiple_scattering(
        tau_mid,
        _ap(albedo_weighted[at], ap_weight[at]),
        photometry.multiple_mu,
        photometry.mu0,
        lit=photometry.lit,
    )
    emission[constant] = length[constant] * (
        _ap(ap_weighted[at], ap_weight[at]) * factor
        + multiple * _ap(gain_weighted[at], ap_weight[at])
    )
    transmission[constant] = length[constant] * np.exp(-tau_mid / mu_mid)
    covered[constant] = length[constant] * (tau_mid > 0.0)

    # Linear cells: the line through the two points, integrated exactly.
    at_q1 = first[linear]
    at_q3 = at_q1 + 1
    quarter = signed[at_q1]
    three_quarter = signed[at_q3]
    tau_start = 1.5 * quarter - 0.5 * three_quarter
    tau_end = 1.5 * three_quarter - 0.5 * quarter
    mean_factor, mean_transmission, fraction_covered = _linear_cell_means(
        tau_start, tau_end, photometry.mu_at(cell_pixels[linear]), photometry=photometry
    )
    ap_mid = _ap(
        0.5 * (ap_weighted[at_q1] + ap_weighted[at_q3]),
        0.5 * (ap_weight[at_q1] + ap_weight[at_q3]),
    )
    cell_length = length[linear]
    albedo_mid = _ap(
        0.5 * (albedo_weighted[at_q1] + albedo_weighted[at_q3]),
        0.5 * (ap_weight[at_q1] + ap_weight[at_q3]),
    )
    multiple_mid = ring_multiple_scattering(
        _covered_mean_tau(tau_start, tau_end),
        albedo_mid,
        photometry.multiple_mu,
        photometry.mu0,
        lit=photometry.lit,
    )
    gain_mid = _ap(
        0.5 * (gain_weighted[at_q1] + gain_weighted[at_q3]),
        0.5 * (ap_weight[at_q1] + ap_weight[at_q3]),
    )
    emission[linear] = (
        cell_length * fraction_covered * (ap_mid * mean_factor + multiple_mid * gain_mid)
    )
    transmission[linear] = cell_length * (
        fraction_covered * mean_transmission + (1.0 - fraction_covered)
    )
    covered[linear] = cell_length * fraction_covered
    return emission, transmission, covered
