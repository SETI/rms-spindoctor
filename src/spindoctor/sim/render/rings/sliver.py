"""The pixels of a ring system seen edge-on, integrated over a lattice of points.

A ring system whose projected minor axis is under :data:`_SLIVER_PX` render pixels lies in a
sliver of each pixel that holds it.  The pixel spans thousands of ring-plane pixels across the
ring, so the radial footprint and the few samples of
:func:`~spindoctor.sim.render.rings.shadows.ring_lit_share` put the sliver's light, and the
shadow on it, at places that follow the pixel grid and not the ring.  :func:`sliver_pixels`
integrates such a pixel over a lattice of points in the band about the line of nodes, each with
its own optical depth, viewing cosine, and shadow.

The lattice's rows across the band are laid by :func:`sliver_rows`.  A feature that is narrower
than the spacing of evenly spaced rows can fall between them.  The optical depth is exactly zero
outside each feature's radial span, so only the part of the band that a span can reach holds
light.  The rows are found, for each pixel, from the across-offsets that the spans reach.  A
narrow ringlet then holds its own rows however far it lies from the other features.

A ring-plane circle of radius ``r`` projects to two arms on either side of the line of nodes, and
at each position ``a`` along the line an arm has one offset ``b`` across it.  The feature whose
span is ``[lo, hi]`` lies, at ``a``, between the arms of the circle at ``hi`` and those of the
circle at ``lo``, or between the two arms of the circle at ``hi`` where ``a`` lies beyond the
circle at ``lo``.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from spindoctor.sim.render.rings.footprint import PlacedFeature
from spindoctor.sim.render.rings.photometry import ring_multiple_scattering, ring_reflection_factor
from spindoctor.sim.render.rings.shadows import (
    RingSun,
    RingTauField,
    Spheroid,
    planet_shadow_function,
)
from spindoctor.sim.shared.ring_projection import (
    RingProjection,
    ring_los_depth,
    ring_plane_from_sky,
    ring_sky_from_plane,
    ring_view_cosine,
)
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType, NDArrayIntType

__all__ = [
    'AzimuthalFactor',
    'CircleArms',
    'PlanetshineAt',
    'SliverPixels',
    'SliverRows',
    'sliver_candidates',
    'sliver_half_width',
    'sliver_pixels',
    'sliver_rows',
]


# A ring system whose projected minor axis is narrower than this many render pixels is a sliver:
# every pixel that holds its light spans thousands of ring-plane pixels across the ring.
_SLIVER_PX = 4.0
# The points of the outermost ring from which a perspective view finds the ring's minor axis.
_SLIVER_RING_POINTS = 720
# The samples across the band that a sliver fills in a pixel, and along the line of nodes.
_SLIVER_ACROSS = 96
_SLIVER_ALONG = 8
# A feature that the lattice's cells across the band cannot resolve gets more cells, so that
# each such feature holds at least this many of them across its radial width, up to a limit.
_SLIVER_CELLS_PER_FEATURE = 2.0
_SLIVER_ACROSS_MAX = 4096
# A sliver pixel's depth is that of the nearest point at which the opacity summed from the
# front reaches this share of the pixel's total.
_SLIVER_DEPTH_SHARE = 1.0e-3
# The band that holds a sliver's light is its minor axis times this, so that the samples
# across it keep their share of a ring however thin the ring is.
_SLIVER_BAND_SCALE = 1.5
# The pixels that may hold a sliver lie within this multiple of the system's outer radius,
# or of the farthest that its projected outer circle reaches along the line of nodes in
# perspective, plus this many pixels, along the line.
_SLIVER_EXTENT_SCALE = 1.5
_SLIVER_EXTENT_MARGIN_PX = 2.0
# Of a pixel's points that carry optical depth, one in this many is evaluated for the planet's
# light.
_SHINE_STRIDE = 8
# The rows of the grid whose candidates are found at a time.
_SLIVER_STRIP_ROWS = 256
# A line direction component this small is zero.
_SLIVER_PARALLEL_EPS = 1.0e-12
# The samples that a batch of sliver pixels holds.
_SLIVER_BATCH_SAMPLES = 1 << 18

# The points on each half of a span's circle, from which its arms are interpolated.
_ARM_POINTS = 4096
# The positions along a pixel at which a span's arms are read, across the pixel's reach.
_ALONG_READS = 5
# Each feature's interval widens by this share of its length on each side.
_INTERVAL_SLACK = 0.05
# Of a pixel's rows, this share is divided evenly between its intervals and the rest follows
# the intervals' lengths, so that a narrow interval keeps rows however long the others are.
_EVEN_SHARE = 0.5


@dataclass(frozen=True)
class SliverRows:
    """The rows of a batch of sliver pixels, across the band.

    Parameters:
        offset: Each row's offset across the line of nodes from its pixel's center, with a shape
            of pixels by rows.
        width: The across-width that each row stands for, with the same shape.
    """

    offset: NDArrayFloatType
    width: NDArrayFloatType


@dataclass(frozen=True)
class CircleArms:
    """The two arms of a circle's projection, each as the offset across the line of nodes
    at increasing positions along it.

    Parameters:
        along: For each arm, the sorted positions along the line of nodes.
        across: For each arm, the offsets across the line at those positions.
    """

    along: tuple[NDArrayFloatType, NDArrayFloatType]
    across: tuple[NDArrayFloatType, NDArrayFloatType]

    def read(self, along: NDArrayFloatType) -> tuple[NDArrayFloatType, NDArrayFloatType]:
        """Return the lower and upper offsets across the line at positions along it.

        Parameters:
            along: The positions along the line of nodes.

        Returns:
            The offsets of the arm that lies lower and of the one that lies higher, NaN where
            the circle does not reach the position.
        """
        first, second = (
            np.interp(along, arm_along, arm_across, left=np.nan, right=np.nan)
            for arm_along, arm_across in zip(self.along, self.across, strict=True)
        )
        return np.fmin(first, second), np.fmax(first, second)


def _circle_arms(radius: float, projection: RingProjection, cos: float, sin: float) -> CircleArms:
    """Return the arms of the projection of the ring-plane circle of one radius.

    Parameters:
        radius: The circle's radius, in render pixels.
        projection: The view on the render grid.
        cos: The cosine of the line of nodes' position angle.
        sin: The sine of the line of nodes' position angle.

    Returns:
        The circle's two arms, each cut where the circle is at its farthest along the line.
        In perspective those places are the extrema of the projected along-coordinate, which
        are not at longitudes 0 and pi, so each arm is single-valued in that coordinate.
    """
    lam = np.linspace(0.0, 2.0 * math.pi, 2 * _ARM_POINTS, endpoint=False)
    dv, du = ring_sky_from_plane(np.full(lam.shape, radius), lam, projection=projection)
    along = -dv * sin + du * cos
    across = dv * cos + du * sin
    finite = np.isfinite(along) & np.isfinite(across)
    along, across = along[finite], across[finite]
    # Rolling the circle to start at its smallest along splits it at the extrema, with the
    # arm that returns to the start closed by the first point.
    start = int(np.argmin(along))
    along, across = np.roll(along, -start), np.roll(across, -start)
    stop = int(np.argmax(along))
    along, across = np.append(along, along[0]), np.append(across, across[0])
    arms_along: list[NDArrayFloatType] = []
    arms_across: list[NDArrayFloatType] = []
    for first, last in ((0, stop + 1), (len(along) - 1, stop - 1)):
        step = 1 if last > first else -1
        index = np.arange(first, last, step)
        arms_along.append(along[index])
        arms_across.append(across[index])
    return CircleArms((arms_along[0], arms_along[1]), (arms_across[0], arms_across[1]))


def _feature_intervals(
    placed: Sequence[PlacedFeature],
    projection: RingProjection,
    *,
    along_center: NDArrayFloatType,
    across_center: NDArrayFloatType,
    reach: float,
    low: NDArrayFloatType,
    high: NDArrayFloatType,
    arms: dict[float, CircleArms],
    cos: float,
    sin: float,
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Return the across-intervals of each pixel that the features' radial spans reach.

    Parameters:
        placed: The placed features.
        projection: The view on the render grid.
        along_center: Each pixel's center along the line of nodes.
        across_center: Each pixel's center across the line of nodes.
        reach: How far a pixel's square lies along the line from its center.
        low: The lowest offset across the line, from the pixel's center, that the band holds.
        high: The highest such offset.
        arms: The arms of each span's circles by radius, which this function fills in.
        cos: The cosine of the line of nodes' position angle.
        sin: The sine of the line of nodes' position angle.

    Returns:
        The starts and ends of the intervals, from the pixel's center, each of the shape of the
        pixels by twice the number of features; an interval that no point reaches has its end
        before its start.
    """
    pixels = along_center.size
    reads = along_center[:, np.newaxis] + reach * np.linspace(-1.0, 1.0, _ALONG_READS)
    # The circle's widest across is at the ring center, where the arms are not interpolated.
    reads = np.concatenate(
        [reads, np.where(np.abs(along_center) <= reach, 0.0, np.nan)[:, np.newaxis]], axis=1
    )

    def lower_upper(radius: float) -> tuple[NDArrayFloatType, NDArrayFloatType]:
        """Return the two arms' offsets across the line at the reads."""
        if radius not in arms:
            arms[radius] = _circle_arms(radius, projection, cos, sin)
        return arms[radius].read(reads)

    starts: list[NDArrayFloatType] = []
    ends: list[NDArrayFloatType] = []
    full_start, full_end = low, high
    for item in placed:
        if item.layout.subtracts or item.troughs_only:
            continue
        if not (math.isfinite(item.span_hi) and item.span_hi > 0.0):
            starts += [full_start, full_start]
            ends += [full_end, full_start]
            continue
        out_low, out_high = lower_upper(item.span_hi)
        if item.span_lo > 0.0:
            in_low, in_high = lower_upper(item.span_lo)
        else:
            in_low = in_high = np.full(out_low.shape, np.nan)
        inner = np.isfinite(in_low)
        # Where the circle at the span's low end is not reached, the feature fills the
        # space between the arms of the circle at its high end.
        lower_end = np.where(inner, in_low, out_high)
        upper_start = np.where(inner, in_high, out_high)
        for first, last in ((out_low, lower_end), (upper_start, out_high)):
            with np.errstate(invalid='ignore'):
                start = np.fmin.reduce(first, axis=1) - across_center
                end = np.fmax.reduce(last, axis=1) - across_center
            slack = _INTERVAL_SLACK * (end - start)
            starts.append(np.maximum(start - slack, low))
            ends.append(np.minimum(end + slack, high))
    if not starts:
        return np.zeros((pixels, 0)), np.full((pixels, 0), -1.0)
    return np.stack(starts, axis=1), np.stack(ends, axis=1)


def _merge_intervals(
    starts: NDArrayFloatType, ends: NDArrayFloatType
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Merge each pixel's overlapping intervals.

    Parameters:
        starts: The intervals' starts, of the shape of the pixels by the intervals.
        ends: The intervals' ends; an interval whose end is not after its start, or that is
            NaN, is empty.

    Returns:
        The merged intervals' starts and ends, of the shape of the pixels by the most
        intervals that any pixel holds, with the end before the start where a pixel holds
        fewer.
    """
    with np.errstate(invalid='ignore'):
        valid = ends > starts
    starts = np.where(valid, starts, np.inf)
    ends = np.where(valid, ends, -np.inf)
    order = np.argsort(starts, axis=1)
    starts = np.take_along_axis(starts, order, axis=1)
    ends = np.take_along_axis(ends, order, axis=1)
    valid = np.take_along_axis(valid, order, axis=1)
    reached = np.maximum.accumulate(ends, axis=1)
    opens = np.ones(starts.shape, dtype=np.bool_)
    opens[:, 1:] = starts[:, 1:] > reached[:, :-1]
    group = np.cumsum(opens, axis=1) - 1
    count = int(group[valid].max()) + 1 if valid.any() else 1
    merged_start = np.full((starts.shape[0], count), np.inf)
    merged_end = np.full((starts.shape[0], count), -np.inf)
    pixel = np.broadcast_to(np.arange(starts.shape[0])[:, np.newaxis], starts.shape)[valid]
    np.minimum.at(merged_start, (pixel, group[valid]), starts[valid])
    np.maximum.at(merged_end, (pixel, group[valid]), ends[valid])
    return merged_start, merged_end


def sliver_rows(
    placed: Sequence[PlacedFeature],
    projection: RingProjection,
    *,
    along_center: NDArrayFloatType,
    across_center: NDArrayFloatType,
    reach: float,
    low: NDArrayFloatType,
    high: NDArrayFloatType,
    cells: int,
    arms: dict[float, CircleArms],
) -> SliverRows:
    """Lay a pixel's rows over the part of its band that the features' spans reach.

    The rows are evenly spaced within each merged interval that the spans reach.  Half of them
    are divided evenly among a pixel's intervals and half follow the intervals' lengths, so a
    ringlet far thinner than the band keeps rows of its own.  Each row stands for its share of
    the interval, so the rows' widths sum to the intervals' total length.

    Parameters:
        placed: The placed features.
        projection: The view on the render grid.
        along_center: Each pixel's center along the line of nodes.
        across_center: Each pixel's center across the line of nodes.
        reach: How far a pixel's square lies along the line from its center.
        low: The lowest offset across the line, from the pixel's center, that the band holds.
        high: The highest such offset.
        cells: The rows per pixel.
        arms: The arms of each span's circles by radius, which this function fills in so that
            a later batch reuses them.

    Returns:
        The rows of each pixel.
    """
    cos, sin = (
        math.cos(math.radians(projection.node_deg)),
        math.sin(math.radians(projection.node_deg)),
    )
    starts, ends = _feature_intervals(
        placed,
        projection,
        along_center=along_center,
        across_center=across_center,
        reach=reach,
        low=low,
        high=high,
        arms=arms,
        cos=cos,
        sin=sin,
    )
    starts, ends = _merge_intervals(starts, ends)
    pixels, groups = starts.shape
    present = ends > starts
    length = np.where(present, ends - starts, 0.0)
    total = length.sum(axis=1, keepdims=True)
    count = np.maximum(present.sum(axis=1, keepdims=True), 1)
    share = np.where(
        present,
        _EVEN_SHARE / count
        + (1.0 - _EVEN_SHARE)
        * np.divide(length, total, out=np.zeros(length.shape), where=total > 0.0),
        0.0,
    )
    share = share / np.maximum(share.sum(axis=1, keepdims=True), np.finfo(float).tiny)
    # Each row's place in the pixel's unit of rows, and the interval that holds it.
    cumulative = np.cumsum(share, axis=1)
    cumulative[:, -1] = np.where(present.any(axis=1), 1.0, cumulative[:, -1])
    unit = (np.arange(cells) + 0.5) / cells
    keys = (cumulative + 2.0 * np.arange(pixels)[:, np.newaxis]).ravel()
    wanted = (unit[np.newaxis, :] + 2.0 * np.arange(pixels)[:, np.newaxis]).ravel()
    group = np.searchsorted(keys, wanted, side='right').reshape(pixels, cells)
    group = np.clip(group - groups * np.arange(pixels)[:, np.newaxis], 0, groups - 1)
    held = np.take_along_axis(share, group, axis=1)
    first = np.take_along_axis(cumulative - share, group, axis=1)
    span = np.take_along_axis(length, group, axis=1)
    begin = np.take_along_axis(np.where(present, starts, 0.0), group, axis=1)
    fraction = np.divide(
        unit[np.newaxis, :] - first, held, out=np.zeros(held.shape), where=held > 0.0
    )
    offset = begin + np.clip(fraction, 0.0, 1.0) * span
    width = np.divide(span, held * cells, out=np.zeros(held.shape), where=held > 0.0)
    return SliverRows(offset, width)


def _square_chord(
    offset_across: NDArrayFloatType, cos: float, sin: float
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Return where a pixel's square lies along a line at each offset across the line.

    A point at ``a`` along the line of nodes and ``b`` across it is at ``(-a * sin + b * cos,
    a * cos + b * sin)`` from the pixel's center in (v, u).  The square is the points where
    both are within half a pixel.

    Parameters:
        offset_across: The offset ``b`` of each line across the line of nodes.
        cos: The cosine of the line's position angle.
        sin: The sine of the line's position angle.

    Returns:
        The smallest and largest ``a`` inside the square at each ``b``, equal or reversed
        where the line misses the square.
    """
    low = np.full(offset_across.shape, -np.inf)
    high = np.full(offset_across.shape, np.inf)
    # v = -a * sin + b * cos and u = a * cos + b * sin, each within half a pixel.
    for slope, intercept in ((-sin, offset_across * cos), (cos, offset_across * sin)):
        if abs(slope) < _SLIVER_PARALLEL_EPS:
            outside = np.abs(intercept) > 0.5
            low = np.where(outside, np.inf, low)
            high = np.where(outside, -np.inf, high)
            continue
        ends = ((-0.5 - intercept) / slope, (0.5 - intercept) / slope)
        low = np.maximum(low, np.minimum(*ends))
        high = np.minimum(high, np.maximum(*ends))
    return low, high


@dataclass(frozen=True)
class SliverPixels:
    """The pixels of a ring system seen edge-on, integrated over their samples.

    Parameters:
        pixels: The flat indices of the integrated pixels.
        intensity: Each pixel's ring light, with the planet's shadow in it.
        transmission: Each pixel's transmission, within 0 and 1.
        covered: Whether any of the pixel's points carries optical depth.
        planetshine: Each pixel's planetshine, or None where it was not asked for.
        los_depth: Each pixel's line-of-sight depth in the ring plane, taken at its nearest
            point that holds a share of its opacity, or NaN where no point carries opacity.
    """

    pixels: NDArrayIntType
    intensity: NDArrayFloatType
    transmission: NDArrayFloatType
    covered: NDArrayBoolType
    planetshine: NDArrayFloatType | None
    los_depth: NDArrayFloatType


def sliver_candidates(
    shape: tuple[int, int],
    *,
    half_width: float,
    outer_radius: float,
    center_v: float,
    center_u: float,
    projection: RingProjection,
) -> NDArrayBoolType:
    """Return the pixels whose squares can hold a sliver, from the ring geometry alone.

    Parameters:
        shape: The render grid's rows and columns.
        half_width: The half width of the band about the line of nodes.
        outer_radius: The outermost ring's radius, in render pixels.
        center_v: The ring center's v on the render grid.
        center_u: The ring center's u on the render grid.
        projection: The view on the render grid.  In perspective the outer circle's projected
            points, with the camera's offset from the ring center, bound the pixels along
            the line of nodes.

    Returns:
        A mask of the pixels within the band's width of the line of nodes and within the
        rings' reach along it, with a pixel's own reach added.
    """
    node = math.radians(projection.node_deg)
    cos, sin = math.cos(node), math.sin(node)
    reach = 0.5 * (abs(cos) + abs(sin))
    if projection.perspective:
        along_outer, _ = _projected_circle(outer_radius, projection)
        along_low = _SLIVER_EXTENT_SCALE * float(np.min(along_outer))
        along_high = _SLIVER_EXTENT_SCALE * float(np.max(along_outer))
        along_low -= _SLIVER_EXTENT_MARGIN_PX + reach
        along_high += _SLIVER_EXTENT_MARGIN_PX + reach
    else:
        along_limit = _SLIVER_EXTENT_SCALE * outer_radius + _SLIVER_EXTENT_MARGIN_PX + reach
        along_low, along_high = -along_limit, along_limit
    mask = np.zeros(shape, dtype=np.bool_)
    pu = np.arange(shape[1]) + PIXEL_CENTER_TO_CORNER_PX - center_u
    for first in range(0, shape[0], _SLIVER_STRIP_ROWS):
        rows = np.arange(first, min(first + _SLIVER_STRIP_ROWS, shape[0]))
        pv = (rows + PIXEL_CENTER_TO_CORNER_PX - center_v)[:, np.newaxis]
        across = pv * cos + pu[np.newaxis, :] * sin
        along = -pv * sin + pu[np.newaxis, :] * cos
        mask[rows] = (
            (np.abs(across) <= half_width + reach) & (along >= along_low) & (along <= along_high)
        )
    return mask


def _projected_circle(
    radius: float, projection: RingProjection
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Return points of a ring-plane circle's perspective projection along and across the line.

    A camera inside the circle sees part of the ring behind it, where the projection is not
    finite, and those points come back as infinite or NaN.

    Parameters:
        radius: The circle's radius, in render pixels.
        projection: The perspective view on the render grid.

    Returns:
        The points' positions along the line of nodes and across it, from the ring center's
        position, with the camera's offset included.
    """
    lam = np.linspace(0.0, 2.0 * math.pi, _SLIVER_RING_POINTS, endpoint=False)
    node = math.radians(projection.node_deg)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        dv, du = ring_sky_from_plane(np.full(lam.shape, radius), lam, projection=projection)
        along = -dv * math.sin(node) + du * math.cos(node)
        across = dv * math.cos(node) + du * math.sin(node)
    return along, across


def sliver_half_width(outer_radius: float, projection: RingProjection) -> float:
    """Return the half width of the band that holds a ring system seen edge-on, or 0.

    A ring system whose projected minor axis is a fraction of a pixel puts all of its light
    in a sliver of each pixel that holds it, while the pixel spans thousands of ring-plane
    pixels across the ring.  The radial footprint and a few samples of the pixel place such a
    sliver by the pixel grid as it moves across it.  The minor axis is the outermost ring's
    farthest distance from the line of nodes: ``outer_radius * sin(B)`` in the orthographic
    view, and in perspective the farthest of the ring's projected points, where the near arm
    lies farther out than the far arm.

    Parameters:
        outer_radius: The outermost ring's radius, in render pixels.
        projection: The view on the render grid.

    Returns:
        The half width, in render pixels, of the band about the line of nodes that holds the
        light, or 0 where the ring system is not a sliver, which includes rings without an
        outer edge.
    """
    if not math.isfinite(outer_radius):
        return 0.0
    if not projection.perspective:
        minor_axis_px = abs(math.sin(math.radians(projection.opening_deg_obs))) * outer_radius
    else:
        _, across = _projected_circle(outer_radius, projection)
        minor_axis_px = float(np.max(np.abs(across))) if np.isfinite(across).all() else math.inf
    if not minor_axis_px < _SLIVER_PX:
        return 0.0
    return _SLIVER_BAND_SCALE * max(minor_axis_px, 0.0)


AzimuthalFactor = Callable[[NDArrayFloatType, NDArrayFloatType], NDArrayFloatType]
"""Gives the system's azimuthal brightness factor at ring-plane points, from their radii and
longitudes."""

PlanetshineAt = Callable[
    [
        NDArrayFloatType,
        NDArrayFloatType,
        NDArrayFloatType,
        NDArrayFloatType,
        list[NDArrayFloatType],
    ],
    NDArrayFloatType,
]
"""Gives the planet's light at one-dimensional ring-plane points.

The arguments are the points' radii and longitudes, their optical depths and viewing cosines,
and, for each albedo and phase law, its share of the optical depth.
"""


def _sample_planetshine(
    field: RingTauField,
    r: NDArrayFloatType,
    lam: NDArrayFloatType,
    tau: NDArrayFloatType,
    mu: NDArrayFloatType,
    law_of_item: Sequence[int | None],
    planetshine_at: PlanetshineAt,
    *,
    phase_angle: float,
) -> NDArrayFloatType:
    """Return the planet's light at sample points, with the shares of their laws weighed."""
    flat_r, flat_lam = r.ravel(), lam.ravel()
    position = {id(item): index for index, item in enumerate(field.placed)}
    laws = max((law for law in law_of_item if law is not None), default=-1) + 1
    shares = [np.zeros(flat_r.shape) for _ in range(laws)]
    supplied = np.zeros(flat_r.shape)
    for item, sel, contribution in field._contributions(flat_r, flat_lam):
        law = law_of_item[position[id(item)]] if position[id(item)] < len(law_of_item) else None
        if item.layout.subtracts or item.troughs_only or law is None:
            continue
        positive = np.clip(contribution, 0.0, None)
        supplied[sel] += positive
        if item.brightness is not None:
            positive = positive * item.brightness(r=flat_r[sel], lam=flat_lam[sel])
        shares[law][sel] += positive
    # The sampled optical depth includes the gaps and propellers, so the shares of the laws
    # sum to one where any feature supplies light.
    scale = np.divide(1.0, supplied, out=np.zeros(flat_r.shape), where=supplied > 0.0)
    light = planetshine_at(
        flat_r, flat_lam, tau.ravel(), mu.ravel(), [share * scale for share in shares]
    )
    return light.reshape(r.shape)


def _sliver_across(field: RingTauField, half_width: float, projection: RingProjection) -> int:
    """Return the lattice's cells across the band, enough to resolve the narrowest feature.

    A cell across the band spans its share of the band's width divided by the sine of the
    opening angle in ring-plane radius.  A feature narrower than a few of those cells can
    fall between the lattice's rows, so the cells grow until the narrowest feature holds
    :data:`_SLIVER_CELLS_PER_FEATURE` of them, up to a limit.  A feature's radial width is the
    separation of its drawn boundaries, without the margin that the placement adds.

    Parameters:
        field: The ring system's optical depth.
        half_width: The half width of the band about the line of nodes.
        projection: The view on the render grid.

    Returns:
        The number of cells across the band.
    """
    widths = [
        item.layout.width if item.outer_orbit is None else item.outer_orbit.a - item.orbit.a
        for item in field.placed
    ]
    positive = [float(width) for width in widths if width is not None and width > 0.0]
    mu = abs(math.sin(math.radians(projection.opening_deg_obs)))
    if not positive or mu <= 0.0:
        return _SLIVER_ACROSS
    needed = math.ceil(_SLIVER_CELLS_PER_FEATURE * 2.0 * half_width / (mu * min(positive)))
    return int(min(max(needed, _SLIVER_ACROSS), _SLIVER_ACROSS_MAX))


def sliver_pixels(
    candidates: NDArrayBoolType,
    *,
    half_width: float,
    field: RingTauField,
    center_v: float,
    center_u: float,
    projection: RingProjection,
    sun: RingSun,
    planet: Spheroid | None,
    multiple_mu: float,
    mu0: float,
    face_lit: bool,
    phase_angle: float,
    law_of_item: Sequence[int | None] = (),
    planetshine_at: PlanetshineAt | None = None,
    azimuthal_factor: AzimuthalFactor | None = None,
) -> SliverPixels:
    """Integrate the pixels of a ring system seen edge-on over samples of the pixel.

    Each pixel takes the mean over a lattice of points in the part of its square that lies
    within ``half_width`` of the line of nodes, which is where the rings are.  The lattice is
    aligned with the line.  A point has the ring light of its own optical depth and viewing
    cosine, darkened by the planet's shadow where the point lies in it, and the transmission
    of its own optical depth.  The mean is exact in the limit of many points whatever the
    pixel's footprint, so a sliver that crosses the pixel grid keeps its light.

    Parameters:
        candidates: The pixels that may hold ring light, as a mask of the render grid.
        half_width: The half width of the band about the line of nodes, from
            :func:`sliver_half_width`.
        field: The ring system's optical depth.
        center_v: The ring center's v on the render grid.
        center_u: The ring center's u on the render grid.
        projection: The view on the render grid.
        sun: The Sun's direction in the ring frame.
        planet: The planet, in render-grid units, or None for no shadow.
        multiple_mu: The viewing cosine at which the multiple-scattering table is read.
        mu0: The sine of the Sun's elevation, the cosine that the light takes.
        face_lit: Whether the observer sees the face that the Sun lights.
        phase_angle: The phase angle in radians.
        law_of_item: For each of the field's placed features, the position in the planet's
            light of the albedo and phase law that it has, or None for a gap.
        planetshine_at: Gives the planet's light at ring-plane points, from their radii,
            longitudes, optical depths, viewing cosines, and each law's share of the optical
            depth, or None for no planetshine.
        azimuthal_factor: Gives the system's azimuthal brightness factor at ring-plane points
            from their radii and longitudes, or None for a system without azimuthal
            structure.  It scales each point's light, and its planetshine, where the point
            lies.

    Returns:
        The integrated pixels, with the planet's light where ``planetshine_at`` is given.
    """
    pixels = np.flatnonzero(candidates)
    cos, sin = (
        math.cos(math.radians(projection.node_deg)),
        math.sin(math.radians(projection.node_deg)),
    )
    reach = 0.5 * (abs(cos) + abs(sin))
    # The lattice's rows across the band, and its points along the line of nodes.
    cells = _sliver_across(field, half_width, projection)
    along = (np.arange(_SLIVER_ALONG) + 0.5) / _SLIVER_ALONG
    batch = max(1, _SLIVER_BATCH_SAMPLES // (_SLIVER_ALONG * cells))
    intensity = np.zeros(pixels.size)
    transmission = np.ones(pixels.size)
    covered = np.zeros(pixels.size, dtype=np.bool_)
    shine = np.zeros(pixels.size)
    los_depth = np.full(pixels.size, np.nan)
    arms: dict[float, CircleArms] = {}
    for start in range(0, pixels.size, batch):
        flat = pixels[start : start + batch]
        rows, cols = np.divmod(flat, candidates.shape[1])
        pv = rows + PIXEL_CENTER_TO_CORNER_PX - center_v
        pu = cols + PIXEL_CENTER_TO_CORNER_PX - center_u
        # The pixel's center is this far from the line of nodes, across it.
        distance = pv * cos + pu * sin
        low = np.maximum(-reach, -half_width - distance)
        high = np.minimum(reach, half_width - distance)
        # Each lattice row lies across the line at ``offset_across``, within the part of the
        # band that the features' radial spans reach, and holds the chord of the pixel's square
        # along the line there.
        lattice = sliver_rows(
            field.placed,
            projection,
            along_center=-pv * sin + pu * cos,
            across_center=distance,
            reach=reach,
            low=low,
            high=high,
            cells=cells,
            arms=arms,
        )
        offset_across = lattice.offset
        chord_low, chord_high = _square_chord(offset_across, cos, sin)
        chord = np.maximum(chord_high - chord_low, 0.0)
        chord_low = np.where(chord > 0.0, chord_low, 0.0)
        offset_along = chord_low[:, :, np.newaxis] + along * chord[:, :, np.newaxis]
        offset_v = -offset_along * sin + offset_across[:, :, np.newaxis] * cos
        offset_u = offset_along * cos + offset_across[:, :, np.newaxis] * sin
        # Each point stands for the cell of its row's chord and the row's width.
        cell = chord * lattice.width / _SLIVER_ALONG
        weight = np.broadcast_to(cell[:, :, np.newaxis], offset_v.shape).reshape(flat.size, -1)
        # The chords' midpoint sum can pass the pixel's area by a little; no pixel holds more.
        weight = weight / np.maximum(weight.sum(axis=1, keepdims=True), 1.0)
        dv = (pv[:, np.newaxis, np.newaxis] + offset_v).reshape(flat.size, -1)
        du = (pu[:, np.newaxis, np.newaxis] + offset_u).reshape(flat.size, -1)
        r, lam, x, y = ring_plane_from_sky(dv, du, projection=projection)
        tau = field.tau(r.ravel(), lam.ravel()).reshape(r.shape)
        ap, albedo, gain = (
            part.reshape(r.shape)
            for part in field.mean_photometry(r.ravel(), lam.ravel(), phase_angle=phase_angle)
        )
        mu = ring_view_cosine(x, y, projection=projection)
        light = ring_reflection_factor(tau, mu, mu0, lit=face_lit) * ap
        light = light + gain * ring_multiple_scattering(tau, albedo, multiple_mu, mu0, lit=face_lit)
        if planet is not None:
            with np.errstate(invalid='ignore'):
                light = light * (planet_shadow_function(r, lam, sun=sun, planet=planet) >= 0.0)
        factor = None if azimuthal_factor is None else azimuthal_factor(r, lam)
        if factor is not None:
            light = light * factor
        part = slice(start, start + flat.size)
        if planetshine_at is not None:
            # The planet's light varies slowly, so one in _SHINE_STRIDE of each pixel's
            # points that carry optical depth stands for the pixel's covered weight.  The
            # choice moves one point along the line from each lattice row to the next, so
            # the chosen points of a covered pixel reach every position along the line.
            held = (tau > 0.0) & (weight > 0.0)
            rank = np.cumsum(held, axis=1) - 1
            row = np.arange(held.shape[1]) // _SLIVER_ALONG
            chosen = held & ((rank + row) % _SHINE_STRIDE == 0)
            owner = np.nonzero(chosen)[0]
            light_chosen = _sample_planetshine(
                field,
                r[chosen],
                lam[chosen],
                tau[chosen],
                mu[chosen],
                law_of_item,
                planetshine_at,
                phase_angle=phase_angle,
            )
            if factor is not None:
                light_chosen = light_chosen * factor[chosen]
            picked = np.bincount(owner, weights=weight[chosen], minlength=flat.size)
            total = np.bincount(owner, weights=weight[chosen] * light_chosen, minlength=flat.size)
            mean = np.divide(total, picked, out=np.zeros(flat.size), where=picked > 0.0)
            shine[part] = mean * (weight * held).sum(axis=1)
        intensity[part] = (weight * light).sum(axis=1)
        opacity = weight * (1.0 - np.exp(-tau / mu))
        transmission[part] = 1.0 - opacity.sum(axis=1)
        # The pixel is as deep as the nearest point at which the opacity, summed from the
        # front, reaches a share of the pixel's total.  That is the material that an observer
        # sees first, and the sum does not depend on how finely the pixel is sampled.
        opaque = opacity.sum(axis=1, keepdims=True)
        points_depth = ring_los_depth(x, y, projection=projection)
        front = np.argsort(-points_depth, axis=1)
        summed = np.cumsum(np.take_along_axis(opacity, front, axis=1), axis=1)
        reached = np.argmax(summed >= _SLIVER_DEPTH_SHARE * opaque, axis=1)
        nearest = np.take_along_axis(points_depth, front, axis=1)[np.arange(flat.size), reached]
        los_depth[part] = np.where(opaque[:, 0] > 0.0, nearest, -np.inf)
        covered[part] = ((tau > 0.0) & (weight > 0.0)).any(axis=1)
    los_depth[~np.isfinite(los_depth)] = np.nan
    return SliverPixels(
        pixels,
        intensity,
        transmission,
        covered,
        None if planetshine_at is None else shine,
        los_depth,
    )
