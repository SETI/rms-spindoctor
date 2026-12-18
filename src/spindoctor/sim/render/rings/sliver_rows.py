"""The rows across the band that a sliver pixel is integrated over.

A ring system seen edge-on puts its light in a band about the line of nodes that is thinner than
a pixel, and :func:`spindoctor.sim.render.rings.shadows.sliver_pixels` integrates each pixel over
rows of points across that band.  A feature that is narrower than the spacing of evenly spaced
rows can fall between them.  The optical depth is exactly zero outside each feature's radial
span, so only the part of the band that a span can reach holds light.  This module finds, for
each pixel, the across-offsets that the spans reach and lays the rows over those.  A narrow
ringlet then holds its own rows however far it lies from the other features.

A ring-plane circle of radius ``r`` projects to two arms on either side of the line of nodes, and
at each position ``a`` along the line an arm has one offset ``b`` across it.  The feature whose
span is ``[lo, hi]`` lies, at ``a``, between the arms of the circle at ``hi`` and those of the
circle at ``lo``, or between the two arms of the circle at ``hi`` where ``a`` lies beyond the
circle at ``lo``.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from spindoctor.sim.render.rings.footprint import PlacedFeature
from spindoctor.sim.shared.ring_projection import RingProjection, ring_sky_from_plane
from spindoctor.support.types import NDArrayFloatType

__all__ = ['CircleArms', 'SliverRows', 'sliver_rows']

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
    """
    along_arms: list[NDArrayFloatType] = []
    across_arms: list[NDArrayFloatType] = []
    for start in (0.0, math.pi):
        lam = start + np.linspace(0.0, math.pi, _ARM_POINTS + 1)
        dv, du = ring_sky_from_plane(np.full(lam.shape, radius), lam, projection=projection)
        along = -dv * sin + du * cos
        across = dv * cos + du * sin
        finite = np.isfinite(along) & np.isfinite(across)
        order = np.argsort(along[finite])
        along_arms.append(along[finite][order])
        across_arms.append(across[finite][order])
    return CircleArms((along_arms[0], along_arms[1]), (across_arms[0], across_arms[1]))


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
