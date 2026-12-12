"""Pixels whose radius is too curved for a straight radial footprint.

A pixel's footprint is one pixel long along the radial direction, which holds where the
radius is nearly linear across the pixel square.  Where it is not, as near the end of a
nearly edge-on ellipse, a boundary curves across the square and the straight footprint puts
the pixel's area at the wrong radii, so a thin band loses intensity.  Such a pixel is
integrated over its square: :class:`CurvedPixels` models the squared radius to second order
from the neighbors, which is exact for an orthographic view, and gives the fraction of the
square inside any radius (:meth:`CurvedPixels.area_below`) and the radii the square spans
(:meth:`CurvedPixels.span`).  :func:`find_curved_pixels` picks the pixels.

The model is exact for an orthographic view only.  In a perspective view the radius is
not quadratic, so a pixel is curved there only where the model's span holds the true radius
at the square's corners, edge midpoints, and center, and reaches no lower than
:data:`CANDIDATE_REACH_PX` below the pixel's radius; any other pixel keeps the straight
footprint, which crosses each boundary within its reach of the pixel.

The distribution of radius over the square replaces the footprint's uniform distribution:
the renderer cuts the footprint at the boundaries inside the square as it does a straight
one (:mod:`spindoctor.sim.render.rings.footprint`), and weighs each piece by its area.

The two integrations differ in error, and the first has a part that curvature does not
bound.  A pixel that stays straight has its radius within :data:`CURVATURE_TOLERANCE` of
a line across its square, which limits the error from the radius's curvature alone.  The
footprint also spreads the pixel's area evenly along the radial direction, while a square
crossed by a linear radius whose gradient runs diagonally to the pixel's axes spreads it
as a trapezoid.  With the gradient at 45 degrees, a boundary at 0.2 of a footprint from the
center has 0.74284 of the square inside it against the footprint's 0.7, and the two differ
by 0.043 of the pixel at most (measured over boundary offsets), however straight the
radius.  A curved pixel has each coverage summed by the midpoint rule over
:data:`AREA_SAMPLES` columns; over 3000 random pixels at 512 columns the largest error
measured was 1.1e-4 of the pixel, a little more than ``AREA_SAMPLES ** -1.5`` (8.6e-5),
the rate at which the rule converges where a chord's length has a square-root edge.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from spindoctor.sim.render.rings.profiles import FOOTPRINT_HALF_WIDTH_PX
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType, NDArrayIntType

__all__ = [
    'AREA_SAMPLES',
    'CANDIDATE_REACH_PX',
    'CURVATURE_TOLERANCE',
    'CurvedPixels',
    'find_curved_pixels',
]

CURVATURE_TOLERANCE: float = 2.0e-2
"""The largest departure of a pixel's radius from linear that the straight footprint keeps.

A pixel whose radius departs from a line across its square by more than this fraction of
a footprint (the radial scale), or of the width of a feature narrower than that, is
integrated over the square instead (see :class:`CurvedPixels`).  The tolerance limits only
the error from the radius's curvature; the straight footprint's even spread along the
radius differs from the square's by a further amount (see the module docstring).
"""

CANDIDATE_REACH_PX: float = 0.5 * 2.0**0.5
"""How far, in footprints, a boundary below a pixel's radius can still lie in its square.

The radius is convex across a pixel, so it is nowhere below its tangent plane at the
center, which falls by at most half the sum of the two gradient components, and that is at
most this many footprints.  A boundary further below the center's radius than this
cannot touch the square; one above it can, by up to the footprint margin (the most the
radius changes across the square).
"""

AREA_SAMPLES: int = 512
"""How many columns of its square a curved pixel's area below a radius is summed over."""

# Rounding slack in comparing a modeled square's reach with the candidate reach.
_REACH_SLACK: float = 1.0e-9
# How many candidate pixels are tested for curvature at once.
_CURVE_CHUNK: int = 1 << 17
# How many (pixel, radius) pairs have their area below the radius computed at once.
_AREA_CHUNK: int = 2048


@dataclass(frozen=True)
class CurvedPixels:
    """The pixels whose radius is too curved across the pixel for a straight footprint.

    A pixel's footprint is a straight interval of one pixel along the radial direction,
    which holds where the radius is nearly linear across the pixel square.  Near the end
    of a nearly edge-on ellipse the radius is not: the square straddles the minor axis,
    where the radius is not monotonic across it, and the interval puts the pixel's area
    at the wrong radii.  Such a pixel has its squared radius modeled to second order
    from its neighbors, which is exact for an orthographic view, and the footprint is
    the distribution of radius over the square: a boundary's coverage is the area of the
    square on its inside, and the footprint reaches from the square's smallest radius to
    its largest.

    The model is ``q(p) = r0 + 2 a . p + (1/2) p . H p`` at ``p = (u, v)``, the offset
    from the pixel center in render-grid pixels, with ``H`` the Hessian's three distinct
    entries.  A pixel is curved where ``sqrt(q)`` departs from its tangent line by more
    than :data:`CURVATURE_TOLERANCE` footprints at the corners, the edge midpoints, or the
    center, the model is convex, and the square's radii overlap the radii that the
    features cover.

    Parameters:
        pixels: The flat grid indices of the curved pixels, sorted.
        radius: Each pixel's center radius.
        scale: Each pixel's radial scale.
        model: Each pixel's ``r0, a_u, a_v, h_uu, h_uv, h_vv``, one row per pixel.
        span_lo: Where the smallest radius of the square lies, in footprints from the
            pixel center.
        span_hi: Where the largest radius of the square lies, in the same units.
    """

    pixels: NDArrayIntType
    radius: NDArrayFloatType
    scale: NDArrayFloatType
    model: NDArrayFloatType
    span_lo: NDArrayFloatType
    span_hi: NDArrayFloatType

    @classmethod
    def empty(cls) -> 'CurvedPixels':
        """Return the set with no pixel.

        Returns:
            The empty set.
        """
        none = np.zeros(0, dtype=np.float64)
        return cls(
            pixels=np.zeros(0, dtype=np.int64),
            radius=none,
            scale=none,
            model=np.zeros((0, 6), dtype=np.float64),
            span_lo=none,
            span_hi=none,
        )

    def _lookup(self, pixels: NDArrayIntType) -> tuple[NDArrayIntType, NDArrayBoolType]:
        """Where each pixel is in the set, and whether it is."""
        if self.pixels.size == 0:
            return np.zeros(pixels.size, dtype=np.int64), np.zeros(pixels.size, dtype=np.bool_)
        found = np.minimum(np.searchsorted(self.pixels, pixels), self.pixels.size - 1)
        return found, self.pixels[found] == pixels

    def span(self, pixels: NDArrayIntType) -> tuple[NDArrayFloatType, NDArrayFloatType]:
        """Return where each pixel's footprint starts and ends.

        Parameters:
            pixels: Flat grid indices.

        Returns:
            For each pixel, the footprint's start and end in footprints from its center:
            -0.5 and 0.5 unless the pixel is curved, and the square's radii if it is.
        """
        found, hit = self._lookup(pixels)
        lo = np.full(pixels.size, -FOOTPRINT_HALF_WIDTH_PX, dtype=np.float64)
        hi = np.full(pixels.size, FOOTPRINT_HALF_WIDTH_PX, dtype=np.float64)
        if self.pixels.size:
            lo[hit] = self.span_lo[found[hit]]
            hi[hit] = self.span_hi[found[hit]]
        return lo, hi

    def contains(self, pixels: NDArrayIntType) -> NDArrayBoolType:
        """Return whether each pixel is curved.

        Parameters:
            pixels: Flat grid indices.

        Returns:
            One flag per pixel.
        """
        return self._lookup(pixels)[1]

    def area_below(self, pixels: NDArrayIntType, offsets: NDArrayFloatType) -> NDArrayFloatType:
        """Return the fraction of each curved pixel's square inside a radius.

        The square is cut into :data:`AREA_SAMPLES` columns along the axis of the larger
        curvature, and each column's length inside the radius is found exactly from the
        model's quadratic.  The sum is a midpoint rule over the columns, which converges at
        about ``AREA_SAMPLES ** -1.5`` of the pixel where the radius touches the square's
        edge or its tangent; the largest error measured is given in the module docstring.

        Parameters:
            pixels: Flat grid indices of curved pixels.
            offsets: The radii, in footprints from each pixel's center.

        Returns:
            The fraction of each square at or inside its radius.
        """
        found, _ = self._lookup(pixels)
        area = np.empty(pixels.size, dtype=np.float64)
        columns = (np.arange(AREA_SAMPLES) + 0.5) / AREA_SAMPLES - 0.5
        for start in range(0, pixels.size, _AREA_CHUNK):
            part = slice(start, start + _AREA_CHUNK)
            at = found[part]
            radius = self.radius[at] + offsets[part] * self.scale[at]
            r0, a_u, a_v, h_uu, h_uv, h_vv = (self.model[at, k][:, np.newaxis] for k in range(6))
            # Columns run along the axis of the smaller curvature, so the chord solves the
            # larger one's quadratic.
            swap = h_vv < h_uu
            a_c = np.where(swap, a_v, a_u)
            a_k = np.where(swap, a_u, a_v)
            h_c = np.where(swap, h_vv, h_uu)
            h_k = np.where(swap, h_uu, h_vv)
            beta = 2.0 * a_k + h_uv * columns
            gamma = r0 - (radius * radius)[:, np.newaxis] + 2.0 * a_c * columns
            gamma = gamma + 0.5 * h_c * columns * columns
            disc = beta * beta - 2.0 * h_k * gamma
            root = np.sqrt(np.maximum(disc, 0.0))
            low = np.clip((-beta - root) / h_k, -0.5, 0.5)
            high = np.clip((-beta + root) / h_k, -0.5, 0.5)
            inside = np.where(disc > 0.0, high - low, 0.0).mean(axis=1)
            # A radius below zero has no points inside it, whatever its square is.
            area[part] = np.where(radius > 0.0, inside, 0.0)
        return area


def find_curved_pixels(
    r: NDArrayFloatType,
    radial_scale: NDArrayFloatType,
    candidates: NDArrayIntType,
    widths: NDArrayFloatType,
    *,
    exact_radius: Callable[[NDArrayFloatType, NDArrayFloatType], NDArrayFloatType] | None = None,
) -> CurvedPixels:
    """Find which candidate pixels have a radius too curved for a straight footprint.

    A pixel is curved where its radius departs from its tangent line across its square
    by more than :data:`CURVATURE_TOLERANCE` of the smaller of one footprint and the
    narrowest feature that has a boundary in reach of it.  The departure bounds the error
    in each boundary's coverage of the pixel, and a feature narrower than a footprint
    covers only that fraction of the pixel, so the tolerance is taken against it.

    Parameters:
        r: The ring-plane radius at every pixel center.
        radial_scale: The radial scale at every pixel center.
        candidates: The flat grid indices of the pixels to test, in any order and with
            repeats: those that a boundary can reach (see :data:`CANDIDATE_REACH_PX`).
        widths: For each candidate, the width in ring-plane units of the feature whose
            boundary reaches it, or infinity for a feature with one boundary.
        exact_radius: For a view whose radius the neighbors model only approximately (a
            perspective view), the true radius at grid positions given as ``(v, u)`` in
            pixel-center indices; a pixel whose modeled span leaves out the true radius at
            its corners, edge midpoints, or center stays straight.  None where the model
            is exact.

    Returns:
        The curved pixels.  A pixel on the grid's outer rows or columns has no neighbor
        to model from and is never curved.
    """
    size_v, size_u = r.shape
    if candidates.size == 0:
        return CurvedPixels.empty()
    order = np.argsort(candidates, kind='stable')
    sorted_pixels = candidates[order]
    first = np.flatnonzero(np.concatenate([[True], sorted_pixels[1:] != sorted_pixels[:-1]]))
    unique = sorted_pixels[first]
    narrowest = np.minimum.reduceat(widths[order], first)
    rows, cols = np.divmod(unique, size_u)
    inside = (rows > 0) & (rows < size_v - 1) & (cols > 0) & (cols < size_u - 1)
    rows, cols, narrowest = rows[inside], cols[inside], narrowest[inside]
    parts = []
    with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
        for start in range(0, rows.size, _CURVE_CHUNK):
            part = slice(start, start + _CURVE_CHUNK)
            parts.append(
                _curved_among(
                    r, radial_scale, rows[part], cols[part], narrowest[part], exact_radius
                )
            )
    parts = [part for part in parts if part.pixels.size]
    if not parts:
        return CurvedPixels.empty()
    return CurvedPixels(
        pixels=np.concatenate([part.pixels for part in parts]),
        radius=np.concatenate([part.radius for part in parts]),
        scale=np.concatenate([part.scale for part in parts]),
        model=np.concatenate([part.model for part in parts]),
        span_lo=np.concatenate([part.span_lo for part in parts]),
        span_hi=np.concatenate([part.span_hi for part in parts]),
    )


def _curved_among(
    r: NDArrayFloatType,
    radial_scale: NDArrayFloatType,
    rows: NDArrayIntType,
    cols: NDArrayIntType,
    narrowest: NDArrayFloatType,
    exact_radius: Callable[[NDArrayFloatType, NDArrayFloatType], NDArrayFloatType] | None,
) -> CurvedPixels:
    """The curved pixels among those at ``rows`` and ``cols``, which have neighbors all round."""

    def square_at(dv: int, du: int) -> NDArrayFloatType:
        value = r[rows + dv, cols + du]
        return cast(NDArrayFloatType, value * value)

    r0 = square_at(0, 0)
    a_u = (square_at(0, 1) - square_at(0, -1)) / 4.0
    a_v = (square_at(1, 0) - square_at(-1, 0)) / 4.0
    h_uu = square_at(0, 1) - 2.0 * r0 + square_at(0, -1)
    h_vv = square_at(1, 0) - 2.0 * r0 + square_at(-1, 0)
    h_uv = (square_at(1, 1) - square_at(1, -1) - square_at(-1, 1) + square_at(-1, -1)) / 4.0
    det = h_uu * h_vv - h_uv * h_uv
    radius = r[rows, cols]
    scale = radial_scale[rows, cols]
    usable = np.isfinite(r0 + a_u + a_v + h_uu + h_vv + h_uv + scale)
    usable &= (radius >= 0.0) & (scale > 0.0) & (h_uu > 0.0) & (h_vv > 0.0) & (det > 0.0)
    model = np.stack([r0, a_u, a_v, h_uu, h_uv, h_vv], axis=1)

    def squared_radius_at(pu: NDArrayFloatType | float, pv: NDArrayFloatType | float) -> Any:
        q = r0 + 2.0 * (a_u * pu + a_v * pv)
        return q + 0.5 * (h_uu * pu * pu + 2.0 * h_uv * pu * pv + h_vv * pv * pv)

    half = FOOTPRINT_HALF_WIDTH_PX
    departure = np.zeros(rows.size, dtype=np.float64)
    true_lo = np.full(rows.size, np.inf)
    true_hi = np.zeros(rows.size, dtype=np.float64)
    for pu in (-half, 0.0, half):
        for pv in (-half, 0.0, half):
            # The radius is a cone at the ring center, which has no tangent line.
            line = radius + (a_u * pu + a_v * pv) / np.where(radius > 0.0, radius, 1.0)
            root = np.sqrt(np.maximum(squared_radius_at(pu, pv), 0.0))
            departure = np.maximum(departure, np.abs(root - line) / scale)
            if exact_radius is not None:
                true = exact_radius(rows + pv, cols + pu)
                true_lo = np.minimum(true_lo, true)
                true_hi = np.maximum(true_hi, true)
    departure = np.where(radius > 0.0, departure, np.inf)
    curved = usable & (departure > CURVATURE_TOLERANCE * np.minimum(1.0, narrowest / scale))
    keep = np.flatnonzero(curved)
    rows, cols = rows[keep], cols[keep]
    model = model[keep]
    radius, scale = radius[keep], scale[keep]
    r_min, r_max = _square_radius_range(model, det[keep])
    span_lo = (r_min - radius) / scale
    span_hi = (r_max - radius) / scale
    # The candidates were chosen on the square reaching no lower than CANDIDATE_REACH_PX below its
    # center, so a model whose square reaches lower would cut at boundaries that were never
    # candidates.  Where the true radius is known, the span must also hold the true radius
    # at the square's corners, edge midpoints, and center: a model whose span leaves one
    # out puts a boundary that the square holds outside it, which the straight footprint
    # does not.  Either failure leaves the pixel straight.
    within = span_lo >= -CANDIDATE_REACH_PX - _REACH_SLACK
    if exact_radius is not None:
        slack = CURVATURE_TOLERANCE * scale
        within &= (true_lo[keep] >= r_min - slack) & (true_hi[keep] <= r_max + slack)
    return CurvedPixels(
        pixels=cast(NDArrayIntType, rows * r.shape[1] + cols)[within],
        radius=radius[within],
        scale=scale[within],
        model=model[within],
        span_lo=span_lo[within],
        span_hi=span_hi[within],
    )


def _square_radius_range(
    model: NDArrayFloatType, det: NDArrayFloatType
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """The smallest and largest radius over each convex-modeled pixel square."""
    r0, a_u, a_v, h_uu, h_uv, h_vv = (model[:, k] for k in range(6))
    half = FOOTPRINT_HALF_WIDTH_PX

    def squared(pu: NDArrayFloatType | float, pv: NDArrayFloatType | float) -> Any:
        q = r0 + 2.0 * (a_u * pu + a_v * pv)
        return q + 0.5 * (h_uu * pu * pu + 2.0 * h_uv * pu * pv + h_vv * pv * pv)

    # The model is convex, so its largest value is at a corner.  Its smallest is at its
    # stationary point if that lies in the square, and otherwise on an edge, at the
    # edge's own minimum; the clipped stationary point is one more candidate.
    stationary_u = -2.0 * (h_vv * a_u - h_uv * a_v) / det
    stationary_v = -2.0 * (h_uu * a_v - h_uv * a_u) / det
    lowest = squared(np.clip(stationary_u, -half, half), np.clip(stationary_v, -half, half))
    highest = squared(half, half)
    for edge in (-half, half):
        lowest = np.minimum(
            lowest, squared(edge, np.clip(-(2.0 * a_v + h_uv * edge) / h_vv, -half, half))
        )
        lowest = np.minimum(
            lowest, squared(np.clip(-(2.0 * a_u + h_uv * edge) / h_uu, -half, half), edge)
        )
        highest = np.maximum(highest, squared(edge, -edge))
        highest = np.maximum(highest, squared(edge, edge))
    return np.sqrt(np.maximum(lowest, 0.0)), np.sqrt(np.maximum(highest, 0.0))
