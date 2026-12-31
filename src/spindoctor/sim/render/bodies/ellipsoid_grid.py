"""The pixel grids the ellipsoid body renderer works on.

The renderer (:mod:`spindoctor.sim.render.bodies.ellipsoid`) lays a body out on
two grids: the *working grid* it draws the silhouette and shades on (the render
grid when it is finer than the detector, or otherwise the anti-aliasing supersample
grid), and the
*detector grid*, one point per detector pixel, where surface detail is computed
before it is interpolated onto the working grid.  The body is projected onto each
grid by :func:`~spindoctor.sim.shared.ellipsoid.project_ellipsoid`, the projection
the navigator's predicted body uses too.  This module finds the box the body
covers, carries values from one grid to the other, and marks the regions the
renderer treats specially: the silhouette and the coverage of the pixels crossed by
the outline, the band along the limb, the cells along the day-night edge, and the
cells where the relief surface point seen by a pixel pulls away from the one seen by its
neighbor.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from spindoctor.sim.render.bodies.craters import CraterSite
from spindoctor.sim.render.bodies.relief import ReliefField
from spindoctor.sim.shared.body_view import (
    BodyView,
    perspective_reach_px,
    view_axes,
    view_sight_points,
)
from spindoctor.sim.shared.ellipsoid import EllipsoidProjection
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType, NDArrayIntType

__all__ = [
    'CraterPlane',
    'OutlineCoverage',
    'bilinear_upsample',
    'body_box',
    'coverage_mask',
    'crater_plane_site',
    'cubic_upsample',
    'day_night_edge_cells',
    'expand_to_working_grid',
    'light_crossed_pixels',
    'limb_band',
    'neighboring_cells',
    'relief_view',
    'silhouette_coverage',
    'silhouette_mask',
    'stretched_sight_cells',
]

# Cells by which the day-night edge of a supersampled relief body is widened before
# its relief normals and shadows are computed on the working grid there.  Off the
# edge, interpolated tilts have less variance than the terrain, and the night-side
# clamp turns that into a darkening.  With the tilt interpolated by a cubic spline
# the margin matters little: on five test bodies it keeps the light's center
# within 0.0009 px of shading wholly on the working grid, against 0.0014 px with no
# margin, and it costs little.
_DAY_NIGHT_MARGIN_CELLS = 3
# Detector cells kept around the silhouette when a body is cropped to its box; one
# cell covers the bilinear interpolation's reach and one more the outline's.
_BOX_MARGIN_CELLS = 2
# Rows of a plane tested at a time where the body is in perspective.
_VIEW_STRIP_ROWS = 64
# The distance from 1 within which a pixel's distance is tested exactly when pixels are counted.
_COUNT_LEVEL_DELTA = 1e-9
# The relative slack on the ends of a perspective row's span, for the rounding of its roots.
_ROOT_SLACK = 1e-9
# The largest squared distance of the camera from the body, in semi-axes, at which a perspective
# row's span is trusted.  The span's coefficients subtract terms of about that size, whose rounding
# (100 times the machine epsilon, for the sums) must stay far below the count's level delta.
_SPAN_MAX_CAMERA_SQ = _COUNT_LEVEL_DELTA / (100.0 * float(np.finfo(np.float64).eps))
# The factor by which the points two neighboring detector cells see on the relief
# surface may lie farther apart than the points they would see on the smooth
# surface before the pair is shaded on the working grid.
_SIGHT_STRETCH_LIMIT = 2.0


@dataclass(frozen=True)
class CraterPlane:
    """The detector grid crater centers are drawn on, when it is not the drawn grid.

    A body too large to be drawn whole is drawn on a box of a larger grid that holds
    all of it.  Its craters are laid out on that larger grid, so they stay in place
    on the body's surface whichever part of it is drawn.  A body turned by a planted
    roll lays its craters out on the grid the unrolled body would use: the frame, or
    the larger grid holding the unrolled body.  That grid can be smaller than the
    drawn one, as when the unrolled body fits in the frame and the rolled one is
    drawn on a canvas reaching past it, and its origin is then negative.

    Parameters:
        shape: The plane's rows and columns, in detector pixels.
        origin: The plane row and column of the drawn detector grid's first pixel,
            negative when the drawn grid starts before the plane.
    """

    shape: tuple[int, int]
    origin: tuple[int, int]


def crater_plane_site(
    plane: CraterPlane, detector_grid: EllipsoidProjection
) -> tuple[CraterSite, int]:
    """The crater site of a plane, and the number of its pixels inside the body.

    A plane pixel lies inside the body when its center lies strictly inside the
    smooth outline, as on the detector grid
    (:func:`~spindoctor.sim.shared.ellipsoid.project_ellipsoid`), with the same
    arithmetic.  The site tests pixels as they are drawn, and the count tests only
    the pixels near the limb of each row (:func:`_count_inside_by_rows`), so a plane
    far larger than the frame takes little time or memory.  The count is the one
    testing every pixel gives, so a site whose count is positive always finds a
    pixel inside.

    Parameters:
        plane: The plane.
        detector_grid: The body projected onto the drawn detector grid.

    Returns:
        The site and the count of plane pixels inside the body.
    """
    n_rows, n_cols = plane.shape
    center_v = detector_grid.center[0] + plane.origin[0]
    center_u = detector_grid.center[1] + plane.origin[1]

    view = detector_grid.view

    def dist_sq(rows: NDArrayFloatType, cols: NDArrayFloatType) -> NDArrayFloatType:
        """The squared normalized ellipse distance of plane pixels by row and column."""
        v = (rows + PIXEL_CENTER_TO_CORNER_PX) - center_v
        u = (cols + PIXEL_CENTER_TO_CORNER_PX) - center_u
        if view is not None:
            return np.asarray(
                view_sight_points(
                    v,
                    u,
                    view=view,
                    geometry=detector_grid.geometry,
                    cos_rz=detector_grid.cos_rz,
                    sin_rz=detector_grid.sin_rz,
                )[2],
                dtype=np.float64,
            )
        v_rot = v * detector_grid.cos_rz - u * detector_grid.sin_rz
        u_rot = v * detector_grid.sin_rz + u * detector_grid.cos_rz
        return np.asarray(
            (v_rot / detector_grid.semi_a_outline) ** 2
            + (u_rot / detector_grid.semi_b_outline) ** 2,
            dtype=np.float64,
        )

    def inside(indices: NDArrayIntType) -> NDArrayBoolType:
        """Whether each flat plane index lies inside the body."""
        rows, cols = np.divmod(indices, n_cols)
        return np.asarray(dist_sq(rows.astype(np.float64), cols.astype(np.float64)) < 1.0)

    v = (np.arange(n_rows, dtype=np.float64) + PIXEL_CENTER_TO_CORNER_PX) - center_v
    if view is None:
        # Along one row the squared distance is the quadratic a u**2 + b u + c in u.  With
        # finite semi-axes, a is always positive.
        p_sq = (1.0 / detector_grid.semi_a_outline) ** 2
        q_sq = (1.0 / detector_grid.semi_b_outline) ** 2
        cos_rz = detector_grid.cos_rz
        sin_rz = detector_grid.sin_rz
        count = _count_inside_by_rows(
            n_cols,
            dist_sq,
            span=_ellipse_column_span(
                quad_a=p_sq * sin_rz * sin_rz + q_sq * cos_rz * cos_rz,
                quad_b=2.0 * v * sin_rz * cos_rz * (q_sq - p_sq),
                pq_v_sq=p_sq * q_sq * v * v,
                center_u=center_u,
            ),
        )
        return CraterSite(shape=plane.shape, inside=inside, origin=plane.origin), count

    span = _view_column_span(detector_grid, view, v=v, center_u=center_u)
    if span is not None:
        count = _count_inside_by_rows(n_cols, dist_sq, span=span)
    else:
        # The camera's lines of sight to a row do not cut a bounded span from it, as
        # where the camera stands inside the cone of sight about the body.  Each pixel of
        # the box that holds the outline is tested.
        reach = perspective_reach_px(
            max(detector_grid.semi_a, detector_grid.semi_b, detector_grid.semi_c), view
        )
        count = _count_inside_in_view(
            plane.shape, dist_sq, center=(center_v, center_u), reach=reach
        )
    return CraterSite(shape=plane.shape, inside=inside, origin=plane.origin), count


def _count_inside_in_view(
    shape: tuple[int, int],
    dist_sq: Callable[[NDArrayFloatType, NDArrayFloatType], NDArrayFloatType],
    *,
    center: tuple[float, float],
    reach: float,
) -> int:
    """Count a plane's pixels inside the body's perspective outline.

    This is the count for an outline whose rows the perspective conic does not bound
    (:func:`_view_column_span`).  Every pixel in the box that holds the outline is
    tested, a strip of rows at a time.

    Parameters:
        shape: The plane's rows and columns.
        dist_sq: The squared normalized outline distance by row and column.
        center: The body center's row and column on the plane, in pixel corner coordinates.
        reach: How far the outline reaches from the center, in pixels.

    Returns:
        The number of plane pixels strictly inside the outline.
    """
    n_rows, n_cols = shape
    row_lo = max(0, math.floor(center[0] - reach) - 1)
    row_hi = min(n_rows, math.ceil(center[0] + reach) + 1)
    col_lo = max(0, math.floor(center[1] - reach) - 1)
    col_hi = min(n_cols, math.ceil(center[1] + reach) + 1)
    cols = np.arange(col_lo, col_hi, dtype=np.float64)[np.newaxis, :]
    count = 0
    for start in range(row_lo, row_hi, _VIEW_STRIP_ROWS):
        rows = np.arange(start, min(start + _VIEW_STRIP_ROWS, row_hi), dtype=np.float64)
        count += int(np.count_nonzero(dist_sq(rows[:, np.newaxis], cols) < 1.0))
    return count


# The columns a body can cover in each row of a plane, as a function of the level of the
# squared outline distance: per row, whether any column lies below the level, and the
# first and last such column's coordinates.
_ColumnSpan = Callable[[float], tuple[NDArrayBoolType, NDArrayFloatType, NDArrayFloatType]]


def _ellipse_column_span(
    *,
    quad_a: float,
    quad_b: NDArrayFloatType,
    pq_v_sq: NDArrayFloatType,
    center_u: float,
) -> _ColumnSpan:
    """The columns where an orthographic outline's distance lies below a level, per row.

    Along each row the squared distance is the quadratic ``a u**2 + b u + c`` in u.  Its
    discriminant at level ``L``, ``b**2 - 4 a (c - L)``, equals ``4 a L - 4 p**2 q**2
    v**2``, with ``p`` and ``q`` the inverse semi-axes of the outline and ``v`` the row's
    offset from the center.  It is computed in that form.  The form is accurate to the
    rounding of its terms however elongated the outline.

    Parameters:
        quad_a: The quadratic's ``a``, the same for every row.
        quad_b: The quadratic's ``b`` for each row.
        pq_v_sq: ``p**2 q**2 v**2`` for each row.
        center_u: The body center u on the plane.

    Returns:
        The span function.
    """
    offset = center_u - PIXEL_CENTER_TO_CORNER_PX

    def span(level: float) -> tuple[NDArrayBoolType, NDArrayFloatType, NDArrayFloatType]:
        """Where the distance is below ``level``: per row, any, and the column bounds."""
        disc = 4.0 * quad_a * level - 4.0 * pq_v_sq
        root = np.sqrt(np.maximum(disc, 0.0))
        return (
            disc > 0.0,
            (-quad_b - root) / (2.0 * quad_a) + offset,
            (-quad_b + root) / (2.0 * quad_a) + offset,
        )

    return span


def _view_column_span(
    detector_grid: EllipsoidProjection,
    view: BodyView,
    *,
    v: NDArrayFloatType,
    center_u: float,
) -> _ColumnSpan | None:
    """The columns where a perspective outline's distance lies below a level, per row.

    The camera stands at ``c`` from the body's center, in the body's own axes divided by
    its semi-axes.  A pixel's line of sight has direction ``d``, linear in the pixel's
    column through ``d = p + t q`` with ``t`` the column's offset over the focal length.
    The line meets the body when its miss distance ``|c x d| / |d|`` lies below 1, and
    below ``sqrt(L)`` for the level ``L`` of the squared distance
    (:func:`~spindoctor.sim.shared.body_view.view_sight_points`).  That is the quadratic
    ``(|c|**2 - L) |d|**2 - (c . d)**2 < 0`` in ``t``.  Its leading coefficient is
    positive when the cone of sight about the body does not reach the image plane's
    horizon.  The row's columns are then those between its roots, when they lie ahead of
    the camera and not behind it.  The half discriminant
    is ``K (|cq p - cp q|**2 - K |p x q|**2)`` with ``K = |c|**2 - L``, ``cp = c . p``,
    and ``cq = c . q``.  This form is free of the cancellation of the plain one.  The root
    of larger size comes from the quadratic formula and the other from the product of
    the roots.  Both stay accurate for a body far longer than wide.

    Parameters:
        detector_grid: The body projected onto the drawn detector grid, in perspective.
        view: The camera.
        v: Each row's v relative to the body center, in pixels.
        center_u: The body center u on the plane.

    Returns:
        The span function, or None when the quadratic's leading coefficient is not
        positive at one of the two levels of the count, or when the camera stands so far
        from the body, in semi-axes, that the coefficients' rounding exceeds the count's
        level delta.  The rows then lack a trusted span.  Every pixel is tested.
    """
    geometry = detector_grid.geometry
    e1, e2, toward = view_axes(view, detector_grid.cos_rz, detector_grid.sin_rz)
    semi = (geometry.semi_a, geometry.semi_b, geometry.semi_c)
    cam_x, cam_y, cam_z = geometry.to_body(0.0, 0.0, view.focal)
    cam = (cam_x / semi[0], cam_y / semi[1], cam_z / semi[2])
    cam_sq = cam[0] ** 2 + cam[1] ** 2 + cam[2] ** 2
    dv_f = (view.axis_dv + v) / view.focal
    # The direction at column offset 0 (p) and its change per unit offset (q), divided by
    # the semi-axes.
    p_body = geometry.to_body(
        e1[1] * dv_f + e1[2], e2[1] * dv_f + e2[2], toward[1] * dv_f + toward[2]
    )
    q_body = geometry.to_body(e1[0], e2[0], toward[0])
    p = [np.asarray(p_body[i], dtype=np.float64) / semi[i] for i in range(3)]
    q = [float(q_body[i]) / semi[i] for i in range(3)]
    p_sq = p[0] ** 2 + p[1] ** 2 + p[2] ** 2
    cp = cam[0] * p[0] + cam[1] * p[1] + cam[2] * p[2]
    cq = cam[0] * q[0] + cam[1] * q[1] + cam[2] * q[2]
    q_sq = q[0] ** 2 + q[1] ** 2 + q[2] ** 2
    pq = p[0] * q[0] + p[1] * q[1] + p[2] * q[2]
    cross_sq = (
        (p[1] * q[2] - p[2] * q[1]) ** 2
        + (p[2] * q[0] - p[0] * q[2]) ** 2
        + (p[0] * q[1] - p[1] * q[0]) ** 2
    )
    turn_sq = (
        (cq * p[0] - cp * q[0]) ** 2 + (cq * p[1] - cp * q[1]) ** 2 + (cq * p[2] - cp * q[2]) ** 2
    )
    # A pixel's column offset from the optical axis is t * focal, so its plane column is
    # that offset, less the body center's offset from the axis, plus the center's column
    # and less half a pixel.
    shift = center_u - PIXEL_CENTER_TO_CORNER_PX - view.axis_du

    def lead(level: float) -> float:
        """The quadratic's leading coefficient at ``level``."""
        return (cam_sq - level) * q_sq - cq * cq

    def span(level: float) -> tuple[NDArrayBoolType, NDArrayFloatType, NDArrayFloatType]:
        """Where the distance is below ``level``: per row, any, and the column bounds."""
        k = cam_sq - level
        a = lead(level)
        half_b = k * pq - cp * cq
        disc = k * (turn_sq - k * cross_sq)
        root = np.sqrt(np.maximum(disc, 0.0))
        big = -(half_b + np.where(half_b >= 0.0, root, -root))
        c0 = k * p_sq - cp * cp
        with np.errstate(divide='ignore', invalid='ignore'):
            first = big / a
            second = np.where(big != 0.0, c0 / big, first)
        # The conic holds the lines that meet the body, ahead of the camera or behind it.
        # Its columns lie on one side of the column where the line of sight is
        # perpendicular to the camera's offset from the body, because the camera's
        # distance exceeds the body's.  A row whose columns lie on the far side meets
        # the body behind the camera, where no pixel sees it.
        ahead = cp + 0.5 * (first + second) * cq < 0.0
        low = np.minimum(first, second) * view.focal + shift
        high = np.maximum(first, second) * view.focal + shift
        # The roots carry the rounding of the conic's coefficients, which grows with their
        # size.  The span is widened above the level 1 and narrowed below it to match.
        slack = _ROOT_SLACK * (np.abs(low) + np.abs(high)) * (1.0 if level > 1.0 else -1.0)
        return (disc > 0.0) & ahead, low - slack, high + slack

    if cam_sq > _SPAN_MAX_CAMERA_SQ:
        return None
    if lead(1.0 + _COUNT_LEVEL_DELTA) <= 0.0 or lead(1.0 - _COUNT_LEVEL_DELTA) <= 0.0:
        return None
    return span


def _count_inside_by_rows(
    n_cols: int,
    dist_sq: Callable[[NDArrayFloatType, NDArrayFloatType], NDArrayFloatType],
    *,
    span: _ColumnSpan,
) -> int:
    """Count a plane's pixels inside the body row by row, testing those near the limb.

    Along each row the span function (:func:`_ellipse_column_span` or
    :func:`_view_column_span`) gives the columns where the distance lies below
    ``1 - delta`` and those where it lies below ``1 + delta``, with ``delta`` 1e-9.  A
    row without a column below ``1 + delta`` has all its pixels outside.  The span's ends are
    good to far less than a column.  A pixel a column or more inside the first span is
    inside the body whatever the rounding of the distance.  A pixel a column or more
    outside the second is outside it.  The pixels between are tested with ``dist_sq``,
    the arithmetic the site tests a candidate with.  On 400 random orthographic outlines
    and on outlines up to 1e7 times as long as they are wide, each with a pixel on its
    limb, the count equals testing every pixel.  Its cost grows with the plane's rows
    instead of its area.

    Parameters:
        n_cols: The plane's columns.
        dist_sq: The squared normalized outline distance by row and column.
        span: The columns covered by each row below a level of the distance.

    Returns:
        The number of plane pixels whose distance is below 1.
    """
    delta = _COUNT_LEVEL_DELTA
    near, near_lo, near_hi = span(1.0 + delta)
    sure, sure_lo, sure_hi = span(1.0 - delta)
    last = float(n_cols - 1)
    # The candidates: every column that can lie inside the body, on the plane.
    cand_lo = np.clip(np.floor(near_lo) - 1.0, 0.0, last).astype(np.int64)
    cand_hi = np.clip(np.ceil(near_hi) + 1.0, -1.0, last).astype(np.int64)
    cand_hi = np.where(near, cand_hi, cand_lo - 1)
    # The columns certainly inside, among the candidates.
    in_lo = np.maximum(np.ceil(sure_lo) + 1.0, cand_lo).astype(np.int64)
    in_hi = np.minimum(np.floor(sure_hi) - 1.0, cand_hi).astype(np.int64)
    certain = near & sure & (in_lo <= in_hi)
    in_lo = np.where(certain, in_lo, cand_hi + 1)
    in_hi = np.where(certain, in_hi, cand_hi)
    count = int(np.sum(np.maximum(in_hi - in_lo + 1, 0)))
    # The rest of the candidates, before and after the certain columns, are tested.
    rows = np.arange(near.size)
    for start, stop in ((cand_lo, in_lo), (in_hi + 1, cand_hi + 1)):
        lengths = np.maximum(stop - start, 0)
        total = int(lengths.sum())
        if total == 0:
            continue
        row_of = np.repeat(rows, lengths).astype(np.float64)
        col_of = np.repeat(start, lengths) + (
            np.arange(total) - np.repeat(np.cumsum(lengths) - lengths, lengths)
        )
        count += int(np.count_nonzero(dist_sq(row_of, col_of.astype(np.float64)) < 1.0))
    return count


def bilinear_upsample(field: NDArrayFloatType, factor: int) -> NDArrayFloatType:
    """Bilinearly upsample a field by an integer factor (pixel-center aligned).

    Output sample ``i`` lands at ``(i + PIXEL_CENTER_TO_CORNER_PX) / factor -
    PIXEL_CENTER_TO_CORNER_PX`` in the input field's pixel centric coordinates:
    the output row is lifted to pixel corner coordinates, rescaled to the input
    grid, and lowered again for the array lookup.  Borders clamp to the nearest
    input sample.

    Parameters:
        field: The 2-D input field.
        factor: Integer upsampling factor (1 returns the input unchanged).

    Returns:
        The ``(rows * factor, cols * factor)`` upsampled field.
    """
    if factor == 1:
        return field
    n_v, n_u = field.shape

    def _axis(n: int) -> tuple[NDArrayIntType, NDArrayIntType, NDArrayFloatType]:
        centers = (
            np.arange(n * factor, dtype=np.float64) + PIXEL_CENTER_TO_CORNER_PX
        ) / factor - PIXEL_CENTER_TO_CORNER_PX
        low = np.clip(np.floor(centers).astype(np.intp), 0, n - 1)
        high = np.minimum(low + 1, n - 1)
        weight = np.clip(centers - low, 0.0, 1.0)
        return low, high, weight

    row_lo, row_hi, row_w = _axis(n_v)
    col_lo, col_hi, col_w = _axis(n_u)
    rows = field[row_lo, :] * (1.0 - row_w)[:, np.newaxis] + field[row_hi, :] * row_w[:, np.newaxis]
    return rows[:, col_lo] * (1.0 - col_w) + rows[:, col_hi] * col_w


def cubic_upsample(
    field: NDArrayFloatType, factor: int, *, out: NDArrayFloatType | None = None
) -> NDArrayFloatType:
    """Upsample a field by an integer factor with a cubic spline (pixel-center aligned).

    Output samples land where :func:`bilinear_upsample` puts them, and borders
    continue the nearest input sample.

    Parameters:
        field: The 2-D input field.
        factor: Integer upsampling factor (1 returns the input unchanged).
        out: A float64 array of the upsampled shape to write the result into, or None
            for a new one; a caller upsampling several fields in turn can reuse one.
            A factor of 1 leaves it untouched.

    Returns:
        The ``(rows * factor, cols * factor)`` upsampled field (``out`` when given
        and the factor is above 1).

    Raises:
        ValueError: If ``out`` is given and is not a float64 array of the upsampled
            shape.
    """
    if factor == 1:
        return field
    if out is not None:
        shape = (field.shape[0] * factor, field.shape[1] * factor)
        if out.shape != shape:
            raise ValueError(f'out has shape {out.shape}; the upsampled field has shape {shape}')
        if out.dtype != np.float64:
            raise ValueError(f'out has dtype {out.dtype}; it must be float64')
    if out is not None and field.dtype == np.float64:
        ndimage.zoom(field, factor, output=out, order=3, grid_mode=True, mode='nearest')
        return out
    if out is not None:
        # Another dtype is interpolated in its own dtype and then converted, as it is
        # without out, so reusing a buffer leaves every sample as it was.
        np.copyto(out, ndimage.zoom(field, factor, order=3, grid_mode=True, mode='nearest'))
        return out
    return np.asarray(
        ndimage.zoom(field, factor, order=3, grid_mode=True, mode='nearest'),
        dtype=np.float64,
    )


def body_box(
    detector_grid: EllipsoidProjection, field: ReliefField | None
) -> tuple[slice, slice] | None:
    """The detector rows and columns the body's silhouette can touch, plus a margin.

    The margin of two cells keeps every interpolation that reaches the silhouette
    inside the box, so shading the box alone changes no pixel the silhouette
    covers.

    Parameters:
        detector_grid: The body's projection onto the detector grid.
        field: The relief realization, or None for the smooth limb.

    Returns:
        The ``(rows, cols)`` slices, or None when the body misses the frame.
    """
    delta_cap = 0.0 if field is None else max(abs(field.h_min), abs(field.h_max))
    # The reach is two detector pixels beyond the outline whatever the body's size;
    # a body smaller than a pixel still reaches the cells its silhouette touches.
    reach = (
        1.0
        + delta_cap
        + 2.0 / max(min(detector_grid.semi_a_outline, detector_grid.semi_b_outline), 1e-9)
    )
    inside = detector_grid.ellipse_dist_sq < reach * reach
    rows = np.flatnonzero(inside.any(axis=1))
    cols = np.flatnonzero(inside.any(axis=0))
    if rows.size == 0:
        return None
    n_rows, n_cols = inside.shape
    margin = _BOX_MARGIN_CELLS
    return (
        slice(max(int(rows[0]) - margin, 0), min(int(rows[-1]) + margin + 1, n_rows)),
        slice(max(int(cols[0]) - margin, 0), min(int(cols[-1]) + margin + 1, n_cols)),
    )


def limb_band(grid: EllipsoidProjection, field: ReliefField, *, width_px: float) -> NDArrayBoolType:
    """The pixels within ``width_px`` of the relief outline's reach on either side.

    Parameters:
        grid: The body's projection onto the grid to select on.
        field: The relief realization; its extremes bound how far the outline
            departs from the smooth limb.
        width_px: The band's half-width beyond the outline's reach, in ``grid``
            pixels.

    Returns:
        The band mask on ``grid``.  When the band's inner edge reaches the body
        center, the band is the whole disc out to its outer edge, the center
        included.
    """
    delta_cap = max(abs(field.h_min), abs(field.h_max))
    margin = width_px / max(min(grid.semi_a_outline, grid.semi_b_outline), 1e-9)
    low = max(0.0, 1.0 - delta_cap - margin)
    high = 1.0 + delta_cap + margin
    limb_dist_sq = grid.limb_distance_sq
    band = limb_dist_sq < high * high
    if low > 0.0:
        band &= limb_dist_sq > low * low
    return band


def day_night_edge_cells(lit: NDArrayBoolType) -> NDArrayBoolType:
    """The detector cells along the day-night edge, widened by a margin.

    A cell is on the edge when it or one of its eight neighbors lies on the other
    side; the edge is then widened by three cells all round.

    Parameters:
        lit: Detector-grid mask of the cells whose surface faces the sun.

    Returns:
        The edge cells on the detector grid.
    """
    square = np.ones((3, 3), dtype=np.bool_)
    edge = ndimage.binary_dilation(lit, structure=square) & ~ndimage.binary_erosion(
        lit, structure=square, border_value=1
    )
    if _DAY_NIGHT_MARGIN_CELLS == 0:
        # scipy reads zero iterations as "repeat until nothing changes".
        return np.asarray(edge, dtype=np.bool_)
    widened = ndimage.binary_dilation(edge, structure=square, iterations=_DAY_NIGHT_MARGIN_CELLS)
    return np.asarray(widened, dtype=np.bool_)


def neighboring_cells(cells: NDArrayBoolType) -> NDArrayBoolType:
    """The marked detector cells and their eight neighbors.

    Parameters:
        cells: A detector-grid mask.

    Returns:
        The mask widened by one cell all round.
    """
    if not cells.any():
        return cells.copy()
    square = np.ones((3, 3), dtype=np.bool_)
    return np.asarray(ndimage.binary_dilation(cells, structure=square), dtype=np.bool_)


def expand_to_working_grid(cells: NDArrayBoolType, up_factor: int) -> NDArrayBoolType:
    """Mark every working-grid pixel of the marked detector cells.

    Parameters:
        cells: A detector-grid mask.
        up_factor: Pixels of the working grid per detector pixel.

    Returns:
        The mask on the working grid.
    """
    return np.repeat(np.repeat(cells, up_factor, axis=0), up_factor, axis=1)


def relief_view(grid: EllipsoidProjection) -> tuple[float, float]:
    """The direction toward the observer in the relief field's frame.

    The field lives on the unit sphere the body's surface coordinates lie on, its
    pole along semi-axis c.  The line of sight, turned into that space by the
    semi-axes, leans toward the pole along semi-axis a by the sub-observer latitude.

    Parameters:
        grid: The body's projection.

    Returns:
        The direction's components along semi-axis a and semi-axis c.
    """
    if grid.sin_lat == 0.0:
        return 0.0, 1.0
    view_x = grid.sin_lat / grid.semi_a
    view_z = grid.cos_lat / grid.semi_c
    norm = math.hypot(view_x, view_z)
    return view_x / norm, view_z / norm


def relief_distance(grid: EllipsoidProjection, field: ReliefField) -> float | None:
    """The camera's distance from the body's center in the relief field's frame.

    The field lives on the unit sphere the surface coordinates lie on.  The camera stands
    ``focal`` pixels from the center along the line of sight.  The semi-axes turn that
    line into the field's space (:func:`relief_view`).

    Parameters:
        grid: The body's projection.
        field: The relief realization.

    Returns:
        The distance in unit-sphere radii, or None where the view is orthographic.

    Raises:
        ValueError: The camera stands within the relief's tallest height of the body's
            center, so it may be inside the relief surface and the outline's envelope is
            unbounded.
    """
    if grid.view is None:
        return None
    distance = grid.view.focal * math.hypot(grid.sin_lat / grid.semi_a, grid.cos_lat / grid.semi_c)
    if distance <= 1.0 + field.h_max:
        raise ValueError(
            f'the camera stands {distance:.4g} body radii from the center, within the '
            f'relief height of {field.h_max:.4g} above the surface; move the camera away '
            'or lower the relief'
        )
    return distance


def silhouette_mask(grid: EllipsoidProjection, field: ReliefField | None) -> NDArrayBoolType:
    """The body's silhouette on the working grid, relief-perturbed when on.

    With relief, ``e_adj = e / (1 + delta(theta))`` places the limb at
    ``r_ellipse * (1 + delta)``, with ``delta`` the relief surface's outline
    envelope (:meth:`~spindoctor.sim.render.bodies.relief.ReliefField.outline_delta`);
    the perturbation only matters in a band ``|e - 1| <= |delta|_max`` around
    the smooth limb, so azimuths and the outline are evaluated on that band
    only.

    The relief azimuth ``phi`` is the elliptical parametric angle in the
    body's rotated frame, NOT the image azimuth about the body center: the
    relief field is attached to the body, so the outline, the shading, and
    the cast shadows read one consistent surface under any in-plane rotation.
    For a circular disc the two conventions coincide.

    A sample exactly on the outline lies outside the body, for the smooth limb and
    the relief outline alike.  On the smooth limb the surface faces sideways and
    shows no area, so the navigator's predicted body leaves the sample dark;
    leaving it out of the outline too keeps it dark here and keeps two smooth
    bodies whose limbs touch there from both claiming it.  Point sampling can never
    make a body with nearly zero relief match the smooth body exactly at a sample
    on the smooth limb: wherever the relief outline lies outside the limb, however
    slightly, that sample falls inside the body and is lit.

    Parameters:
        grid: The body's projection onto the working grid.
        field: The relief realization, or None for the smooth limb.

    Returns:
        The pixels inside the body.
    """
    limb_dist_sq = grid.limb_distance_sq
    mask = limb_dist_sq < 1.0
    if field is not None:
        # Checked before the band, so that a frame lying wholly inside the disc is refused too.
        distance = relief_distance(grid, field)
        delta_cap = max(abs(field.h_min), abs(field.h_max)) * 1.001 + 1e-12
        low = max(0.0, 1.0 - delta_cap)
        high = 1.0 + delta_cap
        band = (limb_dist_sq > low * low) & (limb_dist_sq < high * high)
        if band.any():
            e_band = np.sqrt(limb_dist_sq[band])
            # Body-attached azimuth: the rotated-frame elliptical parametric
            # angle (identical to the image azimuth for a circular disc).
            phi = np.arctan2(
                grid.u_rot[band] / grid.semi_b_outline, grid.v_rot[band] / grid.semi_a_outline
            )
            delta = field.outline_delta(phi, view=relief_view(grid), distance=distance)
            mask[band] = e_band < 1.0 + delta
    return mask


@dataclass(frozen=True)
class OutlineCoverage:
    """The fraction of each pixel crossed by the outline that lies inside the body.

    Parameters:
        rows: The rows of the pixels crossed by the outline.
        cols: Their columns.
        fraction: The fraction of each pixel inside the body, in [0, 1].
    """

    rows: NDArrayIntType
    cols: NDArrayIntType
    fraction: NDArrayFloatType


def silhouette_coverage(
    grid: EllipsoidProjection, field: ReliefField | None, *, subsamples: int
) -> tuple[NDArrayBoolType, OutlineCoverage | None]:
    """The pixels whose centers lie inside the body, and the crossed pixels' coverage.

    Parameters:
        grid: The body's projection onto the working grid, or onto a box of it.
        field: The relief realization, or None for the smooth limb.
        subsamples: The number of points along each axis on which each pixel crossed by
            the outline is sampled (:func:`_outline_coverage`).  At 1 each pixel is
            covered or not by its center alone (:func:`silhouette_mask`).

    Returns:
        The pixels whose centers lie inside the body, and the coverage of the pixels
        crossed by the outline, or None when ``subsamples`` is 1.
    """
    inside = silhouette_mask(grid, field)
    if subsamples == 1:
        return inside, None
    return inside, _outline_coverage(grid, field, inside, subsamples=subsamples)


def coverage_mask(inside: NDArrayBoolType, edge: OutlineCoverage | None) -> NDArrayFloatType:
    """The fraction of each pixel covered by the body.

    Parameters:
        inside: The pixels whose centers lie inside the body.
        edge: The coverage of the pixels crossed by the outline, or None to take each
            pixel in ``inside`` as wholly covered and every other pixel as uncovered.

    Returns:
        The coverage, in [0, 1].
    """
    mask = inside.astype(np.float64)
    if edge is not None:
        mask[edge.rows, edge.cols] = edge.fraction
    return mask


def light_crossed_pixels(
    shaded: NDArrayFloatType, inside: NDArrayBoolType, edge: OutlineCoverage | None
) -> None:
    """Light each covered pixel centered outside the body from its neighbors inside.

    A pixel crossed by the outline can be partly covered while its center lies outside
    the body.  There the shading takes the values at the limb, where a law can give 0.
    Each such pixel takes the mean light of its neighbors, among the eight around it,
    whose centers lie inside.  The light changes little across one pixel of a grid finer
    than the detector's.  If a pixel on the grid's edge has neighbors inside the body only
    beyond the edge, it keeps the light at its own center.

    Parameters:
        shaded: The light at each pixel's center, updated in place.
        inside: The pixels whose centers lie inside the body.
        edge: The coverage of the pixels crossed by the outline, or None to leave
            ``shaded`` as it is.
    """
    if edge is None:
        return
    outer = (edge.fraction > 0.0) & ~inside[edge.rows, edge.cols]
    rows, cols = edge.rows[outer], edge.cols[outer]
    total = np.zeros(rows.size)
    count = np.zeros(rows.size)
    n_rows, n_cols = inside.shape
    for step_v in (-1, 0, 1):
        for step_u in (-1, 0, 1):
            near_v = rows + step_v
            near_u = cols + step_u
            on_grid = (near_v >= 0) & (near_v < n_rows) & (near_u >= 0) & (near_u < n_cols)
            near_v = np.clip(near_v, 0, n_rows - 1)
            near_u = np.clip(near_u, 0, n_cols - 1)
            lit = on_grid & inside[near_v, near_u]
            total += np.where(lit, shaded[near_v, near_u], 0.0)
            count += lit
    near_lit = count > 0
    shaded[rows[near_lit], cols[near_lit]] = total[near_lit] / count[near_lit]


def _outline_coverage(
    grid: EllipsoidProjection,
    field: ReliefField | None,
    inside: NDArrayBoolType,
    *,
    subsamples: int,
) -> OutlineCoverage:
    """The coverage of the pixels crossed by the outline, from samples spread over each.

    A pixel's coverage is the fraction of its area inside the body.  Each pixel crossed
    by the outline is sampled on a grid of ``subsamples`` x ``subsamples`` points spread
    evenly over it, the points of a grid supersampled by ``subsamples``.  Each point is
    tested as :func:`silhouette_mask` tests a pixel center, and the pixel's coverage is
    the fraction of its points inside the body.

    A pixel is taken to be crossed by the outline when one of the eight pixels around it
    lies on the other side of the outline (:func:`_crossed_pixels`).  A straight outline
    that crosses a pixel always leaves one of those neighbors' centers on the far side, so
    each pixel crossed by such an outline is sampled.

    Parameters:
        grid: The body's projection onto the working grid.
        field: The relief realization, or None for the smooth limb.
        inside: The pixels whose centers lie inside the body
            (:func:`silhouette_mask`).
        subsamples: The number of points along each axis of a pixel.

    Returns:
        The pixels crossed by the outline and their coverage.
    """
    rows, cols = np.nonzero(_crossed_pixels(grid, field, inside))
    offsets = (np.arange(subsamples, dtype=np.float64) + PIXEL_CENTER_TO_CORNER_PX) / subsamples
    offsets -= PIXEL_CENTER_TO_CORNER_PX
    v_px = grid.v_coords[rows, cols][:, np.newaxis, np.newaxis] + offsets[:, np.newaxis]
    u_px = grid.u_coords[rows, cols][:, np.newaxis, np.newaxis] + offsets[np.newaxis, :]
    points = _points_projection(grid, v_px, u_px)
    fraction = (
        silhouette_mask(points, field).reshape(rows.size, subsamples * subsamples).mean(axis=1)
    )
    return OutlineCoverage(rows=rows, cols=cols, fraction=fraction)


def _crossed_pixels(
    grid: EllipsoidProjection, field: ReliefField | None, inside: NDArrayBoolType
) -> NDArrayBoolType:
    """The pixels that have one of their eight neighbors on the other side of the outline.

    The pixels one step beyond the grid's edge are tested as :func:`silhouette_mask` tests
    a pixel center.  Where the body runs off the grid, a pixel on the grid's edge is then
    marked as crossed exactly as on a larger grid that holds the body.

    Parameters:
        grid: The body's projection onto the working grid.
        field: The relief realization, or None for the smooth limb.
        inside: The pixels whose centers lie inside the body.

    Returns:
        The pixels crossed by the outline.
    """
    crossed = np.zeros_like(inside)
    for (rows_a, cols_a), (rows_b, cols_b) in _NEIGHBOR_PAIRS:
        differ = inside[rows_a, cols_a] != inside[rows_b, cols_b]
        crossed[rows_a, cols_a] |= differ
        crossed[rows_b, cols_b] |= differ
    # The lines of pixels one step beyond the top, bottom, left, and right edges, each
    # running one pixel past both ends so that the corners' diagonal neighbors are in it.
    n_rows, n_cols = inside.shape
    v_first, u_first = grid.v_coords[0, 0], grid.u_coords[0, 0]
    across = np.arange(-1, n_cols + 1, dtype=np.float64)
    down = np.arange(-1, n_rows + 1, dtype=np.float64)
    lines_v = (np.full(n_cols + 2, -1.0), np.full(n_cols + 2, float(n_rows)), down, down)
    lines_u = (across, across, np.full(n_rows + 2, -1.0), np.full(n_rows + 2, float(n_cols)))
    beyond = silhouette_mask(
        _points_projection(
            grid, v_first + np.concatenate(lines_v), u_first + np.concatenate(lines_u)
        ),
        field,
    )
    top, bottom, left, right = np.split(beyond, np.cumsum([n_cols + 2, n_cols + 2, n_rows + 2]))
    for edge, line in (
        ((0, slice(None)), top),
        ((-1, slice(None)), bottom),
        ((slice(None), 0), left),
        ((slice(None), -1), right),
    ):
        pixels = inside[edge]
        crossed[edge] |= (pixels != line[:-2]) | (pixels != line[1:-1]) | (pixels != line[2:])
    return crossed


# The pairs of overlapping slices that line each pixel up with its neighbor to the right,
# below, below and to the right, and below and to the left.
_NEIGHBOR_PAIRS = (
    ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
    ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
    ((slice(None, -1), slice(None, -1)), (slice(1, None), slice(1, None))),
    ((slice(None, -1), slice(1, None)), (slice(1, None), slice(None, -1))),
)


def _points_projection(
    grid: EllipsoidProjection, v_px: NDArrayFloatType, u_px: NDArrayFloatType
) -> EllipsoidProjection:
    """The projection at points of a grid, given by their offsets from the body center.

    Parameters:
        grid: The body's projection onto the grid.
        v_px: Each point's v relative to the body center, before rotation, in the grid's
            pixels.
        u_px: Each point's u, of a shape that broadcasts with ``v_px``.

    Returns:
        The projection, whose arrays have the shape that ``v_px`` and ``u_px`` broadcast to.
    """
    v_coords, u_coords = np.broadcast_arrays(v_px, u_px)
    limb_dist_sq: NDArrayFloatType | None = None
    if grid.view is not None:
        v_rot, u_rot, ellipse_dist_sq, limb_dist_sq = view_sight_points(
            v_px,
            u_px,
            view=grid.view,
            geometry=grid.geometry,
            cos_rz=grid.cos_rz,
            sin_rz=grid.sin_rz,
        )
    else:
        v_rot = v_px * grid.cos_rz - u_px * grid.sin_rz
        u_rot = v_px * grid.sin_rz + u_px * grid.cos_rz
        ellipse_dist_sq = (v_rot / grid.semi_a_outline) ** 2 + (u_rot / grid.semi_b_outline) ** 2
    return replace(
        grid,
        v_coords=v_coords,
        u_coords=u_coords,
        v_rot=v_rot,
        u_rot=u_rot,
        ellipse_dist_sq=ellipse_dist_sq,
        limb_dist_sq=limb_dist_sq,
    )


def stretched_sight_cells(seen: NDArrayFloatType, smooth: NDArrayFloatType) -> NDArrayBoolType:
    """The cells whose view of the relief surface pulls away from a neighbor's.

    Two neighboring cells (sharing a side) are marked when the points they see on
    the relief surface lie more than twice as far apart as the points they
    would see on the smooth surface.  That happens where a ridge hides the terrain
    behind it, so that the point seen jumps from the ridge to the terrain beyond, and
    where a slope is seen nearly edge-on.

    Parameters:
        seen: The parameter-space directions the cells see on the relief surface,
            grid shape plus ``(3,)``.
        smooth: The directions they would see on the smooth surface, the same shape.

    Returns:
        The marked cells.
    """
    marked = np.zeros(seen.shape[:-1], dtype=np.bool_)
    for axis in (0, 1):
        if seen.shape[axis] < 2:
            continue
        apart = np.linalg.norm(np.diff(seen, axis=axis), axis=-1)
        expected = np.linalg.norm(np.diff(smooth, axis=axis), axis=-1)
        pulled = apart > _SIGHT_STRETCH_LIMIT * expected
        if axis == 0:
            marked[:-1] |= pulled
            marked[1:] |= pulled
        else:
            marked[:, :-1] |= pulled
            marked[:, 1:] |= pulled
    return marked
