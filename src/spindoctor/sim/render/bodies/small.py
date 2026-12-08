"""Image-side drawing of small bodies: a fine grid of their own, and point sources.

The ellipsoid and mesh rasterizers keep a body's light to about a percent once its
largest semi-axis spans several render pixels, but they lose or inflate the light of a
smaller body: one a third of a pixel across can vanish, and one a pixel across can come
out half again too bright.  So a body whose largest semi-axis is under
:data:`FINE_GRID_SEMI_AXIS_PX` render pixels, or under :data:`RESOLVED_SEMI_AXIS_PX`
detector pixels, is drawn by :func:`render_small_body` on a
grid of its own, finer than the render grid by a whole factor chosen so that its
shortest outline semi-axis spans at least :data:`FINE_GRID_TARGET_SEMI_AXIS_PX` fine
pixels, unless the
box would then pass :data:`FINE_GRID_MAX_PIXELS` fine pixels.  Each render
pixel then takes the mean of its fine pixels, which keeps the body's light, the fraction
of each pixel covered by its outline, and its haze halo.

A body under a pixel across reaches the camera as a star does: the camera's PSF, not the
body's outline, shapes its image.  Its light is deposited as a point mass at the
drawing's center of light, by the deposit used for stars
(:func:`~spindoctor.sim.render.radiance.stars.point_deposit`), so the PSF is its only
blur, as it is a star's.  A body whose largest semi-axis is at most
:data:`POINT_SOURCE_SEMI_AXIS_PX` detector pixels sends all of its light through the
point mass.  One whose largest semi-axis is at least :data:`RESOLVED_SEMI_AXIS_PX`
detector pixels sends all of it through the fine drawing, and between the two the share
of the point mass falls linearly with the semi-axis.  Both carry the same total light, so
the body's brightness does not jump as it grows.  The outline still covers what lies
behind the body by its true area, whichever way its light is drawn.  Each largest
semi-axis named here is that of the body's outline on the image
(:func:`outline_semi_axis`), so an ellipsoid long along the line of sight counts as
small when its outline is.
"""

import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np

from spindoctor.sim.render.bodies.atmosphere import HaloScreen
from spindoctor.sim.render.bodies.placement import (
    CANVAS_MARGIN_DETECTOR_PX,
    BodyCoverage,
    composite_halo,
)
from spindoctor.sim.render.radiance.stars import point_deposit
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.fields import value_or
from spindoctor.sim.scene.truth_body import Body
from spindoctor.sim.shared.ellipsoid import outline_semi_a
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'FINE_GRID_MAX_PIXELS',
    'FINE_GRID_SEMI_AXIS_PX',
    'FINE_GRID_TARGET_SEMI_AXIS_PX',
    'POINT_SOURCE_SEMI_AXIS_PX',
    'RESOLVED_SEMI_AXIS_PX',
    'is_small_body',
    'outline_semi_axis',
    'point_source_share',
    'render_small_body',
]

FINE_GRID_SEMI_AXIS_PX = 8.0
"""The largest semi-axis, in render pixels, under which a body is drawn on a fine grid.

At this size the rasterizers keep a body's light to about a percent.
"""

_MIN_OPEN_FRACTION = 1e-9
"""The open share of a render pixel under which the body counts as covering it fully."""

FINE_GRID_MAX_PIXELS = 4_000_000
"""The most fine pixels a small body's drawing box may hold, which bounds its memory.

A body whose box would need more takes a coarser factor, so its largest semi-axis spans
fewer than :data:`FINE_GRID_TARGET_SEMI_AXIS_PX` fine pixels.  The box itself is never
larger than the image and the body together, so a box over this many render pixels,
drawn at a factor of 1, takes no more memory than the image does.
"""

FINE_GRID_TARGET_SEMI_AXIS_PX = 128.0
"""The fewest fine pixels the shortest semi-axis of a small body's outline spans.

At this size a body's drawn light is within 0.05 percent of its disc-integrated light.
"""

POINT_SOURCE_SEMI_AXIS_PX = 0.5
"""The largest semi-axis, in detector pixels, of a body drawn wholly as a point mass."""

RESOLVED_SEMI_AXIS_PX = 1.0
"""The smallest semi-axis, in detector pixels, of a body drawn wholly on its fine grid."""

#: Draws one body into an image, as
#: :func:`~spindoctor.sim.render.bodies.render.render_single_body` does.
BodyDrawer = Callable[..., tuple[NDArrayBoolType, dict[str, Any]]]


def _outline_semi_axes(body: Body) -> tuple[float, float]:
    """The largest and the shortest semi-axis of a body's outline on the image.

    An ellipsoid's outline has semi-axis b and the semi-axis the pole projects to, which
    the sub-observer latitude foreshortens
    (:func:`~spindoctor.sim.shared.ellipsoid.outline_semi_a`), so the axis along the
    line of sight does not count.  A mesh body's outline is known only once its mesh is
    built, so its largest and shortest semi-axes stand in.

    Parameters:
        body: The body, its semi-axes on the render grid.

    Returns:
        Tuple of (largest, shortest), in render pixels.
    """
    semi_a, semi_b, semi_c = body.semi_axes_px()
    if body.shape_model == 'polyhedral_mesh':
        return max(semi_a, semi_b, semi_c), min(semi_a, semi_b, semi_c)
    sub_observer_lat = math.radians(value_or(body.sub_observer_lat_deg, 0.0))
    projected_a = outline_semi_a(semi_a, semi_c, sub_observer_lat)
    return max(projected_a, semi_b), min(projected_a, semi_b)


def outline_semi_axis(body: Body) -> float:
    """The largest semi-axis of a body's outline on the image.

    Parameters:
        body: The body, its semi-axes on the render grid.

    Returns:
        The largest semi-axis of the outline (see :func:`_outline_semi_axes`), in render
        pixels.
    """
    return _outline_semi_axes(body)[0]


def is_small_body(body: Body, grid: RenderGrid) -> bool:
    """Whether a body on the render grid is drawn on a fine grid of its own.

    Parameters:
        body: The body, its semi-axes on the render grid.
        grid: The render grid.

    Returns:
        True when the largest semi-axis of its outline (:func:`outline_semi_axis`) is
        under :data:`FINE_GRID_SEMI_AXIS_PX` render pixels, or under
        :data:`RESOLVED_SEMI_AXIS_PX` detector pixels, so that part of its light goes
        into a point mass however fine the render grid is.
    """
    semi_axis = outline_semi_axis(body)
    return semi_axis < FINE_GRID_SEMI_AXIS_PX or grid.to_detector(semi_axis) < RESOLVED_SEMI_AXIS_PX


def point_source_share(semi_axis_px: float) -> float:
    """The share of a small body's light deposited as a point mass.

    Parameters:
        semi_axis_px: The body's largest semi-axis, in detector pixels.

    Returns:
        1 at or below :data:`POINT_SOURCE_SEMI_AXIS_PX`, 0 at or above
        :data:`RESOLVED_SEMI_AXIS_PX`, and linear in the semi-axis between them.
    """
    span = RESOLVED_SEMI_AXIS_PX - POINT_SOURCE_SEMI_AXIS_PX
    return float(np.clip((RESOLVED_SEMI_AXIS_PX - semi_axis_px) / span, 0.0, 1.0))


def _block_mean(plane: NDArrayFloatType, factor: int) -> NDArrayFloatType:
    """The mean of each ``factor`` by ``factor`` block of a plane.

    Parameters:
        plane: The plane, whose sides are whole multiples of ``factor``.
        factor: The block side.

    Returns:
        The plane of block means.
    """
    rows, cols = plane.shape[0] // factor, plane.shape[1] // factor
    blocks = plane.reshape(rows, factor, cols, factor)
    means: NDArrayFloatType = blocks.mean(axis=(1, 3))
    return means


def _full_plane(
    shape: tuple[int, int], box: tuple[slice, slice], values: NDArrayFloatType, *, fill: float
) -> NDArrayFloatType:
    """A plane of ``shape`` holding ``fill``, with ``values`` written over ``box``.

    Parameters:
        shape: The plane's rows and columns.
        box: Where ``values`` go.
        values: The box-sized values.
        fill: The value everywhere else.

    Returns:
        The plane.
    """
    plane = np.full(shape, fill, dtype=np.float64)
    plane[box] = values
    return plane


def render_small_body(
    img: NDArrayFloatType,
    body: Body,
    *,
    center_v: float,
    center_u: float,
    reach_px: float,
    body_reach_px: float,
    draw: BodyDrawer,
    body_streams_seed: int,
    body_index: int,
    grid: RenderGrid,
    margin: int,
    roll_deg: float,
    psf_sigma: float,
) -> tuple[NDArrayBoolType, dict[str, Any]]:
    """Draw a small body on a fine grid of its own and composite it over the image.

    The body's box, laid out by :func:`_fine_layout` on whole detector pixels, is
    drawn on a grid ``factor`` times
    finer than the render grid by ``draw``, with every length the body states in
    detector pixels converted through that grid.  Each render pixel of the box takes
    the mean of its fine pixels.  A body under a pixel across then has its light, in
    the share :func:`point_source_share` gives, moved into a point mass at the
    drawing's center of light.  The halo goes over the image first, then the body by
    its coverage, as :func:`~spindoctor.sim.render.bodies.placement.finish_single_body`
    composites a body drawn on the render grid.

    Parameters:
        img: Image array to composite over in place.
        body: The body, its centers and semi-axes on the render grid.
        center_v: The body center's v on the render grid, the offset applied.
        center_u: The body center's u on the render grid, the offset applied.
        reach_px: How far the body's drawing, its halo included, reaches from its
            center along either axis, in render pixels.
        body_reach_px: How far the body's outline, its relief included and its halo
            left out, reaches from its center along either axis, in render pixels.
        draw: Draws the body on the fine grid; it takes the arguments of
            :func:`~spindoctor.sim.render.bodies.render.render_single_body`.
        body_streams_seed: The scene's seed for every body's random streams.
        body_index: The body's position in the scene's body list.
        grid: The render grid the image is on.
        margin: How many pixels the image extends past the frame on each side.
        roll_deg: The planted roll the body was turned by, in degrees.
        psf_sigma: The scene PSF core sigma in detector pixels, 0 for no PSF, which
            chooses the point deposit as it does for the stars.

    Returns:
        Tuple of (body_mask, body_info_dict), as
        :func:`~spindoctor.sim.render.bodies.render.render_single_body` returns.
    """
    semi_axis, shortest_semi_axis = _outline_semi_axes(body)
    step = grid.factor
    rows, cols, factor = _fine_layout(
        center_v,
        center_u,
        reach_px=reach_px,
        body_reach_px=body_reach_px,
        semi_axis_px=shortest_semi_axis,
        image_shape=(img.shape[0], img.shape[1]),
        margin=margin,
        step=step,
    )
    box_shape = (rows.stop - rows.start, cols.stop - cols.start)
    fine_grid = RenderGrid((box_shape[0] // step, box_shape[1] // step), step * factor)
    semi_a_px, semi_b_px, semi_c_px = body.semi_axes_px()
    fine_body = replace(
        body,
        center_v=(center_v - rows.start) * factor,
        center_u=(center_u - cols.start) * factor,
        semi_a_px=semi_a_px * factor,
        semi_b_px=semi_b_px * factor,
        semi_c_px=semi_c_px * factor,
    )
    fine = np.zeros(fine_grid.shape, dtype=np.float64)
    _fine_mask, fine_info = draw(
        fine,
        fine_body,
        0.0,
        shift_u=0.0,
        body_streams_seed=body_streams_seed,
        body_index=body_index,
        grid=fine_grid,
        margin=0,
        roll_deg=roll_deg,
        psf_sigma=psf_sigma,
        on_fine_grid=True,
    )
    fine_coverage: BodyCoverage = fine_info['coverage']
    coverage = _full_plane(
        fine.shape, (fine_coverage.box_v, fine_coverage.box_u), fine_coverage.coverage, fill=0.0
    )
    fine_coverage_plane = coverage
    fine_halo: HaloScreen | None = fine_info.get('halo')
    if fine_halo is not None:
        # The halo was composited over the empty drawing before the body, so what the
        # body leaves open of each pixel holds the halo's glow.
        fine -= (1.0 - coverage) * fine_halo.emission
    light = _block_mean(fine, factor)
    coverage = _block_mean(coverage, factor)
    share = point_source_share(grid.to_detector(semi_axis))
    total = float(np.sum(light))
    if share > 0.0 and total > 0.0:
        # The center of light, pixel centric on the box's render grid.
        fine_v = np.arange(fine.shape[0]) + 0.5
        fine_u = np.arange(fine.shape[1]) + 0.5
        weight = float(np.sum(fine))
        light_v = float(np.sum(fine.sum(axis=1) * fine_v)) / weight / factor - 0.5
        light_u = float(np.sum(fine.sum(axis=0) * fine_u)) / weight / factor - 0.5
        point = np.zeros_like(light)
        point_deposit(grid, psf_sigma)(point, light_v, light_u, total=total)
        light = share * point + (1.0 - share) * light

    # The box on the image, cut to the image, and the same cut of the box's planes.
    first_v, first_u = rows.start + margin, cols.start + margin
    image_v = slice(max(first_v, 0), min(first_v + box_shape[0], img.shape[0]))
    image_u = slice(max(first_u, 0), min(first_u + box_shape[1], img.shape[1]))
    if image_v.start >= image_v.stop or image_u.start >= image_u.stop:
        image_v = image_u = slice(0, 0)
    local = (
        slice(image_v.start - first_v, image_v.stop - first_v),
        slice(image_u.start - first_u, image_u.stop - first_u),
    )
    body_coverage = BodyCoverage(
        box_v=image_v, box_u=image_u, coverage=np.clip(coverage[local], 0.0, 1.0)
    )
    body_info: dict[str, Any] = {
        'name': fine_info['name'],
        'inventory': _render_inventory(fine_info['inventory'], rows=rows, cols=cols, factor=factor),
        'coverage': body_coverage,
    }
    if 'pose_scatter_drawn_deg' in fine_info:
        body_info['pose_scatter_drawn_deg'] = fine_info['pose_scatter_drawn_deg']
    if fine_halo is not None:
        emission, transmission = _open_halo_means(fine_halo, 1.0 - fine_coverage_plane, factor)
        emission, transmission = emission[local], transmission[local]
        halo = HaloScreen(
            emission=_full_plane(img.shape, (image_v, image_u), emission, fill=0.0),
            transmission=_full_plane(img.shape, (image_v, image_u), transmission, fill=1.0),
            box_v=image_v,
            box_u=image_u,
            mask=(emission > 0.0) | (transmission < 1.0),
        )
        composite_halo(img, halo)
        body_info['halo'] = halo
    view = img[image_v, image_u]
    np.add(light[local], body_coverage.transmission * view, out=view)
    mask = np.zeros(img.shape, dtype=np.bool_)
    mask[image_v, image_u] = body_coverage.coverage > 0.0
    return mask, body_info


def _span_overlap(span: tuple[int, int], other: tuple[int, int]) -> tuple[int, int] | None:
    """The part two spans of detector pixels share, or None when they share none.

    Parameters:
        span: Tuple of (start, stop).
        other: Another such span.

    Returns:
        The shared span, or None.
    """
    start, stop = max(span[0], other[0]), min(span[1], other[1])
    return (start, stop) if start < stop else None


def _fine_layout(
    center_v: float,
    center_u: float,
    *,
    reach_px: float,
    body_reach_px: float,
    semi_axis_px: float,
    image_shape: tuple[int, int],
    margin: int,
    step: int,
) -> tuple[slice, slice, int]:
    """Where a small body is drawn on the render grid, and how much finer its grid is.

    Along each axis the drawing spans the detector pixel holding the body's center and
    as many whole detector pixels on each side as ``reach_px`` and half a detector pixel
    of slack need.  When that is wider than the image and the body together, the box is
    cut to that width, the image's columns plus the body's own, and placed to hold what
    the image shows of the drawing, and the whole body whenever any of it falls on the
    image, so that the body's light and its center of light are whole.  A body wholly
    off the image is left out of the box, since none of its own light reaches the
    image.  So the box is never larger than the image and the body together, however
    far a halo reaches.

    The box's size depends on the reaches and the image alone, never on where the body
    sits.  The fine drawing lays the body's craters out around the box's center, so a
    body that moves keeps its surface.

    The factor is the least whole number for which the shortest semi-axis of the body's
    outline spans :data:`FINE_GRID_TARGET_SEMI_AXIS_PX` fine pixels, so a thin outline is
    sampled across as well as along, lowered so that the box holds at
    most :data:`FINE_GRID_MAX_PIXELS` fine pixels, and never below 1.  A box that cuts
    the drawing has it drawn on a canvas reaching
    :data:`~spindoctor.sim.render.bodies.placement.CANVAS_MARGIN_DETECTOR_PX` past the
    box, so the canvas is held to that budget instead.

    Parameters:
        center_v: The body center's v on the render grid, in frame coordinates.
        center_u: The body center's u on the render grid, in frame coordinates.
        reach_px: How far the body's drawing, its halo included, reaches from its
            center along either axis, in render pixels.
        body_reach_px: How far the body's outline reaches from its center along either
            axis, in render pixels.
        semi_axis_px: The shortest semi-axis of the body's outline, in render pixels.
        image_shape: The image's rows and columns, the frame and its margin.
        margin: How many pixels the image extends past the frame on each side.
        step: How many render pixels span one detector pixel.

    Returns:
        Tuple of (rows, cols, factor): the box's rows and columns on the render grid in
        frame coordinates, and the factor.
    """
    # Half a detector pixel past the reach holds the two pixels a point deposit at the
    # center of light spreads into, and keeps the drawing a fine pixel off the box's edge.
    half = math.ceil(reach_px / step + 0.5)
    body_half = math.ceil(body_reach_px / step + 0.5)
    drawing: list[tuple[int, int]] = []
    body: list[tuple[int, int]] = []
    image: list[tuple[int, int]] = []
    for center, size in ((center_v, image_shape[0]), (center_u, image_shape[1])):
        pixel = math.floor(center / step)
        drawing.append((pixel - half, pixel + half + 1))
        body.append((pixel - body_half, pixel + body_half + 1))
        image.append((math.floor(-margin / step), math.ceil((size - margin) / step)))
    shown = [_span_overlap(span, other) for span, other in zip(drawing, image, strict=True)]
    body_shown = all(
        _span_overlap(span, other) is not None for span, other in zip(body, image, strict=True)
    )
    spans: list[slice] = []
    for axis in range(2):
        body_width = 2 * body_half + 1
        width = min(2 * half + 1, image[axis][1] - image[axis][0] + body_width)
        part = shown[axis]
        if width == 2 * half + 1:
            start = drawing[axis][0]
        elif part is None or None in shown:
            # None of the drawing falls on the image: the box holds the body.
            start = body[axis][0] - (width - body_width) // 2
        elif body_shown:
            start = min(part[0], body[axis][0])
        else:
            start = part[0]
        spans.append(slice(start * step, (start + width) * step))
    rows, cols = spans
    pixels = (rows.stop - rows.start) * (cols.stop - cols.start)
    if any(span.stop - span.start < (2 * half + 1) * step for span in spans):
        # The box cuts the drawing, so the drawing goes on a canvas that reaches
        # CANVAS_MARGIN_DETECTOR_PX past the box on each side, and a detector pixel more
        # for the translation's reads and the alignment.
        extra = (2 * CANVAS_MARGIN_DETECTOR_PX + 2) * step
        pixels = (rows.stop - rows.start + extra) * (cols.stop - cols.start + extra)
    factor = max(
        1,
        min(
            math.ceil(FINE_GRID_TARGET_SEMI_AXIS_PX / semi_axis_px),
            math.isqrt(FINE_GRID_MAX_PIXELS // pixels),
        ),
    )
    return rows, cols, factor


def _open_halo_means(
    halo: HaloScreen, open_fraction: NDArrayFloatType, factor: int
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """A halo's emission and transmission on the render grid, weighted by what is open.

    The halo goes over the image before the body does, so each render pixel's light is
    the mean of the open fraction times the halo's effect.  The returned screen, applied
    and then covered by the pixel's mean coverage, gives that same mean.  A pixel the body
    covers fully takes the plain mean, since the body hides it.

    Parameters:
        halo: The halo screen on the fine grid.
        open_fraction: The share of each fine pixel the body leaves open.
        factor: How many fine pixels span one render pixel along each axis.

    Returns:
        Tuple of (emission, transmission) on the render grid.
    """
    open_mean = _block_mean(open_fraction, factor)
    weighted = (
        _block_mean(open_fraction * halo.emission, factor),
        _block_mean(open_fraction * halo.transmission, factor),
    )
    plain = (_block_mean(halo.emission, factor), _block_mean(halo.transmission, factor))
    has_open = open_mean > _MIN_OPEN_FRACTION
    safe = np.where(has_open, open_mean, 1.0)
    emission, transmission = (
        np.where(has_open, part / safe, fallback)
        for part, fallback in zip(weighted, plain, strict=True)
    )
    return emission, transmission


def _render_inventory(
    fine: dict[str, float], *, rows: slice, cols: slice, factor: int
) -> dict[str, float]:
    """A small body's inventory entry, from the one its fine drawing gives.

    Parameters:
        fine: The inventory entry on the fine grid, whose origin is the box's corner.
        rows: The box's rows on the render grid, in frame coordinates.
        cols: The box's columns on the render grid, in frame coordinates.
        factor: How many fine pixels span one render pixel along each axis.

    Returns:
        The entry on the render grid, in frame coordinates.
    """
    return {
        'v_min_unclipped': rows.start + fine['v_min_unclipped'] / factor,
        'v_max_unclipped': rows.start + fine['v_max_unclipped'] / factor,
        'u_min_unclipped': cols.start + fine['u_min_unclipped'] / factor,
        'u_max_unclipped': cols.start + fine['u_max_unclipped'] / factor,
        'v_pixel_size': fine['v_pixel_size'] / factor,
        'u_pixel_size': fine['u_pixel_size'] / factor,
        'range': fine['range'],
    }
