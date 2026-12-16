"""Supersampling of small bodies: a body is drawn on a finer grid, then averaged back.

The ellipsoid and mesh rasterizers keep a body's light to about a percent once its
largest semi-axis spans several render pixels, but they lose or inflate the light of a
smaller body: one a third of a pixel across can vanish, and one a pixel across can come
out half again too bright.  So a body whose outline's largest semi-axis is under
:data:`FINE_GRID_SEMI_AXIS_PX` render pixels is drawn by the same per-body path as every
other body, on a box of its own that is a whole factor finer than the render grid
(:func:`place_supersampled`).  The factor is chosen so that the shortest semi-axis of the
body's outline spans at least :data:`FINE_GRID_TARGET_SEMI_AXIS_PX` fine pixels, unless
the box would then pass :data:`FINE_GRID_MAX_PIXELS` fine pixels.  Each render pixel then
takes the mean of its fine pixels, which keeps the body's light, the fraction of each
pixel covered by its outline, and its haze halo (:func:`downsample_placed`).  The result
goes over the image by the route every body takes.

The optics stage blurs the render grid with the camera's PSF, so the averaged drawing is
already the image of a body under a pixel across.  Only a body too small for even the
capped fine grid to resolve, one whose shortest semi-axis spans under
:data:`POINT_MASS_FLOOR_SEMI_AXIS_PX` fine pixels, is replaced by a point mass at the
center of its light, deposited as a star's is
(:func:`~spindoctor.sim.render.radiance.stars.point_deposit`).  The outline still
covers what lies behind the body by its true area.  Each semi-axis named here is that of
the body's outline on the image (:func:`outline_semi_axis`), so an ellipsoid long along
the line of sight counts as small when its outline is.
"""

import math
from collections.abc import Callable
from dataclasses import replace
from functools import partial

import numpy as np

from spindoctor.sim.render.bodies.atmosphere import HaloScreen
from spindoctor.sim.render.bodies.placement import (
    CANVAS_MARGIN_DETECTOR_PX,
    BodyCoverage,
    PlacedBody,
)
from spindoctor.sim.render.radiance.stars import point_deposit
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.fields import value_or
from spindoctor.sim.scene.truth_body import Body, LitBody
from spindoctor.sim.shared.ellipsoid import outline_semi_a, supersampling_scale
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'FINE_GRID_MAX_PIXELS',
    'FINE_GRID_SEMI_AXIS_PX',
    'FINE_GRID_TARGET_SEMI_AXIS_PX',
    'POINT_MASS_FLOOR_SEMI_AXIS_PX',
    'budgeted_anti_aliasing',
    'downsample_placed',
    'fits_fine_grid',
    'is_small_body',
    'outline_semi_axis',
    'place_supersampled',
]

FINE_GRID_SEMI_AXIS_PX = 8.0
"""The largest semi-axis, in render pixels, under which a body is drawn on a fine grid.

At this size the rasterizers keep a body's light to about a percent.
"""

_MIN_OPEN_FRACTION = 1e-9
"""The open share of a render pixel under which the body counts as covering it fully."""

FINE_GRID_MAX_PIXELS = 4_000_000
"""The most fine pixels a small body's drawing box may hold, which bounds its memory.

A body whose box would need more takes a coarser factor, so its shortest semi-axis spans
fewer than :data:`FINE_GRID_TARGET_SEMI_AXIS_PX` fine pixels.  The box itself is never
larger than the image and the body together, so a box over this many render pixels,
drawn at a factor of 1, takes no more memory than the image does.
"""

FINE_GRID_TARGET_SEMI_AXIS_PX = 128.0
"""The fewest fine pixels the shortest semi-axis of a small body's outline spans.

At this size a body's drawn light is within 0.05 percent of its disc-integrated light.
"""

POINT_MASS_FLOOR_SEMI_AXIS_PX = 1.0
"""The fewest fine pixels the shortest semi-axis may span before the body is a point mass.

A rasterized outline under one pixel across has no interior to shade: its light is the
rasterizer's coverage of the few pixels it touches, which can lose or inflate it by tens
of percent.  So a body whose shortest semi-axis, at the factor
:data:`FINE_GRID_MAX_PIXELS` allows, spans fewer fine pixels than this is not drawn as a
disc: its light goes to a single point at the drawing's center of light, which is the
position the drawing does know.  The factor reaches this floor only when a tiny body's
halo makes the box so large that the cap holds the factor down.
"""

#: Draws a body on the box's grid, as the per-body path does; it takes the fine body,
#: its frame shape, its center, and its grid, by keyword.
FinePlacer = Callable[..., PlacedBody]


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


def is_small_body(body: Body) -> bool:
    """Whether a body is drawn on a fine grid of its own.

    Parameters:
        body: The body, its semi-axes on the render grid.

    Returns:
        True when the largest semi-axis of its outline (:func:`outline_semi_axis`) is
        under :data:`FINE_GRID_SEMI_AXIS_PX` render pixels.
    """
    return outline_semi_axis(body) < FINE_GRID_SEMI_AXIS_PX


def fits_fine_grid(body_reach_px: float) -> bool:
    """Whether a small body's outline is narrow enough for a fine box to hold it.

    The box holds the whole body whenever any of it falls on the image, so its sides
    are at least the outline's width.  A perspective view can spread a small body's
    outline over many thousands of pixels, and a box that wide cannot be drawn at any
    factor.

    Parameters:
        body_reach_px: How far the body's outline reaches from its center along either
            axis, in render pixels.

    Returns:
        True when a box of the outline's width holds at most :data:`FINE_GRID_MAX_PIXELS`
        pixels at the coarsest factor.
    """
    return (2.0 * body_reach_px + 1.0) ** 2 <= FINE_GRID_MAX_PIXELS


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


def place_supersampled(
    body: LitBody,
    *,
    center_v: float,
    center_u: float,
    reach_px: float,
    body_reach_px: float,
    place: FinePlacer,
    grid: RenderGrid,
    image_shape: tuple[int, int],
    margin: int,
    psf_sigma: float,
    shortest_semi_axis_px: float | None = None,
) -> PlacedBody:
    """Place a small body by drawing it on a fine grid of its own.

    The body's box, laid out by :func:`_fine_layout` on whole detector pixels, is drawn on
    a grid ``factor`` times finer than the render grid by ``place``, the per-body path
    every other body takes, with every length the body states converted through that
    grid.  :func:`downsample_placed` then brings the placed body back to the render grid.

    Parameters:
        body: The body, its semi-axes on the render grid.
        center_v: The body center's v on the render grid, the offset applied.
        center_u: The body center's u on the render grid, the offset applied.
        reach_px: How far the body's drawing, its halo included, reaches from its
            center along either axis, in render pixels.
        body_reach_px: How far the body's outline, its relief included and its halo
            left out, reaches from its center along either axis, in render pixels.
        place: Places the body on the fine grid; it takes the fine body and, by
            keyword, ``image_shape``, ``center_v``, ``center_u``, and ``grid``.
        grid: The render grid the image is on.
        image_shape: The image's rows and columns, the frame and its margin.
        margin: How many pixels the image extends past the frame on each side.
        psf_sigma: The scene PSF core sigma in detector pixels, 0 for no PSF, which
            chooses the point deposit as it does for the stars.
        shortest_semi_axis_px: The shortest semi-axis of the body's outline, in render
            pixels, when the caller knows it better than the body's own semi-axes say, as
            it does for a posed mesh; None to take it from the body.

    Returns:
        The body on the image, on the render grid.
    """
    shortest_semi_axis = (
        _outline_semi_axes(body)[1] if shortest_semi_axis_px is None else shortest_semi_axis_px
    )
    draw = partial(
        _draw_fine,
        center_v=center_v,
        center_u=center_u,
        body_reach_px=body_reach_px,
        semi_axis_px=shortest_semi_axis,
        place=place,
        grid=grid,
        image_shape=image_shape,
        margin=margin,
        psf_sigma=psf_sigma,
    )
    placed, factor = draw(reach_px=reach_px, body=body)
    if reach_px <= body_reach_px or shortest_semi_axis * factor >= POINT_MASS_FLOOR_SEMI_AXIS_PX:
        return placed
    # A tall halo enlarges the box, and the box cap then lowers the factor for the body
    # as well, which can leave a small body unsampled, its shortest semi-axis under one
    # fine pixel, where the point deposit floor takes over: at 2 a sphere of 0.05 px misses
    # every raster sample and its light and coverage are 0, though the point deposit
    # would have kept them.  So the body's light and coverage come from a draw on a box
    # sized to the body alone, at the factor that box allows, and only the halo comes
    # from the draw on the halo's box.  That draw leaves the atmosphere out: it would
    # size its canvas by the halo's reach again, at the finer factor, and the body's
    # on-disc haze is a sub-pixel effect on a body this small.
    body_placed, body_factor = draw(reach_px=body_reach_px, body=replace(body, atmosphere=None))
    if body_factor <= factor:
        return placed
    return replace(placed, light=body_placed.light, coverage=body_placed.coverage)


def _draw_fine(
    *,
    body: LitBody,
    center_v: float,
    center_u: float,
    reach_px: float,
    body_reach_px: float,
    semi_axis_px: float,
    place: FinePlacer,
    grid: RenderGrid,
    image_shape: tuple[int, int],
    margin: int,
    psf_sigma: float,
) -> tuple[PlacedBody, int]:
    """Draw a body on one fine box and average it back to the render grid.

    Parameters:
        body: The body, its semi-axes on the render grid.
        center_v: The body center's v on the render grid.
        center_u: The body center's u on the render grid.
        reach_px: How far the box must hold the drawing from the center, in render pixels.
        body_reach_px: How far the body's outline reaches, in render pixels.
        semi_axis_px: The shortest semi-axis of the body's outline, in render pixels.
        place: Places the body on the fine grid.
        grid: The render grid the image is on.
        image_shape: The image's rows and columns, the frame and its margin.
        margin: How many pixels the image extends past the frame on each side.
        psf_sigma: The scene PSF core sigma in detector pixels, 0 for no PSF.

    Returns:
        Tuple of (placed, factor): the body on the image and the factor it was drawn at.
    """
    step = grid.factor
    rows, cols, factor = _fine_layout(
        center_v,
        center_u,
        reach_px=reach_px,
        body_reach_px=body_reach_px,
        semi_axis_px=semi_axis_px,
        image_shape=image_shape,
        margin=margin,
        step=step,
    )
    box_shape = (rows.stop - rows.start, cols.stop - cols.start)
    fine_grid = RenderGrid((box_shape[0] // step, box_shape[1] // step), step * factor)
    semi_a_px, semi_b_px, semi_c_px = body.semi_axes_px()
    fine_center_v = (center_v - rows.start) * factor
    fine_center_u = (center_u - cols.start) * factor
    fine_body = replace(
        body,
        center_v=fine_center_v,
        center_u=fine_center_u,
        semi_a_px=semi_a_px * factor,
        semi_b_px=semi_b_px * factor,
        semi_c_px=semi_c_px * factor,
        view=None if body.view is None else body.view.scaled(factor),
    )
    fine = place(
        fine_body,
        image_shape=fine_grid.shape,
        center_v=fine_center_v,
        center_u=fine_center_u,
        grid=fine_grid,
    )
    deposit = (
        point_deposit(grid, psf_sigma)
        if semi_axis_px * factor < POINT_MASS_FLOOR_SEMI_AXIS_PX
        else None
    )
    placed = downsample_placed(
        fine,
        factor,
        fine_shape=fine_grid.shape,
        first=(rows.start + margin, cols.start + margin),
        image_shape=image_shape,
        point_mass=deposit,
    )
    return placed, factor


def budgeted_anti_aliasing(anti_aliasing: float, canvas_shape: tuple[int, int]) -> float:
    """The anti-aliasing a fine box's drawing may use within the fine-pixel budget.

    A rasterizer supersamples its canvas along each axis by the factor
    :func:`~spindoctor.sim.shared.ellipsoid.supersampling_scale` gives, so a canvas
    within :data:`FINE_GRID_MAX_PIXELS` still works on up to 16 times as many samples.
    The fine factor and that expansion share one budget.

    Parameters:
        anti_aliasing: The body's anti-aliasing amount in [0, 1].
        canvas_shape: The canvas rows and columns the body is drawn on.

    Returns:
        ``anti_aliasing`` when the expanded canvas fits the budget, and otherwise the
        largest amount whose expanded canvas does, down to 0.
    """
    wanted = supersampling_scale(anti_aliasing)
    pixels = max(canvas_shape[0] * canvas_shape[1], 1)
    scale = max(1, min(wanted, math.isqrt(FINE_GRID_MAX_PIXELS // pixels)))
    if scale == wanted:
        return anti_aliasing
    return (scale - 0.5) / 3.0 if scale > 1 else 0.0


def downsample_placed(
    fine: PlacedBody,
    factor: int,
    *,
    fine_shape: tuple[int, int],
    first: tuple[int, int],
    image_shape: tuple[int, int],
    point_mass: Callable[..., None] | None = None,
) -> PlacedBody:
    """Average a body placed on a fine box to the render grid, cut to the image.

    Each render pixel takes the mean of its fine pixels for the body's light and
    for the fraction of it the outline covers.  A halo screen takes means weighted by
    what the body leaves open, since the halo goes over the image before the body does
    (:func:`_open_halo_means`).  Whatever of the box lies off the image is cut away.

    Parameters:
        fine: The body placed on the fine box, whose frame is the box.
        factor: How many fine pixels span one render pixel along each axis.
        fine_shape: The fine box's rows and columns.
        first: The image row and column of the box's first render pixel.
        image_shape: The image's rows and columns.
        point_mass: A point deposit on the render grid, as
            :func:`~spindoctor.sim.render.radiance.stars.point_deposit` returns it,
            when the body's light goes to a point at its center of light, or None to
            keep the averaged drawing.

    Returns:
        The body on the image.
    """
    box_v, box_u = fine.coverage.box_v, fine.coverage.box_u
    fine_light = np.zeros(fine_shape, dtype=np.float64)
    fine_light[box_v, box_u] = fine.light
    fine_cover = np.zeros(fine_shape, dtype=np.float64)
    fine_cover[box_v, box_u] = fine.coverage.coverage
    light = _block_mean(fine_light, factor)
    cover = _block_mean(fine_cover, factor)
    total = float(np.sum(light))
    if point_mass is not None and total > 0.0:
        # The center of light, pixel centric on the box's render grid.
        weight = float(np.sum(fine_light))
        light_v = float(np.sum(fine_light.sum(axis=1) * (np.arange(fine_shape[0]) + 0.5)))
        light_u = float(np.sum(fine_light.sum(axis=0) * (np.arange(fine_shape[1]) + 0.5)))
        light = np.zeros_like(light)
        point_mass(
            light, light_v / weight / factor - 0.5, light_u / weight / factor - 0.5, total=total
        )

    # The box on the image, cut to the image, and the same cut of the box's planes.
    image_v = slice(max(first[0], 0), min(first[0] + light.shape[0], image_shape[0]))
    image_u = slice(max(first[1], 0), min(first[1] + light.shape[1], image_shape[1]))
    if image_v.start >= image_v.stop or image_u.start >= image_u.stop:
        image_v = image_u = slice(0, 0)
    local = (
        slice(image_v.start - first[0], image_v.stop - first[0]),
        slice(image_u.start - first[1], image_u.stop - first[1]),
    )
    halo = None
    if fine.halo is not None:
        emission, transmission = _open_halo_means(fine.halo, 1.0 - fine_cover, factor)
        emission, transmission = emission[local], transmission[local]
        emission_plane = np.zeros(image_shape, dtype=np.float64)
        transmission_plane = np.ones(image_shape, dtype=np.float64)
        emission_plane[image_v, image_u] = emission
        transmission_plane[image_v, image_u] = transmission
        halo = HaloScreen(
            emission=emission_plane,
            transmission=transmission_plane,
            box_v=image_v,
            box_u=image_u,
            mask=(emission > 0.0) | (transmission < 1.0),
        )
    return PlacedBody(
        light=light[local],
        coverage=BodyCoverage(
            box_v=image_v, box_u=image_u, coverage=np.clip(cover[local], 0.0, 1.0)
        ),
        halo=halo,
        extra_info=fine.extra_info,
    )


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
