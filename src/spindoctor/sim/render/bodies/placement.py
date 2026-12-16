"""Placement of a rendered body: draw it on a canvas, translate it into the frame.

A body renderer draws its body at a reference center, the frame center, so a shape
cache can serve the same body at any position.  The drawing is made on the
*reference plane*, the frame's pixel grid extended without bound in every
direction, and the box of that plane it is drawn on is the body's canvas
(:func:`body_canvas`).  :func:`place_single_body` translates the drawing to the body's
center by linear interpolation, :func:`composite_body` composites the body over the
frame, and :func:`body_info` builds the body's inventory entry.  The ellipsoid path in
:mod:`spindoctor.sim.render.bodies.render` and the mesh renderer
(:mod:`spindoctor.sim.render.bodies.mesh`) both place their bodies here.

A body is composited by how much of each pixel it covers.  A renderer draws the
body's light already weighted by that coverage, so a pixel the outline covers by a
fraction ``c`` holds ``c`` times the light of the part it covers.  The frame pixel
becomes that light plus ``1 - c`` times whatever lay behind it: a farther body, the
ring system, the body's own haze glow, or the empty sky.  The translation moves the
weighted light and the coverage by the same interpolation, so the two stay
consistent at any sub-pixel position.

A body that fits in the frame, with a pixel to spare, when drawn at the frame center
is drawn on the frame itself.  A larger one, which a frame-sized drawing would cut
off, is drawn on a canvas that holds the part of it that lands in the frame, so a
planet larger than the frame shows its limb wherever its center lies, on the frame
or off it.

The image a body is painted into may extend past the frame by a margin on every
side, which the optics stage spreads into the frame (see
:mod:`spindoctor.sim.render.stages`).  The body is then painted across the margin
too: a canvas past the frame holds the part of the body that lands in the frame or
the margin.  The frame alone decides where the body is drawn and how its craters are
laid out, so the margin changes no pixel of the frame.
"""

import math
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np

from spindoctor.sim.render.bodies.atmosphere import HaloScreen
from spindoctor.sim.render.bodies.translate import nonzero_box, shifted_box, translate_box
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.shared.body_view import WHOLE_GRID_PX
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'CANVAS_MARGIN_DETECTOR_PX',
    'CRATER_PLANE_MAX_PX',
    'LARGE_DRAWINGS_KEPT',
    'BodyCanvas',
    'BodyCoverage',
    'PlacedBody',
    'UncoveredFraction',
    'body_canvas',
    'body_info',
    'composite_body',
    'composite_halo',
    'place_single_body',
]

CANVAS_MARGIN_DETECTOR_PX = 8
"""Detector pixels a canvas keeps beyond the part of the body the frame reads.

The relief tilt is interpolated by a cubic spline, whose end conditions reach into a
canvas by a fraction 0.27 per pixel, so 8 pixels hold their effect on the frame below
3e-5 of the tilt.
"""

CRATER_PLANE_MAX_PX = 1_000_000
"""The longest side, in render-grid pixels, of the plane a body's craters are laid out on.

The layout holds arrays as long as the plane's rows.  A body larger than this lays its craters
out on the frame.
"""

# The uncovered fraction below which a pixel counts as wholly covered.  Linear
# interpolation of a coverage of exactly 1 can return 1 less one unit in the last
# place, which would let 1e-16 of the background through the middle of a body.
_FULL_COVERAGE_TOLERANCE = 1e-12


LARGE_DRAWINGS_KEPT = 2
"""How many drawings of a large canvas a body renderer keeps.

A canvas reaching past the frame changes whenever the body moves, so an offset sweep
never reuses a drawing, and each drawing is about the size of the frame.  A supersampled
small body is drawn on a box of its own at up to
:data:`~spindoctor.sim.render.bodies.supersample.FINE_GRID_MAX_PIXELS` pixels.  Both
stay out of the cache of shapes drawn on the frame.  The radiance stage draws every body
twice for a scene that smears each layer apart, once for the composite and once for the
layers, so two drawings serve a scene with one such body drawn twice, or with two small
bodies drawn once each.  A scene with more large drawings draws each of them again.
"""


@dataclass(frozen=True)
class BodyCoverage:
    """How much of each frame pixel a placed body covers.

    Parameters:
        box_v: Frame rows outside which the body covers nothing.
        box_u: Frame columns outside which the body covers nothing.
        coverage: The box-sized fraction of each pixel the body's solid outline
            covers, in [0, 1].
    """

    box_v: slice
    box_u: slice
    coverage: NDArrayFloatType

    @cached_property
    def transmission(self) -> NDArrayFloatType:
        """The box-sized fraction of each pixel the body leaves uncovered.

        It is what shows through from behind the body: ``1 - coverage``, and exactly
        0 where the uncovered fraction is below 1e-12.  Starlight and everything the
        body passes in front of are scaled by it.  It is computed once, on first
        use, and is read-only.
        """
        uncovered = 1.0 - self.coverage
        uncovered[uncovered < _FULL_COVERAGE_TOLERANCE] = 0.0
        uncovered.setflags(write=False)
        return uncovered


class UncoveredFraction:
    """The fraction of each pixel no body covers, over the box the bodies cover.

    The fraction is the product of the bodies' transmissions, multiplied into an array
    of ones in the order the bodies are placed, and is exactly 1 outside the box, where
    a multiply by it leaves any value as it is.  Only the box is built, which on a
    frame with small bodies is far less than the frame.  The box grows to take in each
    body's box as that body is multiplied in, so no body's coverage is kept after it.
    """

    box: tuple[slice, slice]
    """The box's rows and columns on the frame; empty while no body covers any pixel."""

    fraction: NDArrayFloatType
    """The box-sized fraction."""

    def __init__(self) -> None:
        """Start with no body: an empty box."""
        self.box = (slice(0, 0), slice(0, 0))
        self.fraction = np.ones((0, 0), dtype=np.float64)

    def multiply(self, coverage: BodyCoverage) -> None:
        """Multiply one body's transmission in, after those of the bodies before it.

        Parameters:
            coverage: The body's coverage.
        """
        box_v, box_u = coverage.box_v, coverage.box_u
        if box_v.stop <= box_v.start or box_u.stop <= box_u.start:
            return
        rows, cols = self.box
        if rows.stop <= rows.start:
            self.box = (box_v, box_u)
            self.fraction = np.ones((box_v.stop - box_v.start, box_u.stop - box_u.start))
        elif not (
            rows.start <= box_v.start
            and box_v.stop <= rows.stop
            and cols.start <= box_u.start
            and box_u.stop <= cols.stop
        ):
            # The pixels the box takes in hold 1, as a frame of ones would.
            grown_v = slice(min(rows.start, box_v.start), max(rows.stop, box_v.stop))
            grown_u = slice(min(cols.start, box_u.start), max(cols.stop, box_u.stop))
            grown = np.ones((grown_v.stop - grown_v.start, grown_u.stop - grown_u.start))
            grown[
                rows.start - grown_v.start : rows.stop - grown_v.start,
                cols.start - grown_u.start : cols.stop - grown_u.start,
            ] = self.fraction
            self.box, self.fraction = (grown_v, grown_u), grown
        rows, cols = self.box
        self.fraction[
            coverage.box_v.start - rows.start : coverage.box_v.stop - rows.start,
            coverage.box_u.start - cols.start : coverage.box_u.stop - cols.start,
        ] *= coverage.transmission


@dataclass(frozen=True)
class BodyCanvas:
    """The box of the reference plane a body is drawn on.

    The reference plane is the frame's pixel grid extended without bound in every
    direction; its pixel ``(i, j)`` is the frame's pixel ``(i, j)`` wherever the frame
    has one.

    Parameters:
        rows: The canvas rows on the reference plane.
        cols: The canvas columns on the reference plane.
        ref_center_v: The reference center v, where the body is drawn, on the
            reference plane: the frame center.
        ref_center_u: The reference center u on the reference plane.
        plane_rows: The rows of the box the body's craters are laid out on: the
            frame, extended to hold the whole body.  It depends on the body's size
            only, never on its position, so a body's craters stay in place on its
            surface whichever part of it is drawn.
        plane_cols: The columns of the same box.
        on_frame: Whether the canvas is the frame itself.
        frame_margin: How many render-grid pixels the image the body is painted into
            extends past the frame on each side; the image's first pixel is the
            reference-plane pixel ``(-frame_margin, -frame_margin)``.
    """

    rows: slice
    cols: slice
    ref_center_v: float
    ref_center_u: float
    plane_rows: slice
    plane_cols: slice
    on_frame: bool
    frame_margin: int = 0

    @property
    def shape(self) -> tuple[int, int]:
        """The canvas rows and columns."""
        return self.rows.stop - self.rows.start, self.cols.stop - self.cols.start

    @property
    def origin(self) -> tuple[int, int]:
        """The reference-plane row and column of the canvas's first pixel."""
        return self.rows.start, self.cols.start

    @property
    def center(self) -> tuple[float, float]:
        """The reference center in the canvas's own pixel corner coordinates."""
        return self.ref_center_v - self.rows.start, self.ref_center_u - self.cols.start

    @property
    def is_empty(self) -> bool:
        """Whether the canvas holds no pixel, because the body misses the frame."""
        return bool(self.rows.start >= self.rows.stop or self.cols.start >= self.cols.stop)


def body_canvas(
    frame_shape: tuple[int, int],
    *,
    center_v: float,
    center_u: float,
    reach_v: float,
    reach_u: float,
    grid: RenderGrid,
    frame_margin: int = 0,
    read_turn: float = 0.0,
) -> BodyCanvas:
    """The canvas a body is drawn on before it is translated into the frame.

    A body that lies at least one pixel inside the frame edge when drawn at the frame
    center is drawn on the frame itself, wherever it is placed.  The translation
    reads nothing beyond the drawing, so a body lighting the drawing's outermost
    pixels would lose part of their light there.  Any other body is drawn on the
    part of the reference plane where the body and the pixels the translation into
    the frame and its margin reads overlap, each widened by 8 detector pixels, so the
    drawing never ends inside the frame or the margin.  That part changes with the
    body's position, so such a body is drawn again whenever it moves.  Every canvas
    edge lies on a detector pixel boundary.

    Parameters:
        frame_shape: The frame's rows and columns on the render grid.
        center_v: The body center v in the frame (offset already applied).
        center_u: The body center u in the frame (offset already applied).
        reach_v: How far the body, its relief, and its halo reach from its center
            along v, in render-grid pixels.
        reach_u: How far they reach along u.  A reach of
            :data:`~spindoctor.sim.shared.body_view.WHOLE_GRID_PX` marks an image the camera
            does not bound.  Its craters are laid out on the frame, whose size is finite.  A
            body whose plane would be longer than :data:`CRATER_PLANE_MAX_PX` lays them out
            there too.
        grid: The render grid the frame is on; every canvas edge lies on one of its
            detector pixel boundaries.
        frame_margin: How many render-grid pixels the image the body is painted into
            extends past the frame on each side.
        read_turn: The planted roll, in radians, of the body whose unrolled canvas is
            wanted, or 0 for the body as drawn.  The span the translation reads is then
            that of the unrolled body, whose offset from the frame's center is turned
            back by the roll, and whose frame is the box that holds the turned frame.

    Returns:
        The body's canvas; an empty one when the body misses the frame and its
        margin.
    """
    size_v, size_u = frame_shape
    ref_v = size_v / 2.0
    ref_u = size_u / 2.0
    frame_rows = slice(0, size_v)
    frame_cols = slice(0, size_u)
    if _fits(ref_v, reach_v, size_v) and _fits(ref_u, reach_u, size_u):
        return BodyCanvas(
            rows=frame_rows,
            cols=frame_cols,
            ref_center_v=ref_v,
            ref_center_u=ref_u,
            plane_rows=frame_rows,
            plane_cols=frame_cols,
            on_frame=True,
            frame_margin=frame_margin,
        )
    # The grid factor is the size of a detector pixel's block of render pixels, the
    # alignment of every canvas edge.
    step = grid.factor
    margin = grid.to_render_count(CANVAS_MARGIN_DETECTOR_PX)
    body_rows = _aligned(
        math.floor(ref_v - reach_v) - margin, math.ceil(ref_v + reach_v) + margin, step
    )
    body_cols = _aligned(
        math.floor(ref_u - reach_u) - margin, math.ceil(ref_u + reach_u) + margin, step
    )
    read_rows, read_cols = _read_spans(
        (center_v - ref_v, center_u - ref_u),
        (size_v, size_u),
        margin + frame_margin,
        step,
        turn=read_turn,
    )
    return BodyCanvas(
        rows=_intersect(body_rows, read_rows),
        cols=_intersect(body_cols, read_cols),
        ref_center_v=ref_v,
        ref_center_u=ref_u,
        plane_rows=_plane_span(frame_rows, body_rows, read_rows, reach_v),
        plane_cols=_plane_span(frame_cols, body_cols, read_cols, reach_u),
        on_frame=False,
        frame_margin=frame_margin,
    )


def _plane_span(frame: slice, body: slice, read: slice, reach: float) -> slice:
    """The span of the reference plane that a body's craters are laid out on, along one axis.

    The span holds the frame and the body.  A body whose image the camera does not bound,
    or whose span is longer than :data:`CRATER_PLANE_MAX_PX`, lays its craters out on a
    finite span instead: the span holding the frame and the span that the translation
    reads, or that span alone when the two do not meet, as for a body centered far outside
    the frame.

    Parameters:
        frame: The frame's span.
        body: The span holding the body.
        read: The span of the reference plane that the translation into the frame reads.
        reach: How far the body reaches from its center along this axis, in render-grid
            pixels.

    Returns:
        The span holding the frame and the body, or the finite span for a body that has none.
    """
    span = _union(frame, body)
    if reach >= WHOLE_GRID_PX or span.stop - span.start > CRATER_PLANE_MAX_PX:
        shared = _intersect(frame, read)
        return _union(frame, read) if shared.stop > shared.start else read
    return span


def _fits(ref: float, reach: float, size: int) -> bool:
    """Whether a body drawn at ``ref`` with this reach lies within ``[1, size - 1]``.

    The pixel of clearance keeps the body off the drawing's outermost pixels, whose
    light the translation would partly drop: it reads nothing beyond the drawing.
    """
    return ref - reach >= 1.0 and ref + reach <= size - 1


def _aligned(start: int, stop: int, step: int) -> slice:
    """The span widened so both ends are multiples of ``step``."""
    return slice((start // step) * step, -((-stop) // step) * step)


def _read_spans(
    delta: tuple[float, float],
    size: tuple[int, int],
    margin: int,
    step: int,
    *,
    turn: float,
) -> tuple[slice, slice]:
    """The reference-plane rows and columns a translation reads, for the body or unrolled.

    A turned frame's pixels lie, in the unrolled body's plane, in the box that holds the
    frame turned back by the roll.  The unrolled body stands at the offset turned back the
    same way (:meth:`~spindoctor.sim.shared.body_view.BodyView.unrolled`).

    Parameters:
        delta: The translation along v and along u, in pixels.
        size: The frame's rows and columns.
        margin: The pixels added at each end.
        step: The alignment of the spans' ends.
        turn: The roll to turn back, in radians, or 0 for the body as drawn.

    Returns:
        The spans along v and along u.
    """
    if turn == 0.0:
        return (
            _read_span(delta[0], size[0], margin, step),
            _read_span(delta[1], size[1], margin, step),
        )
    cos_turn = math.cos(turn)
    sin_turn = math.sin(turn)
    box_v = math.ceil(abs(cos_turn) * size[0] + abs(sin_turn) * size[1])
    box_u = math.ceil(abs(sin_turn) * size[0] + abs(cos_turn) * size[1])
    delta_v = cos_turn * delta[0] + sin_turn * delta[1] + (box_v - size[0]) / 2.0
    delta_u = -sin_turn * delta[0] + cos_turn * delta[1] + (box_u - size[1]) / 2.0
    return _read_span(delta_v, box_v, margin, step), _read_span(delta_u, box_u, margin, step)


def _read_span(delta: float, size: int, margin: int, step: int) -> slice:
    """The reference-plane pixels a translation by ``delta`` reads for the whole frame.

    Parameters:
        delta: The translation along this axis, in pixels.
        size: The frame extent along this axis.
        margin: The pixels added at each end.
        step: The alignment of the span's ends.

    Returns:
        The span, widened by ``margin`` and aligned to ``step``.
    """
    # Frame pixel i samples reference position i - delta, which reads the pixels
    # on each side of it; see the translate module.
    start = math.floor(-delta) - 1 - margin
    stop = math.ceil(size - 1 - delta) + 2 + margin
    return _aligned(start, stop, step)


def _intersect(first: slice, second: slice) -> slice:
    """The overlap of two spans (empty when they do not meet)."""
    start = max(first.start, second.start)
    return slice(start, max(start, min(first.stop, second.stop)))


def _union(first: slice, second: slice) -> slice:
    """The smallest span holding both spans."""
    return slice(min(first.start, second.start), max(first.stop, second.stop))


@dataclass(frozen=True)
class PlacedBody:
    """A body positioned on the image and not yet composited over it.

    Parameters:
        light: The box-sized light the body adds, weighted by the coverage: 0 wherever
            the outline covers nothing.  The body's halo glow is not in it.
        coverage: The fraction of each pixel the body's solid outline covers, and the
            box it lies in.
        halo: The body's translucent halo screen on the image, or None for a body
            without an atmosphere.
        extra_info: Entries the body adds to its info, such as the pose scatter a mesh
            body drew.
    """

    light: NDArrayFloatType
    coverage: BodyCoverage
    halo: HaloScreen | None = None
    extra_info: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def unseen(cls, *, extra_info: dict[str, Any] | None = None) -> 'PlacedBody':
        """A body that covers no pixel of the image, because it lands wholly outside it.

        Parameters:
            extra_info: Entries the body adds to its info.

        Returns:
            The placed body, whose box is empty.
        """
        empty = np.zeros((0, 0), dtype=np.float64)
        return cls(
            light=empty,
            coverage=BodyCoverage(box_v=slice(0, 0), box_u=slice(0, 0), coverage=empty),
            extra_info={} if extra_info is None else extra_info,
        )


def place_single_body(
    frame_shape: tuple[int, int],
    body_shape: NDArrayFloatType,
    silhouette: NDArrayFloatType,
    *,
    center_v: float,
    center_u: float,
    canvas: BodyCanvas,
    halo: HaloScreen | None = None,
) -> PlacedBody:
    """Translate a body drawn on its canvas into place on the image.

    Parameters:
        frame_shape: The rows and columns of the image the body is painted into, the
            frame and its margin.
        body_shape: Body intensity drawn on the canvas at the reference center,
            weighted by the coverage: 0 wherever the outline covers nothing.
        silhouette: The fraction of each canvas pixel the body's solid outline
            covers, in [0, 1].
        center_v: Body center V in the image (offset already applied).
        center_u: Body center U in the image (offset already applied).
        canvas: The canvas the body was drawn on.
        halo: The body's translucent halo screen on the canvas, or None for a
            body without an atmosphere.

    Returns:
        The body on the image.
    """
    dv = center_v - canvas.ref_center_v
    du = center_u - canvas.ref_center_u
    positioned_body, positioned_outline, box = _position_body(
        body_shape, silhouette, canvas, frame_shape, dv=dv, du=du
    )
    coverage = BodyCoverage(
        box_v=box[0], box_u=box[1], coverage=np.clip(positioned_outline[box], 0.0, 1.0)
    )
    positioned_halo = (
        None if halo is None else _position_halo(halo, canvas, frame_shape, dv=dv, du=du)
    )
    # For a body drawn on the frame at the reference center the light is a view of the
    # cached drawing, so the view is read-only: a write would reach the next render.
    light = positioned_body[box]
    light.flags.writeable = False
    return PlacedBody(light=light, coverage=coverage, halo=positioned_halo)


def composite_body(img: NDArrayFloatType, placed: PlacedBody) -> NDArrayBoolType:
    """Composite a placed body over the image in place.

    An atmospheric body's translucent halo goes over the image first, as a
    transmission screen (:func:`composite_halo`).  The body then goes over that by
    its coverage: each pixel becomes the body's coverage-weighted light plus the
    uncovered fraction of what was there.  A pixel the body covers wholly takes the
    body's light alone.

    Parameters:
        img: Image array to composite over in place.
        placed: The body on the image.

    Returns:
        The mask of every pixel the outline touches, however little, so the body
        claims its pixels in the truth maps there even where it renders black.  The
        halo is never part of the mask.
    """
    coverage = placed.coverage
    mask = np.zeros(img.shape, dtype=np.bool_)
    mask[coverage.box_v, coverage.box_u] = coverage.coverage > 0
    if placed.halo is not None:
        composite_halo(img, placed.halo)
    view = img[coverage.box_v, coverage.box_u]
    # light + transmission * view, with one box-sized temporary.
    behind = coverage.transmission * view
    np.add(placed.light, behind, out=view)
    return mask


def body_info(
    placed: PlacedBody,
    *,
    body_name: str,
    center_v: float,
    center_u: float,
    half_extent_v: float,
    half_extent_u: float,
    range_km: float | None,
    extents: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    """The info a placed body returns with its mask.

    Parameters:
        placed: The body on the image.
        body_name: Upper-cased body name for the inventory keys.
        center_v: Body center V in the image (offset already applied).
        center_u: Body center U in the image (offset already applied).
        half_extent_v: Projected half-extent of the silhouette along v.
        half_extent_u: Projected half-extent of the silhouette along u.
        range_km: The body's distance from the observer, recorded in the
            inventory.  None records 1.0.
        extents: The silhouette's ``(v_min, v_max, u_min, u_max)`` offsets from the center,
            when it is not symmetric about the center, as a perspective view displaces it.
            None gives the symmetric half-extents.

    Returns:
        The info: the name, the inventory item, the body's :class:`BodyCoverage` on the
        image under ``'coverage'``, for a body that carries one the positioned halo
        screen under ``'halo'``, and the body's extra entries.
    """
    info: dict[str, Any] = {
        'name': body_name,
        'inventory': _inventory_item(
            center_v,
            center_u,
            half_extent_v=half_extent_v,
            half_extent_u=half_extent_u,
            range_km=range_km,
            extents=extents,
        ),
        'coverage': placed.coverage,
    }
    if placed.halo is not None:
        info['halo'] = placed.halo
    info.update(placed.extra_info)
    return info


def composite_halo(img: NDArrayFloatType, halo: HaloScreen) -> None:
    """Composite a halo screen over the image in place.

    Each pixel the screen differs from identity becomes the screen's emission plus
    its transmission times what was there.

    Parameters:
        img: Image array to composite over in place.
        halo: The halo screen, on the image's grid.
    """
    view = img[halo.box_v, halo.box_u]
    emission = halo.emission[halo.box_v, halo.box_u]
    transmission = halo.transmission[halo.box_v, halo.box_u]
    view[halo.mask] = emission[halo.mask] + transmission[halo.mask] * view[halo.mask]


def _position_body(
    body_shape: NDArrayFloatType,
    silhouette: NDArrayFloatType,
    canvas: BodyCanvas,
    frame_shape: tuple[int, int],
    *,
    dv: float,
    du: float,
) -> tuple[NDArrayFloatType, NDArrayFloatType, tuple[slice, slice]]:
    """Translate a body's intensity and its outline from its canvas by ``(dv, du)``.

    Parameters:
        body_shape: Body intensity drawn on the canvas at the reference center.
        silhouette: The body's solid-outline coverage on the canvas.
        canvas: The canvas the body was drawn on.
        frame_shape: The rows and columns of the image the body is painted into,
            the frame and its margin.
        dv: The translation along v, in pixels.
        du: The translation along u, in pixels.

    Returns:
        The translated intensity and the translated outline on the image, and the
        image box outside which both are 0.  For a body drawn on a frame without a
        margin at a zero translation the two planes are the input arrays themselves,
        which the caller only reads.
    """
    lit_box = nonzero_box(body_shape, silhouette)
    # An exactly zero translation is the bitwise identity for the order-1
    # spline, so a body drawn on the frame at the reference center skips the
    # interpolation (the shape is only read, never written).  An image with a
    # margin is larger than the drawing, so the translation places it.
    if canvas.on_frame and canvas.frame_margin == 0 and dv == 0.0 and du == 0.0:
        return body_shape, silhouette, lit_box
    # Only the box the body covers is resampled; see the translate module.
    box_v, box_u = _on_reference_plane(lit_box, canvas)
    out_origin = (-canvas.frame_margin, -canvas.frame_margin)
    positioned_body = translate_box(
        body_shape,
        dv,
        du,
        box_v,
        box_u,
        shape=frame_shape,
        origin=canvas.origin,
        out_origin=out_origin,
    )
    positioned_outline = translate_box(
        silhouette,
        dv,
        du,
        box_v,
        box_u,
        shape=frame_shape,
        origin=canvas.origin,
        out_origin=out_origin,
    )
    # The boxes are found on the reference plane and stated on the image.
    first = -canvas.frame_margin
    ref_box_v = shifted_box(box_v, dv, frame_shape[0], low=first)
    ref_box_u = shifted_box(box_u, du, frame_shape[1], low=first)
    image_box = (
        slice(ref_box_v.start - first, ref_box_v.stop - first),
        slice(ref_box_u.start - first, ref_box_u.stop - first),
    )
    return positioned_body, positioned_outline, image_box


def _on_reference_plane(box: tuple[slice, slice], canvas: BodyCanvas) -> tuple[slice, slice]:
    """A box of canvas pixels as the reference-plane box it covers.

    Parameters:
        box: The box's rows and columns on the canvas.
        canvas: The canvas.

    Returns:
        The box's rows and columns on the reference plane.
    """
    rows, cols = box
    origin_v, origin_u = canvas.origin
    return (
        slice(rows.start + origin_v, rows.stop + origin_v),
        slice(cols.start + origin_u, cols.stop + origin_u),
    )


def _position_halo(
    halo: HaloScreen,
    canvas: BodyCanvas,
    frame_shape: tuple[int, int],
    *,
    dv: float,
    du: float,
) -> HaloScreen:
    """Translate a body's halo screen by ``(dv, du)``.

    The screen reaches a pixel into the body's outline (see
    :func:`~spindoctor.sim.render.bodies.atmosphere.apply_atmosphere`), so a pixel
    the translation blends from the limb and the sky reads glow from both of them.
    The body covers the screen where it lies over it.

    Parameters:
        halo: The halo screen on the canvas.
        canvas: The canvas the body was drawn on.
        frame_shape: The frame's rows and columns.
        dv: The translation along v, in pixels.
        du: The translation along u, in pixels.

    Returns:
        The positioned halo screen (``halo`` itself for a body drawn on a frame
        without a margin at a zero translation).
    """
    if canvas.on_frame and canvas.frame_margin == 0 and dv == 0.0 and du == 0.0:
        return halo
    size_v, size_u = frame_shape
    first = -canvas.frame_margin
    source_v, source_u = _on_reference_plane((halo.box_v, halo.box_u), canvas)
    emission = translate_box(
        halo.emission,
        dv,
        du,
        source_v,
        source_u,
        shape=frame_shape,
        origin=canvas.origin,
        out_origin=(first, first),
    )
    transmission = translate_box(
        halo.transmission,
        dv,
        du,
        source_v,
        source_u,
        cval=1.0,
        shape=frame_shape,
        origin=canvas.origin,
        out_origin=(first, first),
    )
    # The boxes are found on the reference plane and stated on the image.
    ref_box_v = shifted_box(source_v, dv, size_v, low=first)
    ref_box_u = shifted_box(source_u, du, size_u, low=first)
    box_v = slice(ref_box_v.start - first, ref_box_v.stop - first)
    box_u = slice(ref_box_u.start - first, ref_box_u.stop - first)
    emission_view = emission[box_v, box_u]
    transmission_view = transmission[box_v, box_u]
    halo_mask = (emission_view > 0.0) | (transmission_view < 1.0)
    return HaloScreen(
        emission=emission,
        transmission=transmission,
        box_v=box_v,
        box_u=box_u,
        mask=halo_mask,
    )


def _inventory_item(
    center_v: float,
    center_u: float,
    *,
    half_extent_v: float,
    half_extent_u: float,
    range_km: float | None,
    extents: tuple[float, float, float, float] | None = None,
) -> dict[str, float]:
    """The body's inventory entry: its unclipped bounding box, size, and range.

    Parameters:
        center_v: Body center V in the image.
        center_u: Body center U in the image.
        half_extent_v: Projected half-extent of the silhouette along v.
        half_extent_u: Projected half-extent of the silhouette along u.
        range_km: The body's distance from the observer, or None to record 1.0.
        extents: The silhouette's ``(v_min, v_max, u_min, u_max)`` offsets from the center,
            or None for the symmetric half-extents.

    Returns:
        The inventory entry.
    """
    v_lo, v_hi, u_lo, u_hi = (
        (-half_extent_v, half_extent_v, -half_extent_u, half_extent_u)
        if extents is None
        else extents
    )
    return {
        'v_min_unclipped': center_v + v_lo,
        'v_max_unclipped': center_v + v_hi,
        'u_min_unclipped': center_u + u_lo,
        'u_max_unclipped': center_u + u_hi,
        'v_pixel_size': v_hi - v_lo,
        'u_pixel_size': u_hi - u_lo,
        # The inventory mirrors the oops inventory contract for real frames,
        # whose distance key is named 'range'; the scene schema key is the
        # per-body 'range_km'.
        'range': 1.0 if range_km is None else range_km,
    }
