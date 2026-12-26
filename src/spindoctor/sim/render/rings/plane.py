"""The ring plane as the render grid sees it.

Every step of drawing a ring system reads the same few things: the ring system's
placement on the render grid (:class:`RingDrawing`), the ring-plane radius, longitude,
and radial scale of every pixel center (:class:`RingPlane`), and the bounding boxes
those give a feature (:class:`RadialReach`, :class:`BoxIndex`).  The plane is mapped
through the shared inverse projection
(:func:`~spindoctor.sim.shared.ring_projection.ring_plane_from_sky`).
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from spindoctor.sim.render.rings.profiles import FOOTPRINT_HALF_WIDTH_PX
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.shared.ring_projection import (
    RingProjection,
    ring_plane_from_sky,
    ring_radial_scale,
)
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.stable_math import stable_hypot
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType, NDArrayIntType

__all__ = [
    'GRID_STRIP_ROWS',
    'BoxIndex',
    'RadialReach',
    'RingDrawing',
    'RingPlane',
    'exact_radius_of',
    'pixel_floor_radius',
    'ring_plane',
]

# Grid rows mapped to the ring plane at a time.  A strip's temporaries stay a few
# megabytes on a 4,000-pixel-wide render grid, where whole-grid temporaries
# would each cost a fresh allocation larger than its arithmetic.
GRID_STRIP_ROWS = 256


@dataclass(frozen=True)
class RingDrawing:
    """What every step of drawing one ring system shares.

    Parameters:
        shape: The shape of the planes drawn into, the render grid's frame plus any
            margin.
        center_v: Ring-system center v on the render grid (offset applied).
        center_u: Ring-system center u on the render grid (offset applied).
        projection: The view on the render grid, its opening angle the one the plane is
            drawn at.
        grid: The render grid.
        km_per_pixel: The ring plane's scale, in km per ring-plane pixel.
        epoch: Ring epoch in TDB seconds.
        time: Scene time in TDB seconds.
    """

    shape: tuple[int, int]
    center_v: float
    center_u: float
    projection: RingProjection
    grid: RenderGrid
    km_per_pixel: float
    epoch: float
    time: float


@dataclass(frozen=True)
class RingPlane:
    """The ring-plane coordinates of every render-grid pixel center.

    Parameters:
        r: Ring-plane radius per pixel, in render-grid units.
        lam: Ring-plane longitude per pixel, in radians.
        radial_scale: Ring-plane radial distance per image pixel: dividing a radial
            distance by it converts the distance to image pixels, so a pixel footprint
            spans one render-grid pixel whatever the foreshortening direction.
        x: The ring-plane x coordinate per pixel.
        y: The ring-plane y coordinate per pixel.
        reach: The smallest radius in each row and column, which bounds every
            radial feature's box.
    """

    r: NDArrayFloatType
    lam: NDArrayFloatType
    radial_scale: NDArrayFloatType
    x: NDArrayFloatType
    y: NDArrayFloatType
    reach: 'RadialReach'


def ring_plane(drawing: RingDrawing) -> RingPlane:
    """Map every render-grid pixel center to the ring plane.

    Pixel centers relative to the projected ring center are mapped back to the ring
    plane through the shared inverse projection.  The grid starts as array rows and
    columns and the projection works in the geometry layer's pixel corner
    coordinates, where the scene states its center, so the half pixel goes on here.
    The grid is mapped a strip of rows at a time; each pixel is computed on its own,
    so the strips give the same bits as one pass over the whole grid.

    Parameters:
        drawing: The ring system's placement on the render grid.

    Returns:
        The plane's coordinates at each pixel.
    """
    shape = drawing.shape
    size_v, size_u = shape
    v_coords = np.arange(size_v, dtype=np.float64) + PIXEL_CENTER_TO_CORNER_PX
    u_coords = np.arange(size_u, dtype=np.float64) + PIXEL_CENTER_TO_CORNER_PX
    # A column and a row, which the projection broadcasts to the strip.
    dv = (v_coords - drawing.center_v)[:, np.newaxis]
    du = (u_coords - drawing.center_u)[np.newaxis, :]
    r = np.empty(shape, dtype=np.float64)
    lam = np.empty(shape, dtype=np.float64)
    radial_scale = np.empty(shape, dtype=np.float64)
    x = np.empty(shape, dtype=np.float64)
    y = np.empty(shape, dtype=np.float64)
    for start in range(0, size_v, GRID_STRIP_ROWS):
        rows = slice(start, min(start + GRID_STRIP_ROWS, size_v))
        r_rows, lam_rows, x_rows, y_rows = ring_plane_from_sky(
            dv[rows], du, projection=drawing.projection
        )
        r[rows] = r_rows
        lam[rows] = lam_rows
        radial_scale[rows] = ring_radial_scale(
            r_rows, x_rows, y_rows, projection=drawing.projection
        )
        x[rows] = x_rows
        y[rows] = y_rows
    return RingPlane(r=r, lam=lam, radial_scale=radial_scale, x=x, y=y, reach=RadialReach.of(r))


def exact_radius_of(
    drawing: RingDrawing,
) -> Callable[[NDArrayFloatType, NDArrayFloatType], NDArrayFloatType] | None:
    """The true ring-plane radius at grid positions, for a view that needs it.

    Parameters:
        drawing: The ring system's placement on the render grid.

    Returns:
        A function from ``(v, u)`` positions in pixel-center indices to the radius there
        through the shared inverse projection, for a perspective view; None for an
        orthographic one, whose neighbor model is exact.
    """
    if not drawing.projection.perspective:
        return None

    def radius_at(v: NDArrayFloatType, u: NDArrayFloatType) -> NDArrayFloatType:
        r, _lam, _x, _y = ring_plane_from_sky(
            v + PIXEL_CENTER_TO_CORNER_PX - drawing.center_v,
            u + PIXEL_CENTER_TO_CORNER_PX - drawing.center_u,
            projection=drawing.projection,
        )
        return r

    return radius_at


def pixel_floor_radius(
    rows: slice, columns: slice, center_v: float, center_u: float
) -> NDArrayFloatType:
    """The distance from the ring center to the nearest point of each pixel.

    An orthographic view never draws the ring plane larger than it is, so no point of a
    pixel has a ring-plane radius below its image distance from the ring center: along the
    major axis one pixel is one unit of radius, and the minor axis only lengthens it.

    Parameters:
        rows: The grid rows to cover.
        columns: The grid columns to cover.
        center_v: Ring-system center v on the render grid.
        center_u: Ring-system center u on the render grid.

    Returns:
        The distance, in render-grid pixels, per pixel of the rows and columns.
    """
    dv = np.arange(rows.start, rows.stop, dtype=np.float64) + PIXEL_CENTER_TO_CORNER_PX - center_v
    du = (
        np.arange(columns.start, columns.stop, dtype=np.float64)
        + PIXEL_CENTER_TO_CORNER_PX
        - center_u
    )
    near_v = np.maximum(np.abs(dv) - FOOTPRINT_HALF_WIDTH_PX, 0.0)
    near_u = np.maximum(np.abs(du) - FOOTPRINT_HALF_WIDTH_PX, 0.0)
    return stable_hypot(near_v[:, np.newaxis], near_u[np.newaxis, :])


@dataclass(frozen=True)
class RadialReach:
    """The smallest ring-plane radius in each row and column of the grid.

    The pixels whose radius is at most some bound lie in the rows and columns whose
    smallest radius is at most that bound, so these minima give the exact bounding box
    of a disc of ring-plane radii for any projection.

    Parameters:
        rows: The smallest radius in each grid row.
        columns: The smallest radius in each grid column.
    """

    rows: NDArrayFloatType
    columns: NDArrayFloatType

    @classmethod
    def of(cls, r: NDArrayFloatType) -> 'RadialReach':
        """The minima of a radius grid.

        Parameters:
            r: The ring-plane radius at each pixel.

        Returns:
            The row and column minima.
        """
        return cls(rows=np.min(r, axis=1), columns=np.min(r, axis=0))

    def box(self, r_outer: float) -> tuple[slice, slice] | None:
        """Grid slices bounding every pixel whose radius is at most ``r_outer``.

        Parameters:
            r_outer: The outer ring-plane radius bound, in render-grid units; ``inf``
                selects the whole grid.

        Returns:
            ``(v_slice, u_slice)`` into the grid, or None when every pixel's radius
            is larger, so the feature lies off the grid.
        """
        rows = np.flatnonzero(self.rows <= r_outer)
        columns = np.flatnonzero(self.columns <= r_outer)
        if rows.size == 0 or columns.size == 0:
            return None
        return slice(int(rows[0]), int(rows[-1]) + 1), slice(int(columns[0]), int(columns[-1]) + 1)


@dataclass
class BoxIndex:
    """Converts selections inside one feature's bounding box to flat grid indices.

    Parameters:
        sel: The feature's selected pixels within its box.
        sub_v: The box's row slice.
        sub_u: The box's column slice.
        size_u: The render grid's width.
    """

    sel: NDArrayBoolType
    sub_v: slice
    sub_u: slice
    size_u: int
    _selected: NDArrayIntType | None = None

    def flat(self, mask: NDArrayBoolType) -> NDArrayIntType:
        """Return the flat grid index of each selected pixel where ``mask`` is True.

        Parameters:
            mask: One entry per selected pixel, in selection order.

        Returns:
            The flat indices into the render grid.
        """
        if self._selected is None:
            self._selected = np.flatnonzero(self.sel)
        local = self._selected[mask]
        box_width = self.sub_u.stop - self.sub_u.start
        rows = self.sub_v.start + local // box_width
        cols = self.sub_u.start + local % box_width
        flat: NDArrayIntType = rows * self.size_u + cols
        return flat
