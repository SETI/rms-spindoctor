"""The raw vidicon grid and its resample to the archive's GEOMED grid.

A Voyager frame is read out on an 800 by 800 raw grid, and the archive resamples it onto
the 1000 by 1000 GEOMED grid through tiepoints anchored on the camera's reseau marks.  The
simulator composes a scene on the GEOMED grid, so a camera that states a ``raw_grid`` in its
vidicon chain has its frame carried to the raw grid, drawn through the vidicon chain and the
archive's raw-grid steps there, and resampled back.  :class:`RawGridMap` is the camera's
map between the two grids.  It is built from the camera's reseau table
(``src/spindoctor/sim/instruments/reseau/<camera>.csv``), which holds each of the 202 marks
at its GEOMED and its raw position.  The map is piecewise linear over the triangulation of
the marks, the same way the tool that builds the table maps each frame's marks through its
tiepoints.
Beyond the outermost marks the map continues over a ring of anchor points, placed on a
rectangle that reaches :data:`ANCHOR_MARGIN_PX` past the GEOMED frame and carried to the raw
grid by a thin-plate spline through the marks.  The marks and the anchors share one set of
triangles on both grids, so the map is a continuous, invertible piecewise-linear map of the
whole frame, and a point carried to the raw grid and back returns to where it started.

:func:`integrate_to_raw` carries the oversampled render planes to the raw grid, a raw pixel
taking the mean of the planes over the pixel's footprint, so that no interpolation of the
GEOMED grid blurs a star core.  :func:`resample_to_geomed` carries a raw frame back to the
GEOMED grid by bilinear interpolation, which is how the archive resamples.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage
from scipy.interpolate import RBFInterpolator
from scipy.spatial import Delaunay

from spindoctor.sim.instruments.catalog import instrument_entry
from spindoctor.sim.instruments.resolvers import RESEAU_DIR
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType, NDArrayIntType

if TYPE_CHECKING:
    from spindoctor.sim.scene.truth import Scene

__all__ = [
    'ANCHOR_MARGIN_PX',
    'RawGridMap',
    'clear_raw_grid_caches',
    'integrate_to_raw',
    'raw_grid_map',
    'resample_to_geomed',
    'scene_raw_grid',
]

# How far past the GEOMED frame the anchor ring sits.  A ring any farther makes the
# triangles that join it to the outermost marks fold on one of the grids for some cameras.
ANCHOR_MARGIN_PX = 60.0
# The spacing of the anchors along the ring.
_ANCHOR_SPACING_PX = 100.0


@dataclass(frozen=True)
class RawGridMap:
    """A camera's map between its raw grid and its GEOMED grid.

    Positions are array indices, pixel centers at integers.

    Parameters:
        raw_size: The raw grid's side, in pixels.
        geo_size: The GEOMED grid's side, in pixels.
        raw_to_geo: The GEOMED ``(v, u)`` position of each raw pixel center, as a
            ``(2, raw_size, raw_size)`` array.
        geo_to_raw: The raw ``(v, u)`` position of each GEOMED pixel center, as a
            ``(2, geo_size, geo_size)`` array, NaN where the pixel lies off the raw grid.
        stretch: The GEOMED pixels per raw pixel at each raw pixel, the square root of
            the area the raw pixel covers on the GEOMED grid.
        marks_raw: The raw ``(v, u)`` position of each reseau mark.
        nodes_geo: The GEOMED ``(v, u)`` position of each mesh node, the marks followed by
            the anchors, as a ``(nodes, 2)`` array.
        nodes_raw: The raw ``(v, u)`` position of each mesh node.
        triangles: The node indices of each triangle, as a ``(triangles, 3)`` array, the
            one connectivity both grids' maps use.
    """

    raw_size: int
    geo_size: int
    raw_to_geo: NDArrayFloatType
    geo_to_raw: NDArrayFloatType
    stretch: NDArrayFloatType
    marks_raw: NDArrayFloatType
    nodes_geo: NDArrayFloatType
    nodes_raw: NDArrayFloatType
    triangles: NDArrayIntType

    @property
    def reach_px(self) -> int:
        """How far the raw pixels' footprints reach past the GEOMED frame, in whole pixels.

        The footprint of a raw pixel is the square, on the GEOMED grid, whose side is the
        pixel's stretch, centered on its mapped position.  The raw frame's edge pixels
        map outside the GEOMED frame on some cameras, so a plane that carries only the
        GEOMED frame lacks the light covered by their footprints.
        """
        center = self.raw_to_geo + 0.5
        half = 0.5 * self.stretch
        past_low = float(np.nanmax(half - center))
        past_high = float(np.nanmax(center + half)) - self.geo_size
        return max(0, math.ceil(max(past_low, past_high)))

    @property
    def covered(self) -> NDArrayBoolType:
        """Which GEOMED pixels the raw frame covers, as a boolean array."""
        covered: NDArrayBoolType = np.isfinite(self.geo_to_raw[0])
        return covered

    def geo_to_raw_at(self, points: NDArrayFloatType) -> NDArrayFloatType:
        """Carry GEOMED positions to the raw grid through the mesh.

        Parameters:
            points: The GEOMED ``(v, u)`` positions, as a ``(count, 2)`` array.

        Returns:
            The raw positions, as a ``(count, 2)`` array, NaN beyond the mesh.
        """
        return _carry(self.nodes_geo, self.nodes_raw, self.triangles, points)

    def raw_to_geo_at(self, points: NDArrayFloatType) -> NDArrayFloatType:
        """Carry raw positions to the GEOMED grid through the mesh.

        Parameters:
            points: The raw ``(v, u)`` positions, as a ``(count, 2)`` array.

        Returns:
            The GEOMED positions, as a ``(count, 2)`` array, NaN beyond the mesh.
        """
        return _carry(self.nodes_raw, self.nodes_geo, self.triangles, points)


def _carry(
    source: NDArrayFloatType,
    target: NDArrayFloatType,
    triangles: NDArrayIntType,
    points: NDArrayFloatType,
) -> NDArrayFloatType:
    """Map points between the mesh's two grids, linearly within each triangle.

    Parameters:
        source: The mesh nodes' positions on the grid of the points.
        target: The mesh nodes' positions on the other grid.
        triangles: The node indices of each triangle.
        points: The points to map, as a ``(count, 2)`` array.

    Returns:
        The points on the other grid, as a ``(count, 2)`` array, NaN beyond the mesh.
    """
    # Imported here: matplotlib logs its setup when imported, and the programs that import
    # this module through the simulator must keep their streams quiet.
    from matplotlib.tri import LinearTriInterpolator, Triangulation

    mesh = Triangulation(source[:, 0], source[:, 1], triangles)
    columns = [
        LinearTriInterpolator(mesh, target[:, axis])(points[:, 0], points[:, 1])
        for axis in range(2)
    ]
    mapped: NDArrayFloatType = np.column_stack([np.ma.filled(c, np.nan) for c in columns])
    return mapped


def _anchors(geo_size: int) -> NDArrayFloatType:
    """The GEOMED positions of the anchor ring around the frame.

    Parameters:
        geo_size: The GEOMED grid's side, in pixels.

    Returns:
        The anchors, as a ``(count, 2)`` array, spaced along the rectangle that lies
        :data:`ANCHOR_MARGIN_PX` outside the frame.
    """
    lo, hi = -ANCHOR_MARGIN_PX, geo_size - 1.0 + ANCHOR_MARGIN_PX
    ticks = np.unique(np.append(np.arange(lo, hi, _ANCHOR_SPACING_PX), hi))
    ring = [(v, u) for v in ticks for u in ticks if v in (lo, hi) or u in (lo, hi)]
    return np.array(ring)


def scene_raw_grid(scene: Scene) -> RawGridMap | None:
    """The raw-grid map of a scene's frame, if it is drawn on the camera's raw grid.

    A camera whose vidicon chain states a raw grid has a full frame carried there.  A
    scene whose frame is not the camera's native product frame (a subframe) has no place
    on the camera's raw grid and is drawn on its own grid.

    Parameters:
        scene: The typed scene.

    Returns:
        The camera's map, or None for a frame drawn on its own grid.
    """
    entry = instrument_entry(scene.instrument)
    vidicon = entry.detector.vidicon
    if vidicon is None or vidicon.raw_grid is None:
        return None
    native = entry.native_frame_size_px
    if (scene.size_v, scene.size_u) != (native, native):
        return None
    return raw_grid_map(vidicon.raw_grid.positions, vidicon.raw_grid.size_px, native)


def clear_raw_grid_caches() -> None:
    """Drop the cached maps of the cameras' raw grids (test/tooling helper)."""
    raw_grid_map.cache_clear()


@functools.cache
def raw_grid_map(name: str, raw_size: int, geo_size: int) -> RawGridMap:
    """Build a camera's map from its reseau table.

    Parameters:
        name: The reseau table's name, which is the name of the camera's instrument entry
            (``'vgiss_2_nac'``).
        raw_size: The raw grid's side, in pixels.
        geo_size: The GEOMED grid's side, in pixels.

    Returns:
        The map.
    """
    table = np.loadtxt(RESEAU_DIR / f'{name}.csv', delimiter=',', skiprows=1, ndmin=2)
    marks_geo, marks_raw = table[:, 1:3], table[:, 3:5]
    anchors = _anchors(geo_size)
    spline = RBFInterpolator(marks_geo, marks_raw, kernel='thin_plate_spline')
    nodes_geo = np.vstack([marks_geo, anchors])
    nodes_raw = np.vstack([marks_raw, spline(anchors)])
    triangles = Delaunay(nodes_geo).simplices
    gv, gu = np.mgrid[0:geo_size, 0:geo_size].astype(np.float64)
    geo_points = np.column_stack([gv.ravel(), gu.ravel()])
    geo_to_raw = _carry(nodes_geo, nodes_raw, triangles, geo_points)
    geo_to_raw = geo_to_raw.T.reshape(2, geo_size, geo_size)
    off_grid = (geo_to_raw < 0.0) | (geo_to_raw > raw_size - 1.0)
    geo_to_raw[:, off_grid.any(axis=0)] = np.nan
    rv, ru = np.mgrid[0:raw_size, 0:raw_size].astype(np.float64)
    raw_points = np.column_stack([rv.ravel(), ru.ravel()])
    raw_to_geo = _carry(nodes_raw, nodes_geo, triangles, raw_points)
    raw_to_geo = raw_to_geo.T.reshape(2, raw_size, raw_size)
    dv_dv, dv_du = np.gradient(raw_to_geo[0])
    du_dv, du_du = np.gradient(raw_to_geo[1])
    stretch = np.sqrt(np.abs(dv_dv * du_du - dv_du * du_dv))
    return RawGridMap(
        raw_size=raw_size,
        geo_size=geo_size,
        raw_to_geo=raw_to_geo,
        geo_to_raw=geo_to_raw,
        stretch=stretch,
        marks_raw=marks_raw,
        nodes_geo=nodes_geo,
        nodes_raw=nodes_raw,
        triangles=triangles,
    )


def _footprint_means(
    plane: NDArrayFloatType, rmap: RawGridMap, *, factor: int, origin: int = 0
) -> NDArrayFloatType:
    """Average a render plane over every raw pixel's footprint.

    The footprint is the square, on the GEOMED grid, whose side is the raw pixel's stretch,
    centered on the pixel's mapped position.  Its integral is read from the plane's summed
    area table, interpolated bilinearly at the footprint's corners.

    Parameters:
        plane: The render plane, ``factor`` render pixels per GEOMED pixel, which holds the
            GEOMED frame from render pixel ``origin`` on each axis.
        rmap: The camera's map.
        factor: The render pixels per GEOMED pixel along each axis.
        origin: The plane's margin past the frame: the render pixel at which the GEOMED
            frame's first pixel begins.  0 for a plane cut to the frame.

    Returns:
        The raw-grid image.
    """
    size_v, size_u = plane.shape
    table = np.zeros((size_v + 1, size_u + 1), dtype=np.float64)
    table[1:, 1:] = plane.cumsum(axis=0).cumsum(axis=1)
    half = 0.5 * rmap.stretch
    centers = (rmap.raw_to_geo + 0.5) * factor + origin
    reach = half * factor
    lo_v = np.clip(centers[0] - reach, 0.0, size_v)
    hi_v = np.clip(centers[0] + reach, 0.0, size_v)
    lo_u = np.clip(centers[1] - reach, 0.0, size_u)
    hi_u = np.clip(centers[1] + reach, 0.0, size_u)

    def corner(v: NDArrayFloatType, u: NDArrayFloatType) -> NDArrayFloatType:
        read: NDArrayFloatType = ndimage.map_coordinates(table, [v, u], order=1, mode='nearest')
        return read

    total = corner(hi_v, hi_u) - corner(lo_v, hi_u) - corner(hi_v, lo_u) + corner(lo_v, lo_u)
    area = (hi_v - lo_v) * (hi_u - lo_u)
    mean: NDArrayFloatType = np.divide(total, area, out=np.zeros_like(total), where=area > 0.0)
    return mean


def integrate_to_raw(
    signal: NDArrayFloatType,
    point_e: NDArrayFloatType,
    rmap: RawGridMap,
    *,
    factor: int,
    origin: int = 0,
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Carry the frame's render planes to the raw grid.

    A raw pixel takes the mean of each plane over its footprint, not the sum.  Its value
    is therefore the plane's level at that place, although the footprint covers more than
    one GEOMED pixel.  The archive's resample also carries a pixel's DN level unchanged
    between grids of different pixel size.  The planes carry a margin past the frame.  The
    margin holds the footprints of the edge raw pixels that map beyond the frame
    (:attr:`RawGridMap.reach_px`).

    Parameters:
        signal: The intensive-signal plane, ``factor`` render pixels per GEOMED pixel.
        point_e: The point-source plane, scaled the same way.
        rmap: The camera's map.
        factor: The render pixels per GEOMED pixel along each axis.
        origin: The planes' margin past the frame: the render pixel at which the GEOMED
            frame's first pixel begins.  0 for planes cut to the frame.

    Returns:
        The two planes on the raw grid.
    """
    return (
        _footprint_means(signal, rmap, factor=factor, origin=origin),
        _footprint_means(point_e, rmap, factor=factor, origin=origin),
    )


def resample_to_geomed(raw: NDArrayFloatType, rmap: RawGridMap, *, fill: float) -> NDArrayFloatType:
    """Resample a raw-grid frame onto the GEOMED grid by bilinear interpolation.

    Parameters:
        raw: The frame on the raw grid.
        rmap: The camera's map.
        fill: The value of a GEOMED pixel not covered by the raw frame (the product's
            resample border).

    Returns:
        The frame on the GEOMED grid.
    """
    covered = rmap.covered
    coords = np.where(covered[np.newaxis], rmap.geo_to_raw, 0.0)
    out: NDArrayFloatType = ndimage.map_coordinates(raw, coords, order=1, mode='nearest')
    out[~covered] = fill
    return out
