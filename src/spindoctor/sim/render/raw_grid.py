"""The raw vidicon grid and its resample to the archive's GEOMED grid.

A Voyager frame is read out on an 800 by 800 raw grid, and the archive resamples it onto
the 1000 by 1000 GEOMED grid through tiepoints anchored on the camera's reseau marks.  The
simulator composes a scene on the GEOMED grid, so a camera that states a ``raw_grid`` in its
vidicon chain has its frame carried to the raw grid, drawn through the vidicon chain and the
archive's raw-grid steps there, and resampled back.  :class:`RawGridMap` is the camera's
map between the two grids.  It is built from the camera's reseau table
(``src/spindoctor/sim/instruments/reseau/<camera>.csv``), which holds each of the 202 marks
at its GEOMED and its raw position: the map is piecewise linear over the triangulation of
the marks, as the tool that builds the table maps a frame's marks through its tiepoints.

:func:`integrate_to_raw` carries the oversampled render planes to the raw grid, a raw pixel
taking the mean of the planes over the pixel's footprint, so that no interpolation of the
GEOMED grid blurs a star core.  :func:`resample_to_geomed` carries a raw frame back to the
GEOMED grid by bilinear interpolation, which is how the archive resamples.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator, RBFInterpolator

from spindoctor.sim.instruments.resolvers import RESEAU_DIR
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = ['RawGridMap', 'integrate_to_raw', 'raw_grid_map', 'resample_to_geomed']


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
    """

    raw_size: int
    geo_size: int
    raw_to_geo: NDArrayFloatType
    geo_to_raw: NDArrayFloatType
    stretch: NDArrayFloatType
    marks_raw: NDArrayFloatType

    @property
    def covered(self) -> NDArrayBoolType:
        """Which GEOMED pixels the raw frame covers, as a boolean array."""
        covered: NDArrayBoolType = np.isfinite(self.geo_to_raw[0])
        return covered


def _map_points(
    source: NDArrayFloatType, target: NDArrayFloatType, points: NDArrayFloatType
) -> NDArrayFloatType:
    """Map points through the marks: piecewise linear inside their hull, spline outside it.

    Parameters:
        source: The marks' positions on the grid the points are on, as a ``(marks, 2)`` array.
        target: The marks' positions on the other grid.
        points: The points to map, as a ``(count, 2)`` array.

    Returns:
        The points on the other grid, as a ``(count, 2)`` array.
    """
    mapped: NDArrayFloatType = LinearNDInterpolator(source, target)(points)
    outside = np.isnan(mapped[:, 0])
    if outside.any():
        spline = RBFInterpolator(source, target, kernel='thin_plate_spline')
        mapped[outside] = spline(points[outside])
    return mapped


@functools.cache
def raw_grid_map(name: str, raw_size: int, geo_size: int) -> RawGridMap:
    """Build a camera's map from its reseau table.

    Parameters:
        name: The reseau table's name, the camera's instrument entry (``'vgiss_2_nac'``).
        raw_size: The raw grid's side, in pixels.
        geo_size: The GEOMED grid's side, in pixels.

    Returns:
        The map.
    """
    table = np.loadtxt(RESEAU_DIR / f'{name}.csv', delimiter=',', skiprows=1, ndmin=2)
    marks_geo, marks_raw = table[:, 1:3], table[:, 3:5]
    gv, gu = np.mgrid[0:geo_size, 0:geo_size].astype(np.float64)
    geo_to_raw = _map_points(marks_geo, marks_raw, np.column_stack([gv.ravel(), gu.ravel()]))
    geo_to_raw = geo_to_raw.T.reshape(2, geo_size, geo_size)
    off_grid = (geo_to_raw < 0.0) | (geo_to_raw > raw_size - 1.0)
    geo_to_raw[:, off_grid.any(axis=0)] = np.nan
    rv, ru = np.mgrid[0:raw_size, 0:raw_size].astype(np.float64)
    raw_to_geo = _map_points(marks_raw, marks_geo, np.column_stack([rv.ravel(), ru.ravel()]))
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
    )


def _footprint_means(plane: NDArrayFloatType, rmap: RawGridMap, *, factor: int) -> NDArrayFloatType:
    """Average a render plane over every raw pixel's footprint.

    The footprint is the square, on the GEOMED grid, whose side is the raw pixel's stretch,
    centered on the pixel's mapped position.  Its integral is read from the plane's summed
    area table, interpolated bilinearly at the footprint's corners.

    Parameters:
        plane: The frame's render plane, ``factor`` render pixels per GEOMED pixel.
        rmap: The camera's map.
        factor: The render pixels per GEOMED pixel along each axis.

    Returns:
        The raw-grid image.
    """
    size_v, size_u = plane.shape
    table = np.zeros((size_v + 1, size_u + 1), dtype=np.float64)
    table[1:, 1:] = plane.cumsum(axis=0).cumsum(axis=1)
    half = 0.5 * rmap.stretch
    centers = (rmap.raw_to_geo + 0.5) * factor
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
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Carry the frame's render planes to the raw grid.

    A raw pixel takes the mean of each plane over its footprint, so a value keeps its DN
    where the grids differ in pixel size, as the archive's resample keeps it.

    Parameters:
        signal: The intensive-signal plane, cut to the frame, ``factor`` render pixels per
            GEOMED pixel.
        point_e: The point-source plane, cut and scaled the same way.
        rmap: The camera's map.
        factor: The render pixels per GEOMED pixel along each axis.

    Returns:
        The two planes on the raw grid.
    """
    return (
        _footprint_means(signal, rmap, factor=factor),
        _footprint_means(point_e, rmap, factor=factor),
    )


def resample_to_geomed(raw: NDArrayFloatType, rmap: RawGridMap, *, fill: float) -> NDArrayFloatType:
    """Resample a raw-grid frame onto the GEOMED grid by bilinear interpolation.

    Parameters:
        raw: The frame on the raw grid.
        rmap: The camera's map.
        fill: The value of a GEOMED pixel the raw frame does not cover (the product's
            resample border).

    Returns:
        The frame on the GEOMED grid.
    """
    covered = rmap.covered
    coords = np.where(covered[np.newaxis], rmap.geo_to_raw, 0.0)
    out: NDArrayFloatType = ndimage.map_coordinates(raw, coords, order=1, mode='nearest')
    out[~covered] = fill
    return out
