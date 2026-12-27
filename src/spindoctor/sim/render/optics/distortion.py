"""Residual geometric distortion for the optics stage.

The navigator corrects each camera's known distortion model, so the quantity
actually present in the frames the pipeline consumes -- and the only quantity
this stage plants -- is the residual: a low-order radial polynomial about the
optical center plus an optional small non-radial wander.  A limb fitted at the
frame edge then disagrees with a ring fitted through the center by the
differential residual between their positions, which the navigator gets no
model to remove.

The warp maps each output pixel ``p`` to a source position
``center + (p - center) * (1 + k1*rho^2 + k2*rho^4)`` with
``rho = |p - center| / rho_ref`` and ``rho_ref`` half the image diagonal; the
scene is resampled there by cubic interpolation.  The non-radial term adds a
seeded, smooth 2-D displacement field (its own RNG stream) at the commanded
RMS amplitude.

A simulated twin of a real frame (a scene that sets a ``real_frame``) is drawn through
the simulator's flat camera, and the same stage warps the drawing through the real
camera model.  The render is then handed a camera map: for each detector position of the
frame, the position in the flat drawing that the real camera, turned by the planted
pointing error, sees there.  The warp reads the drawing at the mapped position, and an
explicit residual distortion block is composed after the map: the residual displacement
is taken at the mapped position, as content that the navigator's camera model lacks.
The map is evaluated at the render grid's own pixel positions, so an oversampled render
resamples the drawing at each of its sub-pixels.

The stage runs before the PSF, so a plane is usually zero away from the bodies,
rings, and stars, and the warp resamples only the lit parts.  Lit pixels are
grouped into clusters, and each cluster is warped on its own crop, with a margin
of dark pixels around it.  The warp is linear, so adding the clusters' results
gives the warp of the whole plane.

Before interpolating, the cubic spline computes a coefficient for every pixel of
the crop.  This step, the prefilter, spreads each lit pixel into the dark around
it.  The spread falls by a factor of 2 - sqrt(3), about 0.27, per pixel, so by
about 1e-37 across the margin.  Every lit pixel therefore comes out as the
whole-frame warp makes it, apart from rounding.  Where the whole-frame warp leaves
values below 1e-37 of the peak in the dark, the crops leave zero.

If the areas the crops are interpolated over would add up to at least the
frame's area, the plane is warped in one piece instead.  A plane that smear or a
diffuse sky has lit everywhere is warped that way, and gains nothing.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import ndimage

from spindoctor.sim.render.optics.lit_clusters import (
    CLUSTER_BLOCK_PX,
    cluster_crop,
    find_lit_clusters,
    widen_slice,
)
from spindoctor.sim.render.stages import RenderGrid, SimFrame
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.fields import value_or
from spindoctor.sim.scene.truth_optics import OpticsDistortion
from spindoctor.sim.seeds import derive_effect_seed
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.stable_math import stable_hypot
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'CameraMap',
    'apply_distortion',
    'clear_distortion_caches',
    'distortion_reach_px',
    'drawn_positions',
]

#: A simulated twin's camera map.  Called with arrays of detector positions ``(v, u)``, in
#: pixel corner coordinates of the frame (its first pixel spans 0 to 1 along each axis),
#: it returns the positions in the flat drawing that the real camera sees there, in the
#: same coordinates and with the same shape.
CameraMap = Callable[
    [NDArrayFloatType, NDArrayFloatType], tuple[NDArrayFloatType, NDArrayFloatType]
]

# Control-grid resolution of the non-radial wander before it is smoothly
# upsampled to the render grid: a handful of points keeps the field low-order
# (crater-scale coherent, not per-pixel jitter).
_NONRADIAL_CONTROL = 4

# Dark render-grid pixels kept around each cluster when it is cropped.  The cubic
# prefilter's response falls by 2 - sqrt(3) per pixel, so by about 1e-37 across
# this margin.  A whole number of blocks, so every crop starts on a block edge.
_PREFILTER_MARGIN_PX = 2 * CLUSTER_BLOCK_PX

# The cubic spline reads up to two pixels past a source position.  An output crop
# therefore reaches this many render-grid pixels past its input crop, on top of the
# largest displacement rounded up to a whole pixel.
_SPLINE_REACH_PX = 2

# A plane lit up to its edge, as a frame-filling body lights its margin, is warped in
# one piece, and the prefilter continues the plane past its edge as its mirror image,
# which is not the scene there.  The error that makes in the coefficients falls by
# 2 - sqrt(3) per pixel away from the edge, so by 4e-16 across this many render-grid
# pixels, which the margin keeps between the plane's edge and the pixels the later
# stages read.
_EDGE_PREFILTER_PX = 27

# The fixed-point steps that place a source through the warp: each shrinks the error by the
# warp's relative slope, well under a tenth, so the position settles far below a micro-pixel.
_DRAWN_ITERATIONS = 8

# A camera map's displacement is bounded from its values on a lattice this many detector
# pixels apart, plus every pixel of the lattice's edge rows and columns.  A camera's
# distortion and a planted turn bend the displacement by far under a pixel between
# lattice points, and the bound adds a pixel for it.
_MAP_LATTICE_DETECTOR_PX = 8
_MAP_LATTICE_SLACK_PX = 1


@dataclass(frozen=True)
class _Warp:
    """The resolved warp from output pixel to source position on the render grid.

    Parameters:
        shape: The render-grid shape.
        center_v: Optical center v, pixel-centric on the render grid.
        center_u: Optical center u, pixel-centric on the render grid.
        rho_ref: The radius that normalizes ``rho``, half the render-grid diagonal.
        k1: Radial coefficient of ``rho^2``.
        k2: Radial coefficient of ``rho^4``.
        field_v: The non-radial wander along v over the render grid, or None.
        field_u: The non-radial wander along u over the render grid, or None.
        reach: How far, in render-grid pixels, the warp moves light in any direction,
            including the pixels the cubic spline reads.
        reach_v: How far an output crop extends before and after its input crop along
            v, in render-grid pixels; ``(reach, reach)`` without a camera map.
        reach_u: The same along u.
        camera_map: The twin's camera map, or None.
        margin: How many render-grid pixels the plane extends past the frame.
        factor: The render grid's oversampling factor.
    """

    shape: tuple[int, int]
    center_v: float
    center_u: float
    rho_ref: float
    k1: float
    k2: float
    field_v: NDArrayFloatType | None
    field_u: NDArrayFloatType | None
    reach: int
    reach_v: tuple[int, int]
    reach_u: tuple[int, int]
    camera_map: CameraMap | None = None
    margin: int = 0
    factor: int = 1

    @property
    def has_residual(self) -> bool:
        """Whether the warp carries a residual distortion besides any camera map."""
        return self.k1 != 0.0 or self.k2 != 0.0 or self.field_v is not None


def clear_distortion_caches() -> None:
    """Drop the cached non-radial displacement field (test/tooling helper)."""
    _nonradial_field.cache_clear()


# One entry: the driver sizes the margin from the field before the optics stage
# warps by it, so each render builds the field once.
@lru_cache(maxsize=1)
def _nonradial_field(
    shape: tuple[int, int], rms_px: float, seed: int
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Build a seeded, smooth non-radial displacement field at a target RMS.

    The field is cached, so its planes are read-only.

    Parameters:
        shape: The frame's rows and columns on the render grid.
        rms_px: Target RMS displacement magnitude in render-grid pixels.
        seed: Seed for the field's own RNG stream.

    Returns:
        The ``(field_v, field_u)`` displacement planes.
    """
    rng = np.random.default_rng(seed)
    coarse_v = rng.normal(size=(_NONRADIAL_CONTROL, _NONRADIAL_CONTROL))
    coarse_u = rng.normal(size=(_NONRADIAL_CONTROL, _NONRADIAL_CONTROL))
    zoom = (shape[0] / _NONRADIAL_CONTROL, shape[1] / _NONRADIAL_CONTROL)
    field_v = ndimage.zoom(coarse_v, zoom, order=3)[: shape[0], : shape[1]]
    field_u = ndimage.zoom(coarse_u, zoom, order=3)[: shape[0], : shape[1]]
    magnitude_rms = float(np.sqrt(np.mean(field_v**2 + field_u**2)))
    if magnitude_rms > 0.0:
        scale = rms_px / magnitude_rms
        field_v *= scale
        field_u *= scale
    field_v.setflags(write=False)
    field_u.setflags(write=False)
    return field_v, field_u


def _largest_radial_displacement(
    shape: tuple[int, int], center_v: float, center_u: float, rho_ref: float, k1: float, k2: float
) -> float:
    """The largest radial displacement, in render-grid pixels, anywhere in the frame.

    The displacement at radius ``r`` is ``r * (k1*s + k2*s^2)`` with
    ``s = (r / rho_ref)^2``.  Between the center and the farthest pixel, its
    magnitude peaks either at that pixel or where the displacement's derivative
    vanishes, at ``s = -3*k1 / (5*k2)``.

    Parameters:
        shape: The render-grid shape.
        center_v: Optical center v on the render grid.
        center_u: Optical center u on the render grid.
        rho_ref: The normalizing radius.
        k1: Radial coefficient of ``rho^2``.
        k2: Radial coefficient of ``rho^4``.

    Returns:
        The largest magnitude of the radial displacement.
    """
    r_max = max(
        float(stable_hypot(v - center_v, u - center_u))
        for v in (0.0, shape[0] - 1.0)
        for u in (0.0, shape[1] - 1.0)
    )
    radii = [r_max]
    if k2 != 0.0 and -3.0 * k1 / (5.0 * k2) > 0.0:
        r_turn = rho_ref * math.sqrt(-3.0 * k1 / (5.0 * k2))
        if r_turn < r_max:
            radii.append(r_turn)
    largest = 0.0
    for r in radii:
        s = (r / rho_ref) ** 2
        largest = max(largest, abs(r * (k1 * s + k2 * s**2)))
    return largest


def _source_coords(
    warp: _Warp, out_v: slice, out_u: slice, origin_v: int, origin_u: int
) -> NDArrayFloatType:
    """Source positions, relative to an input crop, for a box of output pixels.

    Parameters:
        warp: The resolved warp.
        out_v: Output rows.
        out_u: Output columns.
        origin_v: The input crop's first row; the positions are measured from it.
        origin_u: The input crop's first column; the positions are measured from it.

    Returns:
        The ``(2, rows, columns)`` source positions.
    """
    if warp.camera_map is not None:
        return _mapped_source_coords(warp, out_v, out_u, origin_v, origin_u)
    rv = (np.arange(out_v.start, out_v.stop, dtype=np.float64) - warp.center_v)[:, np.newaxis]
    ru = (np.arange(out_u.start, out_u.stop, dtype=np.float64) - warp.center_u)[np.newaxis, :]
    coords = np.empty((2, out_v.stop - out_v.start, out_u.stop - out_u.start))
    _radial_source(warp, rv, ru, coords)
    if warp.field_v is not None and warp.field_u is not None:
        coords[0] += warp.field_v[out_v, out_u]
        coords[1] += warp.field_u[out_v, out_u]
    # Subtracting a whole number from a coordinate is exact, so a crop indexes the
    # same positions the whole frame would.
    coords[0] -= origin_v
    coords[1] -= origin_u
    return coords


def _mapped_source_coords(
    warp: _Warp, out_v: slice, out_u: slice, origin_v: int, origin_u: int
) -> NDArrayFloatType:
    """Source positions through a twin's camera map, relative to an input crop.

    Each output pixel's center goes to the detector's pixel corner coordinates, through
    the camera map to the flat drawing, and back to the plane's pixel centric render
    coordinates.  A residual distortion then moves the mapped position by its own
    displacement there.

    Parameters:
        warp: The resolved warp, which carries a camera map.
        out_v: Output rows.
        out_u: Output columns.
        origin_v: The input crop's first row; the positions are measured from it.
        origin_u: The input crop's first column; the positions are measured from it.

    Returns:
        The ``(2, rows, columns)`` source positions.
    """
    assert warp.camera_map is not None
    half = PIXEL_CENTER_TO_CORNER_PX
    det_v = (np.arange(out_v.start, out_v.stop, dtype=np.float64) + half - warp.margin) / (
        warp.factor
    )
    det_u = (np.arange(out_u.start, out_u.stop, dtype=np.float64) + half - warp.margin) / (
        warp.factor
    )
    grid_v, grid_u = np.meshgrid(det_v, det_u, indexing='ij')
    flat_v, flat_u = warp.camera_map(grid_v, grid_u)
    coords = np.empty((2, *grid_v.shape))
    coords[0] = np.asarray(flat_v) * warp.factor - half + warp.margin
    coords[1] = np.asarray(flat_u) * warp.factor - half + warp.margin
    if warp.has_residual:
        mapped = coords.copy()
        _radial_source(warp, mapped[0] - warp.center_v, mapped[1] - warp.center_u, coords)
        if warp.field_v is not None and warp.field_u is not None:
            # The wander is a smooth field over the plane, read at the mapped position;
            # past the plane it repeats its edge value, as it does past the frame.
            coords[0] += ndimage.map_coordinates(warp.field_v, mapped, order=1, mode='nearest')
            coords[1] += ndimage.map_coordinates(warp.field_u, mapped, order=1, mode='nearest')
    coords[0] -= origin_v
    coords[1] -= origin_u
    return coords


def _radial_source(
    warp: _Warp, rv: NDArrayFloatType, ru: NDArrayFloatType, coords: NDArrayFloatType
) -> None:
    """Write the radial warp's source positions for positions relative to the center.

    Parameters:
        warp: The resolved warp.
        rv: The positions' v from the optical center, broadcastable against ``ru``.
        ru: The positions' u from the optical center.
        coords: The ``(2, rows, columns)`` array the source positions are written into.
    """
    # factor = 1 + k1 * rho2 + k2 * rho2**2 and center + r * factor, built in place:
    # over a whole oversampled frame a fresh temporary costs more than the arithmetic
    # in it.  Every step is the IEEE operation of the plain expression, so the
    # positions are unchanged to the last bit.
    factor = rv**2 + ru**2
    factor /= warp.rho_ref**2
    quartic = np.square(factor)
    quartic *= warp.k2
    factor *= warp.k1
    factor += 1.0
    factor += quartic
    del quartic
    np.multiply(rv, factor, out=coords[0])
    coords[0] += warp.center_v
    np.multiply(ru, factor, out=coords[1])
    coords[1] += warp.center_u


def _output_slice(span: slice, reach: tuple[int, int], size: int) -> slice:
    """The output pixels an input span's light can reach, clipped to ``[0, size)``.

    Parameters:
        span: The input crop's rows or columns.
        reach: How far the output extends before and after the span; either may be
            negative when a camera map moves all light one way.
        size: The plane's extent along the axis.

    Returns:
        The output slice, empty when the light leaves the plane.
    """
    start = min(max(span.start - reach[0], 0), size)
    return slice(start, max(start, min(span.stop + reach[1], size)))


def _warp_crop(
    crop: NDArrayFloatType,
    in_v: slice,
    in_u: slice,
    warp: _Warp,
    *,
    output: NDArrayFloatType | None = None,
) -> tuple[slice, slice, NDArrayFloatType]:
    """Warp a crop of a plane, treating the rest of the plane as zero.

    Parameters:
        crop: The plane's values at ``(in_v, in_u)``.
        in_v: The crop's rows in the plane.
        in_u: The crop's columns in the plane.
        warp: The resolved warp.
        output: An array to write the warped values into, shaped like the output
            box; it may be ``crop`` itself, which is read only before the write.
            None allocates one.

    Returns:
        The output rows and columns the crop's light can reach, and the warped
        values there.
    """
    out_v = _output_slice(in_v, warp.reach_v, warp.shape[0])
    out_u = _output_slice(in_u, warp.reach_u, warp.shape[1])
    if out_v.stop == out_v.start or out_u.stop == out_u.start:
        # A camera map has carried the crop's light off the plane.
        return out_v, out_u, np.zeros((out_v.stop - out_v.start, out_u.stop - out_u.start))
    coeffs = ndimage.spline_filter(crop, order=3, output=np.float64, mode='constant')
    coords = _source_coords(warp, out_v, out_u, in_v.start, in_u.start)
    values = ndimage.map_coordinates(
        coeffs, coords, output=output, order=3, mode='constant', cval=0.0, prefilter=False
    )
    return out_v, out_u, values


def _warp_plane(plane: NDArrayFloatType, warp: _Warp) -> None:
    """Warp one plane in place, resampling only its lit clusters.

    Parameters:
        plane: The render-grid plane, modified in place.
        warp: The resolved warp.
    """
    size_v, size_u = plane.shape
    clusters = find_lit_clusters(plane)
    if not clusters.boxes:
        return
    margin = _PREFILTER_MARGIN_PX
    crops = [
        (widen_slice(v, margin, size_v), widen_slice(u, margin, size_u)) for v, u in clusters.boxes
    ]
    # A crop's cost is the area it is interpolated over: the crop widened by the
    # reach.  Once those areas add up to the frame's, one whole-frame warp is cheaper.
    outputs = [
        (_output_slice(v, warp.reach_v, size_v), _output_slice(u, warp.reach_u, size_u))
        for v, u in crops
    ]
    if sum((v.stop - v.start) * (u.stop - u.start) for v, u in outputs) >= size_v * size_u:
        whole_v, whole_u = slice(0, size_v), slice(0, size_u)
        if warp.camera_map is None:
            _warp_crop(plane, whole_v, whole_u, warp, output=plane)
            return
        # A camera map that moves all light one way leaves a band of the plane that no
        # light reaches, outside the output box.
        out_v, out_u, values = _warp_crop(plane, whole_v, whole_u, warp)
        plane[:] = 0.0
        plane[out_v, out_u] = values
        return
    # Every crop is warped before the plane is written, so each reads the plane as it
    # was, without a copy of the whole plane.
    warped = [
        _warp_crop(cluster_crop(clusters, plane, index, in_v, in_u), in_v, in_u, warp)
        for index, (in_v, in_u) in enumerate(crops)
    ]
    plane[:] = 0.0
    for out_v, out_u, values in warped:
        plane[out_v, out_u] += values


def apply_distortion(
    frame: SimFrame,
    *,
    random_seed: int,
    distortion: OpticsDistortion | None,
    camera_map: CameraMap | None = None,
) -> None:
    """Warp the signal and point-source planes by a twin's camera map and the residual.

    A disabled block (all-zero radial coefficients and no non-radial wander) is
    a true no-op, so a scene that names a distortion block without amplitude
    renders bit-identically to one without it.  The center and the non-radial
    amplitude are in detector pixels and convert to the frame's render grid.  A
    camera map, when given, is applied with the residual composed after it (see the
    module docstring).

    Parameters:
        frame: The frame whose planes are warped in place.
        random_seed: The scene's ``random_seed``, which seeds
            the non-radial field's stream.
        distortion: The resolved distortion block (see
            :class:`~spindoctor.sim.render.settings.RenderSettings`), or None.
        camera_map: A simulated twin's camera map, or None.
    """
    warp = _resolve_warp(
        distortion,
        random_seed,
        margin=frame.margin,
        grid=frame.grid,
        camera_map=camera_map,
    )
    if warp is None:
        return
    _warp_plane(frame.signal, warp)
    _warp_plane(frame.point_e, warp)


def drawn_positions(
    frame: SimFrame,
    positions: NDArrayFloatType,
    *,
    random_seed: int,
    distortion: OpticsDistortion | None,
) -> NDArrayFloatType:
    """Where the residual distortion draws point sources placed at given positions.

    The warp reads each output pixel from a source position, so a source placed at ``s`` is
    drawn at the output position ``p`` with ``source(p) = s``, found by fixed-point
    iteration (the displacement is a small fraction of the length over which it varies).

    Parameters:
        frame: The frame, which gives the render grid and its margin.
        positions: The sources' ``(v, u)`` positions before the warp, pixel centric on the
            detector grid, as a ``(count, 2)`` array.
        random_seed: The scene's ``random_seed``, which seeds the non-radial field.
        distortion: The resolved distortion block, or None.

    Returns:
        The drawn positions, in the same coordinates and shape.
    """
    warp = _resolve_warp(
        distortion, random_seed, margin=frame.margin, grid=frame.grid, camera_map=None
    )
    if warp is None:
        return positions
    factor = warp.factor
    wanted = np.column_stack(
        [(positions[:, axis] + 0.5) * factor - 0.5 + warp.margin for axis in range(2)]
    )
    drawn = wanted.copy()
    for _ in range(_DRAWN_ITERATIONS):
        source = np.empty((2, len(drawn)))
        _radial_source(warp, drawn[:, 0] - warp.center_v, drawn[:, 1] - warp.center_u, source)
        if warp.field_v is not None and warp.field_u is not None:
            source[0] += ndimage.map_coordinates(warp.field_v, drawn.T, order=1, mode='nearest')
            source[1] += ndimage.map_coordinates(warp.field_u, drawn.T, order=1, mode='nearest')
        drawn += wanted - source.T
    result: NDArrayFloatType = (drawn - warp.margin + 0.5) / factor - 0.5
    return result


def distortion_reach_px(
    distortion: OpticsDistortion | None,
    random_seed: int,
    *,
    margin: int,
    grid: RenderGrid,
    camera_map: CameraMap | None = None,
) -> int:
    """How far the residual distortion and any camera map move light, in render-grid pixels.

    The warp moves light farther the farther it lies from the optical center, so the
    reach is measured over the frame widened by ``margin``: the pixels the stages
    after the warp read.

    Parameters:
        distortion: The resolved distortion block, or None.
        random_seed: The scene's ``random_seed``, which seeds the non-radial field.
        margin: How far past the frame the reach is measured, in render-grid pixels.
        grid: The render grid, which carries the frame's size.
        camera_map: A simulated twin's camera map, or None.

    Returns:
        The reach, including the pixels the cubic spline reads and the pixels that
        keep the prefilter's response to the plane's edge away from the frame; 0
        when the block is disabled and there is no camera map.
    """
    warp = _resolve_warp(
        distortion,
        random_seed,
        margin=margin,
        grid=grid,
        with_field=False,
        camera_map=camera_map,
    )
    return 0 if warp is None else warp.reach + _EDGE_PREFILTER_PX


def _map_displacement_bounds(
    camera_map: CameraMap, shape: tuple[int, int], *, margin: int, factor: int
) -> tuple[float, float, float, float]:
    """Bound a camera map's displacement over a plane, in render-grid pixels.

    The map is evaluated on a lattice over the plane, with every pixel of its edge
    rows and columns, and the bounds are widened by a pixel (see
    ``_MAP_LATTICE_SLACK_PX``).

    Parameters:
        camera_map: The twin's camera map.
        shape: The plane's shape on the render grid.
        margin: How many render-grid pixels the plane extends past the frame.
        factor: The render grid's oversampling factor.

    Returns:
        The smallest and largest displacement along v, then along u.
    """
    step = _MAP_LATTICE_DETECTOR_PX * factor
    rows = np.unique(np.append(np.arange(0, shape[0], step), shape[0] - 1)).astype(np.float64)
    cols = np.unique(np.append(np.arange(0, shape[1], step), shape[1] - 1)).astype(np.float64)
    plane_v, plane_u = np.meshgrid(rows, cols, indexing='ij')
    half = PIXEL_CENTER_TO_CORNER_PX
    flat_v, flat_u = camera_map(
        (plane_v + half - margin) / factor, (plane_u + half - margin) / factor
    )
    shift_v = (np.asarray(flat_v) * factor - half + margin) - plane_v
    shift_u = (np.asarray(flat_u) * factor - half + margin) - plane_u
    slack = _MAP_LATTICE_SLACK_PX * factor
    return (
        float(np.min(shift_v)) - slack,
        float(np.max(shift_v)) + slack,
        float(np.min(shift_u)) - slack,
        float(np.max(shift_u)) + slack,
    )


def _resolve_warp(
    distortion: OpticsDistortion | None,
    random_seed: int,
    *,
    margin: int,
    grid: RenderGrid,
    with_field: bool = True,
    camera_map: CameraMap | None = None,
) -> _Warp | None:
    """Resolve a distortion block and any camera map into the warp over a plane.

    The optical center, the normalizing radius, and the non-radial field belong to
    the frame.  The plane extends ``margin`` pixels past it on each side, where the
    radial term carries on by its formula and the non-radial field repeats its value
    at the nearest frame pixel.

    Parameters:
        distortion: The resolved distortion block, or None.
        random_seed: The scene's ``random_seed``, which seeds the non-radial field.
        margin: How many render-grid pixels the plane extends past the frame.
        grid: The render grid, which carries the frame's size.
        with_field: Whether to spread the non-radial field over the plane; without it
            the warp carries only its reach, which is all the margin needs.
        camera_map: A simulated twin's camera map, or None.

    Returns:
        The warp, or None when the block is absent or disabled and there is no camera
        map.
    """
    k1 = 0.0
    k2 = 0.0
    nonradial_rms = 0.0
    if distortion is not None:
        k1 = float(declared_value(distortion, 'k1'))
        k2 = float(declared_value(distortion, 'k2'))
        nonradial_rms = float(declared_value(distortion, 'nonradial_rms_px'))
    if k1 == 0.0 and k2 == 0.0 and nonradial_rms == 0.0:
        if camera_map is None:
            return None
        distortion = None

    size_v, size_u = grid.shape
    detector_v, detector_u = grid.detector_shape
    shape = (size_v + 2 * margin, size_u + 2 * margin)
    # A scene states a center in pixel-corner coordinates on the detector grid;
    # the sampling grid below is pixel-centric on the render grid.  A corner
    # coordinate converts like a length, and the half pixel takes it the rest of
    # the way.  The default is the frame's own center, which lands on
    # (size - 1) / 2 by the same route.  The frame starts ``margin`` pixels into
    # the plane.
    center_v_px = detector_v / 2.0 if distortion is None else distortion.center_v
    center_u_px = detector_u / 2.0 if distortion is None else distortion.center_u
    center_v = (
        grid.to_render(float(value_or(center_v_px, detector_v / 2.0)))
        - PIXEL_CENTER_TO_CORNER_PX
        + margin
    )
    center_u = (
        grid.to_render(float(value_or(center_u_px, detector_u / 2.0)))
        - PIXEL_CENTER_TO_CORNER_PX
        + margin
    )
    rho_ref = 0.5 * float(stable_hypot(size_v, size_u))

    # A camera map moves light first, so the residual acts on positions as far past
    # the plane as the map reaches.
    bounds = (0.0, 0.0, 0.0, 0.0)
    map_reach = 0
    if camera_map is not None:
        bounds = _map_displacement_bounds(camera_map, shape, margin=margin, factor=grid.factor)
        map_reach = math.ceil(max(abs(bound) for bound in bounds))
    largest = _largest_radial_displacement(
        (shape[0] + 2 * map_reach, shape[1] + 2 * map_reach),
        center_v + map_reach,
        center_u + map_reach,
        rho_ref,
        k1,
        k2,
    )

    field_v: NDArrayFloatType | None = None
    field_u: NDArrayFloatType | None = None
    if nonradial_rms > 0.0:
        seed = derive_effect_seed(random_seed, 'optics/distortion')
        frame_field_v, frame_field_u = _nonradial_field(
            (size_v, size_u), grid.to_render(nonradial_rms), seed
        )
        if with_field:
            field_v = np.pad(frame_field_v, margin, mode='edge')
            field_u = np.pad(frame_field_u, margin, mode='edge')
        largest += float(np.sqrt(np.max(frame_field_v**2 + frame_field_u**2)))

    if camera_map is None:
        reach = math.ceil(largest) + _SPLINE_REACH_PX
        reach_v = reach_u = (reach, reach)
    else:
        # An output pixel reads the source its displacement points at, so an input crop
        # lights the output pixels the displacement carries back to it: from the
        # largest displacement before the crop to the smallest after it.
        low_v, high_v, low_u, high_u = bounds
        reach_v = (
            math.ceil(high_v + largest) + _SPLINE_REACH_PX,
            math.ceil(largest - low_v) + _SPLINE_REACH_PX,
        )
        reach_u = (
            math.ceil(high_u + largest) + _SPLINE_REACH_PX,
            math.ceil(largest - low_u) + _SPLINE_REACH_PX,
        )
        reach = max(abs(value) for value in (*reach_v, *reach_u))

    return _Warp(
        shape=shape,
        center_v=center_v,
        center_u=center_u,
        rho_ref=rho_ref,
        k1=k1,
        k2=k2,
        field_v=field_v,
        field_u=field_u,
        reach=reach,
        reach_v=reach_v,
        reach_u=reach_u,
        camera_map=camera_map,
        margin=margin,
        factor=grid.factor,
    )
