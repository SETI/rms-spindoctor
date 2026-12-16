"""Shared polyhedral-mesh geometry for irregular sim bodies.

The ellipsoid renderers cannot produce the non-ellipsoidal silhouette of an
irregular body (Hyperion, Phoebe).  Because ``oops`` will not gain DSK
support, the sim carries its own small renderer that projects a triangle mesh
through a scene-supplied pose and rasterizes the shaded silhouette.  It is
sim-only: the body's orientation is ground truth from the scene, not from
SPICE.

This module is deliberately shared between the image-side renderer
(``spindoctor.sim.render.bodies.mesh``) and the navigator-side predicted-body
renderer (``spindoctor.nav_model.simulated.body``): the mesh shape,
pose, and rasterization conventions are idealized information both sides may
know, and sharing one implementation guarantees that a scene's planted
geometry error (via ``nav_override``) is the only difference between the
rendered and the predicted silhouette.  Every function takes explicit
geometry arguments; none reads the scene, so no truth-side information can
cross the boundary here.  A body's :class:`MeshBodySpec` comes from
:meth:`spindoctor.sim.scene.idealized.IdealizedBody.mesh_spec`, which reads only
its idealized mesh keys.

The output contract matches the ellipsoid renderers (``render_ellipsoid_body`` on
the image side, and ``ellipsoid_coverage`` on the
navigator side): a ``(size_v, size_u)`` brightness in [0, 1], lit by the same
Lambertian convention so a mesh body and an ellipsoid body can be compared directly,
and the silhouette beside it.  The night side renders black, so the brightness does
not mark the silhouette.
"""

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from spindoctor.sim.shared.body_view import (
    WHOLE_GRID_PX,
    BodyView,
    minor_semi_axis_px,
    view_axis_depth,
    view_project,
)
from spindoctor.sim.shared.lighting import illumination_vector
from spindoctor.sim.shared.spherical_harmonics import (
    degree_mean_square,
    draw_sh_coefficients,
    evaluate_at_directions,
)
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.stable_math import stable_hypot, stable_matmul3
from spindoctor.support.types import (
    NDArrayBoolType,
    NDArrayComplexType,
    NDArrayFloatType,
    NDArrayIntType,
)


@dataclass(frozen=True)
class Mesh:
    """A triangle mesh in a unit-radius body-fixed frame.

    Parameters:
        vertices: ``(N, 3)`` vertex coordinates (x, y, z).
        faces: ``(M, 3)`` vertex indices, wound so face normals point outward.
    """

    vertices: NDArrayFloatType
    faces: NDArrayIntType


@dataclass(frozen=True)
class MeshBodyRender:
    """One mesh body render: its brightness and its silhouette.

    Parameters:
        intensity: The ``(size_v, size_u)`` brightness in [0, 1], 0 outside the body
            and on its night side.
        coverage: The fraction of each pixel's subpixels a front face covers, in
            [0, 1], however bright the face renders.  A pixel is in the silhouette
            when its coverage is above 0.
        lit: The pixels whose mean angle of incidence over their covered subpixels
            is below 90 deg, the rule the SPICE-backed body model uses for its lit
            region, or None when the render was not asked for it.
    """

    intensity: NDArrayFloatType
    coverage: NDArrayFloatType
    lit: NDArrayBoolType | None = None


def _rotation_matrix(euler_deg: tuple[float, float, float]) -> NDArrayFloatType:
    """Build a rotation matrix from intrinsic X, Y, Z Euler angles in degrees."""
    ax, ay, az = (np.radians(a) for a in euler_deg)
    cx, sx = np.cos(ax), np.sin(ax)
    cy, sy = np.cos(ay), np.sin(ay)
    cz, sz = np.cos(az), np.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return stable_matmul3(stable_matmul3(rz, ry), rx)


def _as_float64(arr: NDArrayFloatType) -> NDArrayFloatType:
    """Return ``arr`` as a contiguous float64 array (typing helper)."""
    return np.ascontiguousarray(arr, dtype=np.float64)


def _orient_faces_outward(vertices: NDArrayFloatType, faces: NDArrayIntType) -> NDArrayIntType:
    """Flip any face whose normal points inward, so all normals point outward.

    For a star-shaped mesh the outward direction at a face is its centroid
    direction from the origin; a face whose geometric normal opposes that is
    rewound.
    """
    oriented = faces.copy()
    p0 = vertices[faces[:, 0]]
    p1 = vertices[faces[:, 1]]
    p2 = vertices[faces[:, 2]]
    normals = np.cross(p1 - p0, p2 - p0)
    centroids = (p0 + p1 + p2) / 3.0
    inward = np.sum(normals * centroids, axis=1) < 0.0
    oriented[inward] = oriented[inward][:, ::-1]
    return oriented


# The irregular shape's relief: a random sum of real spherical harmonics of
# degrees 2 to 5 (index = degree).  Degrees 0 and 1 are zero by construction:
# degree 0 would only resize the body and degree 1 would only move it, and
# neither is irregularity.  The per-degree RMS shares match those of the
# (latitude, longitude) Fourier relief this replaced, measured over 100 seeds
# (#626), so the body keeps its balance of elongation (degree 2) and lopsided
# lumps (degrees 3 to 5).
_BASE_DEGREE_RMS = np.array([0.0, 0.0, 0.082, 0.092, 0.072, 0.040])
# Lowest degree that counts as non-ellipsoidal: degree 2 is an ellipsoid-like
# distortion, degrees 3 and up are what a best-fit ellipsoid leaves behind.
_NON_ELLIPSOIDAL_DEGREE = 3
# The relief's non-ellipsoidal (degree >= 3) RMS per unit lumpiness, as a
# fraction of the unit radius: 1/8, the median of the Fourier relief it
# replaced, so a scene's lumpiness keeps its irregularity (#626).
LUMPINESS_RMS_PER_UNIT = 0.125
# Radius floor, so an extreme lumpiness cannot fold the mesh through its center.
_MIN_RADIUS = 0.2

# The relief amplitude, latitude bands, and longitude divisions of a mesh body whose
# scene entry leaves the key out.
DEFAULT_MESH_LUMPINESS = 0.3
DEFAULT_MESH_N_LAT = 16
DEFAULT_MESH_N_LON = 32


def _octave_degrees(octave: int) -> tuple[int, int]:
    """The inclusive harmonic-degree band of detail octave ``octave`` (>= 1)."""
    top = _BASE_DEGREE_RMS.size - 1
    return top * 2 ** (octave - 1) + 1, top * 2**octave


def _relief_coefficients(seed: int, detail_octaves: int) -> NDArrayComplexType:
    """Draw the relief's harmonic coefficients for one mesh seed.

    The base degrees are drawn with :data:`_BASE_DEGREE_RMS` as their expected
    per-degree RMS, then the whole draw is scaled so its degree >= 3 RMS is
    exactly :data:`LUMPINESS_RMS_PER_UNIT`.  Each detail octave is drawn with
    equal expected power in every degree of its band and scaled to an RMS of
    ``0.5**k`` times the base's degree >= 3 RMS.  Octaves draw from the
    generator after the base, so adding octaves never changes the base shape.

    Parameters:
        seed: The mesh seed.
        detail_octaves: Number of detail octaves (0 = base only).

    Returns:
        The complex coefficient array of :mod:`spindoctor.sim.shared.spherical_harmonics`,
        sized for the highest degree drawn.
    """
    rng = np.random.default_rng(seed)
    base_sigma = _BASE_DEGREE_RMS * np.sqrt(
        4.0 * np.pi / (2.0 * np.arange(_BASE_DEGREE_RMS.size) + 1.0)
    )
    base = draw_sh_coefficients(rng, base_sigma)
    base_ge3 = math.sqrt(float(degree_mean_square(base)[_NON_ELLIPSOIDAL_DEGREE:].sum()))
    banks = [base * (LUMPINESS_RMS_PER_UNIT / base_ge3)]
    for octave in range(1, max(int(detail_octaves), 0) + 1):
        low, high = _octave_degrees(octave)
        degrees = np.arange(high + 1)
        sigma = np.where(degrees >= low, np.sqrt(4.0 * np.pi / (2.0 * degrees + 1.0)), 0.0)
        bank = draw_sh_coefficients(rng, sigma)
        rms = math.sqrt(float(degree_mean_square(bank).sum()))
        banks.append(bank * (0.5**octave * LUMPINESS_RMS_PER_UNIT / rms))
    size = banks[-1].shape[0]
    coeffs = np.zeros((size, size), dtype=np.complex128)
    for bank in banks:
        coeffs[: bank.shape[0], : bank.shape[0]] += bank
    return coeffs


def make_irregular_mesh(
    *,
    n_lat: int = 16,
    n_lon: int = 32,
    lumpiness: float = 0.3,
    seed: int = 0,
    detail_octaves: int = 0,
) -> Mesh:
    """Build a lumpy unit-radius mesh (a UV sphere with low-degree relief).

    The vertex radius is ``1 + lumpiness * h(u)``, floored at 0.2, where ``u`` is
    the vertex's unit direction and ``h`` is a random sum of real spherical
    harmonics of degrees 2 to 5.  Because ``h`` is a function on the sphere, the
    relief is smooth everywhere, poles included, and independent of the mesh's
    own (latitude, longitude) parametrization: refining ``n_lat`` / ``n_lon``
    samples the same surface more finely.  ``h`` has no degree 0 or 1 content,
    so the relief neither resizes the body (its mean radius stays 1) nor moves
    it (its first-order center shift is zero).  Each seed's draw is scaled so
    the non-ellipsoidal part (degrees 3 and up) has an RMS of exactly
    ``lumpiness / 8`` of the radius; the degree 2 part, an ellipsoid-like
    elongation, varies with the seed around two thirds of that.  The same seed
    always yields the same mesh, and ``lumpiness`` 0 gives the unit sphere.

    ``detail_octaves`` adds bands of higher degrees with geometric amplitude
    falloff: octave ``k`` covers degrees ``5 * 2**(k-1) + 1`` to ``5 * 2**k``
    at an RMS of ``0.5**k`` times the base's non-ellipsoidal RMS.  Octave draws
    consume the generator after the base draws, so ``detail_octaves = 0``
    reproduces the base mesh and raising the count never changes the base
    shape.  The mesh resolution must support the frequency content: ``n_lon``
    should exceed roughly four samples per cycle of the top degree
    (``20 * 2**detail_octaves``), and ``n_lat`` half that, or the extra
    degrees alias.

    Parameters:
        n_lat: Number of latitude bands (>= 2).
        n_lon: Number of longitude divisions (>= 3).
        lumpiness: Relief amplitude; the non-ellipsoidal RMS is ``lumpiness / 8``
            of the unit radius.
        seed: Seed selecting the relief.
        detail_octaves: Number of higher-degree detail bands (0 = base only).

    Returns:
        An outward-wound :class:`Mesh`.
    """
    # Unit directions of the ring vertices (row-major by ring, then longitude),
    # then the north and south poles.  The relief is evaluated on these
    # directions rather than on (theta, phi): a Fourier mode in the mesh's own
    # angles takes every value around a pole as it approaches it, which pinches
    # the poles into pits or spikes that refining the mesh only sharpens (#626).
    theta = np.pi * np.arange(1, n_lat) / n_lat
    phi = 2.0 * np.pi * np.arange(n_lon) / n_lon
    theta_grid, phi_grid = np.meshgrid(theta, phi, indexing='ij')
    ring_dirs = np.stack(
        [
            np.sin(theta_grid) * np.cos(phi_grid),
            np.sin(theta_grid) * np.sin(phi_grid),
            np.cos(theta_grid),
        ],
        axis=-1,
    ).reshape(-1, 3)
    poles = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    unit_dirs = np.concatenate([ring_dirs, poles])
    relief = evaluate_at_directions(_relief_coefficients(seed, detail_octaves), unit_dirs)
    radius = np.maximum(1.0 + lumpiness * relief, _MIN_RADIUS)
    vertices = _as_float64(unit_dirs * radius[:, None])
    north_idx = len(ring_dirs)
    south_idx = north_idx + 1

    faces: list[tuple[int, int, int]] = []

    def ring_vertex(ring: int, col: int) -> int:
        return ring * n_lon + (col % n_lon)

    for ring in range(n_lat - 2):
        for col in range(n_lon):
            a = ring_vertex(ring, col)
            b = ring_vertex(ring, col + 1)
            c = ring_vertex(ring + 1, col)
            d = ring_vertex(ring + 1, col + 1)
            faces.append((a, b, d))
            faces.append((a, d, c))
    for col in range(n_lon):
        faces.append((north_idx, ring_vertex(0, col), ring_vertex(0, col + 1)))
        faces.append((south_idx, ring_vertex(n_lat - 2, col + 1), ring_vertex(n_lat - 2, col)))

    face_arr = np.array(faces, dtype=np.int64)
    return Mesh(vertices=vertices, faces=_orient_faces_outward(vertices, face_arr))


# Most candidate pixels one rasterization batch tests.  This bounds only the
# per-candidate arrays (about twenty of this length, near 10 MB); larger batches
# measured no faster.  The rest of the working memory is not bounded by it: the
# per-(face, box row) arrays take about 130 bytes per row, so they grow with the total
# height of all the face boxes (the mesh's face count times their size on the grid),
# and the whole-grid buffers (depth, shade, and the int32 tie-break owner) take 20
# bytes per grid pixel.
_RASTER_BATCH_PIXELS = 2**16
# Sentinel for "no face yet" in the per-pixel tie-break buffer.
_NO_FACE = np.iinfo(np.int32).max


def _rasterize_faces(
    *,
    px: NDArrayFloatType,
    py: NDArrayFloatType,
    depth: NDArrayFloatType,
    faces: NDArrayIntType,
    face_intensity: NDArrayFloatType,
    vertex_intensity: NDArrayFloatType | None,
    grid_size: tuple[int, int],
    origin: tuple[int, int],
    inverse_depth: NDArrayFloatType | None = None,
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Z-buffer and shade a list of projected triangles.

    A face covers the pixels of its bounding box (clipped to the grid) whose centers
    have all three barycentric weights >= 0, and a face whose projected area is below
    1e-9 square pixels covers nothing.  At each pixel the covering face with the
    greatest interpolated depth wins, and among faces at exactly that depth the one
    listed first wins: the result of drawing the faces one at a time in list order
    with a strict ``>`` depth test.

    The vertices and the pixel centers are both measured from ``origin``, so moving
    the faces and the origin together by whole pixels moves the result by exactly
    those pixels, whatever the size of the grid.  A pixel center that lies exactly on
    an edge then gets the same weights wherever the faces are drawn.

    Parameters:
        px: ``(N,)`` vertex column coordinates in pixel-corner units, measured from
            the origin.
        py: ``(N,)`` vertex row coordinates in pixel-corner units, measured from the
            origin.
        depth: ``(N,)`` vertex depths, larger nearer the observer.
        faces: ``(M, 3)`` vertex indices of the faces to draw, in priority order.
        face_intensity: ``(M,)`` flat shade of each face.
        vertex_intensity: ``(N,)`` per-vertex shade interpolated across each face
            (Gouraud), or None to shade each face with ``face_intensity``.
        grid_size: ``(height, width)`` of the grid.
        origin: ``(row, column)`` of the grid pixel whose top-left corner is the
            origin of ``px`` and ``py``.
        inverse_depth: ``(N,)`` reciprocal of each vertex's distance along the camera's
            optical axis, for a perspective view, or None for an orthographic one.  A
            pinhole camera interpolates depth and shade across a face with the weights
            ``w_i * q_i / sum(w_j * q_j)``.  Each weight is scaled by its vertex's
            ``q``.  None keeps the screen-space weights.

    Returns:
        The ``(height, width)`` depth buffer (``-inf`` where no face covers a pixel)
        and the shade buffer (0 there).
    """
    height, width = grid_size
    origin_v, origin_u = origin
    z_buffer = np.full((height, width), -np.inf, dtype=np.float64)
    intensity = np.zeros((height, width), dtype=np.float64)
    xs = px[faces]
    ys = py[faces]
    ds = depth[faces]

    # The boxes are in grid columns and rows.  Clip them in floating point, before
    # any integer conversion, so a vertex far off the grid cannot overflow the cast.
    box_x0 = np.maximum(np.floor(xs.min(axis=1)) + origin_u, 0.0)
    box_x1 = np.minimum(np.ceil(xs.max(axis=1)) + origin_u, float(width - 1))
    box_y0 = np.maximum(np.floor(ys.min(axis=1)) + origin_v, 0.0)
    box_y1 = np.minimum(np.ceil(ys.max(axis=1)) + origin_v, float(height - 1))
    x0, x1, x2 = xs[:, 0], xs[:, 1], xs[:, 2]
    y0, y1, y2 = ys[:, 0], ys[:, 1], ys[:, 2]
    area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    drawn = (box_x0 <= box_x1) & (box_y0 <= box_y1) & (np.abs(area) >= 1e-9)
    keep = np.nonzero(drawn)[0]
    if keep.size == 0:
        return z_buffer, intensity

    # Per-face quantities, kept faces only, in priority order.  The weight of each
    # vertex is the edge function of the opposite edge over the area, written with
    # exactly the operations and operand order of the one-face formula so every
    # weight, depth, and shade is bit-identical to drawing that face alone.
    x0, x1, x2 = x0[keep], x1[keep], x2[keep]
    y0, y1, y2 = y0[keep], y1[keep], y2[keep]
    d0, d1, d2 = ds[keep, 0], ds[keep, 1], ds[keep, 2]
    q0 = q1 = q2 = None
    if inverse_depth is not None:
        qs = inverse_depth[faces[keep]]
        q0, q1, q2 = qs[:, 0], qs[:, 1], qs[:, 2]
    area = area[keep]
    e0x, e0y = x1 - x0, y1 - y0
    e1x, e1y = x2 - x1, y2 - y1
    e2x, e2y = x0 - x2, y0 - y2
    col0 = box_x0[keep].astype(np.int64)
    row0 = box_y0[keep].astype(np.int64)
    n_cols = box_x1[keep].astype(np.int64) - col0 + 1
    n_rows = box_y1[keep].astype(np.int64) - row0 + 1
    flat_shade = face_intensity[keep]
    vertex_shades = None if vertex_intensity is None else vertex_intensity[faces[keep]]

    # One entry per (face, box row), carrying what the weight tests need.  Along a row
    # the pixel-center v is constant, so each weight's first product is computed once
    # per row.  The columns tested (``cand_u``) count from the origin's column and the
    # projected vertices are in the geometry layer's pixel corner coordinates from the
    # origin, so the half pixel goes on to the row and column counts from the origin.
    # These are whole numbers, so a pixel center's coordinates are exact.
    row_face = np.repeat(np.arange(keep.size, dtype=np.int32), n_rows)
    row_first = np.cumsum(n_rows) - n_rows
    row_v = row0[row_face] + (np.arange(row_face.size) - np.repeat(row_first, n_rows))
    gy = (row_v - origin_v) + PIXEL_CENTER_TO_CORNER_PX
    row_a0 = e0x[row_face] * (gy - y0[row_face])
    row_a1 = e1x[row_face] * (gy - y1[row_face])
    row_a2 = e2x[row_face] * (gy - y2[row_face])
    row_e0y, row_e1y, row_e2y = e0y[row_face], e1y[row_face], e2y[row_face]
    row_x0, row_x1, row_x2 = x0[row_face], x1[row_face], x2[row_face]
    row_area = area[row_face]
    row_col0 = col0[row_face] - origin_u
    # The flat grid index of each row's pixel at the origin's column.
    row_pix0 = row_v * width + origin_u
    row_len = n_cols[row_face]
    row_end = np.cumsum(row_len)

    z_flat = z_buffer.reshape(-1)
    shade_flat = intensity.reshape(-1)
    owner = np.full(height * width, _NO_FACE, dtype=np.int32)
    # The rows are drawn in batches, in face order.  The winners within a batch are
    # resolved together, and a batch takes a pixel only from an earlier batch that
    # holds it at a strictly smaller depth, which keeps the one-at-a-time rule exact.
    start = 0
    while start < row_face.size:
        done = int(row_end[start - 1]) if start > 0 else 0
        stop = int(np.searchsorted(row_end, done + _RASTER_BATCH_PIXELS, side='right'))
        stop = max(stop, start + 1)
        rows = slice(start, stop)
        lens = row_len[rows]
        start = stop

        # Test the weights one at a time, dropping the pixels each one rejects.  The
        # first test runs on every box pixel, so its row values are expanded by
        # repetition rather than gathered.
        cand_row = np.repeat(np.arange(rows.start, rows.stop), lens)
        cand_u = np.repeat(row_col0[rows] - (np.cumsum(lens) - lens), lens)
        cand_u += np.arange(cand_u.size)
        gx = cand_u + PIXEL_CENTER_TO_CORNER_PX
        w0 = (
            np.repeat(row_a0[rows], lens)
            - np.repeat(row_e0y[rows], lens) * (gx - np.repeat(row_x0[rows], lens))
        ) / np.repeat(row_area[rows], lens)
        sel = np.nonzero(w0 >= 0)[0]
        cand_row, cand_u, w0 = cand_row[sel], cand_u[sel], w0[sel]
        gx = cand_u + PIXEL_CENTER_TO_CORNER_PX
        w1 = (row_a1[cand_row] - row_e1y[cand_row] * (gx - row_x1[cand_row])) / row_area[cand_row]
        sel = np.nonzero(w1 >= 0)[0]
        cand_row, cand_u, w0, w1 = cand_row[sel], cand_u[sel], w0[sel], w1[sel]
        gx = cand_u + PIXEL_CENTER_TO_CORNER_PX
        w2 = (row_a2[cand_row] - row_e2y[cand_row] * (gx - row_x2[cand_row])) / row_area[cand_row]
        sel = np.nonzero(w2 >= 0)[0]
        cand_row, w0, w1, w2 = cand_row[sel], w0[sel], w1[sel], w2[sel]
        cand_face = row_face[cand_row]
        cand_pix = row_pix0[cand_row] + cand_u[sel]
        if q0 is not None and q1 is not None and q2 is not None:
            # Weight w0 belongs to the third vertex.  Weight w1 belongs to the first vertex.
            # Weight w2 belongs to the second vertex.
            w0 = w0 * q2[cand_face]
            w1 = w1 * q0[cand_face]
            w2 = w2 * q1[cand_face]
            total = w0 + w1 + w2
            w0, w1, w2 = w0 / total, w1 / total, w2 / total
        cand_depth = w0 * d2[cand_face] + w1 * d0[cand_face] + w2 * d1[cand_face]

        # A candidate must beat what the earlier batches left at its pixel; within the
        # batch the greatest depth wins, and an exact depth tie goes to the face
        # listed first.
        sel = np.nonzero(cand_depth > z_flat[cand_pix])[0]
        cand_face, cand_pix, cand_depth = cand_face[sel], cand_pix[sel], cand_depth[sel]
        w0, w1, w2 = w0[sel], w1[sel], w2[sel]
        np.maximum.at(z_flat, cand_pix, cand_depth)
        sel = np.nonzero(cand_depth == z_flat[cand_pix])[0]
        cand_face, cand_pix, cand_depth = cand_face[sel], cand_pix[sel], cand_depth[sel]
        w0, w1, w2 = w0[sel], w1[sel], w2[sel]
        np.minimum.at(owner, cand_pix, cand_face)
        sel = np.nonzero(cand_face == owner[cand_pix])[0]
        owner[cand_pix] = _NO_FACE
        cand_face, cand_pix = cand_face[sel], cand_pix[sel]
        # Store the winner's own depth: of two tied zeros of opposite sign,
        # np.maximum.at may have kept the other one.  Only the depth buffer can see
        # this, never the shade, but it keeps that buffer bit-identical to drawing
        # the faces one at a time.
        z_flat[cand_pix] = cand_depth[sel]
        if vertex_shades is None:
            shade_flat[cand_pix] = flat_shade[cand_face]
        else:
            shade_flat[cand_pix] = (
                w0[sel] * vertex_shades[cand_face, 2]
                + w1[sel] * vertex_shades[cand_face, 0]
                + w2[sel] * vertex_shades[cand_face, 1]
            )
    return z_buffer, intensity


# The distance of the plane that clips a mesh in perspective, as a fraction of the focal length.
_NEAR_PLANE_FRACTION = 1.0e-3
# A mesh wholly ahead of the camera's plane is cut no closer than this fraction of the
# focal length, or half its nearest vertex's depth when that is smaller.
_NEAR_PLANE_FLOOR_FRACTION = 1.0e-9


def _near_plane_depth(focal: float, axis_depth: NDArrayFloatType) -> float:
    """Return the distance along the optical axis of the plane that clips a mesh.

    The plane is a fixed fraction of the focal length.  A mesh with every vertex ahead of
    the camera's plane is cut closer in when its nearest vertex is nearer than that, down to
    a floor.  A face whose ray meets it ahead of the camera is then not cut away.  The
    caller refuses a mesh with a vertex at or behind the camera's plane.

    Parameters:
        focal: The camera's focal length in pixels.
        axis_depth: ``(N,)`` each vertex's distance along the optical axis.

    Returns:
        The distance of the clipping plane along the optical axis.
    """
    near = _NEAR_PLANE_FRACTION * focal
    nearest = float(np.min(axis_depth))
    if nearest > 0.0:
        near = min(near, max(0.5 * nearest, _NEAR_PLANE_FLOOR_FRACTION * focal))
    return near


def _clip_faces_to_near_plane(
    faces: NDArrayIntType,
    axis_depth: NDArrayFloatType,
    near: float,
    vertex_data: NDArrayFloatType,
) -> tuple[NDArrayIntType, NDArrayIntType, NDArrayFloatType, NDArrayFloatType]:
    """Clip triangles to the half-space of the camera that lies beyond a near plane.

    A vertex is kept when its distance along the optical axis exceeds ``near``.  A face
    wholly beyond the plane is kept, a face wholly before it is dropped, and a face that
    crosses it is cut along the plane into one triangle or two, with the cut's vertices
    on the face's edges.  The new vertices carry the data of the edge's ends, interpolated
    linearly in space.

    Parameters:
        faces: ``(M, 3)`` vertex indices.
        axis_depth: ``(N,)`` each vertex's distance along the optical axis.
        near: The distance of the clipping plane along the optical axis.
        vertex_data: ``(N, K)`` per-vertex values to interpolate to the cut's vertices.

    Returns:
        Tuple of (faces, source, vertex_data, axis_depth): the clipped faces, the index of
        the input face each came from, and the vertex data and axis depths extended by
        the cut's vertices.
    """
    ahead = axis_depth[faces] > near
    n_ahead = ahead.sum(axis=1)
    n_vertices = vertex_data.shape[0]
    new_data: list[NDArrayFloatType] = []
    new_depth: list[NDArrayFloatType] = []
    out_faces: list[NDArrayIntType] = []
    out_source: list[NDArrayIntType] = []
    count = n_vertices

    def cut(
        inside: NDArrayIntType, outside: NDArrayIntType
    ) -> tuple[NDArrayIntType, NDArrayFloatType]:
        """Add the vertices where edges from ``inside`` to ``outside`` cross the plane."""
        nonlocal count
        d_in = axis_depth[inside]
        d_out = axis_depth[outside]
        t = (d_in - near) / (d_in - d_out)
        new_data.append(
            vertex_data[inside] + t[:, np.newaxis] * (vertex_data[outside] - vertex_data[inside])
        )
        new_depth.append(np.full(inside.shape[0], near))
        indices = np.arange(count, count + inside.shape[0])
        count += inside.shape[0]
        return indices, t

    whole = np.nonzero(n_ahead == 3)[0]
    out_faces.append(faces[whole])
    out_source.append(whole)
    for ahead_count in (1, 2):
        rows = np.nonzero(n_ahead == ahead_count)[0]
        if rows.size == 0:
            continue
        # Turn each face's corners so the lone corner (the one ahead of the plane for
        # one corner ahead, the one behind it for two) comes first.
        lone_ahead = ahead_count == 1
        lone = np.argmax(ahead[rows] if lone_ahead else ~ahead[rows], axis=1)
        corners = (lone[:, np.newaxis] + np.arange(3)) % 3
        c0, c1, c2 = (faces[rows, corners[:, k]] for k in range(3))
        if lone_ahead:
            p01, _ = cut(c0, c1)
            p02, _ = cut(c0, c2)
            out_faces.append(np.stack([c0, p01, p02], axis=1))
            out_source.append(rows)
        else:
            # Corner c0 is behind the plane. Corners c1 and c2 are ahead of it.
            p10, _ = cut(c1, c0)
            p20, _ = cut(c2, c0)
            out_faces.append(np.stack([c1, c2, p20], axis=1))
            out_faces.append(np.stack([c1, p20, p10], axis=1))
            out_source.extend([rows, rows])
    return (
        np.concatenate(out_faces).astype(faces.dtype),
        np.concatenate(out_source),
        np.concatenate([vertex_data, *new_data]) if new_data else vertex_data,
        np.concatenate([axis_depth, *new_depth]) if new_depth else axis_depth,
    )


def render_polyhedral_body(
    *,
    size: tuple[int, int],
    center: tuple[float, float],
    mesh: Mesh,
    semi_axes_px: tuple[float, float, float],
    pose_euler_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    illumination_angle: float = 0.0,
    phase_angle: float = 0.0,
    anti_aliasing: float = 1.0,
    shading: str = 'flat',
    with_lit: bool = False,
    view: BodyView | None = None,
) -> MeshBodyRender:
    """Render a mesh body's [0, 1] brightness and its silhouette.

    Two shading modes share one rasterization (the same front-face set, the
    same z-buffer, the same silhouette): ``'flat'`` shades each face by its
    own normal, ``'gouraud'`` computes per-vertex normals as the
    area-weighted average of the adjacent face normals and interpolates the
    per-vertex intensities barycentrically across each face, removing the
    facet-boundary shading discontinuities.  The mode never moves the
    silhouette; each caller picks its own mode (the navigator's predicted
    mesh keeps flat shading unless told otherwise).  A face turned away from the
    sun renders black, and the coverage marks it as part of the body all the same.

    Parameters:
        size: ``(size_v, size_u)`` output image size in pixels.
        center: ``(v, u)`` body center in pixels.
        mesh: The unit-radius body mesh.
        semi_axes_px: Per-axis ``(a, b, c)`` half-sizes in pixels applied to the
            mesh in its body frame before the pose rotation.
        pose_euler_deg: Body orientation as intrinsic X, Y, Z Euler angles, deg.
        illumination_angle: Image-plane light azimuth in radians (0 = top).
        phase_angle: Phase angle in radians (0 = fully lit, pi = back-lit).
        anti_aliasing: 0 disables supersampling; (0, 1] supersamples the limb.
        shading: ``'flat'`` (per-face) or ``'gouraud'`` (per-vertex
            interpolated).
        with_lit: Whether to also find the lit pixels by their mean angle of
            incidence, which rasterizes the faces a second time.
        view: The pinhole camera that sees the body, in the ``size`` grid's pixels, or
            None for the orthographic view.  Each vertex lands where its line to the
            camera crosses the image plane (:func:`~spindoctor.sim.shared.body_view.view_project`).
            The shading, the front faces, and the z-buffer keep the body-frame
            geometry.

    Returns:
        The :class:`MeshBodyRender` on the ``size`` grid.

    Raises:
        ValueError: On an unknown shading mode, a center that is not finite, or a mesh with a
            vertex at or behind the camera's plane.
    """
    if shading not in ('flat', 'gouraud'):
        raise ValueError(f"shading must be 'flat' or 'gouraud'; got {shading!r}")
    # A non-finite center would project every face off the grid and render a blank
    # body without complaint.
    if not (math.isfinite(center[0]) and math.isfinite(center[1])):
        raise ValueError(f'center must be finite; got {center!r}')
    size_v, size_u = size
    aa_scale = int(1 + 3 * anti_aliasing) if anti_aliasing > 0 else 1
    height = size_v * aa_scale
    width = size_u * aa_scale

    # Match the ellipsoid renderer's axis convention: semi-axis a (semi_axes_px[0])
    # sets the vertical (v) extent and semi-axis b the horizontal (u) extent.  The
    # projection below sends body x -> u and body y -> v, so scale body x by b and
    # body y by a.
    semi_a, semi_b, semi_c = np.array(semi_axes_px, dtype=np.float64) * aa_scale
    semi = np.array([semi_b, semi_a, semi_c])
    rot = _rotation_matrix(pose_euler_deg)
    verts_cam = stable_matmul3(mesh.vertices * semi, rot.T)
    # In perspective the pose's turn about the line of sight is the frame's in-plane
    # rotation, as for an ellipsoid, so a planted roll turns the whole image rigidly.  The
    # vertices are projected without that turn, through a frame that carries it.
    cos_rz, sin_rz = 1.0, 0.0
    verts_view = verts_cam
    if view is not None:
        cos_rz = math.cos(math.radians(pose_euler_deg[2]))
        sin_rz = math.sin(math.radians(pose_euler_deg[2]))
        pose_unturned = (pose_euler_deg[0], pose_euler_deg[1], 0.0)
        verts_view = stable_matmul3(mesh.vertices * semi, _rotation_matrix(pose_unturned).T)
    p0 = verts_cam[mesh.faces[:, 0]]
    p1 = verts_cam[mesh.faces[:, 1]]
    p2 = verts_cam[mesh.faces[:, 2]]
    normals = np.cross(p1 - p0, p2 - p0)
    norm_mag = np.linalg.norm(normals, axis=1)
    norm_mag = np.maximum(norm_mag, 1e-12)
    unit_normals = normals / norm_mag[:, None]
    # The shared light direction is ordered (v, u, depth); the camera frame here is
    # (u, v, depth).
    light_v, light_u, light_z = illumination_vector(
        illumination_angle=illumination_angle, phase_angle=phase_angle
    )
    light = np.array([light_u, light_v, light_z], dtype=np.float64)
    face_cos = stable_matmul3(unit_normals, light)
    face_intensity = np.clip(face_cos, 0.0, 1.0)

    vertex_intensity: NDArrayFloatType | None = None
    vertex_angle: NDArrayFloatType | None = None
    if shading == 'gouraud':
        # Per-vertex normals: the area-weighted average of the adjacent face
        # normals.  The raw cross products carry twice the face area as their
        # magnitude, so summing them per vertex IS the area weighting.
        vertex_normals = np.zeros_like(verts_cam)
        for corner in range(3):
            np.add.at(vertex_normals, mesh.faces[:, corner], normals)
        vn_mag = np.maximum(np.linalg.norm(vertex_normals, axis=1), 1e-12)
        vertex_normals = vertex_normals / vn_mag[:, None]
        vertex_cos = stable_matmul3(vertex_normals, light)
        vertex_intensity = np.clip(vertex_cos, 0.0, 1.0)
        vertex_angle = np.arccos(np.clip(vertex_cos, -1.0, 1.0))

    faces = mesh.faces
    source: NDArrayIntType = np.arange(faces.shape[0])
    scaled_view = None if view is None else view.scaled(aa_scale)
    if scaled_view is not None:
        # A vertex at or behind the camera's plane has no image.  A face across that
        # plane would fill the frame.  Such a mesh is refused.  A mesh wholly ahead of
        # the plane is cut along a plane just ahead of the camera.
        axis_depth = view_axis_depth(
            scaled_view,
            verts_view[:, 1],
            verts_view[:, 0],
            verts_view[:, 2],
            cos_rz=cos_rz,
            sin_rz=sin_rz,
        )
        if float(np.min(axis_depth)) <= 0.0:
            raise ValueError(
                'the mesh crosses the camera plane: its nearest vertex lies '
                f'{-float(np.min(axis_depth)) / aa_scale:g} px behind it for a focal length '
                f'of {scaled_view.focal / aa_scale:g} px'
            )
        near = _near_plane_depth(scaled_view.focal, axis_depth)
        if bool(np.any(axis_depth[faces] <= near)):
            columns = [verts_cam, verts_view]
            if vertex_intensity is not None and vertex_angle is not None:
                columns += [vertex_intensity[:, np.newaxis], vertex_angle[:, np.newaxis]]
            faces, source, data, _ = _clip_faces_to_near_plane(
                faces, axis_depth, near, np.concatenate(columns, axis=1)
            )
            verts_cam = data[:, :3]
            verts_view = data[:, 3:6]
            if vertex_intensity is not None and vertex_angle is not None:
                vertex_intensity = data[:, 6]
                vertex_angle = data[:, 7]
    # Measure the projected vertices from the grid corner at or before the body center,
    # never from the grid's own corner: the rounding of a vertex coordinate then
    # depends only on where the body sits on the pixel grid, so a body draws the same
    # pixels on a canvas of any size.
    origin_v = math.floor(center[0] * aa_scale)
    origin_u = math.floor(center[1] * aa_scale)
    inverse_depth: NDArrayFloatType | None = None
    depth = verts_cam[:, 2]
    if scaled_view is None:
        vertex_du, vertex_dv = verts_cam[:, 0], verts_cam[:, 1]
    else:
        # Only the vertices of the faces left by the clipping are projected.  A vertex
        # the clipping dropped can lie on or behind the camera's plane, where its
        # projection divides by zero.  The body's center stands in for it.
        used = np.zeros(verts_view.shape[0], dtype=bool)
        used[faces] = True
        verts_used = np.where(used[:, np.newaxis], verts_view, 0.0)
        vertex_dv, vertex_du = view_project(
            scaled_view,
            verts_used[:, 1],
            verts_used[:, 0],
            verts_used[:, 2],
            cos_rz=cos_rz,
            sin_rz=sin_rz,
        )
        axis_depth = view_axis_depth(
            scaled_view,
            verts_used[:, 1],
            verts_used[:, 0],
            verts_used[:, 2],
            cos_rz=cos_rz,
            sin_rz=sin_rz,
        )
        inverse_depth = 1.0 / axis_depth
        # The nearer face is the one closer along the camera's optical axis.  The body's
        # own line of sight is a different axis.
        depth = -axis_depth
    px = (center[1] * aa_scale - origin_u) + vertex_du
    py = (center[0] * aa_scale - origin_v) + vertex_dv

    front = ((unit_normals[:, 2] > 0.0) & (norm_mag > 1e-9))[source]
    front_idx = np.nonzero(front)[0]
    z_buffer, intensity = _rasterize_faces(
        px=px,
        py=py,
        depth=depth,
        faces=faces[front_idx],
        face_intensity=face_intensity[source][front_idx],
        vertex_intensity=vertex_intensity,
        grid_size=(height, width),
        origin=(origin_v, origin_u),
        inverse_depth=inverse_depth,
    )

    covered = np.isfinite(z_buffer)
    lit: NDArrayBoolType | None = None
    if with_lit:
        # The same faces shaded by their angle of incidence instead of its clipped
        # cosine; the mean over each pixel's covered subpixels decides whether it is lit.
        _, angle = _rasterize_faces(
            px=px,
            py=py,
            depth=depth,
            faces=faces[front_idx],
            face_intensity=np.arccos(np.clip(face_cos, -1.0, 1.0))[source][front_idx],
            vertex_intensity=vertex_angle,
            grid_size=(height, width),
            origin=(origin_v, origin_u),
            inverse_depth=inverse_depth,
        )
        angle_sum = angle.reshape(size_v, aa_scale, size_u, aa_scale).sum(axis=(1, 3))
        count = covered.reshape(size_v, aa_scale, size_u, aa_scale).sum(axis=(1, 3))
        lit = np.asarray(
            (count > 0) & (angle_sum < 0.5 * math.pi * np.maximum(count, 1)), dtype=bool
        )
    coverage = np.asarray(covered, dtype=np.float64)
    if aa_scale > 1:
        intensity = intensity.reshape(size_v, aa_scale, size_u, aa_scale).mean(axis=(1, 3))
        coverage = coverage.reshape(size_v, aa_scale, size_u, aa_scale).mean(axis=(1, 3))
    return MeshBodyRender(
        intensity=_as_float64(np.clip(intensity, 0.0, 1.0)), coverage=coverage, lit=lit
    )


@dataclass(frozen=True)
class MeshBodySpec:
    """The mesh shape and pose for an irregular body, read from scene params.

    Kept separate from the image so the same spec drives both the rendered data
    and the navigator's predicted silhouette (or, for a shape-mismatch fixture,
    two deliberately different specs).

    Parameters:
        lumpiness: Surface-relief amplitude; the non-ellipsoidal relief has an
            RMS of ``lumpiness / 8`` of the unit radius.
        n_lat: Mesh latitude bands.
        n_lon: Mesh longitude divisions.
        seed: Seed selecting which irregular shape is generated.
        pose_euler_deg: Body orientation as intrinsic X, Y, Z Euler angles, deg.
        detail_octaves: Bands of higher harmonic degrees added to the base
            relief (see :func:`make_irregular_mesh`); part of the published shape.
    """

    lumpiness: float = DEFAULT_MESH_LUMPINESS
    n_lat: int = DEFAULT_MESH_N_LAT
    n_lon: int = DEFAULT_MESH_N_LON
    seed: int = 0
    pose_euler_deg: tuple[float, float, float] = field(default=(0.0, 0.0, 0.0))
    detail_octaves: int = 0


@lru_cache(maxsize=16)
def mesh_projected_reach_px(
    semi_axes_px: tuple[float, float, float], spec: MeshBodySpec, *, include_depth: bool = False
) -> float:
    """Return how far a mesh body reaches from its center in the image plane.

    The farthest projected vertex, in pixels, of the mesh built from ``spec`` and
    scaled and posed as :func:`render_polyhedral_body` does.  A lumpy mesh reaches
    past its longest semi-axis, and a faceted body's silhouette lies within its
    vertices, so a canvas this far from the center on every side holds the whole body.

    Parameters:
        semi_axes_px: Per-axis ``(a, b, c)`` half-sizes in pixels.
        spec: The mesh shape and pose.
        include_depth: True to measure each vertex's distance from the center in space,
            its depth along the line of sight included.  A perspective view moves a vertex
            by its depth.  A body that is long along the line of sight reaches farther
            than its image-plane reach says.

    Returns:
        The largest distance of any vertex from the body center, in the image plane or
        in space.  The result is cached by its arguments, since the navigator and the
        renderer ask for the same mesh's reach again and again.
    """
    mesh = make_irregular_mesh(
        n_lat=spec.n_lat,
        n_lon=spec.n_lon,
        lumpiness=spec.lumpiness,
        seed=spec.seed,
        detail_octaves=spec.detail_octaves,
    )
    semi_a, semi_b, semi_c = semi_axes_px
    verts_cam = stable_matmul3(
        mesh.vertices * np.array([semi_b, semi_a, semi_c]), _rotation_matrix(spec.pose_euler_deg).T
    )
    reach = stable_hypot(verts_cam[:, 0], verts_cam[:, 1])
    if include_depth:
        reach = stable_hypot(reach, verts_cam[:, 2])
    return float(np.max(reach))


def _mesh_vertex_images(
    semi_axes_px: tuple[float, float, float],
    spec: MeshBodySpec,
    view: BodyView,
    mesh: Mesh | None = None,
) -> tuple[NDArrayFloatType, NDArrayFloatType] | None:
    """Return the offsets of a mesh body's projected vertices from its center's image.

    The vertices of the mesh (built from ``spec`` unless ``mesh`` is given) are scaled and
    posed as :func:`render_polyhedral_body` does, then projected through ``view``.

    Parameters:
        semi_axes_px: Per-axis ``(a, b, c)`` half-sizes in pixels.
        spec: The mesh shape and pose.
        view: The camera, in the same pixels as ``semi_axes_px``.
        mesh: The unit mesh to project, for a body whose relief reshaped it, or None for
            the mesh that ``spec`` builds.

    Returns:
        ``(dv, du)``, one entry per vertex of the faces the renderer draws, or None when a
        vertex is at or behind the camera's plane.  A face across that plane has an
        unbounded image.  A vertex between that plane and the renderer's near plane is
        cut away with its faces' ends, and the entries are those of the cut faces.
    """
    if mesh is None:
        mesh = make_irregular_mesh(
            n_lat=spec.n_lat,
            n_lon=spec.n_lon,
            lumpiness=spec.lumpiness,
            seed=spec.seed,
            detail_octaves=spec.detail_octaves,
        )
    semi_a, semi_b, semi_c = semi_axes_px
    pose = spec.pose_euler_deg
    verts = stable_matmul3(
        mesh.vertices * np.array([semi_b, semi_a, semi_c]),
        _rotation_matrix((pose[0], pose[1], 0.0)).T,
    )
    cos_rz = math.cos(math.radians(pose[2]))
    sin_rz = math.sin(math.radians(pose[2]))
    depth = view_axis_depth(
        view, verts[:, 1], verts[:, 0], verts[:, 2], cos_rz=cos_rz, sin_rz=sin_rz
    )
    if bool(np.any(depth <= 0.0)):
        return None
    near = _near_plane_depth(view.focal, depth)
    if bool(np.any(depth <= near)):
        # The renderer cuts the faces along the near plane.  The image is that of the
        # cut faces' vertices, not of the vertices that lie between the plane and the camera.
        faces, _, verts, _ = _clip_faces_to_near_plane(mesh.faces, depth, near, verts)
        verts = verts[np.unique(faces)]
    return view_project(view, verts[:, 1], verts[:, 0], verts[:, 2], cos_rz=cos_rz, sin_rz=sin_rz)


def mesh_perspective_reach_px(
    semi_axes_px: tuple[float, float, float], spec: MeshBodySpec, view: BodyView
) -> float:
    """Return how far a mesh body's image reaches from its center's image in perspective.

    A mesh with every vertex ahead of the camera has its image inside the hull of its
    projected vertices, whatever the camera's distance from the body's center.  A vertex
    between the camera's plane and the renderer's near plane is replaced by the vertices
    where the cut faces meet the near plane.

    Parameters:
        semi_axes_px: Per-axis ``(a, b, c)`` half-sizes in pixels.
        spec: The mesh shape and pose.
        view: The camera, in the same pixels as ``semi_axes_px``.

    Returns:
        The largest distance of a projected vertex from the center's image, plus a pixel, or
        :data:`~spindoctor.sim.shared.body_view.WHOLE_GRID_PX` when a vertex is at or
        behind the camera's plane.
    """
    images = _mesh_vertex_images(semi_axes_px, spec, view)
    if images is None:
        return WHOLE_GRID_PX
    return float(np.max(stable_hypot(images[1], images[0]))) + 1.0


def mesh_perspective_extents_px(
    semi_axes_px: tuple[float, float, float],
    spec: MeshBodySpec,
    view: BodyView,
    mesh: Mesh | None = None,
) -> tuple[float, float, float, float] | None:
    """Return the rows and columns a mesh body's image spans in the perspective view.

    Parameters:
        semi_axes_px: Per-axis ``(a, b, c)`` half-sizes in pixels.
        spec: The mesh shape and pose.
        view: The camera, in the same pixels as ``semi_axes_px``.
        mesh: The unit mesh to project, for a body whose relief reshaped it, or None for
            the mesh that ``spec`` builds.

    Returns:
        ``(v_min, v_max, u_min, u_max)``, the extremes of the projected vertices' offsets
        from the center's image, widened by a pixel, or None when a vertex is at or behind
        the camera's plane.
    """
    images = _mesh_vertex_images(semi_axes_px, spec, view, mesh)
    if images is None:
        return None
    image_v, image_u = images
    return (
        float(np.min(image_v)) - 1.0,
        float(np.max(image_v)) + 1.0,
        float(np.min(image_u)) - 1.0,
        float(np.max(image_u)) + 1.0,
    )


def mesh_perspective_minor_semi_axis_px(
    semi_axes_px: tuple[float, float, float],
    spec: MeshBodySpec,
    view: BodyView,
    mesh: Mesh | None = None,
) -> float:
    """Return half the narrowest width of a mesh body's image in the perspective view.

    Parameters:
        semi_axes_px: Per-axis ``(a, b, c)`` half-sizes in pixels.
        spec: The mesh shape and pose.
        view: The camera, in the same pixels as ``semi_axes_px``.
        mesh: The unit mesh to project, for a body whose relief reshaped it, or None for
            the mesh that ``spec`` builds.

    Returns:
        Half the narrowest width of the hull of the projected vertices, in pixels, or
        :data:`~spindoctor.sim.shared.body_view.WHOLE_GRID_PX` when a vertex is at or behind
        the camera's plane.
    """
    images = _mesh_vertex_images(semi_axes_px, spec, view, mesh)
    if images is None:
        return WHOLE_GRID_PX
    return minor_semi_axis_px(images[0], images[1])


def render_mesh_body_image(
    *,
    size: tuple[int, int],
    center: tuple[float, float],
    semi_axes_px: tuple[float, float, float],
    spec: MeshBodySpec,
    illumination_angle: float = 0.0,
    phase_angle: float = 0.0,
    anti_aliasing: float = 1.0,
    with_lit: bool = False,
    view: BodyView | None = None,
) -> MeshBodyRender:
    """Render an irregular mesh body from a :class:`MeshBodySpec`.

    A thin convenience over ``make_irregular_mesh`` + ``render_polyhedral_body``
    so the render path and the navigator's prediction share one primitive.

    Parameters:
        size: ``(size_v, size_u)`` output image size in pixels.
        center: ``(v, u)`` body center in pixels.
        semi_axes_px: Per-axis ``(a, b, c)`` half-sizes in pixels.
        spec: The mesh shape and pose.
        illumination_angle: Image-plane light azimuth in radians.
        phase_angle: Phase angle in radians.
        anti_aliasing: Limb supersampling control.
        with_lit: Whether to also find the lit pixels (see
            :func:`render_polyhedral_body`).
        view: The pinhole camera that sees the body, in the ``size`` grid's pixels, or
            None for the orthographic view.

    Returns:
        The :class:`MeshBodyRender` on the ``size`` grid.
    """
    mesh = make_irregular_mesh(
        n_lat=spec.n_lat,
        n_lon=spec.n_lon,
        lumpiness=spec.lumpiness,
        seed=spec.seed,
        detail_octaves=spec.detail_octaves,
    )
    return render_polyhedral_body(
        size=size,
        center=center,
        mesh=mesh,
        semi_axes_px=semi_axes_px,
        pose_euler_deg=spec.pose_euler_deg,
        illumination_angle=illumination_angle,
        phase_angle=phase_angle,
        anti_aliasing=anti_aliasing,
        with_lit=with_lit,
        view=view,
    )


def mesh_envelope_outline_semi_axes(
    semi_axes_px: tuple[float, float, float], spec: MeshBodySpec
) -> tuple[float, float]:
    """Return the semi-axes of the outline a mesh body's ellipsoidal envelope casts.

    The envelope is the ellipsoid scaled and posed as :func:`render_polyhedral_body`
    scales and poses the mesh, so its outline is the ellipse its projection onto the image
    plane makes.  The axis the pose points along the line of sight does not count, so a
    thin body seen face-on has a wide outline.  The mesh's lumps are left out.

    Parameters:
        semi_axes_px: Per-axis ``(a, b, c)`` half-sizes in pixels.
        spec: The mesh shape and pose.

    Returns:
        Tuple of (largest, shortest) semi-axis of the outline, in pixels.
    """
    semi_a, semi_b, semi_c = semi_axes_px
    rotation = _rotation_matrix(spec.pose_euler_deg)
    scale = np.array([semi_b, semi_a, semi_c])
    # The rows of the rotated, scaled axes give the outline's covariance on the image.
    camera = rotation[:2] * scale[np.newaxis, :]
    covariance = np.sum(camera[:, np.newaxis, :] * camera[np.newaxis, :, :], axis=2)
    eigenvalues = np.linalg.eigvalsh(covariance)
    return float(np.sqrt(max(eigenvalues[1], 0.0))), float(np.sqrt(max(eigenvalues[0], 0.0)))
