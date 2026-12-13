"""Shared polyhedral-mesh geometry for irregular sim bodies.

The ellipsoid renderers cannot produce the non-ellipsoidal silhouette of an
irregular body (Hyperion, Phoebe).  Because ``oops`` will not gain DSK
support, the sim carries its own small renderer that projects a triangle mesh
through a scene-supplied pose and rasterizes the shaded silhouette.  It is
sim-only: the body's orientation is ground truth from the scene, not from
SPICE.

This module is shared by the image-side renderer (``spindoctor.sim.render.bodies.mesh``)
and the navigator-side predicted-body renderer
(``spindoctor.nav_model.simulated.predicted_body``): the mesh shape and pose are idealized
information both sides may know.  The image side draws the mesh with the rasterizer,
:func:`render_polyhedral_body`.  The navigator side casts rays at the same triangles with
:func:`raycast_mesh_body_image`, which restates the pose and light conventions and draws
with code of its own, so an error in the rasterizer's outline or placement
shows as an offset between the frame and its prediction.  Every function takes explicit
geometry arguments and none reads the scene, so no truth-side information crosses the
boundary here.  A body's :class:`MeshBodySpec` comes from
:meth:`spindoctor.sim.scene.idealized.IdealizedBody.mesh_spec`, which reads only its
idealized mesh keys.

The output contract matches the ellipsoid renderers (``render_ellipsoid_body`` on
the image side, and ``ellipsoid_coverage`` on the
navigator side): a ``(size_v, size_u)`` brightness in [0, 1], lit by the same
Lambertian convention so a mesh body and an ellipsoid body can be compared directly,
and the silhouette beside it.  The night side renders black, so the brightness does
not mark the silhouette.
"""

import math
from dataclasses import dataclass, field

import numpy as np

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

    Returns:
        The :class:`MeshBodyRender` on the ``size`` grid.

    Raises:
        ValueError: On an unknown shading mode, or a center that is not finite.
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
    # Measure the projected vertices from the grid corner at or before the body center,
    # never from the grid's own corner: the rounding of a vertex coordinate then
    # depends only on where the body sits on the pixel grid, so a body draws the same
    # pixels on a canvas of any size.
    origin_v = math.floor(center[0] * aa_scale)
    origin_u = math.floor(center[1] * aa_scale)
    px = (center[1] * aa_scale - origin_u) + verts_cam[:, 0]
    py = (center[0] * aa_scale - origin_v) + verts_cam[:, 1]
    depth = verts_cam[:, 2]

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

    front = (unit_normals[:, 2] > 0.0) & (norm_mag > 1e-9)
    front_idx = np.nonzero(front)[0]
    z_buffer, intensity = _rasterize_faces(
        px=px,
        py=py,
        depth=depth,
        faces=mesh.faces[front_idx],
        face_intensity=face_intensity[front_idx],
        vertex_intensity=vertex_intensity,
        grid_size=(height, width),
        origin=(origin_v, origin_u),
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
            faces=mesh.faces[front_idx],
            face_intensity=np.arccos(np.clip(face_cos, -1.0, 1.0))[front_idx],
            vertex_intensity=vertex_angle,
            grid_size=(height, width),
            origin=(origin_v, origin_u),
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


def _mesh_from_spec(spec: MeshBodySpec) -> Mesh:
    """Build the unit-radius mesh described by a :class:`MeshBodySpec`."""
    return make_irregular_mesh(
        n_lat=spec.n_lat,
        n_lon=spec.n_lon,
        lumpiness=spec.lumpiness,
        seed=spec.seed,
        detail_octaves=spec.detail_octaves,
    )


def mesh_projected_reach_px(semi_axes_px: tuple[float, float, float], spec: MeshBodySpec) -> float:
    """Return how far a mesh body reaches from its center in the image plane.

    The farthest projected vertex, in pixels, of the mesh built from ``spec`` and
    scaled and posed as :func:`render_polyhedral_body` does.  A lumpy mesh reaches
    past its longest semi-axis, and a faceted body's silhouette lies within its
    vertices, so a canvas this far from the center on every side holds the whole body.

    Parameters:
        semi_axes_px: Per-axis ``(a, b, c)`` half-sizes in pixels.
        spec: The mesh shape and pose.

    Returns:
        The largest image-plane distance of any vertex from the body center.
    """
    mesh = _mesh_from_spec(spec)
    semi_a, semi_b, semi_c = semi_axes_px
    verts_cam = stable_matmul3(
        mesh.vertices * np.array([semi_b, semi_a, semi_c]), _rotation_matrix(spec.pose_euler_deg).T
    )
    return float(np.max(stable_hypot(verts_cam[:, 0], verts_cam[:, 1])))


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

    Returns:
        The :class:`MeshBodyRender` on the ``size`` grid.
    """
    mesh = _mesh_from_spec(spec)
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
    )


_RAY_GRID_CELL_PX = 2.0  # hash grid cell of the ray cast, pixels
_RAY_BATCH = 20000  # rays tested per batch
RAYCAST_LATTICE = 5  # rays per side on a limb pixel: odd, so never aligned with the rasterizer's


def _camera_rotation(euler_deg: tuple[float, float, float]) -> NDArrayFloatType:
    """Return the body-to-camera rotation for intrinsic X, Y, Z Euler angles in degrees.

    This restates the pose convention and does not call the rasterizer's matrix helper,
    so a slip in that helper shows as a disagreement between the two.

    Parameters:
        euler_deg: Body orientation as intrinsic X, Y, Z Euler angles, deg.

    Returns:
        The 3 x 3 rotation matrix ``Rz @ Ry @ Rx``.
    """
    ax, ay, az = (math.radians(a) for a in euler_deg)
    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(ax), -math.sin(ax)], [0.0, math.sin(ax), math.cos(ax)]]
    )
    ry = np.array(
        [[math.cos(ay), 0.0, math.sin(ay)], [0.0, 1.0, 0.0], [-math.sin(ay), 0.0, math.cos(ay)]]
    )
    rz = np.array(
        [[math.cos(az), -math.sin(az), 0.0], [math.sin(az), math.cos(az), 0.0], [0.0, 0.0, 1.0]]
    )
    return np.asarray(stable_matmul3(stable_matmul3(rz, ry), rx), dtype=np.float64)


def _dot_rows(left: NDArrayFloatType, right: NDArrayFloatType) -> NDArrayFloatType:
    """Return the row dot products, in plain multiplies and adds that round the same on every CPU.

    Parameters:
        left: The ``(N, 3)`` left rows.
        right: The ``(N, 3)`` right rows.

    Returns:
        The ``(N,)`` row dot products.
    """
    return np.asarray(
        left[:, 0] * right[:, 0] + left[:, 1] * right[:, 1] + left[:, 2] * right[:, 2],
        dtype=np.float64,
    )


class _TriangleCaster:
    """A mesh's triangles in camera axes, hashed on a pixel grid, for orthographic rays.

    The camera axes are ``x`` along u, ``y`` along v, and ``z`` toward the observer.
    A ray runs along ``-z`` from above the body, and the nearest triangle that it crosses
    is the one that it sees.  Every triangle is tested, whichever way it faces.

    Parameters:
        spec: The mesh shape and pose.
        semi_axes_px: Per-axis ``(a, b, c)`` half-sizes in pixels.
        illumination_angle: Image-plane light azimuth in radians (0 = top of the
            image, pi / 2 = right).
        phase_angle: Phase angle in radians.
        ray_bounds: ``(x_low, x_high, y_low, y_high)`` extent of the rays that will be
            cast, in pixels from the body center; the hash covers only this extent.
    """

    def __init__(
        self,
        spec: MeshBodySpec,
        semi_axes_px: tuple[float, float, float],
        illumination_angle: float,
        phase_angle: float,
        ray_bounds: tuple[float, float, float, float],
    ) -> None:
        mesh = _mesh_from_spec(spec)
        semi_a, semi_b, semi_c = semi_axes_px
        camera = stable_matmul3(
            mesh.vertices * np.array([semi_b, semi_a, semi_c]),
            _camera_rotation(spec.pose_euler_deg).T,
        )
        tri = camera[mesh.faces]
        self._origin = tri[:, 0]
        self._edge1 = tri[:, 1] - tri[:, 0]
        self._edge2 = tri[:, 2] - tri[:, 0]
        normal = np.cross(self._edge1, self._edge2)
        normal = normal / np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, np.newaxis]
        # Body-to-Sun direction in (u, v, toward-observer) axes.
        sun = np.array(
            [
                math.sin(illumination_angle) * math.sin(phase_angle),
                -math.cos(illumination_angle) * math.sin(phase_angle),
                math.cos(phase_angle),
            ]
        )
        self.face_cos = stable_matmul3(normal, sun)
        self._ray_z = float(camera[:, 2].max()) + 1.0
        # The hash grid, as sorted (cell, triangle) pairs with a start index per cell.
        # Cells and faces outside the ray bounds are left out, so a body far larger than the
        # canvas costs only what the canvas needs.
        x_low, x_high, y_low, y_high = ray_bounds
        self._cell_min = np.floor(np.array([x_low, y_low]) / _RAY_GRID_CELL_PX).astype(np.int64)
        cell_max = np.floor(np.array([x_high, y_high]) / _RAY_GRID_CELL_PX).astype(np.int64)
        self._cells = cell_max - self._cell_min + 1
        self._face_min = tri[:, :, :2].min(axis=1)
        self._face_max = tri[:, :, :2].max(axis=1)
        low = np.floor(self._face_min / _RAY_GRID_CELL_PX).astype(np.int64)
        high = np.floor(self._face_max / _RAY_GRID_CELL_PX).astype(np.int64)
        low = np.maximum(low, self._cell_min)
        high = np.minimum(high, cell_max)
        kept = np.nonzero((low <= high).all(axis=1))[0]
        low, high = low[kept], high[kept]
        span_x = high[:, 0] - low[:, 0] + 1
        count = span_x * (high[:, 1] - low[:, 1] + 1)
        face = np.repeat(np.arange(len(kept)), count)
        within = np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)
        cell_x = low[face, 0] + within % span_x[face] - self._cell_min[0]
        cell_y = low[face, 1] + within // span_x[face] - self._cell_min[1]
        key = cell_x * self._cells[1] + cell_y
        face = kept[face]
        order = np.argsort(key, kind='stable')
        self._pair_face = face[order]
        self._start = np.searchsorted(key[order], np.arange(self._cells[0] * self._cells[1] + 1))

    @property
    def pair_count(self) -> int:
        """The number of (cell, triangle) pairs held by the hash grid."""
        return len(self._pair_face)

    def footprint(self, size: tuple[int, int], center: tuple[float, float]) -> NDArrayBoolType:
        """Mark the pixels that overlap the projected bounding box of any triangle.

        Parameters:
            size: ``(rows, cols)`` of the pixel grid.
            center: ``(v, u)`` body center in pixel-corner coordinates.

        Returns:
            A ``(rows, cols)`` mask, True where a pixel square meets some triangle's box.
        """
        rows, cols = size
        u_low = np.floor(self._face_min[:, 0] + center[1]).astype(np.int64)
        u_high = np.floor(self._face_max[:, 0] + center[1]).astype(np.int64)
        v_low = np.floor(self._face_min[:, 1] + center[0]).astype(np.int64)
        v_high = np.floor(self._face_max[:, 1] + center[0]).astype(np.int64)
        meets = (u_high >= 0) & (v_high >= 0) & (u_low < cols) & (v_low < rows)
        u_low, u_high = np.clip(u_low[meets], 0, cols), np.clip(u_high[meets] + 1, 0, cols)
        v_low, v_high = np.clip(v_low[meets], 0, rows), np.clip(v_high[meets] + 1, 0, rows)
        # Paint the boxes with a 2-D difference array, then sum it up.
        diff = np.zeros((rows + 1, cols + 1), dtype=np.int64)
        np.add.at(diff, (v_low, u_low), 1)
        np.add.at(diff, (v_low, u_high), -1)
        np.add.at(diff, (v_high, u_low), -1)
        np.add.at(diff, (v_high, u_high), 1)
        return np.asarray(diff.cumsum(axis=0).cumsum(axis=1)[:rows, :cols] > 0)

    def _cast_batch(self, x: NDArrayFloatType, y: NDArrayFloatType) -> NDArrayIntType:
        """Cast a batch of rays and return the face seen by each ray, or -1 for a miss."""
        count = len(x)
        cell_x = np.floor(x / _RAY_GRID_CELL_PX).astype(np.int64) - self._cell_min[0]
        cell_y = np.floor(y / _RAY_GRID_CELL_PX).astype(np.int64) - self._cell_min[1]
        inside = (
            (cell_x >= 0) & (cell_y >= 0) & (cell_x < self._cells[0]) & (cell_y < self._cells[1])
        )
        key = np.where(inside, cell_x * self._cells[1] + cell_y, 0)
        per_ray = np.where(inside, self._start[key + 1] - self._start[key], 0)
        ray = np.repeat(np.arange(count), per_ray)
        within = np.arange(int(per_ray.sum())) - np.repeat(np.cumsum(per_ray) - per_ray, per_ray)
        face = self._pair_face[self._start[key][ray] + within]
        # Moller-Trumbore for a ray from (x, y, ray_z) along (0, 0, -1).
        direction = np.array([0.0, 0.0, -1.0])
        edge1, edge2 = self._edge1[face], self._edge2[face]
        p_vec = np.cross(direction, edge2)
        det = _dot_rows(edge1, p_vec)
        usable = np.abs(det) > 1e-12
        inv_det = np.where(usable, 1.0 / np.where(usable, det, 1.0), 0.0)
        to_ray = np.stack([x[ray], y[ray], np.full(len(ray), self._ray_z)], axis=1)
        to_ray -= self._origin[face]
        bary_u = _dot_rows(to_ray, p_vec) * inv_det
        q_vec = np.cross(to_ray, edge1)
        bary_v = -q_vec[:, 2] * inv_det
        dist = _dot_rows(edge2, q_vec) * inv_det
        hit = usable & (bary_u >= 0) & (bary_v >= 0) & (bary_u + bary_v <= 1) & (dist > 0)
        ray, face, dist = ray[hit], face[hit], dist[hit]
        order = np.lexsort((dist, ray))
        ray, face = ray[order], face[order]
        first = np.ones(len(ray), dtype=bool)
        first[1:] = ray[1:] != ray[:-1]
        seen = np.full(count, -1, dtype=np.int64)
        seen[ray[first]] = face[first]
        return seen

    def cast(self, x: NDArrayFloatType, y: NDArrayFloatType) -> NDArrayIntType:
        """Cast rays through camera-plane points and return the face seen by each ray.

        Parameters:
            x: Ray positions along u, in pixels from the body center.
            y: Ray positions along v, in pixels from the body center.

        Returns:
            The index of the nearest face each ray crosses, or -1 where it misses.
        """
        seen = np.full(len(x), -1, dtype=np.int64)
        for start in range(0, len(x), _RAY_BATCH):
            sl = slice(start, start + _RAY_BATCH)
            seen[sl] = self._cast_batch(x[sl], y[sl])
        return seen


def _differs_from_neighbor(state: NDArrayIntType) -> NDArrayBoolType:
    """Mark the pixels whose state differs from that of any of their eight neighbors.

    Parameters:
        state: The per-pixel integer state; the frame edge repeats its edge pixels.

    Returns:
        True where a neighbor's state is not the pixel's own.
    """
    padded = np.pad(state, 1, mode='edge')
    rows, cols = state.shape
    mixed = np.zeros(state.shape, dtype=bool)
    for dv in range(3):
        for du in range(3):
            if (dv, du) != (1, 1):
                mixed |= padded[dv : dv + rows, du : du + cols] != state
    return mixed


def raycast_mesh_body_image(
    *,
    size: tuple[int, int],
    center: tuple[float, float],
    semi_axes_px: tuple[float, float, float],
    spec: MeshBodySpec,
    illumination_angle: float = 0.0,
    phase_angle: float = 0.0,
    with_lit: bool = False,
) -> MeshBodyRender:
    """Render a mesh body by casting rays at its triangles, independently of the rasterizer.

    One ray goes through each pixel center.  A pixel whose center ray disagrees with
    any of its eight neighbors on hitting the body, or on the lit side against the
    night side, lies on the limb or the terminator, and takes a regular
    :data:`RAYCAST_LATTICE` by :data:`RAYCAST_LATTICE` lattice of rays instead.  Every
    other pixel takes its center ray's face, flat shaded, with a coverage of 1 or 0.
    A pixel whose center ray misses, but which meets the projected bounding box of some
    triangle, takes the lattice as well, so a body smaller than a pixel is not lost.
    The hash of triangles covers only the extent of the rays, so a body much larger than
    the image costs what the image costs.
    The outline never meets the rasterizer's code or sampling: the triangles are placed
    in continuous camera coordinates from the true center and tested for each ray by plane
    intersection, with every face kept.  Only the mesh generator is shared, and the light and
    Euler conventions are restated here.

    Parameters:
        size: ``(size_v, size_u)`` output image size in pixels.
        center: ``(v, u)`` body center in pixel-corner coordinates.
        semi_axes_px: Per-axis ``(a, b, c)`` half-sizes in pixels.
        spec: The mesh shape and pose.
        illumination_angle: Image-plane light azimuth in radians (0 = top).
        phase_angle: Phase angle in radians.
        with_lit: Whether to also find the lit pixels.

    Returns:
        The :class:`MeshBodyRender` on the ``size`` grid, with the same meaning for
        each field as :func:`render_polyhedral_body` gives it.
    """
    rows, cols = size
    bounds = (-center[1], cols - center[1], -center[0], rows - center[0])
    caster = _TriangleCaster(spec, semi_axes_px, illumination_angle, phase_angle, bounds)
    pix_u = np.tile(np.arange(cols), rows)
    pix_v = np.repeat(np.arange(rows), cols)

    def sample(at: NDArrayIntType, off_v: float, off_u: float) -> tuple[NDArrayFloatType, ...]:
        """Cast one ray per listed pixel; return its hit, clipped cosine, and angle."""
        seen = caster.cast(pix_u[at] + off_u - center[1], pix_v[at] + off_v - center[0])
        hit = seen >= 0
        cos = caster.face_cos[np.where(hit, seen, 0)]
        return (
            hit.astype(np.float64),
            np.where(hit, np.clip(cos, 0.0, 1.0), 0.0),
            np.where(hit, np.arccos(np.clip(cos, -1.0, 1.0)), 0.0),
        )

    every = np.arange(rows * cols)
    covered, intensity, angle = sample(every, 0.5, 0.5)
    rays = np.ones(rows * cols)
    # 0 off the body, 1 on its night side, 2 on its lit side.
    lit_state = np.where(covered > 0, np.where(intensity > 0, 2, 1), 0).reshape(size)
    # A pixel whose center ray missed but which meets a triangle's box may hold a body that
    # is smaller than a pixel, so it takes the lattice too.
    boundary = _differs_from_neighbor(lit_state) | (
        (lit_state == 0) & caster.footprint(size, center)
    )
    edge = np.nonzero(boundary.ravel())[0]
    offsets = (np.arange(RAYCAST_LATTICE) + 0.5) / RAYCAST_LATTICE
    lattice = [sample(edge, off_v, off_u) for off_v in offsets for off_u in offsets]
    rays[edge] = len(lattice)
    covered[edge], intensity[edge], angle[edge] = (sum(t[k] for t in lattice) for k in range(3))
    lit = None
    if with_lit:
        # Mean angle of incidence over the covered rays, as a sum so an empty pixel stays out.
        lit = ((covered > 0) & (angle < 0.5 * math.pi * covered)).reshape(size)
    return MeshBodyRender(
        intensity=_as_float64((intensity / rays).reshape(size)),
        coverage=(covered / rays).reshape(size),
        lit=lit,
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
