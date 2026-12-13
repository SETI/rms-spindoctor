"""Navigator-side ray cast of a mesh body, independent of the rasterizer.

:func:`raycast_mesh_body_image` predicts the silhouette and shading of the mesh body that
:func:`spindoctor.sim.shared.mesh.render_polyhedral_body` rasterizes.  It restates the pose
and light conventions and draws with code of its own, and it shares only the mesh generator
with the rasterizer, so an error in the rasterizer's outline or placement shows as an offset
between the frame and its prediction.  It lives apart from the mesh module so that the two
drawing paths share no code, and to keep each module within the module size limit.

A pixel on the limb or the terminator is refined with a regular lattice of rays.  A body at
least one pixel across keeps a fixed five by five lattice.  A smaller body takes a finer
fixed lattice, sized from its smallest projected width over all directions so that about five
rays cross it, because a body far smaller than a pixel across, or a thin body of any length
rotated off the pixel axes, would otherwise fall between every ray of the coarse lattice.
"""

import math

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from spindoctor.sim.shared.mesh import MeshBodyRender, MeshBodySpec, mesh_from_spec
from spindoctor.support.stable_math import stable_matmul3
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType, NDArrayIntType

_RAY_GRID_CELL_PX = 2.0  # hash grid cell of the ray cast, pixels
_RAY_BATCH = 20000  # rays tested per batch
_FOOTPRINT_CHUNK = 2_000_000  # (triangle, pixel) pairs tested per chunk of the footprint
_EDGE_TOLERANCE = 1e-9  # pixel^2; keeps a pixel that a rounding error would drop
RAYCAST_LATTICE = 5  # rays per side on a limb pixel: odd, so never aligned with the rasterizer's
# A body whose smallest projected width is at least this many pixels keeps the fixed lattice.
RAYCAST_FINE_BELOW_PX = 1.0
# A smaller body gets a lattice sized so that about this many rays cross its smallest width.
RAYCAST_RAYS_ACROSS = 5
# The most rays per side on a refined pixel.  A body whose smallest width is below
# RAYCAST_RAYS_ACROSS / RAYCAST_LATTICE_MAX pixels, down to zero, takes this lattice, so the
# work on a degenerate body stays bounded.
RAYCAST_LATTICE_MAX = 101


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


def _square_meets_triangle(
    tri: NDArrayFloatType, pix_u: NDArrayIntType, pix_v: NDArrayIntType
) -> NDArrayBoolType:
    """Test whether each pixel's unit square meets its triangle, whose box overlaps it.

    Parameters:
        tri: The ``(N, 3, 2)`` triangle vertices as ``(u, v)`` pixel-corner coordinates.
        pix_u: The ``(N,)`` column of each pixel.
        pix_v: The ``(N,)`` row of each pixel.

    Returns:
        True where the closed square meets the closed triangle.  A triangle of zero
        area is tested against the line of each edge on both sides, which is exact for
        its segment or its point.
    """
    area = (tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1]) - (
        tri[:, 1, 1] - tri[:, 0, 1]
    ) * (tri[:, 2, 0] - tri[:, 0, 0])
    flat = np.abs(area) <= _EDGE_TOLERANCE
    sign = np.where(area < 0, -1.0, 1.0)
    meets = np.ones(len(tri), dtype=bool)
    for a in range(3):
        start, end = tri[:, a], tri[:, (a + 1) % 3]
        inner = np.ones(len(tri), dtype=bool)
        above = np.ones(len(tri), dtype=bool)
        below = np.ones(len(tri), dtype=bool)
        for du in (0, 1):
            for dv in (0, 1):
                edge = (end[:, 0] - start[:, 0]) * (pix_v + dv - start[:, 1]) - (
                    end[:, 1] - start[:, 1]
                ) * (pix_u + du - start[:, 0])
                inner &= edge * sign < -_EDGE_TOLERANCE
                above &= edge > _EDGE_TOLERANCE
                below &= edge < -_EDGE_TOLERANCE
        meets &= ~np.where(flat, above | below, inner)
    return meets


def _mark_large_triangle(
    mask: NDArrayBoolType, corner: NDArrayFloatType, low: NDArrayIntType, high: NDArrayIntType
) -> None:
    """Mark the pixels of one triangle whose box holds more than a chunk, by bands of rows.

    Parameters:
        mask: The ``(rows, cols)`` footprint mask, updated in place.
        corner: The triangle's ``(3, 2)`` vertices as ``(u, v)`` pixel-corner coordinates.
        low: The ``(u, v)`` of the first pixel of the triangle's clipped box.
        high: The ``(u, v)`` of the last pixel of the triangle's clipped box.
    """
    span_u = int(high[0] - low[0] + 1)
    rows_per_band = max(1, _FOOTPRINT_CHUNK // span_u)
    for v_start in range(int(low[1]), int(high[1]) + 1, rows_per_band):
        v_stop = min(v_start + rows_per_band, int(high[1]) + 1)
        pix_v = np.repeat(np.arange(v_start, v_stop), span_u)
        pix_u = np.tile(np.arange(int(low[0]), int(high[0]) + 1), v_stop - v_start)
        tri = np.broadcast_to(corner, (len(pix_u), 3, 2))
        keep = _square_meets_triangle(tri, pix_u, pix_v)
        mask[pix_v[keep], pix_u[keep]] = True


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
        mesh = mesh_from_spec(spec)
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
        self._faces_observer = normal[:, 2] > 0
        self._ray_z = float(camera[:, 2].max()) + 1.0
        # The hash grid, as sorted (cell, triangle) pairs with a start index per cell.
        # Cells and faces outside the ray bounds are left out, so a body far larger than the
        # canvas costs only what the canvas needs.
        x_low, x_high, y_low, y_high = ray_bounds
        self._cell_min = np.floor(np.array([x_low, y_low]) / _RAY_GRID_CELL_PX).astype(np.int64)
        cell_max = np.floor(np.array([x_high, y_high]) / _RAY_GRID_CELL_PX).astype(np.int64)
        self._cells = cell_max - self._cell_min + 1
        self._tri_xy = tri[:, :, :2]
        self._face_min = tri[:, :, :2].min(axis=1)
        self._face_max = tri[:, :, :2].max(axis=1)
        self._min_width = _minimum_width(camera[:, :2])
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
    def smallest_width_px(self) -> float:
        """The body's smallest projected width over all directions, in pixels."""
        return self._min_width

    @property
    def pair_count(self) -> int:
        """The number of (cell, triangle) pairs held by the hash grid."""
        return len(self._pair_face)

    def footprint(self, size: tuple[int, int], center: tuple[float, float]) -> NDArrayBoolType:
        """Mark the pixels whose unit square meets the projection of any triangle.

        The test is exact for a closed triangle and a closed pixel square: their boxes
        overlap, and for every edge of the triangle some corner of the square lies on or
        inside the edge's line.  A triangle of zero area is tested as its segment or its
        point, so an edge-on or sub-pixel body keeps its pixels.  A thin body marks about
        as many pixels as its outline touches, rather than the area of its triangles'
        boxes.

        Parameters:
            size: ``(rows, cols)`` of the pixel grid.
            center: ``(v, u)`` body center in pixel-corner coordinates.

        Returns:
            A ``(rows, cols)`` mask, True where a pixel square meets some triangle.
        """
        rows, cols = size
        mask = np.zeros((rows, cols), dtype=bool)
        corners = self._tri_xy + np.array([center[1], center[0]])
        low = np.floor(corners.min(axis=1)).astype(np.int64)
        high = np.floor(corners.max(axis=1)).astype(np.int64)
        meets = (high[:, 0] >= 0) & (high[:, 1] >= 0) & (low[:, 0] < cols) & (low[:, 1] < rows)
        corners, low, high = corners[meets], low[meets], high[meets]
        low = np.maximum(low, 0)
        high = np.minimum(high, [cols - 1, rows - 1])
        span_u = high[:, 0] - low[:, 0] + 1
        count = span_u * (high[:, 1] - low[:, 1] + 1)
        # Work through the triangles in chunks of about _FOOTPRINT_CHUNK pixel pairs.
        ends = np.cumsum(count)
        first = 0
        while first < len(count):
            if count[first] > _FOOTPRINT_CHUNK:
                _mark_large_triangle(mask, corners[first], low[first], high[first])
                first += 1
                continue
            base = ends[first] - count[first]
            last = max(int(np.searchsorted(ends, base + _FOOTPRINT_CHUNK, side='right')), first + 1)
            sl = slice(first, last)
            tri = np.repeat(np.arange(first, last), count[sl])
            within = np.arange(int(count[sl].sum())) - np.repeat(
                np.cumsum(count[sl]) - count[sl], count[sl]
            )
            pix_u = low[tri, 0] + within % span_u[tri]
            pix_v = low[tri, 1] + within // span_u[tri]
            keep = _square_meets_triangle(corners[tri], pix_u, pix_v)
            mask[pix_v[keep], pix_u[keep]] = True
            first = last
        return mask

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
        # Nearest first.  Faces at the same depth, to within rounding, are ordered with the
        # one that faces the observer first, as for the coincident caps of a flat body.
        order = np.lexsort((~self._faces_observer[face], np.round(dist, 9), ray))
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
        state: The per-pixel integer state; the edge of the array repeats its edge pixels.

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


def _minimum_width(points: NDArrayFloatType) -> float:
    """Return the smallest width of the convex hull of the points over all directions.

    The width in a direction is the spread of the points projected on it.  The smallest is
    found on a hull edge, as the largest distance of any hull vertex from that edge's line,
    minimized over the edges (the rotating-calipers result).  Points that do not span an area
    have width 0.

    Parameters:
        points: An ``(n, 2)`` array of projected points, in pixels.

    Returns:
        The minimum width in pixels.
    """
    try:
        hull = ConvexHull(points)
    except QhullError:
        return 0.0
    # Each hull facet is an edge, with a unit outward normal and an offset: a point's distance
    # inside the edge's line is offset + normal . point, so the width across that edge is the
    # largest such distance.
    normals = hull.equations[:, :2]
    offsets = hull.equations[:, 2]
    hull_points = points[hull.vertices]
    distance = (
        hull_points[:, 0, np.newaxis] * normals[:, 0]
        + hull_points[:, 1, np.newaxis] * normals[:, 1]
        + offsets
    )
    widths = -distance.min(axis=0)
    return float(widths.min())


def lattice_size(smallest_width_px: float) -> int:
    """Return the rays per side on a refined pixel of a body with the given smallest width.

    A body at least :data:`RAYCAST_FINE_BELOW_PX` across takes :data:`RAYCAST_LATTICE`.  A
    smaller one takes
    ``ceil(RAYCAST_RAYS_ACROSS / d)`` rays per side, where ``d`` is that width, so that about
    :data:`RAYCAST_RAYS_ACROSS` rays cross it, never fewer than :data:`RAYCAST_LATTICE` and
    never more than :data:`RAYCAST_LATTICE_MAX`.  An even count is raised by one so that the
    lattice stays odd.  A width of zero takes the largest lattice.  The size depends only on
    the body's geometry, never on the canvas.

    Parameters:
        smallest_width_px: The body's smallest projected width over all directions, in pixels.

    Returns:
        The number of rays per side of the lattice.
    """
    if smallest_width_px >= RAYCAST_FINE_BELOW_PX:
        return RAYCAST_LATTICE
    if smallest_width_px <= RAYCAST_RAYS_ACROSS / RAYCAST_LATTICE_MAX:
        return RAYCAST_LATTICE_MAX
    count = max(RAYCAST_LATTICE, math.ceil(RAYCAST_RAYS_ACROSS / smallest_width_px))
    return min(count + 1 - count % 2, RAYCAST_LATTICE_MAX)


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

    One ray goes through each pixel center, and through the centers of a one-pixel ring just
    outside the image, so a pixel's value does not depend on the image size.  A pixel whose
    center ray disagrees with any of its eight neighbors on hitting the body, or on the lit
    side against the night side, lies on the limb or the terminator, and takes a regular
    lattice of rays instead.  Every other pixel takes its center ray's face, flat shaded,
    with a coverage of 1 or 0.
    A pixel whose center ray misses, but which meets the projected bounding box of some
    triangle, takes the lattice as well, so a body smaller than a pixel is not lost.
    The lattice is :data:`RAYCAST_LATTICE` rays per side for a body at least
    :data:`RAYCAST_FINE_BELOW_PX` across.  For a smaller body it is finer, with about
    :data:`RAYCAST_RAYS_ACROSS` rays across the body's smallest projected width over all
    directions, so that a body far smaller than a pixel still catches rays (see
    :func:`lattice_size`).  It is regular and fixed, and it depends only on the body's
    geometry, never on the canvas size.  A body whose projected area is zero covers zero area,
    so every ray misses it and its coverage is 0.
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
    # The center rays also cover a one-pixel ring outside the canvas, so that a pixel on the
    # canvas border is refined by what lies beyond it and its value does not depend on the
    # canvas size.
    bounds = (-center[1] - 1, cols + 1 - center[1], -center[0] - 1, rows + 1 - center[0])
    caster = _TriangleCaster(spec, semi_axes_px, illumination_angle, phase_angle, bounds)
    pix_u = np.tile(np.arange(-1, cols + 1), rows + 2)
    pix_v = np.repeat(np.arange(-1, rows + 1), cols + 2)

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

    padded_size = (rows + 2, cols + 2)
    inner = (slice(1, -1), slice(1, -1))
    every = np.arange((rows + 2) * (cols + 2))
    covered_p, intensity_p, angle_p = sample(every, 0.5, 0.5)
    # 0 off the body, 1 on its night side, 2 on its lit side.
    state_p = np.where(covered_p > 0, np.where(intensity_p > 0, 2, 1), 0).reshape(padded_size)
    covered, intensity, angle = (
        a.reshape(padded_size)[inner].ravel() for a in (covered_p, intensity_p, angle_p)
    )
    rays = np.ones(rows * cols)
    # A pixel whose center ray missed but whose square meets a triangle may hold a body that
    # is smaller than a pixel, so it takes the lattice too.
    boundary = _differs_from_neighbor(state_p)[inner] | (
        (state_p[inner] == 0) & caster.footprint(size, center)
    )
    edge = np.nonzero(boundary.ravel())[0]
    if len(edge):
        edge_padded = (edge // cols + 1) * (cols + 2) + edge % cols + 1
        per_side = lattice_size(caster.smallest_width_px)
        offsets = (np.arange(per_side) + 0.5) / per_side
        totals = [np.zeros(len(edge)) for _ in range(3)]
        for off_v in offsets:
            for off_u in offsets:
                for total, part in zip(totals, sample(edge_padded, off_v, off_u), strict=True):
                    total += part
        rays[edge] = per_side * per_side
        covered[edge], intensity[edge], angle[edge] = totals
    lit = None
    if with_lit:
        # Mean angle of incidence over the covered rays, as a sum so an empty pixel stays out.
        lit = ((covered > 0) & (angle < 0.5 * math.pi * covered)).reshape(size)
    return MeshBodyRender(
        intensity=np.asarray((intensity / rays).reshape(size), dtype=np.float64),
        coverage=(covered / rays).reshape(size),
        lit=lit,
    )
