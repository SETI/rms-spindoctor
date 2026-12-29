"""The ellipsoid renderer's relief shading: relief normals and cast shadows on a grid.

The ellipsoid renderer (:mod:`spindoctor.sim.render.bodies.ellipsoid`) shades a body
with limb relief from the relief surface's own normals, read where each pixel's line
of sight first meets the surface, and darkens the pixels the terrain shadows.  This
module computes both, on one grid (:func:`relief_shading`, :func:`relief_normals`) or
on the detector grid with the tilt interpolated onto the working grid
(:func:`add_detector_relief`), and decides which of the two a body gets
(:func:`relief_resolved_on_detector_grid`).

The relief surface's synthesis, its sampling, and the cast-shadow march live in
:mod:`spindoctor.sim.render.bodies.relief`, and the search along a line of sight in
:mod:`spindoctor.sim.render.bodies.relief_sight`.
"""

import math
from dataclasses import dataclass

import numpy as np

from spindoctor.sim.render.bodies.ellipsoid_grid import (
    cubic_upsample,
    day_night_edge_cells,
    expand_to_working_grid,
    limb_band,
    neighboring_cells,
    relief_view,
    stretched_sight_cells,
)
from spindoctor.sim.render.bodies.photometry import incidence_cosines
from spindoctor.sim.render.bodies.relief import ReliefField, cast_shadows, turned_from_sun
from spindoctor.sim.render.bodies.relief_sight import (
    SightRays,
    pinhole_sight_rays,
    points_on_sight_lines,
    settle_on_surface,
    visible_surface_directions,
)
from spindoctor.sim.shared.body_view import view_sight_directions
from spindoctor.sim.shared.ellipsoid import EllipsoidProjection, ellipsoid_image_normals
from spindoctor.sim.shared.lighting import illumination_vector
from spindoctor.support.stable_math import stable_matmul3
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'ReliefShading',
    'add_detector_relief',
    'relief_normals',
    'relief_resolved_on_detector_grid',
    'relief_shading',
]

# The cast-shadow band: points with |tan(sun elevation)| below the field's
# slope bound (over 1 + h_min) are marched.  The bound is the grid's own
# finite-difference maximum, so this factor covers the bilinear field
# between grid nodes.
_SLOPE_BAND_MARGIN = 1.5
# The march samples the terrain at its own resolution: this many samples
# per relief-field grid cell, whatever the body's size in pixels.  A step
# tied to the shading pixel would skip ridge tips on a small body with fine
# relief and leave their shadows lit.
_MARCH_SAMPLES_PER_CELL = 8.0
# Half-width, in detector pixels beyond the relief outline's reach, of the band at
# the limb where a supersampled body's relief normals and shadows are computed on
# the working grid instead of interpolated from the detector grid.
_LIMB_BAND_PX = 3.0
# The shortest relief correlation length, in detector pixels, whose tilt is
# interpolated from the detector grid.  Finer relief is shaded wholly on the
# working grid, which the cubic spline cannot match there and which costs less,
# since the exactly shaded bands cover most of such a disc anyway (#1068).
_MIN_INTERPOLATED_CORR_PX = 5.0
# The least toward-observer component a relief normal keeps.  The surface a line of
# sight meets faces the observer, so a normal the field's differences lean away is
# laid this far in front of the sky plane: far enough that the sun lights it at phase
# 0, as it lights all the terrain the camera sees, and near enough that under any
# other light its incidence cosine moves by at most a millionth.
_MIN_NORMAL_Z = 1e-6


@dataclass(frozen=True)
class ReliefShading:
    """The relief surface's shading at a set of pixels of one grid.

    Parameters:
        near: The grid mask of the pixels shaded.
        normal_v: The relief normal's v component at those pixels, in row-major order.
        normal_u: The normal's u component at the same pixels.
        normal_z: The normal's toward-observer component, above 0.
        seen: ``(N, 3)`` parameter-space directions of the surface points the pixels
            see.
        shadowed: The grid mask of the pixels the sun does not light: those whose
            normal faces away from it, those on terrain that turns away from it, and
            those in a cast shadow.
    """

    near: NDArrayBoolType
    normal_v: NDArrayFloatType
    normal_u: NDArrayFloatType
    normal_z: NDArrayFloatType
    seen: NDArrayFloatType
    shadowed: NDArrayBoolType


def relief_resolved_on_detector_grid(
    field: ReliefField, detector_grid: EllipsoidProjection
) -> bool:
    """Whether the detector grid resolves the relief well enough to interpolate its tilt.

    Parameters:
        field: The relief realization.
        detector_grid: The body's projection onto the detector grid.

    Returns:
        True when the relief's correlation length, in radians times the body's
        smaller projected semi-axis, spans at least :data:`_MIN_INTERPOLATED_CORR_PX`
        detector pixels.
    """
    corr_px = math.radians(field.corr_deg) * min(detector_grid.semi_a_outline, detector_grid.semi_b)
    return corr_px >= _MIN_INTERPOLATED_CORR_PX


def relief_normals(
    grid: EllipsoidProjection,
    field: ReliefField,
    normals: tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType],
    *,
    illumination_angle: float,
    phase_angle: float,
    inside: NDArrayBoolType | None = None,
) -> ReliefShading:
    """Replace the smooth normals with the relief surface's, and cast its shadows.

    Parameters:
        grid: The geometry to evaluate on.
        field: The relief realization.
        normals: The smooth normals on ``grid``; the arrays are updated in place
            where the relief reaches.
        illumination_angle: In-plane light direction, radians (0 = top).
        phase_angle: Phase angle in radians.
        inside: The grid's pixels inside the body's silhouette, when nothing but
            the shading there is wanted.  The relief is then computed at those
            pixels alone.  None computes it at every pixel the relief reaches.

    Returns:
        The relief's shading at the pixels it reaches, which include every pixel
        inside its outline (inside ``inside``, when given).
    """
    normal_v, normal_u, normal_z = normals
    # Relief reaches only pixels inside its outline, plus the pixel an
    # interpolation reads beyond it; farther out the smooth limb normals carry
    # the continuity and the silhouette masks them.
    reach = 1.0 + max(field.h_max, 0.0) + 2.0 / max(min(grid.semi_a_outline, grid.semi_b), 1.0)
    near = grid.ellipse_dist_sq < reach * reach
    if inside is not None:
        near &= inside
    shading = relief_shading(
        grid, field, near, illumination_angle=illumination_angle, phase_angle=phase_angle
    )
    normal_v[near] = shading.normal_v
    normal_u[near] = shading.normal_u
    normal_z[near] = shading.normal_z
    return shading


def add_detector_relief(
    work_grid: EllipsoidProjection,
    detector_grid: EllipsoidProjection,
    field: ReliefField,
    normals: tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType],
    *,
    up_factor: int,
    illumination_angle: float,
    phase_angle: float,
    inside: NDArrayBoolType,
) -> NDArrayBoolType:
    """Tilt the working grid's smooth normals by the relief, and cast its shadows.

    The relief's normals are computed on the detector grid, and the tilt they give
    the smooth normals is interpolated onto the working grid.  The relief's normals
    and shadows are computed on the working grid instead within
    :data:`_LIMB_BAND_PX` detector pixels of the limb, along the relief's own
    day-night edge, in every cell its cast shadows reach, and in the cells
    :func:`~spindoctor.sim.render.bodies.ellipsoid_grid.stretched_sight_cells` marks,
    with their neighbors.  Of those, only the pixels inside the silhouette are
    computed on the working grid.

    Parameters:
        work_grid: The working-grid geometry, cropped to the body.
        detector_grid: The detector-grid geometry, cropped to the same rectangle.
        field: The relief realization.
        normals: The smooth normals on the working grid, updated in place.
        up_factor: Pixels of the working grid per detector pixel.
        illumination_angle: In-plane light direction, radians (0 = top).
        phase_angle: Phase angle in radians.
        inside: The working grid's pixels inside the body's silhouette.

    Returns:
        The relief's cast-shadow mask on the working grid.
    """
    normal_v, normal_u, normal_z = normals
    base_v, base_u, base_z = ellipsoid_image_normals(detector_grid)
    relief_v, relief_u, relief_z = base_v.copy(), base_u.copy(), base_z.copy()
    detector = relief_normals(
        detector_grid,
        field,
        (relief_v, relief_u, relief_z),
        illumination_angle=illumination_angle,
        phase_angle=phase_angle,
    )
    smooth = np.stack(detector_grid.surface_unit_coords(), axis=-1)
    seen = smooth.copy()
    seen[detector.near] = detector.seen
    # The tilt is interpolated with a cubic spline: on relief whose correlation
    # length spans 13 detector pixels a bilinear tilt put the light 0.012 px
    # from shading on the working grid, and the spline 0.0007 px (#931).  It is
    # added without renormalizing: interpolation shortens the tilt but not the
    # normal's second-order shrink toward the smooth normal, so a renormalized
    # sum would brighten rough terrain.  As it is, on the day side a Lambert
    # surface's brightness is the smooth brightness plus the interpolated
    # difference between the relief and smooth brightness.
    # The three tilts are upsampled in turn into one working-grid array.
    tilt = cubic_upsample(relief_v - base_v, up_factor)
    normal_v += tilt
    normal_u += cubic_upsample(relief_u - base_u, up_factor, out=tilt)
    normal_z += cubic_upsample(relief_z - base_z, up_factor, out=tilt)
    relief_cos_i = incidence_cosines(
        relief_v,
        relief_u,
        relief_z,
        illumination_angle=illumination_angle,
        phase_angle=phase_angle,
    )
    # A cast shadow has a sharp edge, which interpolation would blur, so every
    # cell a cast shadow darkens is shaded on the working grid.  Only a pixel
    # facing the sun is darkened by a cast shadow; one facing away is night by
    # its own normal.
    band = limb_band(work_grid, field, width_px=_LIMB_BAND_PX * up_factor)
    band |= expand_to_working_grid(day_night_edge_cells(relief_cos_i > 0.0), up_factor)
    band |= expand_to_working_grid(
        neighboring_cells(detector.shadowed & (relief_cos_i > 0.0)), up_factor
    )
    # Where a ridge hides the terrain behind it, the point a pixel sees jumps from
    # the ridge to the terrain beyond, and the tilt jumps with it; where a slope
    # turns nearly edge-on, it changes faster than one detector cell can follow.
    # Interpolation would blur both, so those cells are shaded on the working grid.
    band |= expand_to_working_grid(
        neighboring_cells(stretched_sight_cells(seen, smooth)), up_factor
    )
    band &= inside
    shading = relief_shading(
        work_grid,
        field,
        band,
        illumination_angle=illumination_angle,
        phase_angle=phase_angle,
    )
    normal_v[band] = shading.normal_v
    normal_u[band] = shading.normal_u
    normal_z[band] = shading.normal_z
    return shading.shadowed


def relief_shading(
    grid: EllipsoidProjection,
    field: ReliefField,
    near: NDArrayBoolType,
    *,
    illumination_angle: float,
    phase_angle: float,
) -> ReliefShading:
    """The relief surface's image-frame normals and cast shadows at the ``near`` pixels.

    Each shading pixel reads the terrain where its line of sight first meets the
    relief surface, at the direction ``p`` that
    :func:`~spindoctor.sim.render.bodies.relief_sight.visible_surface_directions` finds
    in the body's parameter space (the smooth body is the unit sphere the shared
    projection's surface coordinates lie on).  The relief surface ``(1 + h) p`` has the
    parameter-space normal ``p - grad h / (1 + h)``, carried to the body frame by the
    ellipsoid's inverse semi-axes, tipped by the sub-observer latitude, and rotated
    into the image like the smooth normals.  The sun direction goes to parameter space
    by the same affine map, where
    :func:`~spindoctor.sim.render.bodies.relief.cast_shadows` marches the pixels whose
    normal faces the sun and whose sun elevation lies within the field's slope band,
    from the point where each pixel's line of sight crosses the surface, so only
    terrain between that point and the sun can shadow it.  The normal is smoothed over
    half a field cell, so the same pixels are also shadowed where
    :func:`~spindoctor.sim.render.bodies.relief.turned_from_sun` finds the terrain
    right at that point turned away from the sun.  A pixel below the band, or one
    whose normal faces away from the sun, is always shadowed; the second is night by
    its own normal anyway, and marking it keeps craters, which tilt the normals
    afterward, from lighting it.  A normal that leans away from the observer is laid
    just in front of the sky plane, so every returned ``normal_z`` is above 0.

    Parameters:
        grid: The shading-resolution geometry.
        field: The relief realization.
        near: The shading pixels the relief can reach.
        illumination_angle: In-plane light direction, radians (0 = top).
        phase_angle: Phase angle in radians.

    Returns:
        The normals and the points seen at the ``near`` pixels, and the cast-shadow
        mask on ``grid``.
    """
    semi = np.array([grid.semi_a, grid.semi_b, grid.semi_c], dtype=np.float64)
    cos_rz = grid.cos_rz
    sin_rz = grid.sin_rz
    geometry = grid.geometry
    e2 = grid.ellipse_dist_sq[near]
    view = relief_view(grid)
    rays: SightRays | None = None
    if grid.view is None:
        sight_x = grid.v_rot[near] / grid.semi_a_outline
        sight_y = grid.u_rot[near] / grid.semi_b
    else:
        # A pinhole camera's lines of sight diverge, and each pixel has a line of its own.
        camera, (dir_x, dir_y, dir_z) = view_sight_directions(
            grid.v_coords[near] + grid.view.axis_dv,
            grid.u_coords[near] + grid.view.axis_du,
            view=grid.view,
            geometry=geometry,
            cos_rz=cos_rz,
            sin_rz=sin_rz,
        )
        sight_x, sight_y, rays = pinhole_sight_rays(
            camera, -np.stack([dir_x, dir_y, dir_z], axis=-1)
        )
    p = visible_surface_directions(sight_x, sight_y, field, view=view, rays=rays)
    h = field.sample_points(p)
    normal_param = p - field.surface_gradient(p) / (1.0 + h)[..., np.newaxis]
    normal_body = normal_param / semi
    normal_view = np.stack(
        geometry.to_view(normal_body[..., 0], normal_body[..., 1], normal_body[..., 2]),
        axis=-1,
    )
    # The surface a line of sight meets first faces the observer, but a normal taken
    # by the field's half-cell differences can lean slightly away where the line of
    # sight grazes the terrain, and one read where the line of sight misses the
    # surface can lean away by any amount.  Such a normal is laid just in front of the
    # sky plane, where the smooth body's normals lie at its limb: it faces the observer
    # as the surface it belongs to does, so at phase 0 the sun lights it.
    normal_view /= np.maximum(np.linalg.norm(normal_view, axis=-1, keepdims=True), 1e-300)
    normal_view[..., 2] = np.maximum(normal_view[..., 2], _MIN_NORMAL_Z)
    normal_view /= np.linalg.norm(normal_view, axis=-1, keepdims=True)
    normal_v = normal_view[..., 0] * cos_rz + normal_view[..., 1] * sin_rz
    normal_u = -normal_view[..., 0] * sin_rz + normal_view[..., 1] * cos_rz
    normal_z = normal_view[..., 2]

    # The sun in the body frame (the inverse of the normals' in-plane
    # rotation), then in parameter space, where directions scale by 1 / semi.
    illum_v, illum_u, illum_z = illumination_vector(
        illumination_angle=illumination_angle, phase_angle=phase_angle
    )
    sun_body = np.array(
        geometry.to_body(
            illum_v * cos_rz - illum_u * sin_rz,
            illum_v * sin_rz + illum_u * cos_rz,
            illum_z,
        )
    )
    sun = sun_body / semi
    sun /= float(np.linalg.norm(sun))

    on_body = e2 < (1.0 + max(field.h_max, 0.0)) ** 2
    cos_beta = stable_matmul3(p.reshape(-1, 3), sun).reshape(p.shape[:-1])
    tan_elevation = cos_beta / np.sqrt(np.maximum(1.0 - cos_beta**2, 1e-24))
    band = _SLOPE_BAND_MARGIN * field.slope_max / (1.0 + field.h_min)
    # A pixel whose normal faces away from the sun is night by its own normal.  It is
    # marked shadowed all the same, so that craters, which tilt the normals after the
    # relief has, cannot turn it toward the sun.  Only the pixels facing the sun are
    # marched.
    facing = normal_v * illum_v + normal_u * illum_u + normal_z * illum_z > 0.0
    shadowed_near = on_body & ((tan_elevation <= -band) | ~facing)
    marched = on_body & facing & (np.abs(tan_elevation) < band)
    if marched.any():
        # The march starts on the pixel's own line of sight, where it crosses the
        # surface, so only terrain between that point and the sun can shadow it.  At
        # phase 0 the sun ray retraces the line of sight, which meets no terrain
        # before it.  The normal is smoothed over half a cell, so the terrain right
        # at the point can still turn away from the sun; that is night too.
        seen_points = settle_on_surface(
            points_on_sight_lines(
                sight_x[marched],
                sight_y[marched],
                p[marched] * (1.0 + h[marched])[:, np.newaxis],
                view=view,
                rays=None if rays is None else rays.take(marched),
            ),
            field,
            view=view,
            rays=None if rays is None else rays.take(marched),
        )
        cell = 2.0 * np.pi / field.grid.shape[0]
        toward = np.array([view[0], 0.0, view[1]]) if rays is None else rays.take(marched).toward
        shadowed_near[marched] = cast_shadows(
            seen_points, sun, field, step=cell / _MARCH_SAMPLES_PER_CELL
        ) | turned_from_sun(seen_points, sun, toward, field)
    shadowed = np.zeros(grid.ellipse_dist_sq.shape, dtype=np.bool_)
    shadowed[near] = shadowed_near
    return ReliefShading(
        near=near,
        normal_v=normal_v,
        normal_u=normal_u,
        normal_z=normal_z,
        seen=p,
        shadowed=shadowed,
    )
