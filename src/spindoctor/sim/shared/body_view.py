"""The pinhole view of a body that the simulator's perspective drawing shares.

A real camera is a pinhole.  A body away from the optical axis has the outline and
surface that its own line of sight gives.  The ellipsoid, haze, and mesh renderers draw an
off-axis body through one :class:`BodyView`.  The view holds the camera's focal length in
pixels and the body's offset from the optical axis.  A body's semi-axes are stated in
pixels at the body's own range.  The range cancels.  The camera stands ``focal`` pixels
from the body's center.

A scene's ``camera_projection`` chooses the view of every body and of the ring system.
``auto`` draws an object in perspective when the closed-form bound on how far the
perspective view moves it, times a safety factor, reaches half of a fine pixel of its
drawing (:func:`uses_perspective`).  Whether to draw in perspective is then a function of
the scene's values alone.  A baseline does not depend on the state of the machine that draws it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

from spindoctor.support.stable_math import stable_hypot
from spindoctor.support.types import NDArrayFloatType

if TYPE_CHECKING:
    from spindoctor.sim.shared.ellipsoid import EllipsoidGeometry

__all__ = [
    'PERSPECTIVE_SAFETY_FACTOR',
    'UNBOUNDED_EXTENTS_PX',
    'WHOLE_GRID_PX',
    'BodyView',
    'CameraProjection',
    'camera_inside_ellipsoid',
    'perspective_cutoff_px',
    'perspective_extents_of_ellipsoid_px',
    'perspective_gap_bound_px',
    'perspective_outline_px',
    'perspective_reach_of_ellipsoid_px',
    'perspective_reach_px',
    'sight_turn',
    'uses_perspective',
    'view_axes',
    'view_axis_depth',
    'view_limb_latitude_sine',
    'view_project',
    'view_sight',
    'view_sight_points',
]

# The azimuths at which the cone of sight about an ellipsoid is sampled.
_CONE_SAMPLES = 720
# The samples of each refinement round around a local extreme of the cone's image, and the
# number of rounds.
_REFINE_SAMPLES = 17
_REFINE_ROUNDS = 6
# The most local extremes of one quantity that are refined.
_REFINED_PEAKS = 4

#: A reach that no grid is larger than, for a body whose outline the camera does not bound.
WHOLE_GRID_PX = 1.0e9

#: The ``(v_min, v_max, u_min, u_max)`` offsets of a body whose image the camera does not bound,
#: a box that holds every grid.
UNBOUNDED_EXTENTS_PX = (-WHOLE_GRID_PX, WHOLE_GRID_PX, -WHOLE_GRID_PX, WHOLE_GRID_PX)

# Grid rows worked at a time.  A strip's temporaries stay small on a large grid.
_STRIP_ROWS = 128

# Hull edges measured at a time for the narrowest width, so the working arrays hold at most
# this many rows by the hull's vertex count.
_MINOR_AXIS_BATCH = 64

#: The camera projection a scene asks for: perspective, orthographic, or the choice by size.
CameraProjection = Literal['auto', 'perspective', 'orthographic']

#: How far the closed-form gap bound can fall short of the exact gap between the two views.
#: The exact gap measured over radii of 5 to 300 px, focal lengths of 1e3 to 1e5 px, and
#: angles off the axis of 0 to 25 degrees is at most 1.57 times the bound.
PERSPECTIVE_SAFETY_FACTOR = 1.6


@dataclass(frozen=True)
class BodyView:
    """The pinhole camera that sees a body.

    A body's semi-axes are stated in pixels at the body's own range.  Its camera stands
    ``focal`` pixels from the body's center whatever the range is.  Only the body's offset
    from the optical axis matters.  The body is seen along the line of sight to its
    center: the camera's image axes are carried onto the plane perpendicular to that line,
    as the ring view carries the line of nodes.

    Parameters:
        focal: The focal length in pixels.  It is also the camera's distance from the
            body's center in the body's pixels.
        axis_dv: The body center's v minus the optical axis's v, in pixels.
        axis_du: The body center's u minus the optical axis's u, in pixels.
    """

    focal: float
    axis_dv: float = 0.0
    axis_du: float = 0.0

    def __post_init__(self) -> None:
        """Refuse a focal length that is not positive and finite.

        Raises:
            ValueError: If ``focal`` is not a positive finite number.
        """
        if not (math.isfinite(self.focal) and self.focal > 0.0):
            raise ValueError(f'a perspective focal length is positive and finite, not {self.focal}')

    def scaled(self, factor: float) -> BodyView:
        """The same view on a grid ``factor`` times finer.

        Parameters:
            factor: How many of the new grid's pixels make one of the old grid's.

        Returns:
            The view with its focal length and offsets in the new grid's pixels.
        """
        return BodyView(self.focal * factor, self.axis_dv * factor, self.axis_du * factor)

    def unrolled(self, turn: float) -> BodyView:
        """The view of the same body before the camera rolled by ``turn``.

        The roll turned the body's offset from the optical axis about the boresight.  The
        unrolled body sits at the unturned offset.

        Parameters:
            turn: The roll, in radians.

        Returns:
            The view with its offset turned back by ``turn``.
        """
        cos_turn = math.cos(turn)
        sin_turn = math.sin(turn)
        return BodyView(
            self.focal,
            cos_turn * self.axis_dv + sin_turn * self.axis_du,
            -sin_turn * self.axis_dv + cos_turn * self.axis_du,
        )


def perspective_gap_bound_px(reach_px: float, *, offset_px: float, focal_px: float) -> float:
    """A closed-form bound on how far the perspective view moves a body from its orthographic one.

    The gap between the two views of a body of radius ``R`` at an angle ``theta`` from the
    optical axis is about ``R * (tan(theta)**2 + R / (2 * focal))``: the radial scale
    grows as ``1 / cos(theta)**2`` off the axis.  The nearer parts of the surface shift
    by ``R**2 / (2 * focal)``.

    Parameters:
        reach_px: The body's largest reach from its center, in pixels.
        offset_px: The body center's distance from the optical axis, in pixels.
        focal_px: The focal length, in pixels.

    Returns:
        The estimate of the gap, in pixels.
    """
    tan_sq = (offset_px / focal_px) ** 2
    return reach_px * (tan_sq + reach_px / (2.0 * focal_px))


def perspective_reach_px(bound_px: float, view: BodyView) -> float:
    """How far a body reaches from its center's image in the perspective view, at most.

    The body lies inside its bounding sphere of radius ``R``.  The camera stands ``focal``
    pixels from the body's center.  Every line of sight that touches the body lies
    within an angle ``asin(R / focal)`` of the line to the center.  The line to the center
    is ``theta`` off the optical axis, where ``tan(theta)`` is the center's offset over
    the focal length.  The farthest image of the body from the center's image is then
    ``focal * (tan(theta + alpha) - tan(theta))``.

    Parameters:
        bound_px: The radius of a sphere about the body's center that holds the whole body,
            its depth included, in pixels.
        view: The camera.

    Returns:
        A reach that holds the body's image, in pixels.  A body whose bounding sphere
        reaches the camera, or whose cone of sight reaches 90 degrees off the optical axis,
        is unbounded in the image.  The reach is then :data:`WHOLE_GRID_PX`.
    """
    ratio = bound_px / view.focal
    if ratio >= 1.0:
        return WHOLE_GRID_PX
    theta = math.atan2(math.hypot(view.axis_dv, view.axis_du), view.focal)
    top = theta + math.asin(ratio)
    if top >= 0.5 * math.pi:
        return WHOLE_GRID_PX
    return min(view.focal * (math.tan(top) - math.tan(theta)), WHOLE_GRID_PX)


def _ellipsoid_limb_image(
    geometry: EllipsoidGeometry, view: BodyView, *, cos_rz: float, sin_rz: float
) -> tuple[NDArrayFloatType, NDArrayFloatType] | None:
    """The image of an ellipsoid's limb, relative to its center's image, in the perspective view.

    In the ellipsoid's own axes, scaled by its semi-axes, the body is a unit ball and the
    camera stands at a distance ``d`` from its center.  The lines of sight that touch the
    ball form a cone of half angle ``asin(1 / d)`` about the line to the center.  The
    limb's image is that of the lines on the cone's surface, sampled all around.

    Parameters:
        geometry: The ellipsoid's shape and orientation, in pixels.
        view: The camera.
        cos_rz: Cosine of the in-plane rotation.
        sin_rz: Sine of the in-plane rotation.

    Returns:
        The ``(v, u)`` offsets from the center's image of the sampled points of the limb,
        or None for a camera inside the ellipsoid or a cone that reaches 90 degrees off the
        optical axis.  Either leaves the image unbounded.
    """
    e1, e2, toward = view_axes(view, cos_rz, sin_rz)
    semi = np.array([geometry.semi_a, geometry.semi_b, geometry.semi_c])
    cam_x, cam_y, cam_z = geometry.to_body(0.0, 0.0, view.focal)
    camera = np.array([cam_x, cam_y, cam_z]) / semi
    distance = float(np.linalg.norm(camera))
    if distance <= 1.0:
        return None
    center = -camera / distance
    half_angle = math.asin(1.0 / distance)
    helper = np.array([1.0, 0.0, 0.0]) if abs(center[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    first = np.cross(center, helper)
    first /= np.linalg.norm(first)
    second = np.cross(center, first)

    def sight_of(unit: NDArrayFloatType) -> NDArrayFloatType:
        """The camera-frame direction of each row of directions in the scaled ball."""
        body = unit * semi
        along_first, along_second, along_toward = geometry.to_view(
            body[:, 0], body[:, 1], body[:, 2]
        )
        out: NDArrayFloatType = (
            along_first[:, np.newaxis] * np.array(e1)
            + along_second[:, np.newaxis] * np.array(e2)
            + along_toward[:, np.newaxis] * np.array(toward)
        )
        return out

    # The depth of a sight line is linear in its direction, ``w . rim``.  Over the whole
    # cone its smallest value is ``w . center cos(a) - |w perpendicular| sin(a)``, which
    # finds a crossing of the image plane's horizon between two samples.
    depth_weights = sight_of(np.eye(3))[:, 2]
    along_axis = float(np.sum(depth_weights * center))
    across_axis = float(np.linalg.norm(depth_weights - along_axis * center))
    if along_axis * math.cos(half_angle) - across_axis * math.sin(half_angle) <= 0.0:
        return None

    def image_at(azimuth: NDArrayFloatType) -> tuple[NDArrayFloatType, NDArrayFloatType]:
        """The ``(v, u)`` offsets of the lines of sight at each azimuth around the cone."""
        rim = math.cos(half_angle) * center + math.sin(half_angle) * (
            np.cos(azimuth)[:, np.newaxis] * first + np.sin(azimuth)[:, np.newaxis] * second
        )
        sight = sight_of(rim)
        return (
            view.focal * sight[:, 1] / sight[:, 2] - view.axis_dv,
            view.focal * sight[:, 0] / sight[:, 2] - view.axis_du,
        )

    # Near the cone's smallest depth the image runs off quickly, and a peak can fall
    # between two samples.  Each local extreme of the sampled rim is refined by repeatedly
    # sampling the span between its neighbors more finely.
    azimuth = np.linspace(0.0, 2.0 * math.pi, _CONE_SAMPLES, endpoint=False)
    step = azimuth[1]
    image_v, image_u = image_at(azimuth)
    extra: list[NDArrayFloatType] = []
    for quantity in (image_u, image_v, stable_hypot(image_u, image_v)):
        for sign in (1.0, -1.0):
            signed = sign * quantity
            peaks = np.nonzero((signed >= np.roll(signed, 1)) & (signed >= np.roll(signed, -1)))[0]
            for peak in peaks[np.argsort(-signed[peaks])[:_REFINED_PEAKS]]:
                low = azimuth[peak] - step
                high = azimuth[peak] + step
                for _ in range(_REFINE_ROUNDS):
                    grid = np.linspace(low, high, _REFINE_SAMPLES)
                    refined_v, refined_u = image_at(grid)
                    if quantity is image_u:
                        values = refined_u
                    elif quantity is image_v:
                        values = refined_v
                    else:
                        values = stable_hypot(refined_u, refined_v)
                    best = int(np.argmax(sign * values))
                    extra.append(grid)
                    spacing = grid[1] - grid[0]
                    low = grid[best] - spacing
                    high = grid[best] + spacing
    refined_v, refined_u = image_at(np.concatenate([azimuth, *extra]))
    return refined_v, refined_u


def perspective_reach_of_ellipsoid_px(
    geometry: EllipsoidGeometry, view: BodyView, *, cos_rz: float, sin_rz: float
) -> float:
    """How far an ellipsoid's image reaches from its center's image in the perspective view.

    The bounding sphere of :func:`perspective_reach_px` reaches the camera for a flat body
    wider than the camera's distance, though the camera lies far outside the body itself.
    The reach is the farthest image, from the center's image, of the lines of sight that
    touch the body (see :func:`_ellipsoid_limb_image`), plus a margin of a pixel and a
    thousandth of the reach for the gaps between the samples.

    Parameters:
        geometry: The ellipsoid's shape and orientation, in pixels.
        view: The camera.
        cos_rz: Cosine of the in-plane rotation.
        sin_rz: Sine of the in-plane rotation.

    Returns:
        A reach that holds the body's image, in pixels.  A camera inside the ellipsoid, or a
        cone that reaches 90 degrees off the optical axis, leaves the image unbounded, and
        the reach is then :data:`WHOLE_GRID_PX`.
    """
    limb = _ellipsoid_limb_image(geometry, view, cos_rz=cos_rz, sin_rz=sin_rz)
    if limb is None:
        return WHOLE_GRID_PX
    reach = float(np.max(stable_hypot(limb[1], limb[0])))
    return min(reach * 1.001 + 1.0, WHOLE_GRID_PX)


def perspective_extents_of_ellipsoid_px(
    geometry: EllipsoidGeometry, view: BodyView, *, cos_rz: float, sin_rz: float
) -> tuple[float, float, float, float] | None:
    """The rows and columns an ellipsoid's silhouette spans in the perspective view.

    The silhouette is displaced off the center's image, more so the farther the body is
    off the optical axis.  The extents are therefore not symmetric about the center.

    Parameters:
        geometry: The ellipsoid's shape and orientation, in pixels.
        view: The camera.
        cos_rz: Cosine of the in-plane rotation.
        sin_rz: Sine of the in-plane rotation.

    Returns:
        ``(v_min, v_max, u_min, u_max)``, the extremes of the silhouette's offsets from the
        center's image, in pixels, or None when the image is unbounded.
    """
    limb = _ellipsoid_limb_image(geometry, view, cos_rz=cos_rz, sin_rz=sin_rz)
    if limb is None:
        return None
    image_v, image_u = limb
    return (
        float(np.min(image_v)),
        float(np.max(image_v)),
        float(np.min(image_u)),
        float(np.max(image_u)),
    )


def minor_semi_axis_px(image_v: NDArrayFloatType, image_u: NDArrayFloatType) -> float:
    """Half the narrowest width of a set of image points, over every direction.

    The narrowest width of a convex hull lies across one of its edges, so the width is
    found there exactly.  A body's outline can be much narrower than its bounding box,
    as a thin body at 45 degrees is.

    Parameters:
        image_v: The rows of the points, in pixels.
        image_u: The columns of the points, in pixels.

    Returns:
        Half the narrowest width of the points' hull, in pixels.  A single point or a
        line of points has zero.
    """
    points = np.unique(np.column_stack([image_u, image_v]), axis=0)
    if len(points) < 3:
        return 0.0

    def half_hull(ordered: NDArrayFloatType) -> list[NDArrayFloatType]:
        """The lower chain of the hull of points sorted by column then row."""
        chain: list[NDArrayFloatType] = []
        for point in ordered:
            while len(chain) >= 2:
                a, b = chain[-2], chain[-1]
                if (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0]) > 0.0:
                    break
                chain.pop()
            chain.append(point)
        return chain

    lower = half_hull(points)
    upper = half_hull(points[::-1])
    hull = np.array(lower[:-1] + upper[:-1])
    if len(hull) < 3:
        return 0.0
    edges = np.roll(hull, -1, axis=0) - hull
    lengths = stable_hypot(edges[:, 0], edges[:, 1])
    # The widths of the edges are found a batch of edges at a time, so the working arrays
    # stay a fixed size however many vertices the hull has.
    narrowest = math.inf
    for start in range(0, len(hull), _MINOR_AXIS_BATCH):
        batch = slice(start, start + _MINOR_AXIS_BATCH)
        offsets = hull[np.newaxis, :, :] - hull[batch, np.newaxis, :]
        distance = np.abs(
            edges[batch, 0, np.newaxis] * offsets[:, :, 1]
            - edges[batch, 1, np.newaxis] * offsets[:, :, 0]
        )
        widths = np.max(distance, axis=1) / np.maximum(lengths[batch], np.finfo(float).tiny)
        narrowest = min(narrowest, float(np.min(widths)))
    return 0.5 * narrowest


def perspective_minor_semi_axis_of_ellipsoid_px(
    geometry: EllipsoidGeometry, view: BodyView, *, cos_rz: float, sin_rz: float
) -> float:
    """Half the narrowest width of an ellipsoid's silhouette in the perspective view.

    Parameters:
        geometry: The ellipsoid's shape and orientation, in pixels.
        view: The camera.
        cos_rz: Cosine of the in-plane rotation.
        sin_rz: Sine of the in-plane rotation.

    Returns:
        The silhouette's half narrowest width in pixels, or :data:`WHOLE_GRID_PX` when the
        image is unbounded.
    """
    limb = _ellipsoid_limb_image(geometry, view, cos_rz=cos_rz, sin_rz=sin_rz)
    if limb is None:
        return WHOLE_GRID_PX
    return minor_semi_axis_px(limb[0], limb[1])


def perspective_outline_px(semi_axes_px: tuple[float, float, float], view: BodyView) -> float:
    """The radius of a circle about a body's center that holds its outline in the view.

    The view's camera stands ``focal`` pixels from the body's center.  Every line of sight
    that touches the body's bounding sphere, of the largest semi-axis ``R``, meets the
    plane through the center at most ``R / sqrt(1 - (R / focal)**2)`` from it.  The
    bounding sphere holds the body whatever its orientation.  The circle therefore holds
    the outline of an ellipsoid whose depth semi-axis is the longest.

    Parameters:
        semi_axes_px: The body's three semi-axes, in pixels.
        view: The camera.

    Returns:
        The radius, in pixels.  A camera that stands inside the bounding sphere sees no
        bounded outline, and the radius is then :data:`WHOLE_GRID_PX`.
    """
    longest = max(semi_axes_px)
    ratio = longest / view.focal
    if ratio >= 1.0:
        return WHOLE_GRID_PX
    return min(longest / math.sqrt(1.0 - ratio * ratio), WHOLE_GRID_PX)


def perspective_cutoff_px(supersampling: int) -> float:
    """The gap under which a perspective drawing cannot be told from an orthographic one.

    A body is drawn on a grid supersampled along each axis by ``supersampling``.  That
    grid places its limb to half of a fine pixel.

    Parameters:
        supersampling: The grid's pixels per pixel along each axis, from
            :func:`~spindoctor.sim.shared.ellipsoid.supersampling_scale`.

    Returns:
        Half of a fine pixel, in pixels of the grid the body's geometry is stated on.
    """
    return 0.5 / supersampling


def uses_perspective(
    mode: CameraProjection,
    *,
    reach_px: float,
    offset_px: float,
    focal_px: float,
    supersampling: int,
) -> bool:
    """Whether a body or a ring system is drawn in perspective.

    ``perspective`` and ``orthographic`` decide it outright.  ``auto`` draws in
    perspective when :data:`PERSPECTIVE_SAFETY_FACTOR` times the closed-form gap bound
    reaches :func:`perspective_cutoff_px`.  A drawing whose two views differ by less than
    a subpixel stays orthographic.

    Parameters:
        mode: The scene's camera projection.
        reach_px: The largest reach from the object's center, in pixels.
        offset_px: The object center's distance from the optical axis, in pixels.
        focal_px: The focal length, in pixels.
        supersampling: The drawing's supersampling along each axis.

    Returns:
        True for a perspective drawing.
    """
    if mode != 'auto':
        return mode == 'perspective'
    bound = perspective_gap_bound_px(reach_px, offset_px=offset_px, focal_px=focal_px)
    return PERSPECTIVE_SAFETY_FACTOR * bound >= perspective_cutoff_px(supersampling)


def sight_turn(axis_du: float, axis_dv: float, focal: float) -> NDArrayFloatType:
    """The shortest turn that carries the optical axis onto the line of sight to a body.

    The camera frame is ``(u, v, k)``, with ``k`` along the optical axis.  The line of
    sight to a body whose center is ``axis_du`` and ``axis_dv`` pixels off the axis is
    ``(axis_du, axis_dv, focal)``.  The same turn carries the body's on-axis frame onto its
    off-axis one.  It also carries the Sun's direction into the body's observer frame (see
    :func:`~spindoctor.sim.shared.lighting.body_light`).  The surface and its light
    therefore stay in one frame.

    Parameters:
        axis_du: The body center's offset from the optical axis along u, in pixels.
        axis_dv: The body center's offset along v, in pixels.
        focal: The focal length, in pixels.

    Returns:
        The 3 x 3 rotation matrix, the identity for a body on the optical axis.
    """
    norm = math.sqrt(axis_du**2 + axis_dv**2 + focal**2)
    sight = np.array([axis_du / norm, axis_dv / norm, focal / norm])
    # Rodrigues' formula for the turn about the cross product of the optical axis and the line
    # of sight, written out in plain multiplies and adds.  They do not depend on the CPU's BLAS
    # kernel.
    sx, sy = float(sight[0]), float(sight[1])
    gain = 1.0 / (1.0 + float(sight[2]))
    turn: NDArrayFloatType = np.array(
        [
            [1.0 - sx * sx * gain, -sx * sy * gain, sx],
            [-sx * sy * gain, 1.0 - sy * sy * gain, sy],
            [-sx, -sy, 1.0 - (sx * sx + sy * sy) * gain],
        ]
    )
    return turn


def view_axes(
    view: BodyView, cos_rz: float, sin_rz: float
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """The body's rotated frame in camera coordinates ``(u, v, k)``.

    The first and second axes are the in-plane rotation's image axes carried onto the
    plane perpendicular to the line of sight to the body's center by :func:`sight_turn`.
    The third points from the body to the camera.  The three are right-handed, as they
    are on the optical axis.

    Parameters:
        view: The camera.
        cos_rz: Cosine of the in-plane rotation.
        sin_rz: Sine of the in-plane rotation.

    Returns:
        The first, second, and third axes.
    """
    turn = sight_turn(view.axis_du, view.axis_dv, view.focal)
    first = -sin_rz * turn[:, 0] + cos_rz * turn[:, 1]
    second = cos_rz * turn[:, 0] + sin_rz * turn[:, 1]
    third = -turn[:, 2]
    return (
        (float(first[0]), float(first[1]), float(first[2])),
        (float(second[0]), float(second[1]), float(second[2])),
        (float(third[0]), float(third[1]), float(third[2])),
    )


def view_sight(
    v_axis: NDArrayFloatType,
    u_axis: NDArrayFloatType,
    *,
    view: BodyView,
    geometry: EllipsoidGeometry,
    cos_rz: float,
    sin_rz: float,
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]:
    """Where each pixel's line of sight meets the ellipsoid, as orthographic coordinates.

    Each pixel's line leaves the camera.  The camera stands ``view.focal`` pixels from the
    ellipsoid's center along the third axis of the rotated frame.  Where the line meets
    the ellipsoid, the nearer point has rotated-frame coordinates ``(first, second)``.
    The orthographic line through them, parallel to the third axis, meets the ellipsoid
    at the same point, because every point the camera sees faces the third axis.  The
    coordinates returned are those ``(first, second)``, with the squared normalized
    outline distance that they give.  :func:`surface_unit_coords`,
    :func:`surface_normals`, and the haze geometry then read the perspective surface
    through the functions that read an orthographic one.

    A line that misses the ellipsoid takes the coordinates of its closest approach,
    scaled onto the outline in azimuth and out to the normalized distance of the closest
    approach.  The squared distance is then exactly the closest approach's squared
    normalized distance.  That distance is 1 on the perspective limb.  The limb is
    therefore the perspective one.  The focal length going to infinity gives the
    orthographic coordinates.

    Parameters:
        v_axis: Each row's v relative to the body center, before rotation, in pixels.
        u_axis: Each column's u relative to the body center, before rotation.
        view: The camera.
        geometry: The ellipsoid's shape and orientation, in the axes' pixels.
        cos_rz: Cosine of the in-plane rotation.
        sin_rz: Sine of the in-plane rotation.

    Returns:
        ``(v_rot, u_rot, ellipse_dist_sq, limb_dist_sq)`` on the grid the axes span.  The
        first three are in the form that :func:`project_ellipsoid` returns them.  The
        squared distance of a line that hits the body is that of the surface point it
        meets.  It gives the surface's shading and stays under 1 at the perspective
        limb.  The limb distance is the squared normalized distance of the line's closest
        approach to the center, hit or miss.  It rises through 1 at the limb without a
        jump.  A relief that lifts or drops the limb reads it.
    """
    shape = (v_axis.shape[0], u_axis.shape[0])
    v_eff = np.empty(shape)
    u_eff = np.empty(shape)
    dist_sq = np.empty(shape)
    limb_sq = np.empty(shape)
    du_row = (view.axis_du + u_axis)[np.newaxis, :]
    for start in range(0, shape[0], _STRIP_ROWS):
        rows = slice(start, start + _STRIP_ROWS)
        dv_col = (view.axis_dv + v_axis[rows])[:, np.newaxis]
        v_eff[rows], u_eff[rows], dist_sq[rows], limb_sq[rows] = _sight_block(
            dv_col, du_row, view=view, geometry=geometry, cos_rz=cos_rz, sin_rz=sin_rz
        )
    return v_eff, u_eff, dist_sq, limb_sq


def view_limb_latitude_sine(
    v_axis: NDArrayFloatType,
    u_axis: NDArrayFloatType,
    *,
    view: BodyView,
    geometry: EllipsoidGeometry,
    cos_rz: float,
    sin_rz: float,
) -> NDArrayFloatType:
    """The sine of the latitude where each pixel's line of sight touches the perspective limb.

    In the ellipsoid's normalized coordinates the ellipsoid is the unit sphere.  The
    lines from the camera that touch it form a cone about the line to its center.  A pixel's
    line, hit or miss, lies at some azimuth about that axis.  The limb point at that azimuth
    is the point of the cone's tangent circle, ``c / D**2 + sqrt(1 - 1 / D**2) w``, where
    ``c`` is the camera's position, ``D`` its length, and ``w`` the unit vector at the
    azimuth, perpendicular to ``c``.  A line that touches the body there meets the same
    point.  The latitude is continuous across the limb.  The sine of the latitude on the
    unit sphere is the point's component along the pole.

    Parameters:
        v_axis: Each row's v relative to the body center, before rotation, in pixels.
        u_axis: Each column's u relative to the body center, before rotation.
        view: The camera.
        geometry: The ellipsoid's shape and orientation, in the axes' pixels.
        cos_rz: Cosine of the in-plane rotation.
        sin_rz: Sine of the in-plane rotation.

    Returns:
        The sine of the limb point's latitude on the grid the axes span, in [-1, 1].  A
        camera inside the ellipsoid lacks a limb, and its values are not meaningful.
    """
    e1, e2, toward = view_axes(view, cos_rz, sin_rz)
    semi = (geometry.semi_a, geometry.semi_b, geometry.semi_c)
    cam = geometry.to_body(0.0, 0.0, view.focal)
    cam_n = (cam[0] / semi[0], cam[1] / semi[1], cam[2] / semi[2])
    cam_sq = cam_n[0] ** 2 + cam_n[1] ** 2 + cam_n[2] ** 2
    du_f = (view.axis_du + u_axis)[np.newaxis, :] / view.focal
    dv_f = (view.axis_dv + v_axis)[:, np.newaxis] / view.focal
    d_first = e1[0] * du_f + e1[1] * dv_f + e1[2]
    d_second = e2[0] * du_f + e2[1] * dv_f + e2[2]
    d_toward = toward[0] * du_f + toward[1] * dv_f + toward[2]
    bx, by, bz = geometry.to_body(d_first, d_second, d_toward)
    dx = bx / semi[0]
    dy = by / semi[1]
    dz = bz / semi[2]
    along = (cam_n[0] * dx + cam_n[1] * dy + cam_n[2] * dz) / cam_sq
    perp_x = dx - along * cam_n[0]
    perp_y = dy - along * cam_n[1]
    perp_z = dz - along * cam_n[2]
    perp = np.sqrt(perp_x**2 + perp_y**2 + perp_z**2)
    radius = math.sqrt(max(0.0, 1.0 - 1.0 / cam_sq))
    x = cam_n[0] / cam_sq + radius * perp_x / np.maximum(perp, np.finfo(np.float64).tiny)
    return cast(NDArrayFloatType, np.clip(x, -1.0, 1.0))


def view_sight_points(
    v_px: NDArrayFloatType,
    u_px: NDArrayFloatType,
    *,
    view: BodyView,
    geometry: EllipsoidGeometry,
    cos_rz: float,
    sin_rz: float,
    scale: float | NDArrayFloatType = 1.0,
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]:
    """Where the lines of sight of some pixels meet a scaled copy of the ellipsoid.

    A scaled copy of the ellipsoid, seen from the camera, is the ellipsoid itself seen
    from a camera whose distance from the center is divided by the scale and whose lines
    of sight are the same.  The coordinates returned are the ellipsoid's own, so
    dividing a pixel's offset by the scale does not give them in perspective, where it
    does in the orthographic view.  Each is the orthographic coordinate of the point on
    the unscaled ellipsoid with the surface normal of the scaled one at the pixel, in the
    form :func:`view_sight` returns.

    Parameters:
        v_px: Each pixel's v relative to the body center, before rotation, in pixels.
        u_px: Each pixel's u relative to the body center, the same shape as ``v_px``.
        view: The camera.
        geometry: The ellipsoid's shape and orientation, in the pixels' units.
        cos_rz: Cosine of the in-plane rotation.
        sin_rz: Sine of the in-plane rotation.
        scale: The size of the scaled ellipsoid relative to the ellipsoid, one value or
            one per pixel.

    Returns:
        ``(v_rot, u_rot, ellipse_dist_sq)``, each of the shape of ``v_px``, in the form
        that :func:`view_sight` returns them.

    Raises:
        ValueError: The camera stands inside the scaled ellipsoid.
    """
    if camera_inside_ellipsoid(view, geometry, scale):
        raise ValueError(
            f'the camera stands inside a scaled copy of the ellipsoid: a focal length of '
            f'{view.focal:g} px does not exceed its radius toward the camera'
        )
    v_rot, u_rot, ellipse_dist_sq, _limb_dist_sq = _sight_block(
        view.axis_dv + v_px,
        view.axis_du + u_px,
        view=view,
        geometry=geometry,
        cos_rz=cos_rz,
        sin_rz=sin_rz,
        camera_scale=1.0 / np.asarray(scale, dtype=np.float64),
    )
    return v_rot, u_rot, ellipse_dist_sq


# The squared normalized distance given to a pixel whose line of sight points away from the body.
_BEHIND_CAMERA_MISS_SQ = 1.0e12


def camera_inside_ellipsoid(
    view: BodyView, geometry: EllipsoidGeometry, scale: float | NDArrayFloatType = 1.0
) -> bool:
    """Whether the camera stands inside a scaled copy of the ellipsoid or on its surface.

    A line of sight from a camera inside the ellipsoid leaves it through the far side, so
    the surface that the sight functions find on the camera's near side lies behind the
    ray.  The renderer refuses such a view.

    Parameters:
        view: The camera.
        geometry: The ellipsoid's shape and orientation, in the view's pixels.
        scale: The size of the copy relative to the ellipsoid, one value or one per pixel.

    Returns:
        True when the camera's distance from the center is at most the copy's radius
        toward the camera, for any of the scales.
    """
    cam_x, cam_y, cam_z = geometry.to_body(0.0, 0.0, view.focal)
    norm_sq = (
        (cam_x / geometry.semi_a) ** 2
        + (cam_y / geometry.semi_b) ** 2
        + (cam_z / geometry.semi_c) ** 2
    )
    return bool(np.any(norm_sq <= np.asarray(scale) ** 2))


def view_sight_directions(
    dv: NDArrayFloatType,
    du: NDArrayFloatType,
    *,
    view: BodyView,
    geometry: EllipsoidGeometry,
    cos_rz: float,
    sin_rz: float,
) -> tuple[tuple[float, float, float], tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]]:
    """The camera and its pixels' sight directions in the body's parameter space.

    The parameter space is the body's own axes divided by its semi-axes, where the
    ellipsoid is the unit sphere.  A pixel's line of sight stays a line there.  Its
    direction points from the camera into the scene and is not normalized.

    Parameters:
        dv: Each pixel's v minus the optical axis's v, in pixels.
        du: Each pixel's u minus the optical axis's u, in pixels, broadcastable with ``dv``.
        view: The camera.
        geometry: The ellipsoid's shape and orientation, in the pixels' units.
        cos_rz: Cosine of the in-plane rotation.
        sin_rz: Sine of the in-plane rotation.

    Returns:
        The camera's position and the pixels' direction components along the body's three
        axes, each of the broadcast shape of ``dv`` and ``du``.
    """
    e1, e2, toward = view_axes(view, cos_rz, sin_rz)
    semi = (geometry.semi_a, geometry.semi_b, geometry.semi_c)
    cam_x, cam_y, cam_z = geometry.to_body(0.0, 0.0, view.focal)
    du_f = du / view.focal
    dv_f = dv / view.focal
    d_first = e1[0] * du_f + e1[1] * dv_f + e1[2]
    d_second = e2[0] * du_f + e2[1] * dv_f + e2[2]
    d_toward = toward[0] * du_f + toward[1] * dv_f + toward[2]
    bx, by, bz = geometry.to_body(d_first, d_second, d_toward)
    return (
        (cam_x / semi[0], cam_y / semi[1], cam_z / semi[2]),
        (bx / semi[0], by / semi[1], bz / semi[2]),
    )


def _sight_block(
    dv: NDArrayFloatType,
    du: NDArrayFloatType,
    *,
    view: BodyView,
    geometry: EllipsoidGeometry,
    cos_rz: float,
    sin_rz: float,
    camera_scale: float | NDArrayFloatType = 1.0,
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]:
    """The sight of a block of pixels, whose offsets from the optical axis broadcast.

    Parameters:
        dv: Each pixel's v minus the optical axis's v, in pixels.
        du: Each pixel's u minus the optical axis's u, in pixels.
        view: The camera.
        geometry: The ellipsoid's shape and orientation.
        cos_rz: Cosine of the in-plane rotation.
        sin_rz: Sine of the in-plane rotation.
        camera_scale: A factor on the camera's distance from the ellipsoid's center,
            which leaves the lines of sight alone.

    Returns:
        ``(v_rot, u_rot, ellipse_dist_sq, limb_dist_sq)`` of the block, as :func:`view_sight`
        returns them.
    """
    semi = (geometry.semi_a, geometry.semi_b, geometry.semi_c)
    semi_a_outline = (
        geometry.semi_a
        if geometry.sin_lat == 0.0
        else float(
            stable_hypot(geometry.semi_a * geometry.cos_lat, geometry.semi_c * geometry.sin_lat)
        )
    )
    (cam_x, cam_y, cam_z), (dx, dy, dz) = view_sight_directions(
        dv, du, view=view, geometry=geometry, cos_rz=cos_rz, sin_rz=sin_rz
    )
    # The camera's position, in the body frame and divided by the semi-axes.
    on_x = cam_x * camera_scale
    on_y = cam_y * camera_scale
    on_z = cam_z * camera_scale
    along_sq = dx * dx + dy * dy + dz * dz
    cross_x = -on_z * dy
    cross_y = on_z * dx - on_x * dz
    cross_z = on_x * dy
    miss_sq = (cross_x**2 + cross_y**2 + cross_z**2) / along_sq
    closest_x = (dy * cross_z - dz * cross_y) / along_sq
    closest_y = (dz * cross_x - dx * cross_z) / along_sq
    closest_z = (dx * cross_y - dy * cross_x) / along_sq
    back = np.sqrt(np.maximum(0.0, 1.0 - miss_sq) / along_sq)
    norm = np.sqrt(np.maximum(1.0, miss_sq))
    point_x = (closest_x - back * dx) / norm * semi[0]
    point_y = (closest_y - back * dy) / norm * semi[1]
    point_z = (closest_z - back * dz) / norm * semi[2]
    first, second, _toward = geometry.to_view(point_x, point_y, point_z)
    outline_sq = (first / semi_a_outline) ** 2 + (second / geometry.semi_b) ** 2
    # A line of sight is a ray from the camera.  Its line meets the body behind the camera
    # when the ray points away from the body's center and the camera is outside the body.
    # Those pixels are far outside the body, since the camera does not see it there.
    behind = ((on_x * dx + on_y * dy + on_z * dz) >= 0.0) & (on_x**2 + on_y**2 + on_z**2 > 1.0)
    # A ray that only touches the body is on its limb, not on its surface.
    hit = (miss_sq < 1.0) & ~behind
    # A miss moves out along the outline to its closest approach's normalized distance.
    out = np.where(hit, 1.0, np.sqrt(miss_sq / np.maximum(outline_sq, np.finfo(np.float64).tiny)))
    limb_sq = np.where(behind, _BEHIND_CAMERA_MISS_SQ, miss_sq)
    return (
        first * out,
        second * out,
        np.where(hit, outline_sq, limb_sq),
        limb_sq,
    )


def view_project(
    view: BodyView,
    first: NDArrayFloatType,
    second: NDArrayFloatType,
    toward: NDArrayFloatType,
    *,
    cos_rz: float = 1.0,
    sin_rz: float = 0.0,
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Project points of the body's frame to pixel offsets from the body's center.

    The frame is the one :func:`view_sight` uses, with the in-plane rotation given: the first
    axis lies along ``v`` and the second along ``u`` where the body's center is on the
    optical axis.  The third points toward the camera.

    Parameters:
        view: The camera.
        first: The points' coordinates along the first axis, in pixels.
        second: The coordinates along the second axis.
        toward: The coordinates toward the camera.
        cos_rz: Cosine of the in-plane rotation of the frame (see :func:`view_axes`).
        sin_rz: Sine of the in-plane rotation.

    Returns:
        ``(dv, du)``: where each point lands, relative to the body's center in the image.
    """
    e1, e2, third = view_axes(view, cos_rz, sin_rz)
    cam_u = -third[0] * view.focal + first * e1[0] + second * e2[0] + toward * third[0]
    cam_v = -third[1] * view.focal + first * e1[1] + second * e2[1] + toward * third[1]
    cam_k = -third[2] * view.focal + first * e1[2] + second * e2[2] + toward * third[2]
    return (
        view.focal * cam_v / cam_k - view.axis_dv,
        view.focal * cam_u / cam_k - view.axis_du,
    )


def view_axis_depth(
    view: BodyView,
    first: NDArrayFloatType,
    second: NDArrayFloatType,
    toward: NDArrayFloatType,
    *,
    cos_rz: float = 1.0,
    sin_rz: float = 0.0,
) -> NDArrayFloatType:
    """The distance of points of the body's frame from the camera, along the optical axis.

    A pinhole camera's perspective-correct interpolation across a triangle weights each
    vertex by the reciprocal of this distance.

    Parameters:
        view: The camera.
        first: The points' coordinates along the first axis, in pixels.
        second: The coordinates along the second axis.
        toward: The coordinates toward the camera.
        cos_rz: Cosine of the in-plane rotation of the frame (see :func:`view_axes`).
        sin_rz: Sine of the in-plane rotation.

    Returns:
        Each point's coordinate along the camera's optical axis, in pixels.
    """
    e1, e2, third = view_axes(view, cos_rz, sin_rz)
    return cast(
        NDArrayFloatType,
        -third[2] * view.focal + first * e1[2] + second * e2[2] + toward * third[2],
    )
