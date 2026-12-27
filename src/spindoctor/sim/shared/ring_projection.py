"""The ring-plane projection the simulator's two sides share.

The image-side ring-system renderer and the navigator-side predicted-ring model map
pixels to the ring plane, and the ring plane to pixels, through the functions here, so a
predicted edge lands where the renderer draws it by construction.  A
:class:`RingProjection` carries the view: the opening angle, the node angle, and, for a
perspective view, the camera's distance and where the ring center sits relative to the
optical axis.

The ring-plane frame, shared by both projections:

- ``x`` runs along the line of nodes, the line where the ring plane crosses the plane
  perpendicular to the line of sight to the ring center, toward the ascending node.
  ``y`` lies in the ring plane, perpendicular to ``x``, and ``z`` is the plane's north
  normal.  ``lam`` is ring-plane longitude measured from ``+x`` toward ``+y``,
  counterclockwise viewed from the north.  Every orbital angle lives in this frame.
- ``opening_deg_obs`` is the observer's opening angle B in (-90, 90], positive north,
  measured at the ring center.  The observer lies toward ``-y`` and ``+z``: seen from
  the ring center it is at ``(0, -cos(B), sin(B))``, so for ``B > 0`` the near arm is
  the ``y < 0`` half.  In the orthographic projection the ansae, at ``lam = 0`` and
  180 degrees, are at the ring center's distance; in perspective they are farther.
- ``node_deg`` is the image position angle of the line of nodes at the ring center,
  measured counterclockwise from ``+u`` toward ``-v``.  It enters only the mapping
  between the ring-plane frame and the image, never the orbit model, and a camera roll
  adds to it.

The orthographic projection draws every line of sight parallel, as from a camera
infinitely far away.  Its equations are written out in :func:`ring_sky_from_plane`; at
``|B| = 90`` it maps rings to sky-plane circles (the flat-ring regression identity).

The perspective projection is a pinhole camera.  Its optical axis passes through the
frame center, and a pixel at ``(dv, du)`` from that axis looks along
``k + (du * i + dv * j) / f``, with ``i``, ``j``, and ``k`` the camera's ``u``, ``v``,
and viewing axes and ``f`` the focal length in pixels.  The camera's distance from the
ring center, in ring-plane pixels, equals ``f``: the scene's ``km_per_pixel`` is the
size of one pixel at the ring center's range, so ``range_km / km_per_pixel`` is both.
The line of sight to the ring center passes through the ring center's pixel.  The line
of nodes is the ring-plane direction, perpendicular to that line of sight, whose image
at the ring center runs along ``node_deg``.  A pixel maps to the ring plane where its
line of sight crosses the plane.  Concentric circles then project as ellipses that are
not concentric, the near side of the ring larger than the far side, and the pixel scale
changes across the frame.  As the distance grows with the ring center on the optical
axis, the perspective projection approaches the orthographic one.

Lengths are unit-agnostic: every function works in whatever radial unit its caller
uses, consistently, and :meth:`RingProjection.scaled` moves a view onto a finer grid.
The scene's lengths are ring-plane pixels, a length in km being divided by the system's
``km_per_pixel``.  Angles are degrees, except the radian longitudes ``lam``.

Everything a view holds is idealized: SPICE gives a real pipeline the opening angle,
the node, the range, and the camera's pointing, so both sides may build the same view.
"""

from __future__ import annotations

import math
from dataclasses import KW_ONLY, dataclass, replace
from typing import Any, cast

import numpy as np

from spindoctor.sim.shared.body_view import sight_turn
from spindoctor.sim.shared.inplace import result_array
from spindoctor.support.stable_math import stable_hypot
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'RingProjection',
    'ring_camera_axes',
    'ring_los_depth',
    'ring_plane_from_sky',
    'ring_planet_rotation_z_deg',
    'ring_radial_scale',
    'ring_sight_rays',
    'ring_sky_from_plane',
    'ring_view_axes',
    'ring_view_cosine',
]


@dataclass(frozen=True)
class RingProjection:
    """The view of a ring plane that a projection maps through.

    Parameters:
        opening_deg_obs: The observer's ring opening angle B in degrees, in (-90, 90].
        node_deg: The image position angle of the line of nodes at the ring center, in
            degrees, counterclockwise from ``+u`` toward ``-v``.
        distance: The camera's distance from the ring center, in the caller's
            ring-plane units, which is also the focal length in pixels; None for the
            orthographic projection.
        axis_dv: The ring center's v minus the optical axis's v, in pixels.  The
            orthographic projection does not read it.
        axis_du: The ring center's u minus the optical axis's u, in pixels.
    """

    opening_deg_obs: float
    node_deg: float
    _: KW_ONLY
    distance: float | None = None
    axis_dv: float = 0.0
    axis_du: float = 0.0

    def __post_init__(self) -> None:
        """Refuse a perspective view at a distance that is not positive and finite.

        Raises:
            ValueError: If ``distance`` is given and is not a positive finite number.
        """
        if self.distance is not None and not (math.isfinite(self.distance) and self.distance > 0.0):
            raise ValueError(f'a perspective distance is positive and finite, not {self.distance}')

    @property
    def perspective(self) -> bool:
        """Whether the view is a perspective one."""
        return self.distance is not None

    def scaled(self, factor: float) -> RingProjection:
        """The same view on a grid ``factor`` times finer.

        Parameters:
            factor: How many of the new grid's pixels make one of the old grid's.

        Returns:
            The view with its distance and axis offsets in the new grid's pixels.
        """
        return replace(
            self,
            distance=None if self.distance is None else self.distance * factor,
            axis_dv=self.axis_dv * factor,
            axis_du=self.axis_du * factor,
        )

    def height_shift(self) -> tuple[float, float]:
        """How a height above the ring plane shows in the plane the pixels map to.

        A point at height ``z`` over the ring-plane point ``(r, lam)`` lies on the line
        of sight of a pixel that maps to a radius larger by
        ``z * (p * sin(lam) + q * r)``, to first order in ``z``.  The orthographic
        projection shifts every point across the line of nodes, so ``p = cot(B)`` and
        ``q = 0``.  In perspective the line of sight also tilts outward with distance
        from the ring center, so ``q = 1 / (distance * sin(B))``.

        Returns:
            ``(p, q)``: the shift per unit of height and of ``sin(lam)``, and per unit
            of height and of radius.

        Raises:
            ValueError: If the view is edge-on, where a height does not shift the radius.
        """
        sin_b = math.sin(math.radians(self.opening_deg_obs))
        if sin_b == 0.0:
            raise ValueError('an edge-on view does not turn a height into a radial shift')
        p = math.cos(math.radians(self.opening_deg_obs)) / sin_b
        q = 0.0 if self.distance is None else 1.0 / (self.distance * sin_b)
        return p, q


@dataclass(frozen=True)
class _Camera:
    """A perspective camera in the ring-plane frame.

    Parameters:
        position: The camera's ``(x, y, z)`` from the ring center.
        axis_u: The camera's ``u`` axis in ring-plane coordinates.
        axis_v: The camera's ``v`` axis.
        axis_k: The camera's viewing axis.
        focal: The focal length in pixels.
        axis_dv: The ring center's v minus the optical axis's v.
        axis_du: The ring center's u minus the optical axis's u.
    """

    position: tuple[float, float, float]
    axis_u: tuple[float, float, float]
    axis_v: tuple[float, float, float]
    axis_k: tuple[float, float, float]
    focal: float
    axis_dv: float
    axis_du: float


def _camera(projection: RingProjection) -> _Camera:
    """Place a perspective view's camera in the ring-plane frame.

    In camera coordinates ordered ``(u, v, k)``, the line of sight to the ring center
    is ``c``, the unit vector along ``(axis_du / f, axis_dv / f, 1)``.  The line of
    nodes ``x`` is the image direction ``(cos(node), -sin(node))`` carried onto the
    plane perpendicular to ``c``, so that it projects along ``node_deg`` at the ring
    center.  The image's up direction there is ``x`` turned toward ``-v``, which is
    ``x cross c``.  With ``e = -c`` toward the observer, the north normal is
    ``n = sin(B) e + cos(B) up`` and ``y = -cos(B) e + sin(B) up``.

    Parameters:
        projection: A perspective view.

    Returns:
        The camera.
    """
    assert projection.distance is not None
    focal = projection.distance
    b = math.radians(projection.opening_deg_obs)
    node = math.radians(projection.node_deg)
    c = _unit((projection.axis_du / focal, projection.axis_dv / focal, 1.0))
    g = (math.cos(node), -math.sin(node), 0.0)
    along = _dot(g, c)
    x_axis = _unit((g[0] - along * c[0], g[1] - along * c[1], g[2] - along * c[2]))
    up = (
        x_axis[1] * c[2] - x_axis[2] * c[1],
        x_axis[2] * c[0] - x_axis[0] * c[2],
        x_axis[0] * c[1] - x_axis[1] * c[0],
    )
    # e = -c points toward the observer.
    sin_b, cos_b = math.sin(b), math.cos(b)
    normal = tuple(-sin_b * c[i] + cos_b * up[i] for i in range(3))
    y_axis = tuple(cos_b * c[i] + sin_b * up[i] for i in range(3))
    axes = (x_axis, y_axis, normal)

    def column(index: int) -> tuple[float, float, float]:
        """A camera axis in ring-plane coordinates."""
        return axes[0][index], axes[1][index], axes[2][index]

    position = (
        -focal * _dot(x_axis, c),
        -focal * _dot(y_axis, c),
        -focal * _dot(normal, c),
    )
    return _Camera(
        position=position,
        axis_u=column(0),
        axis_v=column(1),
        axis_k=column(2),
        focal=focal,
        axis_dv=projection.axis_dv,
        axis_du=projection.axis_du,
    )


def _dot(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """The dot product of two three-vectors."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _unit(a: tuple[float, float, float]) -> tuple[float, float, float]:
    """A three-vector scaled to unit length."""
    length = math.sqrt(_dot(a, a))
    return a[0] / length, a[1] / length, a[2] / length


def ring_sky_from_plane(
    r: NDArrayFloatType,
    lam: NDArrayFloatType,
    *,
    projection: RingProjection,
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Project ring-plane points ``(r, lam)`` to image offsets ``(dv, du)``.

    The orthographic projection is the normative one: with ``x = r*cos(lam)`` and
    ``y = r*sin(lam)``,

    - ``du = x*cos(node) - y*sin(B)*sin(node)``
    - ``dv = -(x*sin(node) + y*sin(B)*cos(node))``

    The perspective projection follows each point's line of sight to the camera (see the
    module docstring).  A point at or behind the camera's image plane does not project,
    and its offsets are infinite.

    Parameters:
        r: Ring-plane radii.
        lam: Ring-plane longitudes from the ascending node, in radians.
        projection: The view.

    Returns:
        ``(dv, du)`` image offsets from the ring center, in the units of ``r``.
    """
    x = r * np.cos(lam)
    y = r * np.sin(lam)
    if not projection.perspective:
        sin_b = math.sin(math.radians(projection.opening_deg_obs))
        node = math.radians(projection.node_deg)
        du = x * math.cos(node) - y * sin_b * math.sin(node)
        dv = -(x * math.sin(node) + y * sin_b * math.cos(node))
        return cast(NDArrayFloatType, dv), cast(NDArrayFloatType, du)
    camera = _camera(projection)
    px, py, pz = camera.position
    dx = x - px
    dy = y - py
    along = dx * camera.axis_k[0] + dy * camera.axis_k[1] - pz * camera.axis_k[2]
    in_front = along > 0.0
    # A point that does not project takes a scale of 0 until the masks below, which
    # keeps the products finite.
    scale = np.divide(camera.focal, along, out=np.zeros(np.shape(along)), where=in_front)
    du = (dx * camera.axis_u[0] + dy * camera.axis_u[1] - pz * camera.axis_u[2]) * scale
    dv = (dx * camera.axis_v[0] + dy * camera.axis_v[1] - pz * camera.axis_v[2]) * scale
    du = np.where(in_front, du - camera.axis_du, np.inf)
    dv = np.where(in_front, dv - camera.axis_dv, np.inf)
    return cast(NDArrayFloatType, dv), cast(NDArrayFloatType, du)


def ring_plane_from_sky(
    dv: NDArrayFloatType,
    du: NDArrayFloatType,
    *,
    projection: RingProjection,
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]:
    """Map image offsets from the ring center to the ring plane.

    The exact inverse of :func:`ring_sky_from_plane` for ``B != 0``.  At ``|B| = 90``
    the orthographic mapping is a pure rotation, so ``r`` equals the image radius
    ``hypot(dv, du)``.  In perspective a pixel whose line of sight never meets the
    plane, above the plane's horizon, maps to an infinite radius and ``x``, ``y``, and
    ``lam`` of 0.

    Parameters:
        dv: Image v offsets from the ring center.
        du: Image u offsets from the ring center.
        projection: The view, with a nonzero opening angle.

    Returns:
        ``(r, lam, x, y)``: ring-plane radius, longitude from the ascending node in
        radians in [0, 2*pi), and the in-plane coordinates.

    Raises:
        ValueError: If the opening angle is 0 (edge-on; not invertible).
    """
    sin_b = math.sin(math.radians(projection.opening_deg_obs))
    if sin_b == 0.0:
        raise ValueError('ring projection is not invertible at opening_deg_obs = 0 (edge-on)')
    if projection.perspective:
        return _perspective_plane_from_sky(dv, du, _camera(projection))
    node = math.radians(projection.node_deg)
    p = du
    q = -dv
    # dv and du may be a column and a row that broadcast to the grid, which leaves
    # one grid-sized sum per coordinate.  The steps after that work in place on the
    # arrays this call allocated; each is the IEEE operation written in the formula, so
    # the results match the plain expressions to the last bit.  For scalar offsets, where
    # the sums are scalars, they are the plain expressions.
    x = p * math.cos(node) + q * math.sin(node)
    y = -p * math.sin(node) + q * math.cos(node)
    if isinstance(y, np.ndarray) and y.ndim > 0:
        y /= sin_b
        lam = np.arctan2(y, x)
        np.mod(lam, 2.0 * math.pi, out=lam)
    else:
        y = y / sin_b
        lam = np.mod(np.arctan2(y, x), 2.0 * math.pi)
    r = stable_hypot(x, y)
    return r, cast(NDArrayFloatType, lam), cast(NDArrayFloatType, x), cast(NDArrayFloatType, y)


def _perspective_plane_from_sky(
    dv: NDArrayFloatType, du: NDArrayFloatType, camera: _Camera
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]:
    """Cross each pixel's line of sight with the ring plane.

    Parameters:
        dv: Image v offsets from the ring center.
        du: Image u offsets from the ring center.
        camera: The camera.

    Returns:
        ``(r, lam, x, y)`` as :func:`ring_plane_from_sky` gives them.
    """
    view_u = (du + camera.axis_du) / camera.focal
    view_v = (dv + camera.axis_dv) / camera.focal
    px, py, pz = camera.position
    ray_x = camera.axis_k[0] + view_u * camera.axis_u[0] + view_v * camera.axis_v[0]
    ray_y = camera.axis_k[1] + view_u * camera.axis_u[1] + view_v * camera.axis_v[1]
    ray_z = camera.axis_k[2] + view_u * camera.axis_u[2] + view_v * camera.axis_v[2]
    # The ray reaches the plane at t = -pz / ray_z, which must lie ahead of the camera.
    t = np.divide(-pz, ray_z, out=np.full(np.shape(ray_z), -1.0), where=ray_z != 0.0)
    hits = t > 0.0
    t = np.where(hits, t, 0.0)
    x = np.where(hits, px + t * ray_x, 0.0)
    y = np.where(hits, py + t * ray_y, 0.0)
    lam = np.mod(np.arctan2(y, x), 2.0 * math.pi)
    r = np.where(hits, stable_hypot(x, y), np.inf)
    return (
        cast(NDArrayFloatType, r),
        cast(NDArrayFloatType, lam),
        cast(NDArrayFloatType, x),
        cast(NDArrayFloatType, y),
    )


def ring_los_depth(
    x: NDArrayFloatType, y: NDArrayFloatType, *, projection: RingProjection
) -> NDArrayFloatType:
    """Line-of-sight depth of ring-plane points relative to the ring center.

    Positive toward the observer.  Orthographically it is ``-y * cos(B)``: for
    ``B > 0`` the near arm is the ``y < 0`` half, the ring's nearest point sits at
    ``lam = 270`` degrees, and the ansae have zero depth.  In perspective it is the
    camera's distance from the ring center less its distance from the point.
    Compositing against a body orders by observer distance ``range - depth``, so the
    nearer object has the smaller distance.

    Parameters:
        x: In-plane x coordinates (from :func:`ring_plane_from_sky`).
        y: In-plane y coordinates.
        projection: The view.

    Returns:
        Depth values in the units of ``x`` and ``y``, positive toward the observer.
    """
    if not projection.perspective:
        return -y * math.cos(math.radians(projection.opening_deg_obs))
    camera = _camera(projection)
    px, py, pz = camera.position
    reach = np.sqrt((x - px) ** 2 + (y - py) ** 2 + pz * pz)
    return cast(NDArrayFloatType, camera.focal - reach)


def ring_view_cosine(
    x: NDArrayFloatType, y: NDArrayFloatType, *, projection: RingProjection
) -> NDArrayFloatType:
    """The cosine of the angle between each point's line of sight and the plane's normal.

    The slant path of a line of sight through a thin ring is the normal optical depth
    divided by this cosine, so the transmission is ``exp(-tau / mu)`` with ``mu`` the
    value here.  Orthographically every line of sight is parallel and the cosine is
    ``|sin(B)|`` at every point.  In perspective each line of sight runs from its own
    point to the camera, so the cosine is the camera's height above the plane divided
    by its distance from the point: smaller than ``|sin(B)|`` beyond the ring center,
    and larger on the near side.

    Parameters:
        x: In-plane x coordinates (from :func:`ring_plane_from_sky`).
        y: In-plane y coordinates.
        projection: The view.

    Returns:
        The cosine at each point, positive whenever the view is not edge-on.
    """
    shape = np.broadcast_shapes(np.shape(x), np.shape(y))
    if not projection.perspective:
        sin_b = abs(math.sin(math.radians(projection.opening_deg_obs)))
        return np.full(shape, sin_b, dtype=np.float64)
    camera = _camera(projection)
    px, py, pz = camera.position
    reach = np.sqrt((x - px) ** 2 + (y - py) ** 2 + pz * pz)
    return cast(NDArrayFloatType, abs(pz) / reach)


def ring_view_axes(
    projection: RingProjection,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """The ring-plane frame's axes in the frame seen along the line of sight to the center.

    That frame is ``(p, q, w)``: ``p`` along ``+u`` and ``q`` along ``-v`` (up the image)
    as they appear at the ring center, and ``w`` toward the observer.  The opening angle and
    the node angle are defined in this frame.  An orthographic view places its rings and its
    Sun in this frame.  Its phase angle is therefore the phase angle at the ring center.  A
    perspective view places them in the camera axes of its sight rays
    (:func:`ring_camera_axes`).  Those axes turn with the ring center's offset from the
    optical axis.  The phase angle of a perspective view is the phase angle at the optical
    axis.

    Parameters:
        projection: The view, of which only the opening angle and the node angle are read.

    Returns:
        The unit vectors along the line of nodes, along the in-plane direction 90
        degrees of longitude past it, and along the north normal.
    """
    sin_b = math.sin(math.radians(projection.opening_deg_obs))
    cos_b = math.cos(math.radians(projection.opening_deg_obs))
    sin_n = math.sin(math.radians(projection.node_deg))
    cos_n = math.cos(math.radians(projection.node_deg))
    return (
        (cos_n, sin_n, 0.0),
        (-sin_n * sin_b, cos_n * sin_b, -cos_b),
        (-sin_n * cos_b, cos_n * cos_b, sin_b),
    )


def ring_camera_axes(
    projection: RingProjection,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """The ring-plane frame's axes in camera space, as the view's sight rays use them.

    Camera space has axes ``(u, v, k)``: along ``+u``, along ``+v``, and along the optical
    axis.  The axes of an orthographic view are those of :func:`ring_view_axes` turned
    into camera space.  A perspective view lifts the line of nodes onto the plane
    perpendicular to the line of sight to the ring center.  Its axes depend on the
    center's offset from the optical axis as well.  Two views of one camera share camera
    space.  The axes of two such views give the turn from one view's ring frame to the
    other's.

    Parameters:
        projection: The view.

    Returns:
        The unit vectors along the line of nodes, along the in-plane direction 90 degrees
        of longitude past it, and along the north normal, each as ``(u, v, k)``
        components.
    """
    if not projection.perspective:
        node, plane, pole = ring_view_axes(projection)
        return (
            (node[0], -node[1], -node[2]),
            (plane[0], -plane[1], -plane[2]),
            (pole[0], -pole[1], -pole[2]),
        )
    camera = _camera(projection)
    return (
        (camera.axis_u[0], camera.axis_v[0], camera.axis_k[0]),
        (camera.axis_u[1], camera.axis_v[1], camera.axis_k[1]),
        (camera.axis_u[2], camera.axis_v[2], camera.axis_k[2]),
    )


def ring_planet_rotation_z_deg(projection: RingProjection) -> float:
    """The ``rotation_z`` that puts a planet's pole on the ring pole, in degrees.

    The planet's sub-observer latitude is taken to equal the ring plane's opening angle.
    In an orthographic view, and for a ring center on the optical axis, the rotation is
    180 degrees minus the node angle.  A perspective view of a center off the axis needs
    another rotation.  There the ring renderer lifts the line of nodes onto the plane
    perpendicular to the line of sight to the ring center.  The planet's up direction is
    perpendicular to both that line of nodes and the line of sight.  The body renderer
    carries ``rotation_z`` from the optical axis to the line of sight by the shortest turn
    (:func:`~spindoctor.sim.shared.body_view.view_axes`).  This function undoes that turn
    for the up direction.

    Parameters:
        projection: The view in which the rings are drawn.

    Returns:
        The rotation, in degrees in [0, 360).
    """
    if not projection.perspective:
        return (180.0 - projection.node_deg) % 360.0
    assert projection.distance is not None
    turn = sight_turn(projection.axis_du, projection.axis_dv, projection.distance)
    node = ring_camera_axes(projection)[0]
    sight = (turn[0, 2], turn[1, 2], turn[2, 2])
    up = (
        node[1] * sight[2] - node[2] * sight[1],
        node[2] * sight[0] - node[0] * sight[2],
        node[0] * sight[1] - node[1] * sight[0],
    )
    along_u = sum(up[i] * turn[i, 0] for i in range(3))
    along_v = sum(up[i] * turn[i, 1] for i in range(3))
    return math.degrees(math.atan2(-float(along_u), float(along_v))) % 360.0


def ring_sight_rays(
    dv: NDArrayFloatType, du: NDArrayFloatType, *, projection: RingProjection
) -> tuple[
    tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType],
    tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType],
]:
    """Each pixel's line of sight, from the observer into the scene, in ring-plane axes.

    The point ``origin + t * direction`` is on the line of sight for ``t >= 0``, and a
    larger ``t`` is farther from the observer.  Orthographically every direction is the
    same and the origin is the point of the line over the pixel at the ring center's
    depth.  In perspective every line starts at the camera.  The axes are the ring
    frame's, with the ring center at the origin.

    Parameters:
        dv: Pixel offsets from the ring center along ``v``.
        du: The same pixels' offsets along ``u``.
        projection: The view.

    Returns:
        ``(origin, direction)``, each as three components that broadcast with ``dv``
        and ``du``.  The directions are not normalized.
    """
    if not projection.perspective:
        axes = ring_view_axes(projection)
        origin = tuple(du * axes[i][0] - dv * axes[i][1] for i in range(3))
        direction = tuple(np.full(np.shape(du + dv), -axes[i][2]) for i in range(3))
        return cast(Any, origin), cast(Any, direction)
    camera = _camera(projection)
    view_u = (du + camera.axis_du) / camera.focal
    view_v = (dv + camera.axis_dv) / camera.focal
    origin = tuple(np.full(np.shape(view_u + view_v), camera.position[i]) for i in range(3))
    direction = tuple(
        camera.axis_k[i] + view_u * camera.axis_u[i] + view_v * camera.axis_v[i] for i in range(3)
    )
    return cast(Any, origin), cast(Any, direction)


def ring_radial_scale(
    r: NDArrayFloatType,
    x: NDArrayFloatType,
    y: NDArrayFloatType,
    *,
    projection: RingProjection,
) -> NDArrayFloatType:
    """Magnitude of the image-plane gradient of the ring-plane radius.

    The change in ring-plane radius per image pixel.  Dividing a ring-plane radial
    distance by it converts the distance to image pixels, so an anti-aliased edge spans
    a constant width on the detector whatever the foreshortening direction.  It is the
    gradient at one point, so it converts only displacements small enough for the radius
    to stay linear across them; in perspective, beside the horizon, a pixel's footprint
    can reach well past that.
    Orthographically it is ``sqrt(x**2 + y**2 / sin(B)**2) / r``: exactly 1 everywhere
    at ``|B| = 90``, growing toward the minor axis of an inclined ring.  In perspective
    it is the gradient of the radius at the point where each pixel's line of sight
    crosses the plane, so it also grows with distance from the camera.

    Parameters:
        r: Ring-plane radii (a zero radius yields a scale of 1 to keep the division
            benign at the exact center; an infinite one, off the plane, yields 1).
        x: In-plane x coordinates.
        y: In-plane y coordinates.
        projection: The view, with a nonzero opening angle.

    Returns:
        The radial scale, in ring-plane units per pixel.
    """
    if projection.perspective:
        return _perspective_radial_scale(r, x, y, _camera(projection))
    sin_b = math.sin(math.radians(projection.opening_deg_obs))
    # The plain expression is where(r > 0, sqrt(x*x + y*y / sin_b**2) / r, 1), an array
    # whatever the inputs' dimensions.  It is built in place on this call's own arrays,
    # which matches it to the last bit.  The square root has the type of x and y; the
    # division takes r's into account, so it is done in place only when r's type and
    # shape leave the result's type and shape unchanged.
    scale = np.multiply(x, x, out=result_array(x, y))
    across = y * y
    across /= sin_b * sin_b
    scale += across
    np.sqrt(scale, out=scale)
    positive = np.greater(r, 0.0) & np.isfinite(r)
    shape = np.broadcast_shapes(scale.shape, np.shape(r))
    dtype = np.result_type(scale, r)
    quotient = scale if (shape, dtype) == (scale.shape, scale.dtype) else np.empty(shape, dtype)
    np.divide(scale, r, out=quotient, where=positive)
    np.copyto(quotient, 1.0, where=np.logical_not(positive))
    return quotient


def _perspective_radial_scale(
    r: NDArrayFloatType, x: NDArrayFloatType, y: NDArrayFloatType, camera: _Camera
) -> NDArrayFloatType:
    """The perspective radial scale at in-plane points.

    The line of sight to ``X = (x, y, 0)`` is ``X - P``, ``P`` the camera.  Writing it
    as ``t * d`` with ``d = k + (du * i + dv * j) / f``, a step of one pixel in ``u``
    moves the crossing point by ``(t / f) * (i - d * i_z / d_z)``, and likewise in ``v``
    with ``j``.  The radius changes by the step's projection onto ``(x, y) / r``.

    Parameters:
        r: Ring-plane radii.
        x: In-plane x coordinates.
        y: In-plane y coordinates.
        camera: The camera.

    Returns:
        The radial scale, 1 where ``r`` is 0 or infinite.
    """
    px, py, pz = camera.position
    dx = x - px
    dy = y - py
    t = dx * camera.axis_k[0] + dy * camera.axis_k[1] - pz * camera.axis_k[2]
    usable = np.isfinite(r) & (r > 0.0) & (t > 0.0)
    t = np.where(usable, t, 1.0)
    ray_x = dx / t
    ray_y = dy / t
    ray_z = -pz / t
    step = t / camera.focal
    radius = np.where(usable, r, 1.0)
    unit_x = np.where(usable, x, 0.0) / radius
    unit_y = np.where(usable, y, 0.0) / radius

    def radial_rate(axis: tuple[float, float, float]) -> NDArrayFloatType:
        tilt = axis[2] / ray_z
        move_x = step * (axis[0] - ray_x * tilt)
        move_y = step * (axis[1] - ray_y * tilt)
        return cast(NDArrayFloatType, move_x * unit_x + move_y * unit_y)

    scale = stable_hypot(radial_rate(camera.axis_u), radial_rate(camera.axis_v))
    return cast(NDArrayFloatType, np.where(usable, scale, 1.0))
