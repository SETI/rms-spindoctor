"""The ring system of a simulated frame, registered in oops.

A real frame's rings are a ``RingPlane`` that oops holds on the planet's path, read by the
backplanes ``ring_radius``, ``ring_longitude``, and ``distance`` under the name
``'<planet>:ring'``.  A simulated frame with a ``ring_system`` that sets its planet, its
range, and its scale in km per pixel registers the same thing, built from the
navigator's view of the scene alone: the opening angle and node angle of the published
``ring_system.geometry`` set the ring frame's pole and ascending node, the system's range
and scale place the ring center, and the scene's one Sun lights it.

By default the scene's renderer draws the rings in an orthographic view, in which every
sight line is parallel, so a ring's drawn size and shape do not depend on distance; a ring
system that sets ``projection: perspective`` is drawn in perspective instead.  oops models
a pinhole camera, in which the sight lines spread from one point, so the nearer parts of
the ring plane look larger and the projected ring differs slightly from the orthographic
drawing.  The two agree only when the oops camera is far away, so the observation places
the camera far enough that the radius oops reads at each pixel matches the renderer's to
:data:`RING_EDGE_TOLERANCE_PX`.  A frame that would need a camera farther out than double
precision can place cannot be matched and keeps the simulated ring model.  A perspective
ring system is drawn by a pinhole camera in the renderer too, so it takes its own focal
length and has no such error.  :func:`ring_camera_distance_px` sets how far,
:func:`supported_ring_system` drops a system whose frame needs a camera beyond what double
precision can place, and :func:`register_ring_system` places everything in the units of
the frame's other bodies, which are km.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
from oops.body import Body
from oops.frame import Cmatrix
from oops.path import LinearPath
from oops.surface import RingPlane

from spindoctor.config import IMAGE_LOGGER
from spindoctor.sim.scene.idealized import IdealizedScene
from spindoctor.sim.scene.idealized_ring import IdealizedRingSystem
from spindoctor.sim.shared.lighting import illumination_vector
from spindoctor.sim.shared.ring_projection import RingProjection, ring_plane_from_sky
from spindoctor.support.types import NDArrayAnyType

__all__ = [
    'MAX_RING_CAMERA_DISTANCE_PX',
    'RING_EDGE_TOLERANCE_PX',
    'OopsRingNames',
    'register_ring_system',
    'ring_camera_distance_px',
    'ring_frame_rotation',
    'ring_system_of',
    'supported_ring_system',
]

RING_EDGE_TOLERANCE_PX = 0.01
"""How far, in pixels, the pinhole camera may put the worst ring edge from the renderer's.

The renderer's default orthographic view and oops's pinhole camera differ unless the
camera is far away, so this is the mismatch that the camera distance is chosen to stay under."""

MAX_RING_CAMERA_DISTANCE_PX = 1.0e10
"""The farthest the camera can sit, in ring-plane pixels.

Positions of that size carry a double-precision rounding of about 1e-5 of a pixel.  A frame
that needs a camera farther out than this cannot meet :data:`RING_EDGE_TOLERANCE_PX`, and
:func:`supported_ring_system` does not give it a ring plane in oops."""

_ERROR_GRID = 9
"""How many points per side of the frame's grid the pinhole error is measured at.

The pinhole error is the difference between the radius that oops's pinhole camera reads and
the radius that the renderer's orthographic view draws at a pixel."""

_BISECTIONS = 40
"""How many times the camera distance search halves its bracket, in log distance."""

_RING_LIGHT_DISTANCE_FACTOR = 1.0e3
"""How many ring-center ranges away the ring system's Sun sits."""


@dataclasses.dataclass(frozen=True)
class OopsRingNames:
    """The names under which a simulated frame's ring system is registered in oops."""

    planet: str
    """The upper-cased name of the planet the rings circle."""

    key: str
    """The backplane name of the ring plane, ``'<planet body>:RING'``."""

    light: str
    """The path of the ring system's Sun, the scene's one Sun."""

    camera_distance_px: float
    """The camera's distance from the ring center, in ring-plane pixels."""


def ring_system_of(scene: IdealizedScene) -> IdealizedRingSystem | None:
    """The scene's ring system when oops can hold it, else None.

    Parameters:
        scene: The navigator's view of the scene.

    Returns:
        The ring system when it sets its planet, that planet is one of the scene's
        ellipsoid bodies, it sets its range and scale, and it is not edge-on (an edge-on
        system has no plane to project onto); None otherwise.
    """
    ring = scene.ring_system
    if ring is None or ring.planet is None or ring.range_km is None:
        return None
    if ring.km_per_pixel is None or ring.geometry.opening_deg_obs == 0.0:
        return None
    drawn = {
        body.name_at(index).upper()
        for index, body in enumerate(scene.bodies or ())
        if body.shape_model in (None, 'ellipsoid')
    }
    return ring if ring.planet.upper() in drawn else None


def _is_perspective(ring: IdealizedRingSystem) -> bool:
    """Whether the renderer draws the system with a pinhole camera at its own range.

    A perspective system is a pinhole camera in the renderer too, so it has no mismatch with
    oops's pinhole camera and does not need a distant camera.
    """
    return ring.geometry.projection == 'perspective'


def _max_radius_px(ring: IdealizedRingSystem, size_v: int, size_u: int) -> float:
    """The largest ring-plane radius, in ring-plane pixels, any pixel of the frame reaches.

    The map from pixel to radius is a quadratic form, so its largest value is at a corner.

    Parameters:
        ring: The ring system, orthographic.
        size_v: Frame height, in pixels.
        size_u: Frame width, in pixels.

    Returns:
        The radius, or 0 when no corner meets the plane.
    """
    geometry = ring.geometry
    center_v, center_u = geometry.center_vu((size_v, size_u))
    projection = RingProjection(geometry.opening_deg_obs, geometry.node_deg or 0.0)
    corners_v = np.array([0.0, 0.0, float(size_v), float(size_v)]) - center_v
    corners_u = np.array([0.0, float(size_u), 0.0, float(size_u)]) - center_u
    radius = ring_plane_from_sky(corners_v, corners_u, projection=projection)[0]
    finite = radius[np.isfinite(radius)]
    return float(finite.max()) if finite.size else 0.0


def _pinhole_error_px(
    ring: IdealizedRingSystem, size_v: int, size_u: int, distance: float
) -> float:
    """The largest distance the pinhole camera puts a ring-plane edge from the renderer's.

    The renderer's default orthographic view has parallel sight lines, and oops's pinhole
    camera has sight lines that spread from one point, so the radii differ unless the camera
    is far away.  Both projections map a grid of frame points to ring-plane radii, the
    renderer's orthographic and oops's pinhole at ``distance`` with the optical axis at the
    frame center, so a ring center off the frame center is included.  The difference of the
    two radii over the orthographic radial gradient is the error in pixels.

    Parameters:
        ring: The ring system, orthographic.
        size_v: Frame height, in pixels.
        size_u: Frame width, in pixels.
        distance: The pinhole camera's distance from the ring center, in ring-plane pixels.

    Returns:
        The largest error over the grid, in pixels; infinite when a grid point's line of
        sight never meets the plane.
    """
    geometry = ring.geometry
    center_v, center_u = geometry.center_vu((size_v, size_u))
    args = (geometry.opening_deg_obs, geometry.node_deg or 0.0)
    ortho = RingProjection(*args)
    pinhole = RingProjection(
        *args, distance=distance, axis_dv=center_v - size_v / 2.0, axis_du=center_u - size_u / 2.0
    )
    grid_v, grid_u = np.meshgrid(
        np.linspace(0.0, float(size_v), _ERROR_GRID) - center_v,
        np.linspace(0.0, float(size_u), _ERROR_GRID) - center_u,
        indexing='ij',
    )
    radius_ortho = ring_plane_from_sky(grid_v, grid_u, projection=ortho)[0]
    radius_pinhole = ring_plane_from_sky(grid_v, grid_u, projection=pinhole)[0]
    if not np.all(np.isfinite(radius_pinhole)):
        return math.inf
    half = 0.5
    gradient = np.hypot(
        ring_plane_from_sky(grid_v + half, grid_u, projection=ortho)[0]
        - ring_plane_from_sky(grid_v - half, grid_u, projection=ortho)[0],
        ring_plane_from_sky(grid_v, grid_u + half, projection=ortho)[0]
        - ring_plane_from_sky(grid_v, grid_u - half, projection=ortho)[0],
    )
    valid = np.isfinite(radius_ortho) & (gradient > 0.0)
    if not valid.any():
        return 0.0
    return float(np.max(np.abs(radius_pinhole - radius_ortho)[valid] / gradient[valid]))


def ring_camera_distance_px(ring: IdealizedRingSystem, size_v: int, size_u: int) -> float:
    """The camera's distance from the ring center that the frame needs, in ring-plane pixels.

    A perspective system uses its own focal length, ``range_km / km_per_pixel``, which
    oops reproduces to rounding.  An orthographic system has parallel sight lines in the
    renderer, which oops's pinhole camera, whose sight lines spread from one point, matches
    only from far away, so the camera is placed far enough that its edges land within
    :data:`RING_EDGE_TOLERANCE_PX` of the renderer's.
    A plane open by B puts a ring-plane radius r about ``r**2 * sin(B) * cos(B) / D``
    pixels off at distance D when the ring center is on the optical axis, so the search starts at
    ``r_max**2 * sin(B) * cos(B) / tolerance`` for the frame's largest radius.  A ring
    center off the optical axis adds a term of order ``r**2 * offset / D**2``, which
    leaves a face-on plane off by more than the tolerance at that distance.  When the
    pinhole error at the starting distance (:func:`_pinhole_error_px`) is over the
    tolerance, the distance doubles until it is not, and then bisects to the smallest
    distance that meets it.  The value is not capped: a frame that needs more than
    :data:`MAX_RING_CAMERA_DISTANCE_PX` is one :func:`supported_ring_system` refuses.

    Parameters:
        ring: A system that :func:`ring_system_of` returned.
        size_v: Frame height, in pixels.
        size_u: Frame width, in pixels.

    Returns:
        The distance in ring-plane pixels, which is also the camera's focal length in
        pixels.
    """
    if _is_perspective(ring):
        assert ring.range_km is not None
        assert ring.km_per_pixel is not None
        return float(ring.range_km) / float(ring.km_per_pixel)
    opening = math.radians(ring.geometry.opening_deg_obs)
    radius = _max_radius_px(ring, size_v, size_u)
    start = radius * radius * abs(math.sin(opening) * math.cos(opening)) / RING_EDGE_TOLERANCE_PX
    near = max(start, 1.0)
    if _pinhole_error_px(ring, size_v, size_u, near) <= RING_EDGE_TOLERANCE_PX:
        return start
    far = near
    while _pinhole_error_px(ring, size_v, size_u, far) > RING_EDGE_TOLERANCE_PX:
        near = far
        far *= 2.0
        if far > 2.0 * MAX_RING_CAMERA_DISTANCE_PX:
            return far
    for _ in range(_BISECTIONS):
        middle = math.sqrt(near * far)
        if _pinhole_error_px(ring, size_v, size_u, middle) > RING_EDGE_TOLERANCE_PX:
            near = middle
        else:
            far = middle
    return far


def supported_ring_system(
    scene: IdealizedScene, size_v: int, size_u: int
) -> IdealizedRingSystem | None:
    """The scene's ring system when oops can hold it to the edge tolerance, else None.

    A system :func:`ring_system_of` returns is dropped, with one log line giving the
    distance the frame needs and the farthest that can be placed, when an orthographic
    system needs a camera beyond :data:`MAX_RING_CAMERA_DISTANCE_PX`; the frame then
    keeps the simulated ring model and does not register a ring plane.  A perspective system
    takes its own focal length and is never dropped here.

    Parameters:
        scene: The navigator's view of the scene.
        size_v: Frame height, in pixels.
        size_u: Frame width, in pixels.

    Returns:
        The ring system, or None when it has none that oops can hold or its frame needs a
        camera past the cap.
    """
    ring = ring_system_of(scene)
    if ring is None or _is_perspective(ring):
        return ring
    needed = ring_camera_distance_px(ring, size_v, size_u)
    if needed > MAX_RING_CAMERA_DISTANCE_PX:
        IMAGE_LOGGER.warning(
            f'Ring system not registered in oops: its edges need a camera {needed:.4g} px '
            f'away to stay within {RING_EDGE_TOLERANCE_PX} px, and no more than '
            f'{MAX_RING_CAMERA_DISTANCE_PX:.4g} px can be placed'
        )
        return None
    return ring


def _ring_axes(
    opening_deg: float, node_deg: float, sight: NDArrayAnyType
) -> tuple[NDArrayAnyType, NDArrayAnyType, NDArrayAnyType]:
    """The ring frame's axes in the camera frame, ``(u, v, k)``.

    The ascending node is the image direction ``(cos(node), -sin(node))`` carried onto
    the plane perpendicular to the line of sight to the ring center, the pole tips from
    the observer's side by the opening angle, and ``y`` completes the frame.  These are
    the axes of ``sim.shared.ring_projection``'s camera.

    Parameters:
        opening_deg: The opening angle toward the observer.
        node_deg: The node's sky position angle.
        sight: The unit line of sight to the ring center.

    Returns:
        The node axis, the in-plane axis 90 degrees past it, and the pole.
    """
    opening = math.radians(opening_deg)
    node = math.radians(node_deg)
    ascending = np.array([math.cos(node), -math.sin(node), 0.0])
    axis_x = ascending - (ascending @ sight) * sight
    axis_x /= np.linalg.norm(axis_x)
    up = np.cross(axis_x, sight)
    pole = -math.sin(opening) * sight + math.cos(opening) * up
    axis_y = math.cos(opening) * sight + math.sin(opening) * up
    return axis_x, axis_y, pole


def ring_sight(ring: IdealizedRingSystem, scale: float, size_v: int, size_u: int) -> NDArrayAnyType:
    """The unit line of sight from the camera to the ring center.

    Parameters:
        ring: A system that :func:`ring_system_of` returned.
        scale: The frame's angular scale, in radians per pixel.
        size_v: Frame height, in pixels.
        size_u: Frame width, in pixels.

    Returns:
        The unit vector in the camera frame, ``(u, v, boresight)``, through the ring
        center's pixel.
    """
    center_v, center_u = ring.geometry.center_vu((size_v, size_u))
    sight = np.array([(center_u - size_u / 2.0) * scale, (center_v - size_v / 2.0) * scale, 1.0])
    unit: NDArrayAnyType = sight / float(np.linalg.norm(sight))
    return unit


def ring_frame_rotation(
    ring: IdealizedRingSystem, scale: float, size_v: int, size_u: int
) -> NDArrayAnyType:
    """The turn that carries the ring frame's on-axis axes onto its off-axis axes.

    The ring pole follows the line of sight to the ring center, so a ring center off the
    boresight tips the pole.  The planet that carries the ring applies this turn to its
    own pole and semi-axes, which keeps its pole equal to the ring pole.

    Parameters:
        ring: A system that :func:`ring_system_of` returned.
        scale: The frame's angular scale, in radians per pixel.
        size_v: Frame height, in pixels.
        size_u: Frame width, in pixels.

    Returns:
        The 3 x 3 rotation matrix, which is the identity for a ring center on the
        boresight.
    """
    geometry = ring.geometry
    args = (geometry.opening_deg_obs, geometry.node_deg or 0.0)
    on_axis = np.array(_ring_axes(*args, np.array([0.0, 0.0, 1.0])))
    off_axis = np.array(_ring_axes(*args, ring_sight(ring, scale, size_v, size_u)))
    turn: NDArrayAnyType = off_axis.T @ on_axis
    return turn


def register_ring_system(
    ring: IdealizedRingSystem,
    scene: IdealizedScene,
    *,
    number: int,
    camera_id: str,
    velocity: tuple[float, float, float],
    scale: float,
    size_v: int,
    size_u: int,
    planet_bodies: dict[str, Body],
) -> OopsRingNames:
    """Registers the ring plane, its Sun, and the planet that carries it, in oops.

    The ring plane is a ``RingPlane`` on a path at the ring center, in a frame whose
    third axis is the pole and whose first axis is the ascending node, both from the
    published geometry.  The planet is the scene's ellipsoid body of that name, which
    carries the ring plane as its ``ring_body``.  The planet's center and the ring center sit
    at the same distance along the same line of sight, and the planet's axes are turned by
    :func:`ring_frame_rotation`, so its pole is the ring pole off the boresight as on it.
    Lengths are km: one ring-plane pixel is
    ``km_per_pixel`` km at the ring center, so a backplane reads radii in km.

    Parameters:
        ring: A system that :func:`ring_system_of` returned.
        scene: The navigator's view of the scene, for its Sun.
        number: The observation's number, which makes the oops names unique.
        camera_id: The camera frame that every path is placed in.
        velocity: The speed that every path of the frame shares.
        scale: The frame's angular scale, in radians per pixel.
        size_v: Frame height, in pixels.
        size_u: Frame width, in pixels.
        planet_bodies: The scene's registered ellipsoid bodies, by upper-cased name, which
            include the ring system's planet.

    Returns:
        The names under which the ring system is registered.
    """
    assert ring.planet is not None
    assert ring.km_per_pixel is not None
    km_per_pixel = float(ring.km_per_pixel)
    geometry = ring.geometry
    sight = ring_sight(ring, scale, size_v, size_u)
    distance = km_per_pixel / scale
    position = distance * sight
    axis_x, axis_y, pole = _ring_axes(geometry.opening_deg_obs, geometry.node_deg or 0.0, sight)

    center_id = f'SIM{number}_RING_CENTER'
    frame_id = f'SIM{number}_RING_FRAME'
    LinearPath((tuple(position), velocity), 0.0, 'SSB', frame=camera_id, path_id=center_id)
    Cmatrix(np.array([axis_x, axis_y, pole]), camera_id, frame_id=frame_id)
    outer_km = 2.0 * _frame_radius_km(ring, size_v, size_u, km_per_pixel)
    ring_body = Body(f'SIM{number}_RING', center_id, frame_id)  # type: ignore[no-untyped-call]
    ring_body.apply_surface(RingPlane(center_id, frame_id), outer_km)  # type: ignore[no-untyped-call]

    planet = planet_bodies[ring.planet.upper()]
    planet.ring_body = ring_body

    sun = scene.sun
    light_v, light_u, light_z = illumination_vector(
        illumination_angle=math.radians(sun.illumination_angle or 0.0 if sun else 0.0),
        phase_angle=math.radians(sun.phase_angle or 0.0 if sun else 0.0),
    )
    light = position + _RING_LIGHT_DISTANCE_FACTOR * distance * np.array(
        [light_u, light_v, -light_z]
    )
    light_id = f'SIM{number}_RING_LIGHT'
    LinearPath((tuple(light), velocity), 0.0, 'SSB', frame=camera_id, path_id=light_id)
    Body(light_id, light_id, camera_id)  # type: ignore[no-untyped-call]
    return OopsRingNames(
        planet=ring.planet.upper(),
        key=f'{planet.name}:RING',
        light=light_id,
        camera_distance_px=1.0 / scale,
    )


def _frame_radius_km(
    ring: IdealizedRingSystem, size_v: int, size_u: int, km_per_pixel: float
) -> float:
    """A bound, in km, on every radius the frame's pixels reach on the ring plane."""
    if _is_perspective(ring):
        return float(max(size_v, size_u)) * km_per_pixel * 1.0e3
    return max(_max_radius_px(ring, size_v, size_u), 1.0) * km_per_pixel
