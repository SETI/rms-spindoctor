"""The ring system of a simulated frame, registered in oops.

A real frame's rings are a ``RingPlane`` that oops holds on the planet's path, read by the
backplanes ``ring_radius``, ``ring_longitude``, and ``distance`` under the name
``'<planet>:ring'``.  A simulated frame with a ``ring_system`` that sets its planet and its
range registers the same thing, built from the navigator's view of the scene alone: the
opening angle and node angle of the published ``ring_system.geometry`` set the ring
frame's pole and ascending node, the system's range and the frame's angular scale place
the ring center, and the scene's one Sun lights it.

The renderer draws a ring system with a range in perspective, as the pinhole camera of
oops sees it, at that range and the frame's scale, so the radius oops reads at each pixel
matches the renderer's to :data:`RING_EDGE_TOLERANCE_PX`.  A system without a range is
drawn orthographically in ring-plane pixels and is not registered in oops.
:func:`register_ring_system` places everything in the units of the frame's other bodies,
which are km.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
from oops.body import Body
from oops.frame import Cmatrix
from oops.path import LinearPath
from oops.surface import RingPlane

from spindoctor.sim.scene.idealized import IdealizedScene, NavigatorScene
from spindoctor.sim.scene.idealized_ring import IdealizedRingSystem
from spindoctor.sim.shared.body_view import uses_perspective
from spindoctor.sim.shared.ellipsoid import supersampling_scale
from spindoctor.sim.shared.lighting import illumination_vector
from spindoctor.sim.shared.ring_layout import ring_height_shift, ring_system_reach_px
from spindoctor.support.types import NDArrayAnyType

__all__ = [
    'RING_EDGE_TOLERANCE_PX',
    'OopsRingNames',
    'register_ring_system',
    'ring_system_of',
]

RING_EDGE_TOLERANCE_PX = 0.01
"""How far, in pixels, oops may put the worst ring edge from the renderer's.

Both are the view of one pinhole camera at the ring system's range, so they differ by
rounding alone."""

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


def ring_system_of(scene: NavigatorScene, size_v: int, size_u: int) -> IdealizedRingSystem | None:
    """The scene's ring system when oops can hold it, else None.

    Parameters:
        scene: The navigator's view of the scene.
        size_v: Frame height, in pixels.
        size_u: Frame width, in pixels.

    Returns:
        The ring system when it sets its planet, that planet is one of the scene's
        ellipsoid bodies, it sets its range, it is drawn in a projection that a
        pinhole camera's ring plane matches, and it is not edge-on (an edge-on system has
        no plane to project onto); None otherwise.  A scene that forces the
        orthographic projection draws its rings in ring-plane pixels, which an oops
        ring plane cannot reproduce.  A scene on the automatic projection takes the
        rule that the renderer and the ring prediction apply, from the reach of the
        navigable features.
    """
    ring = scene.ring_system
    if ring is None or ring.planet is None or ring.range_km is None:
        return None
    if ring.geometry.opening_deg_obs == 0.0 or scene.camera_projection == 'orthographic':
        return None
    scale = scene.rad_per_px()
    if scale > 0.0:
        center_v, center_u = ring.geometry.center_vu((size_v, size_u))
        in_perspective = uses_perspective(
            scene.camera_projection or 'auto',
            reach_px=ring_system_reach_px(
                ring.features or (),
                km_per_pixel=scene.ring_km_per_pixel(),
                height_shift=ring_height_shift(float(ring.geometry.opening_deg_obs), 1.0 / scale),
            ),
            offset_px=math.hypot(center_v - size_v / 2.0, center_u - size_u / 2.0),
            focal_px=1.0 / scale,
            supersampling=supersampling_scale(1.0),
        )
        if not in_perspective:
            return None
    drawn = {
        body.name_at(index).upper()
        for index, body in enumerate(scene.bodies or ())
        if body.shape_model in (None, 'ellipsoid')
    }
    return ring if ring.planet.upper() in drawn else None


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
    at the same distance along the same line of sight.
    Lengths are km: one ring-plane pixel is
    the range times ``scale`` km at the ring center, so a backplane reads radii in km.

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
    assert ring.range_km is not None
    distance = float(ring.range_km)
    km_per_pixel = distance * scale
    geometry = ring.geometry
    sight = ring_sight(ring, scale, size_v, size_u)
    position = distance * sight
    axis_x, axis_y, pole = _ring_axes(geometry.opening_deg_obs, geometry.node_deg or 0.0, sight)

    center_id = f'SIM{number}_RING_CENTER'
    frame_id = f'SIM{number}_RING_FRAME'
    LinearPath((tuple(position), velocity), 0.0, 'SSB', frame=camera_id, path_id=center_id)
    Cmatrix(np.array([axis_x, axis_y, pole]), camera_id, frame_id=frame_id)
    outer_km = 2.0 * float(max(size_v, size_u)) * km_per_pixel * 1.0e3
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
