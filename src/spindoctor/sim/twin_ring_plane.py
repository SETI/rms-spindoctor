"""The ring plane of a simulated twin of a real frame.

A twin of a frame that shows Saturn's rings states the ring plane as the real observation
sees it, in the scene's terms: the line of sight to the ring center, the opening angle,
and the node angle.  The plane is fitted to the ring points that oops finds for a coarse
grid of the frame's pixels (:func:`observed_ring_plane`), so it carries the stellar
aberration and the light time of the navigator's ring model.  The same coarse grid gives
the ring-plane radii in view and the radii that shadow the planet's visible surface.  One
:class:`RingView` reads the grid once for the plane's fit, the radii in view, and the
shadow radii.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from oops import Body, Event, Frame, Meshgrid, Pair, Vector3
from oops.backplane import Backplane

from spindoctor.obs.obs_snapshot_inst import ObsSnapshotInst
from spindoctor.obs.sim_real_frame import FlatCamera
from spindoctor.support.stable_math import stable_matmul3
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'RingPlane',
    'RingView',
    'camera_vector',
    'fit_ring_plane',
    'observed_ring_plane',
    'ring_plane_geometry',
    'ring_planet_entry',
    'ring_system_entry',
]

# The ring-plane samples that decide whether rings are in view are this many pixels
# apart, which is fine enough to find any ring more than 16 pixels wide in the frame.
_RING_SAMPLE_STEP_PX = 16
# The image's +u direction in the camera frame, where a face-on plane's node is put.
_IMAGE_U = np.array([1.0, 0.0, 0.0])
# The fewest sampled ring points that fix the ring plane.
_MIN_PLANE_POINTS = 12
# The number of passes that move the origin of the radii to agree with oops's radii.
_ORIGIN_PASSES = 4
# A mean unit direction shorter than this comes from directions spread all around the
# origin.  The origin then has no direction to move along.
_SYMMETRIC_REACH = 1.0e-9


@dataclass(frozen=True)
class RingPlane:
    """A planet's ring plane as the real observation sees it, in the scene's terms.

    Parameters:
        planet: The planet's name, in upper case.
        center_v: The planet's center, in the flat camera's ``v`` pixel corner coordinate.
        center_u: The planet's center, in the flat camera's ``u`` pixel corner coordinate.
        range_km: The distance to the planet's center, in km.
        opening_deg: The ring plane's opening angle toward the observer, in degrees, signed:
            positive when the ring pole points toward the observer's side of the plane.
        node_deg: The image-plane angle of the ascending node, counted from +u toward -v,
            in degrees.
        catalog_longitude_deg: The longitude of the scene's longitude origin, in degrees,
            counted from the x axis of oops's ring frame, where the catalog's longitudes
            start.  The scene's origin is the ascending node, where the ring plane crosses
            the sky plane.  The default is 0.
        light_time_s: The light time from the ring center to the camera, in seconds.  The
            production ring model advances each catalog orbit to the light's departure
            from each ring point shown in the frame.  The twin's orbits are therefore
            advanced to the observation time less this light time.  The default is 0.
    """

    planet: str
    center_v: float
    center_u: float
    range_km: float
    opening_deg: float
    node_deg: float
    catalog_longitude_deg: float = 0.0
    light_time_s: float = 0.0


def ring_plane_geometry(
    center_km: NDArrayFloatType,
    pole: NDArrayFloatType,
    *,
    flat: FlatCamera,
    planet: str,
    ring_x: NDArrayFloatType | None = None,
    light_time_s: float = 0.0,
) -> RingPlane:
    """The scene's ring-plane keys for a ring plane known by its center and pole.

    The scene states the plane by the line of sight to its center, the opening angle, and
    the node angle.  The renderer rebuilds the pole from them as ``-sin(opening) sight +
    cos(opening) up``.  Here ``up`` is perpendicular to the line of sight and to the
    ascending node (:func:`spindoctor.obs.sim_oops_ring._ring_axes`).  This function
    inverts that construction.  The renderer lifts the image direction ``(cos node, -sin
    node)`` onto the plane perpendicular to the line of sight to get the node axis.  The
    node angle is read after undoing that lift, which matters when the center is far from
    the optical axis.  A face-on plane, whose pole lies along the line of sight, lies in
    the sky plane, so it has no line of nodes.  Its node angle is 0.  The renderer puts
    the node for that angle along the image's +u direction, carried onto the plane
    perpendicular to the line of sight, and the scene's longitudes start there.

    Parameters:
        center_km: The apparent position of the planet's center, in km, in the camera
            frame (+X along u, +Y along v, +Z along the optical axis).
        pole: The ring plane's pole in the camera frame, pointing the same way as the z
            axis of oops's ring frame.  It need not be a unit vector.
        flat: The flat camera of the scene.
        planet: The planet's name.
        ring_x: The x axis of oops's ring frame in the camera frame, where the catalog's
            longitudes start.  None, the default, counts the catalog's longitudes from the
            scene's own origin.
        light_time_s: The light time from the ring center to the camera, in seconds.  The
            default is 0.

    Returns:
        The ring plane.
    """
    center = np.asarray(center_km, dtype=np.float64)
    distance = float(np.linalg.norm(center))
    sight = center / distance
    unit_pole = np.asarray(pole, dtype=np.float64) / float(np.linalg.norm(pole))
    sin_opening = float(np.clip(-_dot3(unit_pole, sight), -1.0, 1.0))
    cos_opening = math.sqrt(1.0 - sin_opening * sin_opening)
    v, u = (float(value) for value in flat.flat_from_los(center))
    if cos_opening == 0.0:
        # A face-on plane lies in the sky plane, so it has no line of nodes.  The node is
        # put where the renderer puts a node angle of 0: the image's +u direction, carried
        # onto the plane perpendicular to the line of sight.
        axis_x = _IMAGE_U - sight[0] * sight
        axis_x = axis_x / float(np.linalg.norm(axis_x))
    else:
        up = (unit_pole + sin_opening * sight) / cos_opening
        axis_x = np.cross(sight, up)
    node = math.degrees(
        math.atan2(
            -(axis_x[1] - axis_x[2] * sight[1] / sight[2]),
            axis_x[0] - axis_x[2] * sight[0] / sight[2],
        )
    )
    catalog_longitude = 0.0
    if ring_x is not None:
        # The scene's longitudes count from the line where the plane meets the sky plane.
        # The catalog's longitudes count from the ring frame's x axis.  This finds the
        # scene's origin in the catalog's longitudes.
        reference_x = np.asarray(ring_x, dtype=np.float64)
        reference_x = reference_x - _dot3(reference_x, unit_pole) * unit_pole
        reference_x = reference_x / float(np.linalg.norm(reference_x))
        reference_y = np.cross(unit_pole, reference_x)
        catalog_longitude = math.degrees(
            math.atan2(_dot3(axis_x, reference_y), _dot3(axis_x, reference_x))
        )
    return RingPlane(
        planet=planet.upper(),
        center_v=v,
        center_u=u,
        range_km=distance,
        opening_deg=math.degrees(math.asin(sin_opening)),
        node_deg=node,
        catalog_longitude_deg=catalog_longitude,
        light_time_s=light_time_s,
    )


def _dot3(a: NDArrayFloatType, b: NDArrayFloatType) -> float:
    """The dot product of two 3-vectors, summed in plain multiplies and adds."""
    return float(a[0] * b[0] + a[1] * b[1] + a[2] * b[2])


def fit_ring_plane(
    points_km: NDArrayFloatType,
    radius_km: NDArrayFloatType,
    *,
    center_km: NDArrayFloatType,
    pole: NDArrayFloatType,
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """The ring plane that holds ring points as the camera sees them, and its origin.

    Each point is a ring point seen by one of the frame's pixels, in the camera frame.  It
    is the pixel's apparent line of sight times the photon's path length to the ring.
    Oops locates each ring point after removing stellar aberration from the apparent
    direction.  It takes the ring frame and the planet's position from when the light left
    that point.  The points therefore lie in a plane slightly tilted and shifted from the
    plane through the planet's apparent center with the ring frame's pole.  The aberration
    causes the tilt, and the planet's motion while the light crosses the rings causes the
    shift.  This function fits the least-squares plane of the points, with its normal on
    the pole's side.

    The origin of the radii starts at the planet's apparent center, carried to the plane
    along the normal.  It then moves along the points' mean radial direction until the
    median of their distances from it equals the median of oops's radii.  The light-time
    shift of the planet's position differs from one ring point to the next, so no single
    origin reproduces every radius.  The median gives the origin that best agrees with
    oops across the frame's ring pixels.

    Parameters:
        points_km: The ring points, one row each, in km in the camera frame.
        radius_km: The ring-plane radius given by oops for each point, in km.
        center_km: The planet's apparent center in the camera frame, in km.
        pole: The ring frame's pole in the camera frame, which sets the sign of the normal.

    Returns:
        The origin of the radii and the unit normal of the plane, in the camera frame.
    """
    mean = points_km.mean(axis=0)
    normal = np.linalg.svd(points_km - mean, full_matrices=False)[2][-1]
    if _dot3(normal, pole) < 0.0:
        normal = -normal
    origin = center_km + (_dot3(normal, mean) - _dot3(normal, center_km)) * normal
    for _ in range(_ORIGIN_PASSES):
        offset = points_km - origin
        offset = offset - np.outer(stable_matmul3(offset, normal), normal)
        distance = np.linalg.norm(offset, axis=1)
        # Points all around the origin have a mean direction of zero, and then the shift
        # has no direction.
        toward = (offset / distance[:, None]).mean(axis=0)
        reach = float(np.linalg.norm(toward))
        if reach < _SYMMETRIC_REACH:
            break
        origin = origin + float(np.median(distance - radius_km)) * toward / reach
    return origin, normal


def ring_system_entry(plane: RingPlane) -> dict[str, object]:
    """The scene's ``ring_system`` block for a ring plane, without features.

    Parameters:
        plane: The ring plane.

    Returns:
        The block, with the plane's planet, range, and geometry.
    """
    return {
        'planet': plane.planet,
        'range_km': round(plane.range_km, 3),
        'geometry': {
            'center_v': round(plane.center_v, 4),
            'center_u': round(plane.center_u, 4),
            'opening_deg_obs': round(plane.opening_deg, 6),
            'node_deg': round(plane.node_deg, 5),
        },
    }


def ring_planet_entry(body: dict[str, Any], plane: RingPlane) -> dict[str, Any]:
    """A ring planet's body entry, with its pose taken from the ring plane.

    The planet's pole is the ring pole, and its equator lies in the ring plane.  The scene
    refuses a ring planet whose range differs from the ring system's.  It also refuses one
    whose center or sub-observer latitude differs from the ring system's by more than 1e-6
    pixels or degrees.  The entry written by :func:`spindoctor.sim.twin.body_entry` agrees
    with the ring system only to the rounding of its keys.  This function therefore
    replaces each of these values with the ring system's.  A twin is drawn in perspective,
    where the planet's rotation is derived from the ring geometry
    (:func:`~spindoctor.sim.scene.truth.drawn_body`), so the entry leaves
    ``rotation_z`` out.

    Parameters:
        body: The planet's entry from the observed body.
        plane: The ring plane.

    Returns:
        The entry with the ring system's center, range, and latitude.  The rotation is
        removed, and so is the sub-observer longitude, since a circular equator looks the
        same at every turn.
    """
    ring = ring_system_entry(plane)
    geometry = cast(dict[str, float], ring['geometry'])
    entry = dict(body)
    entry.update(
        center_v=geometry['center_v'],
        center_u=geometry['center_u'],
        range_km=ring['range_km'],
        sub_observer_lat_deg=geometry['opening_deg_obs'],
        semi_c_km=entry['semi_b_km'],
    )
    entry.pop('rotation_z', None)
    entry.pop('sub_observer_lon_deg', None)
    return entry


def camera_vector(obs: ObsSnapshotInst, vector_j2000: Vector3) -> NDArrayFloatType:
    """A J2000 vector in the camera frame at the midtime.

    Parameters:
        obs: The real observation.
        vector_j2000: The vector, in J2000.

    Returns:
        The vector's components in the camera frame.
    """
    transform = Frame.as_frame(obs.frame).wrt(Frame.J2000).transform_at_time(obs.midtime)
    rotated = transform.rotate(vector_j2000)
    assert rotated is not None
    return np.asarray(rotated.vals, dtype=np.float64)


def observed_ring_plane(view: RingView, *, flat: FlatCamera) -> RingPlane:
    """The ring plane of the frame's closest planet as the real observation sees it.

    The plane is fitted to the ring points found by oops for a coarse grid of the frame's
    pixels (:attr:`RingView.points`, :func:`fit_ring_plane`).  Each point is the pixel's
    apparent line of sight times the photon's path length to the ring.  The fitted plane
    therefore carries the stellar aberration and the light-time applied by oops to the
    navigator's ring model.  The fit starts from the planet's apparent center and from the
    z axis of oops's ring frame when the light left the planet.  For Saturn, that axis is
    the planet's own pole.  The plane's light time is the time from that departure to the
    observation.  When fewer than 12 sampled points meet the ring plane
    (``_MIN_PLANE_POINTS``), the plane is the one through the apparent center with that
    pole.

    Parameters:
        view: The frame's ring view, whose planet has a ring plane in oops.
        flat: The flat camera of the scene.

    Returns:
        The ring plane, in the scene's terms.

    Raises:
        ValueError: If oops lacks a ring plane for the planet.
    """
    obs = view.obs
    assert view.planet is not None
    planet = view.planet.upper()
    body = Body.as_body(planet)
    ring_body = body.ring_body
    if ring_body is None:
        raise ValueError(f'oops lacks a ring plane for {planet}')
    obs_event = Event(obs.midtime, Vector3.ZERO, obs.path, obs.frame)
    departure, arrival = body.path.photon_to_event(obs_event)
    center = arrival.neg_arr_ap
    assert center is not None
    ring_frame = Frame.as_frame(ring_body.frame).wrt(Frame.J2000).transform_at_time(departure.time)
    pole = camera_vector(obs, cast(Vector3, ring_frame.unrotate(Vector3.ZAXIS)))
    ring_x = camera_vector(obs, cast(Vector3, ring_frame.unrotate(Vector3.XAXIS)))
    center_vec = np.asarray(center.vals, dtype=np.float64)
    points, radius = view.points
    if radius.size >= _MIN_PLANE_POINTS:
        origin, normal = fit_ring_plane(points, radius, center_km=center_vec, pole=pole)
        center_vec = np.asarray(origin, dtype=np.float64)
        pole = np.asarray(normal, dtype=np.float64)
    return ring_plane_geometry(
        center_vec,
        pole,
        flat=flat,
        planet=planet,
        ring_x=ring_x,
        light_time_s=float(obs.midtime) - float(departure.time.vals),
    )


def _ring_sample_meshgrid(obs: ObsSnapshotInst, planted_offset_vu: tuple[float, float]) -> Meshgrid:
    """A coarse grid of the real frame's pixels, moved back by the planted offset.

    The twin's pixel ``q`` shows what the SPICE pointing predicts at ``q - d``, where
    ``d`` is the planted offset.  The ring plane is therefore sampled at ``q - d``, as in
    the brightness fit and the twin's camera map.

    Parameters:
        obs: The real observation.
        planted_offset_vu: The planted ``(dv, du)`` pointing error, in pixels.

    Returns:
        The grid.
    """
    grid = Meshgrid.for_fov(obs.fov, undersample=_RING_SAMPLE_STEP_PX)
    if planted_offset_vu == (0.0, 0.0):
        return grid
    uv = np.asarray(grid.uv.vals, dtype=np.float64)
    shifted = uv - np.array([planted_offset_vu[1], planted_offset_vu[0]])
    return Meshgrid(obs.fov, shifted)


class RingView:
    """The ring plane of a frame's closest planet, read on a coarse grid of the frame.

    The grid samples the frame every 16 pixels (``_RING_SAMPLE_STEP_PX``).  Each sample is
    moved back by the planted offset, so that it falls where the SPICE pointing puts the
    twin's pixel (:func:`_ring_sample_meshgrid`).  One oops backplane over the
    grid gives the ring points of the plane's fit (:attr:`points`), the radii in view
    (:attr:`radii`), and the radii that shadow the planet (:attr:`shadow_radii`).  Each is
    computed when it is first read.  Each is empty when the frame has no closest planet,
    or oops lacks a ring plane for it.

    Parameters:
        obs: The real observation.
        planted_offset_vu: The planted ``(dv, du)`` pointing error, in pixels.  The twin's
            footprint on the ring plane moves with it.  The default is (0, 0).
    """

    def __init__(
        self, obs: ObsSnapshotInst, *, planted_offset_vu: tuple[float, float] = (0.0, 0.0)
    ) -> None:
        self.obs = obs
        #: The frame's closest planet, or None.
        self.planet = obs.closest_planet
        #: The planted ``(dv, du)`` pointing error, in pixels.
        self.planted_offset_vu = planted_offset_vu

    @functools.cached_property
    def _ring(self) -> tuple[str, str] | None:
        """The planet and its ring event key, or None when oops lacks its ring plane."""
        if self.planet is None or not self.obs.has_oops_rings:
            return None
        ring_key = self.obs.oops_ring_key(self.planet)
        return None if ring_key is None else (self.planet, ring_key)

    @functools.cached_property
    def _backplane(self) -> Backplane:
        """The backplane of the coarse grid."""
        return Backplane(self.obs, _ring_sample_meshgrid(self.obs, self.planted_offset_vu))

    @functools.cached_property
    def points(self) -> tuple[NDArrayFloatType, NDArrayFloatType]:
        """The ring points seen by the grid, in the camera frame, and their radii.

        Each point is in km: the pixel's apparent line of sight times the photon's path
        length to the ring point.  Its radius is oops's ring-plane radius, in km.  A point
        behind the planet's disc is kept, since it lies on the plane all the same.
        """
        if self._ring is None:
            return np.empty((0, 3)), np.empty(0)
        _planet, ring_key = self._ring
        backplane = self._backplane
        radius = backplane.ring_radius(ring_key)
        distance = backplane.distance(ring_key, direction='dep')
        radii = np.asarray(radius.vals, dtype=np.float64)
        paths = np.asarray(distance.vals, dtype=np.float64)
        valid = ~np.broadcast_to(np.asarray(radius.mask, dtype=bool), radii.shape)
        valid &= ~np.broadcast_to(np.asarray(distance.mask, dtype=bool), radii.shape)
        valid &= np.isfinite(radii) & np.isfinite(paths)
        uv = np.asarray(backplane.meshgrid.uv.vals, dtype=np.float64)
        sight = np.asarray(self.obs.fov.los_from_uv(Pair(uv.reshape(-1, 2))).vals, dtype=np.float64)
        sight = sight.reshape((*uv.shape[:-1], 3))
        sight /= np.linalg.norm(sight, axis=-1)[..., None]
        points: NDArrayFloatType = (paths[..., None] * sight)[valid]
        return points, radii[valid]

    @functools.cached_property
    def radii(self) -> NDArrayFloatType:
        """The ring-plane radius of each sampled pixel that sees the ring plane, in km.

        A pixel whose ring point lies behind the planet's disc is left out, as the
        navigator's ring model leaves it out.
        """
        if self._ring is None:
            return np.empty(0)
        planet, ring_key = self._ring
        backplane = self._backplane
        radius = backplane.ring_radius(ring_key)
        values = np.asarray(radius.vals, dtype=np.float64)
        valid = ~np.broadcast_to(np.asarray(radius.mask, dtype=bool), values.shape)
        # The navigator splits this depth test into strips.  The grid holds a few thousand
        # samples, about a kilobyte each, so the twin runs it whole.
        hidden = backplane.where_in_front(self.obs.oops_key(planet.lower()), ring_key)
        valid &= ~np.broadcast_to(np.asarray(hidden.vals, dtype=bool), values.shape)
        result: NDArrayFloatType = values[valid]
        return result

    @functools.cached_property
    def shadow_radii(self) -> NDArrayFloatType:
        """Where the sunlight on the planet's visible, lit surface crosses the ring plane.

        The rings' shadow on the planet is cast by the rings at these radii, which can lie
        outside the radii in view.  There is one radius, in km, for each sampled pixel
        whose line of sight meets a sunlit point of the planet that lies on the far side of
        the ring plane from the Sun.
        """
        if self._ring is None:
            return np.empty(0)
        planet, ring_key = self._ring
        backplane = self._backplane
        surface = self.obs.oops_surface_key(planet.upper())
        radius = backplane.ring_shadow_radius(surface, ring_key)
        values = np.asarray(radius.vals, dtype=np.float64)
        valid = ~np.broadcast_to(np.asarray(radius.mask, dtype=bool), values.shape)
        valid &= np.broadcast_to(
            np.asarray(backplane.where_sunward(surface).vals, dtype=bool), values.shape
        )
        result: NDArrayFloatType = values[valid]
        return result
